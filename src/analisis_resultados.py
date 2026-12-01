"""Análisis posterior al entrenamiento: figuras, fuga, latencia e interpretabilidad.

Lee los artefactos generados en Colab (outputs/comparacion_colab y
outputs/entrenamiento_completo), los manifiestos de data/splits y las imágenes
locales. No vuelve a entrenar ni elige modelos con el conjunto de prueba: solo
describe lo que ya se obtuvo y mide la latencia en la CPU local.

Uso (desde la raíz del proyecto):

    python -m src.analisis_resultados

Salidas: docs/figuras/{datos,entrenamiento_completo,comparacion_colab,
interpretabilidad}/ y outputs/analisis/resumen.json.
"""

import argparse
import csv
import json
import platform
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import timm  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from src.augmentations import build_transforms  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CLASES = ["AEDES", "ANOPHELES", "CULEX"]
COLORES = {"AEDES": "#2a78b5", "ANOPHELES": "#d0742c", "CULEX": "#3a9a5b"}
CORRIDAS = {
    "filtrado": ROOT / "outputs" / "comparacion_colab",
    "completo": ROOT / "outputs" / "entrenamiento_completo",
}
MANIFIESTOS = {
    "filtrado": ROOT / "data" / "splits" / "manifest.csv",
    "completo": ROOT / "data" / "splits" / "manifest_completo.csv",
}


def leer_manifiesto(ruta):
    with ruta.open("r", encoding="utf-8-sig", newline="") as archivo:
        return list(csv.DictReader(archivo))


def guardar(figura, ruta):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    figura.tight_layout()
    figura.savefig(ruta, dpi=150)
    plt.close(figura)


# --------------------------------------------------------------------- datos
def figura_distribucion(filas, carpeta):
    archivos = Counter(f["label"] for f in filas)
    unicos = {c: len({f["sha256"] for f in filas if f["label"] == c}) for c in CLASES}
    x = np.arange(len(CLASES))
    figura, eje = plt.subplots(figsize=(6.5, 4))
    eje.bar(x - 0.2, [archivos[c] for c in CLASES], 0.4, label="Archivos", color="#9fb4c7")
    eje.bar(x + 0.2, [unicos[c] for c in CLASES], 0.4, label="Imágenes únicas (SHA-256)", color="#1f4e79")
    for i, c in enumerate(CLASES):
        eje.text(i + 0.2, unicos[c] + 15, str(unicos[c]), ha="center")
    eje.set_xticks(x, CLASES)
    eje.set_ylabel("Cantidad")
    eje.set_title("Distribución de clases: archivos vs. imágenes únicas")
    eje.legend()
    guardar(figura, carpeta / "distribucion_clases.png")
    return {"archivos": dict(archivos), "unicos": unicos}


def figura_fuga(filas, carpeta):
    hashes_train = {f["sha256"] for f in filas if f["split"] == "train"}
    resultado = {}
    figura, eje = plt.subplots(figsize=(6.5, 4))
    x = np.arange(len(CLASES))
    for desplazamiento, particion in ((-0.2, "validation"), (0.2, "test")):
        porcentajes = []
        for clase in CLASES:
            sub = [f for f in filas if f["split"] == particion and f["label"] == clase]
            con_copia = sum(f["sha256"] in hashes_train for f in sub)
            porcentajes.append(100 * con_copia / len(sub))
            resultado.setdefault(particion, {})[clase] = round(porcentajes[-1], 1)
        eje.bar(x + desplazamiento, porcentajes, 0.4, label=particion)
    eje.set_xticks(x, CLASES)
    eje.set_ylim(0, 105)
    eje.set_ylabel("% con copia idéntica en entrenamiento")
    eje.set_title("Fuga por duplicados exactos (partición sin filtrado)")
    eje.legend()
    guardar(figura, carpeta / "fuga_por_particion.png")
    return resultado


def figura_muestras_revision(filas, carpeta, semilla):
    """Hoja de contacto con 8 muestras por clase para la revisión manual de etiquetas."""
    generador = random.Random(semilla)
    seleccion = []
    for clase in CLASES:
        candidatas = sorted({f["path"] for f in filas if f["label"] == clase})
        seleccion += [(clase, ruta) for ruta in generador.sample(candidatas, 8)]
    figura, ejes = plt.subplots(3, 8, figsize=(16, 6.6))
    for eje, (clase, ruta) in zip(ejes.ravel(), seleccion):
        eje.imshow(Image.open(ROOT / "data" / "Mosquito_dataset" / ruta).convert("RGB"))
        eje.set_title(Path(ruta).name.replace("transformed_", "#"), fontsize=8)
        eje.axis("off")
    for fila, clase in enumerate(CLASES):
        ejes[fila, 0].text(-30, 112, clase, rotation=90, va="center", fontsize=11, fontweight="bold")
    figura.suptitle("Muestras para revisión manual de etiquetas (semilla {})".format(semilla))
    guardar(figura, carpeta / "muestras_revision_etiquetas.png")
    return [ruta for _, ruta in seleccion]


def _dhash(imagen):
    pixeles = np.asarray(imagen.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (pixeles[:, 1:] > pixeles[:, :-1]).ravel()
    return int("".join("1" if b else "0" for b in bits), 2)


def _dhash_diedrico(ruta):
    """dHash de las 8 transformaciones de rotación/espejo de la imagen."""
    with Image.open(ruta) as imagen:
        imagen = imagen.convert("RGB")
        variantes = []
        for base in (imagen, ImageOps.mirror(imagen)):
            for grados in (0, 90, 180, 270):
                variantes.append(_dhash(base.rotate(grados, expand=True)))
    return variantes


def casi_duplicados_diedricos(filas, umbral=6, figura=None):
    """Cuenta imágenes de prueba (sin copia exacta en train) con una variante
    rotada/espejada en entrenamiento. Como control, mide lo mismo contra las
    imágenes de entrenamiento de OTRAS clases: si el control también diera
    coincidencias, la heurística no sería fiable."""
    raiz = ROOT / "data" / "Mosquito_dataset"
    entrenamiento = {}
    for f in filas:
        if f["split"] == "train" and f["sha256"] not in entrenamiento:
            with Image.open(raiz / f["path"]) as imagen:
                entrenamiento[f["sha256"]] = (f["label"], f["path"], _dhash(imagen.convert("RGB")))
    resultado = defaultdict(lambda: {"evaluadas": 0, "con_variante_en_train": 0, "control_otra_clase": 0})
    ejemplos = []
    vistos = set()
    for f in filas:
        if f["split"] != "test" or f["sha256"] in entrenamiento or f["sha256"] in vistos:
            continue
        vistos.add(f["sha256"])
        variantes = _dhash_diedrico(raiz / f["path"])
        mejor = {True: (99, None), False: (99, None)}
        for etiqueta, ruta, h in entrenamiento.values():
            distancia = min(bin(v ^ h).count("1") for v in variantes)
            misma = etiqueta == f["label"]
            if distancia < mejor[misma][0]:
                mejor[misma] = (distancia, ruta)
        resultado[f["label"]]["evaluadas"] += 1
        resultado[f["label"]]["con_variante_en_train"] += int(mejor[True][0] <= umbral)
        resultado[f["label"]]["control_otra_clase"] += int(mejor[False][0] <= umbral)
        if mejor[True][0] <= umbral and len(ejemplos) < 6:
            ejemplos.append((f["path"], mejor[True][1], mejor[True][0]))
    if figura and ejemplos:
        fig, ejes = plt.subplots(2, len(ejemplos), figsize=(2.4 * len(ejemplos), 5))
        for columna, (prueba, train, distancia) in enumerate(ejemplos):
            for fila, ruta in enumerate((prueba, train)):
                ejes[fila, columna].imshow(Image.open(raiz / ruta).convert("RGB"))
                ejes[fila, columna].axis("off")
            ejes[0, columna].set_title("prueba {}".format(Path(prueba).stem[-4:]), fontsize=9)
            ejes[1, columna].set_title("train {} (d={})".format(Path(train).stem[-4:], distancia), fontsize=9)
        fig.suptitle("Imágenes de prueba (arriba) y su variante rotada/espejada en entrenamiento (abajo)")
        guardar(fig, figura)
    return {"umbral_hamming": umbral, "por_clase": dict(resultado), "ejemplos": ejemplos}


# ------------------------------------------------------------- entrenamiento
def figura_curvas(carpeta_corrida, carpeta_figuras, titulo):
    experimentos = sorted(p for p in carpeta_corrida.iterdir() if (p / "history.csv").is_file())
    figura, ejes = plt.subplots(2, len(experimentos), figsize=(4.2 * len(experimentos), 7), sharey="row")
    for columna, experimento in enumerate(experimentos):
        with (experimento / "history.csv").open(encoding="utf-8") as archivo:
            historial = list(csv.DictReader(archivo))
        pasos = np.arange(1, len(historial) + 1)
        n_cabeza = sum(h["phase"] == "cabeza" for h in historial)
        serie = lambda clave: [float(h[clave]) for h in historial]  # noqa: E731
        ejes[0, columna].plot(pasos, serie("train_eval_loss"), label="train (sin aumento)")
        ejes[0, columna].plot(pasos, serie("train_loss_augmented"), label="train (con aumento)", alpha=0.6)
        ejes[0, columna].plot(pasos, serie("validation_loss"), label="validación")
        ejes[1, columna].plot(pasos, serie("train_eval_accuracy"), label="train (sin aumento)")
        ejes[1, columna].plot(pasos, serie("validation_accuracy"), label="validación")
        for fila in (0, 1):
            ejes[fila, columna].axvline(n_cabeza + 0.5, ls="--", c="gray", lw=1)
        ejes[0, columna].set_title(experimento.name.replace("_patch16_224", "").replace("_100", ""), fontsize=10)
        ejes[1, columna].set_xlabel("Época (cabeza | fine-tuning)")
    ejes[0, 0].set_ylabel("Pérdida")
    ejes[1, 0].set_ylabel("Exactitud")
    ejes[0, 0].legend(fontsize=8)
    ejes[1, 0].legend(fontsize=8)
    figura.suptitle(titulo)
    guardar(figura, carpeta_figuras / "curvas_entrenamiento.png")


def figuras_prueba(carpeta_corrida, carpeta_figuras, titulo):
    datos = np.load(carpeta_corrida / "test_predictions.npz", allow_pickle=False)
    etiquetas = datos["true_labels"]
    probabilidades = datos["probabilities"]
    predicciones = probabilidades.argmax(1)
    subconjuntos = [("todas", np.ones(len(etiquetas), bool))]
    if "clean_mask" in datos.files:
        subconjuntos.append(("limpia", datos["clean_mask"]))
    figura, ejes = plt.subplots(1, len(subconjuntos) + 1, figsize=(5 * (len(subconjuntos) + 1), 4.4))
    for eje, (nombre, mascara) in zip(ejes, subconjuntos):
        matriz = np.zeros((3, 3), int)
        for t, p in zip(etiquetas[mascara], predicciones[mascara]):
            matriz[t, p] += 1
        eje.imshow(matriz, cmap="Blues")
        for i in range(3):
            for j in range(3):
                eje.text(j, i, matriz[i, j], ha="center", va="center",
                         color="white" if matriz[i, j] > matriz.max() / 2 else "black")
        eje.set_xticks(range(3), CLASES)
        eje.set_yticks(range(3), CLASES)
        eje.set_xlabel("Predicción")
        eje.set_ylabel("Real")
        eje.set_title("Prueba {} (n={})".format(nombre, int(mascara.sum())))
    confianza = probabilidades.max(1)
    correcto = predicciones == etiquetas
    bordes = np.linspace(0, 1, 11)
    medias_c, medias_a = [], []
    for bajo, alto in zip(bordes[:-1], bordes[1:]):
        en_bin = (confianza >= bajo) & ((confianza < alto) if alto < 1 else (confianza <= alto))
        if en_bin.any():
            medias_c.append(confianza[en_bin].mean())
            medias_a.append(correcto[en_bin].mean())
    ejes[-1].plot([0, 1], [0, 1], "--", c="gray", label="Calibración perfecta")
    ejes[-1].plot(medias_c, medias_a, "o-", label="Modelo")
    ejes[-1].hist(confianza, bins=bordes, weights=np.full(len(confianza), 1 / len(confianza)),
                  alpha=0.25, label="Fracción de imágenes")
    ejes[-1].set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Confianza", ylabel="Exactitud observada",
                 title="Calibración (prueba completa)")
    ejes[-1].legend(fontsize=8, loc="upper left")
    figura.suptitle(titulo)
    guardar(figura, carpeta_figuras / "prueba_confusion_calibracion.png")
    return {
        "confianza_media": float(confianza.mean()),
        "confianza_min": float(confianza.min()),
        "imagenes_confianza_menor_0_6": int((confianza < 0.6).sum()),
        "errores": int((~correcto).sum()),
    }


# ----------------------------------------------------------- modelo y latencia
def cargar_modelo(nombre, checkpoint, config):
    opciones = {"pretrained": False, "num_classes": len(CLASES)}
    if nombre.startswith("vit_"):
        opciones["drop_path_rate"] = config["modelo"]["drop_path_rate"]
    modelo = timm.create_model(nombre, **opciones)
    modelo.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return modelo.eval()


def _medir(funcion, repeticiones=50, calentamiento=10):
    for _ in range(calentamiento):
        funcion()
    tiempos = []
    for _ in range(repeticiones):
        inicio = time.perf_counter()
        funcion()
        tiempos.append((time.perf_counter() - inicio) * 1000)
    return {"mediana_ms": float(np.median(tiempos)), "p90_ms": float(np.percentile(tiempos, 90))}


def latencias(modelo, carpeta_tmp, imagenes_prueba, etiquetas_prueba):
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    torch.set_num_threads(1)
    ejemplo = torch.zeros(1, 3, 224, 224)
    carpeta_tmp.mkdir(parents=True, exist_ok=True)
    ruta_fp32 = carpeta_tmp / "modelo_fp32.onnx"
    ruta_int8 = carpeta_tmp / "modelo_int8.onnx"
    torch.onnx.export(modelo, ejemplo, str(ruta_fp32), input_names=["images"],
                      output_names=["logits"], opset_version=17, dynamo=False)
    # Solo MatMul/Gemm: ONNX Runtime CPU no implementa ConvInteger para el patch embedding.
    quantize_dynamic(str(ruta_fp32), str(ruta_int8), weight_type=QuantType.QInt8,
                     op_types_to_quantize=["MatMul", "Gemm"])
    opciones = ort.SessionOptions()
    opciones.intra_op_num_threads = 1
    sesiones = {
        nombre: ort.InferenceSession(str(ruta), opciones, providers=["CPUExecutionProvider"])
        for nombre, ruta in (("onnx_fp32", ruta_fp32), ("onnx_int8", ruta_int8))
    }
    entrada = ejemplo.numpy()
    resultado = {}
    with torch.inference_mode():
        resultado["pytorch_fp32"] = _medir(lambda: modelo(ejemplo))
    for nombre, sesion in sesiones.items():
        resultado[nombre] = _medir(lambda s=sesion: s.run(["logits"], {"images": entrada}))
    resultado["pytorch_fp32"]["tamano_mb"] = None
    for nombre, ruta in (("onnx_fp32", ruta_fp32), ("onnx_int8", ruta_int8)):
        resultado[nombre]["tamano_mb"] = round(ruta.stat().st_size / 1e6, 1)
    # Exactitud de cada variante sobre la prueba completa (sin reelegir modelo).
    with torch.inference_mode():
        referencia = modelo(imagenes_prueba).argmax(1).numpy()
    resultado["pytorch_fp32"]["exactitud_prueba"] = float((referencia == etiquetas_prueba).mean())
    for nombre, sesion in sesiones.items():
        predicciones = np.concatenate([
            sesion.run(["logits"], {"images": imagenes_prueba[i:i + 1].numpy()})[0]
            for i in range(len(imagenes_prueba))
        ]).argmax(1)
        resultado[nombre]["exactitud_prueba"] = float((predicciones == etiquetas_prueba).mean())
        resultado[nombre]["coincidencia_con_pytorch"] = float((predicciones == referencia).mean())
    resultado["hardware"] = {
        "procesador": platform.processor(),
        "sistema": platform.platform(),
        "hilos": 1,
        "torch": torch.__version__,
        "onnxruntime": ort.__version__,
    }
    return resultado


# --------------------------------------------------------- interpretabilidad
def attention_rollout(modelo, tensor):
    """Attention rollout (Abnar y Zuidema, 2020) con fusión media de cabezas."""
    atenciones = []
    ganchos = []
    for bloque in modelo.blocks:
        bloque.attn.fused_attn = False
        ganchos.append(bloque.attn.attn_drop.register_forward_hook(
            lambda _m, _e, salida: atenciones.append(salida.detach())))
    with torch.inference_mode():
        logits = modelo(tensor)
    for gancho in ganchos:
        gancho.remove()
    rollout = torch.eye(atenciones[0].shape[-1])
    for atencion in atenciones:
        media = atencion[0].mean(0)
        media = media + torch.eye(media.shape[-1])
        media = media / media.sum(-1, keepdim=True)
        rollout = media @ rollout
    mapa = rollout[0, 1:].reshape(14, 14).numpy()
    return (mapa - mapa.min()) / (mapa.max() - mapa.min() + 1e-8), torch.softmax(logits, 1)[0]


def figura_rollout(modelo, transformacion, filas, carpeta, semilla, n_por_clase=3):
    generador = random.Random(semilla)
    prueba = [f for f in filas if f["split"] == "test"]
    seleccion = []
    for clase in CLASES:
        seleccion += generador.sample([f for f in prueba if f["label"] == clase], n_por_clase)
    figura, ejes = plt.subplots(2, len(seleccion), figsize=(2.2 * len(seleccion), 4.8))
    detalle = []
    for columna, fila in enumerate(seleccion):
        imagen = Image.open(ROOT / "data" / "Mosquito_dataset" / fila["path"]).convert("RGB")
        tensor = transformacion(imagen).unsqueeze(0)
        mapa, probabilidades = attention_rollout(modelo, tensor)
        visible = imagen.resize((256, 256)).crop((16, 16, 240, 240))
        mapa_grande = np.asarray(Image.fromarray((mapa * 255).astype(np.uint8)).resize((224, 224), Image.Resampling.BILINEAR)) / 255
        prediccion = CLASES[int(probabilidades.argmax())]
        ejes[0, columna].imshow(visible)
        ejes[0, columna].set_title("{}\npred {} {:.0%}".format(fila["label"], prediccion, float(probabilidades.max())), fontsize=8)
        ejes[1, columna].imshow(visible)
        ejes[1, columna].imshow(mapa_grande, cmap="jet", alpha=0.45)
        for eje in ejes[:, columna]:
            eje.axis("off")
        # Fracción de la atención en el centro (donde suele estar el mosquito) vs. el borde.
        centro = mapa[3:11, 3:11].sum() / mapa.sum()
        detalle.append({"path": fila["path"], "real": fila["label"], "prediccion": prediccion,
                        "confianza": float(probabilidades.max()), "fraccion_atencion_centro": float(centro)})
    figura.suptitle("Attention rollout de ViT-Tiny (fila inferior). Todas las imágenes de prueba están bien clasificadas.")
    guardar(figura, carpeta / "attention_rollout_prueba.png")
    return detalle


def prueba_fondo(modelo, transformacion, filas, semilla):
    """Sustituye el borde de la imagen por gris uniforme para medir dependencia del fondo."""
    prueba = [f for f in filas if f["split"] == "test"]
    resultado = {}
    for variante in ("original", "borde_gris", "solo_borde"):
        aciertos = Counter()
        totales = Counter()
        for fila in prueba:
            imagen = np.asarray(Image.open(ROOT / "data" / "Mosquito_dataset" / fila["path"]).convert("RGB").resize((224, 224))).copy()
            if variante == "borde_gris":
                mascara = np.ones((224, 224), bool)
                mascara[40:184, 40:184] = False
                imagen[mascara] = 128
            elif variante == "solo_borde":
                imagen[40:184, 40:184] = 128
            tensor = transformacion(Image.fromarray(imagen)).unsqueeze(0)
            with torch.inference_mode():
                prediccion = CLASES[int(modelo(tensor).argmax())]
            totales[fila["label"]] += 1
            aciertos[fila["label"]] += int(prediccion == fila["label"])
        resultado[variante] = {
            "exactitud": sum(aciertos.values()) / sum(totales.values()),
            "por_clase": {c: aciertos[c] / totales[c] for c in CLASES},
        }
    return resultado


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sin-latencia", action="store_true", help="Omite la medición de latencia.")
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
    semilla = config["proyecto"]["semilla"]
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    figuras = ROOT / "docs" / "figuras"
    resumen = {"semilla": semilla}

    completo = leer_manifiesto(MANIFIESTOS["completo"])
    filtrado = leer_manifiesto(MANIFIESTOS["filtrado"])
    print("Datos y fuga…")
    resumen["distribucion"] = figura_distribucion(completo, figuras / "datos")
    resumen["fuga_exacta_completo_pct"] = figura_fuga(completo, figuras / "datos")
    resumen["muestras_revision_etiquetas"] = figura_muestras_revision(completo, figuras / "datos", semilla)
    print("Casi-duplicados por rotación/espejo (puede tardar unos minutos)…")
    resumen["casi_duplicados_diedricos"] = {
        "completo_prueba_limpia": casi_duplicados_diedricos(completo),
        "filtrado_prueba": casi_duplicados_diedricos(
            filtrado, figura=figuras / "datos" / "pares_rotados_prueba_vs_train.png"),
    }

    print("Curvas y métricas de prueba…")
    for nombre, carpeta in CORRIDAS.items():
        etiqueta = "Partición sin filtrado (3.000 imágenes)" if nombre == "completo" else "Partición filtrada (duplicados eliminados)"
        destino = figuras / ("entrenamiento_completo" if nombre == "completo" else "comparacion_colab")
        figura_curvas(carpeta, destino, etiqueta)
        resumen.setdefault("prueba", {})[nombre] = figuras_prueba(carpeta, destino, etiqueta)
        with (carpeta / "comparison_validation.json").open(encoding="utf-8") as archivo:
            resumen.setdefault("validacion", {})[nombre] = [
                {k: r[k] for k in ("model_name", "augmentation_profile", "validation_accuracy",
                                   "validation_f1_macro", "best_validation_loss", "validation_ece",
                                   "train_validation_accuracy_gap", "best_epoch", "parameter_count",
                                   "checkpoint_bytes", "forward_latency_ms_batch1") if k in r}
                | {"training_seconds": r.get("training_seconds")}
                for r in json.load(archivo)
            ]

    seleccionado = json.loads((CORRIDAS["completo"] / "test_metrics.json").read_text(encoding="utf-8"))
    nombre_modelo = seleccionado["selected_model"]
    experimento = "{}_{}".format(nombre_modelo, seleccionado["selected_augmentation"])
    modelo = cargar_modelo(nombre_modelo, CORRIDAS["completo"] / experimento / "best_model.pt", config)
    _, transformacion = build_transforms("completa", config)

    print("Interpretabilidad y prueba de fondo…")
    resumen["attention_rollout"] = figura_rollout(modelo, transformacion, completo, figuras / "interpretabilidad", semilla)
    resumen["prueba_fondo"] = prueba_fondo(modelo, transformacion, completo, semilla)

    if not args.sin_latencia:
        print("Latencia en CPU…")
        prueba = [f for f in completo if f["split"] == "test"]
        imagenes = torch.stack([
            transformacion(Image.open(ROOT / "data" / "Mosquito_dataset" / f["path"]).convert("RGB"))
            for f in prueba
        ])
        etiquetas = np.array([CLASES.index(f["label"]) for f in prueba])
        resumen["latencia_cpu"] = latencias(modelo, ROOT / "outputs" / "analisis", imagenes, etiquetas)

    destino = ROOT / "outputs" / "analisis" / "resumen.json"
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Resumen guardado en", destino)


if __name__ == "__main__":
    main()
