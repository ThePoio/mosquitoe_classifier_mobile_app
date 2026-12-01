import * as ort from "onnxruntime-web";
import "./style.css";

const MODEL_URL = "./models/mosquito_classifier.onnx";
const CLASS_NAMES = ["Aedes", "Anopheles", "Culex"];
const CONFIDENCE_THRESHOLD = 0.6;
const IMAGE_SIZE = 224;
const RESIZE_SIZE = 256;
const IMAGE_MEAN = [0.485, 0.456, 0.406];
const IMAGE_STD = [0.229, 0.224, 0.225];

const photoInput = document.querySelector("#photo-input");
const photoPreview = document.querySelector("#photo-preview");
const cameraPreview = document.querySelector("#camera-preview");
const previewFrame = document.querySelector("#preview-frame");
const previewPlaceholder = document.querySelector("#preview-placeholder");
const classifyPhotoButton = document.querySelector("#classify-photo");
const startCameraButton = document.querySelector("#start-camera");
const stopCameraButton = document.querySelector("#stop-camera");
const resultCard = document.querySelector("#result-card");
const resultSummary = document.querySelector("#result-summary");
const confidencePill = document.querySelector("#confidence-pill");
const probabilityList = document.querySelector("#probability-list");
const appStatus = document.querySelector("#app-status");

ort.env.wasm.numThreads = 1;

let session;
let photoUrl;
let cameraStream;
let cameraRunning = false;
let inferenceRunning = false;

function setStatus(message, isError = false) {
  appStatus.textContent = message;
  appStatus.classList.toggle("status-error", isError);
}

function preprocessImage(image) {
  const width = image.videoWidth || image.naturalWidth || image.width;
  const height = image.videoHeight || image.naturalHeight || image.height;
  if (!width || !height) {
    throw new Error("No se pudo leer la imagen. Intenta elegir otra foto.");
  }

  // Igual que validación: Resize(256) del lado corto + CenterCrop(224).
  // El recorte central de 224 px tras escalar equivale a un recorte de
  // 224 / escala px en la imagen original.
  const scale = RESIZE_SIZE / Math.min(width, height);
  const cropWidth = IMAGE_SIZE / scale;
  const cropHeight = IMAGE_SIZE / scale;
  const sourceX = (width - cropWidth) / 2;
  const sourceY = (height - cropHeight) / 2;
  const canvas = document.createElement("canvas");
  canvas.width = IMAGE_SIZE;
  canvas.height = IMAGE_SIZE;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (!context) {
    throw new Error("Este navegador no permite procesar la imagen.");
  }

  context.imageSmoothingEnabled = true;
  context.imageSmoothingQuality = "high";
  context.drawImage(
    image,
    sourceX,
    sourceY,
    cropWidth,
    cropHeight,
    0,
    0,
    IMAGE_SIZE,
    IMAGE_SIZE,
  );
  const pixels = context.getImageData(0, 0, IMAGE_SIZE, IMAGE_SIZE).data;
  const tensorData = new Float32Array(3 * IMAGE_SIZE * IMAGE_SIZE);
  const planeSize = IMAGE_SIZE * IMAGE_SIZE;
  for (let pixel = 0; pixel < planeSize; pixel += 1) {
    for (let channel = 0; channel < 3; channel += 1) {
      const value = pixels[pixel * 4 + channel] / 255;
      tensorData[channel * planeSize + pixel] =
        (value - IMAGE_MEAN[channel]) / IMAGE_STD[channel];
    }
  }
  return new ort.Tensor("float32", tensorData, [1, 3, IMAGE_SIZE, IMAGE_SIZE]);
}

function softmax(logits) {
  const maxLogit = Math.max(...logits);
  const values = logits.map((value) => Math.exp(value - maxLogit));
  const total = values.reduce((sum, value) => sum + value, 0);
  return values.map((value) => value / total);
}

async function classify(image) {
  if (!session) {
    throw new Error("El modelo todavía no está disponible.");
  }
  const { logits } = await session.run({ images: preprocessImage(image) });
  const probabilities = softmax(Array.from(logits.data));
  if (probabilities.length !== CLASS_NAMES.length) {
    throw new Error("La salida del modelo no coincide con las tres clases esperadas.");
  }
  return probabilities;
}

function showResult(probabilities) {
  const bestIndex = probabilities.indexOf(Math.max(...probabilities));
  const confidence = probabilities[bestIndex];
  resultSummary.textContent =
    confidence < CONFIDENCE_THRESHOLD
      ? `Resultado más probable: ${CLASS_NAMES[bestIndex]}. La confianza es baja; revisa la imagen con una persona experta.`
      : `Resultado más probable: ${CLASS_NAMES[bestIndex]}. Esta estimación no es una identificación confirmada.`;
  confidencePill.textContent = `${Math.round(confidence * 100)}%`;
  confidencePill.classList.toggle("confidence-low", confidence < CONFIDENCE_THRESHOLD);
  probabilityList.replaceChildren();

  CLASS_NAMES.forEach((name, index) => {
    const item = document.createElement("li");
    item.className = "probability-item";
    const label = document.createElement("span");
    label.textContent = name;
    const value = document.createElement("span");
    value.className = "probability-value";
    value.textContent = `${Math.round(probabilities[index] * 100)}%`;
    const track = document.createElement("div");
    track.className = "probability-track";
    track.setAttribute("aria-label", `${name}: ${value.textContent}`);
    const bar = document.createElement("div");
    bar.className = "probability-bar";
    bar.style.width = value.textContent;
    track.append(bar);
    item.append(label, value, track);
    probabilityList.append(item);
  });
  resultCard.hidden = false;
}

async function loadModel() {
  setStatus("Cargando el modelo de clasificación en el dispositivo…");
  try {
    // "no-cache" revalida con el servidor (304 si no cambió) en vez de descargar 22 MB cada vez.
    const response = await fetch(MODEL_URL, { cache: "no-cache" });
    if (!response.ok) {
      throw new Error(`El servidor respondió HTTP ${response.status} al buscar el modelo.`);
    }
    if (response.headers.get("content-type")?.includes("text/html")) {
      throw new Error(
        "Se recibió una página HTML en vez del modelo ONNX. Revisa app/public/models/mosquito_classifier.onnx y borra los datos locales del sitio.",
      );
    }
    const modelData = await response.arrayBuffer();
    if (!modelData.byteLength) {
      throw new Error("El archivo ONNX está vacío.");
    }
    session = await ort.InferenceSession.create(modelData, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    classifyPhotoButton.disabled = !photoInput.files?.length;
    startCameraButton.disabled = false;
    setStatus("Modelo listo. Las imágenes se analizan localmente.");
  } catch (error) {
    console.error("No se pudo cargar el modelo ONNX.", error);
    const detail = error.message || String(error);
    if (/no available backend|expected magic word|WebAssembly\.instantiate/i.test(detail)) {
      setStatus(
        "ONNX Runtime no pudo cargar su archivo WebAssembly. Publica toda la carpeta app/dist (incluido assets/*.wasm) bajo la misma ruta; no abras index.html directamente. Si sigue fallando, borra los datos del sitio y recarga.",
        true,
      );
    } else {
      setStatus(`No se pudo cargar el modelo local: ${detail}`, true);
    }
  }
}

photoInput.addEventListener("change", () => {
  const file = photoInput.files?.[0];
  if (!file) {
    return;
  }
  if (cameraStream) {
    stopCamera();
  }
  if (photoUrl) {
    URL.revokeObjectURL(photoUrl);
  }
  photoUrl = URL.createObjectURL(file);
  photoPreview.src = photoUrl;
  photoPreview.hidden = false;
  cameraPreview.hidden = true;
  previewPlaceholder.hidden = true;
  previewFrame.hidden = false;
  resultCard.hidden = true;
  setStatus(
    "Preparando la foto…",
  );
  classifyPhotoButton.disabled = true;
  photoPreview.decode().then(
    () => {
      classifyPhotoButton.disabled = !session;
      setStatus(
        session
          ? "Foto lista. Pulsa «Clasificar foto» para analizarla."
          : "Foto lista; esperando a que el modelo esté disponible.",
      );
    },
    (error) => {
      console.error("No se pudo cargar la foto seleccionada.", error);
      setStatus("No se pudo abrir la foto. Intenta elegir otra imagen.", true);
    },
  );
});

classifyPhotoButton.addEventListener("click", async () => {
  if (!photoPreview.src || !session) {
    return;
  }
  classifyPhotoButton.disabled = true;
  setStatus("Analizando la foto…");
  try {
    showResult(await classify(photoPreview));
    setStatus("Análisis terminado.");
  } catch (error) {
    console.error("Falló la clasificación de la foto.", error);
    setStatus(error.message || "No se pudo clasificar la foto.", true);
  } finally {
    classifyPhotoButton.disabled = !photoInput.files?.length || !session;
  }
});

async function runLiveInference() {
  while (cameraRunning && cameraPreview.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
    const startedAt = performance.now();
    if (!inferenceRunning) {
      inferenceRunning = true;
      try {
        showResult(await classify(cameraPreview));
        setStatus("Cámara en vivo: análisis local activo.");
      } catch (error) {
        console.error("Falló la inferencia de cámara.", error);
        setStatus(error.message || "No se pudo analizar el fotograma.", true);
        stopCamera();
        return;
      } finally {
        inferenceRunning = false;
      }
    }
    const wait = Math.max(0, 850 - (performance.now() - startedAt));
    await new Promise((resolve) => window.setTimeout(resolve, wait));
  }
}

startCameraButton.addEventListener("click", async () => {
  if (!navigator.mediaDevices?.getUserMedia) {
    setStatus("Este navegador no permite usar la cámara. Prueba con HTTPS en un navegador actualizado.", true);
    return;
  }
  startCameraButton.disabled = true;
  setStatus("Solicitando acceso a la cámara…");
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: "environment" } },
    });
    cameraPreview.srcObject = cameraStream;
    cameraPreview.hidden = false;
    photoPreview.hidden = true;
    previewPlaceholder.hidden = true;
    previewFrame.hidden = false;
    resultCard.hidden = true;
    await cameraPreview.play();
    cameraRunning = true;
    stopCameraButton.hidden = false;
    setStatus("Cámara activa. Analizando fotogramas en este dispositivo.");
    runLiveInference();
  } catch (error) {
    console.error("No se pudo iniciar la cámara.", error);
    stopCamera();
    setStatus(
      error.name === "NotAllowedError"
        ? "No se concedió permiso para usar la cámara. Permite el acceso en el navegador e inténtalo de nuevo."
        : "No se pudo iniciar la cámara. Comprueba los permisos, que no esté en uso y que la página use HTTPS.",
      true,
    );
  }
});

function stopCamera() {
  cameraRunning = false;
  if (cameraStream) {
    cameraStream.getTracks().forEach((track) => track.stop());
    cameraStream = undefined;
  }
  cameraPreview.srcObject = null;
  cameraPreview.hidden = true;
  stopCameraButton.hidden = true;
  startCameraButton.disabled = !session;
}

stopCameraButton.addEventListener("click", () => {
  stopCamera();
  setStatus("Cámara detenida.");
});

window.addEventListener("pagehide", () => {
  stopCamera();
  if (photoUrl) {
    URL.revokeObjectURL(photoUrl);
  }
});

if ("serviceWorker" in navigator && import.meta.env.DEV) {
  // En desarrollo, un service worker en caché serviría versiones viejas de src/*.js.
  navigator.serviceWorker.getRegistrations().then((registrations) => {
    registrations.forEach((registration) => registration.unregister());
  });
} else if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker
      .register("./service-worker.js", { updateViaCache: "none" })
      .catch((error) => {
        console.error("No se pudo registrar el service worker.", error);
      });
  });
}

loadModel();
