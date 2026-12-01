"""Entrenamiento y comparacion de modelos en train/validation."""

import copy
import csv
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import timm
import torch
import yaml
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.augmentations import build_transforms


def load_config(config_path):
    with Path(config_path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def _read_manifest(manifest_path, dataset_root):
    required = {"path", "label", "split", "sha256"}
    rows = []
    with Path(manifest_path).open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("El manifiesto debe incluir: " + ", ".join(sorted(required)))
        for row in reader:
            path = Path(dataset_root) / Path(row["path"])
            if not path.is_file():
                raise FileNotFoundError("No se encuentra una imagen del manifiesto: " + str(path))
            if row["split"] not in ("train", "validation", "test"):
                raise ValueError("Particion desconocida en el manifiesto: " + row["split"])
            rows.append({**row, "absolute_path": path})
    if not rows:
        raise ValueError("El manifiesto no contiene imagenes.")
    return rows


class MosquitoDataset(Dataset):
    def __init__(self, rows, split, transform, class_names, deduplicate=True):
        selected = [row for row in rows if row["split"] == split]
        if deduplicate:
            seen_hashes = set()
            unique_rows = []
            for row in selected:
                if row["sha256"] not in seen_hashes:
                    seen_hashes.add(row["sha256"])
                    unique_rows.append(row)
            selected = unique_rows
        self.rows = selected
        self.transform = transform
        self.class_to_index = {name: index for index, name in enumerate(class_names)}
        unknown = sorted({row["label"] for row in selected} - set(self.class_to_index))
        if unknown:
            raise ValueError("Etiquetas fuera de config.yaml: " + ", ".join(unknown))
        self.labels = [self.class_to_index[row["label"]] for row in selected]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(row["absolute_path"]) as image:
            image = image.convert("RGB")
        return self.transform(image), self.labels[index]


def unique_counts_by_class(rows, split, class_names):
    unique = {class_name: set() for class_name in class_names}
    for row in rows:
        if row["split"] == split:
            unique[row["label"]].add(row["sha256"])
    return {class_name: len(hashes) for class_name, hashes in unique.items()}


def _worker_seed(worker_id):
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _make_loaders(rows, config, profile, device):
    train_transform, eval_transform = build_transforms(profile, config)
    class_names = config["proyecto"]["clases"]
    train_dataset = MosquitoDataset(rows, "train", train_transform, class_names)
    train_eval_dataset = MosquitoDataset(rows, "train", eval_transform, class_names)
    validation_dataset = MosquitoDataset(rows, "validation", eval_transform, class_names)
    if not train_dataset or not validation_dataset:
        raise ValueError("Train y validation deben contener imagenes unicas.")

    class_counts = Counter(train_dataset.labels)
    missing_classes = [
        index
        for index in range(len(class_names))
        if class_counts.get(index, 0) == 0
    ]
    if missing_classes:
        raise ValueError("Train no contiene todas las clases unicas.")
    sample_weights = [1.0 / class_counts[label] for label in train_dataset.labels]
    samples_per_epoch = max(class_counts.values()) * len(class_counts)
    sampler_generator = torch.Generator().manual_seed(config["proyecto"]["semilla"])
    sampler = WeightedRandomSampler(
        sample_weights,
        num_samples=samples_per_epoch,
        replacement=True,
        generator=sampler_generator,
    )
    training = config["entrenamiento"]
    workers = training["num_workers"]
    common = {
        "batch_size": training["batch_size"],
        "num_workers": workers,
        "pin_memory": bool(training["pin_memory"] and device.type == "cuda"),
        "worker_init_fn": _worker_seed,
        "persistent_workers": workers > 0,
    }
    train_loader = DataLoader(
        train_dataset,
        sampler=sampler,
        generator=torch.Generator().manual_seed(config["proyecto"]["semilla"]),
        **common
    )
    train_eval_loader = DataLoader(
        train_eval_dataset,
        shuffle=False,
        generator=torch.Generator().manual_seed(config["proyecto"]["semilla"]),
        **common
    )
    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        generator=torch.Generator().manual_seed(config["proyecto"]["semilla"]),
        **common
    )
    return train_loader, train_eval_loader, validation_loader


def _create_model(model_name, config, pretrained=True):
    model_options = {
        "pretrained": pretrained,
        "num_classes": len(config["proyecto"]["clases"]),
    }
    if model_name == "vit_tiny_patch16_224":
        model_options["drop_path_rate"] = config["modelo"]["drop_path_rate"]
    return timm.create_model(model_name, **model_options)


def _set_head_only(model):
    for parameter in model.parameters():
        parameter.requires_grad = False
    classifier = model.get_classifier()
    for parameter in classifier.parameters():
        parameter.requires_grad = True


def _set_finetuning_optimizer(model, config):
    classifier = model.get_classifier()
    head_parameters = list(classifier.parameters())
    head_ids = {id(parameter) for parameter in head_parameters}
    backbone_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in head_ids
    ]
    training = config["entrenamiento"]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_parameters, "lr": training["learning_rate_backbone"]},
            {"params": head_parameters, "lr": training["learning_rate_cabeza"]},
        ],
        weight_decay=training["weight_decay"],
    )
    return optimizer


def _classification_metrics(true_labels, probabilities, class_names):
    number_of_classes = len(class_names)
    predictions = probabilities.argmax(axis=1)
    confusion = np.zeros((number_of_classes, number_of_classes), dtype=np.int64)
    for true_label, prediction in zip(true_labels, predictions):
        confusion[int(true_label), int(prediction)] += 1

    per_class = {}
    f1_values = []
    for index, class_name in enumerate(class_names):
        true_positive = int(confusion[index, index])
        false_positive = int(confusion[:, index].sum()) - true_positive
        false_negative = int(confusion[index, :].sum()) - true_positive
        precision = true_positive / max(true_positive + false_positive, 1)
        recall = true_positive / max(true_positive + false_negative, 1)
        f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
        per_class[class_name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(confusion[index, :].sum()),
        }
        f1_values.append(f1)

    confidences = probabilities.max(axis=1)
    correct = predictions == np.asarray(true_labels)
    expected_calibration_error = 0.0
    for lower in np.linspace(0.0, 1.0, 11)[:-1]:
        upper = lower + 0.1
        in_bin = (confidences >= lower) & (
            (confidences < upper) if upper < 1.0 else (confidences <= upper)
        )
        if in_bin.any():
            expected_calibration_error += (
                float(in_bin.mean())
                * abs(float(correct[in_bin].mean()) - float(confidences[in_bin].mean()))
            )
    return {
        "accuracy": float(np.trace(confusion) / max(confusion.sum(), 1)),
        "f1_macro": float(np.mean(f1_values)),
        "expected_calibration_error": expected_calibration_error,
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
    }


def _evaluate(model, loader, criterion, device, use_amp, class_names):
    model.eval()
    total_loss = 0.0
    true_labels = []
    probability_batches = []
    with torch.inference_mode():
        for inputs, labels in loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=use_amp
            ):
                logits = model(inputs)
                loss = criterion(logits, labels)
            total_loss += float(loss.item()) * labels.size(0)
            true_labels.extend(labels.cpu().tolist())
            probability_batches.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    if not true_labels:
        raise ValueError("No hay imagenes para evaluar.")
    probabilities = np.concatenate(probability_batches, axis=0)
    metrics = _classification_metrics(true_labels, probabilities, class_names)
    metrics["loss"] = total_loss / len(true_labels)
    return metrics, true_labels, probabilities


def _train_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    scaler,
    use_amp,
    mixup_config,
    freeze_batchnorm,
):
    model.train()
    if freeze_batchnorm:
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
    total_loss = 0.0
    total_images = 0
    correct = 0
    mixup_enabled = mixup_config["habilitado"]
    alpha = mixup_config["alpha"]
    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        apply_mixup = mixup_enabled and inputs.size(0) > 1
        if apply_mixup:
            mixing = float(np.random.beta(alpha, alpha))
            permutation = torch.randperm(inputs.size(0), device=device)
            mixed_inputs = mixing * inputs + (1.0 - mixing) * inputs[permutation]
            paired_labels = labels[permutation]
        else:
            mixed_inputs = inputs
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=use_amp
        ):
            logits = model(mixed_inputs)
            if apply_mixup:
                loss = mixing * criterion(logits, labels) + (1.0 - mixing) * criterion(
                    logits, paired_labels
                )
            else:
                loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        batch_size = labels.size(0)
        total_loss += float(loss.item()) * batch_size
        total_images += batch_size
        correct += int((logits.argmax(dim=1) == labels).sum().item())
    return {
        "loss": total_loss / max(total_images, 1),
        "accuracy": correct / max(total_images, 1),
    }


def _run_phase(
    model,
    train_loader,
    train_eval_loader,
    validation_loader,
    optimizer,
    scheduler,
    config,
    device,
    phase_name,
    checkpoint_path,
):
    training = config["entrenamiento"]
    epochs = (
        training["epocas_cabeza"]
        if phase_name == "cabeza"
        else training["epocas_finetuning"]
    )
    patience = training["paciencia_early_stopping"]
    use_amp = bool(training["precision_mixta"] and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = nn.CrossEntropyLoss(label_smoothing=training["label_smoothing"])
    history = []
    best_loss = math.inf
    best_state = None
    best_summary = None
    epochs_without_improvement = 0
    class_names = config["proyecto"]["clases"]

    for epoch in range(epochs):
        train_stats = _train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            scaler,
            use_amp,
            training["mixup"],
            freeze_batchnorm=(phase_name == "cabeza"),
        )
        if scheduler is not None:
            scheduler.step()
        train_eval, _, _ = _evaluate(
            model, train_eval_loader, criterion, device, use_amp, class_names
        )
        validation, _, _ = _evaluate(
            model, validation_loader, criterion, device, use_amp, class_names
        )
        row = {
            "phase": phase_name,
            "epoch": epoch + 1,
            "train_loss_augmented": train_stats["loss"],
            "train_accuracy_augmented": train_stats["accuracy"],
            "train_eval_loss": train_eval["loss"],
            "train_eval_accuracy": train_eval["accuracy"],
            "validation_loss": validation["loss"],
            "validation_accuracy": validation["accuracy"],
            "validation_f1_macro": validation["f1_macro"],
        }
        history.append(row)
        print(
            "{} epoch {}/{}: train_loss={:.4f}, val_loss={:.4f}, val_f1={:.4f}".format(
                phase_name,
                epoch + 1,
                epochs,
                train_stats["loss"],
                validation["loss"],
                validation["f1_macro"],
            )
        )
        if validation["loss"] < best_loss - 1e-6:
            best_loss = validation["loss"]
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, checkpoint_path)
            best_summary = {
                **row,
                "validation_metrics": validation,
                "train_eval_metrics": train_eval,
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print("Early stopping en fase {}.".format(phase_name))
                break

    if best_state is None:
        raise RuntimeError("La fase {} no produjo un checkpoint valido.".format(phase_name))
    model.load_state_dict(best_state)
    return history, best_summary


def _write_json(path, contents):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as file:
        json.dump(contents, file, ensure_ascii=False, indent=2)


def _write_history(path, history):
    if not history:
        return
    with Path(path).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def _measure_forward_latency_ms(model, device, use_amp, input_size):
    if device.type != "cuda":
        return None
    model.eval()
    sample = torch.zeros((1, 3, input_size, input_size), device=device)
    with torch.inference_mode():
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            for _ in range(10):
                model(sample)
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            for _ in range(50):
                model(sample)
            torch.cuda.synchronize(device)
    return (time.perf_counter() - start) * 1000.0 / 50.0


def _train_experiment(model_name, profile, rows, config, output_dir, device):
    seed = config["proyecto"]["semilla"]
    seed_everything(seed)
    experiment_dir = Path(output_dir) / "{}_{}".format(model_name, profile)
    experiment_dir.mkdir(parents=True, exist_ok=True)
    train_loader, train_eval_loader, validation_loader = _make_loaders(
        rows, config, profile, device
    )
    model = _create_model(
        model_name, config, pretrained=config["modelo"]["pretrained"]
    ).to(device)
    _set_head_only(model)
    head_optimizer = torch.optim.AdamW(
        model.get_classifier().parameters(),
        lr=config["entrenamiento"]["learning_rate_cabeza"],
        weight_decay=config["entrenamiento"]["weight_decay"],
    )
    head_history, head_best = _run_phase(
        model,
        train_loader,
        train_eval_loader,
        validation_loader,
        head_optimizer,
        None,
        config,
        device,
        "cabeza",
        experiment_dir / "best_head_phase.pt",
    )

    for parameter in model.parameters():
        parameter.requires_grad = True
    finetuning_optimizer = _set_finetuning_optimizer(model, config)
    total_epochs = config["entrenamiento"]["epocas_finetuning"]
    warmup_epochs = config["entrenamiento"]["warmup_epocas"]

    def warmup_cosine(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / max(warmup_epochs, 1)
        progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        finetuning_optimizer, lr_lambda=warmup_cosine
    )
    fine_history, fine_best = _run_phase(
        model,
        train_loader,
        train_eval_loader,
        validation_loader,
        finetuning_optimizer,
        scheduler,
        config,
        device,
        "finetuning",
        experiment_dir / "best_finetuning_phase.pt",
    )

    checkpoint_path = experiment_dir / "best_model.pt"
    torch.save(model.state_dict(), checkpoint_path)
    history = head_history + fine_history
    _write_history(experiment_dir / "history.csv", history)
    _write_json(experiment_dir / "config.json", config)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    unique_train = unique_counts_by_class(
        rows, "train", config["proyecto"]["clases"]
    )
    unique_validation = unique_counts_by_class(
        rows, "validation", config["proyecto"]["clases"]
    )
    best_train = fine_best["train_eval_metrics"]
    best_validation = fine_best["validation_metrics"]
    use_amp = bool(
        config["entrenamiento"]["precision_mixta"] and device.type == "cuda"
    )
    result = {
        "seed": seed,
        "model_name": model_name,
        "augmentation_profile": profile,
        "checkpoint": str(checkpoint_path),
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "parameter_count": parameter_count,
        "forward_latency_ms_batch1": _measure_forward_latency_ms(
            model, device, use_amp, config["datos"]["tamano_entrada"]
        ),
        "best_epoch": fine_best["epoch"],
        "best_validation_loss": fine_best["validation_loss"],
        "validation_accuracy": best_validation["accuracy"],
        "validation_f1_macro": best_validation["f1_macro"],
        "validation_ece": best_validation["expected_calibration_error"],
        "train_accuracy_at_best_epoch": best_train["accuracy"],
        "train_validation_accuracy_gap": best_train["accuracy"]
        - best_validation["accuracy"],
        "unique_train_by_class": unique_train,
        "unique_validation_by_class": unique_validation,
        "head_phase_best_validation_loss": head_best["validation_loss"],
    }
    _write_json(experiment_dir / "validation_metrics.json", result)
    return result


def run_experiments(config_path, manifest_path, dataset_root, output_dir):
    config = load_config(config_path)
    if config["a_comparar"]["seleccion"] != "f1_macro_validacion":
        raise ValueError("Criterio de seleccion no soportado en config.yaml.")
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            "La carpeta de salida ya contiene resultados; configura una ruta nueva: "
            + str(output_dir)
        )
    seed_everything(config["proyecto"]["semilla"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("Aviso: no se detecto GPU; el entrenamiento puede ser muy lento.")
    print("Dispositivo de entrenamiento: {}".format(device))
    rows = _read_manifest(manifest_path, dataset_root)
    model_names = config["a_comparar"]["modelos"]
    profiles = config["a_comparar"]["perfiles_aumento"]
    results = []
    for model_name in model_names:
        for profile in profiles:
            print("\nExperimento: {} / {}".format(model_name, profile))
            results.append(
                _train_experiment(
                    model_name, profile, rows, config, output_dir, device
                )
            )

    comparison = sorted(
        results,
        key=lambda result: (
            -result["validation_f1_macro"],
            result["best_validation_loss"],
            result["parameter_count"],
        ),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "comparison_validation.json", comparison)
    with (output_dir / "comparison_validation.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)
    print("\nMejor configuracion segun validation: {}".format(comparison[0]))
    return comparison


def evaluate_selected(
    config_path,
    manifest_path,
    dataset_root,
    output_dir,
    selected_experiment,
    figures_dir=None,
):
    output_dir = Path(output_dir)
    final_report_path = output_dir / "test_metrics.json"
    if final_report_path.exists():
        raise FileExistsError(
            "Ya existe test_metrics.json. La prueba se evalua una sola vez; "
            "no lo sobrescriba ni use test para elegir otro modelo."
        )
    config = load_config(config_path)
    rows = _read_manifest(manifest_path, dataset_root)
    class_names = config["proyecto"]["clases"]
    _, eval_transform = build_transforms("completa", config)
    test_dataset = MosquitoDataset(
        rows, "test", eval_transform, class_names, deduplicate=True
    )
    if not test_dataset:
        raise ValueError("La particion test no contiene imagenes unicas.")
    workers = config["entrenamiento"]["num_workers"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_loader = DataLoader(
        test_dataset,
        batch_size=config["entrenamiento"]["batch_size"],
        shuffle=False,
        num_workers=workers,
        pin_memory=bool(config["entrenamiento"]["pin_memory"] and device.type == "cuda"),
        worker_init_fn=_worker_seed,
        persistent_workers=workers > 0,
    )
    model = _create_model(
        selected_experiment["model_name"], config, pretrained=False
    ).to(device)
    checkpoint_path = Path(selected_experiment["checkpoint"])
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    use_amp = bool(config["entrenamiento"]["precision_mixta"] and device.type == "cuda")
    criterion = nn.CrossEntropyLoss(label_smoothing=config["entrenamiento"]["label_smoothing"])
    metrics, true_labels, probabilities = _evaluate(
        model, test_loader, criterion, device, use_amp, class_names
    )
    metrics.update(
        {
            "seed": config["proyecto"]["semilla"],
            "selected_model": selected_experiment["model_name"],
            "selected_augmentation": selected_experiment["augmentation_profile"],
            "unique_test_by_class": unique_counts_by_class(
                rows, "test", class_names
            ),
            "test_images_evaluated": len(test_dataset),
            "test_evaluated_once": True,
            "checkpoint": str(checkpoint_path),
        }
    )
    np.savez_compressed(
        output_dir / "test_predictions.npz",
        true_labels=np.asarray(true_labels, dtype=np.int64),
        probabilities=probabilities,
    )
    _write_json(final_report_path, metrics)
    _save_test_figures(
        figures_dir or output_dir,
        class_names,
        true_labels,
        probabilities,
        metrics,
    )
    print("Metricas finales de test: {}".format(metrics))
    return metrics


def _save_test_figures(output_dir, class_names, true_labels, probabilities, metrics):
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    confusion = np.asarray(metrics["confusion_matrix"])
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(confusion, cmap="Blues")
    axis.set(
        xticks=range(len(class_names)),
        yticks=range(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Prediccion",
        ylabel="Etiqueta real",
        title="Matriz de confusion: conjunto test",
    )
    for row in range(len(class_names)):
        for column in range(len(class_names)):
            axis.text(column, row, str(confusion[row, column]), ha="center", va="center")
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(output_dir / "confusion_matrix_test.png", dpi=160)
    plt.close(figure)

    predictions = probabilities.argmax(axis=1)
    confidences = probabilities.max(axis=1)
    correct = predictions == np.asarray(true_labels)
    bin_edges = np.linspace(0.0, 1.0, 11)
    mean_confidence = []
    mean_accuracy = []
    for lower, upper in zip(bin_edges[:-1], bin_edges[1:]):
        in_bin = (confidences >= lower) & (
            (confidences < upper) if upper < 1.0 else (confidences <= upper)
        )
        if in_bin.any():
            mean_confidence.append(float(confidences[in_bin].mean()))
            mean_accuracy.append(float(correct[in_bin].mean()))
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.plot([0, 1], [0, 1], "--", label="Calibracion perfecta")
    axis.plot(mean_confidence, mean_accuracy, marker="o", label="Modelo")
    axis.set(
        xlabel="Confianza media",
        ylabel="Exactitud observada",
        title="Curva de calibracion: conjunto test",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "calibration_test.png", dpi=160)
    plt.close(figure)
