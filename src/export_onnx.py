"""Export the selected fine-tuned classifier for the mobile web app."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import timm
import torch


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = (
    ROOT
    / "outputs"
    / "comparacion_colab"
    / "vit_tiny_patch16_224_ligera"
    / "best_model.pt"
)
DEFAULT_CONFIG = ROOT / "configs" / "config.yaml"
DEFAULT_OUTPUT = ROOT / "app" / "public" / "models" / "mosquito_classifier.onnx"


def _infer_model_name(checkpoint_path):
    """Lee el nombre del modelo de validation_metrics.json junto al checkpoint."""
    metrics_path = checkpoint_path.parent / "validation_metrics.json"
    if metrics_path.is_file():
        with metrics_path.open("r", encoding="utf-8") as file:
            return json.load(file)["model_name"]
    return "vit_tiny_patch16_224"


def export_model(checkpoint_path, output_path, config_path, model_name=None):
    import yaml

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    class_names = config["proyecto"]["clases"]
    model_name = model_name or _infer_model_name(checkpoint_path)
    model_options = {"pretrained": False, "num_classes": len(class_names)}
    if model_name.startswith("vit_"):
        model_options["drop_path_rate"] = config["modelo"]["drop_path_rate"]
    model = timm.create_model(model_name, **model_options)
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    example = torch.zeros(1, 3, 224, 224, dtype=torch.float32)
    torch.onnx.export(
        model,
        example,
        str(output_path),
        input_names=["images"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    onnx.checker.check_model(str(output_path))
    expected = model(example).detach().cpu().numpy()
    session = onnxruntime.InferenceSession(
        str(output_path), providers=["CPUExecutionProvider"]
    )
    actual = session.run(["logits"], {"images": example.numpy()})[0]
    if not np.allclose(expected, actual, rtol=1e-3, atol=1e-4):
        raise RuntimeError("La salida ONNX no coincide con la salida PyTorch.")

    print(
        json.dumps(
            {
                "model": model_name,
                "classes": class_names,
                "input_shape": [1, 3, 224, 224],
                "output": str(output_path),
                "bytes": output_path.stat().st_size,
                "pytorch_onnx_check": "passed",
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--model",
        help="Nombre timm del modelo. Por defecto se lee de validation_metrics.json "
        "junto al checkpoint (o vit_tiny_patch16_224 si no existe).",
    )
    args = parser.parse_args()
    checkpoint_path = args.checkpoint.resolve()
    config_path = args.config.resolve()
    output_path = args.output.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError("No se encuentra el checkpoint: " + str(checkpoint_path))
    if not config_path.is_file():
        raise FileNotFoundError("No se encuentra la configuración: " + str(config_path))
    export_model(checkpoint_path, output_path, config_path, args.model)


if __name__ == "__main__":
    main()
