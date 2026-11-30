"""Audita imágenes y genera una partición reproducible sin fuga por duplicados."""

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

CLASSES = ("AEDES", "ANOPHELES", "CULEX")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
PERCEPTUAL_HASH_DISTANCE = 4


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as image_file:
        for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _perceptual_hash(image):
    from PIL import Image

    pixels = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
    value = 0
    for row in range(8):
        for column in range(8):
            left = pixels[row * 9 + column]
            right = pixels[row * 9 + column + 1]
            value = (value << 1) | int(left > right)
    return "{:016x}".format(value)


def _read_group_map(group_file):
    if group_file is None:
        return {}
    groups = {}
    with group_file.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"path", "group_id"}.issubset(reader.fieldnames or []):
            raise ValueError("El CSV de grupos debe tener columnas 'path' y 'group_id'.")
        for row in reader:
            if not row.get("path") or not row.get("group_id"):
                raise ValueError("El CSV contiene una ruta o group_id vacío.")
            relative_path = Path(row["path"]).as_posix()
            group_id = row["group_id"].strip()
            if not group_id:
                raise ValueError("El CSV contiene un group_id vacío.")
            if relative_path in groups and groups[relative_path] != group_id:
                raise ValueError("El CSV asigna más de un group_id a: " + relative_path)
            groups[relative_path] = group_id
    return groups


def _inspect_dataset(data_dir, group_file):
    from PIL import Image, UnidentifiedImageError

    class_dirs = {}
    for path in data_dir.iterdir():
        if path.is_dir() and path.name.upper() in CLASSES:
            class_dirs[path.name.upper()] = path
    missing = [label for label in CLASSES if label not in class_dirs]
    if missing:
        raise ValueError(
            "Faltan carpetas de clase en {}: {}".format(data_dir, ", ".join(missing))
        )

    group_map = _read_group_map(group_file)
    records = []
    corrupt = []
    for label in CLASSES:
        for path in sorted(class_dirs[label].rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            relative_path = path.relative_to(data_dir).as_posix()
            try:
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    width, height = image.size
                    image.load()
                    perceptual_hash = _perceptual_hash(image)
            except (OSError, ValueError, UnidentifiedImageError) as error:
                corrupt.append({"path": relative_path, "error": str(error)})
                continue
            records.append(
                {
                    "path": relative_path,
                    "label": label,
                    "sha256": _sha256(path),
                    "perceptual_hash": perceptual_hash,
                    "width": width,
                    "height": height,
                    "metadata_group": group_map.get(relative_path),
                }
            )
    return records, corrupt, group_map


def _find_near_duplicate_pairs(records):
    pairs = []
    for index, first in enumerate(records):
        first_hash = int(first["perceptual_hash"], 16)
        for second in records[index + 1 :]:
            second_hash = int(second["perceptual_hash"], 16)
            distance = (first_hash ^ second_hash).bit_count()
            if distance <= PERCEPTUAL_HASH_DISTANCE:
                pairs.append(
                    {
                        "path_a": first["path"],
                        "path_b": second["path"],
                        "distance": distance,
                        "same_label": first["label"] == second["label"],
                    }
                )
    return pairs


def _make_groups(records, near_duplicate_pairs):
    parents = {record["path"]: record["path"] for record in records}

    def find(item):
        while parents[item] != item:
            parents[item] = parents[parents[item]]
            item = parents[item]
        return item

    def union(first, second):
        root_first = find(first)
        root_second = find(second)
        if root_first != root_second:
            parents[root_second] = root_first

    by_hash = defaultdict(list)
    by_metadata_group = defaultdict(list)
    for record in records:
        by_hash[record["sha256"]].append(record["path"])
        if record["metadata_group"] is not None:
            by_metadata_group[record["metadata_group"]].append(record["path"])
    for related_paths in list(by_hash.values()) + list(by_metadata_group.values()):
        for related_path in related_paths[1:]:
            union(related_paths[0], related_path)
    for pair in near_duplicate_pairs:
        union(pair["path_a"], pair["path_b"])
    return [find(record["path"]) for record in records]


def _split_indices(records, groups, seed):
    assignments = {}
    random_generator = random.Random(seed)
    indices_by_class_and_group = defaultdict(lambda: defaultdict(list))
    for index, record in enumerate(records):
        indices_by_class_and_group[record["label"]][groups[index]].append(index)

    def select_groups(group_indices, target_size):
        group_keys = list(group_indices)
        random_generator.shuffle(group_keys)
        reachable = {0: (None, None)}
        for group_key in group_keys:
            group_size = len(group_indices[group_key])
            for current_size in sorted(reachable, reverse=True):
                next_size = current_size + group_size
                if next_size not in reachable:
                    reachable[next_size] = (current_size, group_key)
        best_size = min(
            reachable,
            key=lambda size: (abs(size - target_size), size > target_size, size),
        )
        selected = set()
        while best_size:
            previous_size, group_key = reachable[best_size]
            selected.add(group_key)
            best_size = previous_size
        return selected

    for label in CLASSES:
        group_indices = indices_by_class_and_group[label]
        class_size = sum(len(indices) for indices in group_indices.values())
        test_groups = select_groups(group_indices, round(class_size * 0.1))
        remaining_groups = {
            group_key: indices
            for group_key, indices in group_indices.items()
            if group_key not in test_groups
        }
        remaining_size = sum(len(indices) for indices in remaining_groups.values())
        validation_groups = select_groups(
            remaining_groups, round(remaining_size * 0.1)
        )
        for group_key, indices in group_indices.items():
            split_name = (
                "test"
                if group_key in test_groups
                else "validation"
                if group_key in validation_groups
                else "train"
            )
            for index in indices:
                assignments[index] = split_name

    if len(assignments) != len(records):
        raise RuntimeError("La partición dejó imágenes sin asignar.")

    groups_by_split = defaultdict(set)
    for index, split_name in assignments.items():
        groups_by_split[split_name].add(groups[index])
    if any(
        groups_by_split[first].intersection(groups_by_split[second])
        for first, second in (("train", "validation"), ("train", "test"), ("validation", "test"))
    ):
        raise RuntimeError("Se detectó fuga de grupos entre particiones.")
    return assignments


def _print_summary(report, report_path):
    print("Informe de auditoría: {}".format(report_path))
    print(
        "Imágenes válidas: {}; corruptas: {}".format(
            report["valid_images"], len(report["corrupt_images"])
        )
    )
    print("Archivos por clase: {}".format(report["counts_by_class"]))
    print("Hashes únicos por clase: {}".format(report["unique_exact_images_by_class"]))
    print("Grupos perceptuales por clase: {}".format(report["perceptual_groups_by_class"]))
    print(
        "Duplicados exactos adicionales: {}; pares perceptuales candidatos: {}".format(
            report["duplicate_files_beyond_first"], len(report["near_duplicate_pairs"])
        )
    )
    if report["split_counts"]:
        print("Conteos por partición: {}".format(report["split_counts"]))
        print(
            "Conteos por clase y partición: {}".format(
                report["split_counts_by_class"]
            )
        )


def run(data_dir, manifest_path, report_path, seed=42, group_file=None, audit_only=False):
    records, corrupt, group_map = _inspect_dataset(data_dir, group_file)
    counts = Counter(record["label"] for record in records)
    hashes_by_label = defaultdict(set)
    for record in records:
        hashes_by_label[record["sha256"]].add(record["label"])
    conflicting_duplicates = [
        digest for digest, labels in hashes_by_label.items() if len(labels) > 1
    ]

    duplicate_hashes = Counter(record["sha256"] for record in records)
    near_duplicate_pairs = _find_near_duplicate_pairs(records)
    conflicting_perceptual_pairs = [
        pair for pair in near_duplicate_pairs if not pair["same_label"]
    ]
    groups = _make_groups(records, near_duplicate_pairs)
    exact_unique_by_class = {
        label: len({record["sha256"] for record in records if record["label"] == label})
        for label in CLASSES
    }
    group_counts_by_class = {
        label: len(
            {
                groups[index]
                for index, record in enumerate(records)
                if record["label"] == label
            }
        )
        for label in CLASSES
    }
    report = {
        "data_dir": str(data_dir),
        "seed": seed,
        "valid_images": len(records),
        "corrupt_images": corrupt,
        "counts_by_class": {label: counts.get(label, 0) for label in CLASSES},
        "expected_images_per_class": 1000,
        "unique_exact_images_by_class": exact_unique_by_class,
        "perceptual_groups_by_class": group_counts_by_class,
        "class_imbalance": len(set(counts.get(label, 0) for label in CLASSES)) > 1,
        "duplicate_files_beyond_first": sum(count - 1 for count in duplicate_hashes.values()),
        "conflicting_duplicate_hashes": conflicting_duplicates,
        "near_duplicate_pairs": near_duplicate_pairs,
        "conflicting_perceptual_pairs": conflicting_perceptual_pairs,
        "perceptual_hash_distance_threshold": PERCEPTUAL_HASH_DISTANCE,
        "group_metadata_csv": str(group_file) if group_file else None,
        "metadata_group_rows": len(group_map),
        "split_counts": {},
        "split_counts_by_class": {},
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if audit_only:
        _print_summary(report, report_path)
        return report
    if conflicting_duplicates:
        raise ValueError(
            "Hay imágenes idénticas asignadas a clases distintas; revise {}.".format(report_path)
        )
    if conflicting_perceptual_pairs:
        raise ValueError(
            "Hay posibles imágenes duplicadas entre clases; revise {}.".format(report_path)
        )
    for label in CLASSES:
        if counts.get(label, 0) == 0:
            raise ValueError(
                "La clase {} no tiene imágenes válidas; revise {}.".format(label, report_path)
            )

    assignments = _split_indices(records, groups, seed)
    for split_name in ("train", "validation", "test"):
        indices = [index for index, value in assignments.items() if value == split_name]
        split_counts = Counter(records[index]["label"] for index in indices)
        report["split_counts"][split_name] = len(indices)
        report["split_counts_by_class"][split_name] = {
            label: split_counts.get(label, 0) for label in CLASSES
        }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=("path", "label", "split", "sha256", "group_id", "width", "height"),
        )
        writer.writeheader()
        for index, record in enumerate(records):
            writer.writerow(
                {
                    "path": record["path"],
                    "label": record["label"],
                    "split": assignments[index],
                    "sha256": record["sha256"],
                    "group_id": groups[index],
                    "width": record["width"],
                    "height": record["height"],
                }
            )

    report["grouped_split"] = len(set(groups)) < len(groups)
    report["exact_target_counts"] = report["split_counts"] == {
        "train": int(len(records) * 0.81),
        "validation": int(len(records) * 0.09),
        "test": int(len(records) * 0.10),
    }
    report["exact_target_counts_by_class"] = report["split_counts_by_class"] == {
        split_name: {
            label: target
            for label, target in (
                ("AEDES", count),
                ("ANOPHELES", count),
                ("CULEX", count),
            )
        }
        for split_name, count in (("train", 810), ("validation", 90), ("test", 100))
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _print_summary(report, report_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--manifest", type=Path, default=Path("data/splits/manifest.csv"))
    parser.add_argument("--report", type=Path, default=Path("outputs/data_audit.json"))
    parser.add_argument("--groups-csv", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Audita el dataset, pero no crea el manifiesto de particiones.",
    )
    args = parser.parse_args()
    try:
        run(
            args.data_dir,
            args.manifest,
            args.report,
            args.seed,
            args.groups_csv,
            args.audit_only,
        )
    except (OSError, ValueError, RuntimeError) as error:
        print("Error en el pipeline de datos: {}".format(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
