import unittest

from src.data_pipeline import CLASSES, _find_near_duplicate_pairs, _make_groups, _split_indices


class DataPipelineTests(unittest.TestCase):
    def test_exact_hashes_and_metadata_groups_are_joined(self):
        records = [
            {
                "path": "AEDES/a.jpg",
                "label": "AEDES",
                "sha256": "same",
                "perceptual_hash": "0000000000000000",
                "metadata_group": "specimen-1",
            },
            {
                "path": "AEDES/b.jpg",
                "label": "AEDES",
                "sha256": "same",
                "perceptual_hash": "0000000000000001",
                "metadata_group": None,
            },
            {
                "path": "AEDES/c.jpg",
                "label": "AEDES",
                "sha256": "third",
                "perceptual_hash": "0000000000000002",
                "metadata_group": "specimen-1",
            },
        ]
        near_duplicates = _find_near_duplicate_pairs(records)

        groups = _make_groups(records, near_duplicates)

        self.assertEqual(len(set(groups)), 1)

    def test_split_is_stratified_and_keeps_groups_together(self):
        records = []
        groups = []
        for label in CLASSES:
            for group_number in range(10):
                group_id = "{}-{}".format(label, group_number)
                for image_number in range(10):
                    records.append(
                        {
                            "path": "{}/{}-{}.jpg".format(
                                label, group_number, image_number
                            ),
                            "label": label,
                        }
                    )
                    groups.append(group_id)

        assignments = _split_indices(records, groups, seed=42)
        groups_by_split = {}
        counts_by_class = {}
        for index, split in assignments.items():
            groups_by_split.setdefault(split, set()).add(groups[index])
            counts_by_class.setdefault(records[index]["label"], {}).setdefault(
                split, 0
            )
            counts_by_class[records[index]["label"]][split] += 1

        for first, second in (
            ("train", "validation"),
            ("train", "test"),
            ("validation", "test"),
        ):
            self.assertFalse(groups_by_split[first].intersection(groups_by_split[second]))
        for label in CLASSES:
            self.assertEqual(
                counts_by_class[label],
                {"train": 80, "validation": 10, "test": 10},
            )


if __name__ == "__main__":
    unittest.main()
