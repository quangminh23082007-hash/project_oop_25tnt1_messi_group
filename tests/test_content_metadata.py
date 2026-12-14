"""Optional content metadata stays on the original train-only split."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.models._array.data import PreparedData, _random_split, prepare


class ContentMetadataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="content_metadata_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.rows = [dict(user_id=f"u{u}", game_id=f"g{i}", recommended=True,
                          text=f"review {u} {i}")
                     for u in range(8) for i in range(8)]
        train = [r for r in self.rows if self.phase(r) == "train"]
        self.negative = train[0]
        self.negative["recommended"] = False

    @staticmethod
    def phase(row):
        return _random_split(42, row["user_id"], row["game_id"], .7, .15)

    def write(self, name, rows):
        path = self.root / name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return path

    def prepare(self, name, rows=None, **kwargs):
        source = self.write(name + ".jsonl", self.rows if rows is None else rows)
        output = self.root / name
        result = prepare(source, output, allow_unverified_users=True,
                         min_user=1, min_item=1, train_fraction=.7,
                         validation_fraction=.15, **kwargs)
        return result, output

    def records(self, folder):
        return [json.loads(line) for line in
                (folder / "train_reviews.jsonl").read_text(encoding="utf-8").splitlines()]

    def test_enrichment_keeps_split_mapping_and_train_labels(self):
        plain, plain_folder = self.prepare("plain")
        rich_rows = [dict(r, language="English") for r in self.rows]
        games = self.write("games.jsonl", [dict(game_id=f"g{i}", title=f"Game {i}",
                    genres=["Action"], tags={"Co-op": 200, "Story Rich": 20},
                    description="<p>Play together</p>", rating=4.9, review_count=900)
                    for i in range(8)])
        rich, rich_folder = self.prepare("rich", rich_rows, games=games)
        self.assertEqual(plain.user_ids, rich.user_ids)
        self.assertEqual(plain.item_ids, rich.item_ids)
        self.assertEqual(plain.report["fingerprint"], rich.report["fingerprint"])
        for name, values in plain.arrays.items():
            np.testing.assert_array_equal(values, rich.arrays[name])
        positive = {tuple(pair) for pair in rich.arrays["train"]}
        seen = {tuple(pair) for pair in rich.arrays["train_seen"]}
        for row in self.records(rich_folder):
            pair = (row["user_idx"], row["item_idx"])
            self.assertIn(pair, seen)
            self.assertIs(row["recommended"], pair in positive)
            self.assertEqual(row["language"], "english")
        metadata = rich.catalog["g0"]
        self.assertEqual(metadata["genres"], ["Action"])
        self.assertEqual(metadata["tags"], ["Co-op", "Story Rich"])
        self.assertEqual(metadata["description"], "Play together")
        self.assertNotIn("rating", metadata)
        self.assertNotIn("review_count", metadata)
        self.assertEqual(self.records(plain_folder)[0]["language"], "unknown")
        self.assertEqual(PreparedData.load(rich_folder).report["fingerprint"],
                         plain.report["fingerprint"])

    def test_missing_optional_metadata_keeps_legacy_catalog(self):
        data, _ = self.prepare("legacy")
        self.assertEqual(set(data.catalog["g0"]), {"title", "categories", "image_url"})

    def test_matching_duplicate_languages_fill_missing_independent_of_order(self):
        target = next(r for r in self.rows if self.phase(r) == "train")
        duplicate = dict(target, review_language=" Vietnamese ")
        a, folder_a = self.prepare("fill_a", self.rows + [duplicate])
        b, folder_b = self.prepare("fill_b", [duplicate] + self.rows)
        self.assertEqual(a.report["fingerprint"], b.report["fingerprint"])
        self.assertEqual(self.records(folder_a), self.records(folder_b))
        u = a.user_ids.index(target["user_id"])
        i = a.item_ids.index(target["game_id"])
        record = next(r for r in self.records(folder_a)
                      if (r["user_idx"], r["item_idx"]) == (u, i))
        self.assertEqual(record["language"], "vietnamese")

    def test_conflicting_languages_fail(self):
        target = next(r for r in self.rows if self.phase(r) == "train")
        rows = [dict(r, language="english") for r in self.rows]
        with self.assertRaisesRegex(ValueError, "Conflicting review language"):
            self.prepare("conflict", rows + [dict(target, language="vietnamese")])
        with self.assertRaisesRegex(ValueError, "language and review_language disagree"):
            self.prepare("alias_conflict", [dict(self.rows[0], language="english",
                         review_language="vietnamese")] + self.rows[1:])

    def test_external_review_language_and_label_verified_against_train(self):
        target = next(r for r in self.rows if self.phase(r) == "train")
        rows = [dict(r, text="") for r in self.rows]
        reviews = self.write("reviews.jsonl", [dict(target, language="french")])
        data, folder = self.prepare("external", rows, reviews=reviews)
        self.assertEqual(len(self.records(folder)), 1)
        self.assertEqual(self.records(folder)[0]["language"], "french")
        self.assertEqual(self.records(folder)[0]["recommended"], target["recommended"])
        wrong = self.write("wrong.jsonl", [dict(target, recommended=not target["recommended"])])
        with self.assertRaisesRegex(ValueError, "recommended label disagrees"):
            self.prepare("external_wrong", rows, reviews=wrong)

    def test_external_nontraining_language_does_not_leak(self):
        holdout = next(r for r in self.rows if self.phase(r) != "train")
        rows = [dict(r, text="") for r in self.rows]
        reviews = self.write("holdout.jsonl", [dict(holdout, language="german")])
        _, folder = self.prepare("holdout", rows, reviews=reviews)
        self.assertEqual(self.records(folder), [])


if __name__ == "__main__":
    unittest.main()
