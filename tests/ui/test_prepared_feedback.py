import json

import numpy as np

from src.models._array.data import fingerprint
from src.service.prepared_feedback import prepared_feedback


def test_labels_require_matching_train_data(tmp_path):
    mapping = {"user_ids": ["a", "b"], "item_ids": ["x", "y", "z"]}
    arrays = {
        "train": np.array([[0, 1], [1, 0]]),
        "train_seen": np.array([[0, 0], [0, 1], [1, 0]]),
        "test": np.array([[0, 2]]),
    }
    expected = fingerprint(mapping, arrays)
    assert prepared_feedback(tmp_path, expected, "a") == {}
    (tmp_path / "mappings.json").write_text(json.dumps(mapping), encoding="utf8")
    (tmp_path / "report.json").write_text(json.dumps({
        "format_version": 3, "fingerprint": expected,
    }), encoding="utf8")
    np.savez(tmp_path / "dataset.npz", **arrays)
    assert prepared_feedback(tmp_path, expected, "a") == {"x": False, "y": True}
    assert prepared_feedback(tmp_path, expected, " b ") == {"x": True}
    assert prepared_feedback(tmp_path, expected, "unknown") == {}
    assert prepared_feedback(tmp_path, "other-bundle", "a") == {}

    arrays["train"] = np.array([[1, 0]])
    np.savez(tmp_path / "dataset.npz", **arrays)
    assert prepared_feedback(tmp_path, expected, "a") == {}
