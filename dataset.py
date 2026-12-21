"""Data loading, prefix query construction and cached image features."""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(name):
    return json.loads((DATA / name).read_bytes())


def queries(row):
    """Build D0-D10 retrieval texts from caption and answered history."""
    texts = [row["caption"]]
    answers = []
    for turn, qa in enumerate(row["history"], 1):
        answers.append(qa["answer"])
        if turn in (2, 4, 6, 8):
            parts = [row["caption"], *answers[-2:]]
            texts.append(
                " ".join(s if s[-1] in ".!?" else s + "." for s in map(str.strip, parts) if s)
            )
        else:
            texts.append(qa["description"])
    return texts


def training_rows():
    return read("train.json")


def evaluation_rows(generated=False):
    """Load test dialogues, gallery IDs and pre-question Top-50 candidate rows."""
    test, gallery = read("test.json"), read("gallery.json")
    if generated:
        test = [
            json.loads((OUTPUT / "dialogues" / "test" / f"{r['id']}.json").read_bytes())
            for r in test
        ]
        refs = np.asarray([[qa["top50"] or [-1] * 50 for qa in r["history"]] for r in test])
    else:
        with np.load(DATA / "top50_candidates.npz", allow_pickle=False) as candidates:
            refs = candidates["top50"]
    return test, gallery, refs


def feature_array(ids, training):
    filename = "train_img_feats.npz" if training else "gallery_img_feats.npz"
    with np.load(DATA / "features" / filename, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["ids"], ids)
        return archive["features"]


def features(model, ids, training):
    import torch

    return torch.from_numpy(feature_array(ids, training))


def checked(name):
    path = DATA / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing data/{name}. See README.md")
    return path
