"""Select four confusing references from a local Top-50 before each question."""

from dataclasses import dataclass

import numpy as np

from attribute_extractor.semantic_index import _normalize_rows, gallery_index

SELECTOR_SHA256 = "90ec7f324c16e4e24fa73b8de12c6bacbf09ee47f28900074c30ee54ff166538"


@dataclass
class Selection:
    """The evaluator uses gallery row indices. Only evidence is sent to the questioner."""

    top50: list[int]
    top4: list[int]
    evidence: list[dict]


def select_evidence(nouns, regions, offsets, attributes, query_bits, gallery_bits):
    """Select using unit vectors and gallery-ordered regions grouped by offsets."""
    if not len(nouns):
        return Selection([], [], [])

    # Empty images contribute no candidates. For each noun keep the best region
    # within each image, then take the mean over nouns.
    valid = np.flatnonzero(np.diff(offsets))
    if len(valid) < min(50, len(gallery_bits)):
        raise ValueError("Not enough gallery images with detected regions")
    similarity = nouns @ regions.T
    scores = np.full(len(gallery_bits), -np.inf, dtype=np.float32)
    scores[valid] = np.maximum.reduceat(similarity, offsets[valid], axis=1).mean(axis=0)
    candidates = valid[np.argsort(-scores[valid], kind="stable")[:50]]
    distances = np.count_nonzero(gallery_bits[candidates] != query_bits, axis=1)

    # One representative vector per image for breaking Hamming ties. Compute the
    # argmax on each local matrix, as in the original candidate-selection pass.
    vectors, evidence = [], []
    for row in candidates:
        start, end = offsets[row : row + 2]
        best = start + (nouns @ regions[start:end].T).argmax(axis=1)
        v = regions[best].mean(axis=0)
        vectors.append(v / max(np.linalg.norm(v), np.finfo(np.float32).eps))
        evidence.append(list(dict.fromkeys(attributes[i] for i in best))[:4])

    vectors = np.stack(vectors)
    chosen = []
    remaining = list(range(len(candidates)))
    while remaining and len(chosen) < 4:
        diversity = (
            (1 - vectors @ vectors[chosen].T).min(axis=1) if chosen else np.zeros(len(candidates))
        )
        winner = min(
            remaining,
            key=lambda j: (distances[j], -diversity[j], -scores[candidates[j]], candidates[j]),
        )
        chosen.append(winner)
        remaining.remove(winner)
    return Selection(
        top50=candidates.tolist(),
        top4=candidates[chosen].tolist(),
        evidence=[{"candidate": i + 1, "attributes": evidence[j]} for i, j in enumerate(chosen)],
    )


def selector():
    """Load only the frozen selection adapter. The final retrieval model is separate."""
    import torch
    from dataset import DATA, digest
    from model import RIRH

    path = DATA / "selector_64bit.npz"
    if digest(path) != SELECTOR_SHA256:
        raise ValueError("Expected the included 64-bit E95 selection adapter")
    model = RIRH(bits=64, text_limit=200).eval().requires_grad_(False)
    with np.load(path, allow_pickle=False) as state:
        model.prompt.copy_(torch.from_numpy(state["prompt"]))
        model.fc.load_state_dict({k: torch.from_numpy(state[k]) for k in ("weight", "bias")})
    return model


class CandidateIndex:
    """Precompute E95 gallery codes once. Use CPU for single-query selection."""

    def __init__(self, device="cpu"):
        import torch
        from dataset import features, read

        gallery = read("gallery.json")
        self.model = selector()
        dense = features(self.model, gallery, False)
        with torch.inference_mode():
            self.bits = np.concatenate(
                [(self.model.fc(x.cpu()) >= 0).numpy() for x in dense.split(4096)]
            )
        self.index = gallery_index(device)
        self.attributes = [p for group in self.index.region_phrases for p in group]

    def __call__(self, phrases, description):
        import torch

        if not phrases:
            return Selection([], [], [])
        with torch.inference_mode():
            ids = self.model.tokenize([description])
            bits = (self.model.fc(self.model.text(ids))[0] >= 0).numpy()
            nouns = _normalize_rows(self.index.encoder.encode(phrases))
        return select_evidence(
            nouns, self.index.embeddings, self.index.offsets, self.attributes, bits, self.bits
        )


if __name__ == "__main__":
    import argparse
    import json
    from dataclasses import asdict
    from dialogue import canonical, noun_phrases

    parser = argparse.ArgumentParser(
        description="Inspect one fine-grained selection without an API."
    )
    parser.add_argument("--description", required=True)
    parser.add_argument(
        "--entity", action="append", required=True, help="Repeat for up to eight exact spans"
    )
    parser.add_argument("--device", default="cpu", help="Device for the COCO BLIP text encoder")
    args = parser.parse_args()
    phrases, error = noun_phrases(canonical({"phrases": args.entity}), args.description)
    if error or not phrases:
        parser.error("Provide one to eight entity spans copied from the description")
    result = CandidateIndex(args.device)(phrases, args.description)
    print(json.dumps(asdict(result), indent=2))
