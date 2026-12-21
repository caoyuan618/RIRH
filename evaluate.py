"""Evaluate VisDial Hits@10 with Top-50 priority at the Hamming boundary."""

import argparse
import json

import numpy as np

from dataset import DATA, OUTPUT, evaluation_rows, feature_array, queries


def refine_query(logits, history):
    """Flip the lowest-confidence free bit if the sign code already appeared."""
    z, used = np.asarray(logits), np.asarray(history)
    q = z >= 0
    if used.shape[1] in (0, 10):
        return q
    diff = used != q[:, None, :]
    dist = diff.sum(-1)
    repeated = np.flatnonzero((dist == 0).any(1))
    if repeated.size:
        blocked = (diff & (dist == 1)[..., None]).any(1)
        cost = np.where(blocked[repeated], np.inf, np.abs(z[repeated]))
        q[repeated, cost.argmin(1)] ^= True
    return q


def scheme_a(z):
    q = np.empty(z.shape, dtype=bool)
    for t in range(z.shape[1]):
        q[:, t] = refine_query(z[:, t], q[:, :t])
    return q


def hit_probabilities(codes, bank, targets, refs, k=10):
    """Exact hit probabilities with Top-50 priority at the Hamming boundary."""
    n, turns, bits = codes.shape
    pop = np.unpackbits(np.arange(65536, dtype=np.uint16).view("u1")).reshape(-1, 16)
    pop = pop.sum(axis=1, dtype=np.uint8)
    packed = np.ascontiguousarray(np.packbits(bank, axis=-1)).view(np.uint16).T.copy()
    query = np.ascontiguousarray(np.packbits(codes, axis=-1)).view(np.uint16)
    query = query.reshape(n * turns, -1)
    # D0 has no prior shortlist. The other rows come from the previous prefix.
    prior = np.pad(refs, ((0, 0), (1, 0), (0, 0)), constant_values=-1)
    prior = prior.reshape(n * turns, refs.shape[-1])
    truth = np.repeat(np.asarray(targets), turns)
    preferred = np.empty(len(query), np.float64)
    for start in range(0, len(query), 32):
        sl = slice(start, start + 32)
        batch = query[sl]
        distance = np.zeros((len(batch), len(bank)), dtype=np.uint8)
        for j, word in enumerate(packed):
            distance += pop[batch[:, j, None] ^ word]
        target = truth[sl, None]
        radius = np.take_along_axis(distance, target, axis=1)
        slots = k - (distance < radius).sum(1)
        tied = (distance == radius).sum(1)
        shortlist = prior[sl]
        same = np.take_along_axis(distance, shortlist, axis=1) == radius
        first = (same & (shortlist >= 0)).sum(1)
        inside = (shortlist == target).any(1)
        remaining = np.where(inside, slots, slots - first)
        group = np.where(inside, first, tied - first)
        preferred[sl] = np.clip(remaining / group, 0, 1)
    return {"top50": preferred.reshape(n, turns)}


def curves(probabilities):
    cumulative = 1 - np.cumprod(1 - probabilities, axis=1)
    return {
        "instant_pct": (100 * probabilities.mean(0)).tolist(),
        "cumulative_pct": (100 * cumulative.mean(0)).tolist(),
    }


def parameters(path):
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as f:
            return f["prompt"], f["weight"], f["bias"], 90
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    return (
        state["prompt"].numpy(),
        state["fc"]["weight"].numpy(),
        state["fc"]["bias"].numpy(),
        int(state["epoch"]),
    )


def evaluate(args):
    import torch
    from model import RIRH

    bits = args.bits
    path = (
        DATA / "reference" / f"rirh_{bits}bit.npz" if args.reference else OUTPUT / f"rirh_{bits}.pt"
    )
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Train this width first or use --reference.")
    prompt, w, b, epoch = parameters(path)
    if w.shape != (bits, 256) or b.shape != (bits,) or prompt.shape != (8, 768):
        raise ValueError(f"Unexpected adapter shape for {bits} bits")
    test, gallery, refs = evaluation_rows(args.generated)
    rows = {key: i for i, key in enumerate(gallery)}
    targets = np.array([rows[r["id"]] for r in test])
    bank = feature_array(gallery, False) @ w.T + b >= 0
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode():
        model = RIRH(bits=bits).eval().to(args.device)
        model.prompt.copy_(torch.from_numpy(prompt))
        ids = model.tokenize([s for row in test for s in queries(row)])
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        x = np.empty((len(ids), 256), np.float32)
        for start in range(0, len(order), 48):
            batch = order[start : start + 48]
            x[batch] = model.text([ids[i] for i in batch]).cpu().numpy()
        logits = (x @ w.T + b).reshape(len(test), 11, bits)
    codes = scheme_a(logits)
    results = hit_probabilities(codes, bank, targets, refs)
    source = "reference" if args.reference else "trained"
    dataset = "generated" if args.generated else "archive"
    info = dict(
        bits=bits,
        epoch=epoch,
        source=source,
        dialogues=dataset,
        targets=len(test),
        gallery=len(gallery),
        top50=curves(results["top50"]),
    )
    score = info["top50"]["cumulative_pct"][-1]
    print(
        f"{bits} bits | E{epoch} | {source} | {dataset} | top50: cumulative Hits@10 = {score:.4f}%"
    )
    OUTPUT.mkdir(exist_ok=True)
    out = OUTPUT / f"{dataset}_{source}_{bits}_e{epoch}.json"
    out.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print(f"Saved D0-D10 metrics to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", type=int, choices=(16, 32, 64, 128), default=64)
    parser.add_argument("--reference", action="store_true", help="Load the bundled E90 adapter")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--generated", action="store_true", help="Require a complete regenerated test split"
    )
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
