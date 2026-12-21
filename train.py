"""Train the prompt and shared hash projection on the 5,000 VisDial training images."""

import argparse
import math

import torch
from torch.nn import functional as F


SEED = 81217
TRAIN_SIZE = 5000
BATCH_SIZE = 50
POOL_SIZE = 4700
HORIZON = 150


def sign(x):
    """Hard sign (zero maps to +1) with a straight-through tanh gradient."""
    soft = x.tanh()
    return soft + (torch.where(x >= 0, 1.0, -1.0) - soft).detach()


def objective(q, v, index):
    """The three text blocks are D0, D6 or D10, and auxiliary D0 queries."""
    labels = torch.cat((index, index, index + BATCH_SIZE))
    cosine = F.normalize(q) @ F.normalize(v).T

    def ce(logits):
        return F.cross_entropy(logits, labels, reduction="none").view(3, -1).mean(1)

    bits = q.shape[1]
    real = ce(cosine / 0.07)
    binary = ce(sign(q) @ sign(v).T / (0.1 * bits))
    early, late, auxiliary = 0.4 * real + 0.6 * binary
    retrieval = 0.65 * (0.25 * early + 0.75 * late) + 0.35 * auxiliary
    targets = cosine.gather(1, labels[:, None]).view(3, -1)
    monotonic = F.relu(0.1 + targets[0] - targets[1]).mean()
    quantization = (q.abs() - 1).square().mean() + (v[labels].abs() - 1).square().mean()
    return retrieval + 0.2 * monotonic + 0.02 * quantization


def learning_rates(epoch):
    # E90 uses the first 90 epochs of a fixed 150-epoch cosine schedule.
    scale = (1 + math.cos(math.pi * (epoch - 1) / (HORIZON - 1))) / 2
    return 0.0001 + 0.0119 * scale, 0.000001 + 0.000299 * scale


def batches(bits, rng, pool_rng):
    """Sample a full epoch, with the candidate pool drawn from the same split."""
    if bits == 16:
        # Preserve the original 16-bit sampler's RNG offset. No external data is read.
        torch.randperm(32763, generator=rng)
    order = torch.randperm(TRAIN_SIZE, generator=pool_rng)
    for step, rows in enumerate(torch.randperm(TRAIN_SIZE, generator=rng).split(BATCH_SIZE)):
        turns = torch.randint(1, 3, (BATCH_SIZE,), generator=rng)
        eligible = torch.ones(TRAIN_SIZE, dtype=torch.bool)
        eligible[rows] = False
        rotated = torch.roll(order, -step * BATCH_SIZE)
        pool = rotated[eligible[rotated]][:POOL_SIZE]
        yield rows, turns, pool


def train_step(model, optimizer, images, ids, rows, turns, pool):
    """Accumulate two length-sorted microbatches, then update both parameter groups."""
    device = images.device

    def encode(indices):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            return model.text([ids[i] for i in indices.tolist()]).float()

    gallery = torch.cat((images[rows], images[pool]))
    optimizer.zero_grad(set_to_none=True)
    order = sorted(range(BATCH_SIZE), key=lambda i: len(ids[int(3 * rows[i] + turns[i])]))
    half = BATCH_SIZE // 2
    total = 0.0
    for block in (order[:half], order[half:]):
        base = 3 * rows[block]
        # The first 50 pool images supply an auxiliary D0 match each.
        texts = torch.cat((encode(base), encode(base + turns[block]), encode(3 * pool[block])))
        q = texts @ model.fc.weight.T + model.fc.bias
        v = gallery @ model.fc.weight.T + model.fc.bias
        loss = objective(q, v, torch.tensor(block, device=device)) / 2
        loss.backward()
        total = total + loss.detach()
    torch.nn.utils.clip_grad_norm_([model.prompt], 1.0, error_if_nonfinite=True)
    optimizer.step()
    return total


def save_checkpoint(path, model, optimizer, rng, pool_rng, epoch, config):
    """Keep the last completed epoch, including both random streams and Adam state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            **config,
            "epoch": epoch,
            "prompt": model.prompt.detach().cpu(),
            "fc": model.fc.state_dict(),
            "optimizer": optimizer.state_dict(),
            "rng": rng.get_state(),
            "pool_rng": pool_rng.get_state(),
        },
        tmp,
    )
    tmp.replace(path)


@torch.no_grad()
def restore_checkpoint(path, model, optimizer, rng, pool_rng, config):
    state = torch.load(path, map_location="cpu", weights_only=True)
    for key, value in config.items():
        if state.get(key) != value:
            raise ValueError(f"Cannot resume {path} with a different {key}")
    model.prompt.copy_(state["prompt"])
    model.fc.load_state_dict(state["fc"])
    optimizer.load_state_dict(state["optimizer"])
    rng.set_state(state["rng"])
    pool_rng.set_state(state["pool_rng"])
    return state["epoch"]


def train(args):
    from dataset import DATA, OUTPUT, digest, features, training_rows
    from model import RIRH

    path = OUTPUT / f"rirh_{args.bits}.pt"
    if args.resume and not path.is_file():
        raise FileNotFoundError(f"No training checkpoint at {path}")
    if path.exists() and not (args.resume or args.overwrite):
        raise FileExistsError(f"{path} exists. Choose --resume or --overwrite.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device cpu for a slow FP32 run.")

    rows = training_rows()
    config = {"bits": args.bits, "seed": args.seed, "train_sha256": digest(DATA / "train.json")}
    torch.manual_seed(args.seed)
    model = RIRH(bits=args.bits).eval().to(args.device)
    rng = torch.Generator().manual_seed(args.seed)
    pool_rng = torch.Generator().manual_seed(args.seed + 1)
    optimizer = torch.optim.Adam(
        [
            {"params": model.fc.parameters(), "lr": 0.012},
            {"params": [model.prompt], "lr": 0.0003},
        ]
    )
    completed = 0
    if args.resume:
        completed = restore_checkpoint(path, model, optimizer, rng, pool_rng, config)
        if completed >= args.epochs:
            print(f"Already trained for {completed} epochs at {path}")
            return

    images = features(model, [r["id"] for r in rows], True).to(args.device)
    if not args.resume:
        model.initialize(images)
    ids = model.tokenize([text for row in rows for text in row["texts"]])
    print(
        f"Training {args.bits} bits on {args.device}, seed {args.seed}. Saving to {path}",
        flush=True,
    )
    for epoch in range(completed + 1, args.epochs + 1):
        for group, lr in zip(optimizer.param_groups, learning_rates(epoch)):
            group["lr"] = lr
        losses = []
        for batch in batches(args.bits, rng, pool_rng):
            losses.append(train_step(model, optimizer, images, ids, *batch))
        save_checkpoint(path, model, optimizer, rng, pool_rng, epoch, config)
        print(
            f"Epoch {epoch}/{args.epochs} | loss {torch.stack(losses).mean().item():.5f}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--bits", type=int, choices=(16, 32, 64, 128), default=64, help="Hash width"
    )
    parser.add_argument(
        "--epochs", type=int, default=90, help="Total epochs, including resumed epochs"
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Initialization and sampling seed")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="CPU uses FP32")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--resume", action="store_true", help="Continue from the latest completed epoch"
    )
    mode.add_argument("--overwrite", action="store_true", help="Restart training for this width")
    args = parser.parse_args()
    if not 1 <= args.epochs <= HORIZON:
        parser.error(f"--epochs must be between 1 and {HORIZON}")
    train(args)


if __name__ == "__main__":
    main()
