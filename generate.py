"""Optional VisDial dialogue generation. The default preview makes no requests."""

import argparse
import base64
import hashlib
import json
import os
from urllib.parse import urlsplit

from dataset import DATA, OUTPUT, read
from dialogue import canonical, generate


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(canonical(value), encoding="utf-8")
    tmp.replace(path)


class Completion:
    """Cache completed replies locally. Interrupted calls are never auto-retried."""

    def __init__(self):
        import httpx

        self.url = os.environ["RIRH_CHAT_URL"]
        self.model = os.environ["RIRH_CHAT_MODEL"]
        address = urlsplit(self.url)
        if (
            address.scheme != "https"
            or not address.hostname
            or address.username
            or address.password
        ):
            raise ValueError("RIRH_CHAT_URL must be a full HTTPS chat-completions endpoint")
        self.client = httpx.Client(
            timeout=300, headers={"Authorization": "Bearer " + os.environ["RIRH_CHAT_KEY"]}
        )
        self.cache = OUTPUT / "responses"
        self.cache.mkdir(parents=True, exist_ok=True)

    def __call__(self, messages):
        body = dict(model=self.model, messages=messages, max_completion_tokens=2048)
        key = hashlib.sha256(canonical([self.url, body]).encode()).hexdigest()
        path = self.cache / f"{key}.json"
        if path.exists():
            return json.loads(path.read_bytes())
        response = self.client.post(self.url, json=body)
        response.raise_for_status()
        choice = response.json()["choices"][0]
        text = choice["message"]["content"]
        if choice.get("finish_reason") != "stop" or not isinstance(text, str) or not text.strip():
            raise ValueError("Incomplete chat response")
        write_json(path, text)
        return text


def pending(rows, folder):
    """Never overwrite released rows or silently replace an existing generation."""
    for row in rows:
        path = folder / f"{row['id']}.json"
        if not path.exists():
            yield row, path
            continue
        result = json.loads(path.read_bytes())
        if (
            result.get("id") != row["id"]
            or result.get("caption") != row["caption"]
            or len(result.get("history", [])) != 10
            or any(
                not {"question", "answer", "description", "top50", "top4"} <= turn.keys()
                for turn in result["history"]
            )
        ):
            raise ValueError(f"Inconsistent saved dialogue at {path}")


def run(jobs, complete, retrieve):
    for i, (row, path) in enumerate(jobs, 1):
        key = row["id"]
        image = DATA / "coco" / "unlabeled2017" / f"{key:012d}.jpg"
        image_url = "data:image/jpeg;base64," + base64.b64encode(image.read_bytes()).decode()
        history = generate(row["caption"], image_url, complete, retrieve)
        write_json(path, dict(id=key, caption=row["caption"], history=history))
        print(f"{i}/{len(jobs)}  COCO {key}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", nargs="?", default="test", choices=["test"])
    parser.add_argument("--device", default="cpu", help="Device for the COCO BLIP text encoder")
    count = parser.add_mutually_exclusive_group()
    count.add_argument(
        "--limit", type=int, default=1, help="First N test targets, including cached rows"
    )
    count.add_argument("--all", action="store_true", help="All 2,064 test targets")
    parser.add_argument(
        "--allow-api",
        action="store_true",
        help="Send target images and dialogue to your configured API",
    )
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("--limit must be positive")
    rows = read("test.json")
    if not args.all:
        rows = rows[: args.limit]
    folder = OUTPUT / "dialogues" / "test"
    jobs = list(pending(rows, folder))
    print(
        f"{len(jobs)}/{len(rows)} targets pending. At most {50 * len(jobs)} requests "
        f"including {10 * len(jobs)} image requests."
    )
    if not args.allow_api:
        print("Preview only. No requests sent.")
        return
    if not jobs:
        return
    missing = [
        key for key in ("RIRH_CHAT_URL", "RIRH_CHAT_MODEL", "RIRH_CHAT_KEY") if not os.getenv(key)
    ]
    if missing:
        parser.error("Set the following environment variables first: " + ", ".join(missing))
    import torch
    from attribute_extractor.retriever import CandidateIndex

    torch.set_num_threads(2)
    folder.mkdir(parents=True, exist_ok=True)
    client = Completion()
    try:
        run(jobs, client, CandidateIndex(args.device))
    finally:
        client.client.close()


if __name__ == "__main__":
    main()
