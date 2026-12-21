import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Protocol, Sequence
from zipfile import BadZipFile

import numpy as np

COCO_SPLITS = ("train2017/", "val2017/", "unlabeled2017/")


class TextEncoder(Protocol):
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return one embedding row for each input string."""


def normalize_image_key(path: str) -> str:
    path = str(path or "").replace("\\", "/")
    for split in COCO_SPLITS:
        if split in path:
            return split + path.split(split, 1)[1]
    return path.lstrip("./")


def build_region_phrases(record: dict) -> list[str]:
    phrases = []
    for obj in record.get("objects", []) or []:
        object_class = str(obj.get("class", "")).strip().lower()
        attributes = [str(attr).strip().lower() for attr in obj.get("attr", []) or []]
        terms = [term for term in attributes + [object_class] if term]
        if terms:
            phrases.append(" ".join(terms))
    return phrases


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2:
        raise ValueError(f"Expected a 2-D embedding matrix, got shape {vectors.shape}")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, np.finfo(np.float32).eps)


class FineGrainedSemanticIndex:
    """Equation (3) over textual proxies for VinVL regions, not raw region vectors."""

    def __init__(
        self,
        records: Sequence[dict],
        encoder: TextEncoder,
        cache_path: str | os.PathLike | None = None,
        encode_batch_size: int = 256,
    ):
        self.records = list(records)
        self.encoder = encoder
        self.image_paths = [
            normalize_image_key(record.get("image_path") or record.get("img") or record.get("path"))
            for record in self.records
        ]
        self.region_phrases = [build_region_phrases(record) for record in self.records]
        self.encoder_key = str(getattr(encoder, "cache_key", "unspecified-text-encoder"))
        self.fingerprint = self._fingerprint()
        self.offsets = np.zeros(len(self.records) + 1, dtype=np.int64)
        self.embeddings = np.empty((0, 0), dtype=np.float32)

        if cache_path and self._load_cache(Path(cache_path)):
            return

        self._encode_regions(
            encode_batch_size, Path(str(cache_path) + ".parts") if cache_path else None
        )
        if cache_path:
            self._save_cache(Path(cache_path))

    def _fingerprint(self) -> str:
        payload = {
            "encoder": self.encoder_key,
            "images": list(zip(self.image_paths, self.region_phrases)),
        }
        serialized = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def _encode_regions(self, batch_size: int, checkpoint_dir: Path | None = None) -> None:
        if batch_size < 1:
            raise ValueError("Semantic encoding batch_size must be positive")
        flat_phrases = [phrase for phrases in self.region_phrases for phrase in phrases]
        lengths = np.asarray([len(phrases) for phrases in self.region_phrases], dtype=np.int64)
        self.offsets[1:] = np.cumsum(lengths)
        if not flat_phrases:
            return

        unique_phrases = list(dict.fromkeys(flat_phrases))
        phrase_indices = {phrase: index for index, phrase in enumerate(unique_phrases)}
        inverse = np.fromiter(
            (phrase_indices[phrase] for phrase in flat_phrases),
            dtype=np.int64,
            count=len(flat_phrases),
        )
        if checkpoint_dir:
            checkpoint_dir = checkpoint_dir / self.fingerprint
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
        chunks = []
        block_size = 4096
        dimension = None
        for block_start in range(0, len(unique_phrases), block_size):
            block_end = min(block_start + block_size, len(unique_phrases))
            part_path = (
                checkpoint_dir / f"{block_start}-{block_end}.npy" if checkpoint_dir else None
            )
            block = None
            if part_path and part_path.exists():
                try:
                    loaded = np.load(part_path, allow_pickle=False)
                    if (
                        loaded.ndim == 2
                        and loaded.shape[0] == block_end - block_start
                        and loaded.dtype == np.float32
                        and np.isfinite(loaded).all()
                    ):
                        block = loaded
                except (OSError, ValueError, EOFError):
                    pass
            if block is None:
                batches = []
                for start in range(block_start, block_end, batch_size):
                    encoded = self.encoder.encode(
                        unique_phrases[start : min(start + batch_size, block_end)]
                    )
                    vectors = _normalize_rows(encoded)
                    if (
                        vectors.shape[0] != min(batch_size, block_end - start)
                        or not np.isfinite(vectors).all()
                    ):
                        raise ValueError("Semantic encoder returned invalid vectors")
                    batches.append(vectors)
                block = np.concatenate(batches, axis=0)
                if part_path:
                    descriptor, temporary = tempfile.mkstemp(prefix=".part.", dir=checkpoint_dir)
                    try:
                        with os.fdopen(descriptor, "wb") as handle:
                            np.save(handle, block, allow_pickle=False)
                            handle.flush()
                            os.fsync(handle.fileno())
                        os.replace(temporary, part_path)
                    finally:
                        if os.path.exists(temporary):
                            os.unlink(temporary)
            dimension = block.shape[1] if dimension is None else dimension
            if block.shape[1] != dimension:
                raise ValueError("Semantic checkpoint embedding dimensions disagree")
            chunks.append(block)
            if len(unique_phrases) > block_size:
                print(
                    f"Semantic phrases: {block_end}/{len(unique_phrases)} unique, {len(flat_phrases)} regions",
                    flush=True,
                )
        self.embeddings = np.concatenate(chunks, axis=0)[inverse]

    def _load_cache(self, cache_path: Path) -> bool:
        if not cache_path.exists():
            return False
        try:
            with np.load(cache_path, allow_pickle=False) as cached:
                cached_fingerprint = str(cached["fingerprint"].item())
                if cached_fingerprint != self.fingerprint:
                    return False
                cached_paths = cached["image_paths"].astype(str).tolist()
                if cached_paths != self.image_paths:
                    return False
                offsets = cached["offsets"].astype(np.int64, copy=False)
                embeddings = cached["embeddings"].astype(np.float32, copy=False)
                expected_offsets = np.cumsum(
                    [0] + [len(phrases) for phrases in self.region_phrases]
                )
                if not np.array_equal(offsets, expected_offsets):
                    return False
                if embeddings.ndim != 2 or embeddings.shape[0] != int(expected_offsets[-1]):
                    return False
                self.offsets = offsets
                self.embeddings = embeddings
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            return False
        return True

    def _save_cache(self, cache_path: Path) -> None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(
            prefix=f".{cache_path.name}.", dir=cache_path.parent
        )
        try:
            with os.fdopen(descriptor, "wb") as handle:
                np.savez_compressed(
                    handle,
                    fingerprint=np.asarray(self.fingerprint),
                    image_paths=np.asarray(self.image_paths),
                    offsets=self.offsets,
                    embeddings=self.embeddings,
                )
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, cache_path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)


class BlipTextEncoder:
    def __init__(self, device):
        import torch
        from model import load_backbone
        from dataset import digest

        backbone = load_backbone(semantic=True)
        self.cache_key = "coco-blip-64:" + digest(Path(__file__))
        self.text_encoder = backbone.text_encoder.to(device)
        self.text_proj = backbone.text_proj.to(device)
        self.tokenizer = backbone.tokenizer
        self.device = device
        self.max_length = 64
        self.torch = torch
        self.functional = torch.nn.functional

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        tokens = self.tokenizer(
            list(texts),
            padding="longest",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)
        with self.torch.no_grad():
            output = self.text_encoder(
                tokens.input_ids,
                attention_mask=tokens.attention_mask,
                return_dict=True,
                mode="text",
            )
            features = self.text_proj(output.last_hidden_state[:, 0, :])
            features = self.functional.normalize(features, dim=-1)
        return features.cpu().numpy().astype(np.float32, copy=False)


def gallery_index(device):
    from dataset import OUTPUT, read

    def records():
        for key in read("gallery.json"):
            path = OUTPUT / "attributes" / f"{key}.json"
            row = json.loads(path.read_bytes())
            if row["image_path"] != f"unlabeled2017/{key:012d}.jpg":
                raise ValueError(f"Gallery ordering mismatch: {path}")
            yield row

    return FineGrainedSemanticIndex(
        list(records()), BlipTextEncoder(device), OUTPUT / "regions.npz", encode_batch_size=64
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    index = gallery_index(parser.parse_args().device)
    print(f"{len(index.image_paths)} images, {len(index.embeddings)} regions")
