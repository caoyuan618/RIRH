# RIRH

**Enhancing Interactive Hashing Retrieval with Fine-Grained Augmented Questioning** *(AAAI 2027)*

Interactive image hashing retrieval on VisDial v1.0 (5,000 training pairs, 2,064 test dialogues, 50,000 gallery images). Training freezes the ChatIR BLIP backbone and learns 8 soft prompt tokens plus a shared linear hash projection (`256 → B`).

All dialogues, rewrites, pre-question Top-50/Top-4 candidates, and frozen image features are bundled under `data/`. No API key or raw COCO images are needed to train or evaluate.

## Setup

Python 3.10 and a BF16-capable CUDA GPU are recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download two external files into `data/`:

- `data/chatir_weights.ckpt` — [ChatIR checkpoint (Google Drive)](https://drive.google.com/file/d/16HXxAnZzRzTFo9Ay-5nftkRdJCHmUMJA/view?usp=sharing) (see [levymsn/ChatIR](https://github.com/levymsn/ChatIR))
- `data/vocab.txt` — [BERT uncased vocab](https://huggingface.co/google-bert/bert-base-uncased/resolve/main/vocab.txt)

```bash
curl -fL --retry 3 https://huggingface.co/google-bert/bert-base-uncased/resolve/main/vocab.txt -o data/vocab.txt
```

## Train & Evaluate

Use `--bits 16`, `32`, `64`, or `128`.

```bash
# Train from scratch (saves to outputs/rirh_{bits}.pt, supports --resume / --overwrite)
python train.py --bits 64

# Evaluate your checkpoint
python evaluate.py --bits 64

# Evaluate the bundled E90 reference adapter
python evaluate.py --bits 64 --reference
```

Results are written to `outputs/` as single-turn and cumulative Hits@10 over D0–D10.

## Files

- `model.py`, `train.py` — frozen BLIP wrapper, joint loss, and training loop
- `evaluate.py` — Hamming retrieval evaluation and duplicate-code bit flip
- `dataset.py` — data loading, D0–D10 query rule, and weight paths
- `dialogue.py`, `generate.py`, `attribute_extractor/` — optional dialogue regeneration pipeline (not needed for standard reproduction)
- `data/` — splits, cached features, candidates, E90 reference adapters, and E95 selector
- `BLIP/` — bundled inference code from [salesforce/BLIP](https://github.com/salesforce/BLIP)

## Acknowledgments & Licenses

This repository includes selected inference code from:

- `BLIP/` — [Salesforce BLIP](https://github.com/salesforce/BLIP) (BSD 3-Clause, see `BLIP/LICENSE.txt`; `med.py` and `vit.py` also include Apache 2.0 notices from Transformers and timm in `BLIP/LICENSE.Apache-2.0`)
- `attribute_extractor/vendor/` — [Microsoft Scene Graph Benchmark](https://github.com/microsoft/scene_graph_benchmark) and [maskrcnn-benchmark](https://github.com/facebookresearch/maskrcnn-benchmark) (MIT, see the bundled `LICENSE` files)

External datasets and weights follow their original publishers' terms: [ChatIR](https://github.com/levymsn/ChatIR), [VisDial](https://visualdialog.org/data), [COCO](https://cocodataset.org/#termsofuse), [VinVL](https://github.com/pzzhang/VinVL), and [BERT uncased vocab](https://huggingface.co/google-bert/bert-base-uncased).
