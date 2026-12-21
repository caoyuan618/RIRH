"""Frozen ChatIR BLIP, learnable text prompts and one shared hash projection."""

import sys

import torch
from torch import nn
from torch.nn import functional as F

from dataset import ROOT, checked


def load_backbone(*, semantic=False):
    source = ROOT / "BLIP"
    weights = checked("model_base_retrieval_coco.pth" if semantic else "chatir_weights.ckpt")
    vocab = checked("vocab.txt")
    sys.path.insert(0, str(source))
    from models import blip_itm
    from models.blip import interpolate_pos_embed
    from transformers import BertTokenizer

    def tokenizer():
        tok = BertTokenizer(vocab_file=str(vocab), do_lower_case=True)
        tok.add_special_tokens({"bos_token": "[DEC]", "additional_special_tokens": ["[ENC]"]})
        tok.enc_token_id = tok.additional_special_tokens_ids[0]
        return tok

    original = blip_itm.init_tokenizer
    blip_itm.init_tokenizer = tokenizer
    try:
        net = blip_itm.BLIP_ITM(
            med_config=str(source / "configs/med_config.json"), image_size=224, vit="base"
        )
    finally:
        blip_itm.init_tokenizer = original
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    state = checkpoint.get("model", checkpoint)
    key = "visual_encoder.pos_embed"
    state[key] = interpolate_pos_embed(state[key], net.visual_encoder)
    net.load_state_dict({k: state[k] for k in net.state_dict()}, strict=True)
    return net.eval().requires_grad_(False)


class RIRH(nn.Module):
    def __init__(self, *, bits=16, text_limit=504):
        super().__init__()
        self.backbone = load_backbone()
        self.text_limit = text_limit
        self.fc = nn.Linear(256, bits)
        nn.init.orthogonal_(self.fc.weight, gain=16.0)
        nn.init.zeros_(self.fc.bias)
        self.prompt = nn.Parameter(
            torch.randn(8, self.backbone.text_encoder.config.hidden_size) * 0.02
        )

    @torch.no_grad()
    def initialize(self, images):
        z = images @ self.fc.weight.T
        std = z.std(0).clamp_min(1e-6)
        self.fc.weight.div_(std[:, None])
        self.fc.bias.copy_(-z.mean(0) / std)

    def image(self, pixels):
        hidden = self.backbone.visual_encoder(pixels)[:, 0]
        return F.normalize(self.backbone.vision_proj(hidden), dim=-1)

    def tokenize(self, texts):
        return self.backbone.tokenizer(texts, truncation=True, max_length=self.text_limit)[
            "input_ids"
        ]

    def text(self, ids):
        batch = self.backbone.tokenizer.pad({"input_ids": ids}, return_tensors="pt").to(
            self.prompt.device
        )
        encoder = self.backbone.text_encoder
        words = encoder.embeddings.word_embeddings(batch.input_ids)
        mask = batch.attention_mask
        prompts = self.prompt.unsqueeze(0).expand(len(ids), -1, -1)
        x = torch.cat((words[:, :1], prompts, words[:, 1:]), 1)
        mask = torch.cat((mask[:, :1], mask.new_ones(prompts.shape[:2]), mask[:, 1:]), 1)
        out = encoder(inputs_embeds=x, attention_mask=mask, return_dict=True, mode="text")
        return F.normalize(self.backbone.text_proj(out.last_hidden_state[:, 0]), dim=-1)
