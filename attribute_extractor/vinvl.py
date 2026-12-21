#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
VinVL Batch Feature Extraction
"""

import argparse
import json
import os
import sys

import cv2
import torch
from PIL import Image
from pathlib import Path
from dataset import DATA, OUTPUT, checked, read

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vendor"))

from maskrcnn_benchmark.config import cfg
from maskrcnn_benchmark.data.transforms import build_transforms
from maskrcnn_benchmark.utils.model_serialization import strip_prefix_if_present
from scene_graph_benchmark.config import sg_cfg


def cv2_to_pil(img):
    return Image.fromarray(cv2.cvtColor(img.copy(), cv2.COLOR_BGR2RGB))


def postprocess_attr(labelmap, labels, scores):
    common = {
        "white",
        "black",
        "blue",
        "green",
        "red",
        "brown",
        "yellow",
        "small",
        "large",
        "silver",
        "wooden",
        "wood",
        "orange",
        "gray",
        "grey",
        "metal",
        "pink",
        "tall",
        "long",
        "dark",
        "purple",
    }
    aliases = {"blonde": "blond"}
    result = {}
    for label, score in zip(labels, scores):
        label = labelmap[label]
        if label in common and score < 0.1:
            continue
        label = aliases.get(label, label)
        result[label] = result.get(label, 0) + score
    if result:
        sorted_items = sorted(result.items(), key=lambda x: x[1])
        return list(zip(*sorted_items))
    return [[], []]


def detect_objects(model, transforms, img):
    img_tensor, _ = transforms(cv2_to_pil(img), target=None)
    img_tensor = img_tensor.to(model.device)
    with torch.no_grad():
        pred = model(img_tensor)[0].to("cpu")
    pred = pred.resize((img.shape[1], img.shape[0]))
    boxes = pred.bbox.tolist()
    classes = pred.get_field("labels").tolist()
    scores = pred.get_field("scores").tolist()
    if "attr_scores" in pred.extra_fields:
        attr_scores = pred.get_field("attr_scores")
        attr_labels = pred.get_field("attr_labels")
        return [
            {
                "rect": b,
                "class": c,
                "conf": s,
                "attr": a[a_c > 0.01].tolist(),
                "attr_conf": a_c[a_c > 0.01].tolist(),
            }
            for b, c, s, a, a_c in zip(boxes, classes, scores, attr_labels, attr_scores)
        ]
    return [{"rect": b, "class": c, "conf": s} for b, c, s in zip(boxes, classes, scores)]


class VinVLFeatureExtractor:
    def __init__(
        self,
        config_path=None,
        labelmap_path=None,
        device="cuda",
        threshold=0.2,
    ):
        self.config_path = config_path or str(HERE / "vinvl.yaml")
        self.model_weight_path = checked("vinvl_vg_x152c4.pth")
        self.labelmap_path = labelmap_path or HERE / "vendor/labels.json"
        self.threshold = threshold
        self.device = torch.device(device)

        print(f"Loading config: {self.config_path}")
        local_cfg = cfg.clone()
        local_cfg.set_new_allowed(True)
        local_cfg.merge_from_other_cfg(sg_cfg)
        local_cfg.set_new_allowed(False)
        local_cfg.merge_from_file(self.config_path)
        local_cfg.MODEL.DEVICE = str(self.device)
        local_cfg.freeze()

        from scene_graph_benchmark.AttrRCNN import AttrRCNN

        print(f"Loading model: {self.model_weight_path}")
        self.model = AttrRCNN(local_cfg)
        self.model.to(self.device)
        self.model.eval()
        checkpoint = torch.load(self.model_weight_path, map_location="cpu", weights_only=True)
        weights = strip_prefix_if_present(checkpoint.get("model", checkpoint), "module.")
        self.model.load_state_dict(weights, strict=True)

        allmap = json.loads(Path(self.labelmap_path).read_bytes())
        self.labelmap = {int(v): k for k, v in allmap["label_to_idx"].items()}
        self.attr_labelmap = {int(v): k for k, v in allmap["attribute_to_idx"].items()}
        self.transforms = build_transforms(local_cfg, is_train=False)
        print(f"VinVL loaded on {self.device}")

    def extract(self, image_path):
        if not os.path.exists(image_path):
            return {"error": f"Image not found: {image_path}"}
        img = cv2.imread(image_path)
        if img is None:
            return {"error": f"Cannot read image: {image_path}"}
        dets = detect_objects(self.model, self.transforms, img)
        for d in dets:
            d["class"] = self.labelmap[d["class"]]
        if dets and "attr" in dets[0]:
            for d in dets:
                d["attr"], d["attr_conf"] = postprocess_attr(
                    self.attr_labelmap, d["attr"], d["attr_conf"]
                )
        dets = [d for d in dets if d["conf"] >= self.threshold]
        return {"image_path": image_path, "num_objects": len(dets), "objects": dets}


def extract_gallery(device):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    model = VinVLFeatureExtractor(device=device)
    folder = OUTPUT / "attributes"
    folder.mkdir(exist_ok=True)
    for i, key in enumerate(read("gallery.json"), 1):
        path = folder / f"{key}.json"
        if path.exists():
            continue
        relative = f"unlabeled2017/{key:012d}.jpg"
        record = model.extract(str(DATA / "coco" / relative))
        if "error" in record:
            raise RuntimeError(record["error"])
        # Only object names and ordered attributes enter the semantic index.
        objects = [
            {"class": obj["class"], "attr": obj.get("attr", [])} for obj in record["objects"]
        ]
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(image_path=relative, objects=objects)))
        tmp.replace(path)
        if i % 100 == 0:
            print("Extracted", i, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    extract_gallery(parser.parse_args().device)
