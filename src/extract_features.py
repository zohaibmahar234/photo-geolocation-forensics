"""
Run every street-view image through a frozen CLIP image encoder once, and
cache the resulting feature vectors to disk — training then never touches
the raw images again, which is what makes iterating on the classifier head
fast even though OSV-5M itself is 259GB.

    python extract_features.py --image_dir data/osv5m/images \
                                --meta_csv  data/osv5m/train.csv \
                                --out       features/train.npz

Requires: pip install open_clip_torch pillow
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
from PIL import Image


@torch.no_grad()
def extract(image_dir: str, meta_csv: str, out_path: str, batch_size: int = 256,
            model_name: str = "ViT-B-32", pretrained: str = "openai"):
    import open_clip

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    model = model.to(device).eval()

    meta = pd.read_csv(meta_csv, usecols=["id", "latitude", "longitude", "country"])
    ids = meta["id"].tolist()

    feats = np.zeros((len(ids), model.visual.output_dim), dtype=np.float32)
    batch_imgs, batch_idx = [], []

    def flush():
        if not batch_imgs:
            return
        x = torch.stack(batch_imgs).to(device)
        f = model.encode_image(x)
        f = f / f.norm(dim=-1, keepdim=True)
        feats[batch_idx] = f.cpu().numpy()
        batch_imgs.clear()
        batch_idx.clear()

    for i, img_id in enumerate(ids):
        path = f"{image_dir}/{img_id}.jpg"
        try:
            img = preprocess(Image.open(path).convert("RGB"))
        except FileNotFoundError:
            continue
        batch_imgs.append(img)
        batch_idx.append(i)
        if len(batch_imgs) == batch_size:
            flush()
    flush()

    np.savez(out_path, features=feats, lat=meta["latitude"].to_numpy(),
             lon=meta["longitude"].to_numpy(), country=meta["country"].to_numpy())
    print(f"saved {out_path}: {feats.shape}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_dir", required=True)
    ap.add_argument("--meta_csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=256)
    args = ap.parse_args()
    extract(args.image_dir, args.meta_csv, args.out, args.batch_size)
