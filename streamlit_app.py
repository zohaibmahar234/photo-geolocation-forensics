"""
Streamlit demo for Streamlit Community Cloud. Upload a street-level photo;
the model predicts where on Earth it was taken.

Needs `geo_model.pt` (from `python src/train_head.py --train_npz ...
--test_npz ... --out geo_model.pt`) committed to this repo, next to this
file. See README's "Deploy" section.
"""
import os
import sys

import streamlit as st
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from geo_cells import haversine_km, to_xyz, xyz_to_latlon  # noqa: E402
from train_head import MLPHead  # noqa: E402

MODEL_PATH = "geo_model.pt"

st.set_page_config(page_title="Find Where a Photo Was Taken")
st.title("Find Where a Photo Was Taken")
st.write(
    "A frozen CLIP ViT-B/32 encoder + a classification head over ~1,000 "
    "geographic cells, trained on OpenStreetView-5M. Upload a street-level "
    "photo to get a predicted (lat, lon)."
)


@st.cache_resource
def load_clip():
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    model.eval()
    return model, preprocess


@st.cache_resource
def load_head():
    if not os.path.exists(MODEL_PATH):
        return None, None, None
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    head = MLPHead(ckpt["in_dim"], ckpt["n_cells"])
    head.load_state_dict(ckpt["state_dict"])
    head.eval()
    return head, ckpt["cell_lat"], ckpt["cell_lon"]


head, cell_lat, cell_lon = load_head()
if head is None:
    st.warning(
        "No trained geo_model.pt found in this repo yet — train with "
        "src/train_head.py and commit geo_model.pt next to this file."
    )

image_file = st.file_uploader("Street-level photo", type=["jpg", "jpeg", "png"])

if image_file is not None and head is not None and st.button("Predict location"):
    with st.spinner("Running CLIP + geo-cell classifier..."):
        image = Image.open(image_file).convert("RGB")
        clip_model, preprocess = load_clip()
        x = preprocess(image).unsqueeze(0)
        with torch.no_grad():
            feat = clip_model.encode_image(x)
            feat = feat / feat.norm(dim=-1, keepdim=True)
            probs = head(feat).softmax(-1)[0].numpy()

        top = probs.argsort()[::-1][:5]
        d_to_best = haversine_km(cell_lat[top[0]], cell_lon[top[0]], cell_lat[top], cell_lon[top])
        near = top[d_to_best < 500]
        xyz = (to_xyz(cell_lat[near], cell_lon[near]) * probs[near, None]).sum(0)
        lat, lon = xyz_to_latlon(xyz)

    st.success(f"Predicted location: **{lat:.3f}, {lon:.3f}**")
    st.map({"lat": [lat], "lon": [lon]})
