"""Vision Transformer Explorer: an interactive look at what a trained ViT sees.

Run:
    streamlit run app.py

Pick a test image (or upload your own), see the prediction, and explore how the
model splits the image into patch tokens and where each layer and head attends.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch

from predict import prepare_image, to_model_input
from vit import count_parameters
from vit.data import build_transforms, get_dataset_info
from vit.utils import load_checkpoint
from vit.visualization import (
    attention_rollout,
    draw_patch_grid,
    overlay_attention,
    patch_sequence_montage,
    plot_positional_embedding_similarity,
    to_uint8_image,
    upscale,
)

DISPLAY_PX = 224
IMG_WIDTH = 260
HIGHLIGHT = (0, 220, 255)  # cyan box marking the selected query patch

st.set_page_config(page_title="Vision Transformer Explorer", layout="wide")


# --------------------------------------------------------------------------- #
# Cached resources
# --------------------------------------------------------------------------- #
@st.cache_resource
def load_model(path: str, modified: float):  # `modified` reloads the model when the file is re-saved
    model, ckpt = load_checkpoint(path, "cpu")  # one image at a time: CPU is plenty
    return model, ckpt


@st.cache_resource
def load_test_set(name: str, data_dir: str):
    info = get_dataset_info(name)
    return info.cls(data_dir, train=False, download=True, transform=build_transforms(name, train=False))


@torch.no_grad()
def run_model(model, x: torch.Tensor):
    logits, attentions = model(x, return_attention=True)
    probs = logits.softmax(dim=1)[0].numpy()
    return probs, [a[0] for a in attentions]  # per layer: (heads, T, T)


# --------------------------------------------------------------------------- #
# Sidebar: model and input
# --------------------------------------------------------------------------- #
st.title("Vision Transformer Explorer")
st.caption("See how a Vision Transformer turns an image into a sequence of patch tokens, and where its attention goes.")

checkpoints = sorted(Path("checkpoints").glob("*/best.pt"))
if not checkpoints:
    st.warning("No trained model found. Train one first, for example:\n\n`python train.py --config configs/mnist.yaml`")
    st.stop()

with st.sidebar:
    st.header("Model")
    ckpt_path = st.selectbox("Checkpoint", checkpoints, format_func=lambda p: p.parent.name)
    model, ckpt = load_model(str(ckpt_path), ckpt_path.stat().st_mtime)
    cfg = ckpt["config"]
    dataset = cfg["dataset"]["name"]
    info = get_dataset_info(dataset)
    m = cfg["model"]
    grid, patch = model.grid_size, model.patch_embed.patch_size
    st.markdown(
        f"""
| | |
|---|---|
| Dataset | `{dataset}` |
| Patch size | {patch}x{patch} ({grid}x{grid} = {grid * grid} patches) |
| Embedding dim | {m['embed_dim']} |
| Encoder layers | {m['depth']} |
| Attention heads | {m['num_heads']} |
| Parameters | {count_parameters(model):,} |
| Best val accuracy | {ckpt.get('val_acc', float('nan')):.2%} (epoch {ckpt.get('epoch', '?')}) |
"""
    )

    st.header("Input")
    source = st.radio("Image source", ["Test-set image", "Upload your own"], horizontal=True)
    true_label = None
    if source == "Test-set image":
        test_set = load_test_set(dataset, cfg["dataset"]["data_dir"])
        if "idx" not in st.session_state:
            st.session_state.idx = 0
        if st.button("Random image", width="stretch"):
            st.session_state.idx = int(np.random.randint(len(test_set)))
        idx = st.number_input("Test image index", 0, len(test_set) - 1, key="idx")
        x, true_label = test_set[int(idx)]
        x = x.unsqueeze(0)
    else:
        upload = st.file_uploader("Image file", type=["png", "jpg", "jpeg", "bmp", "webp"])
        if upload is None:
            st.info("Upload an image to classify it.")
            st.stop()
        raw = cv2.imdecode(np.frombuffer(upload.getvalue(), np.uint8), cv2.IMREAD_UNCHANGED)
        if raw is None:
            st.error("Could not read that file as an image.")
            st.stop()
        x = to_model_input(prepare_image(raw, dataset), dataset)
        if dataset == "mnist":
            st.caption("Preprocessed with OpenCV into MNIST format: white digit on black, cropped, "
                       "fitted to 20x20 and centred by mass on a 28x28 canvas.")

    alpha = st.slider("Heat-map opacity", 0.0, 1.0, 0.55, 0.05)

probs, attentions = run_model(model, x)
image = upscale(to_uint8_image(x[0], info.mean, info.std), max(1, DISPLAY_PX // info.img_size))
pred = int(probs.argmax())
layers, heads = len(attentions), attentions[0].shape[0]

# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #
c1, c2, c3 = st.columns([1, 1, 1.4])
with c1:
    st.subheader("Input")
    st.image(image, width=IMG_WIDTH)
with c2:
    st.subheader("Attention rollout")
    rollout = attention_rollout([a.unsqueeze(0) for a in attentions])[0].numpy().reshape(grid, grid)
    st.image(overlay_attention(image, rollout, alpha), width=IMG_WIDTH)
with c3:
    st.subheader("Prediction")
    st.metric("Predicted class", info.classes[pred], f"{probs[pred]:.1%} confidence", delta_color="off")
    if true_label is not None:
        verdict = "correct" if pred == int(true_label) else "incorrect"
        st.markdown(f"True label: **{info.classes[int(true_label)]}** ({verdict})")
    chart = pd.DataFrame({"Class": list(info.classes), "Probability": probs})
    st.bar_chart(chart, x="Class", y="Probability", horizontal=True, color="#257de0", height=280)

# --------------------------------------------------------------------------- #
# Exploration tabs
# --------------------------------------------------------------------------- #
tab_heads, tab_patch, tab_tokens, tab_pos = st.tabs(
    ["Layers and heads", "Patch-to-patch attention", "Patch tokens", "Positional embeddings"]
)

with tab_heads:
    st.markdown("How strongly the **[CLS] token**, whose final state is classified, attends to each patch.")
    layer = st.slider("Encoder layer", 1, layers, layers, key="layer_heads")
    cls_attn = attentions[layer - 1][:, 0, 1:].numpy()  # (heads, N)
    cols = st.columns(heads + 1)
    with cols[0]:
        st.image(overlay_attention(image, cls_attn.mean(0).reshape(grid, grid), alpha), caption="Mean of heads",
                 width="stretch")
    for h in range(heads):
        with cols[h + 1]:
            st.image(overlay_attention(image, cls_attn[h].reshape(grid, grid), alpha), caption=f"Head {h + 1}",
                     width="stretch")

with tab_patch:
    st.markdown("Pick a **query patch** (cyan box) and see which other patches it attends to.")
    s1, s2, s3, s4 = st.columns(4)
    row = s1.slider("Patch row", 1, grid, (grid + 1) // 2)
    col = s2.slider("Patch column", 1, grid, (grid + 1) // 2)
    p_layer = s3.slider("Layer", 1, layers, 1, key="layer_patch")
    head_opt = s4.selectbox("Head", ["Mean of heads"] + [f"Head {h + 1}" for h in range(heads)], key="head_patch")
    q = (row - 1) * grid + (col - 1)
    attn = attentions[p_layer - 1][:, 1 + q, 1:].numpy()  # (heads, N): query patch -> all patches
    attn = attn.mean(0) if head_opt == "Mean of heads" else attn[int(head_opt.split()[-1]) - 1]

    scale = image.shape[0] // info.img_size
    px = patch * scale
    boxed = overlay_attention(image, attn.reshape(grid, grid), alpha)
    cv2.rectangle(boxed, ((col - 1) * px, (row - 1) * px), (col * px - 1, row * px - 1), HIGHLIGHT, 2)
    marked = draw_patch_grid(image, px)
    cv2.rectangle(marked, ((col - 1) * px, (row - 1) * px), (col * px - 1, row * px - 1), HIGHLIGHT, 2)
    v1, v2, _ = st.columns([1, 1, 1.4])
    v1.image(marked, caption=f"Query patch #{q + 1} (row {row}, column {col})", width=IMG_WIDTH)
    v2.image(boxed, caption=f"Where it attends: layer {p_layer}, {head_opt.lower()}", width=IMG_WIDTH)
    top = np.argsort(attn)[::-1][:5]
    st.caption("Most-attended patches: " + ", ".join(f"#{i + 1} ({attn[i]:.1%})" for i in top))

with tab_tokens:
    n = grid * grid
    st.markdown(
        f"The image is cut into a **{grid}x{grid} grid of {patch}x{patch} patches**. Each patch is flattened "
        f"({patch}·{patch}·{info.in_channels} = {patch * patch * info.in_channels} values) and linearly projected "
        f"to a {m['embed_dim']}-dimensional token. A learnable [CLS] token is prepended, giving a sequence of "
        f"**{n + 1} tokens**."
    )
    small = to_uint8_image(x[0], info.mean, info.std)
    t1, t2 = st.columns([1, 2.2])
    t1.image(draw_patch_grid(image, patch * (image.shape[0] // info.img_size), label=True),
             caption="Patch grid (reading order)", width=IMG_WIDTH)
    t2.image(patch_sequence_montage(small, patch, per_row=grid * 2, scale=image.shape[0] // info.img_size),
             caption=f"The same image as a sequence of {n} patch tokens", width="stretch")
    st.table(pd.DataFrame({
        "Stage": ["Input image", "Patch embedding", "+ [CLS] token", "+ positional embedding",
                  f"{layers} x encoder block", "[CLS] -> MLP head"],
        "Shape": [f"(1, {info.in_channels}, {info.img_size}, {info.img_size})", f"(1, {n}, {m['embed_dim']})",
                  f"(1, {n + 1}, {m['embed_dim']})", f"(1, {n + 1}, {m['embed_dim']})",
                  f"(1, {n + 1}, {m['embed_dim']})", f"(1, {info.num_classes})"],
    }))

with tab_pos:
    st.markdown(
        "Self-attention has no built-in notion of order, so ViT learns one **positional embedding per patch "
        "position**. Each small tile shows how similar one position's embedding is to every other position: "
        "a trained model learns that nearby patches (and patches in the same row or column) are related."
    )
    p1, _ = st.columns([1.2, 1])
    p1.pyplot(plot_positional_embedding_similarity(model.pos_embed, grid))
