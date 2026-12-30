"""Demo: classify a photo and see which parts of it the transformer used. Run: streamlit run app.py"""

from pathlib import Path

import matplotlib
import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageOps

from vit import data
from vit.attention import attention_map, attention_rollout
from vit.checkpoint import load_model

SAMPLES = Path(__file__).parent / "samples"
DISPLAY_SIZE = 384


@st.cache_resource
def get_model():
    return load_model()


def shrink(photo: Image.Image) -> Image.Image:
    """Crop to a centered square and shrink to the 32 x 32 pixels the model was trained on."""
    return ImageOps.fit(ImageOps.exif_transpose(photo).convert("RGB"), (32, 32), Image.Resampling.LANCZOS)


def overlay(photo: Image.Image, heat: torch.Tensor) -> Image.Image:
    size = (DISPLAY_SIZE, DISPLAY_SIZE)
    heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)
    colors = matplotlib.colormaps["inferno"](heat.numpy())[:, :, :3]
    colors = Image.fromarray((colors * 255).astype(np.uint8)).resize(size, Image.Resampling.BICUBIC)
    return Image.blend(photo.resize(size, Image.Resampling.NEAREST), colors, 0.6)


st.set_page_config(page_title="Vision transformer", layout="wide")
st.title("What does a vision transformer look at?")
st.write("A transformer written from scratch sorts a photo into one of ten classes: " + ", ".join(data.CLASSES) + ".")

with st.sidebar:
    upload = st.file_uploader("Upload a photo", type=["png", "jpg", "jpeg", "webp"])
    sample = st.selectbox("Or pick a test photo", sorted(path.stem for path in SAMPLES.glob("*.png")))
    view = st.radio("Attention to show", ["All blocks combined", "One block"])
    block, head = None, None
    if view == "One block":
        config = get_model().config
        block = st.slider("Block", 1, config.depth, config.depth)
        choice = st.selectbox("Head", ["Average", *range(1, config.heads + 1)])
        head = None if choice == "Average" else choice - 1

try:
    photo = shrink(Image.open(upload if upload else SAMPLES / f"{sample}.png"))
except OSError:
    st.error("That file could not be read as an image. Try a PNG or JPEG.")
    st.stop()

model = get_model()
pixels = torch.from_numpy(np.array(photo)).permute(2, 0, 1)[None]
with torch.no_grad():
    logits, attention = model(data.normalize(pixels), return_attention=True)
probabilities = logits.softmax(1)[0]
attention = [weights[0] for weights in attention]
if block is None:
    heat = attention_rollout(attention, model.config.grid_size)
else:
    heat = attention_map(attention[block - 1], model.config.grid_size, head)

left, middle, right = st.columns(3)
left.subheader("Model input")
left.image(photo.resize((DISPLAY_SIZE, DISPLAY_SIZE), Image.Resampling.NEAREST))
left.caption("32 x 32 pixels, cut into 64 patches")
middle.subheader("Where it looked")
middle.image(overlay(photo, heat))
middle.caption("Bright patches fed the most into the answer, judged by attention weights")
right.subheader(f"Answer: {data.CLASSES[probabilities.argmax()]}")
for index in probabilities.argsort(descending=True)[:5].tolist():
    right.progress(probabilities[index].item(), text=f"{data.CLASSES[index]}: {probabilities[index]:.1%}")
if upload:
    right.caption("The model always picks one of its ten classes, even for a photo of something else.")
