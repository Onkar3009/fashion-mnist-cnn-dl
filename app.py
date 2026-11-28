"""Compare training curves and classify a sample garment or uploaded image."""
import json
import pandas as pd
from PIL import Image, UnidentifiedImageError
import streamlit as st
import torch
from src.dl_pipeline import CLASSES, MODELS, SAMPLES, network, predict

st.set_page_config(page_title="Clothing Image Classifier")
st.title("Clothing Image Classifier")
if not (MODELS/"dl_history.json").exists():
    st.info("Run python train.py to prepare weights and samples.")
    st.stop()
@st.cache_resource
def weights(modified):
    net = network()
    net.load_state_dict(torch.load(MODELS/"fashion_cnn.pth",map_location="cpu",weights_only=True))
    return net.eval()
net = weights((MODELS/"fashion_cnn.pth").stat().st_mtime_ns)
history = pd.DataFrame(json.loads((MODELS/"dl_history.json").read_text())["history"]).set_index("epoch")
for metric in ["loss","accuracy"]:
    st.subheader(metric.capitalize())
    st.line_chart(history[["train_"+metric,"validation_"+metric]])
# Show the actual pixels used for inference alongside class probabilities.
source = st.radio("Image source",["Test sample","Upload"],horizontal=True)
if source=="Test sample":
    index = st.selectbox("Sample class",range(10),format_func=CLASSES.__getitem__)
    file = SAMPLES/f"{index}.png"
else:
    file = st.file_uploader("Choose a centered garment on a dark background",type=["png","jpg","jpeg","webp"])
    if file is None:
        st.stop()
try:
    with Image.open(file) as image:
        gray,probs = predict(net,image)
except (OSError,UnidentifiedImageError,Image.DecompressionBombError):
    st.error("Choose a readable image.")
    st.stop()
top = pd.Series(probs,index=CLASSES,name="Probability").nlargest(3)
st.image(gray,width=168,caption="28 × 28 model input")
st.metric("Predicted class",top.index[0],f"{top.iloc[0]:.1%}")
st.bar_chart(top,horizontal=True)
