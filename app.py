import streamlit as st
import torch
from PIL import Image
from torchvision import transforms
from mymodel import build_model

@st.cache_resource
def load_model(checkpoint_path: str):
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    classes = ckpt["classes"]
    img_size = ckpt["img_size"]
    model = build_model(num_classes=len(classes), pretrained=False)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()
    tfms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return model, classes, img_size, tfms

st.set_page_config(page_title="Blood Cancer Detection", page_icon="🩸")
st.title("🩸 Blood Cancer Detection (BCD)")
st.write("Upload a blood smear image to classify as *cancer* or *normal*.")

ckpt_path = st.text_input("Checkpoint path", value="checkpoints/best.pt")
uploaded = st.file_uploader("Choose an image", type=["jpg","jpeg","png"])

if "loaded" not in st.session_state:
    st.session_state.loaded = False

if st.button("Load model"):
    try:
        model, classes, img_size, tfms = load_model(ckpt_path)
        st.session_state.model = model
        st.session_state.classes = classes
        st.session_state.tfms = tfms
        st.session_state.loaded = True
        st.success("Model loaded ✅")
    except Exception as e:
        st.error(f"Failed to load model: {e}")

if uploaded and st.session_state.loaded:
    st.image(uploaded, caption="Input image", use_column_width=True)
    if st.button("Predict"):
        try:
            img = Image.open(uploaded).convert("RGB")
            x = st.session_state.tfms(img).unsqueeze(0)
            with torch.no_grad():
                logits = st.session_state.model(x)
                probs = torch.softmax(logits, dim=1)[0]
                conf, idx = probs.max(dim=0)
                label = st.session_state.classes[idx.item()]
                st.subheader(f"Prediction: *{label}*")
                st.write(f"Confidence: {conf.item():.4f}")
        except Exception as e:
            st.error(f"Prediction failed: {e}")
elif uploaded and not st.session_state.loaded:
    st.info("Click *Load model* first.")
