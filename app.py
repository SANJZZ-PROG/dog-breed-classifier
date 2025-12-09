import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from pathlib import Path

# -------------------------------
# Load the trained model
# -------------------------------
@st.cache_resource
def load_model():
    # Load model path relative to this script
    script_dir = Path(__file__).resolve().parent
    model_path = script_dir / "dog_breed_classifier_model.h5"

    if not model_path.exists() or model_path.stat().st_size == 0:
        st.error(f"Model file not found or empty at: {model_path}")
        return None

    try:
        model = tf.keras.models.load_model(str(model_path))
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

    return model


model = load_model()

# -------------------------------
# Load class labels
# -------------------------------
def load_labels(path: str = "labels.txt"):
    script_dir = Path(__file__).resolve().parent
    labels_path = script_dir / path

    if not labels_path.exists():
        return []

    try:
        with open(labels_path, "r", encoding="utf-8") as f:
            labels = [line.strip() for line in f if line.strip()]
    except Exception as e:
        return []

    return labels


labels = load_labels()

# -------------------------------
# Preprocess image for prediction
# -------------------------------
def preprocess_image(img, img_size=(255, 255)):
    img = img.resize(img_size)
    arr = np.array(img).astype("float32") / 255.0

    # if grayscale, convert to 3 channels
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)

    arr = np.expand_dims(arr, axis=0)  # (1, h, w, c)
    return arr


# -------------------------------
# Predict function
# -------------------------------
def predict(image):
    if model is None:
        st.error("Model not loaded.")
        return "ModelMissing", 0.0

    img = preprocess_image(image)
    preds = model.predict(img, verbose=0)[0]  # shape: (num_classes,)

    idx = int(np.argmax(preds))

    # If labels failed to load, avoid IndexError
    if not labels:
        return f"class_{idx}", float(preds[idx])

    # If model has more classes than labels file
    if idx >= len(labels):
        st.error(
            f"Model predicted index {idx} "
            f"but labels file has only {len(labels)} entries."
        )
        return f"class_{idx}", float(preds[idx])

    return labels[idx], float(preds[idx])


# -------------------------------
# STREAMLIT UI
# -------------------------------
st.title("🐶 Dog Breed Classification Demo")
st.write("Upload an image of a dog to see the predicted breed.")

uploaded_file = st.file_uploader(
    "Upload a dog image", type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    if st.button("Predict"):
        with st.spinner("Analyzing..."):
            breed, conf = predict(image)
        st.success(f"Prediction: {breed}")
        st.write(f"Confidence: {conf:.2f}")