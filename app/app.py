import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

st.set_page_config(page_title="Plant Disease Classifier", layout="wide")

IMG_SIZE = 128

# --- Load model and class names ---
@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model('plant_disease_model.h5')
    with open('class_names.json', 'r') as f:
        class_names = json.load(f)
    return model, class_names

model, class_names = load_artifacts()

# --- Disease info notes (short, general guidance) ---
def get_disease_note(class_name):
    if 'healthy' in class_name.lower():
        return "✅ This plant appears healthy. No signs of disease detected."
    elif 'blight' in class_name.lower():
        return "⚠️ Blight detected. Often caused by fungal pathogens — consider removing affected leaves and improving air circulation."
    elif 'mosaic' in class_name.lower() or 'curl' in class_name.lower():
        return "⚠️ Viral infection detected. These typically spread via insects — consider pest control measures."
    elif 'mold' in class_name.lower() or 'spot' in class_name.lower():
        return "⚠️ Fungal or bacterial spot disease detected. Reduce leaf wetness and avoid overhead watering."
    elif 'mite' in class_name.lower():
        return "⚠️ Pest damage detected (spider mites). Consider miticide treatment or natural predators."
    else:
        return "⚠️ Disease detected. Consult a local agricultural expert for treatment specifics."

# --- UI ---
st.title("🌿 Plant Disease Classifier")
st.markdown("Upload a photo of a plant leaf (tomato, potato, or pepper) to detect potential disease.")

uploaded_file = st.file_uploader("Upload leaf image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Uploaded Image", use_column_width=True)

    # Preprocess
    img_resized = image.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img_resized)
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    predictions = model.predict(img_array, verbose=0)[0]
    pred_idx = np.argmax(predictions)
    pred_class = class_names[pred_idx]
    confidence = predictions[pred_idx] * 100

    with col2:
        st.subheader("Prediction")
        display_name = pred_class.replace('___', ' - ').replace('__', ' ').replace('_', ' ')
        st.metric("Detected Condition", display_name, delta=f"{confidence:.1f}% confidence")
        st.markdown(get_disease_note(pred_class))

        st.divider()
        st.markdown("**Top 3 predictions:**")
        top3_idx = np.argsort(predictions)[-3:][::-1]
        for idx in top3_idx:
            name = class_names[idx].replace('___', ' - ').replace('__', ' ').replace('_', ' ')
            st.write(f"- {name}: {predictions[idx]*100:.1f}%")

st.divider()
st.caption("Model: MobileNetV2 (transfer learning) | Trained on 20,638 images, 15 classes (PlantVillage dataset) | Validation accuracy: 87.5%")
st.caption("⚠️ This tool is for educational/portfolio purposes and is not a substitute for professional agricultural diagnosis.")