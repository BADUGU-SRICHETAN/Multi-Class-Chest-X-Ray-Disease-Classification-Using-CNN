import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import requests


# =========================================================
# Page Configuration
# =========================================================

st.set_page_config(
    page_title="Chest X-Ray Disease Classification",
    page_icon="🫁",
    layout="centered"
)


# =========================================================
# Title
# =========================================================

st.title("🫁 Chest X-Ray Disease Classification")

st.write(
    "Upload a chest X-ray image to classify it into one "
    "of four categories."
)


# =========================================================
# Class Names
# =========================================================

class_names = [
    "COVID",
    "Lung_Opacity",
    "Normal",
    "Viral Pneumonia"
]


# =========================================================
# Load Model
# =========================================================

MODEL_URL = "https://huggingface.co/Srichetan/covid-vgg16-model/resolve/main/covid_vgg16_model.keras"
MODEL_PATH = "covid_vgg16_model.keras"


@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):

        with st.spinner("Downloading model..."):

            response = requests.get(MODEL_URL)

            if response.status_code != 200:
                st.error("Failed to download the model.")
                st.stop()

            with open(MODEL_PATH, "wb") as f:
                f.write(response.content)

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    return model


model = load_model()


# =========================================================
# File Upload
# =========================================================

uploaded_file = st.file_uploader(
    "Upload a Chest X-Ray",
    type=["jpg", "jpeg", "png"]
)


# =========================================================
# Prediction
# =========================================================

if uploaded_file is not None:

    # Load image
    image = Image.open(
        uploaded_file
    ).convert("RGB")


    # Display original image
    st.subheader("Uploaded X-Ray")

    st.image(
        image,
        caption="Chest X-Ray",
        use_container_width=True
    )


    # =====================================================
    # Preprocessing
    # =====================================================

    image_resized = image.resize(
        (224, 224)
    )

    image_array = np.array(
        image_resized
    )

    image_array = image_array / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )


    # =====================================================
    # Prediction
    # =====================================================

    prediction = model.predict(
        image_array,
        verbose=0
    )[0]


    # Get predicted class
    predicted_index = np.argmax(
        prediction
    )

    predicted_class = class_names[
        predicted_index
    ]

    confidence = (
        prediction[predicted_index] * 100
    )


    # =====================================================
    # Display Prediction
    # =====================================================

    st.subheader("Prediction")

    st.success(
        f"Predicted Class: {predicted_class}"
    )

    st.info(
        f"Confidence: {confidence:.2f}%"
    )


    # =====================================================
    # Display Probabilities
    # =====================================================

    st.subheader("Class Probabilities")

    for class_name, probability in zip(
        class_names,
        prediction
    ):

        st.write(
            f"**{class_name}:** "
            f"{probability * 100:.2f}%"
        )


    # =====================================================
    # Probability Chart
    # =====================================================

    probability_dict = {
        class_name: float(probability)
        for class_name, probability in zip(
            class_names,
            prediction
        )
    }

    st.bar_chart(
        probability_dict
    )


# =========================================================
# Disclaimer
# =========================================================

st.divider()

st.warning(
    "⚠️ Educational/Research Use Only: "
    "This application is not a medical diagnostic tool "
    "and should not be used for clinical decision-making."
)
