import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
import os

# -----------------------------
# Page configuration
# -----------------------------

st.set_page_config(
    page_title="Digit Recognition",
    page_icon="🔢",
    layout="centered"
)


# -----------------------------
# Load trained model
# -----------------------------

@st.cache_resource
def load_digit_model():
    model_path = os.path.join("models", "best_digit_model.keras")
    return load_model(model_path)

model = load_digit_model()


# -----------------------------
# Image preprocessing
# -----------------------------

def preprocess_image(image):

    # 1. Convert to grayscale
    image = image.convert("L")

    # 2. Convert to numpy array
    img = np.array(image)

    # 3. Ensure white digit on black background
    if img.mean() > 127:
        img = 255 - img

    # 4. Remove weak background noise
    img[img < 50] = 0

    # 5. Find pixels belonging to the digit
    coords = np.argwhere(img > 0)

    # Handle completely blank images
    if coords.size == 0:
        return None

    # 6. Find bounding box
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)

    # 7. Crop around the digit
    img = img[
        y_min:y_max + 1,
        x_min:x_max + 1
    ]

    # 8. Resize while preserving aspect ratio
    height, width = img.shape

    if height > width:
        new_height = 20
        new_width = max(1, int(width * (20 / height)))
    else:
        new_width = 20
        new_height = max(1, int(height * (20 / width)))

    digit_image = Image.fromarray(img)

    digit_image = digit_image.resize(
        (new_width, new_height)
    )

    digit_array = np.array(digit_image)

    # 9. Create 28 x 28 black canvas
    canvas = np.zeros(
        (28, 28),
        dtype=np.uint8
    )

    # 10. Center the digit
    x_offset = (28 - new_width) // 2
    y_offset = (28 - new_height) // 2

    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = digit_array

    # 11. Normalize
    canvas = canvas.astype("float32") / 255.0

    # 12. Add channel dimension
    canvas = np.expand_dims(
        canvas,
        axis=-1
    )

    # 13. Add batch dimension
    canvas = np.expand_dims(
        canvas,
        axis=0
    )

    return canvas


# -----------------------------
# Prediction function
# -----------------------------

def predict_digit(image):

    processed_image = preprocess_image(image)

    if processed_image is None:
        return None, None, None

    probabilities = model.predict(
        processed_image,
        verbose=0
    )[0]

    predicted_digit = np.argmax(probabilities)
    confidence = np.max(probabilities)

    return predicted_digit, confidence, probabilities

# -----------------------------
# Application UI
# -----------------------------

st.title("🔢 Handwritten Digit Recognition")

st.write(
    "Upload an image containing a handwritten digit "
    "from **0 to 9**, and the CNN model will predict it."
)


uploaded_file = st.file_uploader(
    "Upload a handwritten digit",
    type=["png", "jpg", "jpeg"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.subheader("Uploaded Image")

    st.image(
        image,
        width=250
    )

    if st.button("Predict Digit"):

        digit, confidence, probabilities = predict_digit(image)

        if digit is None:

            st.error(
                "No digit was detected in the uploaded image."
            )

        else:

            st.success(
                f"Predicted Digit: {digit}"
            )

            st.write(
                f"Confidence: {confidence * 100:.2f}%"
            ) 

        st.subheader("Prediction Probabilities")

        probability_data = {
            "Digit": list(range(10)),
            "Probability": probabilities
        }

        st.bar_chart(
            probability_data,
            x="Digit",
            y="Probability"
        )