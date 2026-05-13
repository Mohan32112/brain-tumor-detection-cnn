import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model

# Load model
model = load_model("brain_tumor_model.h5")

# Must match dataset folders
class_names = ['glioma', 'meningioma', 'no_tumor', 'pituitary']

st.title("🧠 Brain Tumor Detection AI System")
st.write("Upload MRI image and get prediction")

file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

def predict(img):
    img = cv2.imdecode(np.frombuffer(img.read(), np.uint8), 1)
    img = cv2.resize(img, (150,150))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    pred = model.predict(img)
    index = np.argmax(pred)

    return class_names[index]

if file is not None:
    st.image(file, caption="Uploaded MRI Image")

    result = predict(file)
    st.subheader("Prediction: " + result)