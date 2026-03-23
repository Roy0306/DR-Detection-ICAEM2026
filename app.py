import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# Page config
st.set_page_config(
    page_title="DR Detection System",
    page_icon="👁️",
    layout="centered"
)

# Load model
@st.cache_resource
def load_dr_model():
    model = load_model('DR_Model_ICAEM2026.keras')
    return model

# Grad-CAM function
def make_gradcam_heatmap(img_array, model):
    # Get the last conv layer output and predictions
    last_conv_layer = model.get_layer('top_conv')
    last_conv_model = tf.keras.Model(model.inputs, last_conv_layer.output)
    classifier_input = tf.keras.Input(shape=last_conv_layer.output.shape[1:])
    x = classifier_input
    found = False
    for layer in model.layers:
        if found:
            x = layer(x)
        if layer.name == 'top_conv':
            found = True
    classifier_model = tf.keras.Model(classifier_input, x)

    with tf.GradientTape() as tape:
        conv_outputs = last_conv_model(img_array)
        tape.watch(conv_outputs)
        preds = classifier_model(conv_outputs)
        pred_index = np.argmax(preds[0].numpy())
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap).numpy()
    heatmap = np.maximum(heatmap, 0)
    if heatmap.max() != 0:
        heatmap = heatmap / heatmap.max()
    return heatmap

# Preprocess image
def preprocess_image(image_bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (224, 224))
    img_array = np.expand_dims(img_resized / 255.0, axis=0)
    return img_rgb, img_resized, img_array

# UI
st.title("👁️ Diabetic Retinopathy Detection")
st.markdown("### AI-Powered Retinal Screening System")
st.markdown("Upload a retinal fundus image to detect Diabetic Retinopathy severity.")
st.markdown("---")

# Class info
class_names = ['No DR', 'Mild DR', 'Moderate DR', 'Severe DR', 'Proliferative DR']
class_colors = ['#2ecc71', '#f1c40f', '#e67e22', '#e74c3c', '#8e44ad']
class_descriptions = [
    "No signs of Diabetic Retinopathy detected.",
    "Mild signs of DR. Regular monitoring recommended.",
    "Moderate DR detected. Medical consultation advised.",
    "Severe DR detected. Urgent medical attention required.",
    "Proliferative DR detected. Immediate treatment required."
]

uploaded_file = st.file_uploader(
    "Upload Retinal Fundus Image",
    type=['png', 'jpg', 'jpeg'],
    help="Upload a clear retinal fundus photograph"
)

if uploaded_file is not None:
    with st.spinner("Analyzing retinal image..."):
        # Load model
        model = load_dr_model()

        # Preprocess
        image_bytes = uploaded_file.read()
        img_rgb, img_resized, img_array = preprocess_image(image_bytes)

        # Predict
        preds = model.predict(img_array, verbose=0)
        pred_class = np.argmax(preds[0])
        confidence = preds[0][pred_class] * 100

        # Grad-CAM
        heatmap = make_gradcam_heatmap(img_array, model)
        heatmap_resized = cv2.resize(heatmap, (224, 224))
        heatmap_colored = cv2.applyColorMap(
            np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        superimposed = cv2.addWeighted(img_resized, 0.6, heatmap_colored, 0.4, 0)

    # Results
    st.markdown("---")
    st.markdown("## 📊 Diagnosis Results")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("DR Severity", class_names[pred_class])
    with col2:
        st.metric("Confidence", f"{confidence:.1f}%")

    # Colored result box
    st.markdown(
        f'<div style="background-color:{class_colors[pred_class]}22; '
        f'border-left: 5px solid {class_colors[pred_class]}; '
        f'padding: 15px; border-radius: 5px; margin: 10px 0;">'
        f'<h4 style="color:{class_colors[pred_class]}">🔍 {class_names[pred_class]}</h4>'
        f'<p>{class_descriptions[pred_class]}</p>'
        f'</div>',
        unsafe_allow_html=True
    )

    # Confidence bar
    st.markdown("### Confidence Across All Classes")
    for i, (name, prob) in enumerate(zip(class_names, preds[0])):
        st.progress(float(prob), text=f"{name}: {prob*100:.1f}%")

    # Images
    st.markdown("---")
    st.markdown("## 👁️ Grad-CAM Visualization")
    st.markdown("*Red/warm regions indicate areas the model focused on for diagnosis*")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.image(img_resized, caption="Original Image", use_container_width=True)
    with col2:
        st.image(heatmap_colored, caption="Grad-CAM Heatmap", use_container_width=True)
    with col3:
        st.image(superimposed, caption=f"Prediction: {class_names[pred_class]}", use_container_width=True)

    st.markdown("---")
    st.markdown(
        "⚠️ *This tool is intended for screening purposes only. "
        "Please consult a qualified ophthalmologist for clinical diagnosis.*"
    )