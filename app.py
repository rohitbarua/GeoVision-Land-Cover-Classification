
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image

st.set_page_config(
    page_title="GeoVision | Land Cover Classification",
    page_icon="🌍",
    layout="wide"
)

MODEL_PATH = "GeoVision_MobileNetV2.keras"
CLASS_PATH = "class_names.txt"

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_data
def load_classes():
    with open(CLASS_PATH, "r") as f:
        return [line.strip() for line in f if line.strip()]

model = load_model()
class_names = load_classes()

st.title("🌍 GeoVision")
st.subheader("Satellite Image Land-Cover Classification")
st.write(
    "Upload a satellite image to classify its land-cover category "
    "using a trained MobileNetV2 model."
)

uploaded_file = st.file_uploader(
    "Upload a satellite image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Satellite Image", width=350)

    # Preprocess image exactly as used by the trained model
    resized = image.resize((64, 64))
    image_array = np.array(resized).astype("float32") / 255.0
    input_array = np.expand_dims(image_array, axis=0)

    if st.button("Classify Image"):

        with st.spinner("Analyzing satellite image..."):

            probabilities = model.predict(
                input_array, verbose=0
            )[0]

            predicted_index = int(np.argmax(probabilities))
            predicted_class = class_names[predicted_index]
            confidence = float(probabilities[predicted_index]) * 100

        st.success("Classification completed!")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Predicted Land-Cover Class", predicted_class)

        with col2:
            st.metric("Prediction Confidence", f"{confidence:.2f}%")

        st.subheader("Class-wise Prediction Probabilities")

        probability_data = {
            "Land-cover class": class_names,
            "Probability (%)": (probabilities * 100).round(2)
        }

        st.bar_chart(
            {
                "Probability (%)": probabilities * 100
            }
        )

        st.subheader("Grad-CAM Explainability")

        try:
            backbone = model.get_layer("mobilenetv2_1.00_224")

            target_layer = backbone.get_layer("block_3_expand_relu")

            feature_model = tf.keras.Model(
                inputs=backbone.input,
                outputs=[target_layer.output, backbone.output]
            )

            gap_layer = next(
                layer for layer in model.layers
                if isinstance(layer, tf.keras.layers.GlobalAveragePooling2D)
            )

            dense_layers = [
                layer for layer in model.layers
                if isinstance(layer, tf.keras.layers.Dense)
            ]

            dropout_layers = [
                layer for layer in model.layers
                if isinstance(layer, tf.keras.layers.Dropout)
            ]

            if len(dense_layers) < 2 or len(dropout_layers) < 1:
                raise ValueError("Could not identify the classification head.")

            grad_input = tf.keras.Input(shape=(64, 64, 3))

            processed = tf.keras.applications.mobilenet_v2.preprocess_input(
                grad_input * 255.0
            )

            conv_features, final_features = feature_model(
                processed, training=False
            )

            x = gap_layer(final_features)
            x = dense_layers[0](x)
            x = dropout_layers[0](x, training=False)
            grad_predictions = dense_layers[-1](x)

            grad_model = tf.keras.Model(
                grad_input,
                [conv_features, grad_predictions]
            )

            tensor = tf.convert_to_tensor(input_array)

            with tf.GradientTape() as tape:
                conv_outputs, preds = grad_model(
                    tensor, training=False
                )
                score = preds[:, predicted_index]

            gradients = tape.gradient(score, conv_outputs)
            weights = tf.reduce_mean(gradients, axis=(1, 2))

            cam = tf.reduce_sum(
                weights[:, tf.newaxis, tf.newaxis, :] * conv_outputs,
                axis=-1
            )

            cam = tf.nn.relu(cam[0])
            cam = cam / (tf.reduce_max(cam) + 1e-8)

            heatmap = cv2.resize(
                cam.numpy(),
                (64, 64),
                interpolation=cv2.INTER_CUBIC
            )

            heatmap_color = cv2.applyColorMap(
                np.uint8(255 * heatmap),
                cv2.COLORMAP_JET
            )

            heatmap_color = cv2.cvtColor(
                heatmap_color,
                cv2.COLOR_BGR2RGB
            )

            original = np.uint8(image_array * 255)

            overlay = cv2.addWeighted(
                original, 0.6,
                heatmap_color, 0.4, 0
            )

            c1, c2, c3 = st.columns(3)

            with c1:
                st.image(original, caption="Original Image")

            with c2:
                st.image(heatmap, caption="Grad-CAM Heatmap")

            with c3:
                st.image(overlay, caption="Grad-CAM Overlay")

        except Exception as e:
            st.warning(
                "Classification succeeded, but Grad-CAM could not be generated."
            )
            st.error(str(e))

st.markdown("---")
st.caption(
    "GeoVision | Explainable Deep Learning for Satellite-Based "
    "Land-Use and Land-Cover Mapping"
)
