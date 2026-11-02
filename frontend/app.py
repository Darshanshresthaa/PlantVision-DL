import streamlit as st
import base64
import requests
import pandas as pd

from io import BytesIO
from PIL import Image


API_URL = "http://localhost:8000/predict"

st.set_page_config(
    page_title="PlantVision AI",
    page_icon="🌿",
    layout="wide"
)


def decode_base64_image(base64_string):

    image_data = base64.b64decode(base64_string)

    image = Image.open(BytesIO(image_data))

    return image


def get_probabilities(scores):

    if isinstance(scores, dict):
        return scores

    elif isinstance(scores, list):
        return {
            f"Class {index}": score
            for index, score in enumerate(scores)
        }

    raise ValueError("Unsupported probability format.")


st.title("PlantVision AI")

st.subheader("Plant Disease Detection System")

st.write(
    "Upload a plant leaf image to identify possible diseases "
    "using a Convolutional Neural Network (CNN)."
)

st.divider()


with st.sidebar:

    st.title(" PlantVision AI")

    st.write("CNN-powered disease detection.")

    st.divider()

    st.subheader("How to use")

    st.write("1. Upload a leaf image.")
    st.write("2. Click Predict Disease.")
    st.write("3. View prediction results.")
    st.write("4. Inspect Grad-CAM and segmentation.")

    st.divider()

    st.caption("PyTorch | FastAPI | Streamlit")


    button = st.button("Reset Application", type="secondary")

    if button:
        st.rerun()



st.header("Upload Plant Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Plant Image",
        width=350
    )

    st.success("Image uploaded successfully!")



if uploaded_file is not None:

    if st.button("🔍 Predict Disease", type="primary"):

        with st.spinner("Analyzing plant image..."):

            try:

                uploaded_file.seek(0)

                files = {
                    "file": (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        uploaded_file.type
                    )
                }

                response = requests.post(
                    API_URL,
                    files=files,
                    timeout=120
                )

                response.raise_for_status()

                result = response.json()

                prediction = result["prediction"]

                predicted_class = prediction["predicted_class"]

                class_name = prediction["class_name"]

                probability_score = prediction["probab_score"]

                heatmap_base64 = prediction.get("h_map")

                segment_mask_base64 = prediction.get("s_mask")

              

                st.divider()

                st.header("Prediction Results")

                col1, col2 = st.columns(2)

                with col1:

                    st.metric(
                        "Predicted Class ID",
                        predicted_class
                    )

                with col2:

                    st.metric(
                        "Predicted Disease",
                        class_name
                    )


                st.subheader("Class Probability Distribution")

                probabilities = get_probabilities(
                    probability_score
                )

                probability_df = pd.DataFrame(
                    list(probabilities.items()),
                    columns=["Class", "Probability"]
                )

                probability_df["Probability"] = (
                    probability_df["Probability"].astype(float) * 100
                )

                probability_df = probability_df.sort_values(
                    by="Probability",
                    ascending=False
                )

                st.bar_chart(
                    probability_df.set_index("Class"),
                    horizontal=True
                )

                st.dataframe(
                    probability_df,
                    use_container_width=True,
                    hide_index=True
                )

                st.divider()

                st.header("Visual Explanation")

                col1, col2 = st.columns(2)

                with col1:

                    st.subheader("Grad-CAM Heatmap")

                    if heatmap_base64:

                        heatmap = decode_base64_image(
                            heatmap_base64
                        )

                        st.image(
                            heatmap,
                            use_container_width=True
                        )

                    else:

                        st.info("Grad-CAM image not returned by API.")

                with col2:

                    st.subheader("Segmentation Mask")

                    if segment_mask_base64:

                        segment_mask = decode_base64_image(
                            segment_mask_base64
                        )

                        st.image(
                            segment_mask,
                            use_container_width=True
                        )

                    else:

                        st.info("Segmentation mask not returned by API.")

                st.success("Prediction completed successfully!")

            except requests.exceptions.ConnectionError:

                st.error(
                    "Cannot connect to FastAPI. "
                    "Please start your backend server."
                )

            except requests.exceptions.HTTPError as error:

                st.error(f"Backend returned an error: {error}")

            except requests.exceptions.RequestException as error:

                st.error(f"Request failed: {error}")

            except Exception as error:

                st.error(f"Unexpected error: {error}")
