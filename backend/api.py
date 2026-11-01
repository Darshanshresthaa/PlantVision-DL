import base64
import io
import os
import sys
import threading
from pathlib import Path

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image

# ---------------------------------------------------------------
# Setup: let Python find the "src" folder and make file paths
# like "model_checkpointer" and "information.json" work no matter
# where you start the server from.
# ---------------------------------------------------------------
BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BACKEND_DIR.parent

sys.path.insert(0, str(PROJECT_DIR))
os.chdir(PROJECT_DIR)

from src.inference import training_data_information, load_total_parameter, get_model_architecture, predict, load_model

app = FastAPI()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# We load the model only ONE time and reuse it for every request.
# (Loading it on every request would be slow.)
loaded_model = None

# Grad-CAM keeps some temporary values inside, so we let only one
# prediction run at a time to avoid mixing up two requests.
predict_lock = threading.Lock()


def get_model():
    global loaded_model

    if loaded_model is None:
        loaded_model = load_model()

    return loaded_model


def numpy_to_base64_png(array):
    """Turn a numpy image (values 0-255) into a base64 PNG text string."""

    image = Image.fromarray(array.astype(np.uint8))

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def make_heatmap_overlay(original_tensor, heatmap):
    """Paint the heatmap (blue = low, red = high) on top of the leaf image."""

    # tensor shape (1, 3, 128, 128) -> picture shape (128, 128, 3)
    original = original_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255

    red = heatmap
    green = 1 - np.abs(2 * heatmap - 1)
    blue = 1 - heatmap
    color_map = np.stack([red, green, blue], axis=-1) * 255

    # 60% leaf + 40% heatmap colors
    return 0.6 * original + 0.4 * color_map


@app.get("/")
def read_root():
    return {
        "message": "Welcome to the Plant Disease Detection API!"
        }

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "message": "The API is running smoothly.",
        }


@app.get("/classificationlabels")

def get_classification_labels():

    data = training_data_information()

    return{
        "labels":data['labels']
    }

@app.get("/datasetinfo")

def dataset_information():

    data = training_data_information()

    return{
        "total_image":data['total_image'],
        "used_image_format":data['used_image_format'],
        "total_image_per_class":data['total_image_per_class']
    }


@app.get("/modelinfo")

def model_information():

    data = load_total_parameter()
    model_architecture = get_model_architecture()

    return{
        'total_trainable_parameter':data['total_trainable_parameter'],
        'total_parameter':data['total_parameter'],
        'trainable_parameter_percentage':data['trainable_parameter_percentage'],
        'model_name':model_architecture['model_name'],
        'model_architecture':model_architecture['architecture']
    }


@app.post("/predict")

def predict_output(file: UploadFile = File(...)):

    if file.content_type is None or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload an image file (jpg, png, ...)."
        )

    image_data = file.file.read()

    if len(image_data) == 0:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    model = get_model()

    try:
        with predict_lock:  #one runner at a time to avoid mixing up two requests
            result = predict(
                data=image_data,
                model=model,
                device=device
            )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    
    prediction_result = {
        "predicted_class": result['predicted_class'],
        "class_name": result['actual_class_name'],
        "probab_score": result['probability_score'], 
        "actual_class_name": result['actual_class_name'],
    }

    return {
        "filename": file.filename,
        "prediction": prediction_result
    }


def main():
    uvicorn.run(
    "api:app",
    host="127.0.0.1",
    port=8000,
    reload=True,
    app_dir=str(BACKEND_DIR),
    reload_dirs=[str(BACKEND_DIR), str(PROJECT_DIR / "src")]
    )


if __name__ == "__main__":
    main()
