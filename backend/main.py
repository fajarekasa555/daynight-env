"""FastAPI service for the HOG day/night classifier."""

from pathlib import Path

import cv2
import numpy as np
import pickle
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from skimage.feature import hog


def _install_keras_config_compatibility() -> None:
    """Ignore newer, null-only Keras metadata in the supplied legacy H5 file."""
    dense_from_config = tf.keras.layers.Dense.from_config

    def compatible_dense_from_config(cls, config):
        config = dict(config)
        config.pop("quantization_config", None)
        return dense_from_config(config)

    tf.keras.layers.Dense.from_config = classmethod(compatible_dense_from_config)

    glorot_from_config = tf.keras.initializers.GlorotUniform.from_config

    def compatible_glorot_from_config(cls, config):
        config = dict(config)
        config.pop("input_axes", None)
        config.pop("output_axes", None)
        return glorot_from_config(config)

    tf.keras.initializers.GlorotUniform.from_config = classmethod(
        compatible_glorot_from_config
    )


_install_keras_config_compatibility()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODEL_DIR / "day_night_model.h5"
SCALER_PATH = MODEL_DIR / "scaler.pkl"

model = tf.keras.models.load_model(str(MODEL_PATH), compile=False)
with SCALER_PATH.open("rb") as scaler_file:
    scaler = pickle.load(scaler_file)

app = FastAPI(
    title="Day vs Night Classifier",
    description="Klasifikasi gambar menggunakan fitur HOG dan Neural Network.",
    version="1.0.0",
)


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Apply the same resize, grayscale, HOG, and scaling steps as training."""
    image_array = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("File bukan gambar yang valid")

    image = cv2.resize(image, (256, 256))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=False,
        feature_vector=True,
    )
    return scaler.transform(features.reshape(1, -1))


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return """<!doctype html>
    <html lang="id">
      <head><meta charset="utf-8"><title>Day vs Night Classifier API</title></head>
      <body>
        <h1>Day vs Night Classifier API</h1>
        <p>Backend aktif. Dokumentasi dan uji unggah gambar tersedia di <a href="/docs">/docs</a>.</p>
      </body>
    </html>"""


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, object]:
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="File gambar kosong")

    try:
        features = preprocess_image(image_bytes)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    probability_day = float(model.predict(features, verbose=0)[0][0])
    is_day = probability_day > 0.5
    return {
        "filename": file.filename,
        "class": "day" if is_day else "night",
        "label": "Day (Siang)" if is_day else "Night (Malam)",
        "probability_day": probability_day,
    }
