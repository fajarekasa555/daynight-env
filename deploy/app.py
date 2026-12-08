import numpy as np
import cv2
import pickle
import tensorflow as tf
from flask import Flask, request, render_template_string
from skimage.feature import hog

app = Flask(__name__)

MODEL_PATH = 'day_night_model.h5'
SCALER_PATH = 'scaler.pkl'

model = tf.keras.models.load_model(MODEL_PATH, compile=False)
with open(SCALER_PATH, 'rb') as f:
    scaler = pickle.load(f)
print("System Loaded Successfully")


def preprocess_image(image_bytes):
    """Harus sama persis dengan preprocessing saat training."""
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("File bukan gambar yang valid")
    img = cv2.resize(img, (256, 256))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hog_feat = hog(gray, orientations=9, pixels_per_cell=(8, 8),
                   cells_per_block=(2, 2), block_norm='L2-Hys',
                   visualize=False, feature_vector=True)
    return scaler.transform(hog_feat.reshape(1, -1))


@app.route('/', methods=['GET'])
def home():
    return render_template_string('''
    <div style="text-align:center; padding:50px;">
        <h1>Day vs Night Classifier</h1>
        <form action="/predict" method="post" enctype="multipart/form-data">
            <input type="file" name="file" accept="image/*" required><br><br>
            <button type="submit">Prediksi</button>
        </form>
    </div>
    ''')


@app.route('/health', methods=['GET'])
def health():
    return {"status": "ok"}


@app.route('/predict', methods=['POST'])
def predict():
    try:
        file = request.files['file']
        data = preprocess_image(file.read())
        prob = float(model.predict(data, verbose=0)[0][0])
        label = "Day (Siang)" if prob > 0.5 else "Night (Malam)"
        return (f"<h2 style='text-align:center'>Hasil: {label}</h2>"
                f"<p style='text-align:center'>Probabilitas day: {prob:.4f}</p>"
                f"<center><a href='/'>Kembali</a></center>")
    except Exception as e:
        return f"Error: {e}", 400


if __name__ == '__main__':
    # Port 7860 wajib untuk Hugging Face Spaces
    app.run(host='0.0.0.0', port=7860)
