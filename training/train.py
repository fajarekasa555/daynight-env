"""Training Day vs Night (HOG + Neural Network).

Pemakaian:
  python train.py --data ../images --out ../deploy
`--data` berisi folder training/ dan test/ (struktur images.zip).
Output: day_night_model.h5, scaler.pkl, dan grafik/laporan di folder --out/../training/output
"""
import argparse, json, os, pickle, random
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2
from skimage.feature import hog
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import tensorflow as tf
from tensorflow.keras import layers, models

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True)
ap.add_argument('--out', default='../deploy')
ap.add_argument('--report', default='output')
ap.add_argument('--epochs', type=int, default=20)
a = ap.parse_args()

random.seed(42); np.random.seed(42); tf.random.set_seed(42)
os.makedirs(a.out, exist_ok=True); os.makedirs(a.report, exist_ok=True)


def load_dataset(d):
    out = []
    for folder in sorted(Path(d).glob('*')):
        if not folder.is_dir():
            continue
        for fl in sorted(folder.glob('*.jpg')):
            img = cv2.cvtColor(cv2.imread(str(fl)), cv2.COLOR_BGR2RGB)
            out.append((img, folder.name))
    return out


def preprocess(lst):
    X = [cv2.resize(i, (256, 256)) for i, _ in lst]
    y = [1 if lab == 'day' else 0 for _, lab in lst]
    return X, y


def extract_hog(X):
    return np.array([hog(cv2.cvtColor(i, cv2.COLOR_RGB2GRAY), orientations=9,
                         pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                         block_norm='L2-Hys', visualize=False, feature_vector=True) for i in X])


train = load_dataset(Path(a.data) / 'training')
test = load_dataset(Path(a.data) / 'test')
print(f"Training: {len(train)}  Test: {len(test)}")

Xtr_i, ytr = preprocess(train); Xte_i, yte = preprocess(test)
Ftr, Fte = extract_hog(Xtr_i), extract_hog(Xte_i)
scaler = StandardScaler()
Str = scaler.fit_transform(Ftr); Ste = scaler.transform(Fte)

X_train, X_val, y_train, y_val = train_test_split(Str, ytr, test_size=0.2, random_state=42)
y_train, y_val, yte = np.array(y_train), np.array(y_val), np.array(yte)

model = models.Sequential([
    layers.Input(shape=(X_train.shape[1],)),
    layers.Dense(128, activation='relu'),
    layers.Dense(64, activation='relu'),
    layers.Dense(1, activation='sigmoid'),
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()
hist = model.fit(X_train, y_train, epochs=a.epochs, batch_size=32,
                 validation_data=(X_val, y_val), verbose=2)

loss, acc = model.evaluate(Ste, yte, verbose=0)
print(f"Akurasi Test: {acc:.4f}  Loss: {loss:.4f}")
yp = (model.predict(Ste, verbose=0) > 0.5).astype(int)
print(classification_report(yte, yp)); print(confusion_matrix(yte, yp))

plt.plot(hist.history['accuracy'], label='Train Acc'); plt.plot(hist.history['val_accuracy'], label='Val Acc')
plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.legend(); plt.savefig(f'{a.report}/acc.png', dpi=150)
json.dump({'test_acc': float(acc), 'test_loss': float(loss),
           'cm': confusion_matrix(yte, yp).tolist(),
           'report': classification_report(yte, yp, output_dict=True)},
          open(f'{a.report}/results.json', 'w'), indent=2)

model.save(f'{a.out}/day_night_model.h5', include_optimizer=False)
with open(f'{a.out}/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("Tersimpan di", a.out)
