# daynight-env: Environment Lengkap Day vs Night (JS15)

Isi paket:

```
daynight-env/
├── deploy/                  <- folder yang di-upload ke Hugging Face Space
│   ├── app.py               Flask app (preprocessing HOG sama dengan training)
│   ├── Dockerfile           python:3.12-slim, port 7860
│   ├── requirements.txt     versi dipin sama dengan environment training
│   ├── README.md            konfigurasi Space (sdk: docker, app_port: 7860)
│   ├── .gitattributes       Git LFS untuk *.h5 dan *.pkl (WAJIB, model 17 MB)
│   ├── day_night_model.h5   model terlatih (akurasi test 89,38%)
│   └── scaler.pkl           StandardScaler
├── training/                train.py + requirements-train.txt
├── tools/                   test_local.py, test_space.py, deploy_hf.py
├── sample_images/           8 citra uji (4 day, 4 night)
├── docker-compose.yml       jalankan lokal dengan Docker
├── setup.sh / setup.bat     buat virtual environment
└── requirements-tools.txt
```

## 1. Siapkan environment Python (Python 3.12 disarankan)

Linux/Mac: `bash setup.sh`   Windows: `setup.bat`

Lalu aktifkan: `source .venv/bin/activate` atau `.venv\Scripts\activate`.

## 2. Uji aplikasi lokal

```
python tools/test_local.py
```
Hasil yang diharapkan: `Benar: 8/8`.

Jalankan server: `cd deploy && python app.py`, buka http://localhost:7860.
Atau dengan Docker: `docker compose up --build`.

## 3. (Opsional) Latih ulang model

Ekstrak `images.zip` sehingga ada folder `images/training` dan `images/test`, lalu:

```
cd training
python train.py --data ../images --out ../deploy
```
Model dan scaler baru otomatis menimpa file di `deploy/`. Jangan mengganti versi library di
`requirements.txt` kecuali Anda melatih ulang, karena `scaler.pkl` bergantung pada versi scikit-learn.

## 4. Deploy ke Hugging Face

Buat Space baru (SDK **Docker**, Public) dan Access Token **Write**.

### Cara A: skrip (tanpa git)
```
# Windows:  set HF_TOKEN=hf_xxx      Linux/Mac:  export HF_TOKEN=hf_xxx
python tools/deploy_hf.py USERNAME_ANDA NAMA_SPACE
```

### Cara B: Git CLI (sesuai modul)
Model > 10 MB, jadi **Git LFS wajib** (`git lfs install` sekali saja).
```
git lfs install
git clone https://huggingface.co/spaces/USERNAME_ANDA/NAMA_SPACE
# salin SEMUA isi folder deploy/ (termasuk .gitattributes, .dockerignore) ke folder hasil clone
# timpa README.md bawaan Space dengan README.md dari deploy/
cd NAMA_SPACE
git add .
git commit -m "Deploy aplikasi ke HF"
git push        # username = username HF, password = Access Token
```

Tunggu 3-5 menit sampai status **Running**, lalu uji:
```
python tools/test_space.py https://USERNAME_ANDA-NAMA_SPACE.hf.space
```
Alamat `.hf.space` memakai huruf kecil dan tanda hubung.

## 5. Untuk Tugas (model Project sendiri)

Ganti `day_night_model.h5` dan `scaler.pkl` di `deploy/`, sesuaikan fungsi `preprocess_image`
di `app.py` dengan preprocessing project Anda, dan sesuaikan `requirements.txt`.
Dockerfile dan langkah deploy sama.

## 6. Deploy backend FastAPI ke FastAPI Cloud

Repo ini juga menyediakan backend FastAPI pada `backend/main.py`. File `pyproject.toml`
di root repo mendeklarasikan dependensi dan entrypoint `backend.main:app`.

Pada formulir GitHub FastAPI Cloud:

- Pilih repo `fajarekasa555/daynight-env`.
- App Name boleh `daynight-env`.
- Kosongkan **Root Directory**, karena `pyproject.toml` berada di root repo.
- Biarkan **Environment Variables** kosong; aplikasi tidak membutuhkan secret.

Setelah deployment berhasil, cek `/health` dan gunakan `/docs` untuk mencoba endpoint
`POST /predict` dengan field upload bernama `file`. Backend memakai salinan model dan
scaler dari `backend/models/` sebagai file Git biasa, karena integrasi Cloud tidak
mengambil objek Git LFS dari `deploy/`. FastAPI Cloud akan membaca objek aplikasi dari
`backend.main:app` melalui konfigurasi `[tool.fastapi]`.

Backend FastAPI ini terpisah dari aplikasi Flask `deploy/app.py` yang digunakan untuk
deployment Docker ke Hugging Face Spaces.

## Troubleshooting
- **Push ditolak (file > 10 MB):** Git LFS belum aktif; jalankan `git lfs install`, pastikan `.gitattributes` ikut tersalin.
- **Build error:** buka tab Logs di Space dan periksa versi library.
- **Error saat load scaler:** versi scikit-learn berbeda dari saat training; samakan dengan `requirements.txt`.
- **Token:** jangan dibagikan ke siapa pun; hapus setelah selesai.
