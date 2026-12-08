"""Uji aplikasi Flask secara lokal tanpa menjalankan server.
Jalankan dari folder daynight-env:  python tools/test_local.py
"""
import glob, io, os, re, sys
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.join(root, 'deploy')); sys.path.insert(0, os.getcwd())
from app import app

c = app.test_client()
print("GET /       ->", c.get('/').status_code)
print("GET /health ->", c.get('/health').status_code)
ok = tot = 0
print(f"{'File':40s}{'Aktual':8s}{'P(day)':9s}Hasil")
for f in sorted(glob.glob(os.path.join(root, 'sample_images', '*.jpg'))):
    name = os.path.basename(f); akt = 'day' if name.startswith('day') else 'night'
    r = c.post('/predict', data={'file': (io.BytesIO(open(f, 'rb').read()), name)},
               content_type='multipart/form-data').data.decode()
    hasil = re.search(r"Hasil: ([^<]+)", r).group(1)
    prob = re.search(r"day: ([\d.]+)", r).group(1)
    tot += 1; ok += (akt == 'day') == hasil.startswith('Day')
    print(f"{name:40s}{akt:8s}{prob:9s}{hasil}")
print(f"\nBenar: {ok}/{tot}")
