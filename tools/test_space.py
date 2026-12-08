"""Uji Space yang sudah Running.
  python tools/test_space.py https://USERNAME-NAMA_SPACE.hf.space
"""
import glob, os, re, sys, requests
url = sys.argv[1].rstrip('/')
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
print("GET / ->", requests.get(url, timeout=60).status_code)
ok = tot = 0
for f in sorted(glob.glob(os.path.join(root, 'sample_images', '*.jpg'))):
    name = os.path.basename(f); akt = 'day' if name.startswith('day') else 'night'
    r = requests.post(url + '/predict', files={'file': (name, open(f, 'rb'), 'image/jpeg')}, timeout=120).text
    hasil = re.search(r"Hasil: ([^<]+)", r).group(1)
    prob = re.search(r"day: ([\d.]+)", r).group(1)
    tot += 1; ok += (akt == 'day') == hasil.startswith('Day')
    print(f"{name:40s}{akt:8s}{prob:9s}{hasil}")
print(f"\nBenar: {ok}/{tot}")
