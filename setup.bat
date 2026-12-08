@echo off
python -m venv .venv
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r deploy\requirements.txt -r training\requirements-train.txt -r requirements-tools.txt
echo Selesai. Aktifkan dengan: .venv\Scripts\activate
