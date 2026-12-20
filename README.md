# EduMetric — Student Performance Lab

Aplikasi Flask untuk membandingkan Regresi Linier dan Random Forest pada dataset Student Performance.

## Menjalankan di Windows
1. Ekstrak ZIP ini.
2. Pastikan Python 3.11 atau lebih baru terpasang dan masuk PATH.
3. Klik dua kali `run.bat`. Script akan mendeteksi Python yang tersedia (Python Launcher `py` atau `python`).
4. Tunggu instalasi library selesai, lalu buka `http://127.0.0.1:5000`.
5. Klik tombol analisis. Dataset bawaan sudah disertakan di folder `data/`, jadi tidak perlu upload ulang.

Jika ingin memakai dataset lain, pilih kedua file CSV (Matematika dan Bahasa Portugis) pada halaman aplikasi. Format CSV menggunakan pemisah titik koma.

## Deploy ke hosting (contoh Render)
- Build Command: `pip install -r requirements.txt`
- Start Command: `gunicorn app:app`
- Tambahkan `gunicorn` ke `requirements.txt` (sudah disertakan).
- Dataset bawaan ikut ter-deploy di folder `data/`.

Catatan: proses Grid Search Random Forest cukup berat dan bisa memerlukan beberapa menit atau melebihi batas resource hosting gratis.
