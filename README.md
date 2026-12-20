# GRADE//SHIFT — Laboratorium Performa Siswa

Aplikasi Flask untuk membandingkan Regresi Linier dan Random Forest dalam memprediksi nilai akhir Matematika dan Bahasa Portugis. Seluruh antarmuka menggunakan Bahasa Indonesia.

## Menjalankan di Windows
1. Ekstrak ZIP ini.
2. Pastikan Python 3.11 atau lebih baru terpasang dan tersedia di PATH.
3. Jalankan `run.bat`.
4. Setelah server berjalan, buka browser secara manual ke `http://127.0.0.1:5000`.
5. Klik tombol **Jalankan Analisis**. Dataset sudah tersedia di folder `data`, jadi tidak perlu mengunggah CSV.

## Cara sistem menentukan kesimpulan
Python menjalankan Rule-Based Decision System setelah evaluasi model selesai. Model dibandingkan untuk setiap skenario dan mata pelajaran dengan aturan: R² tertinggi menjadi prioritas; jika sama, RMSE terendah digunakan; jika masih sama, MAE terendah digunakan. Kesimpulan ditampilkan di bagian paling bawah halaman.

## Deploy ke hosting
- Build Command: `pip install -r requirements.txt`
- Start Command: `gunicorn app:app`
- Dataset bawaan berada di folder `data`.

Catatan: proses pencarian parameter Random Forest dapat memerlukan beberapa menit dan mungkin melebihi batas sumber daya hosting gratis.
