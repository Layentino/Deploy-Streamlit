# Dashboard Penjualan Kopi

Dashboard Streamlit untuk eksplorasi transaksi, audit data, evaluasi empat model, prediksi tujuh hari, dan alokasi permintaan per produk berdasarkan notebook Revisi Week 13.

## Menjalankan

```powershell
cd dashboard-kopi
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi memakai `data/index_1.csv` secara otomatis. Gunakan sidebar untuk mengunggah CSV lain dengan kolom `date`, `datetime`, `cash_type`, `money`, dan `coffee_name`; `card` bersifat opsional. Data harus memiliki tanggal valid dan konsisten, nilai transaksi positif, dan tidak memiliki baris duplikat. Perhitungan model memerlukan setidaknya 84 hari kalender.

Filter sidebar hanya berlaku pada eksplorasi. Audit dan peramalan menggunakan seluruh data sumber. Peramalan mengisi hari tanpa catatan dengan nol, lalu membandingkan Seasonal Moving Average empat minggu, Seasonal Naive, SARIMA, dan Holt-Winters melalui empat fold rolling-origin pada 28 hari terakhir. Model dengan MAE terendah digunakan untuk alokasi produk berdasarkan proporsi transaksi 28 hari terakhir. Perhitungan dapat memakan waktu dan hasil di-cache.

## Publikasi Streamlit Community Cloud

Pada Streamlit Community Cloud, pilih repositori dan branch yang sesuai. Sertakan `requirements.txt` dan `data/index_1.csv` di repositori. URL publik membutuhkan akun dan penerbitan melalui layanan tersebut.

File aplikasi berada di dalam folder `dashboard-kopi`. Saat deploy di Streamlit Community Cloud, pilih `dashboard-kopi/app.py` sebagai main file. Konfigurasi tema terang berada di `.streamlit/config.toml` pada root repository.
