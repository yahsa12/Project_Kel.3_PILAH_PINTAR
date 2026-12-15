# Pilah Pintar

Aplikasi web untuk mendeteksi jenis sampah dari foto atau webcam menggunakan model YOLO26.
Sampah dikelompokkan menjadi empat jenis (organik, anorganik, residu, B3), dilengkapi perkiraan
nilai guna dan pencatatan hasil deteksi secara otomatis.

## Fitur
- **Scan Foto**: deteksi dari unggahan foto atau kamera, lengkap dengan kotak deteksi dan jumlah objek per jenis.
- **Webcam Live**: deteksi real-time dengan pelacakan objek (ByteTrack) sehingga setiap objek hanya dicatat sekali.
- **Nilai guna**: perkiraan nilai kompos untuk sampah organik serta harga jual ke pengepul dan bank sampah untuk sampah anorganik, dihitung per pcs.
- **Pencatatan**: riwayat deteksi tersimpan di SQLite, ditampilkan dalam grafik harian, dan dapat diekspor ke CSV.
- **Pengaturan harga**: harga per kg, berat rata-rata per pcs, dan parameter kompos dapat diubah dari aplikasi.
- **Mode deteksi**: Cepat (640 px), Seimbang (960 px), dan Maksimal (1280 px dengan TTA, tiling 2x2, dan auto-kontras).

## Teknologi
Python, Streamlit, Ultralytics YOLO26, OpenCV, Pillow, pandas, SQLite.

## Menjalankan
```bash
pip install -r requirements.txt
streamlit run app.py
```
File bobot model `best.pt` diletakkan di folder yang sama dengan `app.py`.
Aplikasi dapat diakses di http://localhost:8501.

## Struktur
```
app.py            antarmuka Streamlit
detector.py       inferensi YOLO, pemetaan kelas, penggabungan kotak deteksi
live.py           akses webcam dan penghitung objek berbasis id pelacakan
db.py             penyimpanan hasil deteksi (SQLite)
nilai_guna.py     konfigurasi harga dan perhitungan nilai guna
assets/           logo dan ikon
.streamlit/       konfigurasi tema
tests/            pengujian unit dan pengujian aplikasi (memakai stub model)
```

## Pengujian
```bash
python tests/test_core.py
python tests/test_app.py
```

## Catatan
- Harga bawaan merupakan perkiraan dari berita dan jurnal 2023-2026; nilai sebenarnya bervariasi antar daerah.
- Harga bank sampah diasumsikan 80% dari harga pengepul.
- Berat per pcs merupakan asumsi rata-rata per jenis bahan.
