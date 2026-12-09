# 🎗️ Breast Cancer Classification Dashboard

Dashboard Streamlit untuk Final Project **Data Mining dan Visualisasi** (Departemen Statistika, ITS).
Dataset: Breast Cancer Wisconsin (Diagnostic), 567 sampel bersih × 30 fitur inti sel.

**Tim:** Salwa Arifah · Agnita Safitri · Natalie Syalomita Br Manjorang

## Halaman
1. **Informasi Dataset**: deskripsi, unduh data bersih, tahapan preprocessing, eksplorasi per fitur, hubungan dua fitur.
2. **Hasil Analisis**: uji beda & AUC, seleksi fitur (korelasi) & ekstraksi (PCA), cross-validation 3 model × 3 set fitur,
   evaluasi data uji (radar, ROC, confusion matrix, feature importance), simulasi threshold, validasi eksternal WPBC.
3. **Prediksi Diagnosis**: prediksi satu pasien (dengan pendapat 3 model) dan prediksi massal dari CSV.
4. **Penelitian Serupa**: perbandingan dengan 7 penelitian lain.
5. **Berita & Edukasi**: fakta acak, berita terkini, dan panduan SADARI/SADANIS.

## Struktur file
```
app.py                     # aplikasi utama
model.joblib               # Logistic Regression final (30 fitur, threshold 0.352)
model_banding.joblib       # LR, SVM, RF untuk perbandingan pada halaman prediksi
metadata.json              # daftar fitur, threshold, statistik fitur
data/breast_cancer_clean.csv / .xlsx
data/hasil_analisis.json   # hasil analisis dari notebook (CV, uji, ROC, PCA, dst.)
data/wpbc_eksternal.csv    # 28 kasus validasi eksternal
data/contoh_input.csv
requirements.txt
.streamlit/config.toml     # tema warna
```

## Menjalankan secara lokal
```
pip install -r requirements.txt
streamlit run app.py
```

> Aplikasi ini untuk tujuan edukasi dan bukan pengganti diagnosis dokter.
