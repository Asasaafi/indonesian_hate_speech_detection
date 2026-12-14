# Deteksi Ujaran Kebencian Bahasa Indonesia

Aplikasi web untuk mendeteksi ujaran kebencian (*hate speech*) dan kata kasar pada teks berbahasa Indonesia menggunakan pendekatan **Multi-Label Classification**.

## Akses Aplikasi

**Streamlit App:** [Buka Aplikasi Deteksi Ujaran Kebencian](MASUKKAN_LINK_STREAMLIT_DI_SINI)

Aplikasi ini memungkinkan pengguna memasukkan teks atau mengunggah file CSV untuk mendapatkan hasil prediksi berdasarkan model yang telah dikembangkan.

## Anggota Kelompok

| No. | Nama | NRP |
|---|---|---|
| 1. | Nama Anggota 1 | NRP |
| 2. | Nama Anggota 2 | NRP |
| 3. | Nama Anggota 3 | NRP |
| 4. | Nama Anggota 4 | NRP |
| 5. | Nama Anggota 5 | NRP |

## Tentang Proyek

Proyek ini mengembangkan sistem deteksi ujaran kebencian pada tweet berbahasa Indonesia menggunakan metode klasifikasi multi-label. Satu teks dapat memiliki lebih dari satu label secara bersamaan.

Model akhir yang digunakan adalah **Binary Relevance + Linear SVM** dengan nilai parameter `C = 0.5`. Model dipilih melalui perbandingan pada skenario eksperimen sebelumnya, kemudian dilakukan optimasi threshold per label pada Skenario 5.

### Label Klasifikasi

Sistem menggunakan 12 label berikut:

| Label | Keterangan |
|---|---|
| HS | Ujaran Kebencian |
| Abusive | Kata Kasar |
| HS_Individual | Ditujukan ke Individu |
| HS_Group | Ditujukan ke Kelompok |
| HS_Religion | Agama / Kepercayaan |
| HS_Race | Ras / Etnis |
| HS_Physical | Fisik / Disabilitas |
| HS_Gender | Gender / Orientasi |
| HS_Other | Kategori Lainnya |
| HS_Weak | Tingkat Lemah |
| HS_Moderate | Tingkat Sedang |
| HS_Strong | Tingkat Kuat |

## Metode dan Teknologi

- **Bahasa pemrograman:** Python
- **Web framework:** Streamlit
- **Ekstraksi fitur:** TF-IDF Word dan Character
- **Model klasifikasi:** Binary Relevance + Linear SVM
- **Optimasi threshold:** Per-label Threshold Optimization
- **Evaluasi:** Micro-F1, Macro-F1, Hamming Loss, dan F1 per Label
- **Library:** Scikit-learn, Pandas, NumPy, SciPy, dan Joblib

## Struktur Proyek

```text
streamlit_app/
├── app.py
├── requirements.txt
├── README.md
├── .streamlit/
│   └── config.toml
└── artifacts/
    ├── vectorizers.joblib
    ├── model_final.joblib
    ├── thresholds.json
    ├── final_config.json
    ├── eval_f1_per_label.csv
    └── versions.json
```

## Fitur Aplikasi

1. **Deteksi Teks:** Memasukkan tweet secara langsung untuk mendapatkan hasil klasifikasi.
2. **Prediksi Multi-Label:** Menampilkan label yang terdeteksi pada satu teks.
3. **Threshold:** Menggunakan threshold optimal untuk setiap label atau threshold default 0.5.
4. **Analisis CSV:** Mengunggah file CSV untuk melakukan prediksi pada banyak teks.
5. **Informasi Model:** Menampilkan informasi model dan hasil evaluasi.

## Model dan Preprocessing

Preprocessing mengikuti tahapan pada notebook eksperimen, yaitu `clean_text` kemudian mengubah teks menjadi huruf kecil (*lowercase*). Proses ini tidak menggunakan normalisasi slang.

Representasi fitur menggabungkan dua jenis TF-IDF:

- Word-level TF-IDF
- Character-level TF-IDF

Kedua representasi fitur digabungkan menggunakan `hstack`. Vectorizer di-fit hanya menggunakan data latih.

## Menjalankan Aplikasi Secara Lokal

### 1. Clone repository

```bash
git clone MASUKKAN_URL_REPOSITORY
cd streamlit_app
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

Pastikan versi Scikit-learn sesuai dengan versi yang digunakan saat model dilatih.

### 3. Jalankan Streamlit

```bash
streamlit run app.py
```

Aplikasi akan berjalan pada alamat lokal yang ditampilkan oleh Streamlit.

## Deployment

Aplikasi di-deploy menggunakan **Streamlit Community Cloud** dan terhubung dengan repository GitHub.

Untuk mengakses aplikasi, kunjungi tautan pada bagian [Akses Aplikasi](#akses-aplikasi).

