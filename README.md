# Eksperimen_SML_Tsaqif-Alfatan-Nugraha

Repository eksperimen untuk submission kelas **Membangun Sistem Machine Learning** (Dicoding) — Kriteria 1.

## Dataset

**Heart Disease Dataset (Cleveland)** — [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/45/heart+disease)

- 303 baris, 13 fitur + 1 kolom target (`num`)
- Tugas: klasifikasi biner keberadaan penyakit jantung

## Struktur Repository

```
Eksperimen_SML_Tsaqif-Alfatan-Nugraha
├── .github/workflows/preprocessing.yml      # Workflow preprocessing otomatis (GitHub Actions)
├── heart_disease_raw/
│   └── heart_disease_raw.csv                # Dataset mentah
├── preprocessing/
│   ├── Eksperimen_Tsaqif-Alfatan-Nugraha.ipynb   # Notebook eksperimen (EDA + preprocessing manual)
│   ├── automate_Tsaqif-Alfatan-Nugraha.py        # Script otomatisasi preprocessing
│   └── heart_disease_preprocessing/
│       └── heart_disease_preprocessed.csv        # Dataset hasil preprocessing (siap latih)
└── README.md
```

## Tahapan Preprocessing

1. Menangani missing value (`ca` → median, `thal` → modus)
2. Menghapus data duplikat
3. Konversi target biner (`num` > 0 → 1)
4. Penanganan outlier dengan IQR capping pada fitur kontinu
5. One-hot encoding fitur kategorikal multi-kelas (`cp`, `restecg`, `slope`, `thal`)
6. Standarisasi fitur kontinu dengan `StandardScaler`

## Menjalankan Preprocessing Otomatis

```bash
cd preprocessing
python automate_Tsaqif-Alfatan-Nugraha.py \
    --input ../heart_disease_raw/heart_disease_raw.csv \
    --output heart_disease_preprocessing/heart_disease_preprocessed.csv
```

## Workflow CI

Workflow `Preprocessing Otomatis` berjalan setiap kali ada perubahan pada dataset mentah
atau script otomatisasi (serta dapat dipicu manual via *workflow_dispatch*).
Workflow akan menjalankan preprocessing, mengunggah dataset hasil sebagai artifact,
dan meng-commit dataset terbaru kembali ke repository.
