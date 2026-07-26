"""
automate_Tsaqif-Alfatan-Nugraha.py

Otomatisasi data preprocessing untuk dataset Heart Disease (UCI Cleveland).
Script ini merupakan konversi dari tahapan eksperimen manual pada notebook
Eksperimen_Tsaqif-Alfatan-Nugraha.ipynb sehingga menghasilkan data yang siap
digunakan untuk pelatihan model.

Tahapan preprocessing:
1. Memuat data mentah (nilai '?' dibaca sebagai missing value)
2. Konversi kolom 'ca' dan 'thal' menjadi numerik
3. Membuat target biner (num > 0 -> 1, selainnya 0)
4. Menghapus data duplikat
5. Menangani missing value (median untuk 'ca', modus untuk 'thal')
6. Menangani outlier dengan metode IQR capping pada fitur kontinu
7. One-hot encoding untuk fitur kategorikal multi-kelas (cp, restecg, slope, thal)
8. Standarisasi (StandardScaler) pada fitur kontinu
9. Menyimpan hasil ke folder heart_disease_preprocessing

Penggunaan:
    python automate_Tsaqif-Alfatan-Nugraha.py \
        --input ../heart_disease_raw/heart_disease_raw.csv \
        --output heart_disease_preprocessing/heart_disease_preprocessed.csv
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Kolom pada dataset Heart Disease (UCI Cleveland)
COLUMN_NAMES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]

# Fitur kontinu yang akan di-scaling dan ditangani outlier-nya
CONTINUOUS_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]

# Fitur kategorikal multi-kelas yang akan di-one-hot encoding
MULTICLASS_FEATURES = ["cp", "restecg", "slope", "thal"]


def load_data(input_path: str) -> pd.DataFrame:
    """Memuat dataset mentah. Nilai '?' diperlakukan sebagai missing value."""
    df = pd.read_csv(input_path, na_values="?")
    # Jika file tidak memiliki header, muat ulang dengan nama kolom standar
    if "age" not in df.columns:
        df = pd.read_csv(input_path, header=None, names=COLUMN_NAMES, na_values="?")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Imputasi missing value: median untuk 'ca', modus untuk 'thal'."""
    df = df.copy()
    df["ca"] = pd.to_numeric(df["ca"], errors="coerce")
    df["thal"] = pd.to_numeric(df["thal"], errors="coerce")
    df["ca"] = df["ca"].fillna(df["ca"].median())
    df["thal"] = df["thal"].fillna(df["thal"].mode()[0])
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Menghapus baris duplikat."""
    return df.drop_duplicates().reset_index(drop=True)


def create_binary_target(df: pd.DataFrame) -> pd.DataFrame:
    """Konversi kolom 'num' (0-4) menjadi target biner (0 = sehat, 1 = sakit)."""
    df = df.copy()
    df["target"] = (df["num"] > 0).astype(int)
    df = df.drop(columns=["num"])
    return df


def handle_outliers_iqr(df: pd.DataFrame, columns) -> pd.DataFrame:
    """Capping outlier menggunakan metode IQR (winsorizing)."""
    df = df.copy()
    for col in columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        df[col] = df[col].clip(lower=lower, upper=upper)
    return df


def encode_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encoding pada fitur kategorikal multi-kelas."""
    df = df.copy()
    for col in MULTICLASS_FEATURES:
        df[col] = df[col].astype(int)
    df = pd.get_dummies(df, columns=MULTICLASS_FEATURES, drop_first=False, dtype=int)
    return df


def scale_features(df: pd.DataFrame, columns) -> pd.DataFrame:
    """Standarisasi fitur kontinu menggunakan StandardScaler."""
    df = df.copy()
    scaler = StandardScaler()
    df[columns] = scaler.fit_transform(df[columns])
    return df


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Menjalankan seluruh tahapan preprocessing secara berurutan
    (urutannya sama dengan tahapan eksperimen pada notebook)."""
    df = handle_missing_values(df)
    df = remove_duplicates(df)
    df = create_binary_target(df)
    df = handle_outliers_iqr(df, CONTINUOUS_FEATURES)
    df = encode_categorical(df)
    df = scale_features(df, CONTINUOUS_FEATURES)
    return df


def save_data(df: pd.DataFrame, output_path: str) -> None:
    """Menyimpan dataset hasil preprocessing ke file CSV."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)


def main():
    parser = argparse.ArgumentParser(
        description="Otomatisasi preprocessing dataset Heart Disease (UCI Cleveland)"
    )
    parser.add_argument(
        "--input",
        type=str,
        default=os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..", "heart_disease_raw", "heart_disease_raw.csv",
        ),
        help="Path menuju dataset mentah",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "heart_disease_preprocessing", "heart_disease_preprocessed.csv",
        ),
        help="Path file CSV hasil preprocessing",
    )
    args = parser.parse_args()

    print(f"[1/3] Memuat data mentah dari: {args.input}")
    df_raw = load_data(args.input)
    print(f"      Dimensi data mentah    : {df_raw.shape}")
    print(f"      Missing value          : {int(df_raw.isna().sum().sum())}")

    print("[2/3] Menjalankan preprocessing ...")
    df_clean = preprocess_data(df_raw)
    print(f"      Dimensi data bersih    : {df_clean.shape}")
    print(f"      Missing value tersisa  : {int(df_clean.isna().sum().sum())}")
    print(f"      Distribusi target      : {df_clean['target'].value_counts().to_dict()}")

    print(f"[3/3] Menyimpan hasil ke: {args.output}")
    save_data(df_clean, args.output)
    print("Selesai. Dataset siap digunakan untuk pelatihan model.")


if __name__ == "__main__":
    main()
