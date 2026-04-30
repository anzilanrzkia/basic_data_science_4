
import streamlit as st
import pandas as pd
import pickle
import numpy as np
import os

st.set_page_config(layout="wide")

# --- 1. Memuat Model dan Objek Preprocessing yang Sudah Disimpan ---
try:
    with open('standard_scaler.pkl', 'rb') as file:
        loaded_scaler = pickle.load(file)
    with open('huber_regressor_model.pkl', 'rb') as file:
        loaded_huber_model = pickle.load(file)
    with open('Label_encoders.pkl', 'rb') as file:
        loaded_label_encoders = pickle.load(file)
    with open('One_hot_columns.pkl', 'rb') as file:
        loaded_one_hot_columns = pickle.load(file)
except FileNotFoundError:
    st.error("Beberapa file model atau scaler tidak ditemukan. Pastikan 'standard_scaler.pkl', 'huber_regressor_model.pkl', 'Label_encoders.pkl', dan 'One_hot_columns.pkl' ada di direktori yang sama.")
    st.stop()

# --- Kolom-kolom yang digunakan saat training (sesuai urutan) ---
# Ini harus sama persis dengan urutan kolom X_train/X yang digunakan saat melatih model
expected_feature_cols_order = ['Usia', 'Durasi_Jam', 'Nilai_Ujian', 'Pendidikan', 'Jurusan',
                               'Jenis_Kelamin_Laki-laki', 'Jenis_Kelamin_Wanita',
                               'Status_Bekerja_Belum Bekerja', 'Status_Bekerja_Sudah Bekerja']

# --- Fungsi Preprocessing ---
def preprocess_new_data(data_raw):
    df_new_processed = data_raw.copy()

    # Define columns based on how they were handled during training
    list_label_enc_cols = ['Pendidikan', 'Jurusan']
    list_one_hot_cols = ['Jenis_Kelamin', 'Status_Bekerja']
    numerical_cols_for_scaling = ['Usia', 'Durasi_Jam', 'Nilai_Ujian']

    # A. Label Encoding (Menggunakan encoder yang sudah dimuat)
    for col in list_label_enc_cols:
        if col in df_new_processed.columns:
            # Use the loaded encoder to transform the new data
            df_new_processed[col] = loaded_label_encoders[col].transform(df_new_processed[col])

    # B. One-Hot Encoding (Menggunakan daftar kolom one-hot yang sudah dimuat)
    # Create an empty DataFrame with all expected one-hot columns, initialized to 0
    df_onehot_new = pd.DataFrame(0, index=df_new_processed.index, columns=loaded_one_hot_columns)

    for col_name in list_one_hot_cols:
        if col_name in df_new_processed.columns:
            original_value = df_new_processed[col_name].iloc[0] # Get the value from the new data
            # Construct the one-hot column name
            encoded_col_name = f'{col_name}_{original_value}'
            # Set the corresponding one-hot column to 1 if it exists
            if encoded_col_name in df_onehot_new.columns:
                df_onehot_new.at[df_new_processed.index[0], encoded_col_name] = 1

    # Remove original categorical columns that were one-hot encoded
    df_new_processed = df_new_processed.drop(columns=list_one_hot_cols)

    # C. Menggabungkan semua fitur yang sudah diproses
    # Prepare data for concatenation, ensuring correct column subsets
    numerical_features = df_new_processed[numerical_cols_for_scaling]
    label_encoded_features = df_new_processed[list_label_enc_cols]

    # Concatenate numerical, label-encoded, and one-hot encoded features
    df_final_new_features = pd.concat([numerical_features, label_encoded_features, df_onehot_new], axis=1)

    # Reorder columns to match the training order
    final_features_for_prediction = df_final_new_features[expected_feature_cols_order]

    # D. Scaling Fitur Menggunakan Scaler yang Dimuat
    new_data_scaled = loaded_scaler.transform(final_features_for_prediction)
    df_new_data_scaled = pd.DataFrame(new_data_scaled, columns=expected_feature_cols_order)

    return df_new_data_scaled

# --- Streamlit UI ---
st.title('Prediksi Gaji Awal Lulusan Pelatihan Vokasi')
st.write('Aplikasi ini memprediksi gaji awal (dalam Juta Rupiah) berdasarkan data peserta pelatihan vokasi.')

st.header('Masukkan Data Peserta')

# Input numerik
col1, col2, col3 = st.columns(3)
with col1:
    usia = st.number_input('Usia', min_value=17.0, max_value=65.0, value=30.0, step=1.0) # Adjusted min_value based on describe
with col2:
    durasi_jam = st.number_input('Durasi Pelatihan (Jam)', min_value=30.0, max_value=100.0, value=60.0, step=1.0) # Adjusted min/max based on describe and cleaned data
with col3:
    nilai_ujian = st.number_input('Nilai Ujian', min_value=70.0, max_value=100.0, value=85.0, step=0.1) # Adjusted min/max based on describe and cleaned data

# Input kategorikal
col4, col5 = st.columns(2)
with col4:
    # Ensure options for selectbox are consistent with original categories
    # For Jenis_Kelamin, directly list the cleaned categories
    jenis_kelamin = st.selectbox('Jenis Kelamin', ['Laki-laki', 'Wanita'])
    # For Pendidikan, use classes_ from the loaded LabelEncoder
    pendidikan_options = loaded_label_encoders['Pendidikan'].classes_
    pendidikan = st.selectbox('Pendidikan', pendidikan_options)
with col5:
    # For Jurusan, use classes_ from the loaded LabelEncoder
    jurusan_options = loaded_label_encoders['Jurusan'].classes_
    jurusan = st.selectbox('Jurusan', jurusan_options)
    # For Status_Bekerja, directly list the cleaned categories
    status_bekerja = st.selectbox('Status Bekerja', ['Belum Bekerja', 'Sudah Bekerja'])

# Tombol prediksi
if st.button('Prediksi Gaji Awal'):
    # Buat DataFrame dari input pengguna
    new_participant_data = {
        'Jenis_Kelamin': jenis_kelamin,
        'Usia': usia,
        'Pendidikan': pendidikan,
        'Jurusan': jurusan,
        'Durasi_Jam': durasi_jam,
        'Nilai_Ujian': nilai_ujian,
        'Status_Bekerja': status_bekerja
    }
    new_df_raw = pd.DataFrame([new_participant_data])

    # Preprocessing data baru
    processed_data_for_prediction = preprocess_new_data(new_df_raw)

    # Prediksi
    predicted_gaji = loaded_huber_model.predict(processed_data_for_prediction)

    st.subheader('Hasil Prediksi:')
    st.success(f'Gaji Awal yang Diprediksi: **Rp {predicted_gaji[0]*1_000_000:,.2f}** (atau {predicted_gaji[0]:.2f} Juta Rupiah)')

    st.write('''
    **Catatan:**
    - Prediksi ini berdasarkan model yang dilatih dari data pelatihan vokasi.
    - Pastikan nilai input berada dalam rentang yang wajar untuk mendapatkan hasil yang akurat.
    ''')

st.markdown("---")
st.markdown('''
### Cara Menjalankan Aplikasi:
1.  Pastikan Anda telah menyimpan semua file `.pkl` yang diperlukan (`standard_scaler.pkl`, `huber_regressor_model.pkl`, `Label_encoders.pkl`, `One_hot_columns.pkl`) di direktori yang sama dengan `app.py`.
2.  Buka terminal atau command prompt di lingkungan tempat Streamlit terinstal.
3.  Navigasikan ke direktori tempat `app.py` disimpan.
4.  Jalankan perintah: `streamlit run app.py`
''')
