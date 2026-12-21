# Prediksi Keinginan Pindah Kerja Peserta Pelatihan (UAS Bengkel Koding Data Science)

**Identitas Mahasiswa:**
- **Nama Lengkap:** Gemma Albani
- **NIM:** A11.2023.15070
- **Program Studi:** S1 - Teknik Informatika
- **Institusi:** Universitas Dian Nuswantoro (UDINUS)

## Deskripsi Proyek
Aplikasi web berbasis **Streamlit** untuk memprediksi potensi peserta pelatihan Data Science ingin pindah kerja (`1`) atau bertahan (`0`), dibangun mengikuti alur lengkap Data Science:
1. **EDA & Audit Kualitas Data** (Pearson + Cramér's V + deteksi anomali & *data leakage*)
2. **Direct Modeling (Baseline)** dengan 3 kategori model
3. **Splitting 3-Way (`Train 60% / Validation 20% / Test 20%`) Sebelum Preprocessing** + pembersihan data + analisis relasi **pasca-encoding** + uji **ANOVA (`f_classif`)** & **Chi-Square** + penanganan multikolinearitas (`0.98`) untuk memilih **14 fitur terbaik** + `SMOTE` pada *Train set*
4. **Hyperparameter Tuning** (`GridSearchCV` + `StratifiedKFold`)
5. **Perbandingan 9 Model**, interpretasi model terbaik, dan penyimpanan `Pipeline` `.joblib`
6. **Deployment Web** ke **Streamlit Cloud**

## Struktur Repository
- `UAS_BengKod_A11.2023.15070.ipynb` — Notebook Google Colab lengkap (Tahap 1 s.d. Tahap 5).
- `app.py` — Aplikasi web Streamlit (form 14 fitur terpilih, profil cepat, evaluasi 9 model, & penjelasan fitur).
- `models/best_model_pindah_kerja.joblib` — Pipeline model terbaik siap inferensi.
- `requirements.txt` — Dependensi Python untuk Streamlit Cloud.

## Menjalankan Secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```
