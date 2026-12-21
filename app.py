import os
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================================================================
# KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="Prediksi Keinginan Pindah Kerja | UAS Bengkel Koding",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model_pindah_kerja.joblib")

# ==============================================================================
# LOAD MODEL PIPELINE
# ==============================================================================
@st.cache_resource
def load_model_bundle(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"File model tidak ditemukan di: {path}")
    return joblib.load(path)


try:
    bundle = load_model_bundle(MODEL_PATH)
    pipeline = bundle["pipeline"]
    selected_features = bundle["selected_features"]
    model_name = bundle["model_name"]
    metrics = bundle["metrics"]
    val_metrics = bundle.get("val_metrics", {})
    comp_records = bundle.get("comparison_9_models", [])
except Exception as exc:
    st.error(f"Gagal memuat model: {exc}")
    st.stop()

# ==============================================================================
# SIDEBAR IDENTITAS & PRESET CEPAT
# ==============================================================================
with st.sidebar:
    st.title("💼 Info Proyek UAS")
    st.markdown(
        f"""
        **Bengkel Koding — Data Science**  
        Universitas Dian Nuswantoro (UDINUS)

        - **Nama:** Gemma Albani  
        - **NIM:** A11.2023.15070  
        - **Model Terbaik:** `{model_name}`  
        - **Fitur Terpilih:** {len(selected_features)} Fitur (6 Numerik + 8 Kategorikal)
        """
    )
    st.divider()
    st.subheader("⚡ Isi Cepat Contoh Profil")
    st.caption("Klik salah satu tombol untuk simulasi cepat saat demonstrasi:")

    if st.button("🔴 Profil Berisiko Tinggi Pindah", width="stretch"):
        st.session_state["preset"] = {
            "indeks_pembangunan_kota": 0.62,
            "skor_kepuasan_kerja": 40.0,
            "persentase_kenaikan_gaji": 2.0,
            "lama_pengalaman_thn": 2.0,
            "jeda_pindah_kerja_thn": 1.0,
            "jumlah_modul_selesai": 4,
            "akses_lamaran_linkedin": "Sering",
            "ukuran_perusahaan": "<10",
            "tipe_perusahaan": "Startup tahap awal",
            "status_kuliah": "Kuliah penuh waktu",
            "pengalaman_relevan": "Tidak ada",
            "pendidikan": "S1",
            "jenis_kelamin": "Laki-laki",
            "jurusan": "STEM",
        }
    if st.button("🟢 Profil Cenderung Bertahan", width="stretch"):
        st.session_state["preset"] = {
            "indeks_pembangunan_kota": 0.92,
            "skor_kepuasan_kerja": 84.0,
            "persentase_kenaikan_gaji": 15.5,
            "lama_pengalaman_thn": 10.0,
            "jeda_pindah_kerja_thn": 4.0,
            "jumlah_modul_selesai": 12,
            "akses_lamaran_linkedin": "Tidak Pernah",
            "ukuran_perusahaan": "1000-4999",
            "tipe_perusahaan": "Swasta (PT)",
            "status_kuliah": "Tidak kuliah",
            "pengalaman_relevan": "Ada",
            "pendidikan": "S1",
            "jenis_kelamin": "Laki-laki",
            "jurusan": "STEM",
        }
    if st.button("🔄 Reset ke Nilai Default", width="stretch"):
        st.session_state.pop("preset", None)

preset = st.session_state.get("preset", {})

# ==============================================================================
# HEADER UTAMA
# ==============================================================================
st.title("Prediksi Keinginan Pindah Kerja Peserta Pelatihan")
st.markdown(
    "Aplikasi ini memprediksi apakah peserta pelatihan berpotensi **ingin pindah kerja (`1`)** "
    "atau **bertahan / tidak ingin pindah kerja (`0`)** menggunakan **14 fitur terpilih** hasil seleksi statistik "
    "(**One-Way ANOVA**, **Chi-Square/Cramér's V**, serta penghapusan fitur *data leakage* dan multikolinearitas)."
)

tab_pred, tab_eval, tab_feat = st.tabs([
    "🔮 Prediksi Peserta",
    "📊 Performa & Evaluasi 9 Model",
    "📚 Penjelasan 14 Fitur & Metodologi"
])

# ==============================================================================
# TAB 1: FORM INPUT 14 FITUR & PREDIKSI
# ==============================================================================
with tab_pred:
    st.subheader("Form Input Data Peserta (14 Fitur Terpilih)")

    linkedin_opts = ["Tidak Pernah", "Kadang", "Sering"]
    ukuran_opts = ["<10", "10-49", "50-99", "100-500", "500-999", "1000-4999", "5000-9999", "10000+"]
    tipe_opts = ["Swasta (PT)", "Startup berpendanaan", "Sektor publik", "Startup tahap awal", "LSM", "Lainnya"]
    kuliah_opts = ["Tidak kuliah", "Kuliah penuh waktu", "Kuliah paruh waktu"]
    relevan_opts = ["Ada", "Tidak ada"]
    pend_opts = ["SD", "SMA", "S1", "S2", "S3"]
    gender_opts = ["Laki-laki", "Perempuan", "Lainnya"]
    jurusan_opts = ["STEM", "Humaniora", "Bisnis", "Seni", "Tanpa jurusan", "Lainnya"]

    def idx_of(opts, val, default_idx=0):
        return opts.index(val) if val in opts else default_idx

    with st.form("form_prediksi_14_fitur"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**1️⃣ Kepuasan, Kompensasi, & Wilayah**")
            indeks_pembangunan_kota = st.slider(
                "Indeks Pembangunan Kota (0.40 - 1.00)",
                min_value=0.40, max_value=1.00,
                value=float(preset.get("indeks_pembangunan_kota", 0.91)),
                step=0.005,
            )
            skor_kepuasan_kerja = st.slider(
                "Skor Kepuasan Kerja (30 - 90)",
                min_value=30.0, max_value=90.0,
                value=float(preset.get("skor_kepuasan_kerja", 69.3)),
                step=0.5,
            )
            persentase_kenaikan_gaji = st.slider(
                "Persentase Kenaikan Gaji (%)",
                min_value=0.0, max_value=20.0,
                value=float(preset.get("persentase_kenaikan_gaji", 11.37)),
                step=0.1,
            )
            akses_lamaran_linkedin = st.selectbox(
                "Akses Lamaran LinkedIn",
                options=linkedin_opts,
                index=idx_of(linkedin_opts, preset.get("akses_lamaran_linkedin", "Tidak Pernah")),
            )
            jumlah_modul_selesai = st.number_input(
                "Jumlah Modul Pelatihan Selesai (0 - 44)",
                min_value=0, max_value=44,
                value=int(preset.get("jumlah_modul_selesai", 6)),
                step=1,
            )

        with col2:
            st.markdown("**2️⃣ Pengalaman & Perusahaan Saat Ini**")
            lama_pengalaman_thn = st.slider(
                "Lama Pengalaman Kerja (Tahun)",
                min_value=0.5, max_value=21.0,
                value=float(preset.get("lama_pengalaman_thn", 6.0)),
                step=0.5,
                help="0.5 mewakili < 1 tahun, dan 21 mewakili > 20 tahun."
            )
            jeda_pindah_kerja_thn = st.slider(
                "Jeda Pindah Kerja Sebelumnya (Tahun)",
                min_value=0.0, max_value=5.0,
                value=float(preset.get("jeda_pindah_kerja_thn", 1.0)),
                step=1.0,
                help="0 = Belum pernah pindah, 5 = > 4 tahun."
            )
            pengalaman_relevan = st.selectbox(
                "Pengalaman Relevan",
                options=relevan_opts,
                index=idx_of(relevan_opts, preset.get("pengalaman_relevan", "Ada")),
            )
            ukuran_perusahaan = st.selectbox(
                "Ukuran Perusahaan (Karyawan)",
                options=ukuran_opts,
                index=idx_of(ukuran_opts, preset.get("ukuran_perusahaan", "50-99"), default_idx=2),
            )
            tipe_perusahaan = st.selectbox(
                "Tipe Perusahaan",
                options=tipe_opts,
                index=idx_of(tipe_opts, preset.get("tipe_perusahaan", "Swasta (PT)")),
            )

        with col3:
            st.markdown("**3️⃣ Profil Pendidikan & Demografi**")
            status_kuliah = st.selectbox(
                "Status Kuliah",
                options=kuliah_opts,
                index=idx_of(kuliah_opts, preset.get("status_kuliah", "Tidak kuliah")),
            )
            pendidikan = st.selectbox(
                "Jenjang Pendidikan",
                options=pend_opts,
                index=idx_of(pend_opts, preset.get("pendidikan", "S1"), default_idx=2),
            )
            jurusan = st.selectbox(
                "Bidang Jurusan",
                options=jurusan_opts,
                index=idx_of(jurusan_opts, preset.get("jurusan", "STEM")),
            )
            jenis_kelamin = st.selectbox(
                "Jenis Kelamin",
                options=gender_opts,
                index=idx_of(gender_opts, preset.get("jenis_kelamin", "Laki-laki")),
            )

        submitted = st.form_submit_button("🔍 Prediksi Sekarang", type="primary", width="stretch")

    if submitted:
        input_df = pd.DataFrame([{
            "indeks_pembangunan_kota": indeks_pembangunan_kota,
            "skor_kepuasan_kerja": skor_kepuasan_kerja,
            "persentase_kenaikan_gaji": persentase_kenaikan_gaji,
            "lama_pengalaman_thn": lama_pengalaman_thn,
            "jeda_pindah_kerja_thn": jeda_pindah_kerja_thn,
            "jumlah_modul_selesai": jumlah_modul_selesai,
            "akses_lamaran_linkedin": akses_lamaran_linkedin,
            "ukuran_perusahaan": ukuran_perusahaan,
            "tipe_perusahaan": tipe_perusahaan,
            "status_kuliah": status_kuliah,
            "pengalaman_relevan": pengalaman_relevan,
            "pendidikan": pendidikan,
            "jenis_kelamin": jenis_kelamin,
            "jurusan": jurusan,
        }])[selected_features]

        pred = int(pipeline.predict(input_df)[0])
        proba = pipeline.predict_proba(input_df)[0]
        prob_leave = float(proba[1])

        st.divider()
        st.subheader("Hasil Prediksi Model")

        c_res1, c_res2, c_res3 = st.columns(3)
        with c_res1:
            if pred == 1:
                st.error("⚠️ **BERPOTENSI PINDAH KERJA (1)**")
            else:
                st.success("✅ **TIDAK INGIN PINDAH KERJA (0)**")
        with c_res2:
            st.metric("Probabilitas Ingin Pindah", f"{prob_leave * 100:.2f}%")
        with c_res3:
            risiko = "Tinggi" if prob_leave >= 0.65 else ("Sedang" if prob_leave >= 0.45 else "Rendah")
            st.metric("Kategori Risiko Attrition", risiko)

        st.progress(prob_leave, text=f"Skor Kecenderungan Pindah Kerja: {prob_leave * 100:.1f}%")

        catatan = []
        if akses_lamaran_linkedin in ("Sering", "Kadang"):
            catatan.append(f"- Peserta **{akses_lamaran_linkedin.lower()}** mengakses lamaran di LinkedIn.")
        if skor_kepuasan_kerja < 60:
            catatan.append(f"- Skor kepuasan kerja rendah (**{skor_kepuasan_kerja:.1f}**).")
        if persentase_kenaikan_gaji < 6:
            catatan.append(f"- Persentase kenaikan gaji kecil (**{persentase_kenaikan_gaji:.1f}%**).")
        if indeks_pembangunan_kota < 0.70:
            catatan.append(f"- Indeks pembangunan kota rendah (**{indeks_pembangunan_kota:.2f}**).")

        if pred == 1:
            st.warning(
                "Peserta diprediksi **memiliki keinginan pindah kerja**.\n\n"
                + ("\n".join(catatan) if catatan else "- Kombinasi faktor profil & kondisi kerja mengindikasikan niat pindah.")
                + "\n\n**Rekomendasi HR:** Prioritaskan peserta ini sebagai kandidat rekrutmen aktif atau tinjau penawaran kompensasi."
            )
        else:
            st.info(
                "Peserta diprediksi **cenderung bertahan di tempat kerja saat ini**.\n\n"
                + ("\n".join(catatan) if catatan else "- Tingkat kepuasan kerja dan stabilitas karier cukup baik.")
                + "\n\n**Rekomendasi HR:** Cocok untuk program peningkatan kompetensi lanjutan atau retensi jangka panjang."
            )

        with st.expander("Lihat Data Masukan yang Diproses Pipeline"):
            st.dataframe(input_df, width="stretch")

# ==============================================================================
# TAB 2: PERFORMA & EVALUASI 9 MODEL
# ==============================================================================
with tab_eval:
    st.subheader(f"Performa Model Terbaik Terpilih: {model_name}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy (Test)", f"{metrics['Accuracy'] * 100:.2f}%")
    m2.metric("Precision (Test)", f"{metrics['Precision'] * 100:.2f}%")
    m3.metric("Recall (Test)", f"{metrics['Recall'] * 100:.2f}%")
    m4.metric("F1-Score (Test)", f"{metrics['F1-Score'] * 100:.2f}%")

    if val_metrics:
        st.caption(
            f"Validasi Silang (Best CV F1): **{val_metrics.get('Best_CV_F1', 0):.4f}** | "
            f"Validation Set F1: **{val_metrics.get('Val_F1', 0):.4f}** | "
            f"Validation Accuracy: **{val_metrics.get('Val_Accuracy', 0)*100:.2f}%**"
        )

    if comp_records:
        st.subheader("Perbandingan 9 Model (3 Kategori × 3 Skenario Eksperimen)")
        comp_df = pd.DataFrame(comp_records)
        st.dataframe(comp_df, width="stretch")

        fig, ax = plt.subplots(figsize=(10, 4.3))
        sns.barplot(data=comp_df, x="Model", y="F1-Score", hue="Skenario", ax=ax, palette="viridis")
        ax.set_title("Perbandingan F1-Score di 3 Skenario Eksperimen", fontweight="bold")
        ax.set_ylim(0, 1.05)
        for p in ax.patches:
            h = p.get_height()
            if h > 0:
                ax.annotate(f"{h:.3f}", (p.get_x() + p.get_width() / 2.0, h + 0.01), ha="center", fontsize=8, fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig)

# ==============================================================================
# TAB 3: PENJELASAN 14 FITUR & METODOLOGI
# ==============================================================================
with tab_feat:
    st.subheader("Metodologi Anti-Leakage, Uji ANOVA/Chi-Square, & Penanganan Multikolinearitas")
    st.markdown(
        """
        1. **Data Splitting Sebelum Preprocessing:** Dataset dibagi **3 bagian terlebih dahulu** (**60% Train : 20% Validation : 20% Test**) sebelum dilakukan pembersihan duplikat di `Train`, imputasi, encoding, scaling, maupun `SMOTE`.
        2. **Analisis Relasi Pasca-Preprocessing & Encoding:**
           - **Uji One-Way ANOVA (`f_classif`):** Memastikan tidak ada fitur numerik signifikan terhadap target yang terlewat oleh korelasi Pearson.
           - **Uji Chi-Square & Cramér's V:** Mengukur signifikansi seluruh fitur kategorikal yang telah dibersihkan terhadap target.
           - **Penanganan Multikolinearitas (`r = 0,98`):** Setelah `lama_pengalaman_thn` dikonversi ke numerik, terdeteksi korelasi **0,98** antara `estimasi_gaji_bulanan_juta` vs `lama_pengalaman_thn` dan **0,98** antara `jam_pelatihan` vs `jumlah_modul_selesai`. Masing-masing dipilih fitur dengan nilai ANOVA F tertinggi (`lama_pengalaman_thn` dan `jumlah_modul_selesai`) agar tidak terjadi multikolinearitas.
        3. **Penghapusan Data Leakage & Fitur Tidak Signifikan:** `sudah_ajukan_resign` (Cramér's V `0,7051`) dihapus karena kebocoran target; fitur dengan `p >= 0,05` (`skor_tes_awal`, `jarak_rumah_ke_kantor_km`, `sumber_info`, `wilayah`, `kegiatan_ekstrakurikuler`) dibuang.
        """
    )

    feat_table = pd.DataFrame([
        {"No": 1, "Fitur": "indeks_pembangunan_kota", "Tipe": "Numerik", "Dasar Pemilihan": "ANOVA F tertinggi #1 (p < 0.001) & mewakili 123 kode_kota secara ringkas."},
        {"No": 2, "Fitur": "skor_kepuasan_kerja", "Tipe": "Numerik", "Dasar Pemilihan": "ANOVA F tertinggi #2 (p < 0.001); pendorong psikologis utama pindah kerja."},
        {"No": 3, "Fitur": "persentase_kenaikan_gaji", "Tipe": "Numerik", "Dasar Pemilihan": "ANOVA F tertinggi #3 (p < 0.001); mencerminkan kepuasan pertumbuhan gaji."},
        {"No": 4, "Fitur": "lama_pengalaman_thn", "Tipe": "Numerik", "Dasar Pemilihan": "ANOVA F kuat #4 (p < 0.001); dipilih mewakili estimasi gaji (korelasi r=0.98)."},
        {"No": 5, "Fitur": "jeda_pindah_kerja_thn", "Tipe": "Numerik", "Dasar Pemilihan": "Terungkap signifikan di ANOVA (p < 0.001) setelah dikonversi dari teks ke numerik."},
        {"No": 6, "Fitur": "jumlah_modul_selesai", "Tipe": "Numerik", "Dasar Pemilihan": "Signifikan di ANOVA (p < 0.05); dipilih mewakili jam_pelatihan (korelasi r=0.98)."},
        {"No": 7, "Fitur": "akses_lamaran_linkedin", "Tipe": "Kategorikal", "Dasar Pemilihan": "Chi-Square & Cramér's V tertinggi non-leakage (0.4185, p < 0.001)."},
        {"No": 8, "Fitur": "ukuran_perusahaan", "Tipe": "Kategorikal", "Dasar Pemilihan": "Cramér's V tinggi (0.2491, p < 0.001); skala perusahaan memengaruhi stabilitas karier."},
        {"No": 9, "Fitur": "tipe_perusahaan", "Tipe": "Kategorikal", "Dasar Pemilihan": "Cramér's V kuat (0.2234, p < 0.001); membedakan PT swasta, startup, & publik."},
        {"No": 10, "Fitur": "status_kuliah", "Tipe": "Kategorikal", "Dasar Pemilihan": "Signifikan pada Chi-Square (Cramér's V 0.1547, p < 0.001)."},
        {"No": 11, "Fitur": "pengalaman_relevan", "Tipe": "Kategorikal", "Dasar Pemilihan": "Signifikan pada Chi-Square (Cramér's V 0.1293, p < 0.001)."},
        {"No": 12, "Fitur": "pendidikan", "Tipe": "Kategorikal", "Dasar Pemilihan": "Signifikan pada Chi-Square (Cramér's V 0.0919, p < 0.001)."},
        {"No": 13, "Fitur": "jenis_kelamin", "Tipe": "Kategorikal", "Dasar Pemilihan": "Signifikan pada Chi-Square (Cramér's V 0.0741, p < 0.001)."},
        {"No": 14, "Fitur": "jurusan", "Tipe": "Kategorikal", "Dasar Pemilihan": "Signifikan pada Chi-Square (Cramér's V 0.0546, p < 0.001)."},
    ])
    st.table(feat_table)
