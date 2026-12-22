import os
import base64
import joblib
import pandas as pd
import streamlit as st

# ==============================================================================
# KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="Prediksi keinginan pindah kerja | UAS Bengkel Koding",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model_pindah_kerja.joblib")
BG_PATH = os.path.join(BASE_DIR, "background2.jpg")


@st.cache_data
def get_base64_image(image_path: str) -> str:
    """Membaca file gambar lokal dan mengonversinya menjadi string base64."""
    if not os.path.exists(image_path):
        return ""
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode("utf-8")


def apply_fixed_background():
    """Menetapkan gambar background tetap (tidak ikut bergulir saat di-scroll)."""
    b64 = get_base64_image(BG_PATH)
    if not b64:
        return

    is_dark = st.context.theme.type == "dark"
    if is_dark:
        overlay = "rgba(11, 12, 17, 0.68)"
        card_bg = "rgba(22, 23, 31, 0.88)"
        header_bg = "rgba(11, 12, 17, 0.65)"
    else:
        overlay = "rgba(255, 255, 255, 0.35)"
        card_bg = "rgba(255, 255, 255, 0.88)"
        header_bg = "rgba(255, 255, 255, 0.65)"

    st.html(
        f"""
        <style>
        [data-testid="stMain"] {{
            background-image:
                linear-gradient({overlay}, {overlay}),
                url("data:image/jpeg;base64,{b64}");
            background-attachment: fixed;
            background-position: center center;
            background-size: cover;
            background-repeat: no-repeat;
        }}
        [data-testid="stHeader"] {{
            background-color: {header_bg};
            backdrop-filter: blur(6px);
        }}
        [data-testid="stVerticalBlockBorderWrapper"],
        [data-testid="stMetric"],
        [data-testid="stTabs"] [role="tabpanel"] {{
            background-color: {card_bg};
            backdrop-filter: blur(8px);
            border-radius: 0.75rem;
        }}
        [data-testid="stTabs"] [role="tabpanel"] {{
            padding: 1rem;
        }}
        </style>
        """
    )

# ==============================================================================
# LOAD MODEL PIPELINE
# ==============================================================================
@st.cache_resource
def load_model_bundle(path: str):
    """Memuat bundle pipeline model terbaik sekali saja ke cache memori."""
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
    st.error(f"Gagal memuat model: {exc}", icon=":material/error:", title="Kesalahan pemuatan model")
    st.stop()

if "history" not in st.session_state:
    st.session_state["history"] = []

apply_fixed_background()

# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================
def build_feature_importance_df(trained_pipeline) -> pd.DataFrame:
    """Mengambil skor feature importance langsung dari Random Forest terlatih."""
    prep = trained_pipeline.named_steps["prep"]
    clf = trained_pipeline.named_steps["clf"]
    if not hasattr(clf, "feature_importances_"):
        return pd.DataFrame()
    num_cols = prep.transformers_[0][2]
    cat_cols = prep.transformers_[1][2]
    ohe_names = prep.named_transformers_["cat"].named_steps["ohe"].get_feature_names_out(cat_cols).tolist()
    names = list(num_cols) + ohe_names
    imp_df = (
        pd.DataFrame({"Fitur": names, "Importance": clf.feature_importances_})
        .sort_values("Importance", ascending=False)
        .head(12)
        .sort_values("Importance", ascending=True)
        .reset_index(drop=True)
    )
    imp_df["Persentase"] = (imp_df["Importance"] * 100).round(2)
    return imp_df


def build_risk_gauge_spec(prob_leave: float) -> dict:
    """Membuat konfigurasi ECharts gauge untuk probabilitas risiko pindah kerja."""
    pct = round(prob_leave * 100, 1)
    return {
        "tooltip": {"formatter": "{b}: {c}%"},
        "series": [
            {
                "name": "Risiko pindah kerja",
                "type": "gauge",
                "startAngle": 200,
                "endAngle": -20,
                "min": 0,
                "max": 100,
                "splitNumber": 5,
                "progress": {"show": True, "width": 16},
                "axisLine": {
                    "lineStyle": {
                        "width": 16,
                        "color": [[0.45, "#16A34A"], [0.65, "#EA580C"], [1.0, "#DC2626"]],
                    }
                },
                "pointer": {"show": True, "length": "58%", "width": 5},
                "axisTick": {"show": False},
                "splitLine": {"length": 10, "lineStyle": {"width": 2}},
                "axisLabel": {"distance": 22, "fontSize": 11},
                "title": {"offsetCenter": [0, "70%"], "fontSize": 13},
                "detail": {
                    "valueAnimation": True,
                    "fontSize": 26,
                    "fontWeight": "bold",
                    "offsetCenter": [0, "40%"],
                    "formatter": "{value}%",
                },
                "data": [{"value": pct, "name": "Probabilitas pindah"}],
            }
        ],
    }


def apply_preset(values: dict):
    """Menerapkan preset nilai ke widget form prediksi melalui session_state."""
    for k, v in values.items():
        st.session_state[f"w_{k}"] = v


HIGH_RISK_PRESET = {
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

LOW_RISK_PRESET = {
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

DEFAULT_PRESET = {
    "indeks_pembangunan_kota": 0.91,
    "skor_kepuasan_kerja": 69.3,
    "persentase_kenaikan_gaji": 11.37,
    "lama_pengalaman_thn": 6.0,
    "jeda_pindah_kerja_thn": 1.0,
    "jumlah_modul_selesai": 6,
    "akses_lamaran_linkedin": "Tidak Pernah",
    "ukuran_perusahaan": "50-99",
    "tipe_perusahaan": "Swasta (PT)",
    "status_kuliah": "Tidak kuliah",
    "pengalaman_relevan": "Ada",
    "pendidikan": "S1",
    "jenis_kelamin": "Laki-laki",
    "jurusan": "STEM",
}

for feat_key, default_val in DEFAULT_PRESET.items():
    st.session_state.setdefault(f"w_{feat_key}", default_val)

# ==============================================================================
# SIDEBAR: INFO PROYEK & SIMULASI CEPAT
# ==============================================================================
with st.sidebar:
    st.header("Info proyek UAS", icon=":material/work:")
    st.markdown(
        f"""
        **Bengkel Koding — Data Science**  
        Universitas Dian Nuswantoro (UDINUS)

        - **Nama:** Gemma Albani  
        - **NIM:** `A11.2023.15070`  
        - **Model aktif:** :violet-badge[{model_name}]
        """
    )

    st.space("small")
    st.subheader("Simulasi cepat profil", icon=":material/bolt:")
    st.caption("Isi otomatis seluruh 14 input form untuk pengujian cepat:")

    st.button(
        "Profil berisiko tinggi pindah",
        icon=":material/trending_up:",
        key="btn_preset_high",
        width="stretch",
        on_click=apply_preset,
        args=(HIGH_RISK_PRESET,),
    )
    st.button(
        "Profil cenderung bertahan",
        icon=":material/verified_user:",
        key="btn_preset_low",
        width="stretch",
        on_click=apply_preset,
        args=(LOW_RISK_PRESET,),
    )
    st.button(
        "Reset ke nilai awal",
        icon=":material/restart_alt:",
        key="btn_preset_reset",
        width="stretch",
        on_click=apply_preset,
        args=(DEFAULT_PRESET,),
    )

    st.space("small")
    st.caption("Tips: Gunakan Settings di pojok kanan atas untuk mengganti mode Light / Dark.")

# ==============================================================================
# HEADER & KPI STRIP
# ==============================================================================
st.title("Prediksi keinginan pindah kerja peserta pelatihan", icon=":material/analytics:")
st.caption(
    "Aplikasi interaktif berbasis machine learning untuk mengidentifikasi potensi peserta berpindah kerja (`1`) "
    "atau bertahan (`0`) menggunakan 14 fitur terpilih bebas data leakage dan multikolinearitas."
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Model terbaik", "Random Forest", "Tuned GridSearchCV", border=True, height="stretch")
k2.metric(
    "Test accuracy",
    f"{metrics['Accuracy'] * 100:.2f}%",
    f"Val {val_metrics.get('Val_Accuracy', 0) * 100:.2f}%" if val_metrics else "Evaluasi test",
    border=True,
    height="stretch",
)
k3.metric(
    "Test F1-score",
    f"{metrics['F1-Score'] * 100:.2f}%",
    f"Val {val_metrics.get('Val_F1', 0) * 100:.2f}%" if val_metrics else "Metrik utama",
    border=True,
    height="stretch",
)
k4.metric("Fitur terpilih", f"{len(selected_features)} fitur", "Dari 27 kolom awal", border=True, height="stretch")

st.space("small")

tab_pred, tab_eval, tab_feat = st.tabs([
    ":material/psychology: Prediksi peserta",
    ":material/bar_chart: Evaluasi 9 model",
    ":material/schema: Metodologi & 14 fitur",
])

# ==============================================================================
# TAB 1: PREDIKSI PESERTA
# ==============================================================================
with tab_pred:
    linkedin_opts = ["Tidak Pernah", "Kadang", "Sering"]
    ukuran_opts = ["<10", "10-49", "50-99", "100-500", "500-999", "1000-4999", "5000-9999", "10000+"]
    tipe_opts = ["Swasta (PT)", "Startup berpendanaan", "Sektor publik", "Startup tahap awal", "LSM", "Lainnya"]
    kuliah_opts = ["Tidak kuliah", "Kuliah penuh waktu", "Kuliah paruh waktu"]
    relevan_opts = ["Ada", "Tidak ada"]
    pend_opts = ["SD", "SMA", "S1", "S2", "S3"]
    gender_opts = ["Laki-laki", "Perempuan", "Lainnya"]
    jurusan_opts = ["STEM", "Humaniora", "Bisnis", "Seni", "Tanpa jurusan", "Lainnya"]

    with st.form("form_prediksi_14_fitur", border=False):
        c1, c2, c3 = st.columns(3)

        with c1:
            with st.container(border=True, height="stretch"):
                st.subheader("Kepuasan & aktivitas", icon=":material/sentiment_satisfied:")
                indeks_pembangunan_kota = st.slider(
                    "Indeks pembangunan kota",
                    min_value=0.40,
                    max_value=1.00,
                    step=0.005,
                    key="w_indeks_pembangunan_kota",
                    help="Skala indeks pembangunan kota tempat tinggal peserta (0.40 - 1.00).",
                )
                skor_kepuasan_kerja = st.slider(
                    "Skor kepuasan kerja",
                    min_value=30.0,
                    max_value=90.0,
                    step=0.5,
                    key="w_skor_kepuasan_kerja",
                    help="Tingkat kepuasan kerja di tempat kerja saat ini (30 - 90).",
                )
                persentase_kenaikan_gaji = st.slider(
                    "Persentase kenaikan gaji (%)",
                    min_value=0.0,
                    max_value=20.0,
                    step=0.1,
                    key="w_persentase_kenaikan_gaji",
                )
                akses_lamaran_linkedin_sel = st.segmented_control(
                    "Frekuensi akses lamaran LinkedIn",
                    options=linkedin_opts,
                    key="w_akses_lamaran_linkedin",
                )
                jumlah_modul_selesai = st.number_input(
                    "Jumlah modul pelatihan selesai",
                    min_value=0,
                    max_value=44,
                    step=1,
                    key="w_jumlah_modul_selesai",
                )

        with c2:
            with st.container(border=True, height="stretch"):
                st.subheader("Pengalaman & perusahaan", icon=":material/business_center:")
                lama_pengalaman_thn = st.slider(
                    "Lama pengalaman kerja (tahun)",
                    min_value=0.5,
                    max_value=21.0,
                    step=0.5,
                    key="w_lama_pengalaman_thn",
                    help="0.5 mewakili < 1 tahun, dan 21 mewakili > 20 tahun.",
                )
                jeda_pindah_kerja_thn = st.slider(
                    "Jeda pindah kerja sebelumnya (tahun)",
                    min_value=0.0,
                    max_value=5.0,
                    step=1.0,
                    key="w_jeda_pindah_kerja_thn",
                    help="0 = Belum pernah pindah, 5 = > 4 tahun.",
                )
                pengalaman_relevan_sel = st.segmented_control(
                    "Pengalaman relevan",
                    options=relevan_opts,
                    key="w_pengalaman_relevan",
                )
                ukuran_perusahaan = st.selectbox(
                    "Ukuran perusahaan (jumlah karyawan)",
                    options=ukuran_opts,
                    key="w_ukuran_perusahaan",
                )
                tipe_perusahaan = st.selectbox(
                    "Tipe perusahaan",
                    options=tipe_opts,
                    key="w_tipe_perusahaan",
                )

        with c3:
            with st.container(border=True, height="stretch"):
                st.subheader("Pendidikan & demografi", icon=":material/school:")
                status_kuliah_sel = st.segmented_control(
                    "Status perkuliahan",
                    options=kuliah_opts,
                    key="w_status_kuliah",
                    wrap=True,
                )
                pendidikan_sel = st.segmented_control(
                    "Jenjang pendidikan",
                    options=pend_opts,
                    key="w_pendidikan",
                )
                jurusan = st.selectbox(
                    "Bidang jurusan",
                    options=jurusan_opts,
                    key="w_jurusan",
                )
                jenis_kelamin_sel = st.segmented_control(
                    "Jenis kelamin",
                    options=gender_opts,
                    key="w_jenis_kelamin",
                )

        submitted = st.form_submit_button(
            "Jalankan prediksi sekarang",
            icon=":material/search:",
            type="primary",
            width="stretch",
        )

    # Guard against segmented_control returning None on deselection
    akses_lamaran_linkedin = akses_lamaran_linkedin_sel or "Tidak Pernah"
    pengalaman_relevan = pengalaman_relevan_sel or "Ada"
    status_kuliah = status_kuliah_sel or "Tidak kuliah"
    pendidikan = pendidikan_sel or "S1"
    jenis_kelamin = jenis_kelamin_sel or "Laki-laki"

    if submitted:
        input_row = {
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
        }
        input_df = pd.DataFrame([input_row])[selected_features]

        pred = int(pipeline.predict(input_df)[0])
        proba = pipeline.predict_proba(input_df)[0]
        prob_stay = float(proba[0])
        prob_leave = float(proba[1])
        risiko = "Tinggi" if prob_leave >= 0.65 else ("Sedang" if prob_leave >= 0.45 else "Rendah")

        # Simpan ke riwayat simulasi sesi & last_result
        result_payload = {
            "pred": pred,
            "prob_stay": prob_stay,
            "prob_leave": prob_leave,
            "risiko": risiko,
            "input_row": input_row,
        }
        st.session_state["last_result"] = result_payload
        st.session_state["history"].insert(0, {
            "Status": "Berpotensi pindah (1)" if pred == 1 else "Cenderung bertahan (0)",
            "Probabilitas pindah": prob_leave,
            "Risiko": risiko,
            "Kepuasan": skor_kepuasan_kerja,
            "Kenaikan gaji (%)": persentase_kenaikan_gaji,
            "LinkedIn": akses_lamaran_linkedin,
            "Kota": indeks_pembangunan_kota,
            "Pengalaman (thn)": lama_pengalaman_thn,
        })

    if "last_result" in st.session_state:
        res = st.session_state["last_result"]
        pred = res["pred"]
        prob_stay = res["prob_stay"]
        prob_leave = res["prob_leave"]
        risiko = res["risiko"]
        r_row = res["input_row"]

        with st.container(border=True):
            st.subheader("Hasil analisis & prediksi", icon=":material/fact_check:")
            res_left, res_right = st.columns([1.05, 1.45], vertical_alignment="center")

            with res_left:
                st.echarts_chart(
                    build_risk_gauge_spec(prob_leave),
                    height=300,
                    key="risk_gauge_chart",
                    alt=f"Skor probabilitas pindah kerja sebesar {prob_leave * 100:.1f} persen dengan kategori risiko {risiko}",
                )

            with res_right:
                if pred == 1:
                    st.error(
                        "Model memprediksi peserta memiliki kecenderungan kuat untuk mencari pekerjaan baru.",
                        icon=":material/warning:",
                        title="Berpotensi pindah kerja (1)",
                    )
                else:
                    st.success(
                        "Model memprediksi peserta cenderung bertahan di perusahaan tempatnya bekerja saat ini.",
                        icon=":material/check_circle:",
                        title="Tidak ingin pindah kerja (0)",
                    )

                m_a, m_b, m_c = st.columns(3)
                m_a.metric("Probabilitas pindah", f"{prob_leave * 100:.2f}%", border=True, height="stretch")
                m_b.metric("Probabilitas bertahan", f"{prob_stay * 100:.2f}%", border=True, height="stretch")
                m_c.metric("Kategori risiko", risiko, border=True, height="stretch")

                catatan = []
                if r_row["akses_lamaran_linkedin"] in ("Sering", "Kadang"):
                    catatan.append(f"Aktivitas melamar di LinkedIn: **{r_row['akses_lamaran_linkedin']}**")
                if r_row["skor_kepuasan_kerja"] < 60:
                    catatan.append(f"Kepuasan kerja tergolong rendah (**{r_row['skor_kepuasan_kerja']:.1f}**)")
                if r_row["persentase_kenaikan_gaji"] < 6:
                    catatan.append(f"Kenaikan gaji relatif kecil (**{r_row['persentase_kenaikan_gaji']:.1f}%**)")
                if r_row["indeks_pembangunan_kota"] < 0.70:
                    catatan.append(f"Indeks pembangunan kota rendah (**{r_row['indeks_pembangunan_kota']:.2f}**)")

                if pred == 1:
                    rekom = "Prioritaskan peserta untuk program rekrutmen langsung atau evaluasi paket penawaran kerja."
                else:
                    rekom = "Fokuskan peserta pada pelatihan peningkatan kompetensi lanjutan dan retensi jangka panjang."

                st.info(
                    "**Faktor pemicu utama:** "
                    + (", ".join(catatan) if catatan else "Profil kerja dan kompensasi relatif stabil")
                    + f"\n\n**Rekomendasi HR:** {rekom}",
                    icon=":material/lightbulb:",
                )

    if st.session_state["history"]:
        st.space("small")
        hdr_l, hdr_r = st.columns([3, 1], vertical_alignment="bottom")
        hdr_l.subheader("Riwayat simulasi sesi ini", icon=":material/history:")
        if hdr_r.button("Bersihkan riwayat", icon=":material/delete_sweep:", key="clear_hist", width="stretch"):
            st.session_state["history"] = []
            st.rerun()

        hist_df = pd.DataFrame(st.session_state["history"])
        st.dataframe(
            hist_df,
            hide_index=True,
            alt="Riwayat hasil simulasi prediksi peserta selama sesi berjalan",
            column_config={
                "Probabilitas pindah": st.column_config.ProgressColumn(
                    "Probabilitas pindah",
                    format="percent",
                    min_value=0.0,
                    max_value=1.0,
                ),
                "Kepuasan": st.column_config.NumberColumn("Kepuasan", format="%.1f"),
                "Kenaikan gaji (%)": st.column_config.NumberColumn("Kenaikan gaji", format="%.1f%%"),
                "Kota": st.column_config.NumberColumn("Indeks kota", format="%.2f"),
            },
        )

# ==============================================================================
# TAB 2: EVALUASI 9 MODEL & FEATURE IMPORTANCE
# ==============================================================================
with tab_eval:
    st.subheader("Perbandingan performa 9 model (3 kategori × 3 skenario)", icon=":material/bar_chart:")

    if comp_records:
        comp_df = pd.DataFrame(comp_records)
        metric_choice = st.segmented_control(
            "Pilih metrik evaluasi untuk ditampilkan pada grafik",
            options=["F1-Score", "Accuracy", "Precision", "Recall"],
            default="F1-Score",
            key="eval_metric_selector",
        ) or "F1-Score"

        wide_comp = comp_df.pivot(index="Model", columns="Skenario", values=metric_choice).reset_index()
        scenario_cols = [c for c in wide_comp.columns if c != "Model"]

        chart_spec = {
            "legend": {"top": 0},
            "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
            "dataset": {"source": wide_comp},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value", "min": 0, "max": 1, "axisLabel": {"formatter": "percent"}},
            "series": [
                {"type": "bar", "name": col, "encode": {"x": "Model", "y": col}}
                for col in scenario_cols
            ],
        }
        st.echarts_chart(
            chart_spec,
            height=380,
            key="nine_models_chart",
            alt=f"Perbandingan {metric_choice} untuk 9 model pada 3 skenario eksperimen",
        )

        st.dataframe(
            comp_df,
            hide_index=True,
            alt="Tabel metrik Accuracy, Precision, Recall, dan F1-Score untuk seluruh 9 model",
            column_config={
                "Accuracy": st.column_config.ProgressColumn("Accuracy", format="percent", min_value=0.0, max_value=1.0),
                "Precision": st.column_config.ProgressColumn("Precision", format="percent", min_value=0.0, max_value=1.0),
                "Recall": st.column_config.ProgressColumn("Recall", format="percent", min_value=0.0, max_value=1.0),
                "F1-Score": st.column_config.ProgressColumn("F1-Score", format="percent", min_value=0.0, max_value=1.0),
            },
        )

    st.space("small")
    st.subheader("Top 12 fitur paling berpengaruh (Random Forest tuned)", icon=":material/insights:")
    imp_df = build_feature_importance_df(pipeline)
    if not imp_df.empty:
        imp_spec = {
            "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
            "grid": {"left": 210, "right": 30, "top": 20, "bottom": 30},
            "dataset": {"source": imp_df},
            "xAxis": {"type": "value", "axisLabel": {"formatter": "percent"}},
            "yAxis": {"type": "category"},
            "series": [
                {
                    "type": "bar",
                    "name": "Importance",
                    "encode": {"x": "Importance", "y": "Fitur"},
                }
            ],
        }
        st.echarts_chart(
            imp_spec,
            height=60 + 28 * len(imp_df),
            key="feature_importance_chart",
            alt="Peringkat 12 fitur terolah paling berpengaruh pada model Random Forest teroptimasi",
        )

# ==============================================================================
# TAB 3: METODOLOGI & 14 FITUR TERPILIH
# ==============================================================================
with tab_feat:
    st.subheader("Alur pipeline anti-leakage", icon=":material/schema:")
    st.mermaid_chart(
        """
        flowchart LR
            A[Dataset 25.000 Baris] --> B[Split 60% Train / 20% Val / 20% Test]
            B --> C[Cleaning & Deduplikasi di Train]
            C --> D[Uji ANOVA + Chi-Square + Cek Multikolinearitas 0.98]
            D --> E[14 Fitur Terpilih]
            E --> F[ColumnTransformer + SMOTE pada Train]
            F --> G[GridSearchCV StratifiedKFold]
            G --> H[Validasi & Evaluasi Test]
            H --> I[Deploy Pipeline ke Streamlit Cloud]
        """,
        alt="Diagram alur end-to-end dari splitting sebelum preprocessing hingga deployment Streamlit Cloud",
    )

    st.subheader("Ringkasan keputusan metodologi", icon=":material/fact_check:")
    st.table(
        {
            ":material/call_split: Data splitting awal": "3-Way Split (60% Train, 20% Validation, 20% Test) dilakukan **sebelum preprocessing**.",
            ":material/gpp_good: Pencegahan data leakage": "`sudah_ajukan_resign` (Cramér's V `0.7051`) dihapus; deduplikasi & `SMOTE` hanya pada Train.",
            ":material/analytics: Uji relasi pasca-encoding": "**One-Way ANOVA (`f_classif`)** untuk numerik + **Chi-Square/Cramér's V** untuk kategorikal (`p < 0.05`).",
            ":material/compress: Penanganan multikolinearitas": "Terdeteksi korelasi `0.98` pada Gaji vs Pengalaman dan Jam vs Modul; dipilih fitur dengan ANOVA F tertinggi.",
            ":material/trophy: Pemilihan model terbaik": "**Random Forest (Tuned)** menang konsisten di Validation (`F1 0.7423`) & Test (`F1 0.7220`, `Acc 86.14%`).",
        },
        border="horizontal",
        width="content",
        alt="Ringkasan lima keputusan metodologi utama pada proyek UAS",
    )

    st.space("small")
    st.subheader("Daftar 14 fitur terpilih & alasan statistik", icon=":material/checklist:")
    feat_table = pd.DataFrame([
        {"No": 1, "Fitur": "indeks_pembangunan_kota", "Tipe": "Numerik", "Alasan": "ANOVA F tertinggi #1 (p < 0.001) dan mewakili 123 kode_kota secara ringkas."},
        {"No": 2, "Fitur": "skor_kepuasan_kerja", "Tipe": "Numerik", "Alasan": "ANOVA F tertinggi #2 (p < 0.001); faktor psikologis terkuat pemicu resign."},
        {"No": 3, "Fitur": "persentase_kenaikan_gaji", "Tipe": "Numerik", "Alasan": "ANOVA F tertinggi #3 (p < 0.001); mencerminkan kepuasan kompensasi."},
        {"No": 4, "Fitur": "lama_pengalaman_thn", "Tipe": "Numerik", "Alasan": "ANOVA F kuat #4 (p < 0.001); mewakili estimasi gaji (korelasi r=0.98)."},
        {"No": 5, "Fitur": "jeda_pindah_kerja_thn", "Tipe": "Numerik", "Alasan": "Signifikan di ANOVA (p < 0.001) setelah dikonversi dari teks ke numerik."},
        {"No": 6, "Fitur": "jumlah_modul_selesai", "Tipe": "Numerik", "Alasan": "Signifikan di ANOVA (p < 0.05); mewakili jam_pelatihan (korelasi r=0.98)."},
        {"No": 7, "Fitur": "akses_lamaran_linkedin", "Tipe": "Kategorikal", "Alasan": "Chi-Square & Cramér's V tertinggi non-leakage (0.4185, p < 0.001)."},
        {"No": 8, "Fitur": "ukuran_perusahaan", "Tipe": "Kategorikal", "Alasan": "Cramér's V kuat (0.2491, p < 0.001); skala perusahaan memengaruhi stabilitas."},
        {"No": 9, "Fitur": "tipe_perusahaan", "Tipe": "Kategorikal", "Alasan": "Cramér's V tinggi (0.2234, p < 0.001); membedakan PT, startup, & publik."},
        {"No": 10, "Fitur": "status_kuliah", "Tipe": "Kategorikal", "Alasan": "Signifikan pada Chi-Square (Cramér's V 0.1547, p < 0.001)."},
        {"No": 11, "Fitur": "pengalaman_relevan", "Tipe": "Kategorikal", "Alasan": "Signifikan pada Chi-Square (Cramér's V 0.1293, p < 0.001)."},
        {"No": 12, "Fitur": "pendidikan", "Tipe": "Kategorikal", "Alasan": "Signifikan pada Chi-Square (Cramér's V 0.0919, p < 0.001)."},
        {"No": 13, "Fitur": "jenis_kelamin", "Tipe": "Kategorikal", "Alasan": "Signifikan pada Chi-Square (Cramér's V 0.0741, p < 0.001)."},
        {"No": 14, "Fitur": "jurusan", "Tipe": "Kategorikal", "Alasan": "Signifikan pada Chi-Square (Cramér's V 0.0546, p < 0.001)."},
    ])
    st.dataframe(
        feat_table,
        hide_index=True,
        alt="Daftar 14 fitur terpilih beserta tipe data dan alasan statistik pemilihannya",
    )
