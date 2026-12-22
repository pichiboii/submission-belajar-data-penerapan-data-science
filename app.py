from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Dropout Mahasiswa - Jaya Jaya Institut",
    page_icon="🎓",
    layout="wide",
)

PIPELINE_PATH = Path(__file__).parent / "model" / "dropout_pipeline.joblib"

NUM_BOUNDS = {
    "Age_at_enrollment": (15, 100),
    "Previous_qualification_grade": (0.0, 200.0),
    "Admission_grade": (0.0, 200.0),
    "Curricular_units_1st_sem_grade": (0.0, 20.0),
    "Unemployment_rate": (0.0, 100.0),
    "Inflation_rate": (None, None),
    "GDP": (None, None),
}

DISPLAY_LABELS = {
    "yes": "Ya",
    "no": "Tidak",
    "female": "Perempuan",
    "male": "Laki-laki",
    "daytime": "Siang (Daytime)",
    "evening": "Malam (Evening)",
}


@st.cache_resource
def load_artifacts():
    return joblib.load(PIPELINE_PATH)


artifacts = load_artifacts()
pipeline = artifacts["pipeline"]
threshold = artifacts["threshold"]
features = artifacts["features"]
cat_categories = artifacts["cat_categories"]
cat_defaults = artifacts["cat_defaults"]
num_stats = artifacts["num_stats"]


def format_option(val):
    return DISPLAY_LABELS.get(str(val), str(val))


def cat_input(col, label, container):
    options = cat_categories[col]
    default_val = cat_defaults[col]
    default_idx = options.index(default_val) if default_val in options else 0
    return container.selectbox(
        label,
        options=options,
        index=default_idx,
        format_func=format_option,
        key=col,
    )


def num_input(col, label, container):
    stats = num_stats[col]
    min_b, max_b = NUM_BOUNDS.get(col, (0, 100))
    if stats["is_int"]:
        return container.number_input(
            label,
            min_value=int(min_b) if min_b is not None else None,
            max_value=int(max_b) if max_b is not None else None,
            value=int(round(stats["median"])),
            step=1,
            key=col,
        )
    return container.number_input(
        label,
        min_value=float(min_b) if min_b is not None else None,
        max_value=float(max_b) if max_b is not None else None,
        value=round(float(stats["median"]), 2),
        step=0.1,
        format="%.2f",
        key=col,
    )


def validate_inputs(user_inputs):
    errors = []
    enrolled = user_inputs["Curricular_units_1st_sem_enrolled"]
    approved = user_inputs["Curricular_units_1st_sem_approved"]
    without_eval = user_inputs["Curricular_units_1st_sem_without_evaluations"]
    if approved > enrolled:
        errors.append(
            "Jumlah unit lulus Semester 1 tidak boleh melebihi jumlah unit yang diambil."
        )
    if without_eval > enrolled:
        errors.append(
            "Jumlah unit tanpa evaluasi Semester 1 tidak boleh melebihi jumlah unit yang diambil."
        )
    return errors


st.title("🎓 Sistem Deteksi Dini Risiko Dropout Mahasiswa")
st.write(
    "Prototype **Jaya Jaya Institut** menggunakan model **XGBoost Pipeline** untuk mendeteksi risiko **Dropout** sejak **akhir Semester 1** berdasarkan data demografi, pendaftaran, keuangan, dan performa akademik Semester 1."
)

user_inputs = {}

with st.form("prediction_form"):
    st.subheader("1. Profil Mahasiswa")
    c1, c2, c3 = st.columns(3)
    user_inputs["Gender"] = cat_input("Gender", "Jenis Kelamin", c1)
    user_inputs["Age_at_enrollment"] = num_input("Age_at_enrollment", "Usia saat Mendaftar", c2)
    user_inputs["Marital_status"] = cat_input("Marital_status", "Status Pernikahan", c3)
    user_inputs["Nacionality"] = cat_input("Nacionality", "Kewarganegaraan", c1)
    user_inputs["Displaced"] = cat_input("Displaced", "Perantau (Displaced)", c2)
    user_inputs["International"] = cat_input("International", "Mahasiswa Internasional", c3)
    user_inputs["Educational_special_needs"] = cat_input(
        "Educational_special_needs", "Kebutuhan Khusus Pendidikan", c1
    )

    st.subheader("2. Pendaftaran & Pendidikan Sebelumnya")
    c1, c2 = st.columns(2)
    user_inputs["Course"] = cat_input("Course", "Program Studi", c1)
    user_inputs["Daytime_evening_attendance"] = cat_input(
        "Daytime_evening_attendance", "Waktu Perkuliahan", c2
    )
    user_inputs["Application_mode"] = cat_input("Application_mode", "Jalur Pendaftaran", c1)
    user_inputs["Application_order"] = cat_input(
        "Application_order", "Urutan Pilihan Pendaftaran (0 = pilihan pertama)", c2
    )
    user_inputs["Previous_qualification"] = cat_input(
        "Previous_qualification", "Kualifikasi Pendidikan Sebelumnya", c1
    )
    user_inputs["Previous_qualification_grade"] = num_input(
        "Previous_qualification_grade", "Nilai Pendidikan Sebelumnya (0-200)", c2
    )
    user_inputs["Admission_grade"] = num_input("Admission_grade", "Nilai Masuk (0-200)", c1)

    st.subheader("3. Latar Belakang Orang Tua")
    c1, c2 = st.columns(2)
    user_inputs["Mothers_qualification"] = cat_input("Mothers_qualification", "Pendidikan Ibu", c1)
    user_inputs["Fathers_qualification"] = cat_input("Fathers_qualification", "Pendidikan Ayah", c2)
    user_inputs["Mothers_occupation"] = cat_input("Mothers_occupation", "Pekerjaan Ibu", c1)
    user_inputs["Fathers_occupation"] = cat_input("Fathers_occupation", "Pekerjaan Ayah", c2)

    st.subheader("4. Status Keuangan & Beasiswa")
    c1, c2, c3 = st.columns(3)
    user_inputs["Tuition_fees_up_to_date"] = cat_input(
        "Tuition_fees_up_to_date", "Pembayaran Kuliah Lancar", c1
    )
    user_inputs["Debtor"] = cat_input("Debtor", "Memiliki Tunggakan (Debtor)", c2)
    user_inputs["Scholarship_holder"] = cat_input("Scholarship_holder", "Penerima Beasiswa", c3)

    st.subheader("5. Performa Akademik Semester 1")
    c1, c2, c3 = st.columns(3)
    user_inputs["Curricular_units_1st_sem_credited"] = num_input(
        "Curricular_units_1st_sem_credited", "Unit Diakui (Sem 1)", c1
    )
    user_inputs["Curricular_units_1st_sem_enrolled"] = num_input(
        "Curricular_units_1st_sem_enrolled", "Unit Diambil (Sem 1)", c2
    )
    user_inputs["Curricular_units_1st_sem_evaluations"] = num_input(
        "Curricular_units_1st_sem_evaluations", "Jumlah Evaluasi (Sem 1)", c3
    )
    user_inputs["Curricular_units_1st_sem_approved"] = num_input(
        "Curricular_units_1st_sem_approved", "Unit Lulus (Sem 1)", c1
    )
    user_inputs["Curricular_units_1st_sem_grade"] = num_input(
        "Curricular_units_1st_sem_grade", "Rata-rata Nilai Sem 1 (0-20)", c2
    )
    user_inputs["Curricular_units_1st_sem_without_evaluations"] = num_input(
        "Curricular_units_1st_sem_without_evaluations", "Unit Tanpa Evaluasi (Sem 1)", c3
    )

    st.subheader("6. Indikator Ekonomi Makro")
    c1, c2, c3 = st.columns(3)
    user_inputs["Unemployment_rate"] = num_input("Unemployment_rate", "Tingkat Pengangguran (%)", c1)
    user_inputs["Inflation_rate"] = num_input("Inflation_rate", "Tingkat Inflasi (%)", c2)
    user_inputs["GDP"] = num_input("GDP", "GDP", c3)

    submitted = st.form_submit_button("Prediksi Status Mahasiswa", type="primary")

if submitted:
    validation_errors = validate_inputs(user_inputs)
    if validation_errors:
        for err in validation_errors:
            st.error(err)
    else:
        df_input = pd.DataFrame([user_inputs])[features]
        dropout_prob = float(pipeline.predict_proba(df_input)[0, 1])
        graduate_prob = 1.0 - dropout_prob

        st.divider()
        st.subheader("Hasil Prediksi")

        if dropout_prob >= 0.70:
            st.error(
                f"Prediksi: **Dropout (Risiko Tinggi)** — Probabilitas Dropout **{dropout_prob * 100:.1f}%**. Segera prioritaskan bimbingan khusus dan pendampingan finansial/akademik."
            )
        elif dropout_prob >= threshold:
            st.warning(
                f"Prediksi: **Dropout (Risiko Sedang)** — Probabilitas Dropout **{dropout_prob * 100:.1f}%** (di atas ambang keputusan {threshold * 100:.0f}%). Disarankan pemantauan dan konseling akademik."
            )
        else:
            st.success(
                f"Prediksi: **Graduate (Risiko Rendah)** — Berpotensi lulus dengan probabilitas lulus **{graduate_prob * 100:.1f}%**."
            )

        c1, c2 = st.columns(2)
        c1.metric("Probabilitas Dropout", f"{dropout_prob * 100:.1f}%")
        c2.metric("Probabilitas Graduate", f"{graduate_prob * 100:.1f}%")

        prob_df = pd.DataFrame(
            {"Status": ["Dropout", "Graduate"], "Probabilitas": [dropout_prob, graduate_prob]}
        )
        st.bar_chart(prob_df.set_index("Status"))
        st.caption(
            f"Catatan: Model bekerja pada akhir Semester 1 menggunakan ambang keputusan {threshold:.2f} (hasil optimasi 5-fold cross-validation pada data latih) sebagai alat penyaringan awal, bukan keputusan otomatis."
        )
