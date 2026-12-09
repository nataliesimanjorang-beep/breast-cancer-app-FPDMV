import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Kanker Payudara", page_icon="🩺", layout="wide")


@st.cache_resource
def muat_model():
    model = joblib.load("model.joblib")
    with open("metadata.json") as f:
        meta = json.load(f)
    return model, meta


model, meta = muat_model()
FITUR = meta["fitur"]
STAT = meta["statistik_fitur"]
THRESHOLD = meta["threshold"]
SUFFIX = {"mean": "Rata-rata (mean)", "se": "Standard error (se)", "worst": "Terburuk (worst)"}


def rapikan_kolom(df):
    df = df.copy()
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)
    return df


def prediksi(df):
    proba = model.predict_proba(df[FITUR])[:, 1]
    return proba, (proba >= THRESHOLD).astype(int)


def isi_contoh(kelas):
    for c in FITUR:
        st.session_state[c] = STAT[c][f"median_{kelas}"]


for c in FITUR:
    if c not in st.session_state:
        st.session_state[c] = STAT[c]["median"]

st.title("🩺 Prediksi Diagnosis Kanker Payudara")
st.caption(
    f"Model: **{meta['model']}** ({meta['set_fitur']}) · dilatih pada {meta['jumlah_data']['total']} "
    "sampel Breast Cancer Wisconsin (Diagnostic). Aplikasi ini untuk tujuan edukasi dan "
    "**bukan pengganti diagnosis dokter**."
)

tab1, tab2, tab3 = st.tabs(["Prediksi satu pasien", "Prediksi banyak (upload CSV)", "Tentang model"])

with tab1:
    st.write("Masukkan hasil pengukuran inti sel dari citra FNA, atau isi otomatis dengan contoh:")
    b1, b2, _ = st.columns([1, 1, 3])
    b1.button("Isi contoh tipikal Benign", on_click=isi_contoh, args=("benign",))
    b2.button("Isi contoh tipikal Malignant", on_click=isi_contoh, args=("malignant",))

    kolom_ui = st.columns(3)
    for kol, (suf, judul) in zip(kolom_ui, SUFFIX.items()):
        with kol:
            st.subheader(judul)
            for c in [f for f in FITUR if f.endswith("_" + suf)]:
                s = STAT[c]
                st.number_input(
                    c.replace("_" + suf, "").replace("_", " "),
                    min_value=0.0, max_value=float(s["max"] * 2),
                    step=s["step"], format="%.5f" if s["median"] < 1 else "%.3f",
                    key=c, help=f"Rentang data latih: {s['min']:.4g} – {s['max']:.4g}",
                )

    if st.button("🔍 Prediksi", type="primary"):
        data = pd.DataFrame([{c: st.session_state[c] for c in FITUR}])
        proba, label = prediksi(data)
        p = float(proba[0])
        h1, h2 = st.columns(2)
        h1.metric("Probabilitas malignant", f"{p:.1%}")
        h2.metric("Ambang keputusan", f"{THRESHOLD:.1%}")
        st.progress(min(max(p, 0.0), 1.0))
        if label[0] == 1:
            st.error("**Hasil: MALIGNANT (ganas)** — disarankan pemeriksaan lanjutan oleh dokter.")
        else:
            st.success("**Hasil: BENIGN (jinak)**")
        di_luar = [c for c in FITUR if not STAT[c]["min"] <= data[c].iloc[0] <= STAT[c]["max"]]
        if di_luar:
            st.warning("Nilai berikut di luar rentang data latih, sehingga prediksi kurang dapat diandalkan: "
                       + ", ".join(di_luar))

with tab2:
    st.write("Upload file CSV dengan kolom fitur yang sama seperti dataset "
             "(nama boleh memakai spasi, mis. `concave points_mean`). Kolom lain diabaikan.")
    berkas = st.file_uploader("Pilih file CSV", type="csv")
    if berkas is not None:
        df_up = rapikan_kolom(pd.read_csv(berkas))
        hilang = [c for c in FITUR if c not in df_up.columns]
        if hilang:
            st.error("Kolom berikut tidak ditemukan: " + ", ".join(hilang))
        else:
            proba, label = prediksi(df_up)
            hasil = df_up.copy()
            hasil.insert(0, "prob_malignant", proba.round(4))
            hasil.insert(0, "prediksi", np.where(label == 1, "Malignant", "Benign"))
            n_m = int(label.sum())
            st.metric("Jumlah diprediksi malignant", f"{n_m} dari {len(hasil)}")
            st.dataframe(hasil)
            st.download_button("Unduh hasil prediksi (CSV)", hasil.to_csv(index=False).encode("utf-8"),
                               file_name="hasil_prediksi.csv", mime="text/csv")

with tab3:
    st.subheader("Kinerja model pada data uji")
    st.dataframe(pd.DataFrame(meta["metrik_uji"]).T)
    st.markdown(
        f"- Ambang keputusan **{THRESHOLD:.3f}** dipilih agar recall (sensitivitas) cross-validation "
        f"≥ {meta['target_recall']:.0%}: model lebih memilih alarm palsu daripada melewatkan kasus ganas.\n"
        f"- Data: {meta['jumlah_data']['latih']} sampel latih, {meta['jumlah_data']['uji']} sampel uji.\n"
        f"- Jumlah fitur input: {len(FITUR)}."
    )
    st.subheader("Fitur yang digunakan")
    st.dataframe(pd.DataFrame(STAT).T[["min", "median", "max", "median_benign", "median_malignant"]])
