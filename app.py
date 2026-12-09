"""Dashboard Final Project DMV - Klasifikasi Kanker Payudara (Breast Cancer Wisconsin Diagnostic)."""
import json
import random

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(page_title="Breast Cancer Dashboard", page_icon="🎗️", layout="wide")

# ============================================================== gaya
PINK, PINK_TUA, PINK_MUDA = "#d6336c", "#a61e4d", "#fff0f6"
BENIGN, MALIG = "#257de0", "#f47230"
WARNA_DIAG = {"Benign": BENIGN, "Malignant": MALIG}
WARNA_MODEL = {"Logistic Regression": "#257de0", "SVM": "#f47230", "Random Forest": "#00a383"}
WARNA_STAT = {"mean": "#257de0", "se": "#9aa5b1", "worst": "#d6336c"}
URUT_MODEL = ["Logistic Regression", "SVM", "Random Forest"]
URUT_SET = ["Semua fitur (30)", "Seleksi korelasi (21)", "PCA (10 PC)"]

st.markdown("""
<style>
.block-container {padding-top: 2rem;}
.hero {background: linear-gradient(120deg, #a61e4d 0%, #d6336c 55%, #f783ac 100%);
       padding: 1.6rem 2rem; border-radius: 18px; color: white; margin-bottom: 1.2rem;}
.hero h1 {color: white; margin: 0 0 .3rem 0; font-size: 2.1rem;}
.hero p {color: #fff0f6; margin: 0; font-size: 1.02rem;}
.kartu {background: #1f1f2e; color: white; border-radius: 16px; padding: 1.1rem 1rem;
        text-align: center; height: 100%;}
.kartu .lbl {color: #c9c9d6; font-size: .85rem; margin-bottom: .2rem;}
.kartu .val {font-size: 1.7rem; font-weight: 700; line-height: 1.2;}
.kartu .sub {color: #f783ac; font-size: .85rem; margin-top: .3rem;}
.kartu-terang {background: white; border: 1px solid #f1d4e0; border-left: 6px solid #d6336c;
        border-radius: 14px; padding: .9rem 1.1rem; height: 100%;}
.kartu-terang .lbl {color: #868e96; font-size: .82rem;}
.kartu-terang .val {font-size: 1.15rem; font-weight: 650; color: #212529;}
.info-pink {background: #fff0f6; border-left: 6px solid #d6336c; border-radius: 10px;
        padding: .9rem 1.1rem; margin: .5rem 0 1rem 0; color: #343a40;}
.info-biru {background: #e7f1fc; border-left: 6px solid #257de0; border-radius: 10px;
        padding: .9rem 1.1rem; margin: .5rem 0 1rem 0; color: #1c3d5a;}
.berita {border-radius: 16px; overflow: hidden; border: 1px solid #eee; margin-bottom: .4rem; background: white;}
.berita .atas {padding: 1.2rem 1.2rem .9rem 1.2rem; color: white; min-height: 120px;}
.berita .atas .ikon {font-size: 2rem;}
.berita .atas .judul {font-weight: 700; font-size: 1.05rem; line-height: 1.35; margin-top: .3rem;}
.berita .bawah {padding: .8rem 1.2rem 1rem 1.2rem; color: #495057; font-size: .92rem;}
.berita .meta {color: #868e96; font-size: .8rem; margin-bottom: .35rem;}
.fakta {background: linear-gradient(120deg, #fff0f6, #e7f1fc); border-radius: 14px;
        padding: 1.2rem 1.4rem; font-size: 1.08rem; color: #343a40; border: 1px dashed #d6336c;}
.badge {display:inline-block; padding: .15rem .6rem; border-radius: 999px; font-size: .78rem;
        background: #fff0f6; color: #a61e4d; border: 1px solid #f1d4e0; margin-right: .3rem;}
</style>
""", unsafe_allow_html=True)


def hero(judul, teks):
    st.markdown(f'<div class="hero"><h1>{judul}</h1><p>{teks}</p></div>', unsafe_allow_html=True)


def kartu(kolom, label, nilai, sub=""):
    kolom.markdown(f'<div class="kartu"><div class="lbl">{label}</div><div class="val">{nilai}</div>'
                   f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def kartu_terang(kolom, label, nilai):
    kolom.markdown(f'<div class="kartu-terang"><div class="lbl">{label}</div><div class="val">{nilai}</div></div>',
                   unsafe_allow_html=True)


def kotak(teks, gaya="info-pink"):
    st.markdown(f'<div class="{gaya}">{teks}</div>', unsafe_allow_html=True)


def rapikan(fig, tinggi=420):
    fig.update_layout(height=tinggi, margin=dict(l=10, r=10, t=50, b=10), template="plotly_white",
                      font=dict(size=13), legend_title_text="", hoverlabel=dict(bgcolor="white"))
    return fig


def nama_fitur(f):
    for suf in ("_mean", "_se", "_worst"):
        if f.endswith(suf):
            return f"{f[: -len(suf)].replace('_', ' ').capitalize()} ({suf[1:]})"
    return f


# ============================================================== data
@st.cache_data
def muat_data():
    df = pd.read_csv("data/breast_cancer_clean.csv")
    df.insert(1, "Diagnosis", df["diagnosis"].map({0: "Benign", 1: "Malignant"}))
    with open("data/hasil_analisis.json", encoding="utf-8") as f:
        hasil = json.load(f)
    wpbc = pd.read_csv("data/wpbc_eksternal.csv")
    with open("data/breast_cancer_clean.xlsx", "rb") as f:
        excel = f.read()
    return df, hasil, wpbc, excel


@st.cache_resource
def muat_model():
    model = joblib.load("model.joblib")
    banding = joblib.load("model_banding.joblib")
    with open("metadata.json", encoding="utf-8") as f:
        meta = json.load(f)
    return model, banding, meta


df, H, WPBC, EXCEL = muat_data()
MODEL, BANDING, META = muat_model()
FITUR = META["fitur"]
STAT = META["statistik_fitur"]
THRESHOLD = META["threshold"]
UJI_BEDA = pd.DataFrame(H["uji_beda"]).set_index("fitur")
CV = pd.DataFrame(H["cv"])
UJI = pd.DataFrame(H["uji"])
N_B, N_M = int((df["diagnosis"] == 0).sum()), int((df["diagnosis"] == 1).sum())


def mcc(cm):
    (tn, fp), (fn, tp) = cm
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / den if den else 0.0


# ============================================================== sidebar
with st.sidebar:
    st.markdown("## 🎗️ Menu Dashboard")
    halaman = st.radio("Pilih Halaman:", ["📘 Informasi Dataset", "📊 Hasil Analisis", "🩺 Prediksi Diagnosis",
                                          "📚 Penelitian Serupa", "📰 Berita & Edukasi"])
    st.divider()
    st.markdown("**Final Project Data Mining & Visualisasi**")
    st.caption("Departemen Statistika, Institut Teknologi Sepuluh Nopember")
    st.markdown("👩‍💻 Salwa Arifah  \n👩‍💻 Agnita Safitri  \n👩‍💻 Natalie Syalomita Br Manjorang")
    st.divider()
    st.caption("⚠️ Dashboard ini untuk tujuan edukasi dan bukan pengganti diagnosis dokter.")


# ================================================================================================
# 1. INFORMASI DATASET
# ================================================================================================
def halaman_dataset():
    hero("📘 Informasi Dataset",
         "Breast Cancer Wisconsin (Diagnostic): 30 karakteristik inti sel dari citra digital "
         "<i>fine needle aspirate</i> (FNA) massa payudara, berlabel <b>Benign</b> (jinak) atau <b>Malignant</b> (ganas).")
    st.write(
        "Dataset ini disusun oleh Dr. William H. Wolberg, W. Nick Street, dan Olvi L. Mangasarian dari "
        "University of Wisconsin. Setiap sampel merupakan hasil biopsi jarum halus (FNA) yang citranya didigitalkan, "
        "lalu batas inti selnya diukur. Untuk setiap citra dihitung **10 karakteristik inti sel** (radius, tekstur, "
        "perimeter, luas, kehalusan, kekompakan, kecekungan, titik cekung, simetri, dan dimensi fraktal), masing-masing "
        "dalam **3 statistik**: rata-rata (*mean*), *standard error* (*se*), dan nilai terburuk (*worst*), sehingga "
        "terdapat 30 fitur numerik."
    )
    b1, b2, b3, b4 = st.columns(4)
    b1.download_button("📥 Download CSV (bersih)", df.drop(columns="Diagnosis").to_csv(index=False).encode("utf-8"),
                       file_name="breast_cancer_clean.csv", mime="text/csv")
    b2.download_button("📗 Download Excel (bersih)", EXCEL, file_name="breast_cancer_clean.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    b3.link_button("🌐 Lihat di Kaggle", "https://www.kaggle.com/datasets/yasserh/breast-cancer-dataset")
    b4.link_button("🏛️ Lihat di UCI Repository",
                   "https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic")

    st.write("")
    k = st.columns(5)
    kartu(k[0], "Data mentah", f"{H['n_raw']}", "baris × 32 kolom")
    kartu(k[1], "Data bersih", f"{len(df)}", "baris × 31 kolom")
    kartu(k[2], "Fitur numerik", "30", "10 ciri × 3 statistik")
    kartu(k[3], "Benign", f"{N_B}", f"{N_B / len(df):.1%} dari data")
    kartu(k[4], "Malignant", f"{N_M}", f"{N_M / len(df):.1%} dari data")

    # ---------------- preprocessing
    st.subheader("🧹 Tahapan Preprocessing")
    pre = pd.DataFrame(H["preprocessing"])
    c1, c2 = st.columns([3, 2])
    with c1:
        st.dataframe(pre, hide_index=True, height=360)
    with c2:
        fig = go.Figure(go.Scatter(x=pre["No"], y=pre["Baris sesudah"], mode="lines+markers+text",
                                   text=pre["Baris sesudah"], textposition="top center",
                                   line=dict(color=PINK, width=2), marker=dict(size=9),
                                   hovertext=pre["Langkah"], hovertemplate="%{hovertext}<br>%{y} baris<extra></extra>"))
        fig.update_xaxes(title="Langkah ke-", dtick=1)
        fig.update_yaxes(title="Jumlah baris", range=[560, 572])
        st.plotly_chart(rapikan(fig, 360).update_layout(title="Jumlah baris di setiap langkah"))
    kotak(f"<b>Catatan:</b> 2 baris dihapus karena nilai <i>worst</i> sama persis dengan <i>mean</i> untuk seluruh "
          f"fitur (tidak logis). Sebanyak <b>{H['outlier_rows']} baris</b> memiliki outlier, tetapi <b>tidak dihapus</b> "
          f"karena {H['outlier_malignant_share']:.1%} di antaranya adalah kasus malignant, sehingga outlier justru "
          f"membawa informasi diagnostik.")

    # ---------------- tabel data
    st.subheader("📄 Tabel Data")
    pilih_kelas = st.multiselect("Tampilkan diagnosis:", ["Benign", "Malignant"], default=["Benign", "Malignant"])
    st.dataframe(df[df["Diagnosis"].isin(pilih_kelas)], height=320)

    # ---------------- eksplorasi per fitur
    st.subheader("🔎 Eksplorasi per Fitur")
    opsi = ["diagnosis"] + FITUR
    fitur = st.selectbox("Pilih fitur untuk dianalisis:", opsi, format_func=lambda f: "diagnosis (target)" if f == "diagnosis" else f)
    m1, m2, m3 = st.columns(3)
    m1.metric("Jumlah Baris", len(df))
    m2.metric("Jumlah Kolom", df.shape[1] - 1)
    m3.metric("Fitur Dipilih", fitur)

    if fitur == "diagnosis":
        kotak("📝 <b>Diagnosis:</b> hasil pemeriksaan histopatologi yang menyatakan apakah massa payudara bersifat "
              "jinak atau ganas. Kolom ini menjadi <b>target</b> klasifikasi.")
        st.dataframe(pd.DataFrame({"Kode": [0, 1], "Label": ["Benign", "Malignant"], "Arti": ["Jinak", "Ganas"],
                                   "Jumlah": [N_B, N_M]}), hide_index=True)
        c1, c2 = st.columns(2)
        hit = df["Diagnosis"].value_counts().reindex(["Benign", "Malignant"]).reset_index()
        hit.columns = ["Diagnosis", "Jumlah"]
        fig = px.bar(hit, x="Diagnosis", y="Jumlah", color="Diagnosis", color_discrete_map=WARNA_DIAG, text="Jumlah")
        c1.plotly_chart(rapikan(fig).update_layout(title="Distribusi Nilai: diagnosis", showlegend=False))
        fig = px.pie(hit, names="Diagnosis", values="Jumlah", hole=0.5, color="Diagnosis", color_discrete_map=WARNA_DIAG)
        fig.update_traces(textinfo="percent+label")
        c2.plotly_chart(rapikan(fig).update_layout(title="Proporsi kelas"))
        kotak("Kelas tidak seimbang ringan (sekitar 63% : 37%). Karena itu data dibagi secara <i>stratified</i> dan model "
              "dievaluasi dengan <i>recall</i>, F2, dan MCC, bukan hanya akurasi.", "info-biru")
    else:
        ciri = fitur.rsplit("_", 1)[0]
        suf = fitur.rsplit("_", 1)[1]
        r = UJI_BEDA.loc[fitur]
        kotak(f"📝 <b>{nama_fitur(fitur)}</b>: {H['arti_ciri'].get(ciri, '')}. Statistik <b>{suf}</b> = "
              f"{H['arti_suffix'][suf]}.")
        a, b, c, d = st.columns(4)
        kartu_terang(a, "Median Benign", f"{STAT[fitur]['median_benign']:.4g}")
        kartu_terang(b, "Median Malignant", f"{STAT[fitur]['median_malignant']:.4g}")
        kartu_terang(c, "AUC univariat", f"{r['AUC_univariat']:.3f}")
        kartu_terang(d, "p-value Mann–Whitney", f"{r['p_value']:.2e}" + (" ✅" if r["signifikan"] == "ya" else " ❌"))
        st.write("")
        t1, t2, t3 = st.tabs(["📊 Histogram", "📦 Box & Violin", "📋 Statistik deskriptif"])
        with t1:
            fig = px.histogram(df, x=fitur, color="Diagnosis", barmode="overlay", opacity=0.65, nbins=35,
                               color_discrete_map=WARNA_DIAG, category_orders={"Diagnosis": ["Benign", "Malignant"]})
            st.plotly_chart(rapikan(fig).update_layout(title=f"Distribusi {fitur} berdasarkan diagnosis",
                                                       yaxis_title="Jumlah sampel"))
        with t2:
            fig = px.violin(df, x="Diagnosis", y=fitur, color="Diagnosis", box=True, points="outliers",
                            color_discrete_map=WARNA_DIAG, category_orders={"Diagnosis": ["Benign", "Malignant"]})
            st.plotly_chart(rapikan(fig).update_layout(title=f"Hubungan {fitur} dengan diagnosis", showlegend=False))
        with t3:
            st.dataframe(df.groupby("Diagnosis")[fitur].describe().round(4))
        auc = r["AUC_univariat"]
        kekuatan = "sangat kuat" if auc >= 0.9 else "kuat" if auc >= 0.8 else "sedang" if auc >= 0.7 else "lemah"
        kotak(f"💡 Daya pembeda <b>{fitur}</b> tergolong <b>{kekuatan}</b> (AUC {auc:.3f}). Rata-rata pada kelas malignant "
              f"{r['rasio_mean_M/B']:.2f} kali rata-rata kelas benign.", "info-biru")

    # ---------------- hubungan dua fitur
    st.subheader("🧭 Hubungan Dua Fitur")
    c1, c2 = st.columns(2)
    fx = c1.selectbox("Sumbu X", FITUR, index=FITUR.index("perimeter_worst"))
    fy = c2.selectbox("Sumbu Y", FITUR, index=FITUR.index("concave_points_worst"))
    fig = px.scatter(df, x=fx, y=fy, color="Diagnosis", color_discrete_map=WARNA_DIAG, opacity=0.75,
                     marginal_x="box", marginal_y="box", category_orders={"Diagnosis": ["Benign", "Malignant"]})
    st.plotly_chart(rapikan(fig, 520).update_layout(title=f"{fx} vs {fy}  (r = {df[fx].corr(df[fy]):.3f})"))

    with st.expander("📖 Kamus data (31 kolom)"):
        st.dataframe(pd.DataFrame(H["kamus"]), hide_index=True)


# ================================================================================================
# 2. HASIL ANALISIS
# ================================================================================================
def halaman_analisis():
    hero("📊 Hasil Analisis & Evaluasi Model",
         "Tiga algoritma (Logistic Regression, SVM-RBF, Random Forest) × tiga set fitur (semua fitur, seleksi korelasi, PCA) "
         "dibandingkan dengan 5-fold stratified cross-validation berorientasi <b>recall</b> (metrik F2).")
    if "reveal" not in st.session_state:
        st.session_state.reveal = False
    if st.button("🏆 Reveal Best Model", type="primary"):
        st.session_state.reveal = True
        st.balloons()
    if st.session_state.reveal:
        u = UJI[(UJI.model == "Logistic Regression") & (UJI.set_fitur == "Semua fitur (30)")].iloc[0]
        k = st.columns(4)
        kartu(k[0], "Model terbaik", "Logistic Regression", "semua 30 fitur · C = 1")
        kartu(k[1], "Recall data uji", f"{u['recall (sensitivitas)']:.2%}", "40 dari 42 kasus ganas terdeteksi")
        kartu(k[2], "Precision & specificity", "100%", "tanpa alarm palsu")
        kartu(k[3], "Validasi eksternal", "28 / 28", "kasus ganas WPBC terdeteksi")
        kotak("🥇 <b>Mengapa Logistic Regression?</b> Pada cross-validation, LR (F2 = 0.965) dan SVM (F2 = 0.963) berselisih "
              "kurang dari toleransi 0.005 sehingga dianggap setara. Dengan prinsip <b>parsimoni</b>, dipilih model yang "
              "paling sederhana dan paling mudah diinterpretasi, yaitu Logistic Regression.")

    tabs = st.tabs(["🔬 Eksplorasi", "🧩 Seleksi & Ekstraksi Fitur", "⚙️ Pemodelan (CV)", "🎯 Evaluasi Data Uji",
                    "🎚️ Simulasi Threshold", "🌍 Validasi Eksternal"])

    # ---------------- eksplorasi
    with tabs[0]:
        n_sig = int((UJI_BEDA["signifikan"] == "ya").sum())
        k = st.columns(3)
        kartu(k[0], "Fitur signifikan", f"{n_sig} / 30", "uji Mann–Whitney + Bonferroni")
        kartu(k[1], "Pembeda terkuat", "perimeter_worst", f"AUC univariat {UJI_BEDA['AUC_univariat'].max():.3f}")
        kartu(k[2], "Baris dengan outlier", f"{H['outlier_rows']}", f"{H['outlier_malignant_share']:.1%} malignant → dipertahankan")
        st.write("")
        a = UJI_BEDA.reset_index().sort_values("AUC_univariat")
        a["statistik"] = a["fitur"].str.rsplit("_", n=1).str[1]
        fig = px.bar(a, x="AUC_univariat", y="fitur", color="statistik", orientation="h", color_discrete_map=WARNA_STAT,
                     category_orders={"statistik": ["mean", "se", "worst"]}, hover_data={"p_value": ":.2e"})
        fig.add_vline(x=0.5, line_dash="dash", line_color="#adb5bd", annotation_text="0.5 = tidak membedakan")
        st.plotly_chart(rapikan(fig, 720).update_layout(title="AUC univariat 30 fitur (malignant vs benign)",
                                                        xaxis_range=[0.4, 1.0], yaxis_title=""))
        kotak("💡 Fitur ukuran dan kecekungan inti sel, terutama nilai <b>worst</b>-nya, paling kuat membedakan tumor "
              "ganas. Fitur <i>se</i> dari tekstur, kehalusan, simetri, dan dimensi fraktal hampir tidak membedakan.",
              "info-biru")
        kor = H["korelasi"]
        fig = px.imshow(np.array(kor["nilai"]), x=kor["fitur"], y=kor["fitur"], color_continuous_scale="RdBu_r",
                        zmin=-1, zmax=1, aspect="auto")
        st.plotly_chart(rapikan(fig, 720).update_layout(title="Matriks korelasi Pearson antarfitur"))
        with st.expander("📋 Tabel uji beda Mann–Whitney"):
            st.dataframe(UJI_BEDA.round(4))

    # ---------------- seleksi & ekstraksi
    with tabs[1]:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Seleksi fitur: filter korelasi |r| > 0.9")
            kotak(f"Dari setiap pasangan fitur dengan korelasi > 0.9 (dihitung pada data latih saja), dibuang fitur yang "
                  f"korelasinya dengan target lebih rendah. Hasilnya <b>{len(H['fitur_terpilih'])} fitur</b> dipertahankan "
                  f"dan <b>{len(H['dibuang'])} fitur</b> dibuang.", "info-biru")
            dib = pd.DataFrame(H["dibuang"])
            st.dataframe(dib, hide_index=True)
            kt = pd.DataFrame({"fitur": list(H["kor_target"]), "r_target": list(H["kor_target"].values())})
            kt["status"] = np.where(kt["fitur"].isin(H["fitur_terpilih"]), "Dipertahankan", "Dibuang")
            kt = kt.sort_values("r_target")
            fig = px.bar(kt, x="r_target", y="fitur", color="status", orientation="h",
                         color_discrete_map={"Dipertahankan": PINK, "Dibuang": "#ced4da"})
            st.plotly_chart(rapikan(fig, 700).update_layout(title="|Korelasi| setiap fitur dengan diagnosis",
                                                            xaxis_title="|r| dengan target", yaxis_title=""))
        with c2:
            st.markdown("#### Ekstraksi fitur: PCA 95% variansi")
            ev = np.array(H["pca_ev"])
            kum = np.cumsum(ev)
            nk = H["n_komponen"]
            kotak(f"PCA pada data latih yang telah distandardisasi membutuhkan <b>{nk} komponen</b> untuk menjelaskan "
                  f"{kum[nk - 1]:.1%} variansi, sehingga 30 fitur diringkas menjadi {nk} komponen.", "info-biru")
            pcs = np.arange(1, len(ev) + 1)
            fig = go.Figure()
            fig.add_bar(x=pcs, y=ev, name="per komponen", marker_color=["#d6336c" if i <= nk else "#ced4da" for i in pcs])
            fig.add_scatter(x=pcs, y=kum, name="kumulatif", mode="lines+markers", line=dict(color="#257de0"))
            fig.add_hline(y=0.95, line_dash="dash", line_color="#868e96", annotation_text="95%")
            st.plotly_chart(rapikan(fig).update_layout(title="Scree plot", xaxis_title="Komponen utama ke-",
                                                       yaxis_title="Proporsi variansi"))
            p = pd.DataFrame(H["pca_proj"])
            fig = px.scatter(p, x="pc1", y="pc2", color="label", color_discrete_map=WARNA_DIAG, opacity=0.75,
                             category_orders={"label": ["Benign", "Malignant"]})
            st.plotly_chart(rapikan(fig).update_layout(title="Proyeksi data latih pada PC1 dan PC2",
                                                       xaxis_title=f"PC1 ({ev[0]:.1%})", yaxis_title=f"PC2 ({ev[1]:.1%})"))

    # ---------------- pemodelan cv
    with tabs[2]:
        metrik = st.selectbox("Metrik cross-validation:", ["cv_f2", "cv_recall", "cv_precision", "cv_accuracy", "cv_f1", "cv_roc_auc"],
                              format_func=lambda m: m.replace("cv_", "").upper())
        cv = CV.copy()
        fig = px.bar(cv, x="set_fitur", y=metrik, color="model", barmode="group", error_y=metrik + "_sd",
                     color_discrete_map=WARNA_MODEL, category_orders={"model": URUT_MODEL, "set_fitur": URUT_SET},
                     text=cv[metrik].round(3))
        lo = max(0.0, cv[metrik].min() - 0.06)
        st.plotly_chart(rapikan(fig, 460).update_layout(title=f"{metrik.replace('cv_', '').upper()} 5-fold CV (± SD)",
                                                        yaxis_range=[lo, 1.0], xaxis_title="", yaxis_title=""))
        c1, c2 = st.columns([1, 1])
        piv = cv.pivot(index="model", columns="set_fitur", values=metrik).reindex(index=URUT_MODEL, columns=URUT_SET)
        fig = px.imshow(piv.values, x=URUT_SET, y=URUT_MODEL, text_auto=".3f", color_continuous_scale="RdPu", aspect="auto")
        c1.plotly_chart(rapikan(fig, 340).update_layout(title="Peta panas model × set fitur", coloraxis_showscale=False))
        f2max = cv["cv_f2"].max()
        kand = cv[cv["cv_f2"] >= f2max - H["final"]["toleransi"]][["model", "set_fitur", "cv_f2"]]
        with c2:
            st.markdown("**Kandidat setara (F2 ≥ maksimum − 0.005)**")
            st.dataframe(kand.round(4), hide_index=True)
            kotak("Aturan pemilihan: di antara kandidat setara, pilih yang paling sederhana "
                  "(LR → SVM → RF, lalu set fitur paling sederhana). Terpilih: <b>Logistic Regression + semua fitur</b>.")
        with st.expander("📋 Tabel lengkap hasil cross-validation dan hyperparameter terbaik"):
            t = cv.copy()
            t["param_terbaik"] = t["param_terbaik"].astype(str)
            st.dataframe(t.round(4), hide_index=True)

    # ---------------- evaluasi data uji
    with tabs[3]:
        set_pilih = st.radio("Set fitur:", URUT_SET, horizontal=True)
        u = UJI[UJI.set_fitur == set_pilih].set_index("model").reindex(URUT_MODEL)
        st.markdown("#### 🏆 Ringkasan performa model")
        k = st.columns(3)
        for kol, m in zip(k, URUT_MODEL):
            cm = H["cm"][f"{m}|{set_pilih}"]
            kartu(kol, m, f"Recall {u.loc[m, 'recall (sensitivitas)']:.2%}",
                  f"Akurasi {u.loc[m, 'accuracy']:.2%} · MCC {mcc(cm):.3f} · AUC {u.loc[m, 'roc_auc']:.3f}")
        st.write("")
        tabel = u[["accuracy", "precision", "recall (sensitivitas)", "specificity", "f1", "f2", "roc_auc",
                   "FN (ganas terlewat)", "FP (alarm palsu)"]].copy()
        tabel.insert(7, "MCC", [mcc(H["cm"][f"{m}|{set_pilih}"]) for m in URUT_MODEL])
        st.dataframe(tabel.round(4))

        c1, c2 = st.columns(2)
        kat = ["accuracy", "precision", "recall (sensitivitas)", "specificity", "f2", "roc_auc"]
        fig = go.Figure()
        for m in URUT_MODEL:
            v = [u.loc[m, x] for x in kat]
            fig.add_scatterpolar(r=v + [v[0]], theta=[x.split(" ")[0] for x in kat] + ["accuracy"], name=m,
                                 line=dict(color=WARNA_MODEL[m], width=2), fill="toself", opacity=0.35)
        lo = float(np.floor((u[kat].min().min() - 0.01) * 50) / 50)
        fig.update_layout(polar=dict(radialaxis=dict(range=[lo, 1.0])))
        c1.plotly_chart(rapikan(fig, 430).update_layout(title="Radar metrik data uji"))
        fig = go.Figure()
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#ced4da"), showlegend=False)
        for m in URUT_MODEL:
            r = H["roc"][f"{m}|{set_pilih}"]
            fig.add_scatter(x=r["fpr"], y=r["tpr"], mode="lines", name=f"{m} (AUC {r['auc']:.3f})",
                            line=dict(color=WARNA_MODEL[m], width=2.5))
        c2.plotly_chart(rapikan(fig, 430).update_layout(title="Kurva ROC", xaxis_title="False positive rate",
                                                        yaxis_title="True positive rate (recall)"))

        st.markdown("#### 🔍 Confusion Matrix")
        fig = make_subplots(rows=1, cols=3, subplot_titles=URUT_MODEL, horizontal_spacing=0.08)
        for i, m in enumerate(URUT_MODEL, start=1):
            cm = np.array(H["cm"][f"{m}|{set_pilih}"])
            fig.add_trace(go.Heatmap(z=cm, x=["Benign", "Malignant"], y=["Benign", "Malignant"], text=cm,
                                     texttemplate="%{text}", textfont=dict(size=20), colorscale="RdPu",
                                     showscale=False, zmin=0, zmax=72), row=1, col=i)
            fig.update_xaxes(title_text="Prediksi", row=1, col=i)
            fig.update_yaxes(autorange="reversed", row=1, col=i)
        fig.update_yaxes(title_text="Aktual", row=1, col=1)
        st.plotly_chart(rapikan(fig, 360))

        st.markdown("#### 🌿 Fitur Paling Berpengaruh (model semua fitur)")
        c1, c2 = st.columns(2)
        ko = pd.Series(H["koef"]).rename("koef").reset_index().rename(columns={"index": "fitur"})
        ko["arah"] = np.where(ko["koef"] > 0, "↑ meningkatkan risiko malignant", "↓ menurunkan risiko malignant")
        ko = ko.reindex(ko["koef"].abs().sort_values().index).tail(15)
        fig = px.bar(ko, x="koef", y="fitur", color="arah", orientation="h",
                     color_discrete_map={"↑ meningkatkan risiko malignant": MALIG, "↓ menurunkan risiko malignant": BENIGN})
        c1.plotly_chart(rapikan(fig, 480).update_layout(title="Koefisien Logistic Regression (fitur terstandardisasi)",
                                                        yaxis_title="", legend=dict(orientation="h", y=-0.15)))
        ri = pd.Series(H["rf_importance"]).sort_values().tail(15).reset_index()
        ri.columns = ["fitur", "importance"]
        fig = px.bar(ri, x="importance", y="fitur", orientation="h", color_discrete_sequence=[WARNA_MODEL["Random Forest"]])
        c2.plotly_chart(rapikan(fig, 480).update_layout(title="Feature importance Random Forest", yaxis_title=""))

        st.markdown("#### 🧐 Analisis Kesalahan (Logistic Regression final)")
        sal = pd.DataFrame(H["salah"]).set_index("id_baris")
        pem = pd.DataFrame(H["pembanding_salah"]).set_index("index")
        st.dataframe(pd.concat([sal, pem]).round(4))
        kotak("Dua kasus ganas yang terlewat memiliki nilai fitur yang <b>lebih dekat ke median benign</b> "
              "(probabilitas 0.076 dan 0.0004). Morfologi selnya memang menyerupai tumor jinak, sehingga kesalahan ini tidak "
              "dapat diperbaiki hanya dengan menurunkan threshold tanpa menambah banyak alarm palsu.", "info-biru")

    # ---------------- simulasi threshold
    with tabs[4]:
        st.markdown("Geser threshold untuk melihat pengaruhnya terhadap hasil model final (Logistic Regression) pada **114 data uji**.")
        p = np.array(H["proba_test"])
        y = np.array(H["y_test"])
        t = st.slider("Threshold probabilitas malignant", 0.01, 0.99, float(round(THRESHOLD, 2)), 0.01)
        pred = (p >= t).astype(int)
        tp, fn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 0) & (y == 1)).sum())
        fp, tn = int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 0)).sum())
        k = st.columns(4)
        kartu(k[0], "Recall", f"{tp / (tp + fn):.2%}", f"{tp} dari {tp + fn} ganas terdeteksi")
        kartu(k[1], "Precision", f"{tp / (tp + fp):.2%}" if tp + fp else "-", f"{fp} alarm palsu")
        kartu(k[2], "Specificity", f"{tn / (tn + fp):.2%}", f"{tn} jinak benar")
        kartu(k[3], "Akurasi", f"{(tp + tn) / len(y):.2%}", f"{fn} ganas terlewat")
        st.write("")
        c1, c2 = st.columns([3, 2])
        tc = H["thr_curve"]
        fig = go.Figure()
        fig.add_scatter(x=tc["thr"], y=tc["prec"], name="Precision", line=dict(color=BENIGN, width=2.5))
        fig.add_scatter(x=tc["thr"], y=tc["rec"], name="Recall", line=dict(color=MALIG, width=2.5))
        fig.add_vline(x=THRESHOLD, line_dash="dash", line_color=PINK, annotation_text=f"terpilih {THRESHOLD:.3f}")
        fig.add_vline(x=t, line_color="#212529", annotation_text="posisi slider", annotation_position="bottom right")
        c1.plotly_chart(rapikan(fig).update_layout(title="Precision & recall vs threshold (out-of-fold, data latih)",
                                                   xaxis_title="Threshold", yaxis_title="Nilai metrik"))
        cm = np.array([[tn, fp], [fn, tp]])
        fig = go.Figure(go.Heatmap(z=cm, x=["Benign", "Malignant"], y=["Benign", "Malignant"], text=cm,
                                   texttemplate="%{text}", textfont=dict(size=22), colorscale="RdPu", showscale=False))
        fig.update_yaxes(autorange="reversed", title="Aktual")
        fig.update_xaxes(title="Prediksi")
        c2.plotly_chart(rapikan(fig).update_layout(title=f"Confusion matrix pada threshold {t:.2f}"))
        kotak(f"Threshold <b>{THRESHOLD:.3f}</b> dipilih sebagai threshold tertinggi yang menghasilkan recall cross-validation "
              f"≥ 98%. Pada data uji hasilnya sama dengan threshold 0.5 karena dua kasus yang terlewat memiliki probabilitas "
              f"sangat rendah (0.076 dan 0.0004).", "info-biru")

    # ---------------- validasi eksternal
    with tabs[5]:
        w = WPBC.copy()
        k = st.columns(4)
        kartu(k[0], "Kasus eksternal", f"{len(w)}", "Wisconsin Prognostic (WPBC)")
        kartu(k[1], "Terdeteksi malignant", f"{int((w['prediksi'] == 'Malignant').sum())} / {len(w)}", "recall 100%")
        kartu(k[2], "IK 95% recall (Wilson)", "87.9% – 100%", "")
        kartu(k[3], "Probabilitas terendah", f"{w['prob_malignant'].min():.2f}", "di atas threshold 0.352")
        st.write("")
        c1, c2 = st.columns(2)
        ws = w.sort_values("prob_malignant").reset_index(drop=True)
        ws["pasien"] = "ID " + ws["id"].astype(str)
        fig = px.bar(ws, x="prob_malignant", y="pasien", orientation="h", color_discrete_sequence=[MALIG],
                     hover_data=["tumor_size", "outcome"])
        fig.add_vline(x=THRESHOLD, line_dash="dash", line_color=PINK, annotation_text="threshold")
        c1.plotly_chart(rapikan(fig, 620).update_layout(title="Probabilitas malignant 28 kasus eksternal",
                                                        xaxis_range=[0, 1.02], yaxis_title=""))
        fig = px.scatter(w, x="tumor_size", y="prob_malignant", color="outcome", size_max=14,
                         color_discrete_sequence=[PINK, BENIGN], hover_data=["id"])
        fig.add_hline(y=THRESHOLD, line_dash="dash", line_color="#868e96", annotation_text="threshold")
        c2.plotly_chart(rapikan(fig, 620).update_layout(title="Ukuran tumor vs probabilitas",
                                                        xaxis_title="Diameter tumor (cm)", yaxis_title="Probabilitas malignant"))
        kotak("Data WPBC berisi pasien kanker invasif dengan 30 fitur inti sel yang sama. Pasien yang juga ada di data "
              "diagnostik telah dihapus, sehingga 28 kasus ini benar-benar belum pernah dilihat model. Probabilitas terendah "
              "dimiliki salah satu tumor terkecil, sejalan dengan analisis kesalahan.", "info-biru")
        with st.expander("📋 Tabel hasil prediksi data eksternal"):
            st.dataframe(w[["id", "prob_malignant", "prediksi", "outcome", "time", "tumor_size", "lymph_node_status"]],
                         hide_index=True)

    st.markdown("### 📝 Insight Utama")
    kotak("1️⃣ Ukuran dan kecekungan inti sel (terutama nilai <i>worst</i>) adalah pembeda terkuat; 26 dari 30 fitur berbeda "
          "signifikan.<br>2️⃣ LR dan SVM setara dan mengungguli RF; PCA mampu meringkas 30 fitur menjadi 10 komponen tanpa "
          "penurunan kinerja.<br>3️⃣ Model sederhana yang mudah diinterpretasi (Logistic Regression) sudah cukup: recall 95.24% "
          "tanpa alarm palsu pada data uji, serta 28/28 kasus eksternal terdeteksi.")


# ================================================================================================
# 3. PREDIKSI
# ================================================================================================
SUFFIX = {"mean": "Rata-rata (mean)", "se": "Standard error (se)", "worst": "Terburuk (worst)"}


def rapikan_kolom(d):
    d = d.copy()
    d.columns = d.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)
    return d


def isi_contoh(kelas):
    for c in FITUR:
        st.session_state[c] = STAT[c][f"median_{kelas}"]


def gauge(p):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100, number=dict(suffix="%", font=dict(size=40)),
        gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=MALIG if p >= THRESHOLD else BENIGN, thickness=0.3),
                   steps=[dict(range=[0, THRESHOLD * 100], color="#e7f1fc"), dict(range=[THRESHOLD * 100, 100], color="#fde8dd")],
                   threshold=dict(line=dict(color=PINK, width=4), thickness=0.85, value=THRESHOLD * 100))))
    return rapikan(fig, 280).update_layout(title="Probabilitas malignant", margin=dict(t=60, b=0))


def halaman_prediksi():
    hero("🩺 Prediksi Diagnosis Kanker Payudara",
         f"Model: <b>Logistic Regression</b> (30 fitur) dilatih pada {len(df)} sampel, dengan threshold "
         f"<b>{THRESHOLD:.3f}</b> agar lebih sedikit kasus ganas yang terlewat.")
    for c in FITUR:
        if c not in st.session_state:
            st.session_state[c] = STAT[c]["median"]
    tab1, tab2, tab3 = st.tabs(["👤 Prediksi satu pasien", "📂 Prediksi banyak (CSV)", "ℹ️ Tentang model"])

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
                    st.number_input(c.replace("_" + suf, "").replace("_", " "), min_value=0.0,
                                    max_value=float(s["max"] * 2), step=s["step"],
                                    format="%.5f" if s["median"] < 1 else "%.3f", key=c,
                                    help=f"Rentang data latih: {s['min']:.4g} – {s['max']:.4g}")
        if st.button("🔍 Prediksi", type="primary"):
            data = pd.DataFrame([{c: st.session_state[c] for c in FITUR}])
            p = float(MODEL.predict_proba(data[FITUR])[:, 1][0])
            c1, c2 = st.columns([1, 1])
            c1.plotly_chart(gauge(p))
            with c2:
                st.write("")
                h1, h2 = st.columns(2)
                h1.metric("Probabilitas malignant", f"{p:.1%}")
                h2.metric("Ambang keputusan", f"{THRESHOLD:.1%}")
                if p >= THRESHOLD:
                    st.error("**Hasil: MALIGNANT (ganas)** — disarankan pemeriksaan lanjutan oleh dokter.")
                else:
                    st.success("**Hasil: BENIGN (jinak)**")
                di_luar = [c for c in FITUR if not STAT[c]["min"] <= data[c].iloc[0] <= STAT[c]["max"]]
                if di_luar:
                    st.warning("Nilai berikut di luar rentang data latih, sehingga prediksi kurang dapat diandalkan: "
                               + ", ".join(di_luar))
            st.markdown("##### 🤝 Pendapat ketiga model")
            rows = []
            for m in URUT_MODEL:
                pm = float(BANDING[m].predict_proba(data[FITUR])[:, 1][0])
                ambang = THRESHOLD if m == "Logistic Regression" else 0.5
                rows.append({"Model": m, "Probabilitas malignant": pm, "Ambang": ambang,
                             "Hasil": "Malignant" if pm >= ambang else "Benign"})
            r = pd.DataFrame(rows)
            fig = px.bar(r, x="Probabilitas malignant", y="Model", orientation="h", color="Model",
                         color_discrete_map=WARNA_MODEL, text=r["Probabilitas malignant"].map(lambda v: f"{v:.1%}"),
                         category_orders={"Model": URUT_MODEL})
            fig.add_vline(x=0.5, line_dash="dot", line_color="#868e96", annotation_text="0.5")
            st.plotly_chart(rapikan(fig, 260).update_layout(showlegend=False, xaxis_range=[0, 1.05], yaxis_title=""))
            setuju = r["Hasil"].nunique() == 1
            st.caption(("✅ Ketiga model sepakat." if setuju else "⚠️ Model tidak sepakat; kasus ini berada di daerah batas.")
                       + " Keputusan akhir mengikuti Logistic Regression (model terpilih). SVM dan Random Forest dilatih "
                         "dengan hyperparameter terbaik masing-masing pada data yang sama dan memakai ambang 0.5.")

    with tab2:
        sumber = st.radio("Sumber data:", ["Upload file CSV", "Contoh: 28 kasus eksternal WPBC", "Contoh: 10 sampel data"],
                          horizontal=True)
        d_in = None
        if sumber == "Upload file CSV":
            st.write("Upload file CSV dengan kolom fitur yang sama seperti dataset (nama boleh memakai spasi, "
                     "mis. `concave points_mean`). Kolom lain diabaikan.")
            berkas = st.file_uploader("Pilih file CSV", type="csv")
            if berkas is not None:
                d_in = rapikan_kolom(pd.read_csv(berkas))
        elif sumber.startswith("Contoh: 28"):
            d_in = WPBC.drop(columns=["prob_malignant", "prediksi"])
        else:
            d_in = pd.read_csv("data/contoh_input.csv")
        if d_in is not None:
            hilang = [c for c in FITUR if c not in d_in.columns]
            if hilang:
                st.error("Kolom berikut tidak ditemukan: " + ", ".join(hilang))
            else:
                proba = MODEL.predict_proba(d_in[FITUR])[:, 1]
                hasil = d_in.copy()
                hasil.insert(0, "prob_malignant", proba.round(4))
                hasil.insert(0, "prediksi", np.where(proba >= THRESHOLD, "Malignant", "Benign"))
                n_m = int((proba >= THRESHOLD).sum())
                k = st.columns(3)
                kartu(k[0], "Jumlah data", f"{len(hasil)}", "")
                kartu(k[1], "Diprediksi malignant", f"{n_m}", f"{n_m / len(hasil):.0%}")
                kartu(k[2], "Diprediksi benign", f"{len(hasil) - n_m}", f"{(len(hasil) - n_m) / len(hasil):.0%}")
                c1, c2 = st.columns([3, 2])
                fig = px.histogram(hasil, x="prob_malignant", color="prediksi", nbins=20, color_discrete_map=WARNA_DIAG,
                                   category_orders={"prediksi": ["Benign", "Malignant"]})
                fig.add_vline(x=THRESHOLD, line_dash="dash", line_color=PINK, annotation_text="threshold")
                c1.plotly_chart(rapikan(fig, 340).update_layout(title="Sebaran probabilitas", xaxis_range=[0, 1],
                                                                yaxis_title="Jumlah"))
                hit = hasil["prediksi"].value_counts().reset_index()
                hit.columns = ["prediksi", "jumlah"]
                fig = px.pie(hit, names="prediksi", values="jumlah", hole=0.5, color="prediksi", color_discrete_map=WARNA_DIAG)
                c2.plotly_chart(rapikan(fig, 340).update_layout(title="Komposisi hasil"))
                st.dataframe(hasil)
                st.download_button("Unduh hasil prediksi (CSV)", hasil.to_csv(index=False).encode("utf-8"),
                                   file_name="hasil_prediksi.csv", mime="text/csv")

    with tab3:
        st.subheader("Kinerja model pada data uji")
        st.dataframe(pd.DataFrame(META["metrik_uji"]).T)
        st.markdown(
            f"- Threshold **{THRESHOLD:.3f}** dipilih agar recall cross-validation ≥ {META['target_recall']:.0%}: "
            f"model lebih memilih alarm palsu daripada melewatkan kasus ganas.\n"
            f"- Data: {META['jumlah_data']['latih']} sampel latih, {META['jumlah_data']['uji']} sampel uji; model final "
            f"dilatih ulang dengan seluruh {META['jumlah_data']['total']} sampel.\n- Jumlah fitur input: {len(FITUR)}.")
        st.subheader("Rentang fitur")
        st.dataframe(pd.DataFrame(STAT).T[["min", "median", "max", "median_benign", "median_malignant"]])


# ================================================================================================
# 4. PENELITIAN SERUPA
# ================================================================================================
KITA = {"Akurasi": 98.25, "Recall": 95.24}
STUDI = {
    "Comparative Analysis of Breast Cancer Detection Using Data Visualization and ML (Ak, 2020)": dict(
        penulis=["Muhammet Fatih Ak"], lokasi="Antalya, Turki", tahun=2020,
        metode="LR, KNN, SVM, Naive Bayes, Decision Tree, Random Forest, Rotation Forest",
        jurnal="Healthcare, 8(2), 111", url="https://www.mdpi.com/2227-9032/8/2/111",
        data="Wisconsin Diagnostic (569 sampel, 30 fitur)",
        hasil={"Semua fitur": {"LR": 98.06, "KNN": 96.49, "SVM": 96.49, "Naive Bayes": 94.73, "Decision Tree": 95.61,
                               "Random Forest": 95.61, "Rotation Forest": 97.4},
               "Fitur korelasi tinggi": {"LR": 95.61, "KNN": 95.32, "SVM": 96.49, "Naive Bayes": 92.98,
                                         "Decision Tree": 93.85, "Random Forest": 94.73, "Rotation Forest": 95.89},
               "Fitur korelasi rendah": {"LR": 93.85, "KNN": 94.69, "SVM": 93.85, "Naive Bayes": 93.85,
                                         "Decision Tree": 92.10, "Random Forest": 92.98, "Rotation Forest": 92.99}},
        terbaik=98.06,
        catatan="Sama seperti penelitian kami, Logistic Regression dengan seluruh fitur menjadi model terbaik. "
                "Penelitian ini juga menunjukkan bahwa membuang fitur justru menurunkan akurasi."),
    "Machine Learning Algorithms for Breast Cancer Prediction and Diagnosis (Naji dkk., 2021)": dict(
        penulis=["Mohammed Amine Naji", "Sanaa El Filali", "Kawtar Aarika", "EL Habib Benlahmar",
                 "Rachida Ait Abdelouahid", "Olivier Debauche"],
        lokasi="Casablanca, Maroko & Liège, Belgia", tahun=2021, metode="SVM, Random Forest, LR, C4.5, KNN",
        jurnal="Procedia Computer Science, 191, 487–492", url="https://doi.org/10.1016/j.procs.2021.07.062",
        data="Wisconsin Diagnostic", hasil={"Model terbaik": {"SVM": 97.2}}, terbaik=97.2,
        catatan="Hanya akurasi model terbaik (SVM) yang dilaporkan di abstrak. Penelitian kami menambahkan metrik recall, "
                "F2, dan MCC karena kasus ganas yang terlewat jauh lebih berbahaya."),
    "Improved Machine Learning-Based Predictive Models for Breast Cancer Diagnosis (Rasool dkk., 2022)": dict(
        penulis=["Abdur Rasool", "Chayut Bunterngchit", "Luo Tiejian", "Md. Ruhul Islam", "Qiang Qu", "Qingshan Jiang"],
        lokasi="Beijing & Shenzhen, Tiongkok; Stavanger, Norwegia", tahun=2022,
        metode="KNN, SVM (linear & polinomial), LR + RFE, Voting ensemble",
        jurnal="Int. J. Environ. Res. Public Health, 19(6), 3211", url="https://www.mdpi.com/1660-4601/19/6/3211",
        data="Wisconsin Diagnostic & Breast Cancer Coimbra",
        hasil={"WDBC": {"SVM polinomial": 99.03, "LR + RFE": 98.06, "Voting ensemble": 97.61, "KNN (tuning)": 97.01,
                        "KNN dasar": 95.43}}, terbaik=99.03,
        catatan="Akurasi tertinggi pada tabel hasil adalah 99.03% (abstrak menyebut 99.3%). Penelitian ini juga "
                "mencoba LR dengan recall 100% namun akurasinya paling rendah, menunjukkan trade-off recall vs akurasi."),
    "Breast Cancer Classification Using Outlier Detection and VIF (Juarto, 2023)": dict(
        penulis=["Budi Juarto"], lokasi="Jakarta, Indonesia", tahun=2023,
        metode="Logistic Regression & Random Forest + penghapusan outlier (IQR) + seleksi VIF",
        jurnal="EMACS Journal, 5(1), 17–23", url="https://journal.binus.ac.id/index.php/EMACS/article/view/9223",
        data="Wisconsin Diagnostic", hasil={"Sebelum seleksi VIF": {"LR & RF": 98.25}, "Sesudah seleksi VIF": {"LR & RF": 99.12}},
        terbaik=99.12,
        catatan="Outlier dihapus sebelum pemodelan. Pada data kami, 66.3% baris ber-outlier adalah kasus ganas, "
                "sehingga kami memilih mempertahankan outlier agar informasi diagnostik tidak hilang."),
    "Optimizing Breast Cancer Classification: SVM and RF with Hybrid Hyperparameter Tuning (Setiawan & Soeheri, 2026)": dict(
        penulis=["Adil Setiawan", "Soeheri"], lokasi="Medan, Indonesia", tahun=2026,
        metode="SVM & Random Forest + seleksi feature importance + GridSearchCV 5-fold",
        jurnal="JUTIF, 7(3), 2778–2789", url="https://jutif.if.unsoed.ac.id/index.php/jurnal/article/view/5720",
        data="Wisconsin Diagnostic (569 sampel)", hasil={"SVM teroptimasi": {"Akurasi": 98.25, "Recall": 95.24}},
        terbaik=98.25,
        catatan="Kinerja SVM teroptimasi sama dengan model kami (akurasi 98.25%, recall 95.24%), tetapi model kami lebih "
                "sederhana dan koefisiennya dapat diinterpretasi langsung."),
    "Penerapan Random Forest untuk Klasifikasi Diagnosis Kanker Payudara (Asra dkk., 2026)": dict(
        penulis=["Naufal Aqiilah Asra", "Maulana Al Nouri", "Tia Risky Yasmin Saketang", "Repi Meilani Putri"],
        lokasi="Medan, Indonesia", tahun=2026, metode="Random Forest (100 pohon, class_weight balanced) + IQR clipping",
        jurnal="JISKA, 4(1), 64–69", url="https://jurnal.unidha.ac.id/index.php/jiska/article/view/2633",
        data="Wisconsin Diagnostic (569 sampel)", hasil={"Random Forest": {"Akurasi uji": 97.37, "Akurasi CV": 96.31}},
        terbaik=97.37,
        catatan="Alur 80/20 stratified + 5-fold CV mirip dengan penelitian kami. Outlier di-clipping, sedangkan kami "
                "mempertahankannya; Random Forest juga menjadi model terlemah di penelitian kami."),
    "Predictive Modeling for Breast Cancer Classification in Bangladeshi Patients with XAI (Islam dkk., 2024)": dict(
        penulis=["Taminul Islam", "Md. Alif Sheakh", "Mst. Sazia Tahosin", "Most. Hasna Hena", "Shopnil Akash",
                 "Yousef A. Bin Jardan", "Gezahign Fentahun Wondmie", "Hiba-Allah Nafidi", "Mohammed Bourhia"],
        lokasi="Dhaka, Bangladesh", tahun=2024, metode="Decision Tree, RF, LR, Naive Bayes, XGBoost + SHAP",
        jurnal="Scientific Reports, 14, 8487", url="https://www.nature.com/articles/s41598-024-57740-5",
        data="500 pasien RS Dhaka Medical College (bukan WDBC)",
        hasil={"XGBoost": {"Akurasi": 97.0, "Precision": 94.0, "Recall": 95.0, "F1": 96.0, "AUC": 98.0}},
        terbaik=97.0,
        catatan="Menggunakan data klinis yang berbeda, namun sama-sama menekankan interpretabilitas (SHAP). Kami memperoleh "
                "interpretasi langsung dari koefisien Logistic Regression."),
}


def halaman_penelitian():
    hero("📚 Penelitian Serupa", "Perbandingan penelitian lain tentang klasifikasi kanker payudara dengan hasil penelitian kami.")
    pilih = st.selectbox("Pilih Penelitian:", ["— Ringkasan semua penelitian —"] + list(STUDI))
    st.divider()
    if pilih.startswith("—"):
        rows = [{"Penelitian": k.split("(")[-1].rstrip(")"), "Akurasi terbaik (%)": v["terbaik"], "Sumber": "Penelitian lain"}
                for k, v in STUDI.items()]
        rows.append({"Penelitian": "Penelitian kami (LR)", "Akurasi terbaik (%)": KITA["Akurasi"], "Sumber": "Penelitian kami"})
        r = pd.DataFrame(rows).sort_values("Akurasi terbaik (%)")
        fig = px.bar(r, x="Akurasi terbaik (%)", y="Penelitian", orientation="h", color="Sumber",
                     color_discrete_map={"Penelitian lain": "#ced4da", "Penelitian kami": PINK},
                     text=r["Akurasi terbaik (%)"].map(lambda v: f"{v:.2f}%"))
        st.plotly_chart(rapikan(fig, 440).update_layout(title="Akurasi terbaik yang dilaporkan", xaxis_range=[90, 100.5],
                                                        yaxis_title=""))
        ring = pd.DataFrame([{"Penelitian": k, "Tahun": v["tahun"], "Lokasi": v["lokasi"], "Metode": v["metode"],
                              "Data": v["data"], "Akurasi terbaik (%)": v["terbaik"]} for k, v in STUDI.items()])
        st.dataframe(ring, hide_index=True)
        kotak("💡 Akurasi kami setara dengan penelitian lain (97–99%). Bedanya, model kami dipilih berdasarkan <b>recall/F2</b>, "
              "seluruh preprocessing dilakukan di dalam pipeline (tanpa kebocoran data), dan diuji pada <b>data eksternal</b>. "
              "Catatan: angka antarpenelitian tidak sepenuhnya sebanding karena pembagian data dan preprocessing berbeda.",
              "info-biru")
        return

    s = STUDI[pilih]
    c1, c2 = st.columns([1, 1.4])
    with c1:
        st.markdown("## Penulis")
        st.markdown("\n".join(f"- {p}" for p in s["penulis"]))
    with c2:
        k = st.columns(3)
        kartu(k[0], "Lokasi", s["lokasi"])
        kartu(k[1], "Tahun", str(s["tahun"]))
        kartu(k[2], "Data", s["data"])
        st.write("")
        st.markdown(f"<span class='badge'>📄 {s['jurnal']}</span>", unsafe_allow_html=True)
        st.markdown(f"**Metode:** {s['metode']}")

    st.markdown("## Hasil Evaluasi")
    kunci = list(s["hasil"])
    tab = st.radio("Pilih tabel:", kunci, horizontal=True) if len(kunci) > 1 else kunci[0]
    h = s["hasil"][tab]
    d = pd.DataFrame({"Model/Metrik": list(h), "Nilai (%)": list(h.values())})
    c1, c2 = st.columns([2, 1])
    fig = px.bar(d, x="Model/Metrik", y="Nilai (%)", text=d["Nilai (%)"].map(lambda v: f"{v:.2f}%"),
                 color_discrete_sequence=["#9775fa"])
    fig.add_hline(y=KITA["Akurasi"], line_dash="dash", line_color=PINK, annotation_text="akurasi kami 98.25%")
    c1.plotly_chart(rapikan(fig, 380).update_layout(title=tab, yaxis_range=[min(88, d["Nilai (%)"].min() - 2), 100.5],
                                                    xaxis_title=""))
    c2.dataframe(d, hide_index=True)
    kotak(f"🔎 <b>Perbandingan dengan penelitian kami:</b> {s['catatan']}", "info-biru")
    st.link_button("📖 Baca artikel lengkap", s["url"])


# ================================================================================================
# 5. BERITA & EDUKASI
# ================================================================================================
FAKTA = [
    ("Pada 2022 diperkirakan terdapat sekitar 2.3 juta kasus baru kanker payudara dan sekitar 666 ribu kematian di "
     "seluruh dunia; pada 2050 bebannya diproyeksikan mencapai sekitar 3.5 juta kasus per tahun.", "Zhang dkk., 2025 (GLOBOCAN)"),
    ("WHO memperkirakan kanker payudara menyebabkan sekitar 694 ribu kematian pada 2024 dan menjadi kanker paling umum "
     "pada perempuan di 164 dari 186 negara.", "WHO Fact Sheet, Juli 2026"),
    ("Sekitar 99% kanker payudara terjadi pada perempuan, tetapi 0.5–1% kasus terjadi pada laki-laki.", "WHO Fact Sheet"),
    ("Sebagian besar perempuan yang didiagnosis kanker payudara tidak memiliki riwayat keluarga dengan penyakit ini.",
     "WHO Fact Sheet"),
    ("Di Indonesia, kanker payudara adalah kanker dengan kasus baru terbanyak pada perempuan, sekitar 66 ribu kasus "
     "(lebih dari 30% kanker pada perempuan).", "GLOBOCAN 2022 via RRI"),
    ("Sekitar 70% kasus kanker payudara di Indonesia baru ditemukan pada stadium lanjut (stadium 3–4).", "UGM via RRI, 2026"),
    ("Jika ditemukan pada stadium awal, angka kelangsungan hidup lima tahun pasien kanker payudara dapat mencapai 99%.",
     "Metro TV, Mei 2026"),
    ("Angka kesintasan lima tahun kanker payudara di Indonesia sekitar 54.5–56%, sedangkan di negara maju rata-rata 90%.",
     "detikHealth"),
    ("Kemenkes menargetkan penurunan kematian akibat kanker payudara 2.5% per tahun dan kesintasan lima tahun 70% melalui "
     "RAN Kanker Payudara 2025–2034.", "Kemenkes RI, Feb 2026"),
    ("Dataset ini berasal dari biopsi jarum halus (FNA): sel diambil dengan jarum tipis, difoto di bawah mikroskop, lalu "
     "batas inti selnya diukur secara digital.", "Street dkk., 1993"),
    ("Satu fitur saja, perimeter_worst (keliling inti sel terbesar), sudah mampu membedakan tumor jinak dan ganas dengan "
     "AUC 0.977.", "Hasil analisis kami"),
    ("Inti sel tumor ganas cenderung lebih besar, lebih tidak beraturan, dan memiliki lebih banyak bagian cekung "
     "dibandingkan sel jinak.", "Hasil analisis kami"),
]

BERITA = [
    dict(kat="Indonesia", ikon="🏛️", warna="linear-gradient(120deg,#a61e4d,#f06595)", sumber="Kemenkes RI", tgl="26 Feb 2026",
         judul="Kemenkes Targetkan Turunkan Kematian Kanker Payudara 2,5% per Tahun melalui RAN 2025–2034",
         ringkas="Pemerintah mendiseminasikan Rencana Aksi Nasional Kanker Payudara dengan target kesintasan lima tahun 70%.",
         url="https://www.kemkes.go.id/id/kemenkes-targetkan-turunkan-kematian-kanker-payudara-2%2C5-per-tahun-melalui-ran-2025-2034"),
    dict(kat="Indonesia", ikon="🩺", warna="linear-gradient(120deg,#c2255c,#faa2c1)", sumber="detikHealth", tgl="19 Jan 2026",
         judul="Menkes Ungkap Hasil CKG, Banyak Wanita Usia Subur Kena Kanker Payudara",
         ringkas="Dari 20.542 peserta Cek Kesehatan Gratis dengan temuan payudara abnormal, 1.472 orang terdiagnosis kanker.",
         url="https://health.detik.com/berita-detikhealth/d-8314135/menkes-ungkap-hasil-ckg-banyak-wanita-usia-subur-kena-kanker-payudara"),
    dict(kat="Indonesia", ikon="⏰", warna="linear-gradient(120deg,#862e9c,#da77f2)", sumber="Metro TV", tgl="13 Mei 2026",
         judul="70% Kasus Kanker Payudara Terlambat Terdeteksi",
         ringkas="Rendahnya kesadaran deteksi dini membuat sebagian besar kasus baru diketahui pada stadium lanjut.",
         url="https://www.metrotvnews.com/read/NQAC08YV-70-kasus-kanker-payudara-terlambat-terdeteksi"),
    dict(kat="Indonesia", ikon="📢", warna="linear-gradient(120deg,#e8590c,#ffa94d)", sumber="Kemenkes RI", tgl="4 Feb 2026",
         judul="Menkes Ajak Masyarakat Tak Takut Skrining: Kanker Bisa Disembuhkan",
         ringkas="Skrining kanker payudara gratis tersedia dalam program pemeriksaan kesehatan untuk perempuan di atas 30 tahun.",
         url="https://www.kemkes.go.id/id/menkes-ajak-masyarakat-tak-takut-skrining-kanker-bisa-disembuhkan"),
    dict(kat="Indonesia", ikon="🎗️", warna="linear-gradient(120deg,#d6336c,#ffc9c9)", sumber="detikHealth", tgl="19 Feb 2026",
         judul="2 Jenis Kanker Ini 'Hantui' Perempuan RI, Deteksi Dini Sebelum Telat",
         ringkas="Kanker payudara menyumbang sekitar 19,2% dari seluruh kasus kanker di Indonesia, disusul kanker serviks.",
         url="https://health.detik.com/berita-detikhealth/d-8362477/2-jenis-kanker-ini-hantui-perempuan-ri-deteksi-dini-sebelum-telat"),
    dict(kat="Global", ikon="🌍", warna="linear-gradient(120deg,#1864ab,#4dabf7)", sumber="WHO / PAHO", tgl="8 Jul 2026",
         judul="WHO Calls for Urgent Action as New Cancer Cases Are Projected to Nearly Double by 2050",
         ringkas="Laporan Global Status Report on Cancer 2026 memproyeksikan kasus kanker baru mendekati 35 juta pada 2050.",
         url="https://www.paho.org/en/news/8-7-2026-who-calls-urgent-action-new-cancer-cases-are-projected-nearly-double-2050"),
    dict(kat="Global", ikon="📈", warna="linear-gradient(120deg,#0b7285,#66d9e8)", sumber="IARC", tgl="8 Jul 2026",
         judul="Global Breast Cancer Survival Estimates 2017–2021",
         ringkas="Estimasi kesintasan kanker payudara pertama yang dapat dibandingkan antarnegara untuk memantau target WHO GBCI.",
         url="https://www.iarc.who.int/news-events/global-breast-cancer-survival-estimates-in-2017-2021-to-advance-the-who-global-breast-cancer-initiative/"),
    dict(kat="Global", ikon="📘", warna="linear-gradient(120deg,#364fc7,#91a7ff)", sumber="WHO", tgl="3 Jul 2026",
         judul="WHO Fact Sheet: Breast Cancer",
         ringkas="Fakta kunci WHO tentang beban, faktor risiko, gejala, dan penanganan kanker payudara.",
         url="https://www.who.int/news-room/fact-sheets/detail/breast-cancer"),
    dict(kat="Teknologi AI", ikon="🤖", warna="linear-gradient(120deg,#2b8a3e,#8ce99a)", sumber="Imperial College London",
         tgl="Mar 2026", judul="AI Can Match or Exceed Radiologists in Detecting Cancer in Breast Scans",
         ringkas="Studi NHS pada 175 ribu perempuan: AI mendeteksi lebih banyak kanker invasif dengan lebih sedikit positif palsu.",
         url="https://www.imperial.ac.uk/news/articles/global-health-innovation/2026/new-research-conducted-using-google-ai-can-match-or-exceed-radiologists-in-detecting-cancer-in-breast-scans-/"),
    dict(kat="Teknologi AI", ikon="🧠", warna="linear-gradient(120deg,#5f3dc4,#b197fc)", sumber="ASCO Post", tgl="12 Feb 2026",
         judul="Interval Cancer Rate With AI-Supported Mammography Screening (MASAI Trial)",
         ringkas="Uji acak di Swedia pada lebih dari 105 ribu perempuan: skrining mamografi berbantuan AI tidak kalah dari pembacaan ganda standar.",
         url="https://ascopost.com/articles/2026/02-february/interval-cancer-rate-with-ai-supported-mammography-screening/"),
    dict(kat="Teknologi AI", ikon="🔬", warna="linear-gradient(120deg,#087f5b,#63e6be)", sumber="University of Glasgow",
         tgl="13 Mar 2026", judul="Pioneering Study Finds AI Increases Cancer Detection by More Than 10 Percent",
         ringkas="Evaluasi pada 10.889 perempuan di Skotlandia: AI meningkatkan deteksi kanker 10,4% dan mengurangi beban kerja.",
         url="https://www.gla.ac.uk/news/archiveofnews/2026/march/headline_1254128_en.html"),
]


def kartu_berita(kol, b):
    with kol:
        st.markdown(f"""<div class="berita"><div class="atas" style="background:{b['warna']}">
            <div class="ikon">{b['ikon']}</div><div class="judul">{b['judul']}</div></div>
            <div class="bawah"><div class="meta">{b['sumber']} · {b['tgl']} · {b['kat']}</div>{b['ringkas']}</div></div>""",
                    unsafe_allow_html=True)
        st.link_button("Baca selengkapnya ↗", b["url"])
        st.write("")


def halaman_berita():
    hero("📰 Berita & Edukasi", "Fakta menarik, kabar terbaru, dan langkah deteksi dini kanker payudara.")
    st.markdown("### 📚 Fakta Menarik tentang Kanker Payudara")
    if st.button("🎲 Dapatkan Fakta Acak"):
        st.session_state.fakta = random.choice(FAKTA)
    if "fakta" in st.session_state:
        f, s = st.session_state.fakta
        st.markdown(f'<div class="fakta">💡 {f}<br><span style="font-size:.8rem;color:#868e96">Sumber: {s}</span></div>',
                    unsafe_allow_html=True)

    st.markdown("### 📰 Berita & Informasi Terkini")
    kat = st.radio("Kategori:", ["Semua", "Indonesia", "Global", "Teknologi AI"], horizontal=True)
    daftar = [b for b in BERITA if kat == "Semua" or b["kat"] == kat]
    for i in range(0, len(daftar), 3):
        kols = st.columns(3)
        for kol, b in zip(kols, daftar[i:i + 3]):
            kartu_berita(kol, b)

    st.markdown("### 🩺 Deteksi Dini: SADARI & SADANIS")
    c1, c2 = st.columns(2)
    with c1:
        kotak("<b>SADARI</b> (periksa payudara sendiri), dilakukan setiap bulan 7–10 hari setelah hari pertama haid:<br>"
              "1. Berdiri di depan cermin, perhatikan perubahan bentuk, ukuran, dan kulit payudara.<br>"
              "2. Angkat kedua lengan, perhatikan adanya tarikan atau lekukan.<br>"
              "3. Raba seluruh payudara dengan gerakan melingkar memakai tiga jari.<br>"
              "4. Tekan puting perlahan, periksa adanya cairan yang keluar.<br>"
              "5. Ulangi sambil berbaring, termasuk area ketiak.")
    with c2:
        kotak("<b>SADANIS</b> (pemeriksaan payudara klinis) dilakukan oleh tenaga kesehatan terlatih di puskesmas. "
              "Jika ditemukan benjolan, pemeriksaan dilanjutkan dengan USG/mamografi dan biopsi, misalnya "
              "<i>fine needle aspirate</i> (FNA), yaitu sumber data pada dashboard ini.<br><br>"
              "🎯 <b>Target WHO Global Breast Cancer Initiative:</b> menurunkan kematian akibat kanker payudara 2,5% per tahun "
              "melalui deteksi dini, diagnosis tepat waktu, dan pengobatan yang tuntas.", "info-biru")


# ============================================================== router
{"📘 Informasi Dataset": halaman_dataset, "📊 Hasil Analisis": halaman_analisis, "🩺 Prediksi Diagnosis": halaman_prediksi,
 "📚 Penelitian Serupa": halaman_penelitian, "📰 Berita & Edukasi": halaman_berita}[halaman]()
