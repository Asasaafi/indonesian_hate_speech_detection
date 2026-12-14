"""
Deteksi Ujaran Kebencian & Kata Kasar (multi-label) pada Tweet Bahasa Indonesia
Data Mining 2026 - Model final: Binary Relevance + Linear SVM (Skenario 4), threshold per label (Skenario 5).

Jalankan:  streamlit run app.py
Artefak yang dibutuhkan ada di folder ./artifacts (lihat README.md).
"""
import io
import json
import re
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from scipy.sparse import hstack

# ----------------------------------------------------------------------------
# Konfigurasi
# ----------------------------------------------------------------------------
APP_TITLE = "Deteksi Ujaran Kebencian"
APP_SUBTITLE = "Klasifikasi multi-label tweet berbahasa Indonesia"
TEAM_NAME = "4"                      # isi nama kelompok (opsional), mis. "Kelompok 5 - Data Mining 2026"
MAX_BATCH_ROWS = 5000

st.set_page_config(page_title=APP_TITLE, page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")

HERE = Path(__file__).resolve().parent
ART_DIRS = [HERE / "artifacts", HERE, HERE / "skenario5", HERE / "skenario3"]

# Nama tampilan, deskripsi, dan kelompok untuk 12 label
LABEL_INFO = {
    "HS":            ("Ujaran Kebencian", "Tweet berisi ujaran kebencian (hate speech)", "Utama"),
    "Abusive":       ("Kata Kasar", "Tweet berisi kata-kata kasar / makian", "Utama"),
    "HS_Individual": ("Ditujukan ke Individu", "Kebencian menyasar individu tertentu", "Target"),
    "HS_Group":      ("Ditujukan ke Kelompok", "Kebencian menyasar suatu kelompok", "Target"),
    "HS_Religion":   ("Agama / Kepercayaan", "Berkaitan dengan agama atau kepercayaan", "Kategori"),
    "HS_Race":       ("Ras / Etnis", "Berkaitan dengan ras, suku, atau etnis", "Kategori"),
    "HS_Physical":   ("Fisik / Disabilitas", "Berkaitan dengan kondisi fisik atau disabilitas", "Kategori"),
    "HS_Gender":     ("Gender / Orientasi", "Berkaitan dengan gender atau orientasi seksual", "Kategori"),
    "HS_Other":      ("Lainnya", "Kategori kebencian lain (mis. penghinaan umum)", "Kategori"),
    "HS_Weak":       ("Tingkat Ringan", "Intensitas kebencian ringan", "Tingkat"),
    "HS_Moderate":   ("Tingkat Sedang", "Intensitas kebencian sedang", "Tingkat"),
    "HS_Strong":     ("Tingkat Berat", "Intensitas kebencian berat", "Tingkat"),
}
GROUP_ORDER = ["Utama", "Target", "Kategori", "Tingkat"]
SUB_LABELS = [k for k, v in LABEL_INFO.items() if v[2] != "Utama"]

EXAMPLES = {
    "Netral": "Selamat pagi semuanya, semoga hari ini menyenangkan dan penuh semangat!",
    "Kata kasar": "Dasar bodoh, kerja begitu aja nggak becus, bikin emosi aja.",
    "Kritik biasa": "Kebijakan baru ini menurut saya kurang matang dan perlu dikaji ulang lagi sebelum diterapkan.",
}

# Hasil evaluasi test set dari notebook (dipakai hanya kalau file eval_*.csv / final_config.json tidak ada)
FALLBACK_TEST = {
    "default":   {"Micro-F1": 0.7482, "Macro-F1": 0.6939, "Hamming Loss": 0.0847},
    "optimized": {"Micro-F1": 0.7514, "Macro-F1": 0.7035, "Hamming Loss": 0.0895},
}
FALLBACK_F1 = {  # label: (F1 default, F1 optimized) di test set
    "HS": (0.8249, 0.8249), "Abusive": (0.8883, 0.8883), "HS_Individual": (0.7147, 0.7147),
    "HS_Group": (0.6265, 0.6265), "HS_Religion": (0.6574, 0.6638), "HS_Race": (0.7263, 0.7263),
    "HS_Physical": (0.6200, 0.6200), "HS_Gender": (0.5524, 0.5524), "HS_Other": (0.7112, 0.7522),
    "HS_Weak": (0.6703, 0.6745), "HS_Moderate": (0.4866, 0.5505), "HS_Strong": (0.8477, 0.8477),
}

# Palet warna (kontras cukup di tema terang maupun gelap)
C_DANGER, C_WARN, C_OK, C_MUTED, C_ACCENT = "#E45756", "#F2A93B", "#2BB38A", "#8A93A6", "#4C78FF"

# ----------------------------------------------------------------------------
# Gaya
# ----------------------------------------------------------------------------
st.markdown(
    f"""
<style>
.block-container {{ padding-top: 2.2rem; max-width: 1180px; }}
.hero h1 {{ font-size: 2.1rem; margin: 0 0 .15rem 0; letter-spacing: -.01em; }}
.hero p  {{ margin: 0; opacity: .72; font-size: 1.02rem; }}
.hero .team {{ margin-top: .35rem; font-size: .85rem; opacity: .55; }}
.card {{ border: 1px solid rgba(128,128,128,.28); background: rgba(128,128,128,.07);
        border-radius: 14px; padding: 1rem 1.2rem; }}
.verdict {{ border-radius: 16px; padding: 1.1rem 1.4rem; border: 1px solid; margin-bottom: .6rem; }}
.verdict .t {{ font-size: 1.35rem; font-weight: 700; margin: 0; }}
.verdict .s {{ margin: .2rem 0 0 0; opacity: .8; font-size: .95rem; }}
.v-danger {{ background: {C_DANGER}22; border-color: {C_DANGER}; }}
.v-warn   {{ background: {C_WARN}22;   border-color: {C_WARN}; }}
.v-ok     {{ background: {C_OK}22;     border-color: {C_OK}; }}
.chip {{ display: inline-block; padding: .22rem .7rem; margin: .15rem .3rem .15rem 0; border-radius: 999px;
        font-size: .85rem; font-weight: 600; border: 1px solid; }}
.chip-hs   {{ background: {C_DANGER}26; border-color: {C_DANGER}; }}
.chip-ab   {{ background: {C_WARN}26;   border-color: {C_WARN}; }}
.chip-sub  {{ background: {C_ACCENT}22; border-color: {C_ACCENT}; }}
.chip-dim  {{ background: rgba(128,128,128,.12); border-color: rgba(128,128,128,.4); opacity: .75; }}
.kpi {{ border: 1px solid rgba(128,128,128,.28); border-radius: 14px; padding: .9rem 1.1rem;
       background: rgba(128,128,128,.07); }}
.kpi .l {{ font-size: .8rem; opacity: .65; text-transform: uppercase; letter-spacing: .05em; }}
.kpi .v {{ font-size: 1.7rem; font-weight: 700; line-height: 1.2; }}
.kpi .d {{ font-size: .85rem; opacity: .8; }}
.step {{ border-left: 3px solid {C_ACCENT}; padding: .1rem 0 .1rem .9rem; margin-bottom: .8rem; }}
.step b {{ display: block; }}
.small {{ font-size: .85rem; opacity: .7; }}
div[data-testid="stTextArea"] textarea {{ font-size: 1.02rem; }}
</style>
""",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Preprocessing (SAMA PERSIS dengan notebook, section 2.1: clean_text lalu lower; tanpa normalisasi slang)
# ----------------------------------------------------------------------------
def clean_text(t):
    t = str(t)
    t = re.sub(r"\\x[0-9a-fA-F]{2}", " ", t)
    t = re.sub(r"\\[nrt]", " ", t)
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)
    t = re.sub(r"&amp", " ", t)
    t = re.sub(r"\b(USER|URL|RT)\b", " ", t)
    t = re.sub(r"@\w+", " ", t)
    t = t.replace("#", " ")
    t = re.sub(r"[^A-Za-z0-9\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def preprocess(t):
    return clean_text(t).lower()


# ----------------------------------------------------------------------------
# Pemuatan artefak
# ----------------------------------------------------------------------------
def find_file(name):
    for d in ART_DIRS:
        p = d / name
        if p.exists():
            return p
    return None


@st.cache_resource(show_spinner="Memuat model...")
def load_artifacts():
    missing = [n for n in ("vectorizers.joblib", "thresholds.json") if find_file(n) is None]
    if missing:
        raise FileNotFoundError("File berikut tidak ditemukan di folder 'artifacts': " + ", ".join(missing))
    cfg = json.loads(find_file("thresholds.json").read_text(encoding="utf-8"))
    comps = cfg.get("components") or []
    if len(comps) != 1:
        raise ValueError("Aplikasi ini mendukung model tunggal (Skenario 4 memilih satu model). "
                         f"thresholds.json berisi komponen: {comps}")
    model_file = f"model_{comps[0]}.joblib"
    mp = find_file("model_final.joblib") or find_file(model_file)      # nama dari sel ekspor, atau nama asli model
    if mp is None:
        raise FileNotFoundError(f"model_final.joblib / {model_file} tidak ditemukan di folder 'artifacts'.")
    vecs = joblib.load(find_file("vectorizers.joblib"))
    model = joblib.load(mp)
    labels = list(vecs["labels"])
    if set(labels) != set(cfg["thresholds"]):
        raise ValueError("Label di vectorizers.joblib tidak sama dengan label di thresholds.json.")
    final_cfg = find_file("final_config.json")
    return {
        "word": vecs["word"], "char": vecs["char"], "labels": labels, "model": model, "cfg": cfg,
        "model_name": cfg.get("model", comps[0]),
        "thr_opt": np.array([cfg["thresholds"][l] for l in labels], dtype=float),
        "final_cfg": json.loads(final_cfg.read_text(encoding="utf-8")) if final_cfg else None,
        "eval_f1": pd.read_csv(find_file("eval_f1_per_label.csv"), index_col=0) if find_file("eval_f1_per_label.csv") else None,
    }


def proba_of(model, X):
    P = model.predict_proba(X)
    if isinstance(P, list):
        P = np.column_stack([p[:, 1] if p.shape[1] > 1 else np.zeros(len(p)) for p in P])
    return np.asarray(P)


def predict_proba_texts(art, texts):
    clean = [preprocess(t) for t in texts]
    X = hstack([art["word"].transform(clean), art["char"].transform(clean)]).tocsr()
    return proba_of(art["model"], X), clean


# ----------------------------------------------------------------------------
# Komponen tampilan
# ----------------------------------------------------------------------------
def disp(label):
    return LABEL_INFO.get(label, (label.replace("HS_", ""), "", "Lainnya"))[0]


def verdict_html(pred, show_all):
    hs, ab = pred.get("HS", 0), pred.get("Abusive", 0)
    if hs:
        cls, title = "v-danger", "Terindikasi ujaran kebencian"
        sub = "Model memprediksi tweet ini mengandung ujaran kebencian" + (" dan kata kasar." if ab else ".")
    elif ab:
        cls, title = "v-warn", "Terindikasi kata kasar"
        sub = "Model memprediksi tweet ini kasar (abusive), tetapi bukan ujaran kebencian."
    else:
        cls, title = "v-ok", "Tidak terindikasi"
        sub = "Model tidak mendeteksi ujaran kebencian maupun kata kasar pada teks ini."
    return f'<div class="verdict {cls}"><p class="t">{title}</p><p class="s">{sub}</p></div>'


def chips_html(pred, show_all):
    hs = pred.get("HS", 0)
    out = []
    for lab in LABEL_INFO:
        if lab not in pred or not pred[lab]:
            continue
        if lab == "HS":
            cls = "chip-hs"
        elif lab == "Abusive":
            cls = "chip-ab"
        else:
            cls = "chip-sub" if hs else "chip-dim"
            if not hs and not show_all:
                continue
        out.append(f'<span class="chip {cls}">{disp(lab)}</span>')
    return "".join(out) or '<span class="small">Tidak ada label yang terdeteksi.</span>'


def prob_chart(labels, probs, thr, hs_on, show_all):
    rows = []
    for lab, p, t in zip(labels, probs, thr):
        grp = LABEL_INFO.get(lab, ("", "", "Lainnya"))[2]
        on = bool(p >= t)
        muted = (lab in SUB_LABELS) and (not hs_on) and not show_all
        status = "Terdeteksi" if on and not muted else ("Terdeteksi (HS tidak aktif)" if on else "Tidak")
        rows.append({"Label": disp(lab), "Probabilitas": float(p), "Ambang": float(t), "Status": status, "Kelompok": grp})
    df = pd.DataFrame(rows)
    order = [disp(l) for l in LABEL_INFO if l in labels]
    colors = alt.Scale(domain=["Terdeteksi", "Terdeteksi (HS tidak aktif)", "Tidak"], range=[C_DANGER, C_WARN, C_MUTED])
    base = alt.Chart(df).encode(y=alt.Y("Label:N", sort=order, title=None, axis=alt.Axis(labelLimit=220)))
    bars = base.mark_bar(cornerRadiusEnd=4, height=17).encode(
        x=alt.X("Probabilitas:Q", scale=alt.Scale(domain=[0, 1]), title="Probabilitas model"),
        color=alt.Color("Status:N", scale=colors, legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["Label", alt.Tooltip("Probabilitas:Q", format=".3f"), alt.Tooltip("Ambang:Q", format=".2f"), "Status", "Kelompok"],
    )
    ticks = base.mark_tick(color="#FFFFFF", thickness=4, size=26, opacity=.95).encode(x="Ambang:Q")
    ticks_o = base.mark_tick(color="#222222", thickness=1.2, size=26, opacity=.9).encode(x="Ambang:Q")
    return (bars + ticks + ticks_o).properties(height=len(df) * 30 + 40).configure_view(strokeWidth=0)


def kpi(label, value, delta=None):
    d = f'<div class="d">{delta}</div>' if delta else ""
    return f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div>{d}</div>'


# ----------------------------------------------------------------------------
# Muat model
# ----------------------------------------------------------------------------
try:
    ART = load_artifacts()
except Exception as e:  # tampilkan pesan yang jelas, bukan traceback
    st.error(f"**Model belum bisa dimuat.** {e}")
    st.info("Salin file hasil notebook ke folder `artifacts/` di samping `app.py`: "
            "`vectorizers.joblib`, `model_final.joblib`, `thresholds.json` "
            "(opsional: `final_config.json`, `eval_f1_per_label.csv`). Lihat README.md.")
    st.stop()

LABELS = ART["labels"]

# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Pengaturan")
    mode = st.radio(
        "Threshold prediksi",
        ["Optimized (Skenario 5)", "Default 0,5"],
        help="Optimized: ambang per label hasil optimasi di validation set (hanya 4 label yang berubah dari 0,5). "
             "Default: semua label memakai ambang 0,5.",
    )
    thr = ART["thr_opt"] if mode.startswith("Optimized") else np.full(len(LABELS), 0.5)
    show_all = st.checkbox("Tampilkan label detail walau HS tidak terdeteksi", value=False,
                           help="Label target, kategori, dan tingkat hanya bermakna jika tweet berisi ujaran kebencian (HS). "
                                "Model memprediksi tiap label secara terpisah, jadi label detail kadang muncul tanpa HS.")
    st.markdown("---")
    st.markdown("### 🧠 Model")
    st.markdown(f"**{ART['model_name']}**")
    st.caption("Binary Relevance, 12 label. Fitur TF-IDF kata (1-2 gram) + karakter (2-5 gram). "
               "Probabilitas dikalibrasi (sigmoid).")
    changed = [disp(l) for l, t in zip(LABELS, ART["thr_opt"]) if abs(t - 0.5) > 1e-9]
    if mode.startswith("Optimized") and changed:
        st.caption("Label dengan ambang ≠ 0,5: " + ", ".join(changed) + ".")
    st.markdown("---")
    st.caption("⚠️ Proyek akademik. Hasil model bisa keliru dan tidak boleh menjadi satu-satunya dasar "
               "untuk moderasi konten atau keputusan terhadap seseorang.")

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
team = f'<div class="team">{TEAM_NAME}</div>' if TEAM_NAME else ""
st.markdown(f'<div class="hero"><h1>🛡️ {APP_TITLE}</h1><p>{APP_SUBTITLE}</p>{team}</div>', unsafe_allow_html=True)
st.write("")

tab_single, tab_batch, tab_about = st.tabs(["🔎 Deteksi Tweet", "📄 Analisis Banyak Tweet (CSV)", "📊 Tentang Model"])

# ----------------------------------------------------------------------------
# Tab 1: satu tweet
# ----------------------------------------------------------------------------
with tab_single:
    st.session_state.setdefault("text_input", "")
    left, right = st.columns([1, 1.15], gap="large")

    with left:
        st.markdown("##### Masukkan tweet")
        ex_cols = st.columns(len(EXAMPLES))
        for (name, txt), c in zip(EXAMPLES.items(), ex_cols):
            if c.button(name, width="stretch", key=f"ex_{name}"):
                st.session_state["text_input"] = txt
        text = st.text_area("Teks", key="text_input", height=170, max_chars=1000, label_visibility="collapsed",
                            placeholder="Ketik atau tempel tweet berbahasa Indonesia di sini...")
        run = st.button("Analisis", type="primary", width="stretch")
        st.caption("Contoh di atas sengaja dibuat ringan. Teks tidak disimpan oleh aplikasi.")

    with right:
        st.markdown("##### Hasil")
        if not text.strip():
            st.markdown('<div class="card small">Hasil akan muncul di sini setelah kamu memasukkan teks dan menekan <b>Analisis</b>.</div>',
                        unsafe_allow_html=True)
        else:
            P, clean = predict_proba_texts(ART, [text])
            if not clean[0]:
                st.warning("Teks kosong setelah dibersihkan (hanya berisi URL, mention, atau simbol). Coba teks lain.")
            else:
                probs = P[0]
                pred = {l: int(p >= t) for l, p, t in zip(LABELS, probs, thr)}
                st.markdown(verdict_html(pred, show_all), unsafe_allow_html=True)
                st.markdown(chips_html(pred, show_all), unsafe_allow_html=True)
                if not pred.get("HS") and any(pred.get(l) for l in SUB_LABELS) and not show_all:
                    st.caption("Ada label detail yang melewati ambang tetapi disembunyikan karena HS tidak terdeteksi "
                               "(aktifkan di sidebar untuk melihatnya).")

    if text.strip() and clean[0]:
        st.markdown("##### Probabilitas per label")
        st.altair_chart(prob_chart(LABELS, probs, thr, bool(pred.get("HS")), show_all), width="stretch")
        st.caption("Batang = probabilitas model. Garis putih-hitam = ambang tiap label. Label terdeteksi jika batang melewati garis.")

        c1, c2 = st.columns(2)
        with c1:
            with st.expander("Teks setelah dibersihkan (input ke model)"):
                st.code(clean[0], language=None)
                st.caption("URL, mention, #, tanda baca, dan karakter non-ASCII dibuang, lalu huruf kecil.")
        with c2:
            with st.expander("Tabel detail"):
                det = pd.DataFrame({
                    "Label": [disp(l) for l in LABELS], "Kelompok": [LABEL_INFO[l][2] for l in LABELS],
                    "Probabilitas": probs.round(4), "Ambang": thr.round(2), "Terdeteksi": [bool(pred[l]) for l in LABELS],
                })
                st.dataframe(det, hide_index=True, width="stretch")

# ----------------------------------------------------------------------------
# Tab 2: CSV
# ----------------------------------------------------------------------------
with tab_batch:
    st.markdown("##### Unggah file CSV berisi tweet")
    st.caption(f"Maksimal {MAX_BATCH_ROWS:,} baris. Hasil memuat probabilitas dan prediksi 12 label dan bisa diunduh.")
    up = st.file_uploader("File CSV", type=["csv"], label_visibility="collapsed")
    if up is not None:
        try:
            raw = up.getvalue()
            try:
                df_in = pd.read_csv(io.BytesIO(raw))
            except UnicodeDecodeError:
                df_in = pd.read_csv(io.BytesIO(raw), encoding="latin-1")
        except Exception as e:
            st.error(f"File tidak bisa dibaca: {e}")
            df_in = None
        if df_in is not None and not df_in.empty:
            text_cols = [c for c in df_in.columns if df_in[c].dtype == object or pd.api.types.is_string_dtype(df_in[c])]
            if not text_cols:
                st.error("Tidak ada kolom teks di file ini.")
            else:
                default_idx = next((i for i, c in enumerate(text_cols) if c.lower() in ("tweet", "text", "teks", "content")), 0)
                col = st.selectbox("Kolom yang berisi teks tweet", text_cols, index=default_idx)
                if len(df_in) > MAX_BATCH_ROWS:
                    st.warning(f"File berisi {len(df_in):,} baris. Hanya {MAX_BATCH_ROWS:,} baris pertama yang dianalisis.")
                    df_in = df_in.head(MAX_BATCH_ROWS)
                if st.button("Jalankan analisis", type="primary"):
                    with st.spinner("Memproses..."):
                        texts = df_in[col].fillna("").astype(str).tolist()
                        Pb, _ = predict_proba_texts(ART, texts)
                        Yb = (Pb >= thr).astype(int)
                    res = df_in.copy()
                    for j, l in enumerate(LABELS):
                        res[f"pred_{l}"] = Yb[:, j]
                    for j, l in enumerate(LABELS):
                        res[f"proba_{l}"] = Pb[:, j].round(4)
                    st.session_state["batch_res"] = (res, Yb)
        elif df_in is not None:
            st.error("File kosong.")

    if "batch_res" in st.session_state:
        res, Yb = st.session_state["batch_res"]
        n = len(res)
        hs_n, ab_n = int(Yb[:, LABELS.index("HS")].sum()), int(Yb[:, LABELS.index("Abusive")].sum())
        k1, k2, k3 = st.columns(3)
        k1.markdown(kpi("Tweet dianalisis", f"{n:,}"), unsafe_allow_html=True)
        k2.markdown(kpi("Terindikasi ujaran kebencian", f"{hs_n:,}", f"{hs_n / n:.1%} dari total"), unsafe_allow_html=True)
        k3.markdown(kpi("Terindikasi kata kasar", f"{ab_n:,}", f"{ab_n / n:.1%} dari total"), unsafe_allow_html=True)
        st.write("")
        cnt = pd.DataFrame({"Label": [disp(l) for l in LABELS], "Jumlah": Yb.sum(axis=0)})
        ch = (alt.Chart(cnt).mark_bar(cornerRadiusEnd=4, color=C_ACCENT, height=16)
              .encode(y=alt.Y("Label:N", sort=[disp(l) for l in LABEL_INFO if l in LABELS], title=None, axis=alt.Axis(labelLimit=220)),
                      x=alt.X("Jumlah:Q", title="Jumlah tweet terprediksi"), tooltip=["Label", "Jumlah"])
              .properties(height=len(cnt) * 28 + 30).configure_view(strokeWidth=0))
        st.altair_chart(ch, width="stretch")
        st.dataframe(res, width="stretch", height=360)
        st.download_button("⬇️ Unduh hasil (CSV)", res.to_csv(index=False).encode("utf-8"),
                           file_name="hasil_deteksi.csv", mime="text/csv")

# ----------------------------------------------------------------------------
# Tab 3: tentang model
# ----------------------------------------------------------------------------
with tab_about:
    fc = ART["final_cfg"]
    t_def = fc["test_default"] if fc else None
    t_opt = fc["test_optimized"] if fc else None
    if t_def:
        t_def = {"Micro-F1": t_def["Micro-F1"], "Macro-F1": t_def["Macro-F1"], "Hamming Loss": t_def["Hamming Loss"]}
        t_opt = {"Micro-F1": t_opt["Micro-F1"], "Macro-F1": t_opt["Macro-F1"], "Hamming Loss": t_opt["Hamming Loss"]}
    else:
        t_def, t_opt = FALLBACK_TEST["default"], FALLBACK_TEST["optimized"]

    st.markdown("##### Performa di test set")
    st.caption("Test set tidak dipakai untuk memilih fitur, algoritma, maupun threshold.")
    use = t_opt if mode.startswith("Optimized") else t_def
    other = t_def if mode.startswith("Optimized") else t_opt
    k1, k2, k3 = st.columns(3)
    for c, (m, lower_better) in zip((k1, k2, k3), (("Micro-F1", False), ("Macro-F1", False), ("Hamming Loss", True))):
        diff = use[m] - other[m]
        sign = "" if abs(diff) < 5e-5 else ("lebih baik" if (diff < 0) == lower_better else "lebih buruk")
        cap = f"vs {'default' if mode.startswith('Optimized') else 'optimized'}: {diff:+.4f} {sign}".strip() if sign else None
        c.markdown(kpi(f"{m} ({'optimized' if mode.startswith('Optimized') else 'default 0,5'})", f"{use[m]:.4f}", cap), unsafe_allow_html=True)
    st.caption("Hamming Loss: makin kecil makin baik. Optimasi threshold menaikkan F1 sedikit, tetapi Hamming Loss ikut naik.")

    st.markdown("##### F1 per label (test set)")
    if ART["eval_f1"] is not None and {"test_default", "test_optimized"} <= set(ART["eval_f1"].columns):
        ef = ART["eval_f1"]
        f1_def = {f"HS_{i}" if i not in ("HS", "Abusive") else i: v for i, v in ef["test_default"].items()}
        f1_opt = {f"HS_{i}" if i not in ("HS", "Abusive") else i: v for i, v in ef["test_optimized"].items()}
    else:
        f1_def = {k: v[0] for k, v in FALLBACK_F1.items()}
        f1_opt = {k: v[1] for k, v in FALLBACK_F1.items()}
    rows = []
    for l, t in zip(LABELS, ART["thr_opt"]):
        rows.append({"Label": disp(l), "Kelompok": LABEL_INFO[l][2], "Ambang optimized": round(float(t), 2),
                     "F1 default 0,5": f1_def.get(l, np.nan), "F1 optimized": f1_opt.get(l, np.nan)})
    tbl = pd.DataFrame(rows)
    long = tbl.melt(id_vars=["Label"], value_vars=["F1 default 0,5", "F1 optimized"], var_name="Skema", value_name="F1")
    ch = (alt.Chart(long).mark_bar(cornerRadiusEnd=3)
          .encode(y=alt.Y("Label:N", sort=[disp(l) for l in LABEL_INFO if l in LABELS], title=None, axis=alt.Axis(labelLimit=220)),
                  x=alt.X("F1:Q", scale=alt.Scale(domain=[0, 1])), yOffset="Skema:N",
                  color=alt.Color("Skema:N", scale=alt.Scale(range=[C_MUTED, C_ACCENT]), legend=alt.Legend(orient="bottom", title=None)),
                  tooltip=["Label", "Skema", alt.Tooltip("F1:Q", format=".4f")])
          .properties(height=len(tbl) * 36 + 40).configure_view(strokeWidth=0))
    st.altair_chart(ch, width="stretch")
    st.dataframe(tbl.style.format({"F1 default 0,5": "{:.4f}", "F1 optimized": "{:.4f}", "Ambang optimized": "{:.2f}"}),
                 hide_index=True, width="stretch")
    st.caption("Hanya Religion, Other, Weak, dan Moderate yang memakai ambang baru; label lain tetap 0,5 karena "
               "cross-fit di validation set tidak menunjukkan kenaikan yang konsisten.")

    st.markdown("##### Alur pemrosesan")
    s1, s2 = st.columns(2)
    with s1:
        st.markdown('<div class="step"><b>1. Pembersihan teks</b>Hapus URL, mention, USER/URL/RT, #, tanda baca, dan karakter non-ASCII; ubah ke huruf kecil.</div>'
                    '<div class="step"><b>2. Ekstraksi fitur</b>TF-IDF kata (1-2 gram) digabung TF-IDF karakter (2-5 gram), vocabulary dari data latih.</div>', unsafe_allow_html=True)
    with s2:
        st.markdown('<div class="step"><b>3. Klasifikasi</b>Binary Relevance: 12 classifier Linear SVM dengan kalibrasi probabilitas, satu per label.</div>'
                    '<div class="step"><b>4. Threshold per label</b>Probabilitas dibandingkan dengan ambang tiap label (hasil Skenario 5) untuk menghasilkan 12 prediksi 0/1.</div>', unsafe_allow_html=True)

    st.markdown("##### Arti 12 label")
    st.dataframe(pd.DataFrame([{"Kelompok": v[2], "Label": v[0], "Keterangan": v[1]} for v in LABEL_INFO.values()]),
                 hide_index=True, width="stretch")

    st.markdown("##### Batasan")
    st.markdown(
        "- Model dilatih pada tweet berbahasa Indonesia dari satu dataset publik (Kaggle: *Indonesian Abusive and Hate Speech Twitter Text*), "
        "sehingga bisa kurang akurat untuk gaya bahasa, topik, atau periode lain.\n"
        "- Label minoritas (Gender, Physical, Strong, Race, Religion) punya contoh latih sedikit; F1-nya lebih rendah dan lebih tidak stabil.\n"
        "- Konteks, sarkasme, dan kritik yang keras tetapi sah bisa salah diklasifikasikan.\n"
        "- Ini alat pembelajaran, bukan sistem moderasi. Keputusan terhadap konten atau orang harus melibatkan penilaian manusia."
    )
