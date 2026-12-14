# ==========================================================
# EXPORT MODEL FINAL UNTUK STREAMLIT  (jalankan SETELAH section 9 selesai)
# ==========================================================
import os, json, shutil, joblib, sklearn

EXPORT_DIR = f"{WORK}/streamlit_artifacts"
shutil.rmtree(EXPORT_DIR, ignore_errors=True)          # bersihkan sisa export lama
os.makedirs(EXPORT_DIR)

# 1. Model final: harus model tunggal sesuai FINAL_STRATEGY Skenario 4
assert FINAL_STRATEGY in SINGLE_MODELS, (
    f"Final Skenario 4 = {FINAL_STRATEGY} (voting). Aplikasi Streamlit saat ini hanya mendukung model tunggal.")
model_path = next((p for p in (f"{OUT4}/model_{FINAL_STRATEGY}.joblib", f"{OUT3}/model_{FINAL_STRATEGY}.joblib")
                   if os.path.exists(p)), None)
if model_path is None:                                 # model hanya ada di memori -> simpan dari memori
    pool = globals().get("best4", {}) if FINAL_STRATEGY in globals().get("best4", {}) else globals()["best"]
    joblib.dump(pool[FINAL_STRATEGY]["model_obj"], f"{EXPORT_DIR}/model_final.joblib")
else:
    shutil.copy2(model_path, f"{EXPORT_DIR}/model_final.joblib")

# 2. Vectorizer, threshold, konfigurasi, dan tabel evaluasi
need = {f"{WORK}/vectorizers.joblib": "vectorizers.joblib",
        f"{OUT5}/thresholds.json": "thresholds.json",
        f"{OUT5}/final_config.json": "final_config.json",
        f"{OUT5}/eval_f1_per_label.csv": "eval_f1_per_label.csv"}
for src, dst in need.items():
    assert os.path.exists(src), f"File belum ada: {src} (jalankan section 8 dan 9 sampai 9.4)"
    shutil.copy2(src, f"{EXPORT_DIR}/{dst}")

# 3. Cek konsistensi: threshold di file = threshold di memori, label vectorizer = LABEL_COLS
cfg = json.load(open(f"{EXPORT_DIR}/thresholds.json"))
vecs = joblib.load(f"{EXPORT_DIR}/vectorizers.joblib")
assert list(vecs["labels"]) == list(LABEL_COLS), "Urutan label vectorizer berbeda dengan LABEL_COLS"
assert cfg["components"] == [FINAL_STRATEGY], "thresholds.json bukan untuk model final ini"
assert all(abs(cfg["thresholds"][l] - float(t)) < 1e-9 for l, t in zip(LABEL_COLS, THR_FINAL)), "Threshold file != memori"
m = joblib.load(f"{EXPORT_DIR}/model_final.joblib")    # pastikan model bisa dimuat ulang dan konsisten dengan skor validation
assert abs(four_metrics(yva, apply_thr(proba_of(m, Xva), THR_FINAL))["Macro-F1"]
           - four_metrics(yva, apply_thr(Pva, THR_FINAL))["Macro-F1"]) < 1e-9, "Model hasil export beda dengan model di memori"

# 4. Catat versi library (untuk requirements.txt)
json.dump({"scikit-learn": sklearn.__version__}, open(f"{EXPORT_DIR}/versions.json", "w"))

# 5. Ringkasan + ZIP
print("FILE UNTUK STREAMLIT:")
for fn in sorted(os.listdir(EXPORT_DIR)):
    print(f"  {fn:<28} {os.path.getsize(os.path.join(EXPORT_DIR, fn)) / 1024:>10,.1f} KB")
shutil.make_archive(f"{WORK}/streamlit_artifacts", "zip", EXPORT_DIR)
print(f"\nscikit-learn di Kaggle: {sklearn.__version__}  -> samakan di requirements.txt")
print(f"Unduh: {WORK}/streamlit_artifacts.zip, ekstrak ke folder artifacts/ di samping app.py")
