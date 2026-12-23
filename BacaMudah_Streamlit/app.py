"""BacaMudah Agent V2 — inferensi memakai checkpoint IndoBERT hasil fine-tuning."""
import json
import time

import pandas as pd
import streamlit as st

from bacamudah.agent import label, run_agent
from bacamudah.data import MODEL_DIR

st.set_page_config(page_title="BacaMudah Agent", page_icon="📖", layout="wide")

metrics_file = MODEL_DIR / "metrics.json"
ready = metrics_file.is_file() and (
    (MODEL_DIR / "model.safetensors").is_file() or
    (MODEL_DIR / "model.safetensors.index.json").is_file()
) and (MODEL_DIR / "config.json").is_file()

@st.cache_resource(show_spinner=False)
def load_readability(checkpoint_revision):
    from bacamudah.models import ReadabilityModel
    return ReadabilityModel()

@st.cache_resource(show_spinner=False, max_entries=1)
def load_simplifier(mode):
    from bacamudah.models import Simplifier
    return Simplifier(mode)

EXAMPLES = {
    "— Pilih contoh teks —": "",
    "Kalimat sederhana": "Air yang dipanaskan akan berubah menjadi uap.",
    "Transformer — contoh UTS": "Implementasi arsitektur transformer memungkinkan pemodelan dependensi jarak jauh.",
    "Load balancing": "Algoritma Weighted Round Robin mendistribusikan permintaan secara siklik berdasarkan bobot relatif kapasitas komputasi server heterogen guna meminimalkan ketimpangan pembebanan.",
    "Pendidikan": "Integrasi strategi instruksional berbasis aktivitas reflektif memfasilitasi rekonstruksi pengetahuan peserta didik melalui internalisasi pengalaman pembelajaran yang kontekstual.",
}

for key, value in {
    "input_text": "", "example": "— Pilih contoh teks —", "result": None,
    "processed_input": "", "result_revision": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = value

revision = metrics_file.stat().st_mtime_ns if ready else None
if st.session_state["result_revision"] != revision:
    st.session_state["result"] = None

def select_example():
    example = EXAMPLES[st.session_state["example"]]
    if example:
        st.session_state["input_text"] = example
        st.session_state["result"] = None

def clear_all():
    st.session_state["input_text"] = ""
    st.session_state["example"] = "— Pilih contoh teks —"
    st.session_state["result"] = None
    st.session_state["processed_input"] = ""

def edit_input():
    if st.session_state["input_text"] != st.session_state["processed_input"]:
        st.session_state["result"] = None

with st.sidebar:
    st.markdown("## 📖 BacaMudah")
    st.caption("NLP Agent · Bahasa Indonesia")
    st.divider()
    st.subheader("Pengaturan inferensi")
    mode = st.selectbox("Model penyederhana", ["Cepat (0.5B)", "Kualitas (1.5B)"],
                        help="Model 0.5B lebih ringan, tetapi kualitas parafrasa bisa lebih rendah.")
    max_rounds = st.slider("Maksimal putaran", 1, 3, 1,
                           help="Satu putaran untuk mengurangi waktu. Input mudah tidak memanggil Qwen.")
    st.divider()
    st.subheader("Model keterbacaan")
    st.markdown("IndoBERT hasil fine-tuning")
    if ready:
        st.success("Checkpoint tersedia")
    else:
        st.warning("Checkpoint belum tersedia")
    st.caption("Inferensi memakai GPU CUDA jika tersedia; jika tidak, CPU.")
    st.divider()
    st.caption("Alfian Akbar Darazat · 1237050068\n\nUAS NLP A · CPMK0503")

st.title("BacaMudah Agent")
st.markdown("Sederhanakan teks akademik berbahasa Indonesia dengan verifikasi keterbacaan.")
if not ready:
    st.warning(
        "Model IndoBERT belum dilatih. Buka Train_IndoBERT_Colab.ipynb di Google Colab "
        "atau jalankan python train.py. Ekstrak checkpoint yang dihasilkan sehingga folder "
        "artifacts/indobert_readability berada di sebelah app.py, lalu refresh atau restart aplikasi."
    )

analysis_tab, evaluation_tab, about_tab = st.tabs(["Analisis teks", "Evaluasi training", "Cara kerja"])

with analysis_tab:
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Teks sumber")
        st.selectbox("Contoh teks", list(EXAMPLES), key="example", on_change=select_example)
        text = st.text_area("Kalimat atau paragraf akademik", key="input_text", height=300,
                            on_change=edit_input, placeholder="Tempel teks akademik di sini...")
        st.caption(f"{len(text.split())} kata · maksimum 512 token WordPiece")
        run_col, clear_col = st.columns([2, 1])
        with run_col:
            clicked = st.button("Analisis & sederhanakan", type="primary",
                                disabled=not ready, use_container_width=True)
        with clear_col:
            st.button("Kosongkan", on_click=clear_all, use_container_width=True)

    if clicked:
        if not text.strip():
            st.warning("Masukkan teks akademik terlebih dahulu.")
        else:
            st.session_state["result"] = None
            started = time.perf_counter()
            try:
                load_start = time.perf_counter()
                with st.spinner("Memuat checkpoint IndoBERT (jika belum tersimpan di memori)..."):
                    assessor = load_readability(revision)
                load_seconds = time.perf_counter() - load_start

                def generate(original, previous, attempt):
                    with st.spinner(f"Penyederhanaan putaran {attempt} · {mode}"):
                        return load_simplifier(mode).simplify(original, previous, attempt)

                with st.spinner("Menganalisis teks dan memverifikasi hasil..."):
                    result = run_agent(text, max_rounds, assessor.score, generate, assessor.count_tokens)
                result["device"] = str(assessor.device)
                result["mode"] = mode
                result["load_seconds"] = load_seconds
                result["total_seconds"] = time.perf_counter() - started
                st.session_state["result"] = result
                st.session_state["processed_input"] = text
                st.session_state["result_revision"] = revision
            except ValueError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error("Proses gagal. Periksa checkpoint, jaringan unduhan model, dan kapasitas perangkat.")
                with st.expander("Detail kesalahan"):
                    st.code(f"{type(exc).__name__}: {exc}")

    result = st.session_state["result"]
    with right:
        st.subheader("Hasil BacaMudah")
        if result is None:
            with st.container(border=True):
                st.info("Hasil akan tampil setelah analisis.")
                st.caption("Teks yang sudah dinilai mudah dipertahankan.")
        else:
            (st.success if result["akhir"] < 0.5 else st.warning)(result["status"])
            st.text_area("Hasil penyederhanaan", value=result["hasil"], height=300,
                         disabled=True, label_visibility="collapsed")
            st.download_button("Unduh hasil (.txt)", data=result["hasil"].encode("utf-8"),
                               file_name="hasil_bacamudah.txt", mime="text/plain",
                               use_container_width=True)
    st.divider()
    st.subheader("Penilaian keterbacaan")
    if result is None:
        st.caption("Skor, waktu pemrosesan, dan riwayat akan tampil setelah analisis.")
    else:
        a, b, c, d = st.columns(4)
        a.metric("Kelas awal", label(result["awal"]), f"{result['awal']:.1%} sulit", delta_color="off")
        b.metric("Kelas akhir", label(result["akhir"]), f"{result['akhir']:.1%} sulit", delta_color="off")
        c.metric("Putaran", len(result["trace"]) - 1)
        d.metric("Total waktu", f"{result['total_seconds']:.2f} s")
        st.caption(f"Perangkat: {result['device']} · pengaturan Qwen: {result['mode']} · akses checkpoint: {result['load_seconds']:.2f} s. "
                   "Waktu generasi pertama dapat mencakup unduhan dan pemuatan Qwen.")
        score_df = pd.DataFrame(result["trace"])
        score_df["Estimasi sulit (%)"] = score_df["skor_sulit"] * 100
        valid = score_df.dropna(subset=["Estimasi sulit (%)"])
        if len(valid) > 1:
            st.line_chart(valid.set_index("putaran")[["Estimasi sulit (%)"]])
        else:
            st.progress(float(result["akhir"]), text=f"Estimasi sulit: {result['akhir']:.1%}")
        trace = score_df[["putaran", "label", "skor_sulit", "status", "generate_s", "score_s"]].copy()
        trace["skor_sulit"] = trace["skor_sulit"].map(lambda x: "—" if pd.isna(x) else f"{x:.1%}")
        for col in ["generate_s", "score_s"]:
            trace[col] = trace[col].map(lambda x: "—" if pd.isna(x) else f"{x:.2f}")
        trace.columns = ["Putaran", "Kelas", "Estimasi sulit", "Keputusan", "Generasi (s)", "Penilaian (s)"]
        st.markdown("#### Riwayat verifikasi")
        st.dataframe(trace, hide_index=True, use_container_width=True)
        st.caption("Skor merupakan estimasi model, bukan standar keterbacaan. Bandingkan hasil dengan sumber.")

with evaluation_tab:
    st.subheader("Hasil fine-tuning IndoBERT")
    st.markdown("Training dilakukan terpisah. Di sini aplikasi membaca metrik asli dari checkpoint.")
    if not ready:
        st.info("Jalankan training dahulu untuk menampilkan grafik dan metrik aktual.")
    else:
        try:
            evaluation = json.loads(metrics_file.read_text(encoding="utf-8"))
            a, b, c, d, e = st.columns(5)
            a.metric("Latih", evaluation["train"])
            b.metric("Validasi", evaluation["validation"])
            c.metric("Uji", evaluation["test"])
            d.metric("Akurasi uji", f"{evaluation['accuracy']:.1%}")
            e.metric("Macro F1 uji", f"{evaluation['macro_f1']:.3f}")
            st.caption(f"Checkpoint epoch {evaluation['best_epoch']} · "
                       f"{evaluation['trainable_parameters']:,} parameter dilatih · "
                       f"{evaluation['seconds']:.1f} detik training/persiapan/evaluasi")
            history = pd.DataFrame(evaluation["history"]).set_index("epoch")
            l, r = st.columns(2)
            with l:
                st.markdown("#### Training loss & validation loss")
                st.line_chart(history[["train_loss", "val_loss"]])
            with r:
                st.markdown("#### Training accuracy & validation accuracy")
                st.line_chart(history[["train_accuracy", "val_accuracy"]])
            st.dataframe(history.reset_index().round(4), hide_index=True, use_container_width=True)
            st.markdown("#### Classification report — data uji")
            report = pd.DataFrame(evaluation["report"]).T
            st.dataframe(report.loc[["Mudah", "Sulit", "macro avg", "weighted avg"]].round(3),
                         use_container_width=True)
            st.markdown("#### Confusion matrix — data uji")
            matrix = pd.DataFrame(evaluation["confusion"], index=["Aktual: Mudah", "Aktual: Sulit"],
                                  columns=["Prediksi: Mudah", "Prediksi: Sulit"])
            st.dataframe(matrix, use_container_width=True)
            st.download_button("Unduh metrik training (.json)", metrics_file.read_bytes(),
                               file_name="metrics.json", mime="application/json")
        except (KeyError, ValueError, OSError) as exc:
            st.error(f"File evaluasi belum sesuai versi aplikasi: {exc}")
    st.warning("320 teks sintetis berlabel demonstrasi; hasil held-out internal belum menunjukkan validitas pada jurnal nyata.")

with about_tab:
    st.subheader("Alur kerja")
    st.markdown(
        "1. **Training offline** — Fine-tune encoder IndoBERT dan classification head. Simpan checkpoint terbaik menurut validasi.\n"
        "2. **Tokenisasi dan penilaian** — WordPiece dan checkpoint IndoBERT menghasilkan estimasi kelas mudah atau sulit.\n"
        "3. **Keputusan** — Teks mudah dikembalikan tanpa memanggil model generatif.\n"
        "4. **Penyederhanaan** — Qwen menulis ulang teks sulit dengan anggaran token adaptif.\n"
        "5. **Verifikasi** — Periksa panjang dan angka, lalu klasifikasikan kembali hasilnya.\n"
        "6. **Output** — Kembalikan kandidat yang lolos dan lebih mudah, atau teks asli."
    )
    st.markdown("**Model:** [IndoBERT](https://huggingface.co/indobenchmark/indobert-base-p1) · "
                "[Qwen 0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · "
                "[Qwen 1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)")
    st.caption("Pengecekan angka dan keterbacaan bukan jaminan semua makna dipertahankan.")
