"""BacaMudah Agent V4 — inferensi memakai checkpoint IndoBERT hasil fine-tuning."""
import json
import time

import pandas as pd
import streamlit as st

from bacamudah.agent import label, run_agent
from bacamudah.data import MODEL_DIR
from bacamudah.adapter import ADAPTER_DIR, adapter_ready, adapter_url, adapter_path, resolve_adapter
from bacamudah.cloud import (local_ready, remote_config, cloud_enabled, fetch_metrics, resolve_snapshot,
                             release_config, valid_release_url, release_path, resolve_release)

st.set_page_config(page_title="BacaMudah Agent", page_icon="📖", layout="wide")

repo_id, remote_revision = remote_config()
release_url = release_config()
cloud_mode = cloud_enabled()
qwen_release = adapter_url()
qwen_ready = adapter_ready() or bool(qwen_release and valid_release_url(qwen_release))
qwen_source = "" if adapter_ready() else qwen_release
remote_error = None

@st.cache_data(show_spinner=False, ttl=300)
def remote_metrics_path(repo, rev):
    return str(fetch_metrics(repo, rev))

metrics_file = MODEL_DIR / "metrics.json"
ready = local_ready()
source_repo = ""
source_revision = ""
source_release = ""
if not ready and release_url:
    if valid_release_url(release_url):
        source_release = release_url
        ready = True
        metrics_file = release_path(release_url) / "metrics.json"
    else:
        remote_error = "URL harus berupa link langsung asset ZIP dari GitHub Releases."
if not ready and repo_id:
    try:
        from pathlib import Path
        metrics_file = Path(remote_metrics_path(repo_id, remote_revision))
        ready = metrics_file.is_file()
        source_repo, source_revision = repo_id, remote_revision
    except Exception as exc:
        remote_error = f"{type(exc).__name__}: {exc}"

@st.cache_resource(show_spinner=False, max_entries=1)
def load_readability(checkpoint_revision, repo, rev, release):
    from bacamudah.models import ReadabilityModel
    model_dir = resolve_release(release) if release else (resolve_snapshot(repo, rev) if repo else MODEL_DIR)
    return ReadabilityModel(model_dir, low_memory=cloud_mode)

@st.cache_resource(show_spinner=False, max_entries=1)
def load_simplifier(mode, low_memory, adapter_source, adapter_revision):
    from bacamudah.models import Simplifier
    adapter_dir = resolve_adapter(adapter_source) if mode == "Fine-tuned Qwen (0.5B)" else None
    return Simplifier(mode, low_memory=low_memory, adapter_dir=adapter_dir)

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

qwen_revision = qwen_source or ((ADAPTER_DIR / "adapter_model.safetensors").stat().st_mtime_ns if adapter_ready() else None)
revision = (4, qwen_revision, source_release or ((str(metrics_file), metrics_file.stat().st_mtime_ns) if ready else None))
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
    choices = ["Cepat (0.5B)"] if cloud_mode else ["Cepat (0.5B)", "Kualitas (1.5B)"]
    if qwen_ready:
        choices.insert(0, "Fine-tuned Qwen (0.5B)")
    mode = st.selectbox("Model penyederhana", choices,
                        help="Fine-tuned Qwen memakai adapter hasil training khusus. 1.5B memerlukan RAM lebih besar.")
    if qwen_ready:
        st.success("Adapter Qwen tersedia / dikonfigurasi")
    else:
        st.warning("Qwen masih model umum. Latih adapter lewat notebook V4 untuk model khusus.")
    strategy = st.selectbox("Strategi penyederhanaan", ["Hemat waktu (1 putaran)", "Seimbang (2 putaran)", "Lebih teliti (3 putaran)"],
                            help="Jumlah maksimum percobaan Qwen. Berhenti lebih awal saat IndoBERT menilai hasil mudah.")
    max_rounds = {"Hemat waktu (1 putaran)": 1, "Seimbang (2 putaran)": 2, "Lebih teliti (3 putaran)": 3}[strategy]
    st.caption("Aturan kosakata dicoba dulu; Qwen digunakan hanya jika masih diperlukan.")
    if cloud_mode:
        st.caption("Mode cloud memakai Qwen 0.5B. Putaran tambahan dapat menambah waktu.")
    st.divider()
    st.subheader("Model keterbacaan")
    st.markdown("IndoBERT hasil fine-tuning")
    if ready:
        st.success("URL checkpoint Release dikonfigurasi" if source_release else ("Metadata checkpoint Hub tersedia" if source_repo else "Checkpoint tersedia"))
    else:
        st.warning("Checkpoint belum tersedia")
    st.caption("Mode cloud memakai CPU dan bobot bfloat16." if cloud_mode else "Inferensi memakai GPU CUDA jika tersedia; jika tidak, CPU.")
    st.divider()
    st.caption("Alfian Akbar Darazat\n\nUAS NLP A · CPMK0503")

st.title("BacaMudah Agent")
st.markdown("Sederhanakan teks akademik berbahasa Indonesia dengan verifikasi keterbacaan.")
if not ready:
    st.warning(
        "Checkpoint belum ditemukan. Untuk deploy, isi BACAMUDAH_CHECKPOINT_URL pada Secrets Streamlit dengan link GitHub Release ZIP, atau BACAMUDAH_MODEL_REPO dengan model Hugging Face. Untuk lokal, "
        "ekstrak checkpoint ke artifacts/indobert_readability di sebelah app.py."
    )
    if remote_error:
        with st.expander("Detail koneksi checkpoint"):
            st.code(remote_error)
elif source_release or source_repo:
    st.caption("Checkpoint diunduh saat pertama dibutuhkan; proses awal dapat memerlukan waktu.")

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
                    assessor = load_readability(revision, source_repo, source_revision, source_release)
                load_seconds = time.perf_counter() - load_start

                def generate(original, previous, attempt):
                    with st.spinner(f"Penyederhanaan putaran {attempt} · {mode}"):
                        return load_simplifier(mode, cloud_mode, qwen_source, qwen_revision).simplify(original, previous, attempt)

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
                st.caption("Teks mudah dipertahankan. Untuk teks sulit, agen mencoba aturan kosakata dan perbaikan adaptif.")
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
        c.metric("Putaran Qwen", result["putaran_qwen"])
        d.metric("Total waktu", f"{result['total_seconds']:.2f} s")
        st.caption(f"Perubahan estimasi sulit: {(result['awal'] - result['akhir']) * 100:+.1f} poin persentase (penurunan bernilai positif).")
        st.caption(f"Metode terpilih: {result['metode']} · Perangkat: {result['device']} · pengaturan Qwen: {result['mode']} · akses checkpoint: {result['load_seconds']:.2f} s. "
                   "Waktu generasi pertama dapat mencakup unduhan dan pemuatan Qwen.")
        score_df = pd.DataFrame(result["trace"])
        score_df["Estimasi sulit (%)"] = score_df["skor_sulit"] * 100
        score_df["Kandidat"] = range(len(score_df))
        valid = score_df.dropna(subset=["Estimasi sulit (%)"])
        if len(valid) > 1:
            st.line_chart(valid.set_index("Kandidat")[["Estimasi sulit (%)"]])
        else:
            st.progress(float(result["akhir"]), text=f"Estimasi sulit: {result['akhir']:.1%}")
        trace = score_df[["metode", "putaran", "label", "skor_sulit", "status", "generate_s", "score_s"]].copy()
        trace["skor_sulit"] = trace["skor_sulit"].map(lambda x: "—" if pd.isna(x) else f"{x:.1%}")
        for col in ["generate_s", "score_s"]:
            trace[col] = trace[col].map(lambda x: "—" if pd.isna(x) else f"{x:.2f}")
        trace.columns = ["Metode", "Putaran Qwen", "Kelas", "Estimasi sulit", "Keputusan", "Generasi (s)", "Penilaian (s)"]
        st.markdown("#### Perbandingan struktur teks")
        before, after = result["struktur_awal"], result["struktur_akhir"]
        a, b, c = st.columns(3)
        a.metric("Jumlah kata", after["words"], after["words"] - before["words"], delta_color="off")
        b.metric("Rata-rata kata/kalimat", f'{after["words_per_sentence"]:.1f}',
                 f'{after["words_per_sentence"] - before["words_per_sentence"]:+.1f}', delta_color="off")
        c.metric("Ungkapan formal terdeteksi", after["formal_terms"],
                 after["formal_terms"] - before["formal_terms"], delta_color="off")
        st.caption("Indikator struktur bersifat deskriptif; jumlah kata lebih sedikit tidak otomatis berarti makna lebih baik.")
        st.markdown("#### Riwayat verifikasi")
        st.dataframe(trace, hide_index=True, use_container_width=True)
        with st.expander("Lihat teks tiap kandidat (termasuk yang ditolak)"):
            for item in result["trace"][1:]:
                if item.get("candidate") is not None:
                    mark = f"{item['skor_sulit']:.1%} sulit" if item["skor_sulit"] is not None else item["status"]
                    st.markdown(f"**{item['metode']} · Putaran {item['putaran']} · {mark}**")
                    st.text(item["candidate"])
        st.caption("Skor merupakan estimasi model, bukan standar keterbacaan. Bandingkan hasil dengan sumber.")

with evaluation_tab:
    st.subheader("Hasil fine-tuning IndoBERT")
    st.markdown("Training dilakukan terpisah. Di sini aplikasi membaca metrik asli dari checkpoint.")
    if source_release and not metrics_file.is_file():
        if st.button("Unduh checkpoint & tampilkan evaluasi"):
            try:
                with st.spinner("Mengunduh ZIP checkpoint dari GitHub Release..."):
                    metrics_file = resolve_release(source_release) / "metrics.json"
            except Exception as exc:
                st.error("Checkpoint gagal diunduh. Periksa link Release publik.")
                with st.expander("Detail kesalahan"):
                    st.code(f"{type(exc).__name__}: {exc}")
    if not metrics_file.is_file():
        st.info("Metrik tersedia setelah checkpoint dimuat.")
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
    st.warning("Dataset proyek V4 berisi 440 teks sintetis. Angka pada tabel di atas mengikuti checkpoint yang benar-benar dimuat (V2 atau V4); belum ada validasi ilmiah pada teks jurnal nyata.")
    st.divider()
    st.subheader("Fine-tuning Qwen (LoRA)")
    qwen_metrics = (adapter_path(qwen_source) if qwen_source else ADAPTER_DIR) / "training_metrics.json"
    if qwen_source and not qwen_metrics.is_file():
        if st.button("Unduh adapter Qwen & tampilkan evaluasi"):
            try:
                with st.spinner("Mengunduh adapter Qwen..."):
                    qwen_metrics = resolve_adapter(qwen_source) / "training_metrics.json"
            except Exception as exc:
                st.error(f"Adapter gagal dimuat: {exc}")
    if qwen_metrics.is_file():
        try:
            qm = json.loads(qwen_metrics.read_text(encoding="utf-8"))
            a,b,c,d = st.columns(4)
            a.metric("Pasangan latih", qm["train_pairs"])
            b.metric("Pasangan validasi", qm["validation_pairs"])
            c.metric("Pasangan uji", qm["test_pairs"])
            d.metric("Test loss", f'{qm["test_loss"]:.3f}')
            st.line_chart(pd.DataFrame(qm["history"]).set_index("epoch")[["train_loss","val_loss"]])
            st.caption("Perbandingan model dasar vs adapter pada contoh uji yang sama. Overlap kata bukan ukuran kebenaran makna.")
            comparison = pd.DataFrame({
                "Model": ["Qwen dasar","Qwen fine-tuned"],
                "Overlap F1 kata": [qm["base_reference_overlap"],qm["adapter_reference_overlap"]],
                "Angka dipertahankan": [qm["base_number_preservation"],qm["adapter_number_preservation"]],
            })
            st.dataframe(comparison,hide_index=True,use_container_width=True)
            challenge = qwen_metrics.parent/"challenge_generation.csv"
            if challenge.is_file():
                st.markdown("**Contoh independen (bukan data training)**")
                st.dataframe(pd.read_csv(challenge),hide_index=True,use_container_width=True)
            predictions = qwen_metrics.parent/"test_generations.csv"
            if predictions.is_file():
                st.dataframe(pd.read_csv(predictions)[["source","target","base_output","adapter_output"]],hide_index=True)
                st.download_button("Unduh perbandingan hasil Qwen (.csv)",predictions.read_bytes(),"test_generations.csv","text/csv")
        except (KeyError,ValueError,OSError) as exc:
            st.error(f"Metrik Qwen tidak dapat dibaca: {exc}")
    else:
        st.info("Latih Qwen di notebook V4 untuk menghasilkan adapter dan metrik asli.")

with about_tab:
    st.subheader("Alur kerja")
    st.markdown(
        "1. **Training offline** — Fine-tune encoder IndoBERT dan classification head. Simpan checkpoint terbaik menurut validasi.\n"
        "2. **Tokenisasi dan penilaian** — WordPiece dan checkpoint IndoBERT menghasilkan estimasi kelas mudah atau sulit.\n"
        "3. **Keputusan** — Teks mudah dikembalikan tanpa memanggil model generatif.\n"
        "4. **Penyederhanaan hibrida** — Aturan kosakata dicoba terlebih dahulu; Qwen memperbaiki dengan strategi berbeda jika masih dinilai sulit.\n"
        "5. **Verifikasi** — Periksa panjang, angka, singkatan, dan penanda negasi; tolak duplikasi, kemudian klasifikasikan kembali hasilnya.\n"
        "6. **Output** — Pilih kandidat terbaik, berhenti ketika dinilai mudah, atau tampilkan status jujur jika hasil tetap sulit."
    )
    st.markdown("**Model:** [IndoBERT](https://huggingface.co/indobenchmark/indobert-base-p1) · "
                "[Qwen 0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · "
                "[Qwen 1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)")
    st.caption("Pengecekan angka, singkatan, negasi, dan keterbacaan bukan jaminan semua makna dipertahankan.")
