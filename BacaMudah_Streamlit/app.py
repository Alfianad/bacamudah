"""BacaMudah Agent V4 — inferensi memakai checkpoint IndoBERT hasil fine-tuning."""
import json
import time
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from bacamudah.agent import label, run_agent
from bacamudah.data import MODEL_DIR
from bacamudah.adapter import ADAPTER_DIR, adapter_ready, adapter_url, adapter_path, resolve_adapter
from bacamudah.cloud import (local_ready, remote_config, cloud_enabled, fetch_metrics, resolve_snapshot,
                             release_config, valid_release_url, release_path, resolve_release)

st.set_page_config(page_title="BacaMudah — Penyederhanaan Teks", page_icon="📖", layout="wide",
                   initial_sidebar_state="collapsed")
stylesheet = Path(__file__).resolve().parent / "assets" / "styles.css"
if stylesheet.is_file():
    st.markdown("<style>" + stylesheet.read_text(encoding="utf-8") + "</style>", unsafe_allow_html=True)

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
revision = (4, "editorial-top", qwen_revision, source_release or ((str(metrics_file), metrics_file.stat().st_mtime_ns) if ready else None))
if st.session_state["result_revision"] != revision:
    st.session_state["result"] = None

def select_example():
    st.session_state["example"] = st.session_state["_bm_example"]
    example = EXAMPLES[st.session_state["example"]]
    if example:
        st.session_state["input_text"] = example
        st.session_state["_bm_input_text"] = example
        st.session_state["result"] = None

def clear_all():
    st.session_state["input_text"] = ""
    st.session_state["_bm_input_text"] = ""
    st.session_state["example"] = "— Pilih contoh teks —"
    st.session_state["_bm_example"] = st.session_state["example"]
    st.session_state["result"] = None
    st.session_state["processed_input"] = ""

def edit_input():
    st.session_state["input_text"] = st.session_state["_bm_input_text"]
    if st.session_state["input_text"] != st.session_state["processed_input"]:
        st.session_state["result"] = None


def page_heading(title, description):
    # Text is escaped even though these headings are currently fixed.
    st.markdown(f'<h1 class="bm-heading">{escape(title)}</h1>'
                f'<p class="bm-intro">{escape(description)}</p>', unsafe_allow_html=True)


def panel_heading(title):
    st.markdown(f'<h2 class="bm-section-heading">{escape(title)}</h2>', unsafe_allow_html=True)


def result_paper(value=None):
    if value is None:
        markup = '<div class="bm-result empty"><span>Hasil penyederhanaan akan muncul di sini setelah teks dianalisis.</span></div>'
    else:
        markup = f'<div class="bm-result" role="region" aria-label="Hasil penyederhanaan">{escape(value)}</div>'
    st.markdown(markup, unsafe_allow_html=True)


def readable_status(result):
    tone = "normal" if result["akhir"] < 0.5 else "caution"
    if result["awal"] < 0.5:
        message = "Teks sudah dinilai mudah. Versi asli dipertahankan."
    elif result["akhir"] < 0.5:
        message = "Hasil dinilai mudah oleh IndoBERT. Tetap periksa kesesuaian makna dengan teks asli."
    elif result["hasil"] != st.session_state["processed_input"]:
        message = "Versi hasil dipilih agen, tetapi masih dinilai sulit. Periksa kembali makna dan kejelasannya."
    else:
        message = "Belum ditemukan penulisan ulang yang lebih baik. Teks asli dipertahankan."
    st.markdown(f'<div class="bm-status {tone}">{escape(message)}</div>', unsafe_allow_html=True)


# Native Streamlit controls: no sidebar, no external router, no duplicated pages.
NAV_PAGES = ("Analisis teks", "Evaluasi model", "Tentang")
if st.session_state.get("bm_page") not in NAV_PAGES:
    st.session_state["bm_page"] = NAV_PAGES[0]


def select_page(destination):
    st.session_state["bm_page"] = destination


with st.container(key="bm_topnav"):
    brand_col, analysis_col, evaluation_col, about_col, settings_col = st.columns(
        [1.65, 1.05, 1.12, .77, 1.05], gap="small", vertical_alignment="center"
    )
    with brand_col:
        st.markdown('<div class="bm-brand">BacaMudah<span>.</span></div>', unsafe_allow_html=True)

    for destination, column in zip(NAV_PAGES, (analysis_col, evaluation_col, about_col)):
        with column:
            st.button(destination, key=f"bm_nav_{destination}",
                      type="primary" if st.session_state["bm_page"] == destination else "secondary",
                      use_container_width=True, on_click=select_page, args=(destination,))

    with settings_col:
        # Render the popover on every page so settings persist when navigating.
        with st.popover("Pengaturan", use_container_width=True):
            choices = ["Cepat (0.5B)"] if cloud_mode else ["Cepat (0.5B)", "Kualitas (1.5B)"]
            if qwen_ready:
                choices.insert(0, "Fine-tuned Qwen (0.5B)")
            mode_names = {"Fine-tuned Qwen (0.5B)": "Qwen terlatih (0.5B)",
                          "Cepat (0.5B)": "Qwen dasar (0.5B)",
                          "Kualitas (1.5B)": "Qwen besar (1.5B)"}
            mode = st.selectbox("Model penyederhana", choices, format_func=lambda x: mode_names[x],
                                help="Qwen terlatih menggunakan adapter LoRA. Model 1.5B memerlukan RAM lebih besar.",
                                key="bm_model")
            strategy = st.selectbox("Ketelitian", ["Hemat waktu (1 putaran)", "Seimbang (2 putaran)", "Lebih teliti (3 putaran)"],
                                    help="Jumlah maksimal percobaan Qwen. Berhenti lebih awal jika teks dinilai mudah.",
                                    key="bm_strategy")
            max_rounds = {"Hemat waktu (1 putaran)": 1, "Seimbang (2 putaran)": 2, "Lebih teliti (3 putaran)": 3}[strategy]
            if not qwen_ready:
                st.warning("Adapter hasil training belum dikonfigurasi.")
            if not ready:
                st.warning("Checkpoint IndoBERT belum tersedia.")
            elif source_release or source_repo:
                st.caption("Checkpoint keterbacaan terkonfigurasi.")
            else:
                st.caption("Checkpoint keterbacaan tersedia.")
            if cloud_mode:
                st.caption("Cloud menggunakan Qwen 0.5B pada CPU.")

    st.markdown('<div class="bm-nav-rule"></div>', unsafe_allow_html=True)

page = st.session_state["bm_page"]


if page == "Analisis teks":
    # Preserve essay text and result while users switch to evaluation/about and back.
    for widget_key, state_key in (("_bm_example", "example"), ("_bm_input_text", "input_text")):
        if widget_key not in st.session_state:
            st.session_state[widget_key] = st.session_state[state_key]
    page_heading("Sederhanakan teks akademik", "Tempel kalimat atau paragraf, lalu bandingkan hasil penulisan ulang dengan teks aslinya.")
    if not ready:
        st.warning("Checkpoint IndoBERT belum ditemukan. Konfigurasikan BACAMUDAH_CHECKPOINT_URL pada Secrets, "
                   "atau ekstrak hasil training ke artifacts/indobert_readability.")
        if remote_error:
            with st.expander("Detail koneksi checkpoint"):
                st.code(remote_error)
    elif source_release or source_repo:
        st.caption("Analisis pertama mungkin lebih lama karena model perlu diunduh dan dimuat.")

    example_col, _ = st.columns([1, 1], gap="large")
    with example_col:
        st.selectbox("Contoh teks", list(EXAMPLES), key="_bm_example", on_change=select_example)

    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            panel_heading("Teks asli")
            text = st.text_area("Teks akademik yang ingin disederhanakan", key="_bm_input_text", height=295,
                                label_visibility="collapsed", on_change=edit_input,
                                placeholder="Tempel teks yang ingin kamu pahami...")
            st.caption(f"{len(text.split())} kata · Maks. 512 token WordPiece")
            run_col, clear_col = st.columns([2, 1])
            with run_col:
                clicked = st.button("Sederhanakan teks", type="primary", disabled=not ready or not text.strip(),
                                    use_container_width=True)
            with clear_col:
                st.button("Kosongkan", on_click=clear_all, use_container_width=True)
    # Keep errors visible in the editor and never substitute a fake result.
    if clicked:
        st.session_state["result"] = None
        started = time.perf_counter()
        try:
            load_start = time.perf_counter()
            with st.spinner("Menyiapkan model keterbacaan..."):
                assessor = load_readability(revision, source_repo, source_revision, source_release)
            load_seconds = time.perf_counter() - load_start

            def generate(original, previous, attempt):
                with st.spinner(f"Menulis ulang teks · percobaan {attempt}"):
                    return load_simplifier(mode, cloud_mode, qwen_source, qwen_revision).simplify(original, previous, attempt)

            with st.spinner("Membaca dan memeriksa hasil..."):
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
            st.error("Teks belum berhasil diproses. Periksa koneksi, checkpoint, dan kapasitas perangkat.")
            with st.expander("Detail kesalahan"):
                st.code(f"{type(exc).__name__}: {exc}")

    result = st.session_state["result"]
    with right:
        with st.container(border=True):
            panel_heading("Hasil penyederhanaan")
            result_paper(result["hasil"] if result is not None else None)
            if result is not None:
                readable_status(result)
                st.download_button("Unduh teks (.txt)", data=result["hasil"].encode("utf-8"),
                                   file_name="hasil_bacamudah.txt", mime="text/plain", use_container_width=True)
            else:
                st.caption("Bandingkan hasil dengan sumber untuk memastikan maknanya tetap sama.")

    if result is not None:
        st.subheader("Perbandingan keterbacaan")
        with st.container(border=True):
            a, b, c = st.columns(3)
            a.metric("Sebelum", label(result["awal"]), f"{result['awal']:.1%} estimasi sulit", delta_color="off")
            b.metric("Sesudah", label(result["akhir"]), f"{result['akhir']:.1%} estimasi sulit", delta_color="off")
            c.metric("Waktu proses", f"{result['total_seconds']:.2f} detik")
            change = (result["awal"] - result["akhir"]) * 100
            st.caption(f"Penurunan estimasi kesulitan: {change:.1f} poin persentase. "
                       "Skor adalah perkiraan IndoBERT, bukan ukuran mutlak keterbacaan.")

        with st.expander("Detail penilaian & riwayat verifikasi"):
            st.caption(f"Metode terpilih: {result['metode']} · perangkat: {result['device']} · "
                       f"Qwen: {result['mode']} · putaran Qwen: {result['putaran_qwen']} · akses checkpoint: {result['load_seconds']:.2f} detik.")
            st.caption("Waktu awal dapat mencakup unduhan dan pemuatan model.")
            score_df = pd.DataFrame(result["trace"])
            score_df["Estimasi sulit (%)"] = score_df["skor_sulit"] * 100
            score_df["Kandidat"] = range(len(score_df))
            valid = score_df.dropna(subset=["Estimasi sulit (%)"])
            if len(valid) > 1:
                st.line_chart(valid.set_index("Kandidat")[["Estimasi sulit (%)"]])
            else:
                st.progress(float(result["akhir"]), text=f"Estimasi sulit: {result['akhir']:.1%}")
            panel_heading("Struktur teks")
            before, after = result["struktur_awal"], result["struktur_akhir"]
            a, b, c = st.columns(3)
            a.metric("Jumlah kata", after["words"], after["words"] - before["words"], delta_color="off")
            b.metric("Rata-rata kata/kalimat", f'{after["words_per_sentence"]:.1f}',
                     f'{after["words_per_sentence"] - before["words_per_sentence"]:+.1f}', delta_color="off")
            c.metric("Ungkapan formal terdeteksi", after["formal_terms"],
                     after["formal_terms"] - before["formal_terms"], delta_color="off")
            st.caption("Indikator struktur bersifat deskriptif; teks lebih pendek belum tentu lebih baik.")
            trace = score_df[["metode", "putaran", "label", "skor_sulit", "status", "generate_s", "score_s"]].copy()
            trace["skor_sulit"] = trace["skor_sulit"].map(lambda v: "—" if pd.isna(v) else f"{v:.1%}")
            for col in ["generate_s", "score_s"]:
                trace[col] = trace[col].map(lambda v: "—" if pd.isna(v) else f"{v:.2f}")
            trace.columns = ["Metode", "Putaran Qwen", "Kelas", "Estimasi sulit", "Keputusan", "Generasi (s)", "Penilaian (s)"]
            panel_heading("Riwayat verifikasi")
            st.dataframe(trace, hide_index=True, use_container_width=True)
            panel_heading("Teks kandidat")
            for item in result["trace"][1:]:
                if item.get("candidate") is not None:
                    mark = f"{item['skor_sulit']:.1%} sulit" if item["skor_sulit"] is not None else item["status"]
                    st.caption(f"{item['metode']} · Putaran {item['putaran']} · {mark}")
                    st.markdown(f'<div class="bm-candidate">{escape(item["candidate"])}</div>', unsafe_allow_html=True)

elif page == "Evaluasi model":
    page_heading("Evaluasi model", "Hasil pelatihan aktual dari checkpoint IndoBERT dan Qwen.")
    st.subheader("IndoBERT · Klasifikasi keterbacaan")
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
        st.caption("Metrik tersedia setelah checkpoint dimuat.")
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
    st.caption("Dataset V4 berisi 440 teks sintetis. Hasil di atas mengikuti checkpoint yang dimuat; belum divalidasi pada teks jurnal nyata.")
    st.divider()
    st.subheader("Qwen · Penyederhanaan teks (LoRA)")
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
        st.caption("Metrik Qwen tersedia setelah adapter hasil training dimuat.")

else:
    page_heading("Tentang BacaMudah", "Proyek UAS Pemrosesan Bahasa Alami · Teknik Informatika.")
    st.markdown("BacaMudah membantu pembaca memahami bahasa akademik melalui penulisan ulang yang lebih sederhana, tanpa sengaja mengubah gagasan sumber.")
    st.subheader("Cara kerja")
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


st.markdown('<div class="bm-footer">Alfian Akbar Darazat · UAS Pemrosesan Bahasa Alami · CPMK0503</div>', unsafe_allow_html=True)
