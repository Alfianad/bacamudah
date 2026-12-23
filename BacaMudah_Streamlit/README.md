# BacaMudah Agent V2 — Streamlit + fine-tuning IndoBERT

UAS NLP A (CPMK0503) · Alfian Akbar Darazat · 1237050068

## Migrasi versi lama (Windows)

1. Tutup Streamlit dengan **Ctrl+C** dari terminal.
2. Ekstrak ZIP V2. Salin isi folder `BacaMudah_Streamlit` V2 ke folder yang sama dengan `app.py` versi lama (overwrite file proyek). Pertahankan folder `.venv` lama, jangan hapus. Cadangkan perubahan kode pribadi bila ada.
3. Buka terminal di folder tersebut. Jika sudah berhasil menjalankan V1 dengan venv, gunakan interpreter venv yang sama. Versi PyTorch 2.7.1 CPU yang sebelumnya digunakan dapat dipertahankan. Jangan instal ulang paket jika sudah kompatibel.

```powershell
.\.venv\Scripts\python.exe -m pip check
```

Jika belum ada venv, gunakan Python 3.10–3.12 dan buat satu kali:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --timeout 300 --retries 10
```

Jika venv sudah ada tetapi dependensi proyek belum lengkap, jalankan perintah instalasi saja. Tidak perlu mengaktifkan venv lewat Activate.ps1.

## 1. Training di Google Colab (disarankan)

1. Ekstrak ZIP V2 dan buka `Train_IndoBERT_Colab.ipynb` dari folder proyek di [Google Colab](https://colab.research.google.com/).
2. Pilih runtime GPU (misalnya T4 jika tersedia). Jalankan sel berurutan.
3. Saat diminta unggah **ZIP V2 asli** (bukan folder .venv atau ZIP versi lama).
4. Notebook menjalankan `train.py`, menampilkan training loss, validation loss, accuracy, macro F1, grafik dan confusion matrix dari hasil nyata.
5. Sel terakhir mengunduh `checkpoint_indobert.zip`, yang berisi `artifacts/indobert_readability/`. Ekstrak ZIP hasil training ke folder Windows yang berisi `app.py`, sehingga jalurnya seperti di bawah.

Training menggunakan GPU bila tersedia, empat epoch, batch ukuran delapan, learning rate 2e-5, dan membekukan embedding serta delapan blok encoder awal. Empat blok terakhir, pooler dan classification head dilatih. Ini adalah **partial fine-tuning** yang benar-benar memperbarui parameter encoder. Jika ingin full fine-tuning, ubah `--freeze-layers 8` menjadi `--freeze-layers 0`; kebutuhan komputasinya meningkat.

### Alternatif: training lokal

Dari folder proyek:

```powershell
.\.venv\Scripts\python.exe -u train.py --epochs 4 --batch-size 8 --freeze-layers 8
```

Training CPU dapat berjalan cukup lama. Pilih Colab jika tersedia. Saat download model pertama kali koneksi internet diperlukan. Checkpoint penuh IndoBERT dapat berukuran ratusan MB.

## 2. Jalankan Streamlit

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.fileWatcherType none
```

Aplikasi dapat dibuka sebelum training selesai, tetapi tombol analisis dinonaktifkan sampai checkpoint tersedia. Tidak ada training di dalam Streamlit dan tidak ada classifier acak yang menggantikan checkpoint.

Struktur minimum setelah training:

```text
BacaMudah_Streamlit/
├── app.py
├── train.py
├── Train_IndoBERT_Colab.ipynb
├── requirements.txt
├── bacamudah/
│   ├── agent.py
│   ├── data.py
│   └── models.py
├── data/
│   └── keterbacaan.csv
└── artifacts/
    └── indobert_readability/
        ├── config.json
        ├── model.safetensors
        ├── vocab.txt
        ├── tokenizer_config.json
        ├── special_tokens_map.json
        ├── metrics.json
        ├── training_history.csv
        ├── test_predictions.csv
        └── splits.csv
```

## 3. Optimisasi inferensi

- Model klasifikasi disimpan dan dimuat dari checkpoint, tanpa menghitung embedding seluruh dataset atau melatih Logistic Regression saat aplikasi berjalan.
- Mode cepat memakai **Qwen2.5-0.5B-Instruct** (default). Mode kualitas memakai Qwen2.5-1.5B-Instruct jika dibutuhkan. Model kecil dapat menghasilkan parafrasa kurang akurat.
- Qwen dimuat hanya untuk input yang dinilai sulit dan disimpan sebagai resource cache. Mengganti model dapat memicu pemuatan model kembali.
- Default satu putaran, dapat ditingkatkan sampai tiga. Teks mudah melewati proses generatif.
- Generasi greedy, KV cache aktif, panjang maksimum token keluaran disesuaikan dengan panjang sumber. Jika model mencapai batas token sebelum selesai, kandidat ditolak untuk menghindari teks terpotong.
- GPU CUDA otomatis digunakan jika tersedia dalam instalasi PyTorch. Jika memakai PyTorch CPU-only, seluruh model berjalan di CPU. Inferensi CPU masih dapat lambat, terutama unduhan/pemuatan awal. Tidak ada benchmark aktual sebelum model dijalankan.
- UI mencatat waktu penilaian, waktu generasi (termasuk muat model pertama bila diperlukan), dan total waktu.

## 4. Dataset dan metodologi

Dataset berisi 160 pasangan (320 contoh) teks bahasa Indonesia, 160 mudah dan 160 sulit. 48 pasangan asli dipertahankan, 112 pasangan sintetis baru ditambahkan. Topik informatika, sains, pendidikan, ekonomi, dan sosial. Label 0 = mudah, 1 = sulit. CSV memiliki kolom asal (sintetis_v1/v2).

Pemisahan data stratifikasi domain berdasarkan ID pasangan, dengan seed 42:

- Latih: 224 contoh (112 pasangan).
- Validasi: 48 contoh (24 pasangan).
- Uji: 48 contoh (24 pasangan).

Versi mudah dan sulit dari pasangan yang sama tidak boleh tersebar ke split lain. Checkpoint dipilih menurut macro F1 validasi (validation loss sebagai pemecah seri). Data uji baru dievaluasi sekali pada checkpoint terbaik. Dataset masih kecil, sintetis, dan belum pernah divalidasi ahli; konsep sejenis bisa muncul pada pasangan berbeda. Nilai hasil uji internal tidak otomatis membuktikan kemampuan pada jurnal asli.

## 5. Pengujian kode

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tes agent memakai mock generator dan skor; tes dataset memeriksa split dan keseimbangan. Pengujian ini tidak menggantikan training dan inferensi aktual.

Referensi model: [IndoBERT](https://huggingface.co/indobenchmark/indobert-base-p1), [Qwen 0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), [Qwen 1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).
