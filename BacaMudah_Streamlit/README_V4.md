# BacaMudah V4 – fine-tuning generator Qwen

## Mengatasi hasil yang tetap sulit
V3 melaporkan 2 putaran Qwen, sekitar 79 detik, tetapi hasil terbaik adalah penukaran kosakata. V4 menambahkan supervised fine-tuning Qwen 0.5B dengan LoRA. Ini tetap model kecil yang sama, namun dilatih untuk tugas penyederhanaan Bahasa Indonesia. Dataset 440 teks (220 pasangan), 308/66/66 teks atau 154/33/33 pasangan train/validation/test. 60 pasangan baru disusun sebagai contoh sintetis terkurasi, bukan anotasi manusia atas jurnal asli. Ambang IndoBERT tetap 0,5. Qwen dan IndoBERT dilatih/evaluasi pada split berpasangan yang sama; jangan gunakan data test untuk memilih checkpoint. Tidak ada jaminan output mudah atau akurasi naik sebelum pengujian model asli.

## Langkah training
1. Ekstrak ZIP V4 ke folder sementara. Buka notebook Train_BacaMudah_V4_Colab.ipynb di Google Colab.
2. Pilih GPU. Jalankan sel berurutan. Pada upload, pilih ZIP V4 utuh (bukan checkpoint lama).
3. Jalankan training Qwen terlebih dahulu dan unduh checkpoint_qwen_v4.zip.
4. Baca hasil generasi dasar vs adapter dari 12 contoh uji dan contoh independen (kalimat yang sebelumnya gagal). Periksa makna dan keterbacaan secara manual. Overlap F1 kata bukan akurasi makna atau skor keterbacaan.
5. Jalankan training IndoBERT V4 jika ingin menggunakan data tambahan untuk classifier, lalu unduh checkpoint_indobert_v4.zip. Checkpoint V2 yang lama masih kompatibel untuk uji Qwen terlebih dahulu. Jika tidak dilatih ulang, metrik IndoBERT tetap menunjuk pada V2.
6. Jangan masukkan kedua checkpoint ke git. Bobot LoRA hanya delta adapter; Qwen dasar tetap harus diunduh.

## Pasang di laptop
Copy seluruh isi ZIP proyek V4 ke D:\bacamudah\BacaMudah_Streamlit (folder berisi app.py); Replace jika perlu. Jangan hapus artifacts lama atau .venv. Ekstrak ZIP checkpoint_qwen_v4 dan, jika selesai, checkpoint_indobert_v4 ke folder yang sama. Hasil struktur:

```
BacaMudah_Streamlit/
├── app.py
├── bacamudah/
├── train_simplifier.py
├── data/keterbacaan.csv
└── artifacts/
    ├── qwen_simplifier/
    │   ├── adapter_config.json
    │   ├── adapter_model.safetensors
    │   └── training_metrics.json
    └── indobert_readability/
        ├── config.json
        ├── model.safetensors
        └── metrics.json
```

```powershell
cd D:\bacamudah\BacaMudah_Streamlit
..\.venv\Scripts\python.exe -m pip install transformers==4.51.3 peft==0.15.2
..\.venv\Scripts\python.exe -m unittest discover -s tests -v
..\.venv\Scripts\python.exe -m streamlit run app.py --server.fileWatcherType none
```

Pilih Fine-tuned Qwen (0.5B) di sidebar. Jika belum tersedia, Qwen umum masih digunakan; jangan menganggap aplikasi sudah memakai hasil training. Alternatif sementara lokal: Kualitas (1.5B), memerlukan RAM/waktu lebih banyak. Uji satu putaran dulu. Periksa hasil aktual serta kandidat yang ditolak; jangan hanya mengejar skor classifier.

## Deploy setelah pengujian
Hentikan Streamlit lokal dengan Ctrl+C. Commit sumber, **bukan checkpoint**.

```powershell
git add -- .
git status
git commit -m "Fine-tune Qwen and improve dataset V4"
git push origin main
```

Sebelum commit pastikan tidak ada ZIP checkpoint, artifacts, .venv, token atau secrets yang masuk staging. .gitignore proyek sudah menyertakan kedua nama ZIP standar.

Unggah checkpoint_qwen_v4.zip di Releases (tag v4.0) dan jika sudah melatih IndoBERT V4, unggah checkpoint_indobert_v4.zip juga. Isi Secrets di aplikasi lama:

```toml
BACAMUDAH_QWEN_ADAPTER_URL = "https://github.com/Alfianad/bacamudah/releases/download/v4.0/checkpoint_qwen_v4.zip"
# Jika classifier dilatih ulang, ganti link lama dengan link checkpoint baru:
BACAMUDAH_CHECKPOINT_URL = "https://github.com/Alfianad/bacamudah/releases/download/v4.0/checkpoint_indobert_v4.zip"
```

Jika belum melatih ulang IndoBERT, pertahankan BACAMUDAH_CHECKPOINT_URL versi V2 yang sudah bekerja. Jangan gunakan link contoh sebelum benar-benar mengunggah asset. Reboot dan pilih model Fine-tuned Qwen. Cloud masih memakai model dasar 0.5B, CPU bfloat16 dan adapter kecil; tambahan waktu unduh/load mungkin terjadi. Tidak ada jaminan lebih cepat atau muat pada batas resource Cloud sampai diuji.

## Verifikasi
29 pengujian unit lulus dan sintaks Python/notebook lulus. Pengujian dilakukan tanpa model aktual/GPU/Streamlit; training dan hasil nyata perlu dilakukan di Colab dan laptop/server. Model baru tidak dibuat atau diuji di lingkungan pembuat patch. Pastikan keluaran versi fine-tuning lebih baik lewat tabel hasil base vs adapter, dan bandingkan dengan sumber, bukan hanya label Mudah.
