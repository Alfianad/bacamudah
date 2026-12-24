# BacaMudah V4 — navbar atas dan warna asli

Pembaruan antarmuka setelah UI Refresh. Palet Streamlit asli dikembalikan: biru #2563EB, putih #FFFFFF, slate #F1F5F9 dan navy #172554. Navigasi kiri diganti navbar atas dengan halaman Analisis teks, Evaluasi model, Tentang, serta popover Pengaturan. Editor dua kolom, hasil yang dapat disalin, ringkasan keterbacaan, evaluasi training, dan riwayat kandidat tetap tersedia.

## Pasang
Ekstrak seluruh isi ZIP ke D:\bacamudah\BacaMudah_Streamlit (folder yang berisi app.py). Pilih Replace untuk app.py, assets/styles.css, .streamlit/config.toml dan README_UI.md. Jangan hapus folder lain.

```powershell
cd D:\bacamudah\BacaMudah_Streamlit
..\.venv\Scripts\python.exe -m streamlit run app.py --server.fileWatcherType none
```

Menu **Pengaturan** berada di kanan navbar atas. Di menu tersebut pengguna bisa mengganti model penyederhana dan jumlah putaran. Tidak ada perubahan model, checkpoint, dataset, dependencies atau Secrets.

## Deploy
```powershell
git add app.py assets/styles.css .streamlit/config.toml README_UI.md
git status --short
git commit -m "Restore blue theme and move navigation to top"
git push origin main
```

Refresh aplikasi setelah push; reboot jika tema belum berubah.

## Pengujian
29 unit test proyek V4 lulus. Streamlit 1.40.2 AppTest lulus untuk navigasi atas, popover, penyimpanan pilihan pengaturan, editor, pengosongan, hasil dengan simulasi model, dan halaman evaluasi dengan data fixture. Tampilan visual browser aktual dan inferensi model asli tidak dijalankan ulang dalam lingkungan pembuat patch.
