# BacaMudah V3 — patch peningkatan penyederhanaan

Patch untuk repository BacaMudah Agent yang sudah ter-deploy. Tidak termasuk bobot model, venv, secrets, dataset baru, atau checkpoint baru. Model IndoBERT hasil fine-tuning V2 tetap digunakan tanpa perubahan ambang 0,5.

## Cara pasang (Windows)

1. Ekstrak ZIP ke folder sementara; salin seluruh isinya ke `D:\bacamudah\BacaMudah_Streamlit` (folder yang berisi app.py), pilih Replace jika diminta. Jangan menghapus artifacts/ atau file lainnya.
2. Di PowerShell:

```powershell
cd D:\bacamudah\BacaMudah_Streamlit
..\.venv\Scripts\python.exe -m unittest discover -s tests -v
..\.venv\Scripts\python.exe -m streamlit run app.py --server.fileWatcherType none
```

3. Setelah uji lokal berhasil, hentikan server dengan Ctrl+C. Commit hanya isi subfolder proyek:

```powershell
git add app.py bacamudah/agent.py bacamudah/models.py bacamudah/lexical.py bacamudah/prompts.py tests/test_v3.py README_V3.md
git commit -m "Improve adaptive text simplification V3"
git push origin main
```

4. Buka https://bacamudah.streamlit.app/ setelah redeploy. Secrets dan GitHub Release checkpoint lama tetap digunakan. Pastikan sidebar menampilkan Strategi penyederhanaan. Jika build masih menampilkan versi lama, cek log melalui Manage app atau Reboot app.

## Algoritma

- IndoBERT menilai sumber; teks sudah mudah dikembalikan tanpa Qwen.
- Kandidat aturan kosakata dicoba tanpa model generatif. Jika IndoBERT menilainya mudah, Qwen tidak perlu dimuat.
- Jika masih sulit, Qwen menerima teks asli, kandidat terbaik yang lolos (jika ada), dan petunjuk berbeda untuk tiap putaran.
- Seimbang (2 putaran, default), Hemat waktu (1), atau Lebih teliti (3). Berhenti dini saat label Mudah; jumlah putaran maksimal bukan jumlah yang selalu dijalankan.
- Kandidat ditolak bila kosong, duplikat, terlalu panjang, angka berbeda, singkatan huruf kapital hilang, penanda negasi hilang, atau sangat pendek (risiko kehilangan fakta).
- Kandidat dipilih menurut skor IndoBERT asli; pemecah seri memakai jumlah ungkapan formal dan panjang kalimat. Ambang tetap 0,5. Jika semua kandidat masih sulit, aplikasi melaporkan itu secara jujur.
- UI menampilkan indikator struktur, kandidat yang dinilai, metode terpilih, dan jumlah putaran Qwen aktual.

## Uji manual dengan checkpoint asli

| Teks | Hal yang diperiksa |
| --- | --- |
| Air yang dipanaskan akan berubah menjadi uap. | Teks mudah tidak memanggil Qwen jika IndoBERT menilainya mudah. |
| Implementasi teknologi informasi dalam sektor pendidikan bertujuan untuk meningkatkan efektivitas dan efisiensi proses pembelajaran. | Ungkapan formal lebih mudah, makna tujuan pendidikan tidak hilang. |
| Sistem melakukan pengukuran suhu sebanyak 20 kali apabila perangkat terhubung. | Kata lebih sederhana, angka 20 dan kondisi terhubung dipertahankan. |
| Model AI tidak dapat memproses data ketika koneksi terputus. | AI dan negasi tetap ada. |
| Penurunan latensi sebesar 15% tidak selalu mengindikasikan peningkatan throughput. | Persentase, negasi dan pembedaan antara latensi dan throughput dipertahankan. |

Catat skor awal/akhir, waktu, dan penilaian makna secara manual. Jangan menganggap skor sulit sebagai ukuran keterbacaan universal: classifier awal dilatih pada data sintetis. Jika hasil tetap sulit meski dibaca manusia sudah sederhana, evaluasi dengan teks akademik nyata beserta pasangan versi mudah yang telah dianotasi, lalu pertimbangkan fine-tuning ulang. Model generatif ringan juga dapat mengubah fakta meski lolos pemeriksaan sederhana.

## Pengujian patch

23 unit test lulus (14 sebelumnya + 9 baru), dan pemeriksaan sintaks Python lulus. Unit test memakai skor/model simulasi dan aturan kosakata nyata, bukan checkpoint IndoBERT/Qwen aktual. Pengujian Streamlit dan inferensi asli perlu dilakukan pada komputer/server yang memiliki model. Model 0,5B tetap digunakan pada cloud agar penggunaan memori lebih terkendali; putaran tambahan berpotensi lebih lambat.
