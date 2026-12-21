# Panduan Lengkap Status Proyek & Penjelasan Kode `IG-NAFNet-LLIE`

Dokumen ini merangkum posisi proyek UAS Deep Learning (`IG-NAFNet-LLIE`) saat ini, hasil eksperimen terverifikasi, cara menjalankan demo di Windows lokal, alur keterhubungan **Kaggle GPU - GitHub - Lokal**, serta fungsi dan tujuan lengkap setiap file kode yang ada di repositori.

Repositori Resmi: https://github.com/rakaalpiansyah/IG-NAFNet-LLIE  
Tag Rilis Terbaru: `v1.2-uas-final` (commit `17fa23c` di branch `main`)

---

## 1. Posisi Proyek Saat Ini (Sudah Sampai Mana)

Secara teknis, seluruh bagian inti proyek UAS sudah selesai dikerjakan dan diverifikasi:

1. **Basis Kode & Pelatihan Penuh 5 Skenario (`E1` sampai `E5`)**:
   - Kelima skenario model telah dilatih penuh di Kaggle GPU hingga `150` epoch (`E1` `50` epoch sesuai protokol non-reference) menggunakan split deterministik `435` train / `50` validasi dan diuji sekali pada `eval15`.
   - Branch arsip [week-13-implementation](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE) (`v1.0-week13-ts`) dan `week-14-evaluation` (`v1.1-week14-eval`) tersimpan utuh di GitHub.
2. **Evaluasi Dunia Nyata Tanpa Referensi (`NIQE` 40 Citra Unpaired)**:
   - Sebanyak `40` citra gelap dunia nyata tanpa pasangan *ground truth* dikurasi dari benchmark standar literatur (`24 DICM`, `9 LIME`, `5 ExDark`, `2 NPE`) dalam `4` kategori (`12 indoor_low`, `12 outdoor_night`, `8 texture_detail`, `8 hard_highlight`), dibersihkan EXIF, lalu dievaluasi nyata memakai `pyiqa` pada bobot `E1` sampai `E5` ([unpaired_niqe_manifest.json](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/assets/week14/unpaired_niqe_manifest.json)).
3. **Aplikasi Demo Interaktif (`Optical Darkroom Studio`)**:
   - Aplikasi Streamlit di [app.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/app.py) telah selesai dengan komparator 60 FPS (`Tirai Drag`, `Berdampingan`, `Loupe Zoom 3x`), `5` skenario cerita ablasi proyek, matriks perbandingan langsung `E1` sampai `E5`, tabel/grafik ablasi, `4` preset offline, dan pengunggah foto bebas.
4. **Pengujian Otomatis & Penutupan Issue**:
   - Sebanyak `52` unit test di folder `tests/` lolos `100%` lewat `pytest`, audit antarmuka `impeccable` menghasilkan `0` pelanggaran, dan seluruh `18` GitHub Issues (`#1` sampai `#18`) sudah ditutup (`0` issue terbuka).

### Ringkasan Hasil Kuantitatif Utama

| Kode | Model & Konfigurasi Loss | Epoch | Params (M) | FLOPs (G) | Latency GPU (ms) | PSNR `eval15` (dB) | SSIM `eval15` | LPIPS `eval15` | NIQE Unpaired (40) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E1** | `ZeroDCE` (Non-reference) | 50 | `0.0794` | `5.1905` | `11.431` | `13.3858` | `0.4612` | `0.5824` | `4.9887` |
| **E2** | `NAFNet-w32` (`L1` RGB) | 150 | `3.0846` | `8.4855` | `31.250` | `20.5158` | `0.7670` | `0.2454` | `3.7380` |
| **E3** | `Retinexformer` (`L1` RGB) | 150 | `1.3083` | `12.4560` | `41.293` | `20.6750` | `0.7687` | `0.2293` | `3.7484` |
| **E4** | `IG-NAFNet` (`Charbonnier` RGB) | 150 | `3.2293` | `9.6263` | `34.113` | `20.5731` | `0.7671` | `0.2450` | **`3.6855`** |
| **E5** | **`IG-NAFNet` (`YCbCr Decoupled`)** | 150 | `3.2293` | `9.6263` | `39.678` | **`20.7185`** | **`0.7921`** | **`0.2167`** | `3.7862` |

Catatan: pada uji `NIQE` (`40` citra dunia nyata, makin rendah makin alami), input gelap mentah sebelum restorasi memiliki rata-rata `NIQE = 4.2090`.

### Sisa Kecil Sebelum Sidang / Pengumpulan Akhir
1. Mengisi identitas resmi kelompok (`[Nomor Kelompok]`, 4 nama dan NIM anggota, serta nama dosen pengampu) pada dokumen laporan Minggu 11 sampai Minggu 14 ([Minggu_14_Hasil_Eksperimen_dan_Analisis.md](file:///d:/semester7/DeepLearning/UAS/Minggu_14_Hasil_Eksperimen_dan_Analisis.md)).
2. Opsional membuat slide presentasi hasil akhir UAS penuh (`.pptx`) jika dosen meminta slide pasca-eksperimen di luar Pitch Deck 5 slide Minggu 12 ([Minggu_12_Pitch_Deck_Proyek_IG_NAFNet.pptx](file:///d:/semester7/DeepLearning/UAS/Minggu_12_Pitch_Deck_Proyek_IG_NAFNet.pptx)).
3. Opsional menyetor 40 foto kamera smartphone tim sendiri jika tim ingin memotret ulang di luar kurasi benchmark publik, lalu menjalankan ulang skrip pra-proses dan benchmark `NIQE` yang sudah tersedia.

---

## 2. Cara Menjalankan di Laptop Lokal (Windows)

Selalu masuk terlebih dahulu ke folder repositori [IG-NAFNet-LLIE](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE) agar pengaturan tema [.streamlit/config.toml](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/.streamlit/config.toml) serta lokasi bobot `outputs/minggu14/` terbaca otomatis.

Karena kebijakan Windows Smart App Control dapat memblokir file wrapper `streamlit.exe` atau `pytest.exe`, jalankan selalu melalui `python -m`:

```powershell
cd d:\semester7\DeepLearning\UAS\IG-NAFNet-LLIE

# Menjalankan aplikasi demo web Streamlit (buka http://localhost:8501)
.\.venv\Scripts\python.exe -m streamlit run app.py

# Menjalankan seluruh 52 unit test verifikasi kode
.\.venv\Scripts\python.exe -m pytest -v
```

Jika environment `.venv` sudah aktif di prompt terminal (`(.venv)` sudah muncul di kiri), cukup ketik `python -m streamlit run app.py` atau `python -m pytest -v`.

Catatan penting untuk laptop rekan tim yang baru melakukan `git clone`: file bobot `.pth` tidak disimpan di GitHub karena ukurannya besar dan diblokir [.gitignore](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/.gitignore). Rekan tim perlu menyalin folder `outputs/minggu14/` (berisi 5 file `best.pth`) secara terpisah ke dalam folder repositori masing-masing agar fitur inferensi model berjalan aktif.

---

## 3. Gambaran Besar: Keterhubungan Kaggle GPU, GitHub, dan Lokal

Proyek ini memakai arsitektur **Single Source of Truth**: seluruh definisi model, loss, loader data, dan metrik ditulis sebagai modul Python bersih di repositori GitHub, bukan ditanam di dalam sel notebook.

- **Di Kaggle GPU**: berperan sebagai mesin latih berat (*compute engine*) GPU `T4` / `P100`. Notebook Kaggle hanya meng-clone repo GitHub, memverifikasi kode lewat `pytest`, lalu memanggil `train.py` dan `evaluate.py`. Hasil pelatihan berupa `best.pth`, `history.csv`, dan `metrics.json` diunduh ke laptop lokal.
- **Di GitHub**: berperan sebagai pusat sinkronisasi kode, skrip pengujian, dokumentasi, grafik hasil, dan manajemen pekerjaan berbasis PR/Issues.
- **Di Laptop Lokal**: berperan sebagai lingkungan pengembangan modul Python, tempat penyimpanan bobot terlatih `outputs/minggu14/`, eksekusi benchmark `NIQE` tanpa referensi pada 40 citra dunia nyata, pembuatan grafik 300 DPI, pengujian `52` unit test, serta host aplikasi demo Streamlit saat presentasi.

---

## 4. Rincian Lengkap File Kode (Fungsi & Tujuannya)

### A. Runner Khusus Kaggle GPU (`notebooks/`)

- [notebooks/run_kaggle.ipynb](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/notebooks/run_kaggle.ipynb)
  - **Fungsi**: Notebook tipis berisi tepat `4` cell kode (`clone/pull` + cek GPU, instal `lpips/thop/pyiqa` + `pytest` + kunci split LOL-v1, eksekusi `train.py --resume auto` untuk skenario pilihan, serta pratinjau kurva & ringkasan file hasil).
  - **Tujuan**: Memisahkan eksekusi GPU Kaggle dari logika arsitektur model. Jika ada perbaikan kode di lokal dan di-push ke GitHub, sisi Kaggle cukup menjalankan ulang notebook untuk menarik kode terbaru tanpa menyalin-tempel blok kode model panjang.

---

### B. Kode Inti Pelatihan & Evaluasi (Dipakai Bersama Kaggle & Lokal)

#### 1. Folder `configs/` dan `splits/`
- [configs/e1_zero_dce.yaml](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/configs/e1_zero_dce.yaml) sampai [configs/e5_ig_nafnet_ycbcr.yaml](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/configs/e5_ig_nafnet_ycbcr.yaml)
  - **Fungsi**: Menyimpan seluruh konfigurasi terkunci per eksperimen (`experiment_name`, parameter model `width=32`, `enc_blk_nums=[2,2,4]`, `patch_size=128`, `batch_size=8`, jenis optimizer, `lr`, `epochs`, serta komposisi bobot loss).
  - **Tujuan**: Menjamin perbandingan studi ablasi dari `E1` hingga `E5` adil, transparan, dan mudah direplikasi ulang tanpa perubahan angka tersembunyi di dalam skrip Python.
- [splits/lol_v1_split.json](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/splits/lol_v1_split.json)
  - **Fungsi**: Berkas daftar nama gambar permanen yang memecah folder `our485/` LOL-v1 menjadi tepat `435` pasang latih dan `50` pasang validasi memakai `seed=42`.
  - **Tujuan**: Mencegah kebocoran data (*data leakage*) antar skenario sehingga `E1` sampai `E5` diadu di pembagian data yang identik sementara `eval15` tetap terisolasi.

#### 2. Folder `data/`
- [data/lol_dataset.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/data/lol_dataset.py)
  - **Fungsi**: Memuat pasangan citra gelap dan terang LOL-v1, melakukan pemotongan patch acak `128 x 128` dan augmentasi flip/rotasi saat training, menyediakan `pad_to_multiple` / `unpad_tensor` (agar tinggi/lebar gambar selalu kelipatan `8`), serta mengunci split `test` (`eval15`) agar gagal dibuka jika flag `allow_test=True` belum diberikan.
  - **Tujuan**: Menyalurkan tensor gambar yang bersih ke loop training sekaligus memaksa disiplin pemisahan data uji akhir.
- [data/sidd_dataset.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/data/sidd_dataset.py)
  - **Fungsi**: Menyediakan `UnpairedImageDataset` (membaca folder foto dunia nyata tanpa pasangan target untuk evaluasi `NIQE`) serta `SIDDDataset` (membaca blok `.mat` v7.3 atau pasangan folder PNG `noisy`/`gt`).
  - **Tujuan**: Mendukung pengujian tanpa referensi di dunia nyata maupun validasi struktur kode dataset denoising umum secara modular.

#### 3. Folder `models/`
- [models/ig_nafnet.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/models/ig_nafnet.py)
  - **Fungsi**: Mendefinisikan arsitektur model usulan `IG_NAFNet`. Di dalamnya terdapat:
    - `IlluminationEstimator`: mengolah input RGB + rata-rata kanal cahaya menjadi estimasi citra terang awal (`I_lu`) dan fitur spasi prior (`L_prior`).
    - `IlluminationGate`: memproyeksikan `L_prior` menjadi faktor skala `gamma` dan geseran `beta` untuk memodulasi setiap blok `IG_NAFBlock` di dalam U-Net, dengan inisialisasi nol (`zeros_`) agar awal pelatihan berjalan stabil seperti NAFNet standar.
    - `SimpleGate` dan `SCA`: mekanisme gerbang perkalian antar-kanal dan atensi kanal ringan tanpa aktivasi berat ataupun *self-attention* matriks kuadratik.
  - **Tujuan**: Memberikan model restorasi yang peka terhadap area gelap ekstrem sambil menekan konsumsi komputasi agar tetap ringan di bawah Transformer.
- [models/baselines/zero_dce.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/models/baselines/zero_dce.py), [models/baselines/nafnet.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/models/baselines/nafnet.py), [models/baselines/retinexformer.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/models/baselines/retinexformer.py)
  - **Fungsi**: Implementasi kode 3 pembanding resmi proyek: `ZeroDCE` (`E1`, penyesuai kurva cahaya tanpa filter denoiser), `NAFNet` (`E2`, U-Net tanpa cabang pemandu cahaya `IG`), dan `Retinexformer` (`E3`, pembanding *Transformer* berpandu cahaya).
  - **Tujuan**: Membuktikan kontribusi tiap komponen secara terukur lewat perbandingan adil dalam satu basis kode yang sama.
- [models/__init__.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/models/__init__.py)
  - **Fungsi**: Menyediakan kontrak pemanggilan terpadu `build_model(cfg)`, `load_model(cfg, ckpt_path)`, dan `enhance_image(model, tensor, pad_mod=8)` yang otomatis menambah dan memotong padding ke resolusi awal serta meng-clamp output di `[0, 1]`.
  - **Tujuan**: Menjamin skrip training, skrip evaluasi, dan aplikasi demo Streamlit mengeksekusi inferensi melalui kontrak perilaku yang sama tanpa error pada ukuran foto ganjil.

#### 4. Folder `utils/`
- [utils/color_ops.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/utils/color_ops.py)
  - **Fungsi**: Implementasi diferensiabel konversi ruang warna `RGB` ke `YCbCr` berdasar standar matriks `BT.601` (`rgb_to_ycbcr`).
  - **Tujuan**: Memisahkan komponen struktur terang (`Y`) dari komponen informasi kromatik warna (`Cb`, `Cr`) agar gradien optimasi di kedua domain tidak saling merusak.
- [utils/losses.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/utils/losses.py)
  - **Fungsi**: Menyediakan `CharbonnierLoss`, `SSIMLossY` (perhitungan ketajaman struktur kanal `Y` berpresisi `float32` aman untuk AMP FP16), `ChromaGradientLoss` (selisih L1 gradien spasial pada `Cb` dan `Cr`), penggabungnya `YCbCrDecoupledLoss`, serta `ZeroDCELoss` dan pemilih `build_loss(cfg)`.
  - **Tujuan**: Menekan bintik noise warna berfrekuensi rendah pada bayangan gelap sekaligus mempertahankan ketajaman detail tekstur tanpa menambah parameter ataupun `FLOPs` saat inferensi.
- [utils/metrics.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/utils/metrics.py)
  - **Fungsi**: Menghitung `PSNR`, `SSIM`, `LPIPS` (jaringan AlexNet), `NIQE` (lewat `pyiqa`), serta melakukan profiling parameter, `MACs/GFLOPs` (`thop`), dan latensi rata-rata pada salinan model (`copy.deepcopy` agar buffer `thop` tidak mengotori `state_dict` model aktif).
  - **Tujuan**: Mengukur kualitas visual dan efisiensi komputasi secara konsisten untuk seluruh skenario.
- [utils/visualizer.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/utils/visualizer.py)
  - **Fungsi**: Menggambar kurva loss dan PSNR (`curves.png`) serta merakit grid perbandingan dengan potongan zoom 3x (`save_zoom_comparison_grid`).
  - **Tujuan**: Memudahkan pemantauan konvergensi model saat training di Kaggle maupun pembuatan aset visual evaluasi.

#### 5. Runner Pelatihan & Evaluasi di Akar Repositori
- [train.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/train.py)
  - **Fungsi**: Mengatur *training loop* dengan `seed_everything`, optimizer `Adam`/`AdamW`, scheduler `CosineAnnealingLR`, mixed-precision CUDA `AMP`, gradient clipping `1.0`, penyimpanan `best.pth` dan `last.pth`, pencatatan log ke `history.csv`, serta `--resume auto` untuk melanjutkan pelatihan bertahap.
  - **Tujuan**: Menjalankan eksperimen terkontrol dari awal hingga 150 epoch baik penuh maupun terpotong sesi GPU Kaggle.
- [evaluate.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/evaluate.py)
  - **Fungsi**: Menjalankan pengujian bobot pada split `val`, `test` (wajib memakai flag `--confirm-final-test`), `sidd`, dan `unpaired` (`NIQE`), lalu menyimpan citra hasil ke `restored/`, `metrics.json`, `summary.md`, serta grid zoom.
  - **Tujuan**: Memastikan semua angka metrik akhir di tabel laporan bersumber dari proses evaluasi resmi satu pintu.

---

### C. Kode & Aset Khusus Eksekusi Lokal (Pra-proses, NIQE, Grafik, Web Demo & Pengujian)

#### 1. Folder `scripts/` (Otomasi Pengolahan Data, NIQE & Grafik)
- [scripts/prepare_smartphone_photos.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/scripts/prepare_smartphone_photos.py)
  - **Fungsi**: Memperbaiki orientasi EXIF gambar, menghapus seluruh tag EXIF/lokasi privasi, mengecilkan sisi terpanjang maksimal `1024px` (`LANCZOS`), memeriksa file korup (`validate_smartphone_folder`), dan menuliskan indeks `manifest.json`.
  - **Tujuan**: Menyiapkan dataset foto dunia nyata yang bersih, seragam ukurannya, dan aman dari kegagalan baca saat diuji massal.
- [scripts/run_niqe_benchmark.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/scripts/run_niqe_benchmark.py)
  - **Fungsi**: Mengeksekusi `evaluate_run` mode `unpaired` secara otomatis pada kelima bobot `E1` sampai `E5` di `outputs/minggu14/`, memvalidasi bahwa skor `NIQE` bernilai terbatas (menolak `NaN`), lalu mencetak tabel Markdown dan menyimpan `niqe_summary.json`.
  - **Tujuan**: Mengotomasi evaluasi tanpa referensi di komputer lokal untuk 40 citra dunia nyata.
- [scripts/generate_week14_figures.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/scripts/generate_week14_figures.py)
  - **Fungsi**: Menggambar grafik 300 DPI berlatar hitam pekat (`#000000`) untuk laporan Minggu 14: diagram batang 3-metrik `eval15`, kurva konvergensi 150 epoch, strip kualitatif 5 model (`eval15/1.png`), zoom E5 vs GT, dan analisis kasus gagal sorotan jendela terang (`eval15/780.png`).
  - **Tujuan**: Menghasilkan seluruh gambar bukti publikasi laporan dan presentasi langsung dari data asli `metrics.json` dan `history.csv`.
- [scripts/generate_niqe_figures.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/scripts/generate_niqe_figures.py)
  - **Fungsi**: Merender grafik batang horizontal `NIQE` 40 citra lengkap dengan garis referensi `Input Mentah (4.21)` ([niqe_bar_unpaired.png](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/assets/week14/niqe_bar_unpaired.png)) serta strip perbandingan kualitatif plus zoom 3x (`Input | E1 | E3 | E5`) pada sampel lapangan ([unpaired_night_comparison.png](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/assets/week14/unpaired_night_comparison.png)).
  - **Tujuan**: Memvisualisasikan dampak nyata pencerahan dengan vs tanpa denoiser pada citra malam di luar LOL-v1.
- [scripts/sync_github_assignees.ps1](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/scripts/sync_github_assignees.ps1)
  - **Fungsi**: Skrip PowerShell untuk menyinkronkan penanggung jawab GitHub Issues secara aman bagi kolaborator yang sudah menerima undangan repositori.
  - **Tujuan**: Memudahkan pembagian pelacakan pekerjaan tim tanpa kegagalan skrip terhadap akun yang belum menerima undangan.

#### 2. Aplikasi Demo Web UAS (`app.py` dan `demo/`)
- [app.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/app.py)
  - **Fungsi**: Titik masuk utama antarmuka **Optical Darkroom Studio** di Streamlit. Mengatur panel samping (pemilih 5 skenario cerita ablasi atau mode kustom, 4 tombol preset offline, pengunggah JPG/PNG), session cache `(source_token, model_key)`, dan 3 tab utama (`Inspeksi Interaktif`, `Matriks E1-E5 Live`, dan `Hasil Ablasi & Kasus Gagal`).
  - **Tujuan**: Menyediakan demo interaktif offline yang cepat dan langsung menyorot temuan riset tim saat presentasi sidang UAS.
- [demo/model_registry.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/demo/model_registry.py)
  - **Fungsi**: Memeriksa keberadaan kelima file bobot `best.pth` di `outputs/minggu14/`, memetakan tiap kunci (`e1` sampai `e5`) ke file YAML-nya (`ModelSpec`), serta menyimpan model yang telah dimuat dalam cache memori `_MODEL_CACHE`.
  - **Tujuan**: Mencegah beban pembacaan ulang bobot dari disk tiap kali pengguna mengganti gambar atau skenario.
- [demo/inference_service.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/demo/inference_service.py)
  - **Fungsi**: Memvalidasi input citra (`validate_and_resize_pil` dengan batas sisi `1280px`), menjalankan `enhance_image`, mencatat waktu proses `latency_ms`, menghitung `PSNR` dan `SSIM` bila ada *ground truth*, serta mendeteksi preset di `assets/demo_presets/` (`list_demo_presets`).
  - **Tujuan**: Memisahkan logika inferensi AI dan praproses citra dari komponen UI Streamlit supaya mudah diuji unit test.
- [demo/optical_viewer.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/demo/optical_viewer.py)
  - **Fungsi**: Membangun komponen HTML5/CSS/JS murni tanpa dependensi eksternal berisi komparator 60 FPS dengan `3` mode inspeksi: `Tirai (Drag)` (mendukung mouse, sentuh, dan panah keyboard `ArrowLeft`/`ArrowRight`), `Berdampingan`, dan `Loupe 3x` *pixel-exact* (`image-rendering: pixelated`).
  - **Tujuan**: Menghadirkan inspeksi detail noise pada resolusi piksel asli tanpa jeda muat ulang halaman server Streamlit.
- [demo/compare_components.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/demo/compare_components.py)
  - **Fungsi**: Menyediakan fungsi penyusun gambar komparasi statis (`build_before_after_blend`), potongan zoom `3x` berinterpolasi `NEAREST` (`make_zoom_crop`), dan penyusun grid multi-model (`build_multi_model_strip`).
  - **Tujuan**: Digunakan baik oleh tab `Matriks E1-E5 (Live)` di Streamlit maupun oleh skrip pembuat gambar laporan.
- [demo/project_scenarios.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/demo/project_scenarios.py)
  - **Fungsi**: Menyimpan definisi `5` skenario pembandingan ablasi proyek (`input_vs_e5`, `e1_vs_e5`, `e2_vs_e4`, `e4_vs_e5`, `e3_vs_e5`), ringkasan `4` temuan ablasi, serta pemuat file JSON metrik `eval15` dan `niqe_summary.json` dengan fallback aman.
  - **Tujuan**: Menghubungkan skenario presentasi di UI secara langsung dengan hipotesis ilmiah dan data resmi eksperimen.
- [demo/ui_styles.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/demo/ui_styles.py)
  - **Fungsi**: Menyuntikkan gaya tema gelap sesuai [DESIGN.md](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/DESIGN.md) (`#000000` kanvas, `#0B0C0E` permukaan, `#FDE68A` aksen utama berkontras WCAG AA), strip telemetri 5 kolom lengkap dengan delta Head-to-Head, catatan skenario, dan banner error ramah pengguna.
  - **Tujuan**: Menjamin keterbacaan angka dan tombol aplikasi di proyektor kelas maupun layar laptop dengan desain rapi tanpa efek berlebihan.

#### 3. Folder Pengujian Otomatis (`tests/` - Total 52 Test)
- [test_configs.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/tests/test_configs.py): Memastikan seluruh file konfigurasi `e1` sampai `e5` menyimpan tipe model, hyperparameter, dan jadwal yang sesuai kontrak eksperimen.
- [test_models.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/tests/test_models.py): Menguji inisialisasi nol `IlluminationGate`, bentuk input/output kelima model termasuk dimensi ganjil pada `enhance_image`, *roundtrip* `load_model`, dan ekuivariansi spasial `IG-MSA`.
- [test_losses.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/tests/test_losses.py): Memvalidasi rumus konversi `BT.601`, keamanan gradien/loss pada gambar hitam-putih pekat tanpa `NaN`, serta penurunan loss dalam satu langkah optimasi.
- [test_splits.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/tests/test_splits.py): Memverifikasi pemisahan deterministik `435/50`, pencegahan kebocoran `eval15` tanpa izin eksplisit, roundtrip padding kelipatan 8, dan pembacaan loader `SIDD`/`LOL`.
- [test_evaluate.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/tests/test_evaluate.py): Memastikan `evaluate.py` menolak evaluasi `eval15` tanpa flag pengaman `--confirm-final-test` serta memeriksa mode `sidd` dan `unpaired`.
- [test_train_smoke.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/tests/test_train_smoke.py): Simulasi mini pelatihan, konsistensi `T_max` scheduler saat `--resume`, dan penolakan saat checkpoint resume tidak ditemukan.
- [test_metrics_visualizer.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/tests/test_metrics_visualizer.py): Memverifikasi akurasi `PSNR`/`SSIM`, profiling parameter/`FLOPs`, dan keluaran gambar `curves.png` serta grid zoom.
- [test_kaggle_notebook.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/tests/test_kaggle_notebook.py): Memastikan `run_kaggle.ipynb` tetap tipis (`4` code cell), bebas kode arsitektur duplikat, bebas token rahasia, dan [README.md](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/README.md) memenuhi syarat kelengkapan.
- [test_smartphone_niqe_pipeline.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/tests/test_smartphone_niqe_pipeline.py): Menguji penghapusan EXIF, deteksi berkas gambar korup, pembuatan `manifest.json`, dan validasi anti-`NaN` di runner `NIQE`.
- [test_inference_service.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/tests/test_inference_service.py): Menguji caching model di `model_registry`, pengecilan dimensi `max_side`, penemuan preset offline, serta eksekusi end-to-end `run_restoration`.
- [test_visual_components.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/tests/test_visual_components.py): Menguji batas clamping komparasi split/zoom 3x, tata letak grid multi-model, dan pembuatan file PNG grafik `NIQE`.
- [test_optical_viewer.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/tests/test_optical_viewer.py) & [test_streamlit_app.py](file:///d:/semester7/DeepLearning/UAS/IG-NAFNet-LLIE/tests/test_streamlit_app.py): Menguji keamanan HTML escaping komparator offline serta melakukan pengujian antarmuka aplikasi Streamlit (`AppTest`) mulai dari kondisi kosong, klik preset, perubahan skenario ablasi, hingga kotak error saat bobot tidak ditemukan.

#### 4. Data Lokal Tidak Masuk Git (`.gitignore`)
- `outputs/minggu14/`: menyimpan 5 bobot asli hasil pelatihan Kaggle (`e1_zero_dce/` sampai `e5_ig_nafnet/`), hasil uji `eval_test_*`, `eval_niqe_*`, dan `niqe_input_baseline.json`.
- `data/raw/` dan `data/processed/`: menyimpan 40 file citra mentah dan versi bersih EXIF untuk benchmark `NIQE` dunia nyata.
- **Tujuan pengecualian di `.gitignore`**: mencegah file biner berukuran besar (`.pth`, `.pt`, `.zip`) serta gambar dataset mentah ikut terunggah ke repositori GitHub.

---

## 5. Naskah Singkat Siap Baca (Pegangan Presentasi UAS)

### Penjelasan Kondisi Proyek & Hasil (~1 Menit)
> "Proyek UAS kami (`IG-NAFNet-LLIE`) sudah hampir rampung sepenuhnya dari pelatihan model, evaluasi dua domain, hingga aplikasi demo web. Fokus riset kami adalah menyelesaikan noise kromatik dan hilangnya struktur pada restorasi foto minim cahaya memakai arsitektur `IG-NAFNet` serta pemisahan loss luminansi dan krominansi di ruang warna `YCbCr`.
>
> Pada uji berpasangan dataset `LOL-v1 eval15`, model usulan kami `E5` meraih kualitas tertinggi di kelima skenario dengan `PSNR 20,72 dB`, `SSIM 0,7921`, dan `LPIPS 0,2167`, sekaligus mencatat beban komputasi `22,7%` lebih ringan dibandingkan pembanding Transformer `Retinexformer` (`9,63G` vs `12,46G FLOPs`). Pada uji dunia nyata tanpa referensi memakai metrik `NIQE` terhadap `40` citra gelap dari `DICM`, `LIME`, `ExDark`, dan `NPE`, terlihat jelas bahwa pencerahan tanpa denoiser seperti `Zero-DCE` justru memperburuk skor dari `4,21` menjadi `4,99` akibat ledakan noise warna, sedangkan varian `IG-NAFNet` menurunkan skor ke `3,69` pada `E4` dan `3,79` pada `E5`."

### Penjelasan Struktur Kode Kaggle vs Lokal (~45 Detik)
> "Secara arsitektur kode, kami menerapkan satu basis repositori modular di GitHub. Di **Kaggle GPU**, notebook `run_kaggle.ipynb` hanya berfungsi sebagai runner tipis 4 cell yang melakukan `git clone`, validasi unit test, lalu menjalankan `train.py` dan `evaluate.py` berdasar file YAML terkunci `E1` sampai `E5`. Di **Lokal**, bobot terlatih `best.pth` dimuat oleh aplikasi Streamlit `app.py` melalui service cache di folder `demo/`, sehingga kami bisa mendemokan geser tirai Before/After, kaca pembesar piksel 3x, dan perbandingan langsung kelima model secara offline dengan dukungan `52` unit test terverifikasi."

---

## 6. Naskah Presentasi Lengkap ke Dosen (Pembukaan hingga Akhir Demo Web)

Bagian ini adalah panduan bicara lengkap mengikuti urutan tampilan aplikasi web **IG-NAFNet: Optical Darkroom Studio** dari awal dibuka sampai penutupan. Teks di dalam tanda `[Aksi: ...]` menandai tombol atau menu yang perlu diklik di layar.

### Bagian 1: Pembukaan, Masalah, dan Solusi yang Diusulkan
`[Aksi: Tampilkan halaman awal web IG-NAFNet: Optical Darkroom Studio dalam keadaan belum memilih gambar]`

> "Selamat pagi/siang Bapak/Ibu Dosen. Pada proyek akhir Deep Learning ini, kelompok kami mengangkat tema restorasi dan reduksi noise pada citra minim cahaya dengan judul **IG-NAFNet dan Luminance-Chrominance Decoupled Loss**.
>
> Masalah utama pada foto malam atau ruangan minim cahaya adalah ketika kecerahannya diangkat begitu saja, bintik noise warna dari sensor kamera ikut membesar dan merusak detail gambar. Sebaliknya, model Transformer modern memang menghasilkan gambar bersih, tetapi beban komputasinya cukup berat.
>
> Untuk mengatasinya, kami menggabungkan dua kontribusi:
> Pertama, dari sisi arsitektur kami membangun **IG-NAFNet**, yaitu jaringan U-Net konvolusional bebas aktivasi berat yang dipandu oleh cabang penaksir pencahayaan `IlluminationEstimator` dan gerbang modulasi `IlluminationGate`.
> Kedua, dari sisi fungsi objektif pelatihan, kami memisahkan perhitungan loss ke ruang warna **YCbCr BT.601**: ketajaman struktur tepi dijaga menggunakan `SSIM` khusus pada kanal terang `Y`, sementara bintik noise warna diredam menggunakan gradien `L1` pada kanal warna `Cb` dan `Cr`. Pemisahan loss ini meningkatkan kualitas visual tanpa menambah satu pun parameter atau beban `FLOPs` saat model dijalankan."

### Bagian 2: Penjelasan Singkat Alur Kode (Kaggle GPU ke Web Lokal)
`[Aksi: Tetap di halaman awal yang menampilkan tabel kesiapan 5 bobot model E1 sampai E5 berstatus "Siap"]`

> "Sebelum masuk ke demonstrasi gambar, izin saya jelaskan singkat arsitektur kode kami. Seluruh model dari `E1` sampai `E5` kami bangun dalam satu repositori Python modular di GitHub yang dijaga oleh `52` pengujian unit test otomatis `pytest`.
>
> Pelatihan 150 epoch dijalankan di **GPU Kaggle** lewat runner tipis `run_kaggle.ipynb` menggunakan pembagian data terkunci `435` citra latih dan `50` citra validasi pada `lol_v1_split.json`, sehingga `15` citra uji `eval15` benar-benar terisolasi dari proses training. Setelah pelatihan selesai, kelima bobot terbaik `best.pth` kami unduh ke laptop lokal di folder `outputs/minggu14/` dan dimuat langsung oleh aplikasi Streamlit ini secara offline menggunakan sistem cache memori."

### Bagian 3: Demo Tab 1 (`Inspeksi Interaktif` dengan Data Uji Resmi LOL-v1)
`[Aksi: Di panel kiri, pastikan Skenario "1. Input Gelap vs E5 IG-NAFNet (Usulan)" terpilih, lalu klik tombol "LOL-v1 Bookshelf (eval15 Indoor)"]`

> "Sekarang kita masuk ke tab pertama, **Inspeksi Interaktif**. Saya memuat sampel uji resmi `LOL-v1 Bookshelf` pada skenario pertama, yaitu perbandingan langsung foto gelap asli di kiri melawan model usulan kami **E5 IG-NAFNet** di kanan."

`[Aksi: Geser garis Tirai (Drag) ke kiri dan ke kanan di atas lemari buku, lalu klik tombol mode "Loupe 3x" di atas kanvas gambar dan arahkan kursor ke bagian boneka/rak kaca]`

> "Melalui fitur **Tirai Drag** 60 FPS ini terlihat bagaimana `E5` mengangkat pencahayaan ruangan yang tadinya hampir gelap total menjadi terang dengan warna kayu dan cat putih lemari yang tetap natural. Jika kita aktifkan kaca pembesar **Loupe 3x**, struktur piksel aslinya terlihat jelas: area bayangan yang tadinya penuh bintik noise berhasil dibersihkan sambil menjaga garis tepi buku dan kaca lemari tetap tajam. Di baris telemetri bawah, sampel ini mencatat `PSNR 25,89 dB` dan `SSIM 0,9009` dengan profil model `3,23 juta` parameter dan `9,63 GFLOPs`."

`[Aksi: Di dropdown kiri "Skenario uji proyek", ubah ke "2. E1 Zero-DCE vs E5 IG-NAFNet (Efek Denoiser)"]`

> "Selanjutnya, untuk membuktikan mengapa pencerahan tanpa denoiser itu bermasalah, saya ubah skenario ke **E1 Zero-DCE melawan E5**. Di sisi kiri terlihat `Zero-DCE` memang menerangkan gambar, tetapi memunculkan noise kromatik warna-warni yang sangat kasar dan membuat `PSNR` tertahan di `11,02 dB`, sedangkan `E5` di sisi kanan unggul jauh dengan selisih `+14,87 dB`."

`[Aksi: Di dropdown kiri, ubah ke "5. E3 Retinexformer vs E5 IG-NAFNet (Transformer vs CNN)"]`

> "Lalu pada skenario kelima, kami membandingkan langsung baseline Transformer **E3 Retinexformer** di kiri melawan **E5 IG-NAFNet** di kanan. Terlihat pada strip telemetri bahwa `E5` unggul `+1,89 dB` pada `PSNR` dan `+0,0320` pada `SSIM` untuk gambar ini, sekaligus memiliki beban komputasi `22,7 persen` lebih hemat dibandingkan `Retinexformer` (`9,63 GFLOPs` berbanding `12,46 GFLOPs`)."

### Bagian 4: Demo Citra Dunia Nyata Tanpa Ground Truth di Tab 1
`[Aksi: Kembalikan dropdown skenario ke "2. E1 Zero-DCE vs E5 IG-NAFNet (Efek Denoiser)" atau "1. Input Gelap vs E5 IG-NAFNet (Usulan)", lalu di panel kiri klik tombol ke-4 "Uji Dunia Nyata Unpaired (LIME/DICM)"]`

> "Kami juga menguji model pada foto malam dunia nyata di luar dataset LOL-v1 yang tidak memiliki pasangan *ground truth*, salah satunya sampel jalan malam dengan lampu sorot tunggal dari benchmark `LIME` ini.
>
> Perhatikan bahwa sistem telemetri kami dirancang jujur secara ilmiah: ketika tidak ada foto referensi, kolom `PSNR` dan `SSIM` otomatis menuliskan **Tanpa GT**, tidak mengarang angka. Secara visual melalui tirai maupun `Loupe 3x`, terlihat `E5` mampu memulihkan detail batu paving, rumput, dan dinding bata apartemen dengan warna netral tanpa ledakan noise ungu-hijau seperti pada `E1`. Selain preset ini, penguji juga bisa mengunggah foto malam JPG atau PNG apa saja melalui kotak **Unggah foto malam** di panel kiri."

### Bagian 5: Demo Tab 2 (`Matriks E1-E5 (Live)`)
`[Aksi: Klik tab kedua "Matriks E1-E5 (Live)", lalu klik tombol kuning "Jalankan Komparasi E1-E5"]`

> "Berikutnya kita berpindah ke tab kedua, **Matriks E1-E5 Live**. Ketika tombol ini ditekan, aplikasi menjalankan kelima bobot model secara berurutan pada gambar yang sedang aktif, lalu menyusun lembar kontak enam panel beserta tabel waktu prosesnya.
>
> Dari tampilan grid ini, progres studi ablasi kami terlihat dalam satu pandangan: mulai dari `Input` gelap, `E1 Zero-DCE` yang penuh bintik noise, perbaikan dasar pada `E2 NAFNet` dan `E3 Retinexformer`, penambahan pemandu cahaya pada `E4`, hingga hasil paling bersih dan seimbang warnanya pada model akhir `E5`."

### Bagian 6: Demo Tab 3 (`Hasil Ablasi & Kasus Gagal`) & Penutup
`[Aksi: Klik tab ketiga "Hasil Ablasi & Kasus Gagal"]`

> "Terakhir, pada tab ketiga **Hasil Ablasi dan Kasus Gagal**, kami merangkum seluruh bukti kuantitatif penelitian untuk menjawab hipotesis eksperimen:
>
> 1. Pada tabel atas, yaitu evaluasi resmi **LOL-v1 eval15** setelah 150 epoch penuh, terlihat kontribusi bertahap tiap komponen. Penambahan `IlluminationGate` dari `E2` ke `E4` menaikkan `PSNR` pada validasi internal dan `eval15`, lalu penggantian fungsi loss dari `Charbonnier RGB` pada `E4` ke `YCbCr Decoupled Loss` pada `E5` memberikan lonjakan kualitas persepsi terbesar tanpa biaya komputasi tambahan, mencapai angka tertinggi di semua metrik: **PSNR 20,7185 dB**, **SSIM 0,7921**, dan **LPIPS 0,2167**.
> 2. Di bagian kiri bawah terdapat tabel hasil uji generalisasi dunia nyata memakai metrik tanpa referensi **NIQE** pada `40` citra gelap terkurasi dari benchmark `DICM`, `LIME`, `ExDark`, dan `NPE` (di mana skor makin rendah berarti makin alami). Dari skor input gelap mentah `4,2090`, model tanpa denoiser `E1` justru memburuk ke `4,9887`. Sebaliknya, seluruh model denoiser menurunkan skor ke kisaran `3,68` hingga `3,78`, dengan arsitektur `IG-NAFNet` pada `E4` meraih skor `NIQE` terbaik di **3,6855** disusul `E5` di **3,7862**."

`[Aksi: Di kolom kanan tab ketiga, klik dropdown "Pilih bukti grafik & kasus gagal Minggu 14", tunjukkan sekilas "Grafik Skor NIQE Unpaired 40 Citra (E1-E5)", lalu pilih "Analisis Kasus Gagal pada Sorotan Terang (eval15/780.png)"]`

> "Di sisi kanan ini seluruh tujuh grafik penelitian 300 DPI dapat diperiksa langsung, termasuk grafik batang `NIQE` dan analisis keterbatasan model pada citra `eval15/780.png`. Kami mencatat secara terbuka bahwa pada adegan yang menggabungkan ruangan gelap dengan pantulan jendela sangat terang di atas `0,95`, teks berukuran sangat kecil di kejauhan masih mengalami sedikit penurunan ketajaman akibat pelatihan menggunakan potongan *patch* `128 x 128`. Temuan batas ini menjadi catatan pengembangan ke depan, misalnya dengan pelatihan *patch* resolusi lebih besar.
>
> Demikian penjelasan arsitektur, hasil eksperimen, dan demonstrasi langsung aplikasi **IG-NAFNet Optical Darkroom Studio** dari kelompok kami. Terima kasih Bapak/Ibu, kami persilakan apabila ada pertanyaan atau ingin mencoba mengunggah foto uji secara langsung."
