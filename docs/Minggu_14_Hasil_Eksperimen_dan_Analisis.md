# Luaran Minggu ke-14 (UAS): Evaluasi Lengkap, Studi Ablasi, dan Analisis Hasil (`IG-NAFNet-LLIE`)

Mata Kuliah: Deep Learning (TA 2026/2027)  
Kategori Penilaian: Ujian Akhir Semester (UAS) - Checkpoint Minggu ke-14  
Tema Proyek (Juknis Bagian B.2): Image Denoising for Low-Quality Visual Data (Low-Light Imaging)  
Judul Proyek: Restorasi Simultan dan Reduksi Noise pada Citra Minim Cahaya Menggunakan Arsitektur Illumination-Guided NAFNet dan Luminance-Chrominance Decoupled Loss  
Branch & Tag Terkait: `week-14-evaluation` (`v1.1-week14-eval`)  
Kelompok: `[Nomor Kelompok]`  
Anggota Tim (4 Orang): `[Nama Anggota 1 - NIM]`, `[Nama Anggota 2 - NIM]`, `[Nama Anggota 3 - NIM]`, `[Nama Anggota 4 - NIM]`  
Dosen Pengampu: `[Nama Dosen Pengampu]`  

---

## 1. Ringkasan Protokol Eksperimen

Seluruh pelatihan penuh dan evaluasi dijalankan secara konsisten menggunakan basis kode yang sama ([README.md](../README.md)) pada GPU Kaggle dengan mekanisme `--resume` dari bobot Minggu ke-13 ([dokumen Minggu 13](../docs/Minggu_13_Implementasi.md)) pada pembagian dataset tetap [lol_v1_split.json](../splits/lol_v1_split.json):

- **Pembagian Data Bebas Kebocoran**: `435` pasang latih dan `50` pasang validasi internal dari `our485/` (`seed=42`), sedangkan `15` pasang uji resmi `eval15` hanya dievaluasi satu kali setelah semua skenario selesai (`evaluate.py --split test --confirm-final-test`).
- **Pelatihan Terkontrol**: Resolusi patch `128 x 128`, batch size `8`, presisi campuran CUDA AMP FP16, `seed=42`, gradient clipping `1.0`. Model **E1 (`ZeroDCE`)** memakai protokol non-reference `Adam` (`lr=1e-4`, 50 epoch, `val_loss` min), sedangkan **E2 hingga E5** memakai `AdamW` (`lr=2e-4`, `weight_decay=1e-4`) dengan `CosineAnnealingLR(T_max=150 -> 1e-6)` hingga 150 epoch penuh.
- **Evaluasi Tanpa Referensi (Uji Dunia Nyata Unpaired)**: Pengujian `NIQE` telah dijalankan penuh menggunakan `pyiqa` pada **40 citra minim cahaya dunia nyata** tanpa pasangan acuan (`12` indoor redup, `12` outdoor malam, `8` tekstur detail atau teks dalam gelap, dan `8` kasus batas gelap plus lampu terang) yang dikurasi dari benchmark standar literatur (`24` `DICM`, `9` `LIME`, `5` `ExDark`, `2` `NPE`; lihat [unpaired_niqe_manifest.json](../assets/week14/unpaired_niqe_manifest.json)). Evaluasi memakai `--split unpaired` tanpa pelatihan ulang bobot terhadap input mentah bebas EXIF (`NIQE` baseline input = `4.2090`). Tim tetap dapat menguji foto malam kamera smartphone pribadi kapan saja melalui alur `scripts/prepare_smartphone_photos.py` yang sama.

---

## 2. Hasil Kuantitatif Lengkap (LOL-v1 `eval15` & Validasi 50 Citra)

Seluruh angka di bawah diambil langsung dari berkas `metrics.json` dan `history.csv` hasil eksekusi nyata di GPU Kaggle:

| Kode | Model & Konfigurasi Loss | Epoch | Params (M) | FLOPs (G) | Latency (ms) | Best Val PSNR (dB) | PSNR `eval15` (dB) | SSIM `eval15` | LPIPS `eval15` | NIQE Unpaired (40 Citra) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E1** | `ZeroDCE` (Non-reference) | 50 | `0.0794` | `5.1905` | `11.431` | `16.1729` (ep 1) | `13.3858` | `0.4612` | `0.5824` | `4.9887` |
| **E2** | `NAFNet-w32` (`L1` RGB) | 150 | `3.0846` | `8.4855` | `31.250` | `20.6150` (ep 105) | `20.5158` | `0.7670` | `0.2454` | `3.7380` |
| **E3** | `Retinexformer` (`L1` RGB) | 150 | `1.3083` | `12.4560` | `41.293` | `21.0722` (ep 121) | `20.6750` | `0.7687` | `0.2293` | `3.7484` |
| **E4** | `IG-NAFNet` (`Charbonnier` RGB) | 150 | `3.2293` | `9.6263` | `34.113` | `21.2371` (ep 107) | `20.5731` | `0.7671` | `0.2450` | **`3.6855`** |
| **E5** | **`IG-NAFNet` (`YCbCr Decoupled`)** | 150 | `3.2293` | `9.6263` | `39.678` | `21.0104` (ep 95) | **`20.7185`** | **`0.7921`** | **`0.2167`** | `3.7862` |

*(Catatan: Input gelap mentah 40 citra sebelum restorasi mencatat rata-rata `NIQE = 4.2090`; nilai `NIQE` lebih rendah menunjukkan statistik citra lebih alami.)*

![Perbandingan Bar Ablasi E1-E5 pada eval15](../assets/week14/ablation_bar_eval15.png)
![Konvergensi 150 Epoch pada Validasi Internal](../assets/week14/convergence_150ep_all.png)
![Grafik NIQE 40 Citra Unpaired E1-E5](../assets/week14/niqe_bar_unpaired.png)

---

## 3. Studi Ablasi & Pembahasan Teknis

Berdasarkan data eksperimen terkontrol pada Tabel 2, kontribusi setiap komponen terukur sebagai berikut:

1. **Dampak Denoiser End-to-End (`E1 -> E2`)**:
   Penambahan tulang punggung konvolusional *encoder-decoder* (`NAFNet-w32`) menaikkan `PSNR` dari `13.3858 dB` ke `20.5158 dB` (`+7.1300 dB`), menaikkan `SSIM` sebesar `+0.3058`, dan menurunkan `LPIPS` sebesar `-0.3370`. Hal ini mengonfirmasi bahwa peningkatan kurva eksposur tanpa filter denoising (Zero-DCE) tidak memadai untuk citra minim cahaya ber-noise berat.
2. **Kontribusi `IlluminationEstimator` + `IlluminationGate` (`E2 -> E4`)**:
   Dengan topologi U-Net yang persis identik (`width=32`, `[2,2,4]/[4]/[2,2,2]`), penambahan cabang estimasi iluminasi Retinex dan modulasi spasi-geser hanya menambah `0.1447M` parameter (`3.0846M -> 3.2293M`). Komponen ini menghasilkan kenaikan konsisten pada validasi internal (`20.6150 -> 21.2371 dB`, naik `+0.6221 dB`) dan kenaikan moderat pada `eval15` (`20.5158 -> 20.5731 dB`, naik `+0.0573 dB`).
3. **Kontribusi `YCbCr Decoupled Loss` (`E4 -> E5`)**:
   Mengganti fungsi objektif dari `Charbonnier` tunggal di ruang RGB menjadi gabungan `Charbonnier (RGB) + 0.1 SSIM(Y) + 0.05 GradL1(Cb, Cr)` dengan **zero tambahan parameter maupun FLOPs** memberikan lonjakan terbesar pada struktur dan kualitas persepsi di `eval15`:
   - `PSNR` naik `+0.1454 dB` (`20.5731 -> 20.7185 dB`)
   - `SSIM` naik **`+0.0250`** (`0.7671 -> 0.7921`)
   - `LPIPS` turun **`-0.0283`** (`0.2450 -> 0.2167`)
   Kenaikan signifikan pada `SSIM` dan `LPIPS` tersebut konsisten dengan mekanisme optimasi terpisah: suku $\text{SSIM}(Y)$ mendorong ketajaman tepi struktural, sedangkan $\|\nabla Cb\|_1 + \|\nabla Cr\|_1$ menekan bercak warna frekuensi rendah di bayangan tanpa mengaburkan detail luminansi.
4. **Perbandingan Efisiensi Terhadap Transformer (`E5` vs `E3 Retinexformer`)**:
   Dibandingkan baseline Transformer terpandu cahaya (`Retinexformer`), model usulan **E5** meraih skor lebih unggul di seluruh metrik kualitas uji `eval15` (`+0.0435 dB` PSNR, `+0.0234` SSIM, `-0.0126` LPIPS) sekaligus mencatat **kompleksitas komputasi 22,7% lebih rendah** (`9.6263` vs `12.4560 GFLOPs` pada `256 x 256`) dan waktu inferensi lebih singkat (`39.678 ms` vs `41.293 ms`), dengan konsekuensi ukuran bobot parameter yang lebih besar (`3.2293M` vs `1.3083M`).
5. **Generalisasi Dunia Nyata Tanpa Referensi (`NIQE` pada 40 Citra Unpaired)**:
   - Model pencerahan non-denoiser **`E1 ZeroDCE`** justru memperburuk kealamian statistik dari `4.2090` (input mentah) menjadi `4.9887` (`+0.7797`), mempertegas amplifikasi noise warna pada kamera nyata saat bayangan diangkat.
   - Keempat arsitektur U-Net dan Transformer denoiser (`E2` hingga `E5`) menurunkan skor `NIQE` secara konsisten di bawah input mentah (`3.6855` hingga `3.7862`).
   - **`E4 IG-NAFNet (Charbonnier)`** mencatat skor `NIQE` terbaik (**`3.6855`**, membaik `-0.5235` dari input, mengungguli `E2 NAFNet` `3.7380` dan `E3 Retinexformer` `3.7484`), sedangkan **`E5 IG-NAFNet (YCbCr)`** mencatat **`3.7862`** (`-0.4228` dari input dan `-1.2025` lebih rendah dibanding `E1`). Selisih kecil `+0.1007` antara `E5` dan `E4` pada `NIQE` terjadi karena komponen `SSIM(Y)` mempertahankan kontras tepi lebih tajam daripada `Charbonnier`, sementara statistik `NIQE` tanpa acuan lebih menyukai transisi piksel yang sedikit lebih halus saat di luar domain latih LOL-v1.

---

## 4. Inspeksi Kualitatif & Analisis Kasus Gagal

![Perbandingan Kualitatif E1-E5 pada eval15 1.png](../assets/week14/qualitative_e1_to_e5_bookshelf.png)
![Zoom E5 vs Ground Truth](../assets/week14/e5_vs_gt_eval15_zoom.png)
![Analisis Kasus Gagal pada Sorotan Terang 780.png](../assets/week14/failure_case_highlight.png)
![Komparasi Kualitatif Citra Unpaired LIME 10 dengan Zoom 3x](../assets/week14/unpaired_night_comparison.png)

Pengamatan langsung pada potongan zoom-in $3\times$ memperlihatkan pola berikut:
- **Reduksi Noise Kromatik (`eval15/1.png`)**: `E1` menampakkan bintik warna tajam di seluruh lemari dan boneka pajangan. `E2` dan `E4` membersihkan mayoritas noise tetapi masih meninggalkan tampilan agak kabur pada pantulan kaca lemari. `E5` menghasilkan batas kayu dan figur di balik kaca yang lebih rapi serta warna putih lemari yang lebih mendekati ground truth.
- **Kasus Batas & Kelemahan (`eval15/780.png`)**: Pada adegan aula indoor yang memadukan area gelap dan pantulan jendela terang ekstrem (`pixels > 0.95`), baik `E2`, `E3`, maupun `E5` mengalami penurunan ketajaman teks kecil pada papan merah di kejauhan dan sedikit kejenuhan pada pantulan cahaya jendela, menunjukkan keterbatasan pelatihan patch `128 x 128` untuk konteks tekstur beresolusi jauh.
- **Uji Lapangan Tanpa Referensi (`LIME/10`, lampu jalan malam)**: Pada sampel jalan berpaving malam hari dengan lampu sorot tunggal, `E1 ZeroDCE` menghasilkan penyimpangan warna ungu kehijauan disertai butiran noise kromatik berat. `E3 Retinexformer` mencerahkan fasad dengan sedikit bias hangat di sekitar sorot lampu dan agak melembutkan detail batu paving, sedangkan `E5 IG-NAFNet` menjaga warna batu bata netral dan mempertahankan ketajaman bingkai jendela maupun siluet mobil di zoom $3\times$.

---

## 5. Matriks Bukti, Klaim, dan Batas Penafsiran

| Klaim Utama Proyek | Lokasi Bukti Terverifikasi | Interpretasi yang Didukung Bukti | Batas & Pekerjaan Tersisa |
| :--- | :--- | :--- | :--- |
| Pemisahan loss YCbCr meningkatkan struktur dan persepsi di atas RGB loss tunggal | `E4` vs `E5` pada Tabel 2 & `ablation_bar_eval15.png` | `SSIM` naik `+0.0250` dan `LPIPS` turun `-0.0283` tanpa overhead FLOPs | Diuji pada LOL-v1 dengan 150 epoch patch `128 x 128` dan seed tunggal `42` |
| `IG-NAFNet` lebih hemat FLOPs daripada `Retinexformer` SOTA berdasar attention | `E5` (`9.63G`, `39.68 ms`) vs `E3` (`12.46G`, `41.29 ms`) pada `metrics.json` | Desain bebas-aktivasi `SimpleGate + SCA` mengurangi beban komputasi `22.7%` | Parameter `IG-NAFNet` (`3.23M`) tetap lebih besar dari `Retinexformer` (`1.31M`) |
| Generalisasi dunia nyata tanpa pasangan acuan (`--split unpaired`) | `niqe_summary.json`, `niqe_bar_unpaired.png`, `unpaired_niqe_manifest.json` | `E4` (`3.6855`) dan `E5` (`3.7862`) memperbaiki kealamian dari input mentah (`4.2090`) & jauh mengungguli `E1` (`4.9887`) | Diuji pada 40 citra kurasi `DICM/LIME/ExDark/NPE`; foto kamera smartphone tim dapat ditambahkan kapan saja memakai skrip pra-proses yang sama |

*Catatan Kalibrasi Literatur*: Nilai PSNR absolut (`20.72 dB` pada `E5`) pada konfigurasi eksperimen ini (`435` pasang latih, patch `128 x 128`, `150` epoch di GPU gratis) berada di bawah angka terpublikasi checkpoint penuh Retinexformer (`25.16 dB`, dilatih ~150k-300k iterasi dengan patch `128/256` pada GPU kelas server). Karena seluruh baseline (`E1`-`E5`) pada proyek ini dilatih ulang menggunakan protokol, split, dan anggaran komputasi yang sama persis, kesimpulan perbandingan internal antar-skenario tetap adil dan sah secara ilmiah.
