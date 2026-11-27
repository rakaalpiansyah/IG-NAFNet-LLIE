# Luaran Minggu ke-13 (TS): Implementasi Model Awal dan Source Code (`IG-NAFNet-LLIE`)

Mata Kuliah: Deep Learning (TA 2026/2027)  
Kategori Penilaian: Tugas Terstruktur (TS) - Checkpoint Minggu ke-13  
Tema Proyek (Juknis Bagian B.2): Image Denoising for Low-Quality Visual Data (Low-Light Imaging)  
Judul Proyek: Restorasi Simultan dan Reduksi Noise pada Citra Minim Cahaya Menggunakan Arsitektur Illumination-Guided NAFNet dan Luminance-Chrominance Decoupled Loss  
Branch & Tag Terkait: `week-13-implementation` (`v1.0-week13-ts`)  
Kelompok: `[Nomor Kelompok]`  
Anggota Tim (4 Orang): `[Nama Anggota 1 - NIM]`, `[Nama Anggota 2 - NIM]`, `[Nama Anggota 3 - NIM]`, `[Nama Anggota 4 - NIM]`  
Dosen Pengampu: `[Nama Dosen Pengampu]`  

---

## 1. Ringkasan Source Code Modular

Sesuai target Minggu ke-13 pada juknis (**Implementasi -> Model awal dan source code**), seluruh komponen eksperimen dibangun modular berbasis PyTorch pada [repositori IG-NAFNet-LLIE](../README.md) menggunakan alur hybrid (pengembangan kode serta unit test offline di CPU lokal Python 3.11, pelatihan GPU AMP FP16 di Kaggle):

1. **Konfigurasi & Keamanan Repo**: `configs/e1_zero_dce.yaml` hingga `configs/e5_ig_nafnet_ycbcr.yaml` serta `.gitignore` publik yang memblokir berkas kredensial, archive `.zip`, raw dataset, dan bobot `.pth`.
2. **Pipeline Data Anti-Kebocoran**: [lol_dataset.py](../data/lol_dataset.py) melakukan deteksi otomatis folder `our485/` dan `eval15/`, membekukan split deterministik `435 train / 50 val` (`seed=42`) ke [lol_v1_split.json](../splits/lol_v1_split.json), dan mengunci `eval15` (`allow_test=False` serta wajib `--confirm-final-test`). Loader pendukung tersedia di [sidd_dataset.py](../data/sidd_dataset.py).
3. **Arsitektur Model Self-Contained**: [ig_nafnet.py](../models/ig_nafnet.py) (`IG_NAFNet`: `IlluminationEstimator` 3 lapis + `IlluminationGate` di dalam U-Net 3 skala `width=32`), kontrol ablasi [nafnet.py](../models/baselines/nafnet.py), baseline [zero_dce.py](../models/baselines/zero_dce.py), serta [retinexformer.py](../models/baselines/retinexformer.py). Kontrak inferensi disatukan lewat `build_model`, `load_model`, dan `enhance_image`.
4. **Fungsi Loss & Evaluasi**: [color_ops.py](../utils/color_ops.py) (BT.601 RGB ke YCbCr), [losses.py](../utils/losses.py) (`YCbCrDecoupledLoss`, `CharbonnierLoss`, `SSIMLossY`, `ZeroDCELoss`), [metrics.py](../utils/metrics.py), dan [visualizer.py](../utils/visualizer.py).
5. **Runner Pelatihan & Evaluasi**: [train.py](../train.py), [evaluate.py](../evaluate.py), dan notebook Kaggle 4 cell [run_kaggle.ipynb](../notebooks/run_kaggle.ipynb).

---

## 2. Verifikasi Otomatis (`pytest`)

Pengujian otomatis (`30` unit test dan smoke test) lulus seluruhnya baik di lingkungan Python 3.11 lokal maupun sebelum eksekusi training di mesin Kaggle GPU (`30 passed`), mencakup pengecekan anti-leakage `435/50`, ekuivariansi spasial `IGMSA`, stabilitas numerik loss FP16 pada nilai ekstrem `0.0` dan `1.0`, padding kelipatan 8 pada ukuran ganjil (`131x197`, `15x17`), serta pelestarian jadwal `CosineAnnealingLR(T_max=150)` saat `--resume`.

---

## 3. Hasil Pelatihan Model Awal (Validasi Internal 50 Citra LOL-v1)

Dataset `eval15` (15 citra test resmi) sengaja tetap terkunci untuk evaluasi final Minggu ke-14. Seluruh angka di bawah merupakan hasil eksekusi nyata pada GPU Kaggle terhadap **50 pasangan validasi internal**:

| Kode Uji | Model & Loss | Epoch Dijalankan | Val Loss Terbaik | Val PSNR Terbaik (dB) | Epoch Terakhir | Profil Komputasi |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **E1** | `ZeroDCE` (Non-reference) | 50 / 50 | `0.5255` (ep 47) | `16.1729` (ep 1) | PSNR `12.9502 dB`, Loss `0.5388` (`lr=1.00e-4`) | Kurva non-reference, tanpa denoiser |
| **E2** | `NAFNet-w32` (L1 RGB) | 50 / 150 | `0.0939` (ep 50) | `20.3658` (ep 44) | PSNR `20.3411 dB`, Loss `0.0939` (`lr=1.50e-4`) | Kontrol U-Net tanpa prior iluminasi |
| **E5** | `IG-NAFNet` (YCbCr Decoupled Loss) | 25 / 150 | `0.1163` (ep 23) | `20.1040` (ep 20, **SSIM `0.7992`**) | PSNR `19.8654 dB`, Loss `0.1198` (`lr=1.87e-4`) | `3.2293M` param, `9.6263 GFLOPs`, `39.885 ms` |

### Analisis Awal Minggu ke-13
1. **Perilaku Baseline E1 (`Zero-DCE`)**: Nilai loss tanpa referensi turun konsisten dari `1.7829` ke `0.5255`, namun `val_psnr` justru turun dari `16.17 dB` ke `12.95 dB` karena ketiadaan mekanisme peredaman noise menyebabkan noise sensor ikut terangkat saat kecerahan dinaikkan.
2. **Kecepatan Konvergensi Awal E5 (`IG-NAFNet`) vs E2 (`NAFNet`)**: Meski baru berjalan **25 epoch** (separuh dari run awal E2 yang 50 epoch), `E5` sudah mencapai `val_psnr` terbaik `20.1040 dB` dan `val_ssim 0.7992` pada 50 citra validasi dengan learning rate masih `1.87e-4` (dari `2.00e-4`). Detail objek pada area gelap sudah pulih pada preview `val_preview_e5`.

![Kurva E1](../assets/week13/e1_zero_dce_curves.png)
![Kurva E2](../assets/week13/e2_nafnet_l1_curves.png)
![Kurva E5](../assets/week13/e5_ig_nafnet_curves.png)
![Zoom-in Validasi E5](../assets/week13/e5_val_zoom_comparison.png)

---

## 4. Transisi Menuju Branch `week-14-evaluation`

Pelatihan penuh 150 epoch (`E2`, `E3`, `E4`, `E5`), evaluasi final pada `eval15`, dan laporan analisis ablasi didokumentasikan terpisah pada branch **`week-14-evaluation`** (`v1.1-week14-eval`) dan berkas `docs/Minggu_14_Hasil_Eksperimen_dan_Analisis.md`.
