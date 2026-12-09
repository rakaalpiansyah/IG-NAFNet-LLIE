# IG-NAFNet-LLIE

Restorasi simultan dan reduksi noise citra minim cahaya (*low-light image enhancement & denoising*) menggunakan arsitektur **Illumination-Guided NAFNet (IG-NAFNet)** dan fungsi **Luminance-Chrominance (YCbCr BT.601) Decoupled Loss**.

Repositori Resmi: https://github.com/rakaalpiansyah/IG-NAFNet-LLIE.git

## Peta Branch & Dokumentasi per Pertemuan

Agar artefak Tugas Terstruktur (TS) dan UAS tertata rapi sesuai tahapan juknis:

| Pertemuan | Branch & Tag | Fokus Luaran | Dokumentasi Khusus |
| :--- | :--- | :--- | :--- |
| **Minggu ke-13 (TS)** | [`week-13-implementation`](https://github.com/rakaalpiansyah/IG-NAFNet-LLIE/tree/week-13-implementation) (`v1.0-week13-ts`) | Source code modular, unit test offline, split terkunci `435/50`, model awal `E1`, `E2`, `E5` | [Minggu 13: Implementasi](docs/Minggu_13_Implementasi.md) |
| **Minggu ke-14 (UAS)** | [`week-14-evaluation`](https://github.com/rakaalpiansyah/IG-NAFNet-LLIE/tree/week-14-evaluation) (`v1.1-week14-eval`) | Training penuh 150 epoch `E1`-`E5`, evaluasi `eval15`, studi ablasi, analisis kasus gagal | [Minggu 14: Hasil & Analisis](docs/Minggu_14_Hasil_Eksperimen_dan_Analisis.md) |
| **Utama (`main`)** | [`main`](https://github.com/rakaalpiansyah/IG-NAFNet-LLIE) | Sinkronisasi kode terbaru & tautan seluruh capaian proyek | [README.md](README.md) |

## Struktur Kode

- `configs/`: konfigurasi terkunci untuk 5 skenario eksperimen (`e1_zero_dce.yaml` hingga `e5_ig_nafnet_ycbcr.yaml`).
- `data/`: `LOLDataset` (deteksi folder flat/nested, pemisahan deterministik `435/50` dengan `seed=42`, kunci pengaman `eval15`), `SIDDDataset` (format `.mat` maupun PNG), dan `UnpairedImageDataset`.
- `models/`: `IG_NAFNet` (`IlluminationEstimator` + `IlluminationGate`), kontrol ablasi `NAFNet`, `ZeroDCE`, `Retinexformer`, serta kontrak inferensi bersama (`build_model`, `load_model`, `enhance_image`).
- `utils/`: transformasi `rgb_to_ycbcr`, `YCbCrDecoupledLoss`, `ZeroDCELoss`, profiler metrik (`PSNR`, `SSIM`, `LPIPS`, `NIQE`, `Params`, `FLOPs`, latency), serta visualisasi bertema gelap (`#000000`).
- `train.py` & `evaluate.py`: runner pelatihan PyTorch (AMP FP16 otomatis saat CUDA tersedia) dan evaluasi terproteksi.
- `notebooks/run_kaggle.ipynb`: runner 4 cell untuk pelatihan di Kaggle GPU.

## Setup Lokal (Python 3.11 + Pengujian Offline)

Perangkat tanpa GPU NVIDIA menjalankan pengembangan kode dan seluruh verifikasi `pytest` secara offline pada virtual environment `Python 3.11`:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install pyyaml numpy pillow scipy h5py matplotlib tqdm pytest lpips thop streamlit
.\.venv\Scripts\python.exe -m pytest -v
```

Untuk menjalankan aplikasi demo interaktif Streamlit (**Sprint 2** UAS) secara lokal dengan bobot model di `outputs/minggu14/*/best.pth`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
.\.venv\Scripts\streamlit.exe run app.py
```

Catatan keamanan repo publik: `.gitignore` memblokir `.env*`, `kaggle.json`, seluruh berkas bobot `.pth`/`.pt`, raw dataset, serta hasil run eksperimen.

## Panduan Pelatihan di Kaggle GPU (Minggu 13 dan Minggu 14)

1. Buka Kaggle Notebooks lalu unggah atau impor `notebooks/run_kaggle.ipynb`.
2. Aktifkan input dataset **`soumikrakshit/lol-dataset`**, atur **Accelerator** ke GPU (`T4 x2` atau `P100`), dan aktifkan **Internet ON**.
3. Jalankan Cell 1 (clone repo GitHub) dan Cell 2 (pasang `lpips`/`thop`/`pyiqa`, verifikasi `pytest`, lalu bekukan `splits/lol_v1_split.json`).
4. Pada **Minggu ke-13 (TS)**, jalankan Cell 3 untuk model awal:
   - `E1` penuh (50 epoch): `--config configs/e1_zero_dce.yaml --stop-after-epoch 50`
   - `E2` awal (lanjut di Minggu 14): `--config configs/e2_nafnet_l1.yaml --stop-after-epoch 50`
   - `E5` sanity check awal: `--config configs/e5_ig_nafnet_ycbcr.yaml --stop-after-epoch 25`
5. Pada **Minggu ke-14 (UAS)**, lanjutkan run `E2`-`E5` dengan `--resume auto --stop-after-epoch 150` (jadwal `CosineAnnealingLR` tetap memakai `T_max=150`), lalu jalankan evaluasi final sekali pada `eval15`:

```bash
python evaluate.py --config configs/e5_ig_nafnet_ycbcr.yaml --ckpt /kaggle/working/outputs/e5_ig_nafnet/best.pth --data-dir /kaggle/input/lol-dataset --out-dir /kaggle/working/eval_e5 --split test --confirm-final-test
```

6. Untuk demo interaktif presentasi UAS (**Sprint 2**, Minggu ke-15 hingga ke-16), aplikasi web **Streamlit** (`app.py`) bertema gelap (*dark-optics*) akan menggunakan kontrak `load_model` dan `enhance_image` dari repositori ini dengan bobot `.pth` lokal hasil unduhan dari Kaggle Output.

## Panduan Kerja & Arsitektur Demo Menuju UAS (`Sprint 2`)

Evaluasi tanpa referensi `NIQE` telah dijalankan pada **40 citra gelap dunia nyata unpaired** (`24 DICM`, `9 LIME`, `5 ExDark`, `2 NPE`) melalui skrip `scripts/prepare_smartphone_photos.py` dan `scripts/run_niqe_benchmark.py`. Sistem demo interaktif **Optical Darkroom Studio** (`app.py`, `demo/inference_service.py`, `demo/optical_viewer.py`, `demo/compare_components.py`) beserta unit test lengkap telah dibangun penuh di `main`. Dokumentasi peran dan kontrak kode tim tersedia pada berkas berikut:
- [Panduan Tugas, Kontrak Kode, dan Aturan Tim](docs/Panduan_Tugas_dan_Aturan_Tim.md): pembagian 4 peran *full-code* tanpa konflik merge, spesifikasi tanda tangan fungsi, unit test `pytest`, serta aturan kerja (`Plan -> Eksekusi -> Verifikasi -> Peer Review`).
- [DESIGN.md](DESIGN.md): kontrak desain *dark-optics*, rasio kontras WCAG AA terverifikasi, konfigurasi `.streamlit/config.toml`, dan daftar larangan anti-slop untuk `app.py`.
- [Templat Pull Request](.github/PULL_REQUEST_TEMPLATE.md): daftar periksa wajib sebelum menggabungkan branch fitur (`feat/...`) ke `main`.

## Hasil Model Awal Minggu ke-13 (Validasi 50 Citra LOL-v1)

Dataset `our485/` dibekukan deterministik (`seed=42`) ke `splits/lol_v1_split.json` (`435` train / `50` val), sedangkan `eval15` tetap terkunci hingga evaluasi akhir Minggu ke-14. Ringkasan pelatihan awal pada GPU Kaggle:

| Eksperimen | Model & Loss | Epoch Dijalankan | Val Loss Terbaik | Val PSNR Terbaik (dB) | Epoch Terakhir | Status Lanjutan Minggu ke-14 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **E1** | `ZeroDCE` (Non-reference) | 50 / 50 | `0.5255` (ep 47) | `16.1729` (ep 1) | `12.9502 dB` (`loss=0.5388`) | Selesai (baseline non-denoiser terverifikasi) |
| **E2** | `NAFNet-w32` (L1 RGB) | 50 / 150 | `0.0939` (ep 50) | `20.3658` (ep 44) | `20.3411 dB` (`lr=1.50e-4`) | Lanjut `--resume` ke epoch 150 |
| **E5** | `IG-NAFNet` (YCbCr Decoupled) | 25 / 150 | `0.1163` (ep 23) | `20.1040` (ep 20, `SSIM=0.7992`) | `19.8654 dB` (`lr=1.87e-4`) | Lanjut `--resume` ke epoch 150 |

Profil `IG-NAFNet` (`E5`): `3.2293M` parameter, `9.6263 GFLOPs` (input `256 x 256`), waktu inferensi `39.885 ms`.

![Kurva Konvergensi E5 IG-NAFNet](assets/week13/e5_ig_nafnet_curves.png)
![Perbandingan Zoom-In 3x Validasi E5](assets/week13/e5_val_zoom_comparison.png)

## Hasil Evaluasi Final Minggu ke-14 (LOL-v1 `eval15` & 40 Citra Unpaired `NIQE`)

Pelatihan penuh hingga `150` epoch (`E2`-`E5`), evaluasi tunggal `eval15`, serta evaluasi `NIQE` tanpa acuan pada `40` citra dunia nyata (`DICM/LIME/ExDark/NPE`; baseline input mentah `NIQE = 4.2090`) merangkum hasil berikut:

| Eksperimen | Model & Loss | Epoch | Params (M) | FLOPs (G) | Latency (ms) | PSNR `eval15` (dB) | SSIM `eval15` | LPIPS `eval15` | NIQE Unpaired (40) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E1** | `ZeroDCE` (Non-ref) | 50 | `0.0794` | `5.1905` | `11.431` | `13.3858` | `0.4612` | `0.5824` | `4.9887` |
| **E2** | `NAFNet-w32` (L1 RGB) | 150 | `3.0846` | `8.4855` | `31.250` | `20.5158` | `0.7670` | `0.2454` | `3.7380` |
| **E3** | `Retinexformer` (L1 RGB) | 150 | `1.3083` | `12.4560` | `41.293` | `20.6750` | `0.7687` | `0.2293` | `3.7484` |
| **E4** | `IG-NAFNet` (Charb RGB) | 150 | `3.2293` | `9.6263` | `34.113` | `20.5731` | `0.7671` | `0.2450` | **`3.6855`** |
| **E5** | **`IG-NAFNet` (YCbCr)** | 150 | `3.2293` | `9.6263` | `39.678` | **`20.7185`** | **`0.7921`** | **`0.2167`** | `3.7862` |

![Grafik Ablasi E1-E5 eval15](assets/week14/ablation_bar_eval15.png)
![Grafik NIQE Unpaired 40 Citra](assets/week14/niqe_bar_unpaired.png)
![Perbandingan Kualitatif E1-E5 eval15](assets/week14/qualitative_e1_to_e5_bookshelf.png)
![Komparasi Kualitatif Unpaired LIME/10](assets/week14/unpaired_night_comparison.png)
