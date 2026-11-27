# IG-NAFNet-LLIE

Restorasi simultan dan reduksi noise citra minim cahaya (*low-light image enhancement & denoising*) menggunakan arsitektur **Illumination-Guided NAFNet (IG-NAFNet)** dan fungsi **Luminance-Chrominance (YCbCr BT.601) Decoupled Loss**.

Repositori Resmi: https://github.com/rakaalpiansyah/IG-NAFNet-LLIE.git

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
.\.venv\Scripts\python.exe -m pip install pyyaml numpy pillow scipy h5py matplotlib tqdm pytest lpips thop
.\.venv\Scripts\python.exe -m pytest -v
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

6. Untuk demo interaktif presentasi UAS (**Sprint 2**, Minggu ke-15 hingga ke-16), server web FastAPI dan antarmuka dark-optics kustom akan menggunakan kontrak `load_model` dan `enhance_image` dari repositori ini dengan bobot `.pth` lokal hasil unduhan dari Kaggle Output.
