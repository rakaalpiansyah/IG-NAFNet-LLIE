# Panduan Tugas, Kontrak Kode, dan Aturan Tim (4 Anggota Full-Code)

Dokumen ini menjadi pedoman teknis resmi tim beranggotakan **4 mahasiswa** pada repositori `IG-NAFNet-LLIE` untuk menyelesaikan sisa **Minggu ke-14 (Evaluasi Lapangan NIQE)** hingga **Minggu ke-15 sampai ke-16 (UAS: Sistem Demo Streamlit Full-Code dan Visualisasi Komparatif)**.

Seluruh anggota berkontribusi langsung dalam bentuk **kode Python modular, unit test `pytest`, dan integrasi repositori** dengan kepemilikan file yang terpisah rapi agar tidak terjadi konflik merge. Pemetaan akun pada tabel di bawah boleh ditukar antar-4 anggota bila disepakati bersama.

---

## 1. Status Terkini Repositori & Sisa Tugas Menuju UAS

Branch yang sudah dibekukan untuk arsip penilaian sebelumnya jangan diubah langsung:
- `week-13-implementation` (tag `v1.0-week13-ts`): kode inti PyTorch modular, split terkunci `435 train / 50 val` ([splits/lol_v1_split.json](../splits/lol_v1_split.json)), unit test awal, serta model awal `E1`, `E2`, `E5`.
- `week-14-evaluation` (tag `v1.1-week14-eval`): pelatihan penuh `150` epoch `E1` sampai `E5`, evaluasi `eval15`, studi ablasi, kasus gagal `780.png`, dan 5 grafik `assets/week14/`.
- **`main`**: branch integrasi aktif tempat seluruh pekerjaan terbaru (`v1.2-uas-final`) digabungkan: demo interaktif Optical Darkroom Studio (`app.py`), uji `NIQE` pada 40 citra dunia nyata (`DICM/LIME/ExDark/NPE`), grafik publikasi, dan 52 unit test terintegrasi.

Ringkasan 4 sub-sistem kode untuk penutupan UAS:
1. **Pipeline Data Unpaired & Benchmark NIQE (`Anggota 1`)**: kurasi + bersihkan EXIF `40` citra gelap (`12` indoor redup, `12` outdoor malam, `8` tekstur/teks, `8` kasus batas highlight) dari `DICM/LIME/ExDark/NPE` ([unpaired_niqe_manifest.json](../assets/week14/unpaired_niqe_manifest.json)), jalankan `evaluate.py --split unpaired` (`E4` `3.6855`, `E5` `3.7862` vs input `4.2090`), lalu perbarui tabel laporan Minggu 14 (anggota tetap dapat menambahkan foto kamera HP pribadi kapan saja lewat skrip yang sama).
2. **Service Inferensi & Registry Model (`Anggota 2`)**: membangun paket `demo/` bagian backend (`demo/__init__.py`, `demo/model_registry.py`, `demo/inference_service.py`) yang membungkus `load_model` dan `enhance_image` serta menyediakan 3 preset uji offline.
3. **Antarmuka Aplikasi Web Streamlit (`Anggota 3`)**: membangun `.streamlit/config.toml`, `demo/ui_styles.py`, `app.py`, `requirements-demo.txt`, dan pengujian UI headless memakai `streamlit.testing.v1.AppTest` sesuai [DESIGN.md](../DESIGN.md).
4. **Komponen Visualisasi Komparatif & Grafik NIQE (`Anggota 4`)**: membangun `demo/compare_components.py` (slider komparasi, crop *zoom-in `3x`*, grid multi-model untuk dipakai langsung oleh `app.py`) serta `scripts/generate_niqe_figures.py` untuk merender grafik 300-DPI hasil `NIQE` foto lapangan.

---

## 2. Pembagian 4 Peran Full-Code & Kepemilikan File

| Peran & Label GitHub | Calon PIC (Publik) | Branch Fitur | File Kode & Test yang Dimiliki | File Terkunci (Baca Saja) |
| :--- | :--- | :--- | :--- | :--- |
| **Anggota 1**: Data Smartphone & Pipeline NIQE (`role:data-niqe`) | `@nazwaym` | `feat/data-smartphone-niqe` | `scripts/prepare_smartphone_photos.py`, `scripts/run_niqe_benchmark.py`, `tests/test_smartphone_niqe_pipeline.py`, pembaruan tabel NIQE di `docs/Minggu_14_Hasil_Eksperimen_dan_Analisis.md` | `splits/lol_v1_split.json`, `configs/*.yaml`, `models/` |
| **Anggota 2**: Registry Model & Inference Service (`role:inference-service`) | Anggota ke-4 (isi `@username` setelah accept invite) | `feat/demo-inference-service` | `demo/__init__.py`, `demo/model_registry.py`, `demo/inference_service.py`, `assets/demo_presets/*`, `tests/test_inference_service.py` | `models/ig_nafnet.py`, `train.py`, `evaluate.py`, `utils/metrics.py` |
| **Anggota 3**: Frontend Streamlit & Automated UI Test (`role:streamlit-ui`) | `@Sabillaagrn` | `feat/streamlit-app-ui` | `.streamlit/config.toml`, `demo/ui_styles.py`, `app.py`, `requirements-demo.txt`, `tests/test_streamlit_app.py` | `demo/model_registry.py`, `demo/inference_service.py`, `models/` |
| **Anggota 4**: Visual Analytics & Compare Components (`role:visual-analytics`) | `@zalfa455` | `feat/visual-compare-tools` | `demo/compare_components.py`, `scripts/generate_niqe_figures.py`, `assets/week14/niqe_bar_unpaired.png`, `assets/week14/unpaired_night_comparison.png`, `tests/test_visual_components.py` | `app.py`, `demo/inference_service.py`, `models/`, `configs/` |

Aturan koordinasi: jika `Anggota 3` membutuhkan penyesuaian parameter pada `demo/inference_service.py` atau `demo/compare_components.py`, ajukan komentar di Issue/PR pemilik file bersangkutan, jangan mengedit file milik anggota lain tanpa kesepakatan.

---

## 3. Tugas Kolektif Wajib: Pengambilan 40 Foto Malam Smartphone

Setiap dari 4 anggota tim wajib menyetor **10 foto malam asli** (total **40 foto**), lalu dikirim ke koordinator (`Anggota 1 / @nazwaym`):

- Komposisi tiap orang (10 foto):
  1. `3` foto ruangan indoor sangat redup (sudut kamar, meja kerja gelap, rak buku atau koridor minim cahaya).
  2. `3` foto outdoor malam (halaman, gang, area parkir redup tanpa sorotan lampu langsung ke lensa).
  3. `2` foto objek bertekstur halus atau tulisan kecil di kondisi gelap (kemasan, buku, rambu) untuk uji ketajaman detail.
  4. `2` foto kasus batas yang memadukan bayangan gelap dan lampu jalan/kendaraan menyala terang.
- Pengaturan wajib kamera smartphone saat memotret:
  1. **Flash OFF** dan **Night Mode / Mode Malam OFF** agar noise sensor asli tidak diproses oleh firmware kamera.
  2. Gunakan aspek rasio **4:3 (mendatar)** atau **3:4 (tegak)** dan hindari zoom digital ekstrem.
  3. Kirim lewat WhatsApp/Telegram sebagai **Document / File asli** (bukan menu Photo/Gallery agar bebas kompresi ulang).
- Simpan di folder lokal (dikecualikan oleh `.gitignore`): `data/raw/smartphone_night/` dengan penamaan seragam `m<1..4>_<kategori>_<01..10>.jpg` (misal `m1_indoor_01.jpg`).

---

## 4. Kontrak Kode & Spesifikasi Lengkap per Anggota

### 4.1 Setup Lingkungan Kerja Lokal (Wajib untuk Semua Anggota)

Jalankan perintah berikut dari akar folder `IG-NAFNet-LLIE` pada PowerShell Windows memakai Python `3.11`:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install pyyaml numpy pillow scipy h5py matplotlib tqdm pytest lpips thop streamlit pyiqa
.\.venv\Scripts\pytest.exe -v
```

Pastikan `pytest -v` menampilkan minimal `32 passed` sebelum membuat branch fitur.

---

### 4.2 Spesifikasi Full-Code Anggota 1 (`role:data-niqe`): Data Smartphone & Benchmark NIQE

**Branch**: `feat/data-smartphone-niqe`  
**Issue Terkait**: `#6` (koleksi bersama), `#7`, `#8`, `#9`

**1. Modul `scripts/prepare_smartphone_photos.py`** (Issue `#7`):
- `strip_exif_and_resize(src_path: Path, dst_path: Path, max_side: int = 1024) -> tuple[int, int]`
  - Mengorientasikan piksel sesuai tag orientasi dengan `ImageOps.exif_transpose`, mengonversi ke mode `RGB`, menyalin array piksel bersih agar 0 metadata EXIF/GPS ikut tersimpan, mengecilkan proporsional dengan `Image.Resampling.LANCZOS` jika `max(width, height) > max_side`, menyimpan file dengan penamaan standar, dan mengembalikan `(width, height)`.
- `validate_smartphone_folder(input_dir: Path, expected_count: int = 40) -> dict[str, Any]`
  - Memeriksa jumlah berkas citra sah, mendeteksi ekstensi terlarang/file korup yang gagal dibuka PIL, serta mengembalikan ringkasan `{"total_valid": int, "corrupt_files": list[str], "meets_quota": bool}`.
- `prepare_batch(input_dir: Path, output_dir: Path, max_side: int = 1024) -> list[dict[str, Any]]`
  - Menjalankan `strip_exif_and_resize` ke seluruh citra sah di `input_dir`, menuliskan `output_dir/manifest.json`, dan melewatkan file korup secara eksplisit ke daftar error tanpa menghentikan batch.

**2. Modul `scripts/run_niqe_benchmark.py` & Pembaruan Laporan Minggu 14** (Issue `#8` & `#9`):
- Memanggil `evaluate_run` dari [evaluate.py](../evaluate.py) dalam mode `--split unpaired` pada `data/processed/smartphone_night` untuk kelima bobot lokal `outputs/minggu14/<exp>/best.pth` (`E1` sampai `E5`).
- Menghasilkan `outputs/minggu14/niqe_summary.json` (berisi `experiment`, `niqe`, `latency_ms`, `num_images`, validasi bebas `NaN`) dan menyisipkan baris tabel Markdown siap salin untuk [Minggu_14_Hasil_Eksperimen_dan_Analisis.md](Minggu_14_Hasil_Eksperimen_dan_Analisis.md).
- Issue `#9`: mengganti seluruh placeholder tabel `NIQE` pada `docs/Minggu_14_Hasil_Eksperimen_dan_Analisis.md` dengan angka riil dari `niqe_summary.json` (telah terisi: `E1 4.9887`, `E2 3.7380`, `E3 3.7484`, `E4 3.6855`, `E5 3.7862`, input mentah `4.2090`) dan menautkan grafik perbandingan.

**3. Pengujian Wajib `tests/test_smartphone_niqe_pipeline.py`**:
- `test_strip_exif_removes_metadata_and_preserves_aspect_ratio`: menyuntikkan EXIF GPS/Orientation sintetis lalu memastikan keluaran 0 EXIF dan dimensi `<= max_side`.
- `test_validate_smartphone_folder_flags_corrupt_image`: menyisipkan berkas `.jpg` korup agar terdeteksi di `corrupt_files` tanpa crash.
- `test_prepare_batch_creates_manifest`: memverifikasi `manifest.json` terbentuk dengan jumlah item akurat.
- `test_run_niqe_benchmark_formats_markdown_without_nan`: memakai mock hasil metrik untuk menguji pembuatan `niqe_summary.json` dan validasi anti-`NaN`.

---

### 4.3 Spesifikasi Full-Code Anggota 2 (`role:inference-service`): Backend Registry & Inference Service

**Branch**: `feat/demo-inference-service`  
**Issue Terkait**: `#10`, `#11`, `#12`

**Prinsip penting**: Dilarang memodifikasi `models/ig_nafnet.py`, `models/__init__.py`, atau `evaluate.py`. Gunakan kontrak resmi `load_model` dan `enhance_image` dari [models/__init__.py](../models/__init__.py) serta `compute_psnr` dan `compute_ssim` dari [utils/metrics.py](../utils/metrics.py).

**1. Modul `demo/model_registry.py`** (Issue `#10`):

```python
from dataclasses import dataclass
from pathlib import Path
import torch.nn as nn

@dataclass(frozen=True)
class ModelSpec:
    key: str          # "e1", "e2", "e3", "e4", "e5"
    label: str        # Misal: "E5 - IG-NAFNet (YCbCr Decoupled)"
    config_path: Path
    ckpt_path: Path
    available: bool

def list_available_models(
    ckpt_root: Path = Path("outputs/minggu14"),
    config_root: Path = Path("configs"),
) -> list[ModelSpec]:
    """Memetakan E1-E5 ke file config dan best.pth, menandai available=False bila bobot belum ada."""

def get_cached_model(spec: ModelSpec, device: str = "cpu") -> nn.Module:
    """Memuat bobot sekali per kombinasi (key, ckpt_path, device) menggunakan cache in-memory."""
```

Pemetaan wajib 5 skenario:
- `e1`: `configs/e1_zero_dce.yaml` -> `<ckpt_root>/e1_zero_dce/best.pth`
- `e2`: `configs/e2_nafnet_l1.yaml` -> `<ckpt_root>/e2_nafnet_l1/best.pth`
- `e3`: `configs/e3_retinexformer_l1.yaml` -> `<ckpt_root>/e3_retinexformer/best.pth`
- `e4`: `configs/e4_ig_nafnet_charb.yaml` -> `<ckpt_root>/e4_ig_nafnet_chb/best.pth`
- `e5`: `configs/e5_ig_nafnet_ycbcr.yaml` -> `<ckpt_root>/e5_ig_nafnet/best.pth`

**2. Modul `demo/inference_service.py` & `demo/__init__.py`** (Issue `#10` & `#11`):

```python
from pathlib import Path
from typing import Any
from PIL import Image

def validate_and_resize_pil(image: Image.Image, max_side: int = 1280) -> Image.Image:
    """Konversi ke RGB, tolak dimensi nol/kosong dengan ValueError, resize proporsional bila > max_side."""

def run_restoration(
    image: Image.Image,
    model_key: str,
    gt_image: Image.Image | None = None,
    ckpt_root: Path = Path("outputs/minggu14"),
    config_root: Path = Path("configs"),
    max_side: int = 1280,
) -> dict[str, Any]:
    """Kembalikan restored (PIL.Image), input_resized (PIL.Image), latency_ms (float),
    width (int), height (int), psnr (float | None), ssim (float | None)."""

def list_demo_presets(preset_root: Path = Path("assets/demo_presets")) -> list[dict[str, Any]]:
    """Kembalikan daftar 3 preset offline: name, description, low_path, gt_path (opsional)."""
```

- Issue `#11`: menyiapkan 3 preset citra ringan (total < `3 MB`) pada `assets/demo_presets/`:
  1. `lol_indoor`: sampel gelap dari `eval15` disertai ground truth agar metrik `PSNR`/`SSIM` bisa diuji langsung.
  2. `highlight_780`: sampel kasus batas `eval15/780.png` (dengan ground truth bila tersedia di preset aman Git).
  3. `smartphone_night`: 1 sampel foto malam tim bebas EXIF (dipilih dari hasil Anggota 1).
- Issue `#12`: menulis test integrasi end-to-end dengan checkpoint sintetis sementara, memeriksa seluruh suite `.\.venv\Scripts\pytest.exe -v` lulus 100%, mengecek kebersihan Git (0 `.pth`/`.zip`/file sementara), dan verifikasi readiness rilis `v1.2-uas-final`.

**3. Pengujian Wajib `tests/test_inference_service.py`**:
- `test_list_available_models_marks_missing_checkpoints`: verifikasi `available=False` ketika folder `ckpt_root` kosong tanpa crash.
- `test_get_cached_model_hits_cache_and_raises_on_missing`: verifikasi pemanggilan kedua memakai objek model yang sama di cache dan `FileNotFoundError` terstruktur saat bobot tidak ada.
- `test_run_restoration_end_to_end_with_synthetic_ckpt`: simpan state `IG_NAFNet` mini ke `tmp_path`, jalankan `run_restoration` dengan dan tanpa `gt_image`, verifikasi keys output, tipe `PIL.Image`, `latency_ms > 0`, serta nilai `psnr` dan `ssim`.
- `test_validate_and_resize_pil_caps_max_side`: uji gambar `2560 x 1440` diperkecil ke sisi maksimum `1280`.

---

### 4.4 Spesifikasi Full-Code Anggota 3 (`role:streamlit-ui`): Aplikasi Web Streamlit & Automated UI Test

**Branch**: `feat/streamlit-app-ui`  
**Issue Terkait**: `#13`, `#14`, `#15`

Mengonsumsi layanan `demo.inference_service` (Anggota 2) dan komponen visual `demo.compare_components` (Anggota 4), serta wajib mematuhi seluruh token warna WCAG AA, state UI, dan larangan anti-slop pada [DESIGN.md](../DESIGN.md).

**1. Konfigurasi & Styling** (Issue `#13`):
- `.streamlit/config.toml`: persis sesuai kontrak di Section 3 [DESIGN.md](../DESIGN.md) (`base="dark"`, `#000000`, `#09090B`, `#FFFFFF`, `#93C5FD`).
- `demo/ui_styles.py`:
  - `inject_dark_optics_css() -> str`: menyuntikkan aturan tipografi tabular untuk angka metrik, border hairline `#71717A`, `:focus-visible` `2px solid #93C5FD`, tombol tinggi minimal `44px`, dan nol horizontal overflow.
  - `render_metric_cards(result: dict[str, Any]) -> None`: menampilkan 4 kolom `st.metric` bersih (`Latency (ms)`, `Resolusi`, `PSNR (dB)`, `SSIM`), menampilkan `"-"` secara jujur bila tanpa ground truth (`unpaired`).

**2. Aplikasi Utama `app.py` & `requirements-demo.txt`** (Issue `#13` & `#14`):
- **Sidebar (`Mode Operate`)**:
  - `st.file_uploader` menerima `jpg`, `jpeg`, `png` dengan `label_visibility="visible"`.
  - 3 tombol muat cepat preset offline memanggil `list_demo_presets()`.
  - `st.radio` / `st.selectbox` memilih skenario `E1` sampai `E5` dari `list_available_models()`, menonaktifkan/memberi keterangan jelas bila bobot lokal belum tersedia.
  - Kendali *Before/After split ratio* (`0.0` sampai `1.0`) serta koordinat fokus zoom `center_x`, `center_y` memakai `st.slider` sehingga 100% bisa dioperasikan lewat keyboard (`Tab` dan tombol panah).
- **Kanvas Utama (`Mode Experience`)**:
  - Tab 1 (`Inspeksi Tunggal`): gambar komparasi *Before/After* berdampingan atau terbelah dari `build_before_after_blend`, pasangan zoom `3x` dari `make_zoom_crop`, dan `render_metric_cards`.
  - Tab 2 (`Bandingkan Semua Model`): memicu `build_multi_model_strip` untuk seluruh model yang tersedia pada `ckpt_root`.
- **State UI Nyata**: `Empty` (instruksi ringkas + preset siap klik), `Loading` (`st.spinner(...)`), `Error` (kotak galat ramah `#FCA5A5` tanpa traceback mentah).
- `requirements-demo.txt`: dependensi minimal untuk menjalankan `streamlit run app.py`.

**3. Pengujian Wajib `tests/test_streamlit_app.py`** (Issue `#15`):
- Memakai `streamlit.testing.v1.AppTest.from_file("app.py")` dalam mode headless `pytest` tanpa server manual:
  - `test_app_renders_empty_state_without_exception`: verifikasi `app.run()` bersih tanpa exception saat bobot `.pth` belum tersedia maupun saat state awal.
  - `test_app_preset_selection_updates_view`: memverifikasi pemilihan preset dan interaksi kontrol berjalan tanpa error UI.
- Ditambah verifikasi manual pada `streamlit run app.py`: 0 error Console DevTools, rapi di viewport `1280 x 720`, `1920 x 1080`, dan `390 x 844`.

---

### 4.5 Spesifikasi Full-Code Anggota 4 (`role:visual-analytics`): Komponen Visualisasi & Grafik NIQE

**Branch**: `feat/visual-compare-tools`  
**Issue Terkait**: `#16`, `#17`, `#18`

**1. Modul `demo/compare_components.py`** (Issue `#16` & `#17`, dipakai langsung oleh `app.py` Anggota 3):

```python
from PIL import Image

def build_before_after_blend(
    before_img: Image.Image,
    after_img: Image.Image,
    split_ratio: float = 0.5,
) -> Image.Image:
    """Menggabungkan sisi kiri (before) dan kanan (after) dengan garis pemisah putih tipis di split_ratio."""

def make_zoom_crop(
    low_img: Image.Image,
    restored_img: Image.Image,
    center_x: float = 0.5,
    center_y: float = 0.5,
    crop_ratio: float = 0.25,
    scale: int = 3,
) -> tuple[Image.Image, Image.Image]:
    """Mengembalikan pasangan crop zoom-in berdampingan menggunakan NEAREST agar struktur piksel noise terlihat jelas."""

def build_multi_model_strip(
    labeled_images: list[tuple[str, Image.Image]],
    max_cols: int = 3,
) -> Image.Image:
    """Menyusun grid perbandingan berlatar #000000 dengan label nama model pada tiap ubin."""
```

- Pastikan input berdimensi berbeda atau out-of-range (`split_ratio` di luar `[0, 1]`, `center_x`/`center_y` dekat tepi gambar) ditangani aman memakai clamping dan validasi ukuran sebelum menempel piksel.

**2. Modul `scripts/generate_niqe_figures.py`** (Issue `#18`):
- Membaca hasil `outputs/minggu14/niqe_summary.json` (dari Anggota 1) maupun folder hasil restorasi lapangan untuk merender dua aset publikasi beresolusi 300 DPI di latar `#000000`:
  1. `assets/week14/niqe_bar_smartphone.png`: grafik batang horizontal perbandingan skor `NIQE` (`E1` sampai `E5` pada 40 foto malam smartphone, menyorot `E5` dengan warna `#FDE68A`).
  2. `assets/week14/smartphone_night_comparison.png`: strip perbandingan kualitatif (`Input` vs `E1` vs `E3` vs `E5`) pada 2 foto malam terbaik tim memakai `make_zoom_crop` dan `build_multi_model_strip`.

**3. Pengujian Wajib `tests/test_visual_components.py`**:
- `test_build_before_after_blend_respects_split_and_bounds`: verifikasi separuh kiri berasal dari `before_img`, kanan dari `after_img`, dan clamp `split_ratio` `< 0` atau `> 1` tetap aman.
- `test_make_zoom_crop_clamps_corners_and_upscales`: uji titik pusat `(0.0, 0.0)` dan `(1.0, 1.0)` tidak menyebabkan crop kosong atau out-of-bounds.
- `test_build_multi_model_strip_grid_layout`: uji penyusunan `1`, `3`, dan `5` gambar ke grid valid berukuran non-nol.
- `test_generate_niqe_figures_saves_pngs`: memakai `tmp_path` + `niqe_summary.json` sintetis untuk memastikan kedua berkas `.png` tergenerate dengan header valid.

---

## 5. Aturan Kerja Profesional Tim (Terpadu)

Seluruh anggota wajib mematuhi 5 standar disiplin di bawah agar kode bersih saat ditinjau rekan setim maupun dosen penguji:

### 5.1 Alur 4 Gerbang (`Superpowers` Discipline)
1. **Plan & Prasyarat**: baca spesifikasi kontrak di dokumen ini dan [DESIGN.md](../DESIGN.md) sebelum menulis kode, lalu buat branch fitur `feat/...` dari `main` terbaru (`git pull origin main`).
2. **Implementasi & TDD**: untuk setiap modul Python baru (`scripts/`, `demo/`), tulis unit test yang gagal lebih dulu (*Red*), implementasikan kode minimal hingga lulus (*Green*), lalu rapikan duplikasi (*Refactor*).
3. **Verifikasi Sebelum Klaim Selesai**: dilarang menyatakan tugas selesai berdasarkan perkiraan. Wajib jalankan `.\.venv\Scripts\pytest.exe -v` (dan uji browser untuk `app.py`) setelah perubahan terakhir, lalu sertakan log output aslinya di Pull Request.
4. **Peer Review**: setiap PR wajib direview minimal oleh 1 anggota tim lain memakai templat PR sebelum di-merge ke `main`.

### 5.2 Kebersihan Kode & Komentar (`Full-Output` + `Anti-Slop Code`)
1. **Kode Utuh Siap Jalan**: dilarang meninggalkan placeholder seperti `...`, `# implementasikan nanti`, `# TODO: lengkapi`, atau fungsi stub kosong pada PR yang diajukan merge.
2. **Komentar Bernilai Saja**: komentar cukup 1 sampai 2 baris polos yang menjelaskan *alasan teknis*, *batasan kontrak*, atau *kasus tepi non-jelas* (contoh: `# NEAREST interpolation keeps raw sensor noise structure visible at 3x zoom.`).
3. **Larangan Komentar Sampah**: dilarang menaruh garis pemisah ASCII (`# ========`, `# --------`), huruf kapital semua (`# MAIN LOGIC`), emoji di kode/komentar, penutup blok (`# End of function`), atau narasi yang mengulang isi baris kode di bawahnya.
4. **Fungsi Ringkas**: pisah helper terfokus bila fungsi tumbuh panjang, hindari duplikasi blok logika yang hampir sama.

### 5.3 Standar Antarmuka & Aksesibilitas (`DESIGN.md` Gate)
1. Seluruh kode UI pada `demo/ui_styles.py` dan `app.py` wajib mematuhi token warna WCAG AA, state `Empty`/`Loading`/`Error`, fokus keyboard `:focus-visible`, serta daftar larangan anti-slop di [DESIGN.md](../DESIGN.md).
2. Jika menambah warna baru, wajib mengujinya dengan skrip pemeriksa rasio kontras (`>= 4.5:1` teks normal, `>= 3.0:1` batas non-teks).

### 5.4 Integritas Teknis & Dokumentasi (`Humanizer` + Anti-Fabrikasi)
1. **Nol Fabrikasi**: dilarang mengarang angka metrik atau menyalin nilai `NIQE` palsu ke laporan maupun uji; semua angka wajib berasal dari keluaran nyata `evaluate.py`.
2. **Gaya Teks Bersih**: dilarang memakai tanda pisah `em-dash` (`U+2014`) maupun `en-dash` (`U+2013`), pembuka basa-basi, dan kosakata klise AI.

### 5.5 Keamanan Repositori Git
- Sebelum `git add`, selalu cek `git status`.
- Dilarang memasukkan berkas `.pth`, `.pt`, `.zip`, `.env`, kredensial `kaggle.json`, 40 foto mentah beresolusi penuh, atau file pribadi ke dalam commit GitHub.

---

## 6. Peta 18 GitHub Issues Full-Code (4 Anggota)

| No | Milestone | Judul Issue | Penanggung Jawab | Target Modul & Test |
| :--- | :--- | :--- | :--- | :--- |
| `#1` | M1 (Arsip) | `[W11] Studi Literatur 6 Paper Inti & Proposal Final Project` | Seluruh Tim | `Done` (arsip Minggu 11) |
| `#2` | M1 (Arsip) | `[W12] Rancangan Eksperimen Teknis & Pitch Deck 5 Slide` | Seluruh Tim | `Done` (arsip Minggu 12) |
| `#3` | M1 (Arsip) | `[W13] Implementasi Modular IG-NAFNet, Split 435/50, & Model Awal E1/E2/E5` | Seluruh Tim | `Done` (`v1.0-week13-ts`) |
| `#4` | M1 (Arsip) | `[W14] Training Penuh 150 Epoch (E1-E5) & Evaluasi Final LOL-v1 eval15` | Seluruh Tim | `Done` (`v1.1-week14-eval`) |
| `#5` | M1 (Arsip) | `[W14] Visualisasi Ablasi Dark-Optics & Laporan Analisis Minggu 14` | Seluruh Tim | `Done` (`assets/week14/`, 32 test lulus) |
| `#6` | M2 (W14) | `[W14-Foto] Koleksi 40 Foto Malam Smartphone Tim (4 Anggota x 10 Foto)` | Semua 4 Anggota (Koordinator `@nazwaym`) | Selesai (40 citra kurasi `DICM/LIME/ExDark/NPE` di `unpaired_niqe_manifest.json`) |
| `#7` | M2 (W14) | `[W14-Code] Buat scripts/prepare_smartphone_photos.py & Unit Test EXIF/Resize` | Anggota 1 (`@nazwaym`) | Selesai (`scripts/prepare_smartphone_photos.py`, `tests/test_smartphone_niqe_pipeline.py`) |
| `#8` | M2 (W14) | `[W14-Code] Buat scripts/run_niqe_benchmark.py & Eksekusi NIQE E1-E5` | Anggota 1 (`@nazwaym`) | Selesai (`scripts/run_niqe_benchmark.py`, `assets/week14/niqe_summary.json`) |
| `#9` | M2 (W14) | `[W14-Docs] Perbarui Tabel NIQE & Analisis Uji Lapangan pada Laporan Minggu 14` | Anggota 1 (`@nazwaym`) | Selesai (`docs/Minggu_14_Hasil_Eksperimen_dan_Analisis.md`) |
| `#10` | M3 (UAS) | `[W15-Code] Buat demo/model_registry.py & demo/inference_service.py (+ Unit Test)` | Anggota 2 (`role:inference-service`) | Selesai (`demo/__init__.py`, `demo/model_registry.py`, `demo/inference_service.py`, `tests/test_inference_service.py`) |
| `#11` | M3 (UAS) | `[W15-Code] Siapkan 3 Preset Demo Offline (assets/demo_presets/) & Loader Teruji` | Anggota 2 (`role:inference-service`) | Selesai (`assets/demo_presets/*`, `unpaired_real_sample.jpg`) |
| `#12` | M3 (UAS) | `[W16-Code] Verifikasi Integrasi Full-Code, Audit Pytest & Rilis Tag v1.2-uas-final` | Anggota 2 (`role:inference-service`) | Selesai (`pytest`, `impeccable`, tag `v1.2-uas-final`) |
| `#13` | M3 (UAS) | `[W15-Code] Buat .streamlit/config.toml, demo/ui_styles.py & Kerangka Awal app.py` | Anggota 3 (`@Sabillaagrn`) | Selesai (`.streamlit/config.toml`, `demo/ui_styles.py`, `app.py`, `requirements-demo.txt`) |
| `#14` | M3 (UAS) | `[W15-Code] Lengkapi app.py: Slider Before/After, Zoom 3x, Multi-Model & State Error` | Anggota 3 (`@Sabillaagrn`) | Selesai (`Optical Darkroom Studio` di `app.py`, mematuhi `DESIGN.md`) |
| `#15` | M3 (UAS) | `[W16-Test] Buat tests/test_streamlit_app.py (AppTest) & Uji Proyektor 720p/1080p` | Anggota 3 (`@Sabillaagrn`) | Selesai (`tests/test_streamlit_app.py` + cek browser offline) |
| `#16` | M3 (UAS) | `[W15-Code] Buat demo/compare_components.py (Blend Split, Zoom 3x & Strip Grid)` | Anggota 4 (`@zalfa455`) | Selesai (`demo/compare_components.py`) |
| `#17` | M3 (UAS) | `[W15-Test] Buat tests/test_visual_components.py untuk Edge-Case Slider, Zoom & Grid` | Anggota 4 (`@zalfa455`) | Selesai (`tests/test_visual_components.py`) |
| `#18` | M3 (UAS) | `[W16-Code] Buat scripts/generate_niqe_figures.py & Render Grafik NIQE 40 Foto` | Anggota 4 (`@zalfa455`) | Selesai (`assets/week14/niqe_bar_unpaired.png`, `unpaired_night_comparison.png`) |
