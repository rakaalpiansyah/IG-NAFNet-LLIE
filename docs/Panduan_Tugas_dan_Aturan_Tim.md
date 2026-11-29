# Panduan Tugas, Kontrak Kode, dan Aturan Kerja Tim (4 Anggota)

Dokumen ini menjadi pedoman kerja resmi tim beranggotakan **4 mahasiswa** pada repositori `IG-NAFNet-LLIE` untuk menyelesaikan sisa **Minggu ke-14 (Evaluasi Uji Lapangan NIQE)** hingga **Minggu ke-15 sampai ke-16 (UAS: Demo Streamlit, Final Pitch Deck, Laporan Akhir, dan Presentasi)**.

Pemetaan akun pada tabel di bawah dapat ditukar antar-4 anggota bila diperlukan, dengan syarat setiap peran tetap dipegang tepat 1 penanggung jawab utama.

---

## 1. Status Terkini Repositori & Sisa Tugas Menuju UAS

Branch yang sudah dibekukan untuk arsip penilaian sebelumnya jangan diubah langsung:
- `week-13-implementation` (tag `v1.0-week13-ts`): kode PyTorch modular, split terkunci `435 train / 50 val` ([splits/lol_v1_split.json](../splits/lol_v1_split.json)), unit test awal, serta model awal `E1`, `E2`, `E5`.
- `week-14-evaluation` (tag `v1.1-week14-eval`): pelatihan penuh `150` epoch `E1` sampai `E5`, evaluasi `eval15`, studi ablasi, kasus gagal `780.png`, dan 5 grafik `assets/week14/`.
- **`main`**: branch integrasi aktif tempat seluruh pekerjaan baru digabungkan lewat Pull Request.

Ringkasan hal yang masih perlu diselesaikan oleh 4 anggota tim:
1. **Penutupan Minggu 14 (Uji Lapangan `NIQE`)**: mengumpulkan **40 foto malam smartphone** (`4 anggota x 10 foto`), membersihkan EXIF + resize, menjalankan `evaluate.py --split unpaired` untuk bobot `E1` sampai `E5`, lalu mengisi kolom `NIQE` di laporan Minggu 14.
2. **Minggu 15-16 (Deployment Streamlit)**: membangun modul layanan inferensi (`demo_service.py`), 3 preset demo offline, unit test API/layanan, dan antarmuka web **Streamlit (`app.py`)** bertema gelap sesuai [DESIGN.md](../DESIGN.md).
3. **Minggu 15-16 (Final Pitch Deck & Laporan)**: memperbarui Final Pitch Deck UAS dengan hasil nyata `eval15`, grafik `assets/week14/`, skor `NIQE`, dan tangkapan layar aplikasi Streamlit, melengkapi identitas 4 anggota, menyusun Laporan Akhir, serta melaksanakan gladi bersih 4 pembicara.

---

## 2. Pembagian 4 Peran & Kepemilikan File (Bebas Konflik Merge)

Agar keempat anggota bisa bekerja paralel tanpa saling menimpa file saat merge ke `main`, batas kepemilikan berkas diatur tegas sebagai berikut:

| Peran & Label GitHub | Calon PIC | Branch Fitur | Berkas yang Diciptakan / Diubah | Berkas Terkunci (Baca Saja) |
| :--- | :--- | :--- | :--- | :--- |
| **Anggota 1**: Data Lapangan & Evaluasi NIQE (`role:data-niqe`) | `@nazwaym` | `feat/week14-smartphone-niqe` | `scripts/prepare_smartphone_photos.py`, `tests/test_prepare_photos.py`, visual lapangan `assets/week14/`, pembaruan bagian NIQE pada `docs/Minggu_14_Hasil_Eksperimen_dan_Analisis.md` | `splits/lol_v1_split.json`, `configs/*.yaml`, `models/` |
| **Anggota 2**: Backend Demo, Preset & Rilis (`role:backend-qa`) | `@<anggota-4>` (segera diundang) | `feat/week15-demo-backend` & `feat/week16-uas-release` | `demo_service.py`, `tests/test_demo_service.py`, `assets/demo_presets/*`, `requirements-demo.txt`, audit tag `v1.2-uas-final` | `models/ig_nafnet.py`, `train.py`, `evaluate.py` |
| **Anggota 3**: Frontend Streamlit & Uji UI (`role:frontend-ui`) | `@Sabillaagrn` | `feat/week15-streamlit-ui` | `app.py`, `.streamlit/config.toml`, aset tangkapan layar UI & video cadangan demo | `demo_service.py`, `models/`, `configs/` |
| **Anggota 4**: Final Pitch Deck, Laporan & Presentasi (`role:deck-docs`) | `@zalfa455` | `feat/week16-final-deck-docs` | `docs/Laporan_Akhir_IG_NAFNet.md`, skrip 4 pembicara & bank Q&A di `docs/`, pembaruan identitas tim di dokumen Minggu 11-14 & `README.md`, Final Pitch Deck UAS | Semua file `.py` inti & `tests/` |

Aturan emas: jika Anggota 3 butuh perubahan kecil pada fungsi `demo_service.py`, ajukan permintaan di Issue/PR Anggota 2 dan tunggu review bersama, jangan mengubah modul milik anggota lain secara diam-diam.

---

## 3. Tugas Kolektif Wajib: Pengambilan 40 Foto Malam Smartphone

Setiap dari 4 anggota tim wajib menyetor **10 foto malam asli** (total **40 foto**), lalu dikirim ke koordinator (`Anggota 1 / @nazwaym`):

- Komposisi tiap orang (10 foto):
  1. `3` foto ruangan indoor sangat redup (sudut kamar, meja kerja gelap, rak buku atau koridor minim cahaya).
  2. `3` foto outdoor malam (halaman, gang, area parkir redup tanpa sorotan lampu langsung ke lensa).
  3. `2` foto objek bertekstur halus atau tulisan kecil di kondisi gelap (kemasan, buku, rambu) untuk uji ketajaman detail.
  4. `2` foto kasus batas (*hard/failure case*) yang memadukan bayangan gelap dan lampu jalan/kendaraan menyala terang.
- Pengaturan wajib kamera HP saat memotret:
  1. **Flash OFF** dan **Night Mode / Mode Malam OFF** (agar noise sensor asli tidak diproses oleh firmware kamera).
  2. Gunakan aspek rasio **4:3 (mendatar)** atau **3:4 (tegak)** dan hindari zoom digital ekstrem.
  3. Kirim lewat WhatsApp/Telegram dalam format **Document / File asli** (bukan menu Photo/Gallery agar tidak terkena kompresi dan artefak JPEG).
- Simpan di folder lokal (dikecualikan oleh `.gitignore`): `data/raw/smartphone_night/` dengan penamaan seragam `m<1..4>_<kategori>_<01..10>.jpg` (misal `m1_indoor_01.jpg`).

---

## 4. Panduan Teknis & Kontrak Kode per Anggota

### 4.1 Setup Lingkungan Kerja Lokal (Wajib untuk Semua Anggota Teknis)

Jalankan perintah berikut dari akar folder `IG-NAFNet-LLIE` pada PowerShell Windows memakai Python `3.11`:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install pyyaml numpy pillow scipy h5py matplotlib tqdm pytest lpips thop streamlit pyiqa
.\.venv\Scripts\pytest.exe -v
```

Target awal sebelum mulai coding: pastikan `pytest -v` menampilkan `32 passed`.

---

### 4.2 Tugas Kode Anggota 1 (`role:data-niqe`): Kurasi 40 Foto & Evaluasi NIQE

**File target**:
1. Buat `scripts/prepare_smartphone_photos.py` dan `tests/test_prepare_photos.py`.
2. Fungsi wajib yang diuji di `prepare_smartphone_photos.py`:
   - `strip_exif_and_resize(src_path: Path, dst_path: Path, max_side: int = 1024) -> tuple[int, int]`
     - Membuka citra secara aman dengan `ImageOps.exif_transpose`, mengonversi ke `RGB`, menghapus seluruh metadata EXIF/GPS (buat citra baru dari piksel bersih), mengecilkan proporsional bila `max(width, height) > max_side` menggunakan `Image.Resampling.LANCZOS`, lalu menyimpan sebagai `.png` atau `.jpg` kualitas `95`.
   - `prepare_batch(input_dir: Path, output_dir: Path, max_side: int = 1024) -> list[dict[str, Any]]`
     - Memproses seluruh citra sah, melewati/melaporkan berkas korup secara eksplisit, serta memeriksa tidak ada EXIF tersisa pada keluaran.

**Perintah eksekusi NIQE setelah 40 foto terkumpul & lolos uji `prepare_smartphone_photos.py`**:

Jalankan evaluasi tanpa referensi untuk seluruh 5 bobot lokal `outputs/minggu14/<exp>/best.pth`:

```powershell
$runs = @(
  @("e1_zero_dce",      "configs/e1_zero_dce.yaml"),
  @("e2_nafnet_l1",     "configs/e2_nafnet_l1.yaml"),
  @("e3_retinexformer", "configs/e3_retinexformer_l1.yaml"),
  @("e4_ig_nafnet_chb", "configs/e4_ig_nafnet_charb.yaml"),
  @("e5_ig_nafnet",     "configs/e5_ig_nafnet_ycbcr.yaml")
)
foreach ($r in $runs) {
  $name = $r[0]; $cfg = $r[1]
  .\.venv\Scripts\python.exe evaluate.py --config $cfg --ckpt "outputs/minggu14/$name/best.pth" --data-dir "data/processed/smartphone_night" --out-dir "outputs/minggu14/eval_niqe_$name" --split unpaired
}
```

**Verifikasi wajib sebelum membuka PR**:
1. Pastikan seluruh `test_prepare_photos.py` dan suite penuh (`32+` tes) lulus.
2. Pastikan 40 file hasil di `data/processed/smartphone_night/` bebas EXIF dan berdimensi `<= 1024 px`.
3. Pastikan kelima berkas `outputs/minggu14/eval_niqe_*/metrics.json` memiliki angka `niqe` valid (bukan `NaN` atau kosong).
4. Buat grafik/strip kualitatif perbandingan 2 sampai 3 foto lapangan di `assets/week14/smartphone_night_comparison.png`, lalu ganti seluruh `[Menunggu 40 foto]` pada [docs/Minggu_14_Hasil_Eksperimen_dan_Analisis.md](Minggu_14_Hasil_Eksperimen_dan_Analisis.md) dengan angka riil dari `metrics.json`.

---

### 4.3 Tugas Kode Anggota 2 (`role:backend-qa`): Service Inferensi `demo_service.py`, Preset Offline & Rilis UAS

**Prinsip penting**: Jangan memodifikasi arsitektur `models/ig_nafnet.py`, `models/__init__.py`, atau skrip `evaluate.py`. Bungkus fungsi resmi `load_model` dan `enhance_image` ke dalam `demo_service.py` agar Antarmuka Streamlit (`app.py`) cukup memanggil API bersih berikut.

**Kontrak antarmuka yang wajib disediakan oleh `demo_service.py`**:

```python
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from PIL import Image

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
    """Memetakan E1-E5 ke file config & bobot best.pth, menandai available=False bila .pth belum ada."""

def list_demo_presets(preset_root: Path = Path("assets/demo_presets")) -> list[dict[str, Any]]:
    """Mengembalikan 3 preset offline: LOL-v1 indoor (+ ground truth), highlight 780.png, dan foto malam tim."""

def run_restoration(
    image: Image.Image,
    model_key: str,
    gt_image: Image.Image | None = None,
    ckpt_root: Path = Path("outputs/minggu14"),
    config_root: Path = Path("configs"),
    max_side: int = 1280,
) -> dict[str, Any]:
    """Mengembalikan dict: restored (PIL.Image), input_resized (PIL.Image), latency_ms (float),
    width (int), height (int), psnr (float | None), ssim (float | None)."""

def make_zoom_crop(
    low_img: Image.Image,
    restored_img: Image.Image,
    center_x: float = 0.5,
    center_y: float = 0.5,
    crop_ratio: float = 0.25,
    scale: int = 3,
) -> tuple[Image.Image, Image.Image]:
    """Menghasilkan pasangan patch zoom 3x untuk perbandingan noise kromatik secara berdampingan."""
```

Pemetaan wajib 5 skenario pada `list_available_models`:
- `e1`: `configs/e1_zero_dce.yaml` -> `<ckpt_root>/e1_zero_dce/best.pth`
- `e2`: `configs/e2_nafnet_l1.yaml` -> `<ckpt_root>/e2_nafnet_l1/best.pth`
- `e3`: `configs/e3_retinexformer_l1.yaml` -> `<ckpt_root>/e3_retinexformer/best.pth`
- `e4`: `configs/e4_ig_nafnet_charb.yaml` -> `<ckpt_root>/e4_ig_nafnet_chb/best.pth`
- `e5`: `configs/e5_ig_nafnet_ycbcr.yaml` -> `<ckpt_root>/e5_ig_nafnet/best.pth`

Ketentuan kualitas untuk `demo_service.py`:
- Pakai cache model di memori agar perpindahan `E1` sampai `E5` atau ganti gambar tidak memuat ulang file dari disk berulang kali.
- Kecilkan citra bila `max(width, height) > max_side` agar waktu inferensi CPU tetap nyaman saat presentasi laptop tanpa CUDA.
- Validasi masukan: tolak dimensi nol/rusak dengan `ValueError` berbahasa Indonesia yang jelas, dan bangkitkan `FileNotFoundError` terstruktur jika `model_key` tidak tersedia.
- Hitung `PSNR` dan `SSIM` memakai `compute_psnr` dan `compute_ssim` dari `utils/metrics.py` bila `gt_image` tersedia (contohnya pada preset LOL-v1).
- Buat `tests/test_demo_service.py` menggunakan checkpoint state sintetis sementara (`tmp_path`) supaya seluruh unit test berjalan **tanpa membutuhkan file `.pth` Kaggle** di CI maupun laptop anggota lain.

**Tugas Rilis UAS (Minggu 16)**:
- Buat `requirements-demo.txt` ringan untuk deployment demo.
- Setelah semua PR Minggu 14 sampai 16 selesai, jalankan `.\.venv\Scripts\pytest.exe -v`, cek `git status` bersih dari `.pth`/`.zip`/sampah sementara, dan siapkan rilis tag `v1.2-uas-final`.

---

### 4.4 Tugas Kode Anggota 3 (`role:frontend-ui`): Aplikasi Web Streamlit `app.py` & Uji UI

**File target**: `.streamlit/config.toml`, `app.py` (memanggil `demo_service.py` buatan Anggota 2), plus berkas bukti tangkapan layar UI & video demo cadangan (disimpan di folder presentasi tim, jangan commit file video besar ke Git).

Komponen UI yang wajib dibangun sesuai kontrak [DESIGN.md](../DESIGN.md):
1. **Sidebar (`Mode Operate`)**:
   - File uploader `JPG`/`PNG` (`st.file_uploader`) dengan validasi ukuran aman.
   - 3 tombol cepat preset offline (`LOL-v1 Indoor`, `Highlight 780.png`, `Foto Malam Tim`).
   - Radio / Selectbox pemilih model `E1` sampai `E5` (otomatis menandai `E5` sebagai bawaan dan memberi keterangan bila bobot lokal `.pth` belum terpasang).
   - Slider koordinat titik fokus *zoom-in* (`X`, `Y`) serta posisi pembanding *Before/After* (berfungsi penuh dengan keyboard dan mouse).
2. **Area Utama (`Mode Experience`)**:
   - Panel perbandingan *Sebelum vs Sesudah* dengan penggeser interaktif yang berjalan baik di desktop maupun sentuhan layar proyektor (`1280 x 720` dan `1920 x 1080`).
   - Panel potongan *zoom-in `3x`* berdampingan untuk membuktikan pengurangan bercak warna (`color blotches`).
   - Baris 4 kartu `st.metric` yang hanya menampilkan angka terukur: `Waktu Inferensi (ms)`, `Resolusi Uji`, `PSNR (dB)`, dan `SSIM`.
3. **Semua State Wajib Aktif**:
   - `Empty`: instruksi singkat + langsung bisa klik salah satu dari 3 preset tanpa error.
   - `Loading`: `st.spinner("Menjalankan restorasi model ...")` saat inferensi.
   - `Error`: pesan ramah berwarna `#FCA5A5` bila unggahan korup atau `.pth` belum ada (tanpa traceback Python mentah ke layar).

Perintah menjalankan dan memverifikasi lokal:

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Uji manual wajib di browser (`http://localhost:8501`) sebelum membuka PR:
- Cek seluruh tombol, preset, dan pergantian model `E1` sampai `E5` berfungsi nyata (0 kontrol mati).
- Cek Console DevTools (F12 -> Console): `0` error JavaScript.
- Cek responsivitas pada ukuran jendela `1280 x 720`, `1920 x 1080`, dan `390 x 844` (mobile): 0 *horizontal scroll*.
- Rekam tangkapan layar tajam UI `app.py` dan 1 video demonstrasi cadangan (`1-2 menit`) untuk antisipasi hari presentasi.

---

### 4.5 Tugas Anggota 4 (`role:deck-docs`): Final Pitch Deck UAS, Dokumen Akhir & QA Presentasi

**Ruang lingkup**:
1. **Melengkapi Identitas 4 Anggota**: mengganti seluruh placeholder `[Nomor Kelompok]`, `[Nama Anggota 1-4 - NIM]`, dan `[Nama Dosen Pengampu]` secara konsisten pada dokumen Minggu 11, 12, 13, 14, `README.md`, serta Slide 1 Pitch Deck.
2. **Pembaruan Final Pitch Deck UAS**: memperbarui dek presentasi agar menampilkan angka hasil final `eval15` (`E1` sampai `E5`, menyorot `E5`: `PSNR 20,72 dB`, `SSIM 0,7921`, `LPIPS 0,2167`, `-22,7%` FLOPs vs `Retinexformer`), hasil `NIQE` 40 foto malam smartphone, grafik `assets/week14/*.png`, analisis jujur kasus batas `eval15/780.png`, dan tangkapan layar aplikasi `Streamlit` dari Anggota 3.
3. **Kompilasi Laporan Akhir (`docs/Laporan_Akhir_IG_NAFNet.md`)**: menyatukan alur Masalah & Literatur, Rancangan Eksperimen, Implementasi, Evaluasi `eval15` + `NIQE`, Demo Streamlit, dan Kesimpulan yang jujur pada batasan data/komputasi.
4. **Skrip 4 Pembicara & Bank Q&A Teknis**:
   - Bagi durasi presentasi merata untuk 4 orang (misal total `8-10` menit: 2 menit per orang termasuk 2 menit demo langsung).
   - Susun jawaban siap pakai berbasis bukti untuk pertanyaan penguji yang paling mungkin muncul:
     1. Mengapa PSNR absolut `20,72 dB` berada di bawah angka paper `Retinexformer` (`25,16 dB`)? (Jelaskan secara jujur perbedaan anggaran latih `435` pasang, patch `128x128`, `150` epoch GPU gratis vs ~150k-300k iterasi server; banding internal tetap adil karena E1-E5 memakai protokol identik.)
     2. Mengapa `E5` unggul signifikan di `SSIM` (`0,7921`) dan `LPIPS` (`0,2167`) meski `Best Val PSNR` lebih tinggi di `E4` (`21,24` vs `21,01`)? (Kontribusi `SSIM(Y)` + gradien `CbCr` terhadap kualitas struktur & persepsi serta generalisasi uji `eval15`.)
     3. Bagaimana efisiensi `IG-NAFNet` dibanding Transformer? (`-22,7%` FLOPs dari `12,46G` ke `9,63G` tanpa Softmax attention berat.)
     4. Apa kelemahan model saat ini? (Tunjukkan langsung kasus `eval15/780.png`: detail teks kecil di area jauh dan pantulan jendela terang ekstrem.)
5. **Pimpin 1 Kali Gladi Bersih Penuh** sebelum presentasi UAS.

---

## 5. Aturan Kerja Profesional Tim (Terpadu)

Seluruh anggota wajib mematuhi 5 standar disiplin di bawah agar hasil akhir bersih saat ditinjau rekan setim maupun dosen penguji:

### 5.1 Alur 4 Gerbang (`Superpowers` Discipline)
1. **Plan & Prasyarat**: baca spesifikasi & `DESIGN.md` sebelum menulis kode, buat branch fitur `feat/...` dari `main` terbaru (`git pull origin main`).
2. **Implementasi & TDD**: untuk kode logika Python (`prepare_smartphone_photos.py`, `demo_service.py`), tulis unit test yang mendefinisikan perilaku dan gagal lebih dulu (*Red*), implementasikan kode minimal hingga lulus (*Green*), lalu rapikan struktur bila ada duplikasi (*Refactor*).
3. **Verifikasi Sebelum Klaim Selesai**: dilarang menyatakan tugas "beres" berdasarkan asumsi. Wajib jalankan `.\.venv\Scripts\pytest.exe -v` atau uji browser Streamlit secara langsung setelah perubahan terakhir, lalu sertakan bukti output nyatanya di Pull Request.
4. **Peer Review**: setiap PR wajib direview minimal oleh 1 anggota tim lain memakai templat PR sebelum di-merge ke `main`.

### 5.2 Kebersihan Kode & Komentar (`Full-Output` + `Anti-Slop Code`)
1. **Kode Utuh Siap Jalan**: dilarang meninggalkan placeholder seperti `...`, `# implementasikan nanti`, `# TODO: lengkapi`, atau fungsi stub kosong pada PR yang diajukan merge.
2. **Komentar Bernilai Saja**: komentar cukup 1 sampai 2 baris polos yang menjelaskan *alasan teknis*, *batasan kontrak*, atau *kasus tepi non-jelas* (contoh: `# Resize prevents CPU inference stalling above 2s during live laptop demo.`).
3. **Larangan Komentar Sampah**: dilarang menaruh garis pemisah ASCII (`# ========`, `# --------`), huruf kapital semua (`# MAIN LOGIC`), emoji di kode/komentar, penutup blok (`# End of function`), atau narasi yang sekadar mengulang isi baris kode di bawahnya.
4. **Fungsi Ringkas**: pisah helper terfokus bila fungsi tumbuh panjang, hindari duplikasi blok logika yang hampir sama.

### 5.3 Standar Antarmuka & Aksesibilitas (`DESIGN.md` Gate)
1. Setiap perubahan UI `app.py` wajib mematuhi seluruh token warna WCAG AA, state `Empty`/`Loading`/`Error`, dan daftar larangan anti-slop pada [DESIGN.md](../DESIGN.md).
2. Jika menambah warna baru, wajib mengujinya dengan pemeriksa rasio kontras (`>= 4.5:1` teks normal, `>= 3.0:1` batas non-teks).

### 5.4 Integritas Akademik & Penulisan (`Humanizer` + Bahasa Indonesia Ilmiah)
1. **Nol Fabrikasi**: dilarang mengarang angka metrik, jumlah epoch, sitasi, atau kesimpulan di luar `metrics.json` dan keluaran nyata.
2. **Gaya Bahasa Bersih & Langsung**:
   - Dilarang memakai tanda pisah panjang `em-dash` (`U+2014`) maupun `en-dash` (`U+2013`) sebagai pemisah klausa; gunakan koma, titik, atau titik dua.
   - Hindari kalimat pembuka basa-basi, kontras retoris `Bukan X, melainkan Y`, nada promosi untuk fakta biasa, serta kosakata klise AI yang berlebihan.
   - Kalibrasi klaim dengan jujur: jelaskan keberhasilan `E5` bersama syarat dan batasannya (`seed=42`, patch `128x128`, `150` epoch, kasus batas `780.png`).

### 5.5 Keamanan Repositori Git
- Sebelum `git add`, selalu cek `git status`.
- Dilarang memasukkan berkas `.pth`, `.pt`, `.zip`, `.env`, kredensial `kaggle.json`, foto mentah besar, atau video presentasi ke dalam commit GitHub.

---

## 6. Peta 18 Task untuk Papan Kanban GitHub (4 Anggota)

| Kode | Milestone | Judul Task | Penanggung Jawab | Status Awal |
| :--- | :--- | :--- | :--- | :--- |
| `#1` | M1 (Arsip) | `[W11] Studi Literatur 6 Paper Inti & Proposal Final Project` | Seluruh Tim | `Done` |
| `#2` | M1 (Arsip) | `[W12] Rancangan Eksperimen Teknis & Pitch Deck 5 Slide` | Seluruh Tim | `Done` |
| `#3` | M1 (Arsip) | `[W13] Implementasi Modular IG-NAFNet, Split 435/50, & Model Awal E1/E2/E5` | Seluruh Tim | `Done` |
| `#4` | M1 (Arsip) | `[W14] Training Penuh 150 Epoch (E1-E5) & Evaluasi Final LOL-v1 eval15` | Seluruh Tim | `Done` |
| `#5` | M1 (Arsip) | `[W14] Visualisasi Ablasi Dark-Optics & Laporan Analisis Minggu 14` | Seluruh Tim | `Done` |
| `#6` | M2 (W14) | `[W14-Foto] Koleksi 40 Foto Malam Smartphone Tim (4 Anggota x 10 Foto)` | Semua 4 Anggota (Koordinator: Anggota 1) | `Ready` |
| `#7` | M2 (W14) | `[W14-Data] Kurasi, Strip EXIF, & Resize Batch 40 Foto (`prepare_smartphone_photos.py` + Test)` | Anggota 1 (`role:data-niqe`) | `Ready` |
| `#8` | M2 (W14) | `[W14-Eval] Evaluasi No-Reference NIQE pada 40 Foto (`evaluate.py --split unpaired`, E1-E5)` | Anggota 1 (`role:data-niqe`) | `Ready` |
| `#9` | M2 (W14) | `[W14-Docs] Perbarui Tabel NIQE & Pembahasan Uji Lapangan di Laporan Minggu 14` | Anggota 1 (`role:data-niqe`) | `Ready` |
| `#10` | M3 (UAS) | `[W15-Backend] Bangun `demo_service.py` Berbasis Kontrak `load_model`/`enhance_image` & Unit Test` | Anggota 2 (`role:backend-qa`) | `Backlog` |
| `#11` | M3 (UAS) | `[W15-Backend] Siapkan 3 Preset Demo Offline (`assets/demo_presets/`) & Test Integrasi` | Anggota 2 (`role:backend-qa`) | `Backlog` |
| `#12` | M3 (UAS) | `[W16-Release] Audit `pytest` Penuh, Kebersihan Repo, & Tag Rilis `v1.2-uas-final`` | Anggota 2 (`role:backend-qa`) | `Backlog` |
| `#13` | M3 (UAS) | `[W15-Frontend] Desain & Implementasi Antarmuka Streamlit Dark-Optics (`app.py` + `config.toml`)` | Anggota 3 (`role:frontend-ui`) | `Backlog` |
| `#14` | M3 (UAS) | `[W15-Frontend] Slider Before/After, Zoom 3x, State Error/Loading & Uji Proyektor 720p/1080p` | Anggota 3 (`role:frontend-ui`) | `Backlog` |
| `#15` | M3 (UAS) | `[W16-Demo-QA] Uji End-to-End Aplikasi Streamlit di Laptop Demo, Screenshot UI & Video Cadangan` | Anggota 3 (`role:frontend-ui`) | `Backlog` |
| `#16` | M3 (UAS) | `[W15-Deck] Pembaruan Final Pitch Deck UAS (Hasil `eval15`, NIQE, Kasus `780.png`, UI Streamlit)` | Anggota 4 (`role:deck-docs`) | `Backlog` |
| `#17` | M3 (UAS) | `[W16-Docs] Lengkapi Identitas 4 Anggota & Kompilasi Laporan Akhir Proyek` | Anggota 4 (`role:deck-docs`) | `Backlog` |
| `#18` | M3 (UAS) | `[W16-Presentasi] Skrip Narasi 4 Pembicara, Bank Q&A Penguji & Gladi Bersih UAS` | Anggota 4 (`role:deck-docs`) | `Backlog` |
