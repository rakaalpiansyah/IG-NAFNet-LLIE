# DESIGN.md: Kontrak Antarmuka Aplikasi Demo `IG-NAFNet` (Streamlit)

Design Read: Aplikasi demo inspeksi optik citra minim cahaya berbasis `Streamlit` (`app.py`) untuk evaluasi dosen dan presentasi langsung UAS, memakai bahasa visual `dark-optics` berlatar hitam murni (`#000000`), garis tipis struktural, dan pemisahan jelas antara panel kontrol (`Operate`) dan kanvas perbandingan citra (`Experience`).

Dokumen ini menjadi acuan tunggal untuk Anggota 3 (`Frontend Web Demo & Uji UI`), Anggota 2 (`Backend Service & Testing`), serta Anggota 4 saat mengambil tangkapan layar untuk Final Pitch Deck.

---

## 1. Mode Permukaan dan Hirarki Visual

1. **Panel Kontrol Sidebar (`Mode Operate`)**:
   - Berisi kontrol yang dipindai cepat dari atas ke bawah: unggah file (`JPG`/`PNG`), 3 tombol preset uji offline, pemilih skenario model (`E1` sampai `E5`), pengatur zoom detail, dan tombol eksekusi utama.
   - Seluruh kontrol wajib memakai label eksplisit yang terlihat langsung (`label_visibility="visible"`), tanpa placeholder menggantikan label.
   - Target klik/sentuh minimal setara tinggi `44 px` untuk tombol aksi utama, tombol preset, dan penggeser perbandingan.

2. **Kanvas Perbandingan Utama (`Mode Experience`)**:
   - Citra masukan (`Sebelum`) dan keluaran restorasi (`Sesudah`) mendominasi viewport pertama agar audiens langsung melihat pengurangan noise dan kestabilan warna tanpa distraksi dekoratif.
   - Komponen kanvas inti: judul ringkas 1 baris, penggeser interaktif *Before/After* (`Sebelum` vs `Sesudah`), panel potong *zoom-in* `3x`, dan baris metrik tunggal (`Latency ms`, `Resolusi H x W`, serta `PSNR` / `SSIM` bila citra acuan tersedia).

---

## 2. Token Warna Terverifikasi WCAG AA

Seluruh rasio kontras pada tabel berikut telah dihitung menggunakan skrip pemeriksa kontras `contrast-check.py` (standar WCAG 2.x: minimal `4.5:1` teks normal, `3.0:1` teks besar >= 18px dan komponen non-teks).

| Token | Nilai Hex | Peran Penggunaan | Latar Pasangan | Rasio Terukur | Status WCAG AA |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `bg-canvas` | `#000000` | Latar kanvas utama (`main`) | - | - | Dasar gelap |
| `bg-surface` | `#09090B` | Latar panel samping (`sidebar`) dan kartu metrik | - | - | Permukaan sekunder |
| `bg-control` | `#111115` | Latar kontrol input, kotak preset pasif | - | - | Permukaan kontrol |
| `ink-primary` | `#FFFFFF` | Judul halaman, angka metrik utama, judul kontrol | `#000000` | `21.00:1` | Lulus teks normal & besar |
| `ink-body` | `#D4D4D8` | Teks deskripsi utama di kanvas dan panel | `#000000` / `#09090B` | `14.21:1` / `13.46:1` | Lulus teks normal & besar |
| `ink-muted` | `#A1A1AA` | Label sekunder, catatan resolusi, footer | `#000000` / `#09090B` | `8.19:1` / `7.76:1` | Lulus teks normal & besar |
| `accent-info` | `#93C5FD` | Aksentuasi tombol sekunder, fokus aktif, status proses | `#000000` | `11.65:1` | Lulus teks normal & besar |
| `accent-highlight` | `#FDE68A` | Penanda model usulan `E5`, latar tombol primer | `#000000` | `16.86:1` | Lulus teks normal & besar |
| `ink-on-highlight` | `#000000` | Teks di atas tombol primer `#FDE68A` | `#FDE68A` | `16.86:1` | Lulus teks normal & besar |
| `accent-link` | `#7DD3FC` | Tautan referensi atau dokumentasi repo | `#000000` | `12.60:1` | Lulus teks normal & besar |
| `state-error` | `#FCA5A5` | Pesan galat format gambar atau bobot tidak ditemukan | `#000000` | `11.06:1` | Lulus teks normal & besar |
| `border-control` | `#71717A` | Batas non-teks kotak kontrol, tombol, dan pemisah aktif | `#000000` / `#09090B` | `4.35:1` / `4.12:1` | Lulus non-teks (`>= 3.0:1`), dilarang untuk teks normal |

Catatan keras: warna `#71717A` hanya boleh dipakai untuk garis pembatas komponen (`border` / `divider`, target non-teks >= `3.0:1`), bukan untuk huruf atau angka apa pun.

---

## 3. Konfigurasi Bawaan `.streamlit/config.toml`

Anggota 3 menyertakan berkas `.streamlit/config.toml` pada akar repositori agar tema gelap langsung aktif saat menjalankan `streamlit run app.py`:

```toml
[theme]
base = "dark"
primaryColor = "#93C5FD"
backgroundColor = "#000000"
secondaryBackgroundColor = "#09090B"
textColor = "#FFFFFF"
font = "sans serif"

[server]
headless = true
maxUploadSize = 25
```

Tipografi pendukung via CSS internal Streamlit:
- Judul & label antarmuka: `Segoe UI`, `system-ui`, `-apple-system`, `sans-serif`.
- Angka metrik kuantitatif (`PSNR`, `SSIM`, `LPIPS`, `NIQE`, `Latency ms`, `Params`, `FLOPs`): monospace tabular (`ui-monospace`, `Consolas`, monospace) agar digit sejajar rapi saat berganti model `E1` sampai `E5`.

---

## 4. State UI Nyata yang Wajib Ditangani

Aplikasi tidak boleh menampilkan layar kosong membingungkan atau jejak error Python mentah kepada pengguna:

1. **State Kosong (`Empty`)**:
   - Ketika belum ada gambar diunggah, tampilkan instruksi singkat 1 kalimat dan otomatis sediakan tombol muat cepat untuk 3 preset offline (`LOL-v1 Indoor`, `Highlight 780.png`, dan `Foto Malam Tim`) supaya presentasi berjalan dalam 1 klik.
2. **State Proses (`Loading`)**:
   - Saat memuat bobot `.pth` pertama kali maupun menjalankan inferensi `enhance_image`, tampilkan indikator `st.spinner("Memproses restorasi citra...")` secara eksplisit serta nonaktifkan pemicu ulang beruntun bila perlu.
3. **State Galat (`Error`)**:
   - Jika berkas unggahan bukan gambar sah, korup, melebihi batas aman memori (misalnya sisi > `2048 px` sebelum penyesuaian otomatis), atau berkas bobot `.pth` lokal belum tersedia di `outputs/minggu14/`, tampilkan kotak galat berbahasa Indonesia yang jelas dan aman memakai warna `#FCA5A5`.
   - Model yang berkas bobot `.pth`-nya tidak ditemukan di perangkat lokal ditandai `(bobot belum tersedia)` atau dinonaktifkan secara aman tanpa merusak aplikasi.

---

## 5. Daftar Larangan Anti-Slop dan Aksesibilitas

1. Dilarang memakai gradien ungu/biru generik (`linear-gradient` neon), efek kaca buram dekoratif (`backdrop-filter`) berlapis-lapis, bayangan neon berlebihan, atau tumpukan kartu bersarang (`card` di dalam `card` di dalam `card`).
2. Dilarang menaruh emoji dekoratif pada judul aplikasi, label tombol, tab, atau kartu metrik. Gunakan teks label teknis yang bersih dan ringkas.
3. Dilarang memalsukan atau menaruh angka statistik keras (`hardcoded`) untuk hasil unggahan baru: seluruh `latency_ms`, resolusi `H x W`, `PSNR`, dan `SSIM` harus dihitung langsung oleh `demo_service.py`.
4. Dilarang menghapus fokus keyboard (`outline: none` tanpa pengganti). Elemen fokus keyboard wajib mempertahankan `:focus-visible` dengan kontras >= `3.0:1` (gunakan `#93C5FD` `2px solid`).
5. Semua kontrol interaktif harus dapat dijangkau dengan `Tab` dan diaktifkan dengan `Enter` atau `Space`. Untuk area penggeser *Before/After* (komponen HTML kustom atau bawaan), sediakan juga kendali numerik (`st.slider` atau tombol banding) sebagai jalur akses keyboard penuh.
6. Antarmuka wajib bersih tanpa `horizontal overflow` pada layar proyektor standar `1280 x 720` maupun `1920 x 1080` serta pada viewport sempit (`<= 640 px`).
