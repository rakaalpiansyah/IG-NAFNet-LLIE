# DESIGN.md: Kontrak Antarmuka `IG-NAFNet Optical Darkroom Studio`

Design Read: Studio inspeksi optik citra minim cahaya berbasis `Streamlit` (`app.py`) dengan komparator optik 60 FPS (`demo/optical_viewer.py`) untuk evaluasi dosen dan presentasi UAS. Bahasa visualnya mengikuti meja gelap ruang optik (*Optical Darkroom Bench*): latar `#000000`, panel kontrol tenang (`#0B0C0E` dalam mode `Operate`), komparator kanvas utama (mode `Experience`), garis pemisah tipis (`#27272A` / `#71717A`), dan tepat satu aksen bermakna (`#FDE68A` Optical Amber) agar citra uji memimpin layar tanpa distraksi dekoratif.

---

## 1. Mode Permukaan dan Hirarki Visual

1. **Panel Kontrol Sidebar (`Mode Operate`)**:
   - Menyajikan urutan tugas langsung tanpa pengelompokan rumit: pemilih skenario ablasi proyek (`Input vs E5`, `E1 vs E5`, `E2 vs E4`, `E4 vs E5`, `E3 vs E5`, atau `Kustom`), tombol preset LOL-v1 luring, pemilih berkas `JPG`/`PNG`, serta indikator status bobot lokal.
   - Seluruh kontrol wajib memakai label eksplisit (`label_visibility="visible"`).
   - Target interaksi utama memenuhi tinggi minimal `44 px` dengan status `:focus-visible` `2px solid #FDE68A`.

2. **Meja Inspeksi Optik (`Mode Experience`)**:
   - Tab `Inspeksi Interaktif` menempatkan **komparator optik HTML5 60 FPS luring** (`Tirai Drag`, `Berdampingan`, `Loupe 3x pixel-exact`) langsung di atas **pita telemetri satu baris** (*hairline telemetry strip*): `Latency`, `Resolusi`, `PSNR` (beserta selisih langsung bila Head-to-Head), `SSIM` (beserta selisih), dan `Kompleksitas (Params / FLOPs)`.
   - Tab `Matriks E1-E5 (Live)` menjalankan seluruh model tersedia sekaligus menjadi lembar kontak gelap + tabel metrik langsung.
   - Tab `Hasil Ablasi & Kasus Gagal` menyajikan angka resmi `eval15` (`150` epoch), kesimpulan ablasi terverifikasi, grafik `assets/week14/*.png`, kasus batas `eval15/780.png`, serta status uji lapangan `40` foto smartphone (`NIQE`).

---

## 2. Token Warna Terverifikasi WCAG AA

Seluruh rasio kontras di bawah diverifikasi langsung melalui `contrast-check.py`:

| Token | Nilai Hex | Peran Penggunaan | Latar Pasangan | Rasio Terukur | Status WCAG AA |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `bg-bench` | `#000000` | Meja pengamatan citra (`main`) | - | - | Dasar gelap |
| `bg-rail` | `#0B0C0E` | Panel kontrol (`sidebar`), HUD telemetri, toolbar komparator | - | - | Permukaan sekunder |
| `bg-control` | `#14161A` | Kontrol input, tombol sekunder, tab tidak aktif | - | - | Permukaan kontrol |
| `ink-primary` | `#FFFFFF` | Judul utama, angka metrik, penanda fokus | `#000000` | `21.00:1` | Lulus teks normal & besar |
| `ink-body` | `#F4F4F5` | Teks antarmuka utama di kanvas, rail, kontrol | `#000000` / `#0B0C0E` / `#14161A` | `19.11:1` / `17.80:1` / `16.48:1` | Lulus teks normal & besar |
| `ink-muted` | `#A1A1AA` | Label sekunder, keterangan resolusi, catatan ablasi | `#000000` / `#0B0C0E` | `8.19:1` / `7.64:1` | Lulus teks normal & besar |
| `accent-amber` | `#FDE68A` | Penanda tunggal `E5` usulan, CTA utama, `:focus-visible`, gagang tirai | `#000000` / `#0B0C0E` | `16.86:1` / `15.71:1` | Lulus teks normal & besar |
| `ink-on-amber` | `#000000` | Teks di atas tombol primer `#FDE68A` & seleksi teks | `#FDE68A` | `16.86:1` | Lulus teks normal & besar |
| `accent-link` | `#7DD3FC` | Tautan referensi atau dokumentasi repo | `#000000` | `12.60:1` | Lulus teks normal & besar |
| `state-error` | `#FCA5A5` | Banner galat berkas korup atau bobot belum tersedia | `#000000` / `#0B0C0E` | `11.06:1` / `10.31:1` | Lulus teks normal & besar |
| `hairline` | `#27272A` | Pemisah baris horizontal/vertikal pasif | - | - | Divider struktural |
| `border-control` | `#71717A` | Batas komponen interaktif (khusus non-teks) | `#000000` / `#0B0C0E` / `#14161A` | `4.35:1` / `4.05:1` / `3.75:1` | Lulus non-teks (`>= 3.0:1`), dilarang untuk teks |

---

## 3. Konfigurasi `.streamlit/config.toml` & Permukaan Browser

```toml
[theme]
base = "dark"
primaryColor = "#FDE68A"
backgroundColor = "#000000"
secondaryBackgroundColor = "#0B0C0E"
textColor = "#F4F4F5"
font = "sans serif"

[server]
headless = true
maxUploadSize = 25
```

- Permukaan browser bawaan ikut diatur ke palet studio: `::selection` memakai `#FDE68A` dengan teks `#000000`, scrollbar memakai jalur `#0B0C0E` dan thumb `#27272A`, angka metrik memakai `ui-monospace` (`font-variant-numeric: tabular-nums`), dan label lencana di atas foto wajib memakai scrim gelap `rgba(0, 0, 0, 0.82)`.

---

## 4. State UI Nyata & Larangan Anti-Slop

1. **State Nyata (`Empty` / `Loading` / `Error`)**:
   - `Empty`: menampilkan ringkasan hipotesis skenario terpilih, instruksi 1 kalimat, dan tabel ketersediaan bobot `E1` sampai `E5`.
   - `Loading`: indikator `st.spinner(...)` eksplisit selama inferensi atau komparasi batch.
   - `Error`: banner `#FCA5A5` berbahasa Indonesia dengan langkah pemulihan (nol traceback mentah).
2. **Larangan Keras**:
   - Dilarang memakai gradien biru-ungu generik, glow neon, glassmorphism dekoratif, kartu seragam 4-kolom bertumpuk untuk metrik, judul kecil *eyebrow kicker* di atas heading, emoji dekoratif, banner komentar ASCII, serta ketergantungan skrip/font eksternal (`http://`/`https://` CDN) agar demo aman 100% di ruang kelas luring.
