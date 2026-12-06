# PRODUCT.md: IG-NAFNet Optical Darkroom Studio

## Ringkasan Produk
Aplikasi demonstrasi UAS untuk proyek *low-light image enhancement & denoising* bertema **B.2 Image Denoising for Low-Quality Visual Data (Low-Light Imaging)**:
- **Arsitektur Usulan**: Illumination-Guided NAFNet (`IG-NAFNet`, `3,23M` parameter, `9,63 GFLOPs` pada `256 x 256`) dengan `YCbCr (BT.601) Decoupled Loss` (`E5`).
- **Audiens Utama**: Dosen pengampu dan penilai presentasi UAS yang menguji hasil restorasi nyata secara langsung di ruang presentasi (mode luring/offline maupun daring).

## Ruang Lingkup Terverifikasi (`E1` sampai `E5`)
Aplikasi membandingkan secara adil lima skenario ablasi terlatih `150` epoch (`E1` 50 epoch) pada split deterministik LOL-v1 (`435` latih / `50` validasi / `15` uji `eval15`, `seed=42`):
1. `E1`: `Zero-DCE` (Non-reference RGB, tanpa denoiser)
2. `E2`: `NAFNet-w32` (`L1` RGB, tanpa prior iluminasi)
3. `E3`: `Retinexformer` (`L1` RGB, baseline Transformer SOTA)
4. `E4`: `IG-NAFNet` (`Charbonnier` RGB, uji kontribusi *Illumination Gate*)
5. `E5`: `IG-NAFNet` (`YCbCr Decoupled Loss`, skenario usulan penuh)

## Batasan Nyata & Prinsip Kejujuran
- Demo wajib berjalan **100% offline** di CPU laptop (`streamlit run app.py`) tanpa bergantung CDN eksternal maupun layanan internet eksternal.
- Seluruh angka kualitas unggahan baru (`latency_ms`, resolusi, dan `PSNR`/`SSIM` bila citra acuan tersedia) dihitung langsung oleh mesin inferensi Python.
- Data uji lapangan **40 foto malam smartphone (`NIQE`)** menunggu setoran dari tim; panel status menampilkannya secara jujur tanpa angka rekaan.
- Kasus batas saturasi pada sorotan jendela terang dan teks jauh (`eval15/780.png`) ditampilkan eksplisit pada tab analisis hasil.
