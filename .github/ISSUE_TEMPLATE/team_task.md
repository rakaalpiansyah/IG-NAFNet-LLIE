---
name: Tugas Tim 4 Anggota (IG-NAFNet UAS)
about: Templat baku tugas proyek dengan gerbang Plan, Eksekusi, Verifikasi, dan Peer Review
title: '[WXX-Area] Ringkasan Tugas Jelas'
labels: ''
assignees: ''
---

## Informasi Tugas
- Peran Penanggung Jawab (`role:*`): `role:...`
- Target Branch: `feat/...`
- Acuan Wajib: `docs/Panduan_Tugas_dan_Aturan_Tim.md` dan (jika tugas UI) `DESIGN.md`

---

## 1. Plan & Prasyarat
- [ ] Membaca spesifikasi acuan dan kontrak kode/dokumen yang relevan.
- [ ] Memastikan Issue prasyarat (bila ada) sudah selesai.
- [ ] Membuat branch fitur terpisah dari `main` terbaru (`git checkout -b feat/...`).

## 2. Eksekusi
Daftar berkas target dan rincian langkah kerja:
- [ ] Langkah 1
- [ ] Langkah 2
- [ ] Kode/dokumen utuh tanpa placeholder dan bebas komentar dekoratif/klise.

## 3. Verifikasi & Testing Mandiri
Bukti pemeriksaan yang wajib dijalankan setelah edit terakhir:
- [ ] Untuk kode Python: menulis unit test dan seluruh suite `.\.venv\Scripts\pytest.exe -v` lulus 100%.
- [ ] Untuk Streamlit UI (`app.py`): menguji seluruh state (`Empty`/`Loading`/`Error`), upload, 3 preset, model `E1`-`E5`, slider/zoom, 0 error console, dan bebas overflow di `1280x720` & `1920x1080`.
- [ ] Untuk dokumen/laporan: seluruh angka cocok dengan `metrics.json`, 0 placeholder `[...]`, 0 em-dash/en-dash, dan 0 kata klise AI.

## 4. Peer Review & Done Gate
- [ ] Membuka Pull Request ke `main` dengan `Closes #<nomor-issue>`.
- [ ] Lulus peer review minimal dari 1 anggota tim lain sebelum merge.
