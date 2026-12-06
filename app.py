from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError
import streamlit as st

import demo.compare_components as compare_components
import demo.inference_service as inference_service
import demo.model_registry as model_registry
from demo.ui_styles import (
    inject_dark_optics_css,
    render_empty_card,
    render_error_banner,
    render_metric_cards,
)

APP_ROOT = Path(__file__).resolve().parent
CKPT_ROOT = APP_ROOT / "outputs" / "minggu14"
CONFIG_ROOT = APP_ROOT / "configs"
PRESET_ROOT = APP_ROOT / "assets" / "demo_presets"


def _load_active_images(
    presets_by_id: dict[str, dict[str, Any]],
    uploaded_file: Any,
) -> tuple[Image.Image | None, Image.Image | None, str | None, str | None]:
    """Resolves active input/GT images from either a newly uploaded file or sidebar preset."""
    if uploaded_file is not None:
        token = f"{uploaded_file.name}:{uploaded_file.size}"
        if st.session_state.get("last_upload_token") != token:
            st.session_state["last_upload_token"] = token
            st.session_state["input_kind"] = "upload"

    kind = st.session_state.get("input_kind")
    if kind == "upload" and uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        if not raw_bytes:
            return None, None, None, "Berkas unggahan kosong. Pilih file gambar JPG atau PNG yang sah."
        try:
            with Image.open(io.BytesIO(raw_bytes)) as opened:
                img = opened.convert("RGB")
            return img, None, f"Unggahan: {uploaded_file.name}", None
        except (UnidentifiedImageError, OSError, ValueError):
            return None, None, None, "Format berkas tidak dikenali sebagai citra JPG/PNG yang sah."

    if kind == "preset":
        pid = st.session_state.get("selected_preset_id")
        preset = presets_by_id.get(pid)
        if preset is None:
            return None, None, None, "Preset uji yang dipilih tidak ditemukan di assets/demo_presets/."
        try:
            with Image.open(preset["low_path"]) as opened_low:
                low_img = opened_low.convert("RGB")
            gt_img = None
            if preset.get("gt_path") is not None:
                with Image.open(preset["gt_path"]) as opened_gt:
                    gt_img = opened_gt.convert("RGB")
            return low_img, gt_img, f"Preset: {preset['name']}", None
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            return None, None, None, f"Gagal membaca gambar preset: {exc}"

    return None, None, None, None


def main() -> None:
    st.set_page_config(
        page_title="IG-NAFNet Demo Restorasi Minim Cahaya",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_dark_optics_css()

    specs = model_registry.list_available_models(ckpt_root=CKPT_ROOT, config_root=CONFIG_ROOT)
    presets = inference_service.list_demo_presets(preset_root=PRESET_ROOT)
    presets_by_id = {p["id"]: p for p in presets}

    with st.sidebar:
        st.subheader("IG-NAFNet Demo")
        st.caption("Panel Kontrol Restorasi & Denoising")

        uploaded_file = st.file_uploader(
            "Unggah foto malam (JPG/PNG)",
            type=["jpg", "jpeg", "png"],
            label_visibility="visible",
        )

        st.markdown("**Preset Uji Offline**")
        if not presets:
            st.caption("Folder assets/demo_presets belum berisi preset.")
        for preset in presets:
            if st.button(preset["name"], key=f"preset_{preset['id']}", use_container_width=True):
                st.session_state["input_kind"] = "preset"
                st.session_state["selected_preset_id"] = preset["id"]

        st.markdown("**Konfigurasi Model**")
        default_idx = next((idx for idx, s in enumerate(specs) if s.key == "e5" and s.available), 0)
        selected_spec = st.radio(
            "Pilih skenario model (E1-E5)",
            options=specs,
            index=default_idx if specs else 0,
            format_func=lambda s: f"{s.label} [{'Tersedia' if s.available else 'Bobot belum ada'}]",
            label_visibility="visible",
        )

        st.markdown("**Kontrol Inspeksi**")
        split_ratio = st.slider(
            "Posisi Pembagi Sebelum/Sesudah",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05,
        )
        zoom_x = st.slider("Fokus Zoom Horizontal (X)", min_value=0.0, max_value=1.0, value=0.5, step=0.05)
        zoom_y = st.slider("Fokus Zoom Vertikal (Y)", min_value=0.0, max_value=1.0, value=0.5, step=0.05)

    st.title("IG-NAFNet: Inspeksi Restorasi Citra Minim Cahaya")
    st.caption("Perbandingan interaktif sebelum-sesudah, zoom detail 3x, dan evaluasi metrik waktu nyata.")

    low_img, gt_img, source_label, load_error = _load_active_images(presets_by_id, uploaded_file)

    tab_single, tab_compare = st.tabs(["Inspeksi Tunggal", "Bandingkan Semua Model"])

    with tab_single:
        if load_error is not None:
            render_error_banner(load_error)
        elif low_img is None:
            render_empty_card(
                "Belum ada citra uji dipilih",
                "Unggah foto malam (JPG/PNG) atau klik salah satu preset uji offline di panel kiri untuk memulai restorasi.",
            )
            status_rows = [
                {
                    "Skenario": s.label,
                    "Status Bobot Lokal": "Siap" if s.available else "Belum tersedia di outputs/minggu14",
                }
                for s in specs
            ]
            st.table(status_rows)
        elif not selected_spec.available:
            render_error_banner(
                f"Bobot lokal untuk {selected_spec.label} belum ditemukan di {selected_spec.ckpt_path}. "
                "Pilih skenario yang bertanda Tersedia atau salin berkas best.pth ke folder outputs/minggu14/."
            )
        else:
            st.caption(f"Sumber Citra: {source_label}  |  Model Aktif: {selected_spec.label}")
            result = None
            try:
                with st.spinner("Menjalankan restorasi citra..."):
                    result = inference_service.run_restoration(
                        low_img,
                        model_key=selected_spec.key,
                        gt_image=gt_img,
                        ckpt_root=CKPT_ROOT,
                        config_root=CONFIG_ROOT,
                    )
            except (FileNotFoundError, ValueError, RuntimeError) as exc:
                render_error_banner(f"Restorasi gagal dijalankan: {exc}")

            if result is not None:
                blended = compare_components.build_before_after_blend(
                    result["input_resized"],
                    result["restored"],
                    split_ratio=split_ratio,
                )
                st.image(
                    blended,
                    caption=f"Kiri: Input Minim Cahaya  |  Kanan: Hasil {selected_spec.label} (Split {int(split_ratio * 100)}%)",
                    use_container_width=True,
                )

                render_metric_cards(result)

                st.markdown("**Inspeksi Detail Zoom 3x (Tanpa Penghalusan Piksel)**")
                zoom_low, zoom_res = compare_components.make_zoom_crop(
                    result["input_resized"],
                    result["restored"],
                    center_x=zoom_x,
                    center_y=zoom_y,
                    crop_ratio=0.25,
                    scale=3,
                )
                zcol_left, zcol_right = st.columns(2)
                zcol_left.image(zoom_low, caption="Sebelum (Zoom 3x)", use_container_width=True)
                zcol_right.image(zoom_res, caption=f"Sesudah {selected_spec.key.upper()} (Zoom 3x)", use_container_width=True)

                if gt_img is not None:
                    with st.expander("Lihat Citra Acuan (Ground Truth)"):
                        st.image(gt_img, caption="Referensi Terang Asli", use_container_width=True)

    with tab_compare:
        if load_error is not None:
            render_error_banner(load_error)
        elif low_img is None:
            render_empty_card(
                "Pilih atau unggah citra terlebih dahulu",
                "Gunakan panel kiri untuk memuat preset LOL-v1 atau unggahan foto malam sebelum membandingkan E1 hingga E5.",
            )
        else:
            available_specs = [s for s in specs if s.available]
            if not available_specs:
                render_error_banner("Belum ada berkas bobot best.pth di outputs/minggu14/ untuk perbandingan multi-model.")
            else:
                st.caption(f"Model lokal yang siap dibandingkan: {len(available_specs)} dari {len(specs)} skenario.")
                if st.button("Jalankan Perbandingan Semua Model", type="primary"):
                    labeled_outputs: list[tuple[str, Image.Image]] = [("Input", low_img)]
                    table_rows: list[dict[str, Any]] = []
                    compare_ok = True
                    try:
                        with st.spinner("Memproses seluruh model tersedia..."):
                            for spec in available_specs:
                                res = inference_service.run_restoration(
                                    low_img,
                                    model_key=spec.key,
                                    gt_image=gt_img,
                                    ckpt_root=CKPT_ROOT,
                                    config_root=CONFIG_ROOT,
                                )
                                labeled_outputs.append((spec.label, res["restored"]))
                                table_rows.append(
                                    {
                                        "Model": spec.label,
                                        "Latency (ms)": f"{res['latency_ms']:.2f}",
                                        "PSNR (dB)": f"{res['psnr']:.4f}" if res["psnr"] is not None else "-",
                                        "SSIM": f"{res['ssim']:.4f}" if res["ssim"] is not None else "-",
                                    }
                                )
                    except (FileNotFoundError, ValueError, RuntimeError) as exc:
                        compare_ok = False
                        render_error_banner(f"Perbandingan gagal: {exc}")

                    if compare_ok:
                        strip = compare_components.build_multi_model_strip(labeled_outputs, max_cols=3)
                        st.image(strip, caption="Perbandingan Kualitatif Lintas Skenario", use_container_width=True)
                        st.table(table_rows)


if __name__ == "__main__":
    main()
