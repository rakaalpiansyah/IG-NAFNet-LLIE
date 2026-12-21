from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError
import streamlit as st
import streamlit.components.v1 as components

import demo.compare_components as compare_components
import demo.inference_service as inference_service
import demo.model_registry as model_registry
import demo.optical_viewer as optical_viewer
import demo.project_scenarios as project_scenarios
from demo.ui_styles import (
    inject_theme_css,
    render_error_banner,
    render_scenario_note,
    render_telemetry_strip,
)

APP_ROOT = Path(__file__).resolve().parent
CKPT_ROOT = APP_ROOT / "outputs" / "minggu14"
CONFIG_ROOT = APP_ROOT / "configs"
PRESET_ROOT = APP_ROOT / "assets" / "demo_presets"
WEEK14_ASSETS_ROOT = APP_ROOT / "assets" / "week14"

WEEK14_FIGURES: list[tuple[str, str, str]] = [
    (
        "Grafik Ablasi E1-E5 pada LOL-v1 eval15",
        "ablation_bar_eval15.png",
        "Perbandingan PSNR (20,7185 dB), SSIM (0,7921), dan LPIPS (0,2167) seluruh lima skenario terlatih.",
    ),
    (
        "Komparasi Kualitatif E1-E5 + Zoom 3x (Bookshelf)",
        "qualitative_e1_to_e5_bookshelf.png",
        "Perbaikan warna putih lemari, ketajaman figur balik kaca, dan hilangnya bercak noise dari E1 ke E5.",
    ),
    (
        "Analisis Kasus Gagal pada Sorotan Terang (eval15/780.png)",
        "failure_case_highlight.png",
        "Keterbatasan patch latih 128 x 128 terlihat pada teks kecil papan merah jauh dan pantulan jendela sangat terang (>0,95).",
    ),
    (
        "Kurva Konvergensi Validasi 150 Epoch (50 Citra)",
        "convergence_150ep_all.png",
        "Lintasan kestabilan AdamW + Cosine Annealing dari E2 hingga E5 terhadap garis dasar E1 Zero-DCE.",
    ),
    (
        "Zoom 3x E5 IG-NAFNet vs Ground Truth",
        "e5_vs_gt_eval15_zoom.png",
        "Perbandingan dekat hasil akhir E5 terhadap citra referensi terang LOL-v1 eval15.",
    ),
    (
        "Grafik Skor NIQE Unpaired 40 Citra (E1-E5)",
        "niqe_bar_unpaired.png",
        "Evaluasi tanpa referensi pada 40 citra gelap DICM/LIME/ExDark/NPE terhadap baseline input mentah (4,2090).",
    ),
    (
        "Komparasi Kualitatif Unpaired + Zoom 3x (LIME/10)",
        "unpaired_night_comparison.png",
        "Perbandingan visual Input, E1 Zero-DCE, E3 Retinexformer, dan E5 IG-NAFNet pada citra malam lampu jalan.",
    ),
]


def _load_active_images(
    presets_by_id: dict[str, dict[str, Any]],
    uploaded_file: Any,
) -> tuple[Image.Image | None, Image.Image | None, str | None, str | None, str | None]:
    """Resolves active input/GT images along with a deterministic cache token."""
    if uploaded_file is not None:
        token = f"upload:{uploaded_file.name}:{uploaded_file.size}"
        if st.session_state.get("last_upload_token") != token:
            st.session_state["last_upload_token"] = token
            st.session_state["input_kind"] = "upload"

    kind = st.session_state.get("input_kind")
    if kind == "upload" and uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        if not raw_bytes:
            return None, None, None, None, "Berkas unggahan kosong. Pilih file gambar JPG atau PNG yang sah."
        try:
            with Image.open(io.BytesIO(raw_bytes)) as opened:
                img = opened.convert("RGB")
            return img, None, f"Unggahan: {uploaded_file.name}", st.session_state["last_upload_token"], None
        except (UnidentifiedImageError, OSError, ValueError):
            return None, None, None, None, "Format berkas tidak dikenali sebagai citra JPG/PNG yang sah."

    if kind == "preset":
        pid = st.session_state.get("selected_preset_id")
        preset = presets_by_id.get(pid)
        if preset is None:
            return None, None, None, None, "Preset uji yang dipilih tidak ditemukan di assets/demo_presets/."
        try:
            with Image.open(preset["low_path"]) as opened_low:
                low_img = opened_low.convert("RGB")
            gt_img = None
            if preset.get("gt_path") is not None:
                with Image.open(preset["gt_path"]) as opened_gt:
                    gt_img = opened_gt.convert("RGB")
            return low_img, gt_img, f"Preset: {preset['name']}", f"preset:{pid}", None
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            return None, None, None, None, f"Gagal membaca gambar preset: {exc}"

    return None, None, None, None, None


def _restore_with_cache(
    source_token: str,
    model_key: str,
    low_img: Image.Image,
    gt_img: Image.Image | None,
) -> dict[str, Any]:
    """Caches restoration outputs per (source_token, model_key) to avoid redundant CPU reruns."""
    cache: dict[str, dict[str, Any]] = st.session_state.setdefault("restoration_cache", {})
    cache_key = f"{source_token}::{model_key}"
    if cache_key not in cache:
        cache[cache_key] = inference_service.run_restoration(
            low_img,
            model_key=model_key,
            gt_image=gt_img,
            ckpt_root=CKPT_ROOT,
            config_root=CONFIG_ROOT,
        )
    return cache[cache_key]


def _render_sidebar(
    specs: list[model_registry.ModelSpec],
    presets: list[dict[str, Any]],
) -> tuple[Any, str | None, str, str, str, str, str, str]:
    specs_by_key = {s.key: s for s in specs}
    custom_option = {"id": "custom", "name": "6. Kustom (Pilih Kiri & Kanan)"}
    scenario_choices = [*project_scenarios.PROJECT_COMPARISON_SCENARIOS, custom_option]

    with st.sidebar:
        st.subheader("IG-NAFNet Studio")
        st.caption("Darkroom Inspeksi & Ablasi Model")

        selected_scenario = st.selectbox(
            "Skenario uji proyek",
            options=scenario_choices,
            index=0,
            format_func=lambda item: item["name"],
            label_visibility="visible",
        )

        if selected_scenario["id"] == "custom":
            left_opts = [("input", "Input Minim Cahaya")] + [(s.key, s.label) for s in specs]
            right_opts = [(s.key, s.label) for s in specs]
            left_pick = st.selectbox(
                "Model sisi kiri",
                options=left_opts,
                index=0,
                format_func=lambda item: item[1],
            )
            e5_idx = next((idx for idx, item in enumerate(right_opts) if item[0] == "e5"), 0)
            right_pick = st.selectbox(
                "Model sisi kanan",
                options=right_opts,
                index=e5_idx,
                format_func=lambda item: item[1],
            )
            left_key = None if left_pick[0] == "input" else left_pick[0]
            left_label = left_pick[1]
            right_key = right_pick[0]
            right_label = right_pick[1]
            sc_title = f"Perbandingan Kustom: {left_label} vs {right_label}"
            sc_hyp = "Bandingkan langsung kedua keluaran untuk memeriksa ketajaman tekstur dan kestabilan warna di bayangan."
        else:
            left_key = selected_scenario["left_key"]
            left_label = selected_scenario["left_label"]
            right_key = selected_scenario["right_key"]
            right_label = selected_scenario["right_label"]
            sc_title = selected_scenario["title"]
            sc_hyp = selected_scenario["hypothesis"]

        st.markdown("**Citra Uji Offline & Unggahan**")
        for preset in presets:
            if st.button(preset["name"], key=f"preset_{preset['id']}", use_container_width=True):
                st.session_state["input_kind"] = "preset"
                st.session_state["selected_preset_id"] = preset["id"]

        uploaded_file = st.file_uploader(
            "Unggah foto malam (JPG/PNG)",
            type=["jpg", "jpeg", "png"],
            label_visibility="visible",
        )

        ready_count = sum(1 for s in specs if s.available)
        st.caption(f"Bobot 150-epoch lokal siap: {ready_count}/{len(specs)} (E1-E5)")
        if right_key in specs_by_key and not specs_by_key[right_key].available:
            st.caption(f"Peringatan: bobot {right_key.upper()} tidak ada di outputs/minggu14/.")

    return uploaded_file, left_key, left_label, right_key, right_label, sc_title, sc_hyp, selected_scenario["id"]


def main() -> None:
    st.set_page_config(
        page_title="IG-NAFNet Optical Darkroom Studio",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    if "theme" not in st.session_state:
        st.session_state["theme"] = "light"
    with st.sidebar:
        is_dark = st.toggle(
            "Mode gelap lembut",
            value=st.session_state["theme"] == "dark",
            help="Gunakan ungu plum lembut, bukan hitam penuh.",
        )
    st.session_state["theme"] = "dark" if is_dark else "light"
    inject_theme_css(st.session_state["theme"])

    specs = model_registry.list_available_models(ckpt_root=CKPT_ROOT, config_root=CONFIG_ROOT)
    specs_by_key = {s.key: s for s in specs}
    eval15_rows = project_scenarios.load_official_eval15_metrics(eval_root=CKPT_ROOT)
    eval_by_exp = {r["experiment"]: r for r in eval15_rows}
    eval_by_code = {r["code"].lower(): r for r in eval15_rows}
    presets = inference_service.list_demo_presets(preset_root=PRESET_ROOT)
    presets_by_id = {p["id"]: p for p in presets}

    uploaded_file, left_key, left_label, right_key, right_label, sc_title, sc_hyp, _ = _render_sidebar(specs, presets)

    st.title("IG-NAFNet: Cranberry Light Studio")
    st.markdown(
        "<div class='ig-note' style='margin-top:0'>"
        "<div class='ig-note-kicker'>Kelompok Keranberi · Keran Ebri</div>"
        "<div class='ig-note-title'>Pulihkan detail malam dengan cara yang lebih terang.</div>"
        "<div class='ig-note-body'>Pilih citra, bandingkan model, lalu baca bukti performanya dalam satu alur yang rapi.</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    low_img, gt_img, source_label, source_token, load_error = _load_active_images(presets_by_id, uploaded_file)

    tab_inspect, tab_matrix, tab_ablation = st.tabs(
        ["Inspeksi Interaktif", "Matriks E1-E5 (Live)", "Hasil Ablasi & Kasus Gagal"]
    )

    with tab_inspect:
        if load_error is not None:
            render_error_banner(load_error)
        elif low_img is None or source_token is None:
            render_scenario_note(sc_title, sc_hyp)
            st.caption("Pilih salah satu preset uji (LOL-v1 atau LIME/DICM) atau unggah foto malam (JPG/PNG) di panel kiri untuk memulai.")
            readiness_rows = [
                {
                    "Skenario": s.label,
                    "Status Bobot": "Siap" if s.available else "Belum tersedia di outputs/minggu14",
                    "PSNR eval15 (dB)": f"{eval_by_code[s.key]['psnr']:.4f}" if s.key in eval_by_code else "-",
                    "SSIM eval15": f"{eval_by_code[s.key]['ssim']:.4f}" if s.key in eval_by_code else "-",
                }
                for s in specs
            ]
            st.table(readiness_rows)
        else:
            missing_keys = [k for k in (left_key, right_key) if k is not None and (k not in specs_by_key or not specs_by_key[k].available)]
            if missing_keys:
                missing_str = ", ".join(k.upper() for k in missing_keys)
                render_error_banner(
                    f"Bobot lokal untuk skenario {missing_str} belum ditemukan di {CKPT_ROOT}. "
                    "Salin berkas best.pth atau pilih skenario yang bertanda Siap."
                )
            else:
                st.caption(f"Sumber: {source_label}  |  Kiri: {left_label}  |  Kanan: {right_label}")
                right_res = None
                left_res = None
                try:
                    with st.spinner("Memproses restorasi optik..."):
                        right_res = _restore_with_cache(source_token, right_key, low_img, gt_img)
                        if left_key is not None:
                            left_res = _restore_with_cache(source_token, left_key, low_img, gt_img)
                except (FileNotFoundError, ValueError, RuntimeError) as exc:
                    render_error_banner(f"Restorasi gagal dijalankan: {exc}")

                if right_res is not None:
                    left_display = left_res["restored"] if left_res is not None else right_res["input_resized"]
                    img_w, img_h = right_res["restored"].size
                    comp_h = max(430, min(580, 68 + int(round(680.0 * img_h / max(1, img_w)))))
                    comp_html = optical_viewer.build_optical_comparator_html(
                        left_img=left_display,
                        right_img=right_res["restored"],
                        left_label=left_label,
                        right_label=right_label,
                        right_highlight=(right_key == "e5"),
                        height_px=comp_h,
                    )
                    components.html(comp_html, height=comp_h + 12, scrolling=False)

                    render_telemetry_strip(
                        right_result=right_res,
                        right_eval_meta=eval_by_code.get(right_key),
                        left_label=left_label,
                        left_result=left_res,
                    )
                    render_scenario_note(sc_title, sc_hyp)

                    if gt_img is not None:
                        with st.expander("Lihat Citra Acuan Asli (Ground Truth)"):
                            st.image(gt_img, caption="Referensi Terang Asli (LOL-v1)", use_container_width=True)

    with tab_matrix:
        if load_error is not None:
            render_error_banner(load_error)
        elif low_img is None or source_token is None:
            render_scenario_note(
                "Lembar Kontak Multi-Model (E1-E5)",
                "Pilih citra preset atau unggah foto malam di panel kiri untuk membandingkan kelima model berdampingan.",
            )
        else:
            available_specs = [s for s in specs if s.available]
            if not available_specs:
                render_error_banner("Belum ada bobot best.pth di outputs/minggu14/ untuk komparasi multi-model.")
            else:
                st.caption(f"Sumber aktif: {source_label}  |  Model siap dibandingkan: {len(available_specs)}/{len(specs)}")
                if st.button("Jalankan Komparasi E1-E5", type="primary"):
                    labeled_outputs: list[tuple[str, Image.Image]] = [("Input Minim Cahaya", low_img)]
                    rows_out: list[dict[str, Any]] = []
                    batch_ok = True
                    try:
                        with st.spinner("Memproses seluruh model E1 sampai E5..."):
                            for spec in available_specs:
                                res = _restore_with_cache(source_token, spec.key, low_img, gt_img)
                                labeled_outputs.append((spec.label, res["restored"]))
                                meta = eval_by_code.get(spec.key, {})
                                rows_out.append(
                                    {
                                        "Skenario": spec.label,
                                        "Latency (ms)": f"{res['latency_ms']:.2f}",
                        "PSNR Uji (dB)": f"{res['psnr']:.4f}" if res["psnr"] is not None else "N/A",
                        "SSIM Uji": f"{res['ssim']:.4f}" if res["ssim"] is not None else "N/A",
                                        "FLOPs (G)": f"{meta['flops_g']:.4f}" if "flops_g" in meta else "-",
                                    }
                                )
                    except (FileNotFoundError, ValueError, RuntimeError) as exc:
                        batch_ok = False
                        render_error_banner(f"Komparasi multi-model gagal: {exc}")

                    if batch_ok:
                        strip = compare_components.build_multi_model_strip(labeled_outputs, max_cols=3)
                        st.image(strip, caption="Perbandingan Kualitatif Lintas Skenario", use_container_width=True)
                        st.table(rows_out)

    with tab_ablation:
        render_scenario_note(
            "Rekap Resmi LOL-v1 eval15 (150 Epoch, Tanpa GT-Mean)",
            "Seluruh angka diambil langsung dari berkas metrics.json hasil evaluasi tunggal di GPU Kaggle dengan protokol identik.",
        )
        official_table = [
            {
                "Kode": r["code"],
                "Model & Loss": r["model_label"],
                "Params (M)": f"{r['params_m']:.4f}",
                "FLOPs (G)": f"{r['flops_g']:.4f}",
                "PSNR (dB)": f"{r['psnr']:.4f}",
                "SSIM": f"{r['ssim']:.4f}",
                "LPIPS": f"{r['lpips']:.4f}",
            }
            for r in eval15_rows
        ]
        st.table(official_table)

        col_takeaway, col_fig = st.columns([1.0, 1.25])
        with col_takeaway:
            st.markdown("**Empat Temuan Ablasi Terverifikasi**")
            for item in project_scenarios.ABLATION_TAKEAWAYS:
                render_scenario_note(item["title"], item["detail"])

            niqe_rows = project_scenarios.load_niqe_summary_if_ready(
                out_root=CKPT_ROOT,
                fallback_path=WEEK14_ASSETS_ROOT / "niqe_summary.json",
            )
            if niqe_rows is not None:
                st.markdown("**Hasil Uji Dunia Nyata Unpaired 40 Citra (DICM/LIME/ExDark/NPE, NIQE)**")
                niqe_table = [
                    {
                        "Eksperimen": str(r.get("experiment", "")),
                        "Jumlah Citra": int(r.get("num_images", 0)),
                        "NIQE (makin rendah makin baik)": f"{float(r['niqe']):.4f}",
                    }
                    for r in niqe_rows
                ]
                st.table(niqe_table)
                st.caption(
                    "Input Mentah Baseline: NIQE 4.2090. Seluruh 40 citra dikurasi dari benchmark DICM, LIME, ExDark, dan NPE."
                )
            else:
                render_scenario_note(
                    "Status Uji Dunia Nyata Unpaired (NIQE)",
                    "Berkas niqe_summary.json belum tersedia di outputs/minggu14 atau assets/week14.",
                )

        with col_fig:
            fig_choice = st.selectbox(
                "Pilih bukti grafik & kasus gagal Minggu 14",
                options=WEEK14_FIGURES,
                index=0,
                format_func=lambda item: item[0],
            )
            fig_path = WEEK14_ASSETS_ROOT / fig_choice[1]
            if fig_path.is_file():
                st.image(str(fig_path), caption=fig_choice[2], use_container_width=True)
            else:
                st.caption(f"Berkas grafik tidak ditemukan di {fig_path}")
            _ = eval_by_exp


if __name__ == "__main__":
    main()
