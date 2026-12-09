from __future__ import annotations

import json
from pathlib import Path
from typing import Any

OFFICIAL_EVAL15_FALLBACK: list[dict[str, Any]] = [
    {
        "code": "E1",
        "experiment": "e1_zero_dce",
        "model_label": "Zero-DCE (Non-Ref RGB)",
        "epochs": 50,
        "params_m": 0.0794,
        "flops_g": 5.1905,
        "latency_ms": 11.431,
        "psnr": 13.3858,
        "ssim": 0.4612,
        "lpips": 0.5824,
        "eval_dir": "eval_test_e1_zero_dce",
    },
    {
        "code": "E2",
        "experiment": "e2_nafnet_l1",
        "model_label": "NAFNet-w32 (L1 RGB)",
        "epochs": 150,
        "params_m": 3.0846,
        "flops_g": 8.4855,
        "latency_ms": 31.250,
        "psnr": 20.5158,
        "ssim": 0.7670,
        "lpips": 0.2454,
        "eval_dir": "eval_test_e2_nafnet_l1",
    },
    {
        "code": "E3",
        "experiment": "e3_retinexformer_l1",
        "model_label": "Retinexformer (L1 RGB)",
        "epochs": 150,
        "params_m": 1.3083,
        "flops_g": 12.4560,
        "latency_ms": 41.293,
        "psnr": 20.6750,
        "ssim": 0.7687,
        "lpips": 0.2293,
        "eval_dir": "eval_test_e3_retinexformer",
    },
    {
        "code": "E4",
        "experiment": "e4_ig_nafnet_charb",
        "model_label": "IG-NAFNet (Charbonnier RGB)",
        "epochs": 150,
        "params_m": 3.2293,
        "flops_g": 9.6263,
        "latency_ms": 34.113,
        "psnr": 20.5731,
        "ssim": 0.7671,
        "lpips": 0.2450,
        "eval_dir": "eval_test_e4_ig_nafnet_chb",
    },
    {
        "code": "E5",
        "experiment": "e5_ig_nafnet_ycbcr",
        "model_label": "IG-NAFNet (YCbCr Decoupled)",
        "epochs": 150,
        "params_m": 3.2293,
        "flops_g": 9.6263,
        "latency_ms": 39.678,
        "psnr": 20.7185,
        "ssim": 0.7921,
        "lpips": 0.2167,
        "eval_dir": "eval_test_e5_ig_nafnet",
    },
]

PROJECT_COMPARISON_SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "input_vs_e5",
        "name": "1. Input Gelap vs E5 IG-NAFNet (Usulan)",
        "left_key": None,
        "left_label": "Input Minim Cahaya",
        "right_key": "e5",
        "right_label": "E5 IG-NAFNet (YCbCr)",
        "title": "Restorasi Simultan: Pencerahan Adaptif dan Denoising",
        "hypothesis": "E5 mengangkat luminansi dari bayangan gelap sambil menekan noise sensor dan menjaga akurasi warna.",
    },
    {
        "id": "e1_vs_e5",
        "name": "2. E1 Zero-DCE vs E5 IG-NAFNet (Efek Denoiser)",
        "left_key": "e1",
        "left_label": "E1 Zero-DCE (Tanpa Denoiser)",
        "right_key": "e5",
        "right_label": "E5 IG-NAFNet (YCbCr)",
        "title": "Ablasi E1 -> E5: Mengapa Pencerahan Saja Menguatkan Noise",
        "hypothesis": "Pada eval15, E1 berhenti di 13,39 dB (LPIPS 0,5824) karena noise ikut terangkat, sementara E5 mencapai 20,72 dB.",
    },
    {
        "id": "e2_vs_e4",
        "name": "3. E2 NAFNet Polos vs E4 IG-NAFNet (Illumination Gate)",
        "left_key": "e2",
        "left_label": "E2 NAFNet-w32 (L1 RGB)",
        "right_key": "e4",
        "right_label": "E4 IG-NAFNet (Charb RGB)",
        "title": "Ablasi E2 -> E4: Kontribusi Murni Illumination Prior",
        "hypothesis": "Dengan topologi U-Net identik, suntikan L_prior hanya menambah 0,14M param dan menaikkan val PSNR +0,62 dB.",
    },
    {
        "id": "e4_vs_e5",
        "name": "4. E4 Charbonnier RGB vs E5 YCbCr Loss (Dekopling Warna)",
        "left_key": "e4",
        "left_label": "E4 IG-NAFNet (Charb RGB)",
        "right_key": "e5",
        "right_label": "E5 IG-NAFNet (YCbCr)",
        "title": "Ablasi E4 -> E5: Pengaruh YCbCr Decoupled Loss Tanpa Overhead",
        "hypothesis": "Memisahkan SSIM(Y) dan gradien CbCr menaikkan SSIM +0,0250 serta menurunkan LPIPS -0,0283 dengan 0 tambah FLOPs.",
    },
    {
        "id": "e3_vs_e5",
        "name": "5. E3 Retinexformer vs E5 IG-NAFNet (Transformer vs CNN)",
        "left_key": "e3",
        "left_label": "E3 Retinexformer (L1 RGB)",
        "right_key": "e5",
        "right_label": "E5 IG-NAFNet (YCbCr)",
        "title": "Perbandingan SOTA E3 vs E5: Lebih Unggul dengan 22,7% Lebih Hemat FLOPs",
        "hypothesis": "E5 mengalahkan Retinexformer di PSNR (+0,04 dB), SSIM (+0,0234), dan LPIPS (-0,0126) dengan 9,63G vs 12,46G FLOPs.",
    },
]

ABLATION_TAKEAWAYS: list[dict[str, str]] = [
    {
        "title": "Perlu Denoiser End-to-End (E1 -> E2)",
        "detail": "Zero-DCE (13,39 dB) mengangkat noise kromatik di area bayangan. Menambahkan backbone U-Net NAFNet menaikkan PSNR +7,13 dB dan SSIM +0,3058.",
    },
    {
        "title": "Kontribusi Illumination Gate (E2 -> E4)",
        "detail": "Hanya menambah 0,1447M parameter di topologi width=32 yang identik, modul L_prior menaikkan Best Val PSNR (+0,6221 dB) dan eval15 (+0,0573 dB).",
    },
    {
        "title": "Lonjakan Persepsi YCbCr Loss (E4 -> E5)",
        "detail": "Tanpa 1 FLOP pun tambahan saat inferensi, dekopling SSIM(Y) + grad(Cb, Cr) menaikkan SSIM +0,0250 (0,7921) dan menurunkan LPIPS -0,0283 (0,2167).",
    },
    {
        "title": "Efisiensi vs Transformer (E5 vs E3 Retinexformer)",
        "detail": "E5 unggul pada PSNR, SSIM, dan LPIPS sekaligus menekan beban komputasi 22,7% (9,63G vs 12,46G FLOPs pada 256 x 256).",
    },
]


def load_official_eval15_metrics(eval_root: Path = Path("outputs/minggu14")) -> list[dict[str, Any]]:
    """Loads verified LOL-v1 eval15 JSON metrics from disk, falling back cleanly if local outputs are absent."""
    root = Path(eval_root)
    rows: list[dict[str, Any]] = []
    for base in OFFICIAL_EVAL15_FALLBACK:
        entry = dict(base)
        json_path = root / base["eval_dir"] / "metrics.json"
        if json_path.is_file():
            try:
                loaded = json.loads(json_path.read_text(encoding="utf-8"))
                for field in ("params_m", "flops_g", "latency_ms", "psnr", "ssim", "lpips"):
                    if field in loaded:
                        entry[field] = float(loaded[field])
            except (OSError, ValueError, KeyError):
                pass
        rows.append(entry)
    return rows


def load_niqe_summary_if_ready(
    out_root: Path = Path("outputs/minggu14"),
    fallback_path: Path | None = None,
) -> list[dict[str, Any]] | None:
    """Returns real unpaired NIQE summary if niqe_summary.json exists, or falls back when configured."""
    candidates = [Path(out_root) / "niqe_summary.json"]
    if fallback_path is not None:
        candidates.append(Path(fallback_path))

    for summary_path in candidates:
        if not summary_path.is_file():
            continue
        try:
            rows = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(rows, list) and len(rows) > 0:
            return rows
    return None
