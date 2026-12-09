from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

DEFAULT_EXPERIMENTS: tuple[tuple[str, str], ...] = (
    ("e1_zero_dce", "configs/e1_zero_dce.yaml"),
    ("e2_nafnet_l1", "configs/e2_nafnet_l1.yaml"),
    ("e3_retinexformer", "configs/e3_retinexformer_l1.yaml"),
    ("e4_ig_nafnet_chb", "configs/e4_ig_nafnet_charb.yaml"),
    ("e5_ig_nafnet", "configs/e5_ig_nafnet_ycbcr.yaml"),
)


def format_niqe_markdown_table(rows: list[dict[str, Any]]) -> str:
    """Formats aggregated NIQE summary rows as a clean Markdown table."""
    lines = [
        "| Eksperimen | Jumlah Foto | Latency (ms) | NIQE Smartphone |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['experiment']}` | {int(r['num_images'])} | {float(r['latency_ms']):.3f} | {float(r['niqe']):.4f} |"
        )
    return "\n".join(lines)


def run_niqe_suite(
    data_dir: Path,
    ckpt_root: Path = Path("outputs/minggu14"),
    out_root: Path = Path("outputs/minggu14"),
    config_root: Path = Path("configs"),
    eval_fn: Callable[[argparse.Namespace], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Runs unpaired NIQE evaluation across E1-E5 checkpoints without retraining."""
    if eval_fn is None:
        from evaluate import evaluate_run

        eval_fn = evaluate_run

    data_path = Path(data_dir)
    if not data_path.is_dir():
        raise FileNotFoundError(f"Processed unpaired image folder not found: {data_path}")

    out_base = Path(out_root)
    out_base.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []

    for ckpt_folder, cfg_rel in DEFAULT_EXPERIMENTS:
        cfg_path = config_root / Path(cfg_rel).name
        ckpt_path = Path(ckpt_root) / ckpt_folder / "best.pth"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found for {ckpt_folder}: {ckpt_path}")

        ns = argparse.Namespace(
            config=str(cfg_path),
            ckpt=str(ckpt_path),
            data_dir=str(data_path),
            out_dir=str(out_base / f"eval_niqe_{ckpt_folder}"),
            split="unpaired",
            split_file="splits/lol_v1_split.json",
            confirm_final_test=False,
            no_lpips=True,
            no_niqe=False,
        )
        metrics = eval_fn(ns)
        niqe_val = metrics.get("niqe")
        if niqe_val is None or not math.isfinite(float(niqe_val)):
            raise ValueError(f"Invalid or NaN NIQE score returned for {ckpt_folder}: {niqe_val}")

        summary_rows.append(
            {
                "experiment": str(metrics.get("experiment", ckpt_folder)),
                "ckpt_folder": ckpt_folder,
                "num_images": int(metrics.get("num_images", 0)),
                "latency_ms": round(float(metrics.get("latency_ms", 0.0)), 3),
                "niqe": round(float(niqe_val), 4),
            }
        )

    (out_base / "niqe_summary.json").write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    return summary_rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run E1-E5 NIQE benchmark on processed smartphone photos.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/smartphone_night"))
    parser.add_argument("--ckpt-root", type=Path, default=Path("outputs/minggu14"))
    parser.add_argument("--out-root", type=Path, default=Path("outputs/minggu14"))
    parser.add_argument("--config-root", type=Path, default=Path("configs"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    rows = run_niqe_suite(
        data_dir=args.data_dir,
        ckpt_root=args.ckpt_root,
        out_root=args.out_root,
        config_root=args.config_root,
    )
    print(format_niqe_markdown_table(rows))


if __name__ == "__main__":
    main()
