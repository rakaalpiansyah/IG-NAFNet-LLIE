from __future__ import annotations

from html import escape
from typing import Any

import streamlit as st

DARK_OPTICS_CSS = """
<style>
  ::selection {
    background: #FDE68A !important;
    color: #000000 !important;
  }
  ::-webkit-scrollbar {
    width: 8px;
    height: 8px;
  }
  ::-webkit-scrollbar-track {
    background: #0B0C0E;
  }
  ::-webkit-scrollbar-thumb {
    background: #27272A;
    border-radius: 4px;
  }
  ::-webkit-scrollbar-thumb:hover {
    background: #71717A;
  }
  html, body, .stApp, [data-testid="stAppViewContainer"] {
    background-color: #000000 !important;
    color: #F4F4F5 !important;
    overflow-x: hidden !important;
  }
  [data-testid="stSidebar"] {
    background-color: #0B0C0E !important;
    border-right: 1px solid #27272A;
  }
  [data-testid="stHeader"] {
    background-color: #000000 !important;
  }
  #MainMenu { visibility: hidden; }
  footer { visibility: hidden; }
  .stMarkdown p, .stMarkdown li, label {
    color: #F4F4F5 !important;
  }
  [data-testid="stCaptionContainer"] p {
    color: #A1A1AA !important;
  }
  h1 {
    font-size: 1.65rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em !important;
    color: #FFFFFF !important;
    margin-bottom: 0.15rem !important;
  }
  h2, h3 {
    font-size: 1.15rem !important;
    font-weight: 600 !important;
    color: #FFFFFF !important;
  }
  .stButton > button {
    min-height: 44px !important;
    border: 1px solid #71717A !important;
    background-color: #14161A !important;
    color: #F4F4F5 !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    transition: background-color 150ms ease, border-color 150ms ease;
  }
  .stButton > button:hover {
    background-color: #1D2026 !important;
    border-color: #F4F4F5 !important;
  }
  .stButton > button[kind="primary"] {
    background-color: #FDE68A !important;
    color: #000000 !important;
    border: 1px solid #FDE68A !important;
  }
  .stButton > button[kind="primary"]:hover {
    background-color: #FCD34D !important;
    color: #000000 !important;
  }
  button:focus-visible, input:focus-visible, select:focus-visible, [tabindex]:focus-visible {
    outline: 2px solid #FDE68A !important;
    outline-offset: 2px !important;
  }
  [role="tab"] {
    min-height: 44px !important;
    color: #A1A1AA !important;
    font-weight: 600 !important;
    transition: color 150ms ease;
  }
  [role="tab"][aria-selected="true"] {
    color: #FDE68A !important;
    border-bottom-color: #FDE68A !important;
  }
  .ig-telemetry {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    background-color: #0B0C0E;
    border: 1px solid #27272A;
    border-radius: 6px;
    margin: 10px 0 14px 0;
    overflow: hidden;
  }
  .ig-tel-cell {
    padding: 10px 14px;
    border-right: 1px solid #27272A;
    min-width: 0;
  }
  .ig-tel-cell:last-child {
    border-right: none;
  }
  .ig-tel-lbl {
    color: #A1A1AA;
    font-size: 0.78rem;
    font-weight: 600;
    margin-bottom: 4px;
  }
  .ig-tel-val {
    color: #FFFFFF;
    font-family: ui-monospace, Consolas, "Courier New", monospace;
    font-variant-numeric: tabular-nums;
    font-size: 1.08rem;
    font-weight: 700;
    line-height: 1.3;
  }
  .ig-tel-sub {
    color: #FDE68A;
    font-family: ui-monospace, Consolas, "Courier New", monospace;
    font-variant-numeric: tabular-nums;
    font-size: 0.78rem;
    margin-top: 2px;
  }
  .ig-tel-sub.muted {
    color: #A1A1AA;
    font-family: "Segoe UI", system-ui, sans-serif;
  }
  @media (max-width: 820px) {
    .ig-telemetry {
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .ig-tel-cell {
      border-bottom: 1px solid #27272A;
    }
  }
  .ig-note {
    padding: 10px 0 12px 0;
    border-top: 1px solid #27272A;
    border-bottom: 1px solid #27272A;
    margin: 8px 0 14px 0;
  }
  .ig-note-title {
    color: #FFFFFF;
    font-size: 0.98rem;
    font-weight: 600;
    margin-bottom: 4px;
  }
  .ig-note-body {
    color: #A1A1AA;
    font-size: 0.9rem;
    line-height: 1.45;
  }
  .ig-error-banner {
    background-color: #0B0C0E;
    border: 1px solid #FCA5A5;
    border-radius: 6px;
    padding: 14px 16px;
    color: #FCA5A5;
    font-weight: 500;
    margin: 8px 0;
  }
</style>
"""


def inject_dark_optics_css() -> str:
    """Backward-compatible entry point for the soft Cranberry light theme."""
    return inject_theme_css("light")


def inject_theme_css(theme: str = "light") -> str:
    """Apply Cranberry's cream, pastel-lilac and butter-yellow palette."""
    dark = theme == "dark"
    page = "#282338" if dark else "#FFF9F1"
    surface = "#352D48" if dark else "#FFFFFF"
    alt = "#403654" if dark else "#F8EEE5"
    text = "#F9F2EA" if dark else "#392F46"
    muted = "#CFC3D6" if dark else "#776A78"
    border = "#5B4D68" if dark else "#EADBD0"
    accent = "#D8C5F2"
    css = f"""
    <style>
      html, body, .stApp, [data-testid="stAppViewContainer"] {{ background: {page} !important; color: {text} !important; }}
      [data-testid="stAppViewContainer"] .block-container {{ padding-top: 2.4rem !important; padding-bottom: 3.6rem !important; max-width: 1380px !important; }}
      [data-testid="stTabs"] {{ margin-top: 1.7rem !important; }}
      [data-testid="stSidebar"], [data-testid="stHeader"] {{ background: {alt} !important; border-color: {border} !important; }}
      .stMarkdown p, .stMarkdown li, label, h1, h2, h3 {{ color: {text} !important; }}
      [data-testid="stCaptionContainer"] p, [role="tab"] {{ color: {muted} !important; }}
      .stButton > button, [data-baseweb="select"] > div, [data-testid="stFileUploaderDropzone"] {{ background: {surface} !important; color: {text} !important; border-color: {border} !important; border-radius: 14px !important; }}
      .stButton > button:hover {{ background: {alt} !important; border-color: {accent} !important; }}
      .stButton > button[kind="primary"] {{ background: #F5D98A !important; color: #392F46 !important; border-color: #F5D98A !important; }}
      [role="tab"][aria-selected="true"] {{ color: {accent} !important; border-bottom-color: {accent} !important; }}
      .ig-telemetry {{ background: {surface} !important; border-color: {border} !important; border-radius: 18px !important; }}
      .ig-tel-cell {{ border-color: {border} !important; }}
      .ig-tel-lbl, .ig-tel-sub.muted, .ig-note-body {{ color: {muted} !important; }}
      .ig-tel-val, .ig-note-title {{ color: {text} !important; }}
      .ig-tel-sub {{ color: #B895D9 !important; }}
      .ig-note {{ border-color: {border} !important; }}
      .ig-note {{ background: linear-gradient(135deg, {surface} 0%, {alt} 100%) !important; border-radius: 20px !important; padding: 18px 20px !important; box-shadow: 0 10px 28px rgba(104, 76, 126, 0.08) !important; }}
      .ig-note-kicker {{ color: #B895D9 !important; text-transform: uppercase; letter-spacing: .12em; font-size: .68rem; font-weight: 800; margin-bottom: 6px; }}
      .ig-note-title {{ font-size: 1.08rem !important; margin-bottom: 7px !important; }}
      .ig-error-banner {{ background: {surface} !important; }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)
    return css


def render_telemetry_strip(
    right_result: dict[str, Any],
    right_eval_meta: dict[str, Any] | None = None,
    left_label: str = "Input Minim Cahaya",
    left_result: dict[str, Any] | None = None,
) -> None:
    """Renders a unified hairline telemetry strip with optional Head-to-Head quality deltas."""
    lat_str = f"{float(right_result['latency_ms']):.1f} ms"
    res_str = f"{int(right_result['width'])} x {int(right_result['height'])}"

    psnr_r = right_result.get("psnr")
    ssim_r = right_result.get("ssim")
    psnr_str = f"{float(psnr_r):.2f} dB" if psnr_r is not None else "-"
    ssim_str = f"{float(ssim_r):.4f}" if ssim_r is not None else "-"

    psnr_delta = ""
    ssim_delta = ""
    if left_result is not None and psnr_r is not None and left_result.get("psnr") is not None:
        dp = float(psnr_r) - float(left_result["psnr"])
        psnr_delta = f'<div class="ig-tel-sub">{dp:+.2f} dB vs Kiri</div>'
    elif psnr_r is None:
        psnr_delta = '<div class="ig-tel-sub muted">Tanpa GT</div>'

    if left_result is not None and ssim_r is not None and left_result.get("ssim") is not None:
        ds = float(ssim_r) - float(left_result["ssim"])
        ssim_delta = f'<div class="ig-tel-sub">{ds:+.4f} vs Kiri</div>'
    elif ssim_r is None:
        ssim_delta = '<div class="ig-tel-sub muted">Tanpa GT</div>'

    if right_eval_meta is not None:
        comp_str = f"{float(right_eval_meta['params_m']):.2f}M / {float(right_eval_meta['flops_g']):.2f}G"
        comp_sub = f"eval15: {float(right_eval_meta['psnr']):.2f} dB"
    else:
        comp_str = "-"
        comp_sub = "Profil 256x256"

    lat_sub = (
        f"vs {left_result['latency_ms']:.1f} ms"
        if left_result is not None
        else escape(str(right_result.get("model_key", "")).upper())
    )

    short_left = left_label.split("(")[0].strip() if "(" in left_label else left_label[:28]
    html = (
        '<div class="ig-telemetry" role="region" aria-label="Telemetri Inferensi Model">'
        f'<div class="ig-tel-cell"><div class="ig-tel-lbl">Latency (CPU/GPU)</div><div class="ig-tel-val">{lat_str}</div><div class="ig-tel-sub muted">{lat_sub}</div></div>'
        f'<div class="ig-tel-cell"><div class="ig-tel-lbl">Resolusi Uji</div><div class="ig-tel-val">{res_str}</div><div class="ig-tel-sub muted">{escape(short_left)}</div></div>'
        f'<div class="ig-tel-cell"><div class="ig-tel-lbl">PSNR</div><div class="ig-tel-val">{psnr_str}</div>{psnr_delta}</div>'
        f'<div class="ig-tel-cell"><div class="ig-tel-lbl">SSIM</div><div class="ig-tel-val">{ssim_str}</div>{ssim_delta}</div>'
        f'<div class="ig-tel-cell"><div class="ig-tel-lbl">Params / FLOPs</div><div class="ig-tel-val">{comp_str}</div><div class="ig-tel-sub muted">{comp_sub}</div></div>'
        "</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def render_metric_cards(result: dict[str, Any]) -> None:
    """Backward-compatible wrapper delegating to the unified hairline telemetry strip."""
    render_telemetry_strip(result)


def render_scenario_note(title: str, detail: str) -> None:
    """Renders a compact explanation card with a clear visual hierarchy."""
    st.markdown(
        f'<div class="ig-note">'
        f'<div class="ig-note-kicker">Catatan riset Keranberi</div>'
        f'<div class="ig-note-title">{escape(title)}</div>'
        f'<div class="ig-note-body">{escape(detail)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_error_banner(message: str) -> None:
    """Displays an accessible #FCA5A5 error message box without exposing stack traces."""
    st.markdown(
        f'<div class="ig-error-banner" role="alert">{escape(str(message))}</div>',
        unsafe_allow_html=True,
    )
