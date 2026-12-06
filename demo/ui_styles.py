from __future__ import annotations

from html import escape
from typing import Any

import streamlit as st

DARK_OPTICS_CSS = """
<style>
  html, body, .stApp, [data-testid="stAppViewContainer"] {
    background-color: #000000 !important;
    color: #FFFFFF !important;
    overflow-x: hidden !important;
  }
  [data-testid="stSidebar"] {
    background-color: #09090B !important;
    border-right: 1px solid #71717A;
  }
  [data-testid="stHeader"] {
    background-color: #000000 !important;
  }
  .stMarkdown p, .stMarkdown li, label, .stCaption {
    color: #D4D4D8 !important;
  }
  [data-testid="stCaptionContainer"] p {
    color: #A1A1AA !important;
  }
  .stButton > button {
    min-height: 44px !important;
    border: 1px solid #71717A !important;
    background-color: #111115 !important;
    color: #FFFFFF !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
  }
  .stButton > button[kind="primary"] {
    background-color: #FDE68A !important;
    color: #000000 !important;
    border: 1px solid #FDE68A !important;
  }
  button:focus-visible, input:focus-visible, [tabindex]:focus-visible {
    outline: 2px solid #93C5FD !important;
    outline-offset: 2px !important;
  }
  [role="tab"] {
    min-height: 44px !important;
    color: #D4D4D8 !important;
  }
  [role="tab"][aria-selected="true"] {
    color: #93C5FD !important;
    border-bottom-color: #93C5FD !important;
  }
  [data-testid="stMetric"] {
    background-color: #09090B;
    border: 1px solid #71717A;
    border-radius: 6px;
    padding: 10px 12px;
  }
  [data-testid="stMetricLabel"] p {
    color: #A1A1AA !important;
    font-size: 0.82rem !important;
    white-space: normal !important;
  }
  [data-testid="stMetricValue"],
  [data-testid="stMetricValue"] > div {
    color: #FFFFFF !important;
    font-family: ui-monospace, Consolas, "Courier New", monospace !important;
    font-variant-numeric: tabular-nums !important;
    font-size: clamp(1.05rem, 1.35vw, 1.45rem) !important;
    line-height: 1.3 !important;
    overflow: visible !important;
    text-overflow: clip !important;
  }
  .ig-empty-card {
    background-color: #09090B;
    border: 1px solid #71717A;
    border-radius: 6px;
    padding: 18px 20px;
    color: #D4D4D8;
  }
  .ig-error-banner {
    background-color: #111115;
    border: 1px solid #FCA5A5;
    border-radius: 6px;
    padding: 14px 16px;
    color: #FCA5A5;
    font-weight: 500;
  }
</style>
"""


def inject_dark_optics_css() -> str:
    """Applies the dark-optics palette, focus outlines, and WCAG AA surfaces to Streamlit."""
    st.markdown(DARK_OPTICS_CSS, unsafe_allow_html=True)
    return DARK_OPTICS_CSS


def render_metric_cards(result: dict[str, Any]) -> None:
    """Renders real inference latency, resolution, and optional reference quality metrics."""
    col_lat, col_res, col_psnr, col_ssim = st.columns(4)
    col_lat.metric("Latency", f"{float(result['latency_ms']):.2f} ms")
    col_res.metric("Resolusi", f"{int(result['width'])} x {int(result['height'])}")

    psnr = result.get("psnr")
    ssim = result.get("ssim")
    col_psnr.metric("PSNR", f"{float(psnr):.2f} dB" if psnr is not None else "-")
    col_ssim.metric("SSIM", f"{float(ssim):.4f}" if ssim is not None else "-")


def render_error_banner(message: str) -> None:
    """Displays an accessible #FCA5A5 error message box without exposing stack traces."""
    safe_msg = escape(str(message))
    st.markdown(
        f'<div class="ig-error-banner" role="alert">{safe_msg}</div>',
        unsafe_allow_html=True,
    )


def render_empty_card(title: str, body: str) -> None:
    """Displays the initial empty-state instruction card with >= 4.5:1 text contrast."""
    st.markdown(
        f'<div class="ig-empty-card">'
        f'<div style="color:#FFFFFF;font-weight:600;font-size:1.05rem;margin-bottom:6px;">{escape(title)}</div>'
        f'<div style="color:#D4D4D8;">{escape(body)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )
