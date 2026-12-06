from __future__ import annotations

import base64
from html import escape
import io
import uuid

from PIL import Image


def image_to_base64_png(image: Image.Image) -> str:
    """Encodes a PIL image into an inline base64 PNG string for zero-network HTML rendering."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_optical_comparator_html(
    left_img: Image.Image,
    right_img: Image.Image,
    left_label: str,
    right_label: str,
    right_highlight: bool = True,
    height_px: int = 560,
) -> str:
    """Builds a self-contained offline 60-FPS HTML5 optical comparator with Curtain, Side, and 3x Loupe modes."""
    left_rgb = left_img.convert("RGB")
    right_rgb = right_img.convert("RGB")
    if right_rgb.size != left_rgb.size:
        right_rgb = right_rgb.resize(left_rgb.size, Image.Resampling.LANCZOS)

    w, h = left_rgb.size
    left_b64 = image_to_base64_png(left_rgb)
    right_b64 = image_to_base64_png(right_rgb)
    uid = f"ig_{uuid.uuid4().hex[:8]}"

    safe_left = escape(left_label)
    safe_right = escape(right_label)
    right_border = "#FDE68A" if right_highlight else "#71717A"
    right_text = "#FDE68A" if right_highlight else "#F4F4F5"

    stage_h = max(320, int(height_px) - 72)

    return f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8" />
<style>
  *, *::before, *::after {{ box-sizing: border-box; }}
  html, body {{
    margin: 0;
    padding: 0;
    background: #000000;
    color: #F4F4F5;
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    overflow: hidden;
  }}
  #{uid} {{
    display: flex;
    flex-direction: column;
    gap: 10px;
    background: #000000;
    user-select: none;
  }}
  #{uid} .bar {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 8px 12px;
    background: #0B0C0E;
    border: 1px solid #27272A;
    border-radius: 6px;
    flex-wrap: wrap;
  }}
  #{uid} .modes {{
    display: flex;
    gap: 6px;
  }}
  #{uid} button {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    min-height: 36px;
    padding: 0 12px;
    border-radius: 6px;
    border: 1px solid #71717A;
    background: #14161A;
    color: #F4F4F5;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    transition: background-color 150ms ease, border-color 150ms ease;
  }}
  #{uid} button:hover {{
    background: #1D2026;
  }}
  #{uid} button[aria-pressed="true"] {{
    background: #FDE68A;
    color: #000000;
    border-color: #FDE68A;
  }}
  #{uid} button:focus-visible,
  #{uid} .handle:focus-visible {{
    outline: 2px solid #FDE68A;
    outline-offset: 2px;
  }}
  #{uid} .meta {{
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 13px;
    color: #A1A1AA;
  }}
  #{uid} .pct {{
    font-family: ui-monospace, Consolas, monospace;
    font-variant-numeric: tabular-nums;
    color: #FDE68A;
    font-weight: 700;
    min-width: 44px;
    text-align: right;
  }}
  #{uid} .stage {{
    position: relative;
    width: 100%;
    height: {stage_h}px;
    background: #000000;
    border: 1px solid #27272A;
    border-radius: 6px;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  #{uid} .curtain-wrap {{
    position: relative;
    height: 100%;
    max-width: 100%;
    aspect-ratio: {w} / {h};
    overflow: hidden;
    cursor: ew-resize;
    touch-action: none;
  }}
  #{uid} .curtain-wrap img {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
    pointer-events: none;
  }}
  #{uid} .right-layer {{
    clip-path: inset(0 0 0 var(--split, 50%));
  }}
  #{uid} .divider {{
    position: absolute;
    top: 0;
    bottom: 0;
    left: var(--split, 50%);
    width: 2px;
    margin-left: -1px;
    background: #FFFFFF;
    pointer-events: none;
  }}
  #{uid} .handle {{
    position: absolute;
    top: 50%;
    left: var(--split, 50%);
    transform: translate(-50%, -50%);
    width: 36px;
    height: 36px;
    border-radius: 999px;
    background: #0B0C0E;
    border: 2px solid #FDE68A;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #FDE68A;
    cursor: ew-resize;
  }}
  #{uid} .badge {{
    position: absolute;
    top: 10px;
    padding: 4px 10px;
    border-radius: 4px;
    background: rgba(0, 0, 0, 0.82);
    font-size: 12px;
    font-weight: 600;
    pointer-events: none;
  }}
  #{uid} .badge-left {{
    left: 10px;
    color: #F4F4F5;
    border: 1px solid #71717A;
  }}
  #{uid} .badge-right {{
    right: 10px;
    color: {right_text};
    border: 1px solid {right_border};
  }}
  #{uid} .hidden {{ display: none !important; }}
  #{uid} .side-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    width: 100%;
    height: 100%;
    padding: 10px;
  }}
  #{uid} .side-pane {{
    position: relative;
    background: #0B0C0E;
    border: 1px solid #27272A;
    border-radius: 4px;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  #{uid} .side-pane img {{
    max-width: 100%;
    max-height: 100%;
    object-fit: contain;
  }}
  #{uid} .loupe-layout {{
    display: grid;
    grid-template-columns: 1.1fr 1fr 1fr;
    gap: 10px;
    width: 100%;
    height: 100%;
    padding: 10px;
  }}
  #{uid} .loupe-map {{
    position: relative;
    background: #0B0C0E;
    border: 1px solid #71717A;
    border-radius: 4px;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  #{uid} .loupe-inner {{
    position: relative;
    width: 100%;
    max-height: 100%;
    aspect-ratio: {w} / {h};
    cursor: crosshair;
  }}
  #{uid} .loupe-inner img {{
    width: 100%;
    height: 100%;
    display: block;
    pointer-events: none;
  }}
  #{uid} .reticle {{
    position: absolute;
    width: 44px;
    height: 44px;
    margin: -22px 0 0 -22px;
    border: 2px solid #FDE68A;
    border-radius: 4px;
    left: 50%;
    top: 50%;
    pointer-events: none;
  }}
  #{uid} .loupe-lens {{
    position: relative;
    border: 1px solid #71717A;
    border-radius: 4px;
    background-color: #000000;
    background-repeat: no-repeat;
    background-size: 300% auto;
    image-rendering: pixelated;
  }}
  #{uid} .loupe-lens.right {{
    border-color: {right_border};
  }}
</style>
</head>
<body>
<div id="{uid}">
  <div class="bar">
    <div class="modes" role="toolbar" aria-label="Mode tampilan komparasi">
      <button type="button" data-mode="curtain" aria-pressed="true">
        <svg width="15" height="15" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><rect x="1.5" y="2.5" width="13" height="11" rx="1.5"/><line x1="8" y1="2.5" x2="8" y2="13.5"/></svg>
        Tirai (Drag)
      </button>
      <button type="button" data-mode="side" aria-pressed="false">
        <svg width="15" height="15" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><rect x="1.5" y="2.5" width="5.5" height="11" rx="1"/><rect x="9" y="2.5" width="5.5" height="11" rx="1"/></svg>
        Berdampingan
      </button>
      <button type="button" data-mode="loupe" aria-pressed="false">
        <svg width="15" height="15" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><circle cx="7" cy="7" r="4.5"/><line x1="10.4" y1="10.4" x2="14" y2="14"/></svg>
        Loupe 3x
      </button>
    </div>
    <div class="meta">
      <span id="{uid}_hint">Seret tirai atau pakai panah kiri/kanan</span>
      <span id="{uid}_pct" class="pct">50%</span>
      <button type="button" id="{uid}_reset">Reset</button>
    </div>
  </div>

  <div class="stage">
    <div id="{uid}_curtain" class="curtain-wrap" style="--split: 50%;">
      <img src="data:image/png;base64,{left_b64}" alt="{safe_left}" />
      <img class="right-layer" src="data:image/png;base64,{right_b64}" alt="{safe_right}" />
      <div class="divider"></div>
      <div id="{uid}_handle" class="handle" role="slider" tabindex="0" aria-label="Posisi pembagi komparasi" aria-valuemin="0" aria-valuemax="100" aria-valuenow="50">
        <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><polyline points="6,4 2.5,8 6,12"/><polyline points="10,4 13.5,8 10,12"/></svg>
      </div>
      <div class="badge badge-left">{safe_left}</div>
      <div class="badge badge-right">{safe_right}</div>
    </div>

    <div id="{uid}_side" class="side-grid hidden">
      <div class="side-pane">
        <img src="data:image/png;base64,{left_b64}" alt="{safe_left}" />
        <div class="badge badge-left">{safe_left}</div>
      </div>
      <div class="side-pane" style="border-color:{right_border};">
        <img src="data:image/png;base64,{right_b64}" alt="{safe_right}" />
        <div class="badge badge-right">{safe_right}</div>
      </div>
    </div>

    <div id="{uid}_loupe" class="loupe-layout hidden">
      <div class="loupe-map">
        <div id="{uid}_map" class="loupe-inner" title="Gerakkan kursor untuk memindai piksel, klik untuk mengunci posisi">
          <img src="data:image/png;base64,{right_b64}" alt="Peta posisi zoom" />
          <div id="{uid}_reticle" class="reticle"></div>
        </div>
        <div class="badge badge-left">Peta Fokus (Klik Kunci)</div>
      </div>
      <div id="{uid}_lens_l" class="loupe-lens" style="background-image:url('data:image/png;base64,{left_b64}');background-position:50% 50%;">
        <div class="badge badge-left">{safe_left} (3x)</div>
      </div>
      <div id="{uid}_lens_r" class="loupe-lens right" style="background-image:url('data:image/png;base64,{right_b64}');background-position:50% 50%;">
        <div class="badge badge-right">{safe_right} (3x)</div>
      </div>
    </div>
  </div>
</div>

<script>
(function() {{
  const root = document.getElementById("{uid}");
  const curtain = document.getElementById("{uid}_curtain");
  const side = document.getElementById("{uid}_side");
  const loupe = document.getElementById("{uid}_loupe");
  const handle = document.getElementById("{uid}_handle");
  const pctEl = document.getElementById("{uid}_pct");
  const hintEl = document.getElementById("{uid}_hint");
  const resetBtn = document.getElementById("{uid}_reset");
  const mapEl = document.getElementById("{uid}_map");
  const reticle = document.getElementById("{uid}_reticle");
  const lensL = document.getElementById("{uid}_lens_l");
  const lensR = document.getElementById("{uid}_lens_r");
  const modeBtns = root.querySelectorAll("button[data-mode]");

  let split = 50;
  let dragging = false;
  let loupeLocked = false;

  function applySplit(val) {{
    split = Math.max(0, Math.min(100, val));
    curtain.style.setProperty("--split", split + "%");
    handle.setAttribute("aria-valuenow", String(Math.round(split)));
    pctEl.textContent = Math.round(split) + "%";
  }}

  function setMode(mode) {{
    modeBtns.forEach(btn => btn.setAttribute("aria-pressed", String(btn.dataset.mode === mode)));
    curtain.classList.toggle("hidden", mode !== "curtain");
    side.classList.toggle("hidden", mode !== "side");
    loupe.classList.toggle("hidden", mode !== "loupe");
    if (mode === "curtain") {{
      hintEl.textContent = "Seret tirai atau pakai panah kiri/kanan";
      pctEl.textContent = Math.round(split) + "%";
    }} else if (mode === "side") {{
      hintEl.textContent = "Tampilan penuh berdampingan";
      pctEl.textContent = "1:1";
    }} else {{
      hintEl.textContent = loupeLocked ? "Fokus terkunci (klik peta lepas)" : "Arahkan kursor atau klik peta";
      pctEl.textContent = "3x";
    }}
  }}

  modeBtns.forEach(btn => btn.addEventListener("click", () => setMode(btn.dataset.mode)));

  function updateFromPointer(clientX) {{
    const rect = curtain.getBoundingClientRect();
    if (rect.width <= 0) return;
    applySplit(((clientX - rect.left) / rect.width) * 100);
  }}

  curtain.addEventListener("pointerdown", e => {{
    dragging = true;
    curtain.setPointerCapture(e.pointerId);
    updateFromPointer(e.clientX);
  }});
  curtain.addEventListener("pointermove", e => {{
    if (dragging) updateFromPointer(e.clientX);
  }});
  curtain.addEventListener("pointerup", () => {{ dragging = false; }});
  curtain.addEventListener("pointercancel", () => {{ dragging = false; }});

  handle.addEventListener("keydown", e => {{
    const step = e.shiftKey ? 10 : 2;
    if (e.key === "ArrowLeft") {{ e.preventDefault(); applySplit(split - step); }}
    else if (e.key === "ArrowRight") {{ e.preventDefault(); applySplit(split + step); }}
    else if (e.key === "Home") {{ e.preventDefault(); applySplit(0); }}
    else if (e.key === "End") {{ e.preventDefault(); applySplit(100); }}
  }});

  function moveLoupe(clientX, clientY) {{
    const rect = mapEl.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const xPct = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100));
    const yPct = Math.max(0, Math.min(100, ((clientY - rect.top) / rect.height) * 100));
    reticle.style.left = xPct + "%";
    reticle.style.top = yPct + "%";
    const pos = xPct + "% " + yPct + "%";
    lensL.style.backgroundPosition = pos;
    lensR.style.backgroundPosition = pos;
  }}

  mapEl.addEventListener("pointermove", e => {{
    if (!loupeLocked) moveLoupe(e.clientX, e.clientY);
  }});
  mapEl.addEventListener("click", e => {{
    loupeLocked = !loupeLocked;
    moveLoupe(e.clientX, e.clientY);
    hintEl.textContent = loupeLocked ? "Fokus terkunci (klik peta lepas)" : "Arahkan kursor atau klik peta";
  }});

  resetBtn.addEventListener("click", () => {{
    applySplit(50);
    loupeLocked = false;
    reticle.style.left = "50%";
    reticle.style.top = "50%";
    lensL.style.backgroundPosition = "50% 50%";
    lensR.style.backgroundPosition = "50% 50%";
  }});
}})();
</script>
</body>
</html>"""
