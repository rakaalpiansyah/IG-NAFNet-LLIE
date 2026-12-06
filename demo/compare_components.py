from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def _load_ui_font(size: int = 16) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in (
        Path("C:/Windows/Fonts/seguisb.ttf"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ):
        if candidate.is_file():
            try:
                return ImageFont.truetype(str(candidate), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def build_before_after_blend(
    before_img: Image.Image,
    after_img: Image.Image,
    split_ratio: float = 0.5,
) -> Image.Image:
    """Blends before (left) and after (right) images with a vertical 2px white divider."""
    before = before_img.convert("RGB")
    after = after_img.convert("RGB")
    if after.size != before.size:
        after = after.resize(before.size, Image.Resampling.LANCZOS)

    w, h = before.size
    ratio = max(0.0, min(1.0, float(split_ratio)))
    split_x = int(round(w * ratio))

    canvas = Image.new("RGB", (w, h))
    if split_x > 0:
        canvas.paste(before.crop((0, 0, split_x, h)), (0, 0))
    if split_x < w:
        canvas.paste(after.crop((split_x, 0, w, h)), (split_x, 0))

    if 1 <= split_x <= w - 1:
        draw = ImageDraw.Draw(canvas)
        draw.line([(split_x, 0), (split_x, h - 1)], fill=(255, 255, 255), width=2)
    return canvas


def make_zoom_crop(
    low_img: Image.Image,
    restored_img: Image.Image,
    center_x: float = 0.5,
    center_y: float = 0.5,
    crop_ratio: float = 0.25,
    scale: int = 3,
) -> tuple[Image.Image, Image.Image]:
    """Returns matched nearest-neighbor upscaled patches so sensor noise remains unsmoothed."""
    low = low_img.convert("RGB")
    res = restored_img.convert("RGB")
    if res.size != low.size:
        res = res.resize(low.size, Image.Resampling.LANCZOS)

    w, h = low.size
    ratio = max(0.08, min(0.9, float(crop_ratio)))
    cw = max(8, int(round(w * ratio)))
    ch = max(8, int(round(h * ratio)))

    cx = int(round(max(0.0, min(1.0, float(center_x))) * w))
    cy = int(round(max(0.0, min(1.0, float(center_y))) * h))

    x0 = max(0, min(w - cw, cx - cw // 2))
    y0 = max(0, min(h - ch, cy - ch // 2))
    box = (x0, y0, x0 + cw, y0 + ch)

    scale_factor = max(1, int(scale))
    out_size = (cw * scale_factor, ch * scale_factor)
    # NEAREST keeps raw noise blotches and pixel edges unblurred at 3x inspection.
    low_crop = low.crop(box).resize(out_size, Image.Resampling.NEAREST)
    res_crop = res.crop(box).resize(out_size, Image.Resampling.NEAREST)
    return low_crop, res_crop


def build_multi_model_strip(
    labeled_images: list[tuple[str, Image.Image]],
    max_cols: int = 3,
) -> Image.Image:
    """Renders labeled model outputs in a #000000 comparison grid."""
    if not labeled_images:
        raise ValueError("labeled_images tidak boleh kosong.")

    cols = max(1, min(int(max_cols), len(labeled_images)))
    rows = int(math.ceil(len(labeled_images) / float(cols)))

    tile_w = 360
    tile_h = 240
    header_h = 34
    pad = 14
    cell_w = tile_w
    cell_h = tile_h + header_h

    canvas_w = cols * cell_w + (cols + 1) * pad
    canvas_h = rows * cell_h + (rows + 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    font = _load_ui_font(size=15)

    for idx, (label, img) in enumerate(labeled_images):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (cell_w + pad)
        y0 = pad + r * (cell_h + pad)

        is_e5 = "e5" in label.lower()
        text_color = (253, 230, 138) if is_e5 else (255, 255, 255)
        border_color = (253, 230, 138) if is_e5 else (113, 113, 122)

        draw.text((x0 + 4, y0 + 8), str(label), fill=text_color, font=font)
        tile = img.convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        canvas.paste(tile, (x0, y0 + header_h))
        draw.rectangle(
            [(x0, y0 + header_h), (x0 + tile_w - 1, y0 + header_h + tile_h - 1)],
            outline=border_color,
            width=2 if is_e5 else 1,
        )

    return canvas
