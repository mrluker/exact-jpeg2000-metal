"""Horizontal bar charts to the project's chart rules, drawn with Pillow (no plotting library needed).

Rules: a linear value axis from zero, with its unit; every bar named, the name white bold inside the bar (dark, after
the bar, when it does not fit); the value after the bar, about 1.35 times larger and bold; a yellow badge
("↓ Lower is better" / "↑ Higher is better": fill #f6d32d, a 1.5 px #1d1d1b border, #1d1d1b bold text) under the
title; contrast at least 5:1 for white text on every bar colour and 4.5:1 for dark text on white and on the badge
(checked at import); no two texts overlap (checked after drawing; a chart that fails is not written).
Fonts: Arial and Arial Bold from macOS (/System/Library/Fonts/Supplemental). Drawn at twice the size for sharpness.
"""
import hashlib
import math
import os

from PIL import Image, ImageDraw, ImageFont

INK = "#1d1d1b"
BADGE = "#f6d32d"
WHITE = "#ffffff"
GRID = "#d0d0d0"
FONT_DIR = "/System/Library/Fonts/Supplemental"
S = 2                                   # drawing scale

COLORS = {
    "ours": "#1a5fb4",                  # this library, decode() / decode_batch
    "ours_gpu": "#1c4f8f",              # this library, the GPU path forced
    "opj_all": "#3d3846",               # OpenJPEG, every core
    "opj_1": "#6b6965",                 # OpenJPEG, one thread
    "imageio": "#865e3c",               # Apple ImageIO
    "opj_default": "#5e5c64",           # OpenJPEG, Apple clang's default build
}


def _lum(hexc):
    c = [int(hexc[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def contrast(a, b):
    la, lb = sorted([_lum(a), _lum(b)], reverse=True)
    return (la + 0.05) / (lb + 0.05)


for _k, _c in COLORS.items():
    assert contrast(_c, WHITE) >= 5.0, (_k, round(contrast(_c, WHITE), 2))
assert contrast(INK, WHITE) >= 4.5 and contrast(INK, BADGE) >= 4.5


def font(size, bold=False):
    return ImageFont.truetype(os.path.join(FONT_DIR, "Arial Bold.ttf" if bold else "Arial.ttf"), int(size * S))


def nice_step(vmax, ticks=5):
    raw = vmax / ticks
    p = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if m * p >= raw:
            return m * p
    return 10 * p


def fmt(v):
    if v >= 1000:
        return f"{v:,.0f}"
    if v >= 100:
        return f"{v:.0f}"
    if v >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}"


def hbar(path, title, subtitle, better, axis_label, groups, notes=(), value_fmt=fmt, width=1100):
    """groups: [(group title or "", [(series key in COLORS, bar name, value), ...]), ...]. better: "lower" or
    "higher". Writes a PNG; returns {"sha256", "bars": [[group, name, value], ...]}."""
    f_title, f_sub, f_badge = font(17, True), font(11.5), font(11.5, True)
    f_name, f_val, f_group, f_tick, f_note = font(11, True), font(14.8, True), font(12, True), font(10.5), font(10.5)
    W = width * S
    left, right = 24 * S, 140 * S
    bar_h, gap, ggap = 26 * S, 6 * S, 16 * S
    texts = []                                          # (box, what): checked for overlaps

    # heights
    y = 18 * S
    y_title = y
    y += 26 * S
    y_sub = y
    y += (20 * S) * (1 + subtitle.count("\n")) if subtitle else 0
    y_badge = y + 4 * S
    y += 36 * S
    y_plot0 = y
    for g, bars in groups:
        y += (22 * S if g else 0) + len(bars) * (bar_h + gap) + ggap
    y_plot1 = y
    y += 34 * S
    y_axis = y
    y += 30 * S
    y_notes = y
    y += len(notes) * 18 * S + 14 * S
    img = Image.new("RGB", (W, y), WHITE)
    d = ImageDraw.Draw(img)

    def text(xy, s, f, fill=INK, anchor="la"):
        d.text(xy, s, font=f, fill=fill, anchor=anchor)
        texts.append((d.textbbox(xy, s, font=f, anchor=anchor), s))

    text((left, y_title), title, f_title)
    if subtitle:
        for k, line in enumerate(subtitle.split("\n")):
            text((left, y_sub + k * 20 * S), line, f_sub)
    # badge
    label = ("Lower is better" if better == "lower" else "Higher is better")
    tw = d.textlength(label, font=f_badge)
    aw = 12 * S
    bx0, by0 = left, y_badge
    bx1, by1 = bx0 + aw + tw + 26 * S, by0 + 24 * S
    d.rounded_rectangle((bx0, by0, bx1, by1), radius=8 * S, fill=BADGE, outline=INK, width=int(1.5 * S))
    ax, amid = bx0 + 9 * S + aw / 2, (by0 + by1) / 2
    # the arrow: a shaft and a head, drawn (Arial has no arrow glyph)
    up = better == "higher"
    tip, tail = (amid - 7 * S, amid + 7 * S) if up else (amid + 7 * S, amid - 7 * S)
    d.line((ax, tail, ax, tip + (3 * S if up else -3 * S)), fill=INK, width=int(2.2 * S))
    d.polygon([(ax, tip), (ax - 5 * S, tip + (6 * S if up else -6 * S)), (ax + 5 * S, tip + (6 * S if up else -6 * S))],
              fill=INK)
    text((bx0 + 9 * S + aw + 7 * S, amid), label, f_badge, anchor="lm")
    texts.append(((bx0, by0, bx1, by1), "badge"))

    vmax = max(v for _, bars in groups for _, _, v in bars)
    step = nice_step(vmax)
    top = step * (int(vmax / step) + 1)
    x0, x1 = left, W - right
    sx = (x1 - x0) / top
    # grid and ticks
    t = 0.0
    while t <= top + 1e-9:
        x = x0 + t * sx
        d.line((x, y_plot0 - 4 * S, x, y_plot1 - ggap + 4 * S), fill=GRID, width=S)
        text((x, y_plot1 - ggap + 8 * S), value_fmt(t) if t else "0", f_tick, anchor="ma")
        t += step
    text(((x0 + x1) / 2, y_axis), axis_label, f_sub, anchor="ma")
    record = []
    y = y_plot0
    for g, bars in groups:
        if g:
            text((x0, y), g, f_group)
            y += 22 * S
        for key, name, v in bars:
            c = COLORS[key]
            bw = max(v * sx, 1)
            d.rectangle((x0, y, x0 + bw, y + bar_h), fill=c)
            nw = d.textlength(name, font=f_name)
            vs = value_fmt(v)
            if nw + 16 * S <= bw:
                text((x0 + 8 * S, y + bar_h / 2), name, f_name, fill=WHITE, anchor="lm")
                text((x0 + bw + 8 * S, y + bar_h / 2), vs, f_val, anchor="lm")
            else:
                text((x0 + bw + 8 * S, y + bar_h / 2), vs, f_val, anchor="lm")
                vw = d.textlength(vs, font=f_val)
                text((x0 + bw + 16 * S + vw, y + bar_h / 2), name, f_name, anchor="lm")
            record.append([g, name, v])
            y += bar_h + gap
        y += ggap
    for k, n in enumerate(notes):
        text((left, y_notes + k * 18 * S), n, f_note)
    # checks: no overlaps, nothing outside the image
    boxes = [(b, s) for b, s in texts]
    for i in range(len(boxes)):
        (a0, a1, a2, a3), sa = boxes[i]
        assert a0 >= 0 and a1 >= 0 and a2 <= W and a3 <= img.height, f"text outside the chart: {sa!r}"
        for j in range(i + 1, len(boxes)):
            (b0, b1, b2, b3), sb = boxes[j]
            if sa == "badge" and boxes[j][1] == label or sb == "badge" and sa == label:
                continue
            assert a2 <= b0 or b2 <= a0 or a3 <= b1 or b3 <= a1, f"texts overlap: {sa!r} and {sb!r}"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    img.save(path, optimize=True)
    return {"sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(), "bars": record}
