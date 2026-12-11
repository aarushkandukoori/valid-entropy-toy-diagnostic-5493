"""Tiny black and white plotting to PNG using only the standard library.

Just enough for the demo figure: solid, dashed and dotted lines, gray
bands, markers, linear or log axes with ticks, legends, and a 5x7 bitmap
font (text is drawn in upper case).
"""

import math
import struct
import zlib

_GLYPHS = {
    "A": ".###. #...# #...# ##### #...# #...# #...#",
    "B": "####. #...# #...# ####. #...# #...# ####.",
    "C": ".###. #...# #.... #.... #.... #...# .###.",
    "D": "####. #...# #...# #...# #...# #...# ####.",
    "E": "##### #.... #.... ####. #.... #.... #####",
    "F": "##### #.... #.... ####. #.... #.... #....",
    "G": ".###. #...# #.... #.### #...# #...# .####",
    "H": "#...# #...# #...# ##### #...# #...# #...#",
    "I": ".###. ..#.. ..#.. ..#.. ..#.. ..#.. .###.",
    "J": "..### ...#. ...#. ...#. ...#. #..#. .##..",
    "K": "#...# #..#. #.#.. ##... #.#.. #..#. #...#",
    "L": "#.... #.... #.... #.... #.... #.... #####",
    "M": "#...# ##.## #.#.# #.#.# #...# #...# #...#",
    "N": "#...# #...# ##..# #.#.# #..## #...# #...#",
    "O": ".###. #...# #...# #...# #...# #...# .###.",
    "P": "####. #...# #...# ####. #.... #.... #....",
    "Q": ".###. #...# #...# #...# #.#.# #..#. .##.#",
    "R": "####. #...# #...# ####. #.#.. #..#. #...#",
    "S": ".#### #.... #.... .###. ....# ....# ####.",
    "T": "##### ..#.. ..#.. ..#.. ..#.. ..#.. ..#..",
    "U": "#...# #...# #...# #...# #...# #...# .###.",
    "V": "#...# #...# #...# #...# #...# .#.#. ..#..",
    "W": "#...# #...# #...# #.#.# #.#.# #.#.# .#.#.",
    "X": "#...# #...# .#.#. ..#.. .#.#. #...# #...#",
    "Y": "#...# #...# .#.#. ..#.. ..#.. ..#.. ..#..",
    "Z": "##### ....# ...#. ..#.. .#... #.... #####",
    "0": ".###. #...# #..## #.#.# ##..# #...# .###.",
    "1": "..#.. .##.. ..#.. ..#.. ..#.. ..#.. .###.",
    "2": ".###. #...# ....# ...#. ..#.. .#... #####",
    "3": "##### ...#. ..#.. ...#. ....# #...# .###.",
    "4": "...#. ..##. .#.#. #..#. ##### ...#. ...#.",
    "5": "##### #.... ####. ....# ....# #...# .###.",
    "6": "..##. .#... #.... ####. #...# #...# .###.",
    "7": "##### ....# ...#. ..#.. .#... .#... .#...",
    "8": ".###. #...# #...# .###. #...# #...# .###.",
    "9": ".###. #...# #...# .#### ....# ...#. .##..",
    "(": "...#. ..#.. .#... .#... .#... ..#.. ...#.",
    ")": ".#... ..#.. ...#. ...#. ...#. ..#.. .#...",
    ".": "..... ..... ..... ..... ..... .##.. .##..",
    ",": "..... ..... ..... ..... .##.. ..#.. .#...",
    "-": "..... ..... ..... ##### ..... ..... .....",
    "=": "..... ..... ##### ..... ##### ..... .....",
    "/": "..... ....# ...#. ..#.. .#... #.... .....",
    ":": "..... .##.. .##.. ..... .##.. .##.. .....",
    "+": "..... ..#.. ..#.. ##### ..#.. ..#.. .....",
}
FONT = {ch: rows.split() for ch, rows in _GLYPHS.items()}
GLYPH_W, GLYPH_H, ADVANCE = 5, 7, 6

SOLID = None
DASHED = (6.0, 4.0)
DOTTED = (1.0, 3.0)
BAND_GRAY = 200


def _round(t):
    return int(math.floor(t + 0.5))


def text_width(s):
    return max(0, len(str(s)) * ADVANCE - 1)


class Canvas:
    """8-bit grayscale pixel buffer. Drawing keeps the darker value."""

    def __init__(self, width, height):
        self.w = width
        self.h = height
        self.px = bytearray(b"\xff" * (width * height))
        self.clip = None  # (x0, y0, x1, y1) inclusive, or None

    def dot(self, x, y, v=0, overwrite=False):
        if self.clip is not None:
            x0, y0, x1, y1 = self.clip
            if x < x0 or x > x1 or y < y0 or y > y1:
                return
        if 0 <= x < self.w and 0 <= y < self.h:
            i = y * self.w + x
            if overwrite or v < self.px[i]:
                self.px[i] = v

    def stamp(self, x, y, v=0, width=1):
        lo = -(width // 2)
        for dy in range(lo, lo + width):
            for dx in range(lo, lo + width):
                self.dot(x + dx, y + dy, v)

    def polyline(self, pts, v=0, width=1, dash=SOLID):
        """Line through pixel points. dash = (on, off) in pixels, or None."""
        phase = 0.0
        for (xa, ya), (xb, yb) in zip(pts[:-1], pts[1:]):
            seg = math.hypot(xb - xa, yb - ya)
            n = max(1, int(math.ceil(seg * 2)))
            for k in range(n + 1):
                f = k / n
                s = phase + f * seg
                if dash is None or (s % (dash[0] + dash[1])) < dash[0]:
                    self.stamp(_round(xa + f * (xb - xa)), _round(ya + f * (yb - ya)), v, width)
            phase += seg

    def fill_rect(self, x0, y0, x1, y1, v=0, overwrite=False):
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                self.dot(x, y, v, overwrite)

    def rect(self, x0, y0, x1, y1, v=0):
        for x in range(x0, x1 + 1):
            self.dot(x, y0, v)
            self.dot(x, y1, v)
        for y in range(y0, y1 + 1):
            self.dot(x0, y, v)
            self.dot(x1, y, v)

    def band(self, pts, v=BAND_GRAY):
        """Fill between two curves. pts = [(x, y_a, y_b)] in pixels, x increasing."""
        for (xa, la, ha), (xb, lb, hb) in zip(pts[:-1], pts[1:]):
            for x in range(math.ceil(xa), math.floor(xb) + 1):
                f = 0.0 if xb == xa else (x - xa) / (xb - xa)
                ya = la + f * (lb - la)
                yb = ha + f * (hb - ha)
                for y in range(_round(min(ya, yb)), _round(max(ya, yb)) + 1):
                    self.dot(x, y, v)

    def marker(self, x, y, kind, v=0, r=3):
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if kind == "s" or dx * dx + dy * dy <= r * r + 1:
                    self.dot(x + dx, y + dy, v)

    def text(self, x, y, s, v=0, align="left", vertical=False):
        """Horizontal: (x, y) is the top edge at the aligned point.
        Vertical: rotated 90 degrees counterclockwise, (x, y) is the center."""
        s = str(s).upper()
        w = text_width(s)
        if not vertical:
            if align == "center":
                x -= w / 2
            elif align == "right":
                x -= w
            x0, y0 = _round(x), _round(y)
            for i, ch in enumerate(s):
                rows = FONT.get(ch)
                if rows is None:
                    continue
                for gy, row in enumerate(rows):
                    for gx, cell in enumerate(row):
                        if cell == "#":
                            self.dot(x0 + i * ADVANCE + gx, y0 + gy, v)
        else:
            left = _round(x - GLYPH_H / 2)
            bottom = _round(y + w / 2)
            for i, ch in enumerate(s):
                rows = FONT.get(ch)
                if rows is None:
                    continue
                for gy, row in enumerate(rows):
                    for gx, cell in enumerate(row):
                        if cell == "#":
                            self.dot(left + gy, bottom - i * ADVANCE - gx, v)

    def save_png(self, path):
        w = self.w
        raw = bytearray()
        for y in range(self.h):
            raw.append(0)  # filter type: none
            raw.extend(self.px[y * w:(y + 1) * w])

        def chunk(tag, data):
            crc = zlib.crc32(tag + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

        png = (b"\x89PNG\r\n\x1a\n"
               + chunk(b"IHDR", struct.pack(">IIBBBBB", self.w, self.h, 8, 0, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
               + chunk(b"IEND", b""))
        with open(path, "wb") as f:
            f.write(png)


def _tr(v, log):
    return math.log10(max(v, 1e-300)) if log else v


def log_ticks(lo, hi):
    """Decade ticks between log10 limits lo and hi, at most about 7 of them."""
    a, b = math.ceil(lo - 1e-9), math.floor(hi + 1e-9)
    step = max(1, math.ceil((b - a + 1) / 7))
    ticks = []
    for e in range(a, b + 1):
        if e % step == 0:
            label = f"{10.0 ** e:g}" if -3 <= e <= 3 else f"1E{e}"
            ticks.append((10.0 ** e, label))
    return ticks


def lin_ticks(lo, hi, n=6):
    raw = (hi - lo) / n
    mag = 10.0 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw)
    decimals = max(0, -int(math.floor(math.log10(step))))
    ticks = []
    k = math.ceil(lo / step - 1e-9)
    while k * step <= hi + 1e-9 * step:
        v = k * step
        ticks.append((v, f"{v:.{decimals}f}"))
        k += 1
    return ticks


class Axes:
    """One plot panel. box = (left, top, right, bottom) in pixels."""

    def __init__(self, canvas, box, xlim, ylim, xlog=False, ylog=False):
        self.c = canvas
        self.box = box
        self.xlim, self.ylim = xlim, ylim
        self.xlog, self.ylog = xlog, ylog
        self.x0, self.x1 = _tr(xlim[0], xlog), _tr(xlim[1], xlog)
        self.y0, self.y1 = _tr(ylim[0], ylog), _tr(ylim[1], ylog)

    def _frac(self, x, y):
        fx = (_tr(x, self.xlog) - self.x0) / (self.x1 - self.x0)
        fy = (_tr(y, self.ylog) - self.y0) / (self.y1 - self.y0)
        return fx, fy

    def to_px(self, x, y):
        left, top, right, bottom = self.box
        fx, fy = self._frac(x, y)
        fx = min(max(fx, -1.0), 2.0)
        fy = min(max(fy, -1.0), 2.0)
        return left + fx * (right - left), bottom - fy * (bottom - top)

    def band(self, xs, lo, hi, v=BAND_GRAY):
        pts = []
        for x, a, b in zip(xs, lo, hi):
            px, pa = self.to_px(x, a)
            _, pb = self.to_px(x, b)
            pts.append((px, pa, pb))
        self.c.clip = self.box
        self.c.band(pts, v)
        self.c.clip = None

    def plot(self, xs, ys, dash=SOLID, width=1, marker=None):
        pts = [self.to_px(x, y) for x, y in zip(xs, ys)]
        self.c.clip = self.box
        self.c.polyline(pts, 0, width, dash)
        if marker:
            for px, py in pts:
                self.c.marker(_round(px), _round(py), marker)
        self.c.clip = None

    def hline(self, y, dash=DOTTED):
        self.plot(list(self.xlim), [y, y], dash)

    def vline(self, x, dash=DOTTED):
        self.plot([x, x], list(self.ylim), dash)

    def decorate(self, title, xlabel, ylabel, xticks=None, yticks=None):
        c = self.c
        left, top, right, bottom = self.box
        c.rect(left, top, right, bottom, 0)
        if xticks is None:
            xticks = (log_ticks(self.x0, self.x1) if self.xlog
                      else lin_ticks(*self.xlim))
        if yticks is None:
            yticks = (log_ticks(self.y0, self.y1) if self.ylog
                      else lin_ticks(*self.ylim))
        for v, lab in xticks:
            fx, _ = self._frac(v, self.ylim[0])
            if not -1e-6 <= fx <= 1 + 1e-6:
                continue
            px = _round(left + fx * (right - left))
            for d in range(1, 5):
                c.dot(px, bottom + d)
            c.text(px, bottom + 7, lab, align="center")
        for v, lab in yticks:
            _, fy = self._frac(self.xlim[0], v)
            if not -1e-6 <= fy <= 1 + 1e-6:
                continue
            py = _round(bottom - fy * (bottom - top))
            for d in range(1, 5):
                c.dot(left - d, py)
            c.text(left - 7, py - 3, lab, align="right")
        c.text((left + right) / 2, top - 13, title, align="center")
        c.text((left + right) / 2, bottom + 21, xlabel, align="center")
        c.text(left - 56, (top + bottom) / 2, ylabel, vertical=True)

    def legend(self, entries, corner="ur"):
        """entries: list of (label, style); style keys: dash, width, marker, band."""
        c = self.c
        left, top, right, bottom = self.box
        row_h = 11
        bw = 8 + 24 + 6 + max(text_width(lab) for lab, _ in entries) + 6
        bh = 6 + row_h * len(entries)
        x0 = left + 6 if corner[1] == "l" else right - 6 - bw
        y0 = top + 6 if corner[0] == "u" else bottom - 6 - bh
        c.fill_rect(x0, y0, x0 + bw, y0 + bh, 255, overwrite=True)
        c.rect(x0, y0, x0 + bw, y0 + bh, 0)
        for k, (lab, st) in enumerate(entries):
            cy = y0 + 6 + k * row_h + 3
            sx0, sx1 = x0 + 8, x0 + 8 + 24
            if st.get("band"):
                c.fill_rect(sx0, cy - 3, sx1, cy + 3, BAND_GRAY)
            c.polyline([(sx0, cy), (sx1, cy)], 0, st.get("width", 1), st.get("dash"))
            if st.get("marker"):
                c.marker((sx0 + sx1) // 2, cy, st["marker"])
            c.text(sx1 + 6, cy - 3, lab)
