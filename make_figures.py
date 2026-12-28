"""Render the README plots and recorded example using only the Python standard library."""

import csv
import struct
from pathlib import Path
from statistics import mean
from xml.sax.saxutils import escape
from zipfile import ZipFile

from public_artifacts import BUNDLE, check_hashes, csv_rows

OUT = Path(__file__).resolve().parent / "figures"
INK, BLUE, TEAL, OCHRE = "#20374c", "#2166a5", "#007768", "#b55019"
NAMES = {"frozen": "Frozen predictor", "memory": "Context memory", "uniform": "Uniform",
         "balanced": "Balanced", "anchor": "Uniform + anchor", "combined": "Balanced + anchor",
         "static": "Static A control", "exact": "Exact planner"}


def label(x, y, value, size=16, align="start", color=INK, weight=400):
    return (f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{align}" '
            f'font-weight="{weight}" fill="{color}">{escape(str(value))}</text>')


def svg(name, title, items):
    body = "\n".join(items)
    (OUT / f"{name}.svg").write_bytes(
        (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 434" '
         f'width="820" height="434" font-family="Arial, sans-serif"><title>{title}</title>'
         f'<rect width="100%" height="100%" fill="white"/>'
         f'{label(24, 34, title, 22, weight=700)}\n{body}\n</svg>\n').encode())


def navigation():
    rows = csv_rows("sessions.csv")
    items = [label(24, 60, "Completed episodes · equal weight per session", 15)]
    for tick in range(80, 101, 5):
        x = 208 + (tick - 80) * 24
        items += [f'<path d="M{x} 79V373" stroke="#d4dee6"/>',
                  label(x, 395, tick, 15, "middle")]
    for i, (method, name) in enumerate(NAMES.items()):
        group = [r for r in rows if r["method"] == method]
        pct = 100 * mean(int(r["goals"]) / int(r["completed"]) for r in group)
        y = 99 + 36 * i
        color = BLUE if method in ("uniform", "balanced") else TEAL if method in ("anchor", "combined") else INK
        items += [label(24, y + 5, name),
                  f'<path d="M208 {y}H688" stroke="#e8eef2"/>',
                  f'<circle cx="{208 + (pct-80)*24:.3f}" cy="{y}" r="6" fill="{color}"/>',
                  label(793, y + 5, f"{pct:.2f}%", 16, "end", color, 700)]
    items.append(label(448, 423, "Mean live success (%)", 16, "middle"))
    svg("navigation", "Navigation during continuous operation", items)


def retention():
    rows = [r for r in csv_rows("retention.csv") if r["dataset"] == "validation"]
    items = [label(24, 60, "Earlier validation maps · mean next-position accuracy (%)", 15)]
    for tick in range(88, 99, 2):
        y = 355 - (tick - 88) * 27
        items += [label(52, y + 5, tick, 15, "end"), f'<path d="M65 {y}H591" stroke="#d4dee6"/>']
    for i in range(5):
        x = 70 + 129 * i
        items += [label(x, 380, i * 100, 15, "middle"), f'<path d="M{x} 85V355" stroke="#e8eef2"/>']
    for method, color, dash, end in [("uniform", BLUE, "", 293), ("anchor", TEAL, "", 151),
                                      ("static", INK, "2 4", 260), ("balanced", BLUE, "7 5", 326),
                                      ("combined", TEAL, "7 5", 118)]:
        points = []
        for i in range(5):
            sample = [float(r["accuracy"]) for r in rows
                      if r["method"] == method and int(r["budget"]) == i * 100]
            assert len(sample) == 108
            pct = mean(sample) * 100
            points.append((70 + 129 * i, 355 - (pct - 88) * 27))
        path = " ".join(f"{x},{y:.3f}" for x, y in points)
        style = f'stroke-dasharray="{dash}"' if dash else ""
        items.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2.7" {style}/>')
        for x, y in points:
            if dash == "7 5":
                items.append(f'<rect x="{x-5}" y="{y-5:.3f}" width="10" height="10" fill="none" stroke="{color}" stroke-width="2"/>')
            else:
                items.append(f'<circle cx="{x}" cy="{y:.3f}" r="3" fill="{color}"/>')
        items += [f'<path d="M591 {points[-1][1]:.3f}L616 {end}" stroke="{color}" fill="none" {style}/>',
                  label(623, end + 5, NAMES[method], 16, color=color)]
    items.append(label(328, 416, "Completed interactions", 16, "middle"))
    svg("retention", "Retention of pretrained dynamics", items)


# Small raster glyphs for portable GIF labels. Each integer is one five-bit row.
FONT = {
    "A":[14,17,17,31,17,17,17], "B":[30,17,17,30,17,17,30], "C":[15,16,16,16,16,16,15],
    "D":[30,17,17,17,17,17,30], "E":[31,16,16,30,16,16,31], "F":[31,16,16,30,16,16,16],
    "G":[15,16,16,23,17,17,15], "H":[17,17,17,31,17,17,17], "I":[31,4,4,4,4,4,31],
    "K":[17,18,20,24,20,18,17], "L":[16,16,16,16,16,16,31], "M":[17,27,21,21,17,17,17],
    "N":[17,25,25,21,19,19,17], "O":[14,17,17,17,17,17,14], "P":[30,17,17,30,16,16,16],
    "R":[30,17,17,30,20,18,17], "S":[15,16,16,14,1,1,30], "T":[31,4,4,4,4,4,4],
    "U":[17,17,17,17,17,17,14], "W":[17,17,17,21,21,21,10], "Y":[17,17,10,4,4,4,4],
    "Z":[31,1,2,4,8,16,31], " ":[0]*7, "0":[14,17,19,21,25,17,14],
    "1":[4,12,4,4,4,4,14], "2":[14,17,1,2,4,8,31], "3":[30,1,1,14,1,1,30],
    "4":[2,6,10,18,31,2,2], "5":[31,16,16,30,1,1,30], "8":[14,17,17,14,17,17,14],
    "9":[14,17,17,15,1,1,14],
}


def gif_data(pixels):
    """GIF LZW with a 128-colour palette. Clear before codes need nine bits."""
    table = {}
    codes = bytearray([128])
    prefix = pixels[0]
    for value in pixels[1:]:
        pair = prefix, value
        if pair in table:
            prefix = table[pair]
            continue
        codes.append(prefix)
        if len(table) == 124:
            codes.append(128)
            table.clear()
        else:
            table[pair] = len(table) + 130
        prefix = value
    codes.extend((prefix, 129))
    result = bytearray([7])
    for offset in range(0, len(codes), 255):
        block = codes[offset:offset+255]
        result.append(len(block))
        result.extend(block)
    return result + bytes(1)


def animation():
    with ZipFile(BUNDLE / "replay.zip") as archive:
        text = archive.read("results/continual_world/2/interactions.csv").decode()
    rows = {(r["method"], int(r["t"])): r for r in csv.DictReader(text.splitlines()) if r["pair"] == "1"}
    from ast import literal_eval
    blocks = {r["map"]: literal_eval(r["blocks"]) for r in csv_rows("maps.csv")
              if r["pair"] == "1" and r["goal"] == "(4, 4)"}
    width, height = 520, 314
    size = struct.pack("<HH", width, height)
    palette = ["#ffffff", INK, "#e9eff3", BLUE, TEAL, OCHRE]
    colors = bytes.fromhex("".join(c[1:] for c in palette)).ljust(384, b"\0")
    gif = bytearray(b"GIF89a" + size + bytes([0xF6, 0, 0]) + colors)
    gif.extend(b"\x21\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00")

    def rect(x, y, w, h, color):
        for j in range(y, y+h):
            start = j*width + x
            pixels[start:start+w] = bytes([color])*w

    def caption(center, top, word, color=1):
        for i, ch in enumerate(word):
            for j, row in enumerate(FONT[ch]):
                for k in range(5):
                    if row & (16 >> k):
                        rect(center - len(word)*6 + i*12 + k*2, top + j*2, 2, 2, color)

    for t in range(97, 105):
        pixels = bytearray(width * height)
        caption(260, 12, f"STEP {t+1}    MAP {rows['frozen', t]['active']}")
        for center, method in [(130, "frozen"), (390, "memory")]:
            r = rows[method, t]
            caption(center, 43, method.upper())
            pos = literal_eval(r["actual"])
            blocked = r["blocked"] == "True"
            for i in range(25):
                cell = divmod(i, 5)
                x, y = center-80+cell[1]*40, 86+cell[0]*40
                rect(x-18, y-18, 36, 36, 1 if cell in blocks[r["active"]] else 2)
                if cell == (4, 4):
                    rect(x-13, y-13, 26, 26, 4)
                    rect(x-9, y-9, 18, 18, 0)
                if pos == cell:
                    for dy in range(-9, 10):
                        dx = int((90-dy*dy)**.5)
                        rect(x-dx, y+dy, 2*dx+1, 1, 5 if blocked else 3)
            suffix = " BLOCKED" if blocked else " GOAL" if r["terminated"] == "True" else ""
            caption(center, 280, r["action"] + suffix, 5 if blocked else 1)
        gif.extend(b"\x21\xf9\x04\x04" + struct.pack("<H", 145 if t in (100, 104) else 65)
                   + bytes(2) + b"\x2c" + bytes(4) + size + bytes(1) + gif_data(pixels))
    (OUT / "execution.gif").write_bytes(gif + b";")


if __name__ == "__main__":
    check_hashes()
    OUT.mkdir(exist_ok=True)
    navigation()
    retention()
    animation()
