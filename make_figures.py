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


# Original single-stroke lettering. Each pair is an x,y point in a 6 by 9
# design grid. Slashes lift the pen. Coverage is computed at output resolution.
STROKES = {
    "A":"09 30 69/16 56", "B":"09 00 40 51 62 53 44 04/44 55 66 67 58 49 09",
    "C":"61 40 20 11 02 07 18 29 49 68", "D":"09 00 30 51 62 67 58 39 09",
    "E":"60 00 09 69/04 54", "F":"60 00 09/04 54",
    "G":"61 40 20 11 02 07 18 29 49 68 65 35", "H":"00 09/60 69/04 64",
    "I":"10 50/30 39/19 59", "K":"00 09/60 05/24 69",
    "L":"00 09 69", "M":"09 00 35 60 69", "N":"09 00 69 60",
    "O":"20 40 51 62 67 58 49 29 18 07 02 11 20",
    "P":"09 00 40 51 62 63 54 45 05", "R":"09 00 40 51 62 63 54 45 05/35 69",
    "T":"00 60/30 39", "W":"00 19 34 59 60", "X":"00 69/60 09", "Y":"00 35 60/35 39",
    "Z":"00 60 09 69", " ":"", "1":"12 30 39/19 59",
    "2":"01 20 40 51 62 63 54 09 69", "3":"00 60 34 54 65 67 58 49 29 08",
    "4":"49 40 06 66", "5":"60 00 04 44 55 66 67 58 49 29 08",
    "8":"24 13 02 11 20 40 51 62 53 44 24 15 06 07 18 29 49 58 67 66 55 44",
    "9":"08 29 49 58 67 62 51 40 20 11 02 03 14 25 45 64",
}
STROKES["0"] = STROKES["O"]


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
    width, height = 720, 438
    size = struct.pack("<HH", width, height)
    palette = ["#ffffff", "#fafafa", "#777777", "#555555", "#c42b2b", "#4baf53", "#b83b00"]
    # Sixteen coverage levels per foreground/background combination.
    for fg, bg in [("#202124", "#ffffff"), ("#ffffff", "#4baf53"),
                   ("#b83b00", "#ffffff"), ("#b83b00", "#fafafa")]:
        for n in range(1, 17):
            rgb = zip(bytes.fromhex(fg[1:]), bytes.fromhex(bg[1:]))
            palette.append("#" + bytes((a*n + b*(16-n) + 8)//16 for a, b in rgb).hex())
    colors = bytes.fromhex("".join(c[1:] for c in palette)).ljust(384, b"\0")
    gif = bytearray(b"GIF89a" + size + bytes([0xF6, 0, 0]) + colors)
    gif.extend(b"\x21\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00")

    def rect(x, y, w, h, color):
        for j in range(y, y+h):
            start = j*width + x
            pixels[start:start+w] = bytes([color])*w

    def stroke(x, y, u, v, radius, base):
        # Distance to the nearest point on a segment, with round joins.
        dx, dy = u-x, v-y
        pad = int(radius)+2
        for j in range(int(min(y,v))-pad, int(max(y,v))+pad+1):
            for i in range(int(min(x,u))-pad, int(max(x,u))+pad+1):
                t = max(0, min(1, ((i-x)*dx + (j-y)*dy)/(dx*dx + dy*dy)))
                distance = ((i-x-t*dx)**2 + (j-y-t*dy)**2)**0.5
                coverage = min(16, round(16*(radius+0.5-distance)))
                if coverage > 0:
                    k = j*width+i
                    pixels[k] = max(pixels[k], base+coverage)

    def caption(center, top, word, scale=1.6, base=6):
        left = center - ((len(word)-1)*10+6)*scale/2
        for i, ch in enumerate(word):
            for part in STROKES[ch].split("/"):
                pts = [(left+(10*i+int(a))*scale, top+int(b)*scale)
                       for a, b in part.split()]
                for first, second in zip(pts, pts[1:]):
                    stroke(*first, *second, scale*0.62, base)

    def triangle(x, y, action, radius):
        dx, dy = {"RIGHT": (1, 0), "LEFT": (-1, 0), "UP": (0, -1), "DOWN": (0, 1)}[action]
        for along in range(-radius+2, radius+1):
            span = (radius-along+1)//2
            for across in range(-span, span+1):
                pixels[(y+dy*along+dx*across)*width+x+dx*along-dy*across] = 4

    for t in range(97, 105):
        pixels = bytearray(width * height)
        active = rows["frozen", t]["active"]
        assert active == rows["memory", t]["active"]
        caption(360, 14, f"INTERACTION {t+1}   MAP {active}", 2)
        for center, method in [(180, "frozen"), (540, "memory")]:
            r = rows[method, t]
            caption(center, 54, NAMES[method].upper(), 1.8)
            pos = literal_eval(r["actual"])
            blocked = r["blocked"] == "True"
            left, top = center-150, 106
            rect(left, top, 301, 301, 3)
            for i in range(5):
                caption(left+30+i*60, 82, str(i))
                caption(left-15, top+23+i*60, str(i))
            for i in range(25):
                cell = divmod(i, 5)
                x, y = left+30+cell[1]*60, top+30+cell[0]*60
                goal = cell == (4, 4)
                rect(x-29, y-29, 59, 59, 5 if goal else 2 if cell in blocks[active] else 1)
                if goal:
                    caption(x, y-10, "G", 2.2, 22)
                if pos == cell:
                    offset = 17 if goal else 0
                    triangle(x-offset, y+offset, r["action"], 10 if goal else 14)
                    if blocked:
                        stroke(x-24, y-24, x-12, y-12, 2, 54)
                        stroke(x-24, y-12, x-12, y-24, 2, 54)
            suffix = "  BLOCKED" if blocked else "  GOAL" if r["terminated"] == "True" else ""
            caption(center, 416, r["action"] + suffix, base=38 if blocked else 6)
        gif.extend(b"\x21\xf9\x04\x04" + struct.pack("<H", 145 if t in (100, 104) else 65)
                   + bytes(2) + b"\x2c" + bytes(4) + size + bytes(1) + gif_data(pixels))
    (OUT / "execution.gif").write_bytes(gif + b";")


if __name__ == "__main__":
    check_hashes()
    OUT.mkdir(exist_ok=True)
    navigation()
    retention()
    animation()
