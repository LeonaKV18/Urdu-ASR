"""Draw the paper figures fig_pipeline, fig_methods and fig_error_components.

The two diagrams are written as SVG and printed to PDF with headless Chrome or Edge, which shapes the
Urdu text correctly. The bar chart is drawn with matplotlib from analysis/paper_statistics/main_table.csv.

Usage:  python scripts/paper_figures.py [output_folder]    (default: the folder above the repository)
"""
import base64
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT.parent
WORK = Path(tempfile.mkdtemp(prefix="paper_figures_"))
BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            "/usr/bin/google-chrome", "/usr/bin/chromium"]

INK, TEXT, MUTE, LINE, SOFT = "#111827", "#374151", "#6B7280", "#4B5563", "#F3F4F6"
ORANGE, BLUE, TEAL, PINK, PURPLE = "#F97316", "#2563EB", "#14B8A6", "#DB2777", "#7C3AED"
GOLD, CYAN, RED = "#EAB308", "#0EA5E9", "#DC2626"


# ---------------------------------------------------------------- SVG helpers
class SVG:
    def __init__(self, width, height):
        self.w, self.h, self.items = width, height, []

    def rect(self, x, y, w, h, fill="none", stroke="none", sw=2.0, rx=14):
        self.items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
                          f'stroke="{stroke}" stroke-width="{sw}"/>')

    def diamond(self, cx, cy, hw, hh, fill, stroke, sw=3.0):
        pts = f"{cx - hw},{cy} {cx},{cy - hh} {cx + hw},{cy} {cx},{cy + hh}"
        self.items.append(f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def circle(self, cx, cy, r, fill):
        self.items.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}"/>')

    def text(self, x, y, s, size=22, color=INK, weight="normal", style="normal", anchor="middle"):
        self.items.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
                          f'font-style="{style}" text-anchor="{anchor}" dominant-baseline="central">{s}</text>')

    def urdu(self, x, y, s, size=24, color=INK):
        self.items.append(f'<text x="{x}" y="{y}" class="ur" font-size="{size}" fill="{color}" direction="rtl" '
                          f'text-anchor="middle" dominant-baseline="central">{s}</text>')

    def path(self, pts, color=INK, sw=2.5, arrow=False, dash=None, head=22):
        pts = [tuple(map(float, p)) for p in pts]
        draw = list(pts)
        if arrow:
            (x0, y0), (x1, y1) = pts[-2], pts[-1]
            d = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
            ux, uy = (x1 - x0) / d, (y1 - y0) / d
            bx, by = x1 - ux * head, y1 - uy * head
            half = head * 0.52
            tip = f"{x1},{y1} {bx - uy * half},{by + ux * half} {bx + uy * half},{by - ux * half}"
            draw[-1] = (x1 - ux * head * 0.8, y1 - uy * head * 0.8)
        d_attr = "M " + " L ".join(f"{x},{y}" for x, y in draw)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        self.items.append(f'<path d="{d_attr}" fill="none" stroke="{color}" stroke-width="{sw}"{dash_attr}/>')
        if arrow:
            self.items.append(f'<polygon points="{tip}" fill="{color}"/>')

    def save(self, name):
        fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        faces = ""
        for file, weight, style in [("STIXGeneral.ttf", "normal", "normal"), ("STIXGeneralBol.ttf", "bold", "normal"),
                                    ("STIXGeneralItalic.ttf", "normal", "italic")]:
            data = base64.b64encode((fonts / file).read_bytes()).decode()
            faces += (f"@font-face{{font-family:'Fig';font-weight:{weight};font-style:{style};"
                      f"src:url(data:font/ttf;base64,{data}) format('truetype');}}")
        html = (f"<!doctype html><html><head><meta charset='utf-8'><style>{faces}"
                f"@page{{size:{self.w}px {self.h}px;margin:0}}"
                f"html,body{{margin:0;padding:0;width:{self.w}px;height:{self.h}px;overflow:hidden;background:#fff}}"
                f"svg{{display:block}} text{{font-family:'Fig','Times New Roman',serif}}"
                f"text.ur{{font-family:'Times New Roman',serif}}</style></head><body>"
                f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                f'viewBox="0 0 {self.w} {self.h}">{"".join(self.items)}</svg></body></html>')
        page = WORK / f"{name}.html"
        page.write_text(html, encoding="utf-8")
        browser = next((b for b in BROWSERS if Path(b).exists()), None)
        if browser is None:
            raise SystemExit("Chrome or Edge is needed to print the diagrams to PDF.")
        base = [browser, "--headless=new", "--disable-gpu", f"--user-data-dir={WORK / 'profile'}",
                "--virtual-time-budget=5000"]
        subprocess.run(base + ["--no-pdf-header-footer", f"--print-to-pdf={OUT / (name + '.pdf')}", page.as_uri()],
                       check=True, capture_output=True, timeout=120)
        subprocess.run(base + [f"--window-size={self.w},{self.h}", f"--screenshot={WORK / (name + '.png')}",
                               "--hide-scrollbars", page.as_uri()], check=True, capture_output=True, timeout=120)
        print("saved", OUT / (name + ".pdf"), "| preview", WORK / (name + ".png"))


# ---------------------------------------------------------------- experimental pipeline
def fig_pipeline():
    s = SVG(1600, 622)
    for x, label in [(125, "AUDIO"), (411, "RECOGNIZERS"), (887, "POST-RECOGNITION METHODS"),
                     (1272, "NORMALIZATION"), (1501, "SCORING")]:
        s.text(x, 34, label, 22, MUTE, "bold")

    for y, top, bottom in [(219, "FLEURS", "(Urdu, read speech)"), (338, "UrduSpeech", "(news, podcasts)")]:
        s.rect(26, y, 200, 82, SOFT, TEXT, 2, 18)
        s.text(126, y + 27, top, 23)
        s.text(126, y + 55, bottom, 23)
    s.path([(226, 260), (252, 260), (252, 379), (226, 379)], LINE)
    s.path([(252, 319), (272, 319)], LINE)
    s.path([(272, 176), (272, 462)], LINE)
    for y in (176, 319, 462):
        s.path([(271, y), (307, y)], LINE, arrow=True)

    for y, fill, edge, lines in [(176, "#E7DEFB", PURPLE, ["Whisper-large-v3"]),
                                 (319, "#FCF1CF", GOLD, ["Omnilingual ASR", "LLM 1B v2"]),
                                 (462, "#D5EEFC", CYAN, ["Indic Transcribe", "Core"])]:
        s.rect(308, y - 48, 206, 96, fill, edge, 3.5, 16)
        for i, line in enumerate(lines):
            s.text(411, y + (i - (len(lines) - 1) / 2) * 29, line, 23, INK, "bold")
        s.path([(515, y), (566, y)])

    centres = [129, 256, 383, 509]
    s.path([(565, 128), (565, 510)])
    boxes = [
        ("#FFEEE0", ORANGE, "Single-recognizer correction",
         ["Gemma: zero-shot, five-shot, three-step", "Gemini: zero-shot, five-shot"], "×1"),
        ("#E4ECFD", BLUE, "LLM fusion",
         ["Gemma five-shot · Gemini five-shot", "all three transcripts in one prompt"], "×3"),
        ("#DFF6F1", TEAL, "ROVER-style voting",
         ["word alignment + majority vote", "no language model"], "×3"),
        ("#FCE4EF", PINK, "Disagreement-restricted fusion",
         ["Gemma or Gemini fills only the positions", "where the recognizers differ"], "×3"),
    ]
    for cy, (fill, edge, title, lines, mult) in zip(centres, boxes):
        s.path([(565, cy), (618, cy)], arrow=True)
        s.text(591, cy - 20, mult, 20, MUTE)
        y = cy - 57
        s.rect(618, y, 499, 114, edge, edge, 3, 18)
        s.rect(636, y + 1.5, 479.5, 111, fill, "none", 0, 12)
        s.text(653, y + 30, title, 24, INK, "bold", anchor="start")
        for i, line in enumerate(lines):
            s.text(653, y + 63 + i * 27, line, 21, TEXT, anchor="start")
        s.path([(1117, cy), (1147, cy)])
    s.path([(1147, 128), (1147, 510)])
    s.path([(1147, 319), (1181, 319)], arrow=True)

    s.rect(1181, 225, 182, 190, SOFT, TEXT, 3, 18)
    s.text(1272, 292, "Normalization", 23, INK, "bold")
    s.text(1272, 322, "one set of Urdu", 20, TEXT)
    s.text(1272, 347, "text rules", 20, TEXT)
    s.path([(1363, 319), (1409, 319)], arrow=True)
    s.rect(1409, 225, 184, 190, INK, INK, 2, 18)
    for i, line in enumerate(["Corpus-level", "WER &amp; CER", "vs. reference"]):
        s.text(1501, 288 + i * 31, line, 23, "#FFFFFF", "bold")

    s.path([(126, 420), (126, 601), (1501, 601), (1501, 416)], MUTE, 2, arrow=True, dash="9 6")
    s.text(895, 585, "reference transcripts (normalized the same way)", 20, MUTE, style="italic")
    s.save("fig_pipeline")


# ---------------------------------------------------------------- methods
def fig_methods():
    s = SVG(1600, 1155)
    s.text(8, 28, "(a)", 28, INK, "bold", anchor="start")
    s.text(64, 28, "Three-step correction of one transcript", 27, INK, "bold", anchor="start")

    cy = 252
    s.rect(7, 201, 136, 102, SOFT, TEXT, 2.5, 18)
    s.text(75, 238, "Input", 22)
    s.text(75, 266, "transcript line", 22)
    s.path([(143, cy), (173, cy)], arrow=True)
    s.diamond(260, cy, 87, 83, "#FFE3CF", ORANGE)
    s.text(260, 238, "Stage 1", 23)
    s.text(260, 267, "Any error?", 23)
    s.path([(347, cy), (395, cy)], arrow=True)
    s.text(371, 231, "yes", 19, MUTE)

    s.rect(395, 117, 374, 270, "#FFF1E6", ORANGE, 4, 20)
    s.text(412, 144, "Stage 2 · correct", 25, INK, "bold", anchor="start")
    steps = ["locate the defective phrase", "give its pronunciation", "list candidates by pronunciation",
             "select one using the context", "flag the result: origin / changed"]
    for i, step in enumerate(steps):
        y = 183 + i * 40
        s.circle(430, y, 14, ORANGE)
        s.text(430, y, str(i + 1), 18, "#FFFFFF", "bold")
        s.text(455, y, step, 21, anchor="start")

    s.path([(769, cy), (848, cy)], arrow=True)
    s.text(807, 231, "changed", 19, MUTE)
    s.diamond(959, cy, 111, 95, "#EFEAFD", PURPLE)
    for i, line in enumerate(["Verify:", "which line is", "more likely?"]):
        s.text(959, 224 + i * 28, line, 22)
    s.path([(959, 157), (959, 85), (675, 85), (675, 116)], PURPLE, 3, arrow=True)
    s.text(975, 49, "original preferred → run Stage 2 again", 20, "#5B21B6", anchor="start")
    s.text(975, 80, "(3 attempts in total; rejected answers listed)", 20, "#5B21B6", anchor="start")

    s.path([(1070, cy), (1133, cy)], arrow=True)
    s.text(1101, 231, "corrected", 19, MUTE)
    s.diamond(1220, cy, 87, 83, "#D5F2EC", TEAL)
    for i, line in enumerate(["Stage 3", "format and", "steps OK?"]):
        s.text(1220, 227 + i * 26, line, 21)
    s.path([(1307, cy), (1355, cy)], arrow=True)
    s.text(1331, 231, "yes", 19, MUTE)
    s.rect(1355, 201, 240, 103, INK, INK, 2, 18)
    s.text(1475, 237, "Output", 23, "#FFFFFF", "bold")
    s.text(1475, 268, "corrected line", 23, "#FFFFFF", "bold")

    s.rect(173, 458, 1111, 64, SOFT, "#9CA3AF", 2.5, 14)
    s.text(728, 490, "Keep the input line unchanged", 23, TEXT, "bold")
    for x, y0, label in [(260, 335, "OK"), (490, 387, "origin or unreadable"),
                         (959, 347, "original after the 3rd attempt"), (1220, 335, "fails")]:
        s.path([(x, y0), (x, 457)], MUTE, 2.5, arrow=True)
        s.text(x + 10, 423, label, 19, MUTE, anchor="start")

    s.path([(7, 560), (1593, 560)], "#E5E7EB", 3)
    s.text(8, 599, "(b)", 28, INK, "bold", anchor="start")
    s.text(64, 599, "Disagreement-restricted fusion", 27, INK, "bold", anchor="start")
    s.text(173, 649, "① aligned transcripts, read right to left (grey: all three agree, kept as is)", 22, INK, "bold",
           anchor="start")
    s.text(990, 649, "② prompt sent to the model", 22, INK, "bold", anchor="start")

    # constructed example; the alignment and blanks follow experiments/05_disagreement_gec
    columns = [("پاکستان",) * 3, ("کے",) * 3, ("وزیر", "وزیر", "وذیر"), ("اعظم",) * 3, ("نے",) * 3,
               ("کل", "آج", "آج"), ("خطاب", "∅", "خطاب"), ("کیا",) * 3]
    xs = [888, 793, 697, 602, 507, 412, 316, 221]
    rows = [712, 775, 838]
    s.rect(653, 684, 88, 192, "#FCE4EF", PINK, 3, 12)
    s.rect(272, 684, 184, 192, "#FCE4EF", PINK, 3, 12)
    for y, name, colour in zip(rows, ["Whisper", "Omnilingual", "Indic"], [PURPLE, GOLD, CYAN]):
        s.circle(33, y, 10, colour)
        s.text(50, y, name, 22, anchor="start")
    for x, col in zip(xs, columns):
        differ = len(set(col)) > 1
        for y, word in zip(rows, col):
            s.rect(x - 38, y - 23, 76, 46, "#FFFFFF" if differ else SOFT, "#E8A0C2" if differ else "#D1D5DB", 2, 8)
            if word == "∅":
                s.text(x, y, word, 26)
            else:
                s.urdu(x, y, word, 24, INK if differ else "#8B929C")
    s.text(697, 898, "blank 1", 21, PINK, "bold")
    s.text(364, 898, "blank 2 (adjacent positions)", 21, PINK, "bold")
    s.path([(941, 775), (989, 775)], arrow=True)

    s.rect(990, 685, 604, 192, "#FDEDF5", PINK, 3, 18)
    line = [("پاکستان", 1535), ("کے", 1458), ("[1]", 1400), ("اعظم", 1328), ("نے", 1262), ("[2]", 1205), ("کیا", 1148)]
    for token, x in line:
        if token.startswith("["):
            s.text(x, 727, token, 24, PINK, "bold")
        else:
            s.urdu(x, 727, token, 26)
    blanks = [("[1]", "وزیر", "وزیر", "وذیر"), ("[2]", "کل خطاب", "آج", "آج خطاب")]
    for i, (tag, w, o, ind) in enumerate(blanks):
        y = 786 + i * 50
        s.text(1010, y, tag, 22, PINK, "bold", anchor="start")
        for label, value, lx, vx in [("Whisper:", w, 1062, 1196), ("Omni:", o, 1262, 1359), ("Indic:", ind, 1423, 1530)]:
            s.text(lx, y, label, 20, MUTE, anchor="start")
            s.urdu(vx, y, value, 24)

    s.text(7, 950, "③ model answers", 22, INK, "bold", anchor="start")
    s.rect(7, 988, 150, 66, "#EFEAFD", PURPLE, 3, 18)
    s.text(30, 1021, "1:", 23, "#5B21B6", "bold", anchor="start")
    s.urdu(106, 1021, "وزیر", 26)
    s.rect(180, 988, 160, 66, "#FEF2F2", RED, 3, 18)
    s.text(203, 1021, "2:", 23, "#991B1B", "bold", anchor="start")
    s.text(283, 1021, "???", 23, "#B91C1C")
    s.text(260, 1079, "no readable answer", 20, "#B91C1C", style="italic")
    s.path([(340, 1021), (410, 1021)], RED, 3, arrow=True)
    s.rect(410, 977, 300, 90, "#D5F2EC", TEAL, 3, 18)
    s.text(560, 1003, "ROVER vote for blank 2", 22)
    s.urdu(510, 1040, "آج خطاب", 26)
    s.text(578, 1040, "(word by word)", 19, TEXT, anchor="start")
    s.path([(710, 1021), (778, 1021)], arrow=True)

    s.text(790, 950, "④ program rebuilds the line (right to left)", 22, INK, "bold", anchor="start")
    rebuilt = [("کیا", "same"), ("خطاب", "rover"), ("آج", "rover"), ("نے", "same"), ("اعظم", "same"),
               ("وزیر", "model"), ("کے", "same"), ("پاکستان", "same")]
    styles = {"same": (SOFT, "#D1D5DB", "#8B929C"), "model": ("#EFEAFD", PURPLE, INK), "rover": ("#D5F2EC", TEAL, INK)}
    for i, (word, kind) in enumerate(rebuilt):
        x = 790 + i * 101
        fill, edge, colour = styles[kind]
        s.rect(x, 988, 92, 66, fill, edge, 2.5, 8)
        s.urdu(x + 46, 1021, word, 25, colour)

    for x, kind, label in [(912, "same", "agreed word"), (1092, "model", "filled by the model"),
                           (1326, "rover", "filled by ROVER fallback")]:
        fill, edge, _ = styles[kind]
        s.rect(x, 1087, 30, 18, fill, edge, 3, 2)
        s.text(x + 42, 1096, label, 22, anchor="start")
    s.text(8, 1134, "∅ = no word at that position. Indic’s word in blank 1 is a homophone misspelling.", 19, MUTE,
           style="italic", anchor="start")
    s.save("fig_methods")


# ---------------------------------------------------------------- error components
def fig_error_components():
    d = pd.read_csv(ROOT / "analysis" / "paper_statistics" / "main_table.csv", keep_default_na=False,
                    encoding="utf-8-sig")
    sets = [("FLEURS test + validation", "FLEURS test+val"), ("UrduSpeech benchmark", "UrduSpeech benchmark"),
            ("UrduSpeech corpus", "UrduSpeech corpus")]
    groups = []
    for letter, name in [("W", "Whisper"), ("O", "Omnilingual"), ("I", "Indic")]:
        groups.append([(f"{name} (uncorrected)", f"base_{letter}", True),
                       ("+ Gemini five-shot", f"gemini_fs_{letter}", False),
                       ("+ Gemma five-shot", f"gemma_fs_{letter}", False),
                       ("+ Gemma three-step", f"gemma_3step_{letter}", False)])
    groups.append([("ROVER voting", "rover", False), ("Gemma fusion", "fusion_gemma", False),
                   ("Gemini fusion", "fusion_gemini", False), ("Disagreement fusion (Gemma)", "dis_gemma_v2", False)])

    rows, separators, y = [], [], 0.0
    for gi, group in enumerate(groups):
        if gi:
            separators.append(y - 0.15)
            y += 0.7
        for row in group:
            rows.append((y, *row))
            y += 1.0

    ink, mute, grid = "#1E293B", "#64748B", "#E5E7EB"
    colours = [("sub", "#2563EB", "Substitutions"), ("dele", "#E11D48", "Deletions"), ("ins", "#F59E0B", "Insertions")]
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 7.4), sharey=True)
    for ax, (key, title) in zip(axes, sets):
        for yy, label, system, is_base in rows:
            r = d[(d.system == system) & (d.subset == key)].iloc[0]
            left = 0.0
            for column, colour, _ in colours:
                value = float(r[column])
                ax.barh(yy, value, left=left, height=0.68, color=colour, edgecolor="white", linewidth=0.9, zorder=3)
                left += value
            ax.text(left + 0.4, yy, f"{float(r.WER):.1f}", va="center", ha="left", fontsize=10, color=ink,
                    fontweight="bold" if is_base else "normal")
        for sep in separators:
            ax.axhline(sep, color="#9CA3AF", lw=0.9, ls=(0, (2, 2)), zorder=1)
        ax.set_xlim(0, 28.6)
        ax.set_ylim(rows[-1][0] + 0.8, -0.8)
        ax.set_title(title, fontsize=12.5, color=ink, pad=8)
        ax.set_xticks([0, 10, 20])
        ax.tick_params(axis="x", labelsize=10.5, colors=mute, length=3)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=grid, lw=0.8, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(mute)

    axes[0].set_yticks([r[0] for r in rows])
    axes[0].set_yticklabels([r[1] for r in rows], fontsize=11.5, color=ink)
    for tick, row in zip(axes[0].get_yticklabels(), rows):
        if row[3]:
            tick.set_fontweight("bold")
    fig.supxlabel("Error rate (% of reference words); number at bar end = WER", fontsize=11.5, color=ink, y=0.055)
    fig.legend(handles=[Patch(color=c, label=n) for _, c, n in colours], loc="lower center", ncol=3, frameon=False,
               fontsize=11.5, bbox_to_anchor=(0.5, -0.005), handlelength=2.2, columnspacing=3)
    fig.subplots_adjust(left=0.19, right=0.995, top=0.955, bottom=0.125, wspace=0.08)
    fig.savefig(OUT / "fig_error_components.pdf", bbox_inches="tight")
    fig.savefig(WORK / "fig_error_components.png", dpi=125, bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT / "fig_error_components.pdf", "| preview", WORK / "fig_error_components.png")


if __name__ == "__main__":
    fig_pipeline()
    fig_methods()
    fig_error_components()
