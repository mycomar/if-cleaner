"""Make one PowerPoint slide with every cleaned image in a row (like a figure panel):
DAPI, each stain, (brightfield), then the merges. Each image gets its name in the top-left corner,
written in the same colour as that stain. White 16:9 slide, images edge to edge."""
import io

import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Cm, Pt


def _fix_templates_in_app():
    """In the packaged app the folder pptx/oxml does not exist on disk, so python-pptx's path
    "pptx/oxml/../templates/x.xml" cannot be opened. Resolve the path without going through it."""
    import os
    import sys
    import pptx
    import pptx.oxml as ox
    tdir = os.path.join(os.path.dirname(pptx.__file__), "templates")

    def parse_from_template(name):
        with open(os.path.join(tdir, f"{name}.xml"), "rb") as f:
            return ox.parse_xml(f.read())

    for mod in list(sys.modules.values()):
        if getattr(mod, "__name__", "").startswith("pptx") and hasattr(mod, "parse_from_template"):
            mod.parse_from_template = parse_from_template


import pptx.oxml.slide, pptx.oxml.theme  # noqa: E401,E402  (load them so the fix reaches them)
_fix_templates_in_app()

SLIDE_W, SLIDE_H = Cm(33.867), Cm(19.05)


def _png(img, maxside=2048):
    im = Image.fromarray(img)
    s = maxside / max(im.size)
    if s < 1:
        im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    buf.seek(0)
    return buf


def _text_rgb(c):
    c = np.asarray(c, float)
    c = c / max(c.max(), 1e-6)
    return RGBColor(*[int(round(255 * x)) for x in c])


def label_rgb_for(img):
    """Black or white label text, whichever shows up on the image's top-left corner (brightfield is light,
    but rotated images have black corners)."""
    h, w = img.shape[:2]
    corner = img[:max(1, h // 12), :max(1, w // 4)]
    return RGBColor(0, 0, 0) if float(np.mean(corner)) > 110 else RGBColor(255, 255, 255)


def panels(images, report, order):
    """(label, image, text colour) in slide order."""
    colors = report.get("colors", {})
    out = []
    if "DAPI_clean" in images:
        out.append(("DAPI", images["DAPI_clean"], _text_rgb(colors.get("DAPI", (1, 1, 1)))))
    for k in order:
        if f"{k}_clean" in images:
            out.append((k, images[f"{k}_clean"], _text_rgb(colors.get(k, (1, 1, 1)))))
    white = RGBColor(255, 255, 255)
    if "brightfield" in images:
        out.append(("BRIGHTFIELD", images["brightfield"], label_rgb_for(images["brightfield"])))
    if "merged_clean" in images:
        out.append(("MERGED", images["merged_clean"], white))
    if "merged_noDAPI_clean" in images:
        out.append(("MERGED (no DAPI)", images["merged_noDAPI_clean"], white))
    if "merged_brightfield_clean" in images:
        out.append(("MERGED + BRIGHTFIELD", images["merged_brightfield_clean"], white))
    return out


def make_slide(path, images, report, order, title=""):
    P = panels(images, report, order)
    if not P:
        return None
    prs = Presentation()
    prs.slide_width, prs.slide_height = SLIDE_W, SLIDE_H
    slide = prs.slides.add_slide(prs.slide_layouts[6])            # blank
    h0, w0 = P[0][1].shape[:2]
    aspect = h0 / w0
    rows = [P] if len(P) <= 6 else [P[:len(P) - sum(1 for p in P if p[0].startswith("MERGED"))],
                                     [p for p in P if p[0].startswith("MERGED")]]
    if not rows[-1]:
        rows = [P]
    n = max(len(r) for r in rows)
    w = min(SLIDE_W // n, int(SLIDE_H * 0.9 / len(rows) / aspect))
    h = int(w * aspect)
    top = (SLIDE_H - h * len(rows)) // 2
    fs = Pt(12) if n <= 4 else Pt(10) if n <= 6 else Pt(9)
    for ri, row in enumerate(rows):
        for ci, (label, img, col) in enumerate(row):
            x, y = w * ci, top + h * ri
            slide.shapes.add_picture(_png(img), x, y, width=w, height=h)
            tb = slide.shapes.add_textbox(x, y, w, Cm(0.8))
            tf = tb.text_frame
            tf.word_wrap = False
            tf.margin_left, tf.margin_top = Cm(0.2), Cm(0.1)
            r = tf.paragraphs[0].add_run()
            r.text = label
            r.font.size = fs
            r.font.color.rgb = col
    note = [title] if title else []
    if report.get("scale_bar_um"):
        note.append(f"Scale bar = {report['scale_bar_um']:g} µm on every image.")
    note.append("Cleaned with IF Cleaner; settings in settings_and_report.json.")
    slide.notes_slide.notes_text_frame.text = "\n".join(note)
    prs.save(path)
    return path


def make_export_slide(path, P, notes="", groups=None):
    """P = [(label, image, RGBColor)]. Images of any size: rows of up to 6, each image fitted into its cell
    without stretching. Used for direct export (images as they are, not cleaned).
    groups = [(title, [(label, image, RGBColor)])]: one row per group (e.g. per file) with its title above it."""
    if groups:
        return _grouped_slide(path, groups, notes)
    if not P:
        return None
    import math
    prs = Presentation()
    prs.slide_width, prs.slide_height = SLIDE_W, SLIDE_H
    slide = prs.slides.add_slide(prs.slide_layouts[6])            # blank
    n = len(P)
    nrows = math.ceil(n / 6)
    ncols = math.ceil(n / nrows)
    aspect = max(img.shape[0] / img.shape[1] for _, img, _ in P)  # tallest image sets the cell height
    w = min(SLIDE_W // ncols, int(SLIDE_H * 0.92 / nrows / aspect))
    h = int(w * aspect)
    left = (SLIDE_W - w * ncols) // 2
    top = (SLIDE_H - h * nrows) // 2
    fs = Pt(12) if ncols <= 4 else Pt(10) if ncols <= 6 else Pt(9)
    for i, (label, img, col) in enumerate(P):
        ri, ci = divmod(i, ncols)
        ih, iw = img.shape[:2]
        k = min(w / iw, h / ih)
        pw, ph = int(iw * k), int(ih * k)
        x, y = left + w * ci + (w - pw) // 2, top + h * ri + (h - ph) // 2
        slide.shapes.add_picture(_png(img), x, y, width=pw, height=ph)
        tb = slide.shapes.add_textbox(x, y, pw, Cm(0.8))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left, tf.margin_top = Cm(0.2), Cm(0.1)
        r = tf.paragraphs[0].add_run()
        r.text = label
        r.font.size = fs
        r.font.color.rgb = col
    slide.notes_slide.notes_text_frame.text = notes
    prs.save(path)
    return path


def _grouped_slide(path, groups, notes):
    prs = Presentation()
    prs.slide_width, prs.slide_height = SLIDE_W, SLIDE_H
    slide = prs.slides.add_slide(prs.slide_layouts[6])            # blank
    nrows, ncols = len(groups), max(len(g) for _, g in groups)
    th = Cm(0.75)                                                 # row title height
    aspect = max(img.shape[0] / img.shape[1] for _, g in groups for _, img, _ in g)
    w = min(SLIDE_W // ncols, int((SLIDE_H * 0.95 - th * nrows) / nrows / aspect))
    h = int(w * aspect)
    left = (SLIDE_W - w * ncols) // 2
    top = (SLIDE_H - (h + th) * nrows) // 2
    fs = Pt(12) if ncols <= 4 else Pt(10) if ncols <= 6 else Pt(9)
    for ri, (title, row) in enumerate(groups):
        y0 = top + (h + th) * ri
        tb = slide.shapes.add_textbox(left, y0, w * ncols, th)
        tb.text_frame.margin_left, tb.text_frame.margin_top = Cm(0.1), Cm(0.1)
        r = tb.text_frame.paragraphs[0].add_run()
        r.text, r.font.size, r.font.bold = title, Pt(12), True
        r.font.color.rgb = RGBColor(0, 0, 0)
        for ci, (label, img, col) in enumerate(row):
            ih, iw = img.shape[:2]
            k = min(w / iw, h / ih)
            pw, ph = int(iw * k), int(ih * k)
            x, y = left + w * ci + (w - pw) // 2, y0 + th + (h - ph) // 2
            slide.shapes.add_picture(_png(img), x, y, width=pw, height=ph)
            t = slide.shapes.add_textbox(x, y, pw, Cm(0.8))
            t.text_frame.word_wrap = True
            t.text_frame.margin_left, t.text_frame.margin_top = Cm(0.2), Cm(0.1)
            r = t.text_frame.paragraphs[0].add_run()
            r.text, r.font.size, r.font.color.rgb = label, fs, col
    slide.notes_slide.notes_text_frame.text = notes
    prs.save(path)
    return path
