#!/usr/bin/env python3
"""
if_clean_png.py - automatic cleanup of immunofluorescence PNG exports, by channel ROLE, not gene name.

You tell it which channels are NUCLEAR stains (transcription factors: OCT4, SOX17, FOXF1, GATA4, CDX2 ...),
which are MEMBRANE / cytoplasmic stains (BST2, podocalyxin, phalloidin, VIM, CK7 ...) and which file is DAPI.
The names you give are only used to find the files; the cleanup depends only on the role.

What it does to every image set in a folder
  Nuclear channels (main focus)
    1. Background   - removes the smooth, uneven haze (rolling-ball style, linear subtraction)
    2. Debris       - blobs in two or more channels with no DAPI underneath -> removed from all channels
                      nuclear-marker blobs (nucleus sized) with no DAPI underneath -> removed
    3. Specks       - antibody dots much smaller than a nucleus, outside nuclei -> removed
    4. Nuclear gate - nuclear-marker signal kept only where there is DAPI (soft edges; dim deep nuclei count)
  Membrane channels
    background, debris, loose specks outside the tissue, very bright tiny dots, residue in empty cavities
  Output
    merged / merged-without-DAPI / one PNG per channel (in the channel's own colour), a before|after QC image
    with outlines of everything removed, a 32-bit TIFF of the cleaned channels, and a JSON settings log.

File naming it understands (case-insensitive, separator - _ or space, anything may follow the channel name):
    FOXF1set_OCT4_processed.png   FOXF1set_DAPI_processed.png   FOXF1set_MERGED_with_DAPI_processed.png
    embryo1-oct4.png  embryo1-sox17.png  embryo1-bst2.png  embryo1-merged_with_dapi.png
If there is no DAPI file, DAPI is recovered from a merged-with-DAPI image (merged minus the colour channels).

Examples
  python if_clean_png.py  ~/Downloads/FOXF1SET1  --nuclear OCT4 FOXF1 FOXA1
  python if_clean_png.py  "D:/D8 embryos"  --nuclear oct4 sox17  --membrane bst2
  python if_clean_png.py  folder --nuclear oct4 --membrane bst2 --nucleus 35 --no-gate
  python if_clean_png.py  folder --nuclear oct4 sox17 --membrane bst2 --main-region oct4   (OCT4 only in the epiblast sheet)

Install once:  pip install numpy scipy scikit-image opencv-python tifffile pillow
"""
import argparse, json, os, re, sys, glob, datetime
import numpy as np
if getattr(sys, "frozen", False) and "cv2" not in sys.modules:                      # inside IF Cleaner.app: OpenCV's own loader recurses,
    import importlib.machinery, importlib.util          # so load its compiled module directly
    _so = glob.glob(os.path.join(sys._MEIPASS, "cv2", "cv2*.so"))
    if _so:
        _ld = importlib.machinery.ExtensionFileLoader("cv2", _so[0])
        _mod = importlib.util.module_from_spec(importlib.util.spec_from_file_location("cv2", _so[0], loader=_ld))
        sys.modules["cv2"] = _mod
        _ld.exec_module(_mod)
import cv2
from PIL import Image
from scipy import ndimage as ndi
from skimage import measure, filters

Image.MAX_IMAGE_PIXELS = None
SEP = r"[-_ .]"
FALLBACK_COLORS = [(0, 1, 1), (1, 0, 1), (1, 1, 0), (0, 1, 0), (1, 0, 0), (0.3, 0.5, 1)]


# ----------------------------------------------------------------- finding files
def token_re(name):
    return re.compile(r"(?:^|" + SEP + r")" + re.escape(name) + r"(?=$|" + SEP + r")", re.I)


MERGED_RE = re.compile(r"(?:^|" + SEP + r")merged(?:" + SEP + r"+(with|no|without)" + SEP + r"+(dapi|bf))?(?=$|" + SEP + r")", re.I)


def find_sets(folder, channels, dapi_name):
    """Group PNGs into image sets: {stem: {channel: path, 'DAPI': path, 'merged': path}}."""
    pats = {c: token_re(c) for c in channels + [dapi_name]}
    sets = {}
    for p in sorted(glob.glob(os.path.join(folder, "*.png"))):
        base = os.path.splitext(os.path.basename(p))[0]
        if re.search(r"_QC$|_clean$", base, re.I):
            continue
        m = MERGED_RE.search(base)
        if m:
            kind = (m.group(1) or "").lower(), (m.group(2) or "").lower()
            if kind == ("with", "dapi"):
                rank = 0
            elif kind == ("", ""):
                rank = 1
            else:
                continue                                   # with_bf / no_dapi: useless for DAPI recovery
            stem = base[:m.start()].rstrip("-_ .")
            cur = sets.setdefault(stem, {}).get("_merged")
            if cur is None or rank < cur[0]:
                sets[stem]["_merged"] = (rank, p)
            continue
        best = None
        for c, rx in pats.items():
            hits = list(rx.finditer(base))
            if hits and (best is None or hits[-1].start() > best[1]):
                best = (c, hits[-1].start())
        if best is None:
            continue
        c, pos = best
        stem = base[:pos].rstrip("-_ .")
        key = "DAPI" if c == dapi_name else c
        prev = sets.setdefault(stem, {}).get(key)
        if prev is None or len(p) < len(prev):            # prefer the plainest file name
            sets[stem][key] = p
    out = {}
    for stem, files in sets.items():
        if "_merged" in files:
            files["merged"] = files.pop("_merged")[1]
        if any(c in files for c in channels):
            out[stem] = files
    return out


# ----------------------------------------------------------------- loading
def channel_color(rgb):
    m = rgb.max(2)
    hi = np.percentile(m, 99.5)
    sel = m > max(0.5 * hi, 20)
    if sel.sum() < 50:
        return None
    c = rgb[sel].mean(0)
    c = c / max(c.max(), 1e-6)
    c[c < 0.15] = 0
    return tuple(float(x) for x in c)


def _read_rgb(v):
    """An input image as H x W x 3 (0-255). Accepts a path / file object (8-bit RGB or 16-bit grey PNG/TIF)
    or a numpy array (a raw channel already scaled to 0-255, e.g. from a .czi)."""
    if isinstance(v, np.ndarray):
        a = v.astype(np.float32)
        return np.repeat(a[..., None], 3, 2) if a.ndim == 2 else a
    im = Image.open(v)
    if im.mode in ("I;16", "I;16B", "I;16L", "I"):           # 16-bit grey: keep the precision
        a = np.array(im).astype(np.float32) / 257.0
        return np.repeat(a[..., None], 3, 2)
    return np.array(im.convert("RGB")).astype(np.int16)


def transform_image(v, angle=0.0, flipx=False, flipy=False, crop=None):
    """Flip, then rotate clockwise by `angle` degrees about the centre (the canvas grows so nothing is cut;
    new corners are black), then crop to `crop` = [x0, y0, x1, y1] as fractions of the rotated image.
    Works on H x W or H x W x 3 arrays. Multiples of 90 degrees are exact (no interpolation)."""
    if flipx:
        v = v[:, ::-1]
    if flipy:
        v = v[::-1]
    a = float(angle or 0) % 360
    if a:
        k = a / 90
        if abs(k - round(k)) < 1e-6:
            v = np.rot90(v, -int(round(k)) % 4)
        else:
            h, w = v.shape[:2]
            M = cv2.getRotationMatrix2D((w / 2, h / 2), -a, 1.0)
            c, s_ = abs(M[0, 0]), abs(M[0, 1])
            W2, H2 = int(round(w * c + h * s_)), int(round(w * s_ + h * c))
            M[0, 2] += W2 / 2 - w / 2
            M[1, 2] += H2 / 2 - h / 2
            v = cv2.warpAffine(np.ascontiguousarray(v), M, (W2, H2), flags=cv2.INTER_LINEAR, borderValue=0)
    if crop:
        h, w = v.shape[:2]
        x0, y0, x1, y1 = [min(max(float(t), 0.0), 1.0) for t in crop]
        X0, X1 = int(round(min(x0, x1) * w)), int(round(max(x0, x1) * w))
        Y0, Y1 = int(round(min(y0, y1) * h)), int(round(max(y0, y1) * h))
        if X1 - X0 >= 8 and Y1 - Y0 >= 8:
            v = v[Y0:Y1, X0:X1]
    return np.ascontiguousarray(v)


def load_set(files, channels):
    # raw single channels (2-D arrays, e.g. from a .czi) have no burned-in scale bar; 3-D arrays are images
    raw = {k for k, v in files.items() if isinstance(v, np.ndarray) and v.ndim == 2}
    rgb = {k: _read_rgb(v) for k, v in files.items()}
    shapes = {v.shape for v in rgb.values()}
    if len(shapes) > 1:
        raise ValueError(f"images in this set have different sizes: {shapes}")
    ch, colors = {}, {}
    for i, c in enumerate(channels):
        if c in rgb:
            ch[c] = rgb[c].max(2).astype(np.float32)
            colors[c] = channel_color(rgb[c]) or FALLBACK_COLORS[i % len(FALLBACK_COLORS)]
    # burned-in white scale bar: white in every coloured (non-grey) channel image
    coloured = [rgb[c] for c in ch if max(colors[c]) - min(colors[c]) > 0.3 and c not in raw]
    if len(coloured) < 2 and len([c for c in ch if c not in raw]) >= 2:   # grey exports / split channels
        coloured = [rgb[c] for c in ch if c not in raw]
    bar = np.logical_and.reduce([v.min(2) > 240 for v in coloured]) if coloured else np.zeros(next(iter(rgb.values())).shape[:2], bool)
    dapi_src = None
    if "DAPI" in rgb:
        ch["DAPI"] = rgb["DAPI"].max(2).astype(np.float32)
        dapi_src = "file"
    elif "merged" in rgb:
        # DAPI is grey, so it adds equally to R, G and B of the merge. Estimate it from every colour
        # component that is not saturated; where all three are saturated it cannot be measured.
        mg = rgb["merged"].astype(np.float32)
        summed = np.clip(sum(rgb[c] for c in channels if c in rgb), 0, 255).astype(np.float32)
        valid = (mg < 250) & (summed < 250)
        est = np.where(valid, mg - summed, np.inf).min(2)
        unknown = ~valid.any(2)
        d = np.clip(np.where(unknown, 0, est), 0, 255).astype(np.float32)
        if np.percentile(d, 99) > 20:
            if unknown.any():                              # saturated everywhere: assume DAPI present (never call it debris)
                pos = d[d > 3]
                d[unknown] = np.percentile(pos, 75) if pos.size else 128
            ch["DAPI"] = d
            dapi_src = "recovered from merged image"
            if unknown.mean() > 0.001:
                dapi_src += f" ({100 * unknown.mean():.2f}% saturated pixels assumed DAPI+)"
    dc = channel_color(rgb["DAPI"]) if "DAPI" in rgb else None
    colors["DAPI"] = dc if dc and max(dc) - min(dc) > 0.3 else (1, 1, 1)   # a blue DAPI image stays blue
    for v in ch.values():
        v[bar] = 0
    return ch, colors, bar, dapi_src


# ----------------------------------------------------------------- helpers
def disk(r):
    r = max(1, int(round(r)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def dil(m, r):
    return cv2.dilate(m.astype(np.uint8), disk(r)) > 0


rng = np.random.default_rng(0)


def fill(img, mask):
    """Fill masked pixels from the surrounding (unmasked) signal, with matching grain."""
    if not mask.any():
        return img
    f = img.astype(np.float32)
    w = (~mask).astype(np.float32)
    out = f.copy()
    todo = mask.copy()
    res = f - cv2.GaussianBlur(f, (0, 0), 3)
    for sig in (6, 15, 40, 100):
        num = cv2.GaussianBlur(f * w, (0, 0), sig)
        den = cv2.GaussianBlur(w, (0, 0), sig)
        sd = np.sqrt(cv2.GaussianBlur(res ** 2 * w, (0, 0), sig) / np.maximum(den, 1e-6))
        ok = todo & (den > 0.05)
        out[ok] = num[ok] / den[ok] + rng.normal(0, 1, ok.sum()) * sd[ok] * 0.8
        todo &= ~ok
        if not todo.any():
            break
    return np.clip(out, 0, 255)


def background(v, radius):
    """Rolling-ball-like background: grey opening with a large disk, computed on a downsampled image."""
    f = min(1.0, 15.0 / radius)
    small = cv2.resize(cv2.GaussianBlur(v, (0, 0), 2), None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    bg = cv2.morphologyEx(small, cv2.MORPH_OPEN, disk(radius * f))
    bg = cv2.GaussianBlur(bg, (0, 0), max(1, radius * f / 2))
    return cv2.resize(bg, (v.shape[1], v.shape[0]), interpolation=cv2.INTER_LINEAR)


def puncta(img, r, contrast, maxarea, minpeak=0):
    """Small bright dots: white top-hat smaller than disk(r), above contrast, below maxarea."""
    th = img - cv2.morphologyEx(img, cv2.MORPH_OPEN, disk(r))
    lab = measure.label(th > contrast)
    m = np.zeros(img.shape, bool)
    for p in measure.regionprops(lab, intensity_image=img):
        if p.area <= maxarea and p.intensity_max >= minpeak:
            m[p.slice][p.image] = True
    return dil(m, 3)


def bright_dots(img, nuc, h):
    """Tiny dots much brighter than what is right around them (aggregates / autofluorescent vesicles).
    Unlike puncta(), they must be at least ~2x their surroundings, so the texture of a real
    nucleus is not touched."""
    r = max(2.0, nuc * 0.12)
    sm = cv2.GaussianBlur(img, (0, 0), 1.0)              # pixel noise is not a dot
    around = cv2.morphologyEx(sm, cv2.MORPH_OPEN, disk(r))
    th = sm - around
    lab = measure.label((th > max(25, 0.3 * h)) & (sm > 1.8 * around + 5))
    m = np.zeros(img.shape, bool)
    for p in measure.regionprops(lab, intensity_image=sm):
        if 4 <= p.area <= 0.03 * nuc * nuc and p.intensity_max >= 0.4 * h:
            m[p.slice][p.image] = True
    return dil(m, 2)


def signal_level(v):
    """Typical bright level of a channel (robust to empty images)."""
    pos = v[v > 5]
    return float(np.percentile(pos, 99)) if pos.size > 100 else 255.0


def dapi_nuclei(d, frac):
    ds = cv2.GaussianBlur(d, (0, 0), 1.5)
    pos = ds[ds > 3]
    t = filters.threshold_otsu(pos) if pos.size > 100 else 30.0
    nuc = ndi.binary_fill_holes(ds > frac * t)
    nuc = cv2.morphologyEx(nuc.astype(np.uint8), cv2.MORPH_OPEN, disk(2)) > 0
    return nuc, t


def estimate_nucleus(nuclei):
    """Median diameter of compact, isolated DAPI objects."""
    diam = [p.equivalent_diameter for p in measure.regionprops(measure.label(nuclei))
            if p.area > 40 and p.solidity > 0.9]
    if len(diam) < 5:
        return None
    return float(np.clip(np.median(diam), 8, 200))


def cavities(chs, nuc):
    """Large dark enclosed regions (lumens) that are dark in every channel and do not touch the image edge."""
    f = 10.0 / nuc
    small = lambda v: cv2.resize(np.clip(v, 0, 255).astype(np.uint8), None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    dark = None
    for v in chs:
        m = cv2.medianBlur(small(v), 25) < 10
        dark = m if dark is None else dark & m
    lab = measure.label(dark)
    keep = np.zeros(dark.shape, np.uint8)
    H, W = dark.shape
    for p in measure.regionprops(lab):
        r0, c0, r1, c1 = p.bbox
        if r0 > 0 and c0 > 0 and r1 < H and c1 < W and p.area > 20 * 10 * 10:
            keep[p.slice][p.image] = 1
    full = cv2.resize(keep, (chs[0].shape[1], chs[0].shape[0]), interpolation=cv2.INTER_NEAREST)
    return cv2.erode(full, disk(nuc * 0.25)) > 0


# ----------------------------------------------------------------- cleanup
def clean_dapi(d, nuc, a, nuclei, dapi_t):
    """Only DAPI given: subtract the background and remove small bright specks OUTSIDE nuclei.
    Spots inside nuclei (chromatin texture, chromocentres) are kept; there is no debris check (that needs a stain)."""
    v = d
    if a.bg_radius > 0:
        v = np.clip(v - background(v, a.bg_radius * nuc), 0, 255)
    v = v.astype(np.float32)
    h = signal_level(v)
    m = puncta(v, nuc * a.speck_size, max(15, 0.15 * h), 0.1 * nuc * nuc, minpeak=0.25 * h)
    keep = np.zeros(v.shape, bool) if nuclei is None else nuclei.copy()
    if dapi_t:                                          # DAPI-positive tissue, incl. dim nuclei (same rule as clean())
        dsm = cv2.GaussianBlur(d, (0, 0), max(2, nuc * 0.15))
        present = dsm > a.dapi_threshold * dapi_t
        present &= ~(cv2.morphologyEx(present.astype(np.uint8), cv2.MORPH_OPEN, disk(nuc * 0.15)) == 0)
        keep |= present
    m &= ~dil(keep, nuc * 0.2)
    out = {"DAPI": fill(v, m) if m.any() else v}
    n = int(measure.label(m).max())
    z = np.zeros(v.shape, bool)
    masks = {"debris": z, "specks": m, "gate": None, "region": z}
    report = {"debris_removed": 0, "specks_removed": n, "per_channel_specks": {"DAPI": n}, "nuclear_gate": False,
              "mode": "DAPI only: background subtracted and small specks outside nuclei removed; "
                      "spots inside nuclei are kept (no debris check: that needs a stain next to DAPI)"}
    return out, masks, report


def clean(ch, nuclear, membrane, nuc, a, nuclei, dapi_t):
    d = ch.get("DAPI")
    markers = [c for c in nuclear + membrane if c in ch]
    shape = ch[markers[0]].shape
    report, masks = {}, {}
    work = {}

    # 1) background
    for c in markers:
        v = ch[c]
        if a.bg_radius > 0:
            v = np.clip(v - background(v, a.bg_radius * nuc), 0, 255)
        work[c] = v.astype(np.float32)
    hi = {c: signal_level(work[c]) for c in markers}

    no_dapi = None
    if d is not None:
        dsm = cv2.GaussianBlur(d, (0, 0), max(2, nuc * 0.15))
        no_dapi = dsm < 0.12 * dapi_t                       # truly no DAPI (black)
        present = dsm > a.dapi_threshold * dapi_t           # DAPI-positive tissue, incl. dim deep nuclei
        present &= ~(cv2.morphologyEx(present.astype(np.uint8), cv2.MORPH_OPEN, disk(nuc * 0.15)) == 0)
        near_nuc = dil(nuclei | present, nuc * 0.2)

    # 2) debris
    debris = {c: np.zeros(shape, bool) for c in markers}
    shared = np.zeros(shape, bool)
    if d is not None and a.debris:
        # blobs bright in >= 2 marker channels with no DAPI -> remove from every channel
        bright = sum((work[c] > 0.6 * hi[c]).astype(np.uint8) for c in markers)
        seed = (bright >= 2) & no_dapi
        if seed.any():
            seed = dil(seed, 2)
            for c in markers:
                lb = measure.label(work[c] > 0.25 * hi[c])
                ids = set(np.unique(lb[seed])) - {0}
                for p in measure.regionprops(lb):
                    if p.label in ids and p.area <= 4 * nuc * nuc and no_dapi[p.slice][p.image].mean() > 0.7:
                        shared[p.slice][p.image] = True
            shared |= seed & no_dapi
            shared = dil(shared, nuc * 0.2)
        # single-channel blobs with no DAPI under them
        #   nuclear marker: a real nucleus sits ON DAPI, so a nucleus-sized blob mostly off DAPI is debris
        #   membrane marker: real membrane is next to nuclei, so a compact blob far from any DAPI is debris
        near_far = dil(present, nuc * 0.5)
        for c in markers:
            seeds = np.zeros(shape, bool)
            lb = measure.label(work[c] > 0.25 * hi[c])
            for p in measure.regionprops(lb, intensity_image=work[c]):
                if not (0.1 * nuc * nuc <= p.area <= 4 * nuc * nuc):
                    continue
                sl, im = p.slice, p.image
                if c in nuclear:
                    dap = d[sl][im].mean()
                    bad = present[sl][im].mean() < 0.25 or (            # off DAPI, or
                        p.intensity_max > 0.8 * hi[c] and dap < a.debris_dapi * dapi_t)   # very bright but DAPI-poor
                else:
                    bad = p.solidity > 0.7 and p.intensity_max > 0.5 * hi[c] and near_far[sl][im].mean() < 0.1
                if bad:
                    seeds[sl][im] = True
            if seeds.any():                                # take the whole blob incl. its dim halo
                halo = measure.label(work[c] > 0.08 * hi[c])
                ids = list(set(np.unique(halo[seeds])) - {0})
                grown = np.isin(halo, ids) & dil(seeds, nuc * 0.4)
                debris[c] = dil(grown | seeds, nuc * 0.15)
    elif d is None:
        report["warning"] = "no DAPI - debris removal and nuclear gate skipped (they need DAPI to tell cells from debris)"

    # 3) specks
    if d is not None:
        tissue = dil(cv2.GaussianBlur(d, (0, 0), nuc * 0.5) > 0.15 * dapi_t, nuc * 0.75)
    else:
        tot = sum(cv2.GaussianBlur(work[c], (0, 0), nuc * 0.5) for c in markers)
        tissue = dil(tot > 10, nuc * 0.75)
    cav = cavities([work[c] for c in markers] + ([d] if d is not None else []), nuc)

    def in_cavity(v):
        bg = cv2.medianBlur(np.clip(v, 0, 255).astype(np.uint8), 31).astype(np.float32)
        return dil(((v - bg) > 15) & cav, 3)

    specks = {}
    for c in markers:
        v, h = work[c], hi[c]
        if c in nuclear:
            m = puncta(v, nuc * a.speck_size, max(15, 0.15 * h), 0.1 * nuc * nuc, minpeak=0.25 * h)
            if d is not None:
                if getattr(a, "nuclear_dots", False):       # also remove clearly brighter dots sitting on nuclei
                    m = (m & ~near_nuc) | (bright_dots(v, nuc, h) & near_nuc)
                else:
                    m &= ~near_nuc                          # dots inside a nucleus may be real (foci) - keep
        else:
            loose = puncta(v, nuc * 0.22, max(15, 0.1 * h), 0.25 * nuc * nuc, minpeak=0.2 * h)
            m = (loose & ~tissue) | puncta(v, nuc * 0.15, 0.35 * h, 0.08 * nuc * nuc, minpeak=0.9 * h)
        specks[c] = m | in_cavity(v)

    out = {}
    for c in markers:
        out[c] = fill(work[c], specks[c] | debris[c] | shared)
    if d is not None:
        out["DAPI"] = fill(d, shared) if shared.any() else d.copy()

    # 4) nuclear gate: nuclear-marker signal only inside DAPI nuclei
    gate = None
    if d is not None and a.gate:
        gate = dil(present, nuc * a.gate_margin)
        allow = np.clip(cv2.GaussianBlur(gate.astype(np.float32), (0, 0), max(1.5, nuc * 0.08)) * 1.5, 0, 1)
        for c in nuclear:
            if c in out:
                out[c] = out[c] * allow

    # 5) optional: keep a channel only in its main dense region (e.g. OCT4 in the epiblast)
    region = np.zeros(shape, bool)
    for c in a.main_region or []:
        c = next((x for x in markers if x.lower() == c.lower()), None)
        if c is None:
            continue
        sm = cv2.GaussianBlur(out[c], (0, 0), nuc * 0.35)
        t = a.region_threshold
        lab = measure.label(sm > t)
        props = sorted(measure.regionprops(lab), key=lambda p: -p.area)
        reg = np.zeros(shape, bool)
        if props:
            for p in props:
                if p.area >= 0.4 * props[0].area:
                    reg[p.slice][p.image] = True
        weak = (sm > 0.5 * t) & dil(reg, 2 * nuc)
        lw = measure.label(weak | reg)
        ids = list(set(np.unique(lw[reg])) - {0})
        reg = dil(np.isin(lw, ids) if ids else reg, nuc * 0.4)
        out[c] = out[c] * np.clip(cv2.GaussianBlur(reg.astype(np.float32), (0, 0), 6) * 1.5, 0, 1)
        region |= reg

    masks["debris"] = shared | np.logical_or.reduce([debris[c] for c in markers])
    masks["specks"] = np.logical_or.reduce([specks[c] for c in markers])
    masks["gate"] = gate
    masks["region"] = region
    report["debris_removed"] = int(measure.label(masks["debris"]).max())
    report["specks_removed"] = int(measure.label(masks["specks"]).max())
    report["per_channel_specks"] = {c: int(measure.label(specks[c]).max()) for c in markers}
    report["nuclear_gate"] = gate is not None
    return out, masks, report


# ----------------------------------------------------------------- display / export
def render(out, white_pct, gamma, dapi_dim, gain=1.0, chan_gain=None, ranges=None, offsets=None):
    """chan_gain: optional {channel: extra linear brightness} on top of gain, e.g. {"OCT4": 2} (1 = unchanged).
    ranges: optional {channel: (min, max)} display range like Fiji's Brightness & Contrast, on the 0-255 scale
    of the image as loaded; min -> black, max -> full brightness (replaces the automatic white level).
    offsets: {channel: background level removed by cleaning}; the range is moved down by it, so stains look
    as they did in the preview while the removed background turns black."""
    B = {}
    for k, v in out.items():
        if ranges and k in ranges:
            lo, hi = (float(x) for x in ranges[k])
            off = float((offsets or {}).get(k, 0.0))
            lo2 = max(lo - off, 0.0) if off else lo
            hi2 = max(hi - off, lo2 + 1.0)
            B[k] = (np.clip((v - lo2) / (hi2 - lo2), 0, 1) ** gamma) * 255
            continue
        pos = v[v > 2]
        white = np.percentile(pos, white_pct) if pos.size > 100 else 255
        g = gain * float((chan_gain or {}).get(k, 1.0))
        B[k] = (np.clip(v * g / max(white, 1e-6), 0, 1) ** gamma) * 255   # gain = linear brightness
    if "DAPI" in B:
        B["DAPI"] *= dapi_dim
    return B


def bg_shift(raw, cleaned):
    """Typical background removed under the signal: median of raw - cleaned over bright pixels that were kept."""
    r, c = raw[::4, ::4], cleaned[::4, ::4]
    m = (c > 2) & (r >= np.percentile(r, 90))
    if m.sum() < 50:
        return max(0.0, float(np.median(r) - np.median(c)))
    return max(0.0, float(np.median(r[m] - c[m])))


def scalebar_px(um_per_px, length_um=50):
    """Scale bar length in pixels (0 = no bar)."""
    try:
        length_um = float(length_um)
    except (TypeError, ValueError):
        length_um = 50.0
    return int(round(length_um / um_per_px)) if um_per_px and length_um > 0 else 0


SCALEBAR_COLORS = {"white": (255, 255, 255), "black": (0, 0, 0), "grey": (128, 128, 128), "yellow": (255, 255, 0),
                   "red": (255, 0, 0), "green": (0, 255, 0), "blue": (0, 0, 255), "magenta": (255, 0, 255),
                   "cyan": (0, 255, 255)}


def scalebar_thickness(h, thick=None):
    """Bar thickness in pixels: the given number, or auto = 0.5% of the image height (at least 3 px)."""
    try:
        t = int(round(float(thick)))
    except (TypeError, ValueError):
        t = 0
    return max(1, min(t, max(1, h // 4))) if t > 0 else max(3, h // 200)


def add_scalebar(img, L, thick=None, color="white"):
    """Draw a plain scale bar (no text) L pixels long in the bottom-right corner.
    thick: pixels (None = auto). color: a name of SCALEBAR_COLORS, or "auto" = white or black, whichever
    shows on the picture around the bar (black on brightfield)."""
    if not L:
        return img
    img = img.copy()
    h, w = img.shape[:2]
    th = scalebar_thickness(h, thick)
    m = max(10, w // 40)
    x1, y1 = w - m, h - m
    x0, y0 = max(0, x1 - L), max(0, y1 - th)
    if color == "auto":
        p = max(th, 10)
        around = img[max(0, y0 - p):min(h, y1 + p), max(0, x0 - p):min(w, x1 + p)]
        col = (0, 0, 0) if around.mean() > 128 else (255, 255, 255)
    else:
        col = SCALEBAR_COLORS.get(color, (255, 255, 255))
    img[y0:y1, x0:x1] = col if img.ndim == 3 else max(col)
    return img


def brightfield_layer(v):
    """Brightfield as a grey image: contrast stretched (0.5th-99.5th percentile)."""
    v = v.astype(np.float32)
    lo, hi = np.percentile(v, 0.5), np.percentile(v, 99.5)
    return np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1) * 255


def over_brightfield(bf, fluo, dim=0.6):
    """Fluorescence on top of brightfield: brightfield shows where there is no fluorescence."""
    f = fluo.astype(np.float32)
    alpha = np.clip(f.max(2, keepdims=True) / 255 * 1.5, 0, 1)
    return np.clip(bf[..., None] * dim * (1 - alpha) + f, 0, 255).astype(np.uint8)


def to_rgb(B, keys, colors, bar):
    rgb = np.zeros(next(iter(B.values())).shape + (3,), np.float32)
    for k in keys:
        if k in B:
            rgb += B[k][..., None] * np.array(colors[k], np.float32)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    if bar is not None:
        rgb[bar] = 255
    return rgb


def qc_image(before, after, masks):
    s = 1200 / max(before.shape[:2])
    sz = (int(before.shape[1] * s), int(before.shape[0] * s))
    b = cv2.resize(before, sz, interpolation=cv2.INTER_AREA).copy()
    for key, color, w in (("gate", (70, 130, 255), 1), ("region", (60, 255, 60), 2),
                          ("specks", (255, 160, 0), 1), ("debris", (255, 40, 40), 2)):
        m = masks.get(key)
        if m is None or not m.any():
            continue
        m = cv2.resize(m.astype(np.uint8), sz, interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(b, cnts, -1, color, w)
    a = cv2.resize(after, sz, interpolation=cv2.INTER_AREA)
    gap = np.full((sz[1], 8, 3), 255, np.uint8)
    return np.hstack([b, gap, a])


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="folder with the exported PNGs")
    ap.add_argument("--nuclear", nargs="+", default=[], help="names of NUCLEAR-stain channels as they appear in the file names")
    ap.add_argument("--membrane", nargs="+", default=[], help="names of MEMBRANE/cytoplasmic-stain channels")
    ap.add_argument("--dapi", default="DAPI", help="name of the DAPI file (default DAPI); if absent DAPI is taken from a merged_with_dapi image")
    ap.add_argument("--out", help="output folder (default: <folder>/clean)")
    ap.add_argument("--nucleus", default="auto", help="nucleus diameter in pixels, or 'auto' to measure it from DAPI (fallback 40)")
    ap.add_argument("--bg-radius", type=float, default=3.0, help="background radius in nucleus diameters (0 = no background subtraction)")
    ap.add_argument("--speck-size", type=float, default=0.2, help="nuclear specks: dots narrower than this fraction of a nucleus are removed")
    ap.add_argument("--dapi-threshold", type=float, default=0.2, help="DAPI counts as present above this fraction of the typical nuclear DAPI level; lower it if dim/deep nuclei lose their marker signal")
    ap.add_argument("--gate-margin", type=float, default=0.2, help="how far (in nucleus diameters) nuclear signal may extend past the DAPI edge")
    ap.add_argument("--no-gate", dest="gate", action="store_false", help="do not restrict nuclear markers to DAPI nuclei")
    ap.add_argument("--no-debris", dest="debris", action="store_false", help="do not remove DAPI-negative debris")
    ap.add_argument("--debris-dapi", type=float, default=0.35, help="a very bright nuclear-marker blob with DAPI below this fraction of the typical nuclear DAPI level is debris; lower it if real cells are removed")
    ap.add_argument("--main-region", nargs="+", help="channel(s) kept only in their largest dense region (e.g. OCT4 -> epiblast)")
    ap.add_argument("--region-threshold", type=float, default=18, help="level (0-255) that defines the main region")
    ap.add_argument("--white", type=float, default=99.9, help="percentile of signal shown as full brightness")
    ap.add_argument("--gamma", type=float, default=1.0, help="1.0 = linear (journal-safe); <1 brightens dim signal and must be disclosed")
    ap.add_argument("--remove-nuclear-dots", dest="nuclear_dots", action="store_true", help="also remove small dots that are much brighter than the nucleus they sit on (antibody aggregates, autofluorescent vesicles). Off by default: real foci are kept")
    ap.add_argument("--um-per-px", type=float, default=None, help="pixel size in micrometres (known for raw .czi data): adds a scale bar to the output images")
    ap.add_argument("--scalebar-um", type=float, default=50, help="scale bar length in micrometres (bar only, no text; 0 = none). Needs --um-per-px")
    ap.add_argument("--scalebar-thickness", type=float, default=None, help="scale bar thickness in pixels (default: 0.5%% of the image height)")
    ap.add_argument("--scalebar-color", default="white", choices=["auto"] + list(SCALEBAR_COLORS),
                    help="scale bar colour; auto = white or black, whichever shows on each picture")
    ap.add_argument("--bf-dim", type=float, default=0.6, help="brightness of the brightfield image under the merge (0-1)")
    ap.add_argument("--brightness", type=float, default=1.0, help="linear brightness of the output PNGs (2 = twice as bright; the brightest signal saturates). The .tif data is not changed")
    ap.add_argument("--dapi-dim", type=float, default=0.6, help="DAPI brightness in the merge (0-1)")
    return ap


def process_set(files, nuclear, membrane, a, colors=None):
    """Clean one image set. files: {channel name | 'DAPI' | 'merged': path or file object}.
    colors: optional {channel name | "DAPI": (r, g, b) 0-1} to override the colour read from each image.
    Returns (images {name: RGB uint8}, cleaned float channels {name: array}, report)."""
    channels = nuclear + membrane
    files = dict(files)
    bf_src = files.pop("BF", None)                        # brightfield: not cleaned, only shown under the merge
    ch, cols, bar, dapi_src = load_set(files, channels)
    colors = {**cols, **(colors or {})}
    dapi_only = not any(c in ch for c in channels) and "DAPI" in ch   # only DAPI: clean DAPI itself
    if not any(c in ch for c in channels) and not dapi_only:
        raise ValueError("no nuclear or membrane channel image was given")
    d = ch.get("DAPI")
    nuclei, dapi_t = (dapi_nuclei(d, 0.5) if d is not None else (None, None))
    if str(a.nucleus) == "auto":
        nuc = (estimate_nucleus(nuclei) if nuclei is not None else None) or 40.0
        nuc_src = "measured from DAPI" if nuclei is not None and nuc != 40.0 else "default"
    else:
        nuc, nuc_src = float(a.nucleus), "given"
    if nuclei is not None:                              # drop tiny DAPI bits now that the nucleus size is known
        lab = measure.label(nuclei)
        sizes = np.bincount(lab.ravel())
        nuclei = (sizes[lab] >= 0.05 * nuc * nuc) & (lab > 0)
    if dapi_only:      # DAPI as the cleaned channel: background + specks (debris / gate need DAPI next to a stain)
        out, masks, report = clean_dapi(ch["DAPI"], nuc, a, nuclei, dapi_t)
    else:
        out, masks, report = clean(ch, nuclear, membrane, nuc, a, nuclei, dapi_t)
    report["dapi"] = dapi_src or "none"
    report["nucleus_px"] = round(nuc, 1)
    report["nucleus_size_source"] = nuc_src

    keys_all = [c for c in channels if c in out] + (["DAPI"] if "DAPI" in out else [])
    cg = {k: float(v) for k, v in (getattr(a, "chan_gain", None) or {}).items() if k in keys_all}
    rg = {k: tuple(v) for k, v in (getattr(a, "chan_range", None) or {}).items() if k in keys_all}
    # background removed by cleaning, measured under the signal, so a display range set on the raw preview
    # makes the cleaned stain look as it did in the preview
    offs = {k: bg_shift(ch[k], out[k]) for k in rg}
    ddim = 1.0 if dapi_only else a.dapi_dim              # DAPI is dimmed only to sit under stains in a merge
    before = to_rgb(render({k: ch[k] for k in keys_all}, a.white, 1.0, ddim, a.brightness, cg, rg), keys_all, colors, bar)
    B = render(out, a.white, a.gamma, ddim, a.brightness, cg, rg, offs)
    if any(abs(v - 1) > 1e-6 for v in cg.values()):
        report["channel_brightness"] = {k: round(v, 2) for k, v in cg.items() if abs(v - 1) > 1e-6}
    if rg:
        report["display_range"] = {k: [round(float(x), 1) for x in v] for k, v in rg.items()}
        report["display_range_background_shift"] = {k: round(v, 1) for k, v in offs.items()}
    after = to_rgb(B, keys_all, colors, bar)
    um = getattr(a, "um_per_px", None)
    L = scalebar_px(um, getattr(a, "scalebar_um", 50))
    sbt, sbc = getattr(a, "scalebar_thickness", None), getattr(a, "scalebar_color", "white")
    sb = lambda im: add_scalebar(im, L, sbt, sbc)
    images = {"QC": qc_image(sb(before), sb(after), masks)} if dapi_only else \
        {"QC": qc_image(sb(before), sb(after), masks), "merged_clean": sb(after)}
    if "DAPI" in out and not dapi_only:
        images["merged_noDAPI_clean"] = sb(to_rgb(B, [c for c in keys_all if c != "DAPI"], colors, bar))
    for k in keys_all:
        if k == "DAPI" and k in rg and ddim != 1:        # own DAPI range: the DAPI picture as in the preview (dimmed only in merges)
            images[f"{k}_clean"] = sb(to_rgb({"DAPI": B["DAPI"] / ddim}, [k], colors, bar))
            continue
        images[f"{k}_clean"] = sb(to_rgb(B, [k], colors, bar))
    if bf_src is not None:
        bfr = _read_rgb(bf_src)
        if bfr.shape[:2] != after.shape[:2]:
            raise ValueError(f"the brightfield image has a different size {bfr.shape[:2]} than the stains {after.shape[:2]}")
        bfg = float(getattr(a, "bf_gain", 1.0) or 1.0)      # brightfield's own brightness (the overall one is for stains)
        bfrange = getattr(a, "bf_range", None)              # min / max set in Brightness & contrast
        if bfrange:
            lo, hi = (float(x) for x in bfrange)
            bf = np.clip((bfr.astype(np.float32).mean(2) - lo) / max(hi - lo, 1.0), 0, 1) * 255
            report.setdefault("display_range", {})["BRIGHTFIELD"] = [round(lo, 1), round(hi, 1)]
        else:
            bf = np.clip(brightfield_layer(bfr.astype(np.float32).mean(2)) * bfg, 0, 255)
        dim = float(getattr(a, "bf_dim", 0.6))
        images["merged_brightfield_clean"] = sb(over_brightfield(bf, after, dim))
        images["brightfield"] = sb(np.repeat(bf.astype(np.uint8)[..., None], 3, 2))
        report["brightfield"] = f"shown under the merge at {dim:g} brightness (not cleaned)"
        if abs(bfg - 1) > 1e-6:
            report.setdefault("channel_brightness", {})["BRIGHTFIELD"] = round(bfg, 2)
    report["colors"] = {k: [round(float(x), 3) for x in colors[k]] for k in keys_all}
    if um:
        report["pixel_size_um"] = um
    if L:
        report["scale_bar_um"] = float(getattr(a, "scalebar_um", 50))
        report["scale_bar_px"] = L
        report["scale_bar_thickness_px"] = scalebar_thickness(after.shape[0], sbt)
        report["scale_bar_color"] = sbc
    return images, {k: out[k] for k in keys_all}, report


def save_tif(path, out):
    import tifffile
    keys = list(out)
    tifffile.imwrite(path, np.stack([out[k] for k in keys]).astype(np.float32),
                     imagej=True, metadata={"axes": "CYX", "Labels": keys})


def main():
    a = build_parser().parse_args()

    channels = a.nuclear + a.membrane
    if not channels:
        sys.exit("Say which channels are nuclear and/or membrane, e.g.  --nuclear OCT4 SOX17 --membrane BST2")
    outdir = a.out or os.path.join(a.folder, "clean")
    os.makedirs(outdir, exist_ok=True)
    sets = find_sets(a.folder, channels, a.dapi)
    if not sets:
        sys.exit(f"No PNGs named like <name>_<channel>.png for channels {channels} found in {a.folder}")
    log = {"run": datetime.datetime.now().isoformat(timespec="seconds"), "settings": vars(a), "images": {}}

    for stem, files in sets.items():
        print(f"-> {stem}")
        print("   files: " + ", ".join(f"{k}={os.path.basename(v)}" for k, v in files.items()))
        try:
            images, out, report = process_set(files, a.nuclear, a.membrane, a)
        except ValueError as e:
            print("   skipped:", e)
            continue
        report["files"] = {k: os.path.basename(v) for k, v in files.items()}
        base = os.path.join(outdir, stem)
        for name, img in images.items():
            Image.fromarray(img).save(f"{base}_{name}.png")
        save_tif(base + "_clean_channels.tif", out)
        log["images"][stem] = report
        for k, v in report.items():
            if k != "files":
                print(f"   {k}: {v}")

    with open(os.path.join(outdir, "settings_and_report.json"), "w") as f:
        json.dump(log, f, indent=2)
    print("Done. Results in", outdir)
    print("Check every *_QC.png (left = before with outlines, right = after):")
    print("  red = debris removed, orange = specks removed, blue = DAPI-positive area (nuclear markers kept inside), green = main region")


if __name__ == "__main__":
    main()
