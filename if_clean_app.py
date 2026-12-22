#!/usr/bin/env python3
"""
IF Cleaner - a small local app around if_clean_png.py.

    .venv/bin/python if_clean_app.py          (or double-click "IF Cleaner.command")

Opens http://127.0.0.1:8765 in your browser. Everything runs on this Mac; nothing is uploaded anywhere.
Drop the PNGs of one image (each channel + DAPI or merged_with_DAPI), check the roles, press Clean.
Results are also saved in the "results" folder next to this file.
"""
import base64, collections, io, json, os, re, sys, tempfile, threading, time, uuid, webbrowser, zipfile, datetime
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import if_clean_png as core  # noqa: E402
# OpenCV only after if_clean_png: inside the app it loads OpenCV's compiled module itself. Importing cv2 first
# loaded it a second time (another path), and then classes such as VideoWriter stopped working.
import cv2  # noqa: E402

VERSION = "1.0"                                      # raised by publish_if_cleaner.command
FROZEN = getattr(sys, "frozen", False)              # running as the packaged IF Cleaner.app
RESULTS = (Path.home() / "Documents" / "IF Cleaner results") if FROZEN else HERE / "results"
LAST_PING = [time.time()]
SERVER = [None]
UPDATER = [None]                                    # set by if_clean_start.py in the packaged app
RESTART = [False]
PORT = int(os.environ.get("IF_CLEAN_PORT", 8765))
LOCK = threading.Lock()


def safe(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "image"


def preview(img, maxside=1400):
    im = Image.fromarray(img)
    s = maxside / max(im.size)
    if s < 1:
        im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


COLORS = {"red": (1, 0, 0), "green": (0, 1, 0), "blue": (0, 0, 1), "magenta": (1, 0, 1),
          "cyan": (0, 1, 1), "yellow": (1, 1, 0), "grey": (1, 1, 1)}


def _png_url(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _to8(v):
    """One channel to 8 bit. 8-bit data is kept as it is (like a PNG); 16-bit / float data is scaled
    linearly so that the 0.1th percentile -> 0 and the 99.99th percentile -> 255."""
    v = np.asarray(v)
    if v.dtype == np.uint8:
        return v
    v = v.astype(np.float32)
    lo, hi = np.percentile(v, 0.1), np.percentile(v, 99.99)
    return (np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1) * 255).round().astype(np.uint8)


def _lut_color(lut):
    """Colour name of an ImageJ LUT (3 x 256), from its brightest entry."""
    try:
        c = np.asarray(lut, np.float32)[:, -1]
        c = c / max(c.max(), 1e-6)
        key = tuple(int(x > 0.5) for x in c)
        return {v: k for k, v in COLORS.items()}.get(key)
    except Exception:
        return None


def read_tif(raw):
    """Split a TIF into channels. Returns a list of {label, data (PNG data URL), color, rgb, note}.
    Handles single- and multi-channel, 8/16-bit/float, ImageJ hyperstacks (Z is max-projected,
    only the first time point is used) and coloured 8-bit RGB TIFs (kept as one coloured image)."""
    arr, axes, labels, luts = None, "", [], []
    try:
        import tifffile
        with tifffile.TiffFile(io.BytesIO(raw)) as tf:
            s = tf.series[0]
            arr, axes = s.asarray(), s.axes.upper()
            ij = tf.imagej_metadata or {}
            labels = list(ij.get("Labels") or [])
            luts = list(ij.get("LUTs") or [])
    except Exception:                                   # e.g. LZW-compressed: fall back to Pillow
        im = Image.open(io.BytesIO(raw))
        frames = []
        for i in range(getattr(im, "n_frames", 1)):
            im.seek(i)
            frames.append(np.array(im))
        arr = np.stack(frames) if len(frames) > 1 else frames[0]
        if arr.ndim == 3 and arr.shape[-1] in (3, 4) and arr.dtype == np.uint8 and len(frames) == 1:
            axes = "YXS"
        else:
            axes = "CYX" if arr.ndim == 3 else "YX"

    # coloured 8-bit RGB image: keep it as one image, like a PNG
    if "S" in axes and "C" not in axes and arr.dtype == np.uint8 and arr.shape[axes.index("S")] in (3, 4):
        while arr.ndim > 3:                              # extra Z / T: max / first
            ax = axes[0]
            arr = arr.max(0) if ax == "Z" else arr[0]
            axes = axes[1:]
        return [{"label": "", "data": _png_url(np.ascontiguousarray(arr[..., :3])), "color": "auto", "rgb": True,
                 "note": "8-bit RGB"}]

    axes = axes.replace("S", "C") if "C" not in axes else axes
    note = []
    for ax in list(axes):                                # reduce everything except C, Y, X
        if ax in "CYX":
            continue
        i = axes.index(ax)
        if ax == "Z" and arr.shape[i] > 1:              # keep the Z-stack (projected later, see open_file)
            continue
        else:
            if arr.shape[i] > 1:
                note.append(f"first {ax} only")
            arr = np.take(arr, 0, axis=i)
        axes = axes.replace(ax, "")
    if "Z" not in axes:
        arr, axes = arr[None], "Z" + axes
    if "C" not in axes:
        arr, axes = arr[None], "C" + axes
    arr = np.transpose(arr, [axes.index(a) for a in "CZYX"])     # C, Z, Y, X
    if arr.shape[0] > 12:
        raise ValueError(f"This TIF has {arr.shape[0]} planes. Save it as one channel per file or as a hyperstack (Fiji: Image > Hyperstacks).")
    if arr.dtype != np.uint8:
        note.append(f"{arr.dtype} scaled linearly to 8-bit")
    n = arr.shape[0]
    # ImageJ stores one label per plane, channel fastest (C1Z1, C2Z1, ... C1Z2 ...): the first n are the channels
    labs = labels[:n] if labels and len(labels) % n == 0 else [""] * n
    if len({str(x).strip() for x in labs}) < n:          # repeated / empty labels are not channel names
        labs = [""] * n
    out = []
    for i in range(n):
        col = _lut_color(luts[i]) if len(luts) == n else None
        out.append({"label": str(labs[i]).strip(), "color": col or "", "rgb": False, "note": ", ".join(note),
                    **({"stack": arr[i]} if arr.shape[1] > 1 else {"arr": arr[i, 0]})})
    return out


# ------------------------------------------------------------------ raw data kept in memory
CACHE = collections.OrderedDict()                       # ref -> uint16 channel (0-65535 = 0-255 in the cleaner)


def cache_put(u16):
    ref = uuid.uuid4().hex[:12]
    CACHE[ref] = u16
    while sum(v.nbytes for v in CACHE.values()) > 1_500_000_000 and len(CACHE) > 1:
        CACHE.popitem(last=False)                       # forget the oldest files first
    return ref


def _to16(v):
    """One raw channel -> uint16. 8-bit data is kept exactly (x257). 16-bit / float (raw microscope) data is
    lightly smoothed (Gaussian sigma 1 px, removes camera noise that the cleaner would take for specks) and
    scaled linearly like an auto display range: background (1st percentile) -> 0 and the bright cell level
    (99.9th percentile of a smoothed overview, so single hot pixels / junk do not set it) -> 65535."""
    v = np.asarray(v)
    if v.dtype == np.uint8:
        return v.astype(np.uint16) * 257
    v = cv2.GaussianBlur(v.astype(np.float32), (0, 0), 1.0)
    s = 512 / max(v.shape)
    small = cv2.resize(v, (max(1, int(v.shape[1] * s)), max(1, int(v.shape[0] * s))), interpolation=cv2.INTER_AREA) if s < 1 else v
    lo, hi = np.percentile(small, 1), np.percentile(small, 99.9)
    return (np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1) * 65535).round().astype(np.uint16)


def _thumb(u16, maxside=360):
    v = u16.astype(np.float32)
    s = maxside / max(v.shape)
    if s < 1:
        v = cv2.resize(v, (max(1, int(v.shape[1] * s)), max(1, int(v.shape[0] * s))), interpolation=cv2.INTER_AREA)
    hi = max(np.percentile(v, 99.8), 1)
    return _png_url((np.clip(v / hi, 0, 1) * 255).astype(np.uint8))


def _hex_color(h):
    try:
        h = h.strip().lstrip("#")
        rgb = np.array([int(h[i:i + 2], 16) for i in (len(h) - 6, len(h) - 4, len(h) - 2)], np.float32)
        key = tuple(int(x > 0.5 * rgb.max()) for x in rgb)
        return {v: k for k, v in COLORS.items()}.get(key)
    except Exception:
        return None


def _czi_zstd():
    """czifile (2019) cannot read Zstd-compressed CZIs (ZEN 3+: compression 5 = zstd0, 6 = zstd1) and silently
    returns zeros. Add both decoders, using imagecodecs. zstd1 has a small header; bit 0 of its chunk 1 says
    the 16-bit pixels were stored as all low bytes, then all high bytes."""
    import threading
    import imagecodecs
    import czifile.czifile as cz
    if getattr(cz, "_ifc_zstd", False):
        return
    tl = threading.local()

    def dec(buf, header):
        buf, hilo = bytes(buf), False
        if header:
            n = buf[0]
            if n >= 3 and buf[1] == 1:
                hilo = bool(buf[2] & 1)
            buf = buf[n:]
        out = np.frombuffer(imagecodecs.zstd_decode(buf), np.uint8)
        if hilo:
            h = out.size // 2
            out = np.stack([out[:h], out[h:]], 1).ravel()
        return out.view(tl.dtype)

    orig = cz.SubBlockSegment.data

    def data(self, *args, **kw):
        tl.dtype = np.dtype(self.directory_entry.dtype)
        return orig(self, *args, **kw)

    cz.SubBlockSegment.data = data
    cz.DECOMPRESS[5] = lambda b: dec(b, False)
    cz.DECOMPRESS[6] = lambda b: dec(b, True)
    cz.COMPRESSION.update({5: "Zstd0", 6: "Zstd1"})
    cz._ifc_zstd = True


def read_czi(path):
    """Zeiss .czi -> one entry per channel with its name, dye, emission wavelength and display colour.
    Z is max-projected, only the first time point / scene is used. Also returns the pixel size in um."""
    import czifile
    import xml.etree.ElementTree as ET
    _czi_zstd()
    with czifile.CziFile(path) as c:
        comp = {e.compression for e in c.filtered_subblock_directory}
        bad = comp - set(czifile.czifile.DECOMPRESS)
        if bad:
            raise ValueError(f"This CZI uses a compression IF Cleaner cannot read ({', '.join(str(czifile.czifile.COMPRESSION.get(x, x)) for x in bad)}). "
                             "In ZEN, save a copy without compression (or export as TIF) and add that.")
        arr, axes = c.asarray(), c.axes
        md = ET.fromstring(c.metadata())
    note = []
    for ax in list(axes):
        if ax in "CYX":
            continue
        i = axes.index(ax)
        if arr.shape[i] > 1:
            if ax == "Z":                                # keep the Z-stack (projected later, see open_file)
                continue
            elif ax == "0":                              # RGB camera sample axis
                arr = arr.max(i)
            else:
                note.append(f"first {'scene' if ax == 'S' else ax} of {arr.shape[i]}")
                arr = np.take(arr, 0, axis=i)
        else:
            arr = np.take(arr, 0, axis=i)
        axes = axes.replace(ax, "")
    if "Z" not in axes:
        arr, axes = arr[None], "Z" + axes
    if "C" not in axes:
        arr, axes = arr[None], "C" + axes
    arr = np.transpose(arr, [axes.index(a) for a in "CZYX"])     # C, Z, Y, X
    info = {}
    for ch in md.iter("Channel"):
        cid = ch.get("Id") or ""
        if not cid.startswith("Channel:"):
            continue
        d = info.setdefault(int(cid.split(":")[1]), {})
        for k, v in (("name", ch.get("Name")), ("dye", ch.findtext("DyeName") or ch.findtext("Fluor")),
                     ("color", ch.findtext("Color")), ("em", ch.findtext("EmissionWavelength"))):
            if v:
                d[k] = v
    um = zum = None
    for dd in md.iter("Distance"):
        if dd.get("Id") == "X" and dd.findtext("Value") and um is None:
            um = float(dd.findtext("Value")) * 1e6
        if dd.get("Id") == "Z" and dd.findtext("Value") and zum is None:
            zum = float(dd.findtext("Value")) * 1e6
    out = []
    for i in range(arr.shape[0]):
        d = info.get(i, {})
        name, dye = d.get("name", f"C{i + 1}"), d.get("dye", "")
        bf = bool(re.search(r"bright|^TL|ESID|PMT|transmi", name + " " + dye, re.I))
        em = None
        try:
            em = round(float(d["em"]))
        except Exception:
            pass
        out.append({"label": name, "dye": dye, "em": em, "bf": bf, "zstep": zum,
                    **({"stack": arr[i]} if arr.shape[1] > 1 else {"arr": arr[i, 0]}),
                    "color": _hex_color(d.get("color", "")) or "", "rgb": False,
                    "note": ", ".join(note + ([f"{um:.3f} um/px"] if um else []))})
    return out, um


def open_file(name, raw):
    """Read an uploaded TIF / CZI. Raw channels are kept in memory (ref) and only a small preview is sent back."""
    um = None
    if name.lower().endswith(".czi"):
        with tempfile.NamedTemporaryFile(suffix=".czi", delete=False) as tf:
            tf.write(raw)
            tmp = tf.name
        try:
            chans, um = read_czi(tmp)
        finally:
            os.unlink(tmp)
    else:
        chans = read_tif(raw)
    return _finish_open(chans, um)


def _finish_open(chans, um):
    """Z-stacks are kept (in memory, or on disk for VSI) and start as a max projection of all slices
    (VSI on disk: the middle slice, because reading every slice can take minutes); every channel is put in
    memory as uint16 and only a small preview is sent back."""
    stacks = [c for c in chans if "stack" in c]
    if stacks:
        lazy = isinstance(stacks[0]["stack"], LazyStack)
        nz = int(stacks[0]["stack"].shape[0])
        zum = stacks[0].get("zstep")
        mode, z0, z1 = ("slice", nz // 2, nz // 2) if lazy else ("max", 0, nz - 1)
        t0 = time.time()
        firsts = [zproject(c["stack"], mode, z0, z1) for c in stacks]
        per_read = (time.time() - t0) / len(stacks)
        sid = stack_put([c["stack"] for c in stacks], zum, refs=firsts, lazy=lazy)
        blocks = lazy and isinstance(stacks[0]["stack"].src, ImsSource)
        every = max(1, int(round(0.5 / zum))) if (lazy and not blocks and zum and zum < 0.5) else 1   # suggestion for thin slices
        for ci, (c, first) in enumerate(zip(stacks, firsts)):
            c.pop("stack")
            c["arr"] = first
            c["zs"] = {"sid": sid, "ci": ci, "nz": nz, "step": zum, "mode": mode, "z0": z0 + 1, "z1": z1 + 1,
                       "note": znote(mode, z0, z1, nz), "lazy": lazy, "every": every, "sec_per_read": round(per_read, 3),
                       "blocks": bool(blocks)}
            c["note"] = ", ".join(x for x in (c.get("note"), znote(mode, z0, z1, nz)) if x)
    for c in chans:
        c.pop("zstep", None)
        if "arr" in c:
            u = _to16(c.pop("arr"))
            c["ref"], c["data"], c["shape"] = cache_put(u), _thumb(u), list(u.shape)
            c["um"] = um
    return {"channels": chans, "um_per_px": um}


# ------------------------------------------------------------------ Z-stacks
STACKS = collections.OrderedDict()                      # sid -> {"chans": [Z x Y x X], "rng": [(lo, hi)], "step": um}


def stack_put(chans, step, refs=None, lazy=False):
    sid = uuid.uuid4().hex[:12]
    rng = []
    for i, st in enumerate(chans):                      # one display range per channel, from the max projection
        mp = (refs[i] if refs is not None else st.max(0)).astype(np.float32)
        s = 512 / max(mp.shape)
        small = cv2.resize(mp, (max(1, int(mp.shape[1] * s)), max(1, int(mp.shape[0] * s))), interpolation=cv2.INTER_AREA) if s < 1 else mp
        rng.append((float(np.percentile(small, 1)), float(max(np.percentile(small, 99.8), np.percentile(small, 1) + 1))))
    STACKS[sid] = {"chans": chans, "rng": rng, "step": step, "lazy": lazy}
    while len(STACKS) > 2 or (len(STACKS) > 1 and sum(x.nbytes for v in STACKS.values() for x in v["chans"]) > 2_500_000_000):
        STACKS.popitem(last=False)                      # forget the oldest stacks first
    return sid


class VsiSource:
    """An Olympus .vsi scene read with slideio; slices are read from disk when needed."""
    def __init__(self, path, scene):
        import slideio
        self.lock = threading.Lock()
        self.path, self.si = path, scene
        self.scene = slideio.open_slide(path, "VSI").get_scene(scene)
        self.w, self.h = int(self.scene.rect[2]), int(self.scene.rect[3])

    def read_many(self, cis, zs, size, progress=None, workers=3):
        """Slices zs of channels cis, at most `size` pixels on the long side -> Z x Y x X x C.
        All channels of a slice come in one read and a few slices are read at once (faster over the network)."""
        import slideio
        from concurrent.futures import ThreadPoolExecutor, as_completed
        k = min(1.0, size / max(self.w, self.h))
        sz = (max(1, int(round(self.w * k))), max(1, int(round(self.h * k))))
        tl = threading.local()

        def rd(z):
            if not hasattr(tl, "sc"):
                tl.sc = slideio.open_slide(self.path, "VSI").get_scene(self.si)
            a = tl.sc.read_block(rect=(0, 0, self.w, self.h), size=sz, channel_indices=[int(c) for c in cis],
                                 slices=(int(z), int(z) + 1))
            return np.asarray(a).reshape(sz[1], sz[0], len(cis))
        out, done = [None] * len(zs), 0
        with ThreadPoolExecutor(workers) as ex:
            futs = {ex.submit(rd, z): i for i, z in enumerate(zs)}
            for fu in as_completed(futs):
                out[futs[fu]] = fu.result()
                done += 1
                if progress:
                    progress(done / len(zs))
        return np.stack(out)

    def read(self, ci, z, size=None):
        if size:
            k = min(1.0, size / max(self.w, self.h))
            size = (max(1, int(self.w * k)), max(1, int(self.h * k)))
        with self.lock:
            a = self.scene.read_block(rect=(0, 0, self.w, self.h), size=size or (0, 0),
                                      channel_indices=[int(ci)], slices=(int(z), int(z) + 1))
        return np.squeeze(np.asarray(a))


def _ims_attr(attrs, k, default=None):
    """Imaris keeps attributes as arrays of single characters."""
    v = attrs.get(k)
    if v is None:
        return default
    if isinstance(v, np.ndarray) and v.dtype.kind == "S":
        v = b"".join(v.tolist())
    if isinstance(v, bytes):
        v = v.decode("utf-8", "replace")
    return v


class ImsSource:
    """An Imaris .ims file (HDF5). Images stay on disk. The file also holds smaller copies (resolution levels),
    which make previews and the 3D view fast. Pixels are stored in blocks of Z slices, so a whole block is
    read and kept for the next slices."""
    def __init__(self, path):
        import h5py
        self.lock = threading.Lock()
        self.path = path
        self.f = h5py.File(path, "r")
        ds = self.f["DataSet"]
        self.levels = []
        for r in sorted((k for k in ds.keys() if k.startswith("ResolutionLevel")), key=lambda k: int(k.split()[-1])):
            c0 = ds[r]["TimePoint 0"]["Channel 0"]
            sz = []
            for a, n in zip("ZYX", c0["Data"].shape):
                try:
                    sz.append(int(float(_ims_attr(c0.attrs, f"ImageSize{a}"))))
                except Exception:
                    sz.append(int(n))
            self.levels.append(tuple(sz))
        self.nz, self.h, self.w = self.levels[0]
        self.nch = len([k for k in ds["ResolutionLevel 0"]["TimePoint 0"].keys() if k.startswith("Channel")])
        self.nt = len([k for k in ds["ResolutionLevel 0"].keys() if k.startswith("TimePoint")])
        self.blk = collections.OrderedDict()

    def _data(self, ci, lev):
        return self.f[f"DataSet/ResolutionLevel {lev}/TimePoint 0/Channel {int(ci)}/Data"]

    def level_for(self, size):
        """The smallest stored copy that still has at least `size` pixels on its long side."""
        best = 0
        for i, (_, h, w) in enumerate(self.levels):
            if max(h, w) >= size:
                best = i
        return best

    def read(self, ci, z, size=None):
        lev = self.level_for(size) if size else 0
        nz, h, w = self.levels[lev]
        zz = min(nz - 1, int(z) * nz // self.nz)
        d = self._data(ci, lev)
        cz = (d.chunks or (1,))[0]
        b0 = zz // cz * cz
        key = (int(ci), lev, b0)
        with self.lock:
            if key not in self.blk:
                while len(self.blk) >= 2:               # a block at full size can be a few hundred MB
                    self.blk.popitem(last=False)
                self.blk[key] = d[b0:min(b0 + cz, nz), :h, :w]
            self.blk.move_to_end(key)
            v = self.blk[key][zz - b0]
        if size and max(v.shape) > size:
            k = size / max(v.shape)
            v = cv2.resize(v.astype(np.float32), (max(1, int(round(v.shape[1] * k))), max(1, int(round(v.shape[0] * k)))),
                           interpolation=cv2.INTER_AREA)
        return v

    def level_volume(self, ci, size):
        """A whole stored copy (Z x Y x X) with at least `size` pixels on the long side (for the 3D view)."""
        lev = self.level_for(size)
        nz, h, w = self.levels[lev]
        with self.lock:
            return self._data(ci, lev)[:nz, :h, :w]


def _ims_color(a):
    """Colour name from Imaris' channel colour ('r g b', or a colour table: its brightest entry)."""
    try:
        if (_ims_attr(a, "ColorMode") or "").strip() == "TableColor" and _ims_attr(a, "ColorTable"):
            v = np.array([float(x) for x in str(_ims_attr(a, "ColorTable")).split()], np.float32).reshape(-1, 3)
            rgb = v[int(np.argmax(v.sum(1)))]
        else:
            rgb = np.array([float(x) for x in str(_ims_attr(a, "Color")).split()[:3]], np.float32)
        if rgb.max() <= 0:
            return None
        key = tuple(int(x > 0.5 * rgb.max()) for x in rgb)
        return {v: k for k, v in COLORS.items()}.get(key)
    except Exception:
        return None


def open_ims(path):
    """Imaris .ims: channels with names and colours, pixel size from the image extent, Z kept on disk."""
    src = ImsSource(str(path))
    f = src.f
    img = f["DataSetInfo/Image"].attrs if "DataSetInfo/Image" in f else {}
    unit = str(_ims_attr(img, "Unit", "um") or "um").strip().lower()
    mul = {"um": 1.0, "µm": 1.0, "micron": 1.0, "nm": 1e-3, "mm": 1e3, "m": 1e6}.get(unit, 1.0)
    ext = []
    for i in range(3):
        try:
            ext.append(abs(float(_ims_attr(img, f"ExtMax{i}")) - float(_ims_attr(img, f"ExtMin{i}"))) * mul)
        except Exception:
            ext.append(None)
    um = ext[0] / src.w if ext[0] else None
    zum = ext[2] / src.nz if (ext[2] and src.nz > 1) else None
    note = []
    if src.nt > 1:
        note.append(f"first time point of {src.nt}")
    if um:
        note.append(f"{um:.3f} um/px")
    chans = []
    for i in range(src.nch):
        a = f[f"DataSetInfo/Channel {i}"].attrs if f"DataSetInfo/Channel {i}" in f else {}
        nm = str(_ims_attr(a, "Name", "") or "").strip() or f"C{i + 1}"
        em = _em_from_name(nm)
        if not em:
            try:
                em = round(float(_ims_attr(a, "LSMEmissionWavelength")))
            except Exception:
                em = None
        bf = bool(re.search(r"bright|^BF|\bTL\b|trans|DIC|phase", nm, re.I))
        col = "" if bf else (_ims_color(a) or {515: "green", 600: "red", 670: "magenta", 780: "magenta"}.get(em, ""))
        if col == "grey" or em == 455:
            col = ""
        c = {"label": nm, "dye": "", "em": em, "bf": bf, "color": col, "rgb": False, "note": ", ".join(note), "zstep": zum}
        if src.nz > 1:
            c["stack"] = LazyStack(src, i, src.nz)
        else:
            c["arr"] = src.read(i, 0)
        chans.append(c)
    return _finish_open(chans, um)


class LazyStack:
    """One channel of a Z-stack that stays on disk (VSI / IMS files can be 10 GB)."""
    nbytes = 0

    def __init__(self, src, ci, nz):
        self.src, self.ci, self.shape = src, ci, (int(nz), src.h, src.w)

    def slice(self, z, size=None):
        return self.src.read(self.ci, z, size)


def _zslice(st, z, size=None):
    if isinstance(st, LazyStack):
        return st.slice(z, size)
    v = st[z]
    if size and max(v.shape) > size:
        k = size / max(v.shape)
        v = cv2.resize(v.astype(np.float32), (max(1, int(v.shape[1] * k)), max(1, int(v.shape[0] * k))), interpolation=cv2.INTER_AREA)
    return v


def zproject(st, mode, z0, z1, every=1, progress=None, size=None):
    """st: Z x Y x X (array or LazyStack). mode 'max' / 'mean' over slices z0..z1 (0-based, inclusive), using
    every n-th slice, or 'slice' = slice z0. size: read / return at most this many pixels on the long side."""
    n = st.shape[0]
    z0, z1 = max(0, min(n - 1, int(z0))), max(0, min(n - 1, int(z1)))
    every = max(1, int(every or 1))
    if mode == "slice":
        return _zslice(st, z0, size)
    z0, z1 = min(z0, z1), max(z0, z1)
    if isinstance(st, np.ndarray) and not size:
        sub = st[z0:z1 + 1:every]
        return sub.mean(0, dtype=np.float32) if mode == "mean" else sub.max(0)
    zs = list(range(z0, z1 + 1, every))
    acc = None
    for i, z in enumerate(zs):
        v = _zslice(st, z, size).astype(np.float32)
        acc = v if acc is None else (acc + v if mode == "mean" else np.maximum(acc, v))
        if progress:
            progress((i + 1) / len(zs))
    return acc / len(zs) if mode == "mean" else acc


def _nth(k):
    return f"{k}{'th' if 10 <= k % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(k % 10, 'th')}"


def znote(mode, z0, z1, n, every=1):
    if mode == "slice":
        return f"single Z slice {int(z0) + 1} of {n}"
    z0, z1 = sorted((int(z0), int(z1)))
    every = max(1, int(every or 1))
    rng = f"all {n} Z slices" if (z0, z1) == (0, n - 1) else f"Z slices {z0 + 1}-{z1 + 1} of {n}"
    if every > 1:
        rng += f" (every {_nth(every)} slice, {len(range(z0, z1 + 1, every))} used)"
    return ("average of " if mode == "mean" else "max projection of ") + rng


# ------------------------------------------------------------------ background jobs (long VSI reads)
JOBS = {}


def start_job(fn):
    jid = uuid.uuid4().hex[:12]
    J = JOBS[jid] = {"progress": 0.0, "done": False}

    def run():
        try:
            J["result"] = fn(lambda f: J.__setitem__("progress", float(f)))
        except Exception as e:
            import traceback
            traceback.print_exc()
            J["error"] = f"{type(e).__name__}: {e}"
        J["done"] = True
    threading.Thread(target=run, daemon=True).start()
    return {"job": jid}


def job_status(p):
    J = JOBS.get(p.get("job"))
    if J is None:
        raise ValueError("This job is unknown (IF Cleaner was restarted).")
    if J["done"]:
        JOBS.pop(p["job"], None)
        if J.get("error"):
            raise ValueError(J["error"])
        return {"done": True, "result": J["result"]}
    return {"done": False, "progress": round(J["progress"], 3)}


def _stack(sid):
    if sid not in STACKS:
        raise ValueError("This Z-stack is no longer in memory (IF Cleaner was restarted or newer stacks were opened). Remove the file and add it again.")
    return STACKS[sid]


def zview(p):
    """Preview of one channel: a single slice or the projection, with a fixed display range for the whole stack."""
    S = _stack(p["sid"])
    st, (lo, hi) = S["chans"][int(p["ci"])], S["rng"][int(p["ci"])]
    mode, z0, z1, every = p.get("mode", "slice"), int(p.get("z0", 0)), int(p.get("z1", 0)), max(1, int(p.get("every") or 1))
    used = None
    if S.get("lazy") and mode != "slice":                # on disk: preview from at most 12 slices, small
        n = len(range(min(z0, z1), max(z0, z1) + 1, every))
        if n > 12:
            every = every * int(np.ceil(n / 12))
        used = len(range(min(z0, z1), max(z0, z1) + 1, every))
        v = zproject(st, mode, z0, z1, every, size=768).astype(np.float32)
    else:
        v = zproject(st, mode, z0, z1, every, size=1024).astype(np.float32)
    s = 1024 / max(v.shape)
    if s < 1:
        v = cv2.resize(v, (max(1, int(v.shape[1] * s)), max(1, int(v.shape[0] * s))), interpolation=cv2.INTER_AREA)
    return {"data": _png_url((np.clip((v - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)), "preview_slices": used}


def zapply(p):
    """Project every channel of a stack the chosen way and put the results in memory like freshly opened channels."""
    S = _stack(p["sid"])
    mode, z0, z1 = p.get("mode", "max"), int(p.get("z0", 0)), int(p.get("z1", 0))
    every = 1 if mode == "slice" else max(1, int(p.get("every") or 1))

    def work(progress=None):
        out, n = [], len(S["chans"])
        for ci, st in enumerate(S["chans"]):
            pr = (lambda f, ci=ci: progress((ci + f) / n)) if progress else None
            u = _to16(zproject(st, mode, z0, z1, every, progress=pr))
            out.append({"ci": ci, "ref": cache_put(u), "data": _thumb(u), "shape": list(u.shape),
                        "znote": znote(mode, z0, z1, st.shape[0], every)})
        return {"channels": out}
    return start_job(work) if S.get("lazy") else work()


# ------------------------------------------------------------------ 3D view: volumes, surfaces, snapshots, movies
VOLS = collections.OrderedDict()                        # vid -> {"chans": [D x H x W uint8], "um_xy", "um_z", "smooth"}


def _zgroups(n, d):
    """Split n slices into d nearly equal groups -> list of (start, end)."""
    e = np.linspace(0, n, d + 1).round().astype(int)
    return [(int(a), int(max(b, a + 1))) for a, b in zip(e[:-1], e[1:])]


def _fit_xy(a, oh, ow):
    if a.shape[0] == oh and a.shape[1] == ow:
        return a.astype(np.float32)
    return cv2.resize(a.astype(np.float32), (ow, oh), interpolation=cv2.INTER_AREA)


def _to8(a):
    """float volume -> uint8, stretched from the 0.5th to the 99.98th percentile (of a sample)."""
    s = a[::max(1, a.shape[0] // 64), ::3, ::3]
    lo, hi = float(np.percentile(s, 0.5)), float(np.percentile(s, 99.98))
    if hi <= lo:
        hi = lo + 1
    return np.clip((a - lo) * (255.0 / (hi - lo)) + 0.5, 0, 255).astype(np.uint8), (lo, hi)


def vol3d_make(p):
    """Build the 3D volume of some channels of a Z-stack: at most `size` pixels across, thin slices combined
    so a voxel is about as deep as it is wide, 8 bits per channel. Runs as a background job."""
    S = _stack(p["sid"])
    cis = [int(c) for c in (p.get("cis") or [])][:4]
    if not cis:
        raise ValueError("No channel to show in 3D.")
    size = int(min(1024, max(128, int(p.get("size") or 512))))
    um = float(p["um"]) if p.get("um") else None
    zum = S.get("step")
    st0 = S["chans"][cis[0]]
    nz, h, w = (int(x) for x in st0.shape)
    if nz < 2:
        raise ValueError("This image has only one Z slice.")
    k = min(1.0, size / max(h, w))
    oh, ow = max(1, int(round(h * k))), max(1, int(round(w * k)))
    uxy = (um or 1.0) / k                               # voxel width in um (1 = unknown)
    f = max(1, int(round(uxy / zum))) if zum else 1     # combine thin slices
    D = max(2, min(int(np.ceil(nz / f)), 400, max(2, int(120_000_000 / (oh * ow)))))
    groups = _zgroups(nz, D)
    src = getattr(st0, "src", None)

    def work(progress):
        t0 = time.time()
        vols = []
        how = ""
        if isinstance(src, ImsSource):                  # the file holds smaller copies: read a whole one
            for i, ci in enumerate(cis):
                a = src.level_volume(ci, size)
                g2 = _zgroups(a.shape[0], min(D, a.shape[0]))
                v = np.stack([_fit_xy(a[s:e].mean(0, dtype=np.float32), oh, ow) for s, e in g2])
                vols.append(v)
                progress((i + 1) / len(cis))
            how = f"from the {a.shape[2]} × {a.shape[1]} × {a.shape[0]} copy stored in the .ims file"
        elif isinstance(st0, LazyStack):                # VSI on disk: one slice from each group, all channels at once
            zs = [(s + e - 1) // 2 for s, e in groups]
            a = src.read_many(cis, zs, size, progress)
            for j in range(len(cis)):
                vols.append(np.stack([_fit_xy(a[i, :, :, j], oh, ow) for i in range(len(zs))]))
            how = f"every {_nth(max(1, round(nz / len(zs))))} slice read from disk" if len(zs) < nz else "all slices"
        else:                                           # in memory: average the slices of each group
            for i, ci in enumerate(cis):
                st = S["chans"][ci]
                vols.append(np.stack([_fit_xy(st[s:e].mean(0, dtype=np.float32) if e - s > 1 else st[s], oh, ow) for s, e in groups]))
                progress((i + 1) / len(cis))
            how = f"slices averaged in groups of {max(1, round(nz / D))}" if D < nz else "all slices"
        d = vols[0].shape[0]
        out, info = [], []
        for ci, v in zip(cis, vols):
            v8, rng = _to8(v)
            hist = np.bincount(v8[::2, ::2, ::2].ravel(), minlength=256).astype(np.float64)
            c = np.cumsum(hist) / max(hist.sum(), 1)
            lo, hi = int(np.searchsorted(c, 0.6)), int(np.searchsorted(c, 0.999))
            hi = max(hi, min(255, lo + 12))
            out.append(v8)
            info.append({"ci": ci, "hist": [round(float(x), 2) for x in np.log1p(hist)], "lo": lo, "hi": hi,
                         "raw_range": [round(rng[0], 1), round(rng[1], 1)]})
        uz = (zum * nz / d) if zum else uxy
        vid = uuid.uuid4().hex[:12]
        VOLS[vid] = {"chans": out, "um_xy": uxy, "um_z": uz, "smooth": {}, "z_known": bool(zum), "xy_known": bool(um)}
        while len(VOLS) > 2:
            VOLS.popitem(last=False)
        return {"vid": vid, "w": ow, "h": oh, "d": d, "um_xy": round(uxy, 4), "um_z": round(uz, 4),
                "z_known": bool(zum), "xy_known": bool(um), "nz": nz, "chans": info, "how": how,
                "seconds": round(time.time() - t0, 1)}
    return start_job(work)


def _otsu(v8, bright=True):
    """Otsu threshold. bright: Otsu again over what is above the first one (the bright part of the tissue,
    not tissue vs empty background) - a better start for surfaces of one stain."""
    h = np.bincount(v8[::2, ::2, ::2].ravel(), minlength=256).astype(np.float64)
    t = _otsu_h(h)
    if bright:
        h2 = h.copy()
        h2[:t] = 0
        t = max(t, _otsu_h(h2))
    return t


def _otsu_h(h):
    p = h / max(h.sum(), 1)
    w = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        b = (mu[-1] * w - mu) ** 2 / (w * (1 - w))
    b[~np.isfinite(b)] = 0
    return int(np.argmax(b))


def vol3d_data(q):
    """Bytes of one channel of a 3D volume. With smooth / thr: the channel prepared for a surface: smoothed,
    and pieces smaller than `min` um3 pushed under the threshold so they get no surface."""
    V = VOLS.get(q.get("vid"))
    if V is None:
        raise ValueError("This 3D volume is no longer in memory. Close the 3D view and open it again.")
    k = int(q.get("k", 0))
    a = V["chans"][k]
    if "smooth" not in q:
        return a.tobytes(), {}
    import scipy.ndimage as ndi
    t0 = time.time()
    sm_um = max(0.0, float(q.get("smooth") or 0))
    key = (k, round(sm_um, 2))
    sm = V["smooth"].get(key)
    if sm is None:
        if sm_um > 0:
            sig = (sm_um / V["um_z"], sm_um / V["um_xy"], sm_um / V["um_xy"])
            sm = np.clip(ndi.gaussian_filter(a.astype(np.float32), sig, truncate=2.5) + 0.5, 0, 255).astype(np.uint8)
        else:
            sm = a
        V["smooth"] = {kk: vv for kk, vv in V["smooth"].items() if kk[0] != k}   # keep one per channel
        V["smooth"][key] = sm
    otsu = _otsu(sm)
    thr = int(q["thr"]) if q.get("thr") not in (None, "", "auto") else otsu
    thr = max(1, min(255, thr))
    vox = V["um_xy"] ** 2 * V["um_z"]
    lab, n = ndi.label(sm >= thr)
    sizes = np.bincount(lab.ravel()) if n else np.zeros(1, np.int64)
    small = sizes * vox < float(q.get("min") or 0)
    if q.get("largest") in ("1", "true") and n > 1:     # only the biggest piece
        small = np.ones_like(small)
        small[int(np.argmax(sizes[1:])) + 1] = False
    small[0] = False
    out = sm
    if small.any():
        out = sm.copy()
        sel = small[lab]
        out[sel] = np.minimum(out[sel], thr - 1)
    keep = ~small
    keep[0] = False
    big = np.sort(sizes[keep])[::-1]
    info = {"otsu": otsu, "thr": thr, "pieces": int(keep.sum()), "removed": int(small.sum()),
            "volume_um3": round(float(big.sum() * vox), 1), "largest_um3": round(float(big[0] * vox), 1) if big.size else 0,
            "units_known": bool(V["xy_known"]), "seconds": round(time.time() - t0, 2)}
    return out.tobytes(), info


def _run3d(p):
    """Results folder for the 3D pictures and movies of one file (made at the first save)."""
    if p.get("run"):
        try:
            return p["run"], run_dir(p["run"])
        except ValueError:
            pass
    stem = safe(p.get("name") or "image")
    species = SPECIES.get(p.get("species"), "Human-chimp")
    run = f"{species}/{stem}_3D_{datetime.datetime.now():%Y%m%d-%H%M%S}"
    d = RESULTS / run
    d.mkdir(parents=True, exist_ok=True)
    return run, d


def _log3d(d, entry):
    """Everything about each picture / movie goes in 3d_views.json; the scale bar also in scale_bar.txt."""
    fj = d / "3d_views.json"
    try:
        L = json.loads(fj.read_text()) if fj.is_file() else []
    except Exception:
        L = []
    L.append({**entry, "if_cleaner_version": VERSION})
    fj.write_text(json.dumps(L, indent=1, ensure_ascii=False))
    sb = entry.get("scale_bar") or {}
    with open(d / "scale_bar.txt", "a", encoding="utf-8") as fh:
        if sb.get("um"):
            more = "; this is the length at the start of the movie, it follows the zoom" if entry.get("kind") == "movie" else ""
            fh.write(f"{entry['file']}: scale bar = {sb['um']} µm ({sb.get('px')} px long, {sb.get('thick')} px thick, {sb.get('color')}{more}); "
                     "valid for distances parallel to the screen (the 3D view has no perspective)\n")
        else:
            fh.write(f"{entry['file']}: no scale bar\n")


def save3d(p):
    run, d = _run3d(p)
    stem = safe(p.get("name") or "image")
    n = 1
    while (d / f"{stem}_3D_{n:02d}.png").exists():
        n += 1
    fn = f"{stem}_3D_{n:02d}.png"
    raw = base64.b64decode(str(p["png"]).split(",", 1)[1])
    Image.open(io.BytesIO(raw)).convert("RGB").save(d / fn)    # the browser's PNG has an (unused) alpha channel
    _log3d(d, {"file": fn, "kind": "snapshot", "saved": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}", **(p.get("view") or {})})
    return {"run": run, "folder": str(d), "file": fn}


MOVIES = {}


def movie_start(p):
    run, d = _run3d(p)
    stem = safe(p.get("name") or "image")
    n = 1
    while (d / f"{stem}_3D_movie_{n:02d}.mp4").exists():
        n += 1
    fn = f"{stem}_3D_movie_{n:02d}.mp4"
    w, h = max(16, int(p["w"]) // 2 * 2), max(16, int(p["h"]) // 2 * 2)   # H.264 needs even sizes
    fps = float(min(60, max(1, float(p.get("fps") or 24))))
    vw = cv2.VideoWriter(str(d / fn), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"avc1"), fps, (w, h))
    codec = "H.264"
    if not vw.isOpened():
        vw = cv2.VideoWriter(str(d / fn), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        codec = "MPEG-4"
    if not vw.isOpened():
        raise ValueError("Could not start the movie file.")
    mid = uuid.uuid4().hex[:12]
    MOVIES[mid] = {"vw": vw, "d": d, "run": run, "file": fn, "w": w, "h": h, "n": 0, "fps": fps, "codec": codec,
                   "view": p.get("view") or {}, "lock": threading.Lock()}
    return {"movie": mid, "run": run, "file": fn, "folder": str(d)}


def movie_frame(mid, raw, w=0, h=0):
    """One frame: raw RGBA pixels from the page (w x h), or an encoded picture."""
    M = MOVIES.get(mid)
    if M is None:
        raise ValueError("This movie was stopped.")
    if w > 0 and h > 0 and len(raw) == w * h * 4:
        img = np.ascontiguousarray(np.frombuffer(raw, np.uint8).reshape(h, w, 4)[:, :, 2::-1])   # RGBA -> BGR
    else:
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("A movie frame could not be read.")
    if img.shape[:2] != (M["h"], M["w"]):
        img = cv2.resize(img, (M["w"], M["h"]), interpolation=cv2.INTER_AREA)
    with M["lock"]:
        M["vw"].write(img)
        M["n"] += 1
    return {"frames": M["n"]}


def movie_end(p):
    M = MOVIES.pop(p.get("movie"), None)
    if M is None:
        return {"cancelled": True}
    with M["lock"]:
        M["vw"].release()
    path = M["d"] / M["file"]
    if p.get("cancel") or M["n"] == 0:
        try:
            path.unlink()
        except OSError:
            pass
        return {"cancelled": True}
    _log3d(M["d"], {"file": M["file"], "kind": "movie", "saved": f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
                    "frames": M["n"], "fps": M["fps"], "seconds": round(M["n"] / M["fps"], 2), "codec": M["codec"],
                    "size": [M["w"], M["h"]], **M["view"]})
    return {"run": M["run"], "folder": str(M["d"]), "file": M["file"], "frames": M["n"],
            "seconds": round(M["n"] / M["fps"], 1), "mb": round(path.stat().st_size / 1e6, 1)}


# ------------------------------------------------------------------ Olympus .vsi (read from disk, not uploaded)
def _em_from_name(n):
    n = n.upper()
    for pats, em in ((("DAPI", "HOECHST", "BFP", "405"), 455), (("GFP", "FITC", "488", "YFP", "CY2"), 515),
                     (("CY3", "TRITC", "RFP", "CHERRY", "568", "555", "561", "594", "RHOD", "TXRED", "TEXAS", "DSRED"), 600),
                     (("CY5", "647", "640", "633", "FAR"), 670), (("CY7", "750", "NIR"), 780)):
        if any(x in n for x in pats):
            return em
    return None


def choose_file(p):
    """Show the Mac's own file dialog (the page cannot see where a dropped file is on disk)."""
    import subprocess
    prompt = str(p.get("prompt") or "Choose an Olympus .vsi file").replace('"', "'")
    r = subprocess.run(["osascript", "-e", "activate", "-e", f'POSIX path of (choose file with prompt "{prompt}")'],
                       capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        return {"cancelled": True}
    return {"path": r.stdout.strip()}


def open_path(p):
    """Open a file straight from disk (VSI: the images are in the _name_ folder next to it, often many GB)."""
    path = Path(str(p.get("path") or "")).expanduser()
    if path.suffix.lower() not in (".vsi", ".ims"):
        raise ValueError("Only .vsi and .ims files are opened from disk. Add PNG / TIF / CZI files by dropping them on the page.")
    if not path.is_file():
        raise ValueError(f"File not found: {path}")
    if path.suffix.lower() == ".ims":
        return open_ims(path)
    folder = path.parent / f"_{path.stem}_"
    if not folder.is_dir():
        raise ValueError(f"The image folder “_{path.stem}_” is not next to the .vsi file. A .vsi file only points to "
                         "its images: keep (or copy) that folder in the same place as the .vsi file.")
    import slideio
    sl = slideio.open_slide(str(path), "VSI")
    if sl.num_scenes == 0:
        raise ValueError("This .vsi file has no images.")
    areas = [sl.get_scene(i).rect[2] * sl.get_scene(i).rect[3] for i in range(sl.num_scenes)]
    si = int(np.argmax(areas))
    sc = sl.get_scene(si)
    note = [f"image {si + 1} of {sl.num_scenes} in the file (the largest)"] if sl.num_scenes > 1 else []
    if sc.num_t_frames > 1:
        note.append(f"first time point of {sc.num_t_frames}")
    um = float(sc.resolution[0]) * 1e6 if sc.resolution and sc.resolution[0] > 0 else None
    zum = abs(float(sc.z_resolution)) * 1e6 if sc.z_resolution else None
    nz, nch = int(sc.num_z_slices), int(sc.num_channels)
    if um:
        note.append(f"{um:.3f} um/px")
    names = [sc.get_channel_name(i) or f"C{i + 1}" for i in range(nch)]
    dtypes = [str(sc.get_channel_data_type(i)) for i in range(nch)]
    src = VsiSource(str(path), si)
    if nch == 3 and all("uint8" in d for d in dtypes):  # colour camera picture (e.g. brightfield)
        a = np.asarray(sc.read_block(rect=sc.rect, slices=(nz // 2, nz // 2 + 1)))
        a = np.squeeze(a)[..., :3].astype(np.uint8)
        hsv = cv2.cvtColor(a, cv2.COLOR_RGB2HSV)
        return {"channels": [{"label": "", "data": _png_url(a), "color": "auto", "rgb": True,
                              "bf": bool(np.mean(hsv[..., 1]) < 40), "note": ", ".join(note + ["colour camera image"])}],
                "um_per_px": um}
    chans = []
    for i, nm in enumerate(names):
        em = _em_from_name(nm)
        bf = bool(re.search(r"bright|^BF|\bTL\b|trans|DIC|phase", nm, re.I))
        col = {455: "", 515: "green", 600: "red", 670: "magenta", 780: "magenta"}.get(em, "") if not bf else ""
        c = {"label": nm, "dye": "", "em": em, "bf": bf, "color": col, "rgb": False, "note": ", ".join(note), "zstep": zum}
        if nz > 1:
            c["stack"] = LazyStack(src, i, nz)
        else:
            c["arr"] = src.read(i, 0)
        chans.append(c)
    return _finish_open(chans, um)


SPECIES = {"human": "Human-chimp", "mouse": "Mouse"}


def _rgb(data_url):
    return np.array(Image.open(io.BytesIO(base64.b64decode(data_url.split(",", 1)[1]))).convert("RGB")).astype(np.float32)


def split_merged(payload):
    """Split a merged (composite) RGB image back into its channels, given the colour each channel has
    in the merge. If the DAPI image is given it is subtracted first (exactly, pixel by pixel); otherwise
    DAPI is solved for as one more channel (blue). Needs at most 3 unknown, distinct colours."""
    m = _rgb(payload["merged"])
    names = [c["name"] for c in payload["channels"]]
    cols = [COLORS[c["color"]] for c in payload["channels"]]
    if payload.get("dapi"):
        d = _rgb(payload["dapi"])
        if d.shape != m.shape:
            raise ValueError("The DAPI image and the merged image have different sizes.")
        res = m - d
    else:
        res = m
        names, cols = names + ["DAPI"], cols + [COLORS["blue"]]
    M = np.array(cols, np.float32).T                     # 3 x K
    if len(cols) > 3 or np.linalg.matrix_rank(M) < len(cols):
        raise ValueError("These colours cannot be told apart in an RGB image"
                         + ("" if payload.get("dapi") else " (DAPI counts as a blue channel)")
                         + ". Add the DAPI image as its own file first, or give each channel a different colour.")
    X = np.clip(res.reshape(-1, 3) @ np.linalg.pinv(M).T, 0, 255).reshape(m.shape[:2] + (len(cols),))
    bar = m.min(2) >= 240                                # white scale bar / text: keep it white in every channel
    sat = ((m >= 250).any(2) & ~bar).mean()
    out = []
    for i, n in enumerate(names):
        v = X[..., i].round().astype(np.uint8)
        v[bar] = 255
        out.append({"name": n, "color": [k for k, c in COLORS.items() if tuple(c) == tuple(cols[i])][0],
                    "data": _png_url(v), "note": f"split from merged image ({100 * sat:.1f}% saturated pixels)"})
    return {"channels": out}


def _parse_tf(st):
    """settings.transform -> dict, or None when nothing is rotated / flipped / cropped."""
    tf = st.get("transform") or {}
    tf = {"angle": (float(tf.get("angle") or 0) + 180) % 360 - 180, "flipx": bool(tf.get("flipx")),  # angle -180..180, + = clockwise
          "flipy": bool(tf.get("flipy")), "crop": tf.get("crop") or None}
    return tf if (tf["angle"] or tf["flipx"] or tf["flipy"] or tf["crop"]) else None


def _tf_report(tf, img):
    return {"rotation_deg_clockwise": tf["angle"], "flip_left_right": tf["flipx"], "flip_up_down": tf["flipy"],
            "crop_fraction_x0y0x1y1": tf["crop"], "output_size_px": list(img.shape[:2][::-1])}


def _file_tf(f, st):
    """Crop / rotation of one file of the payload: its own ("tf"), else the old one-for-all settings.transform."""
    return _parse_tf({"transform": f.get("tf")}) if "tf" in f else _parse_tf(st)


def _bc(f):
    """Display range (min, max) set in Brightness & contrast, on the 0-255 scale of the image as loaded, or None."""
    bc = f.get("bc")
    try:
        lo, hi = float(bc["lo"]), float(bc["hi"])
    except (TypeError, ValueError, KeyError):
        return None
    lo, hi = min(max(lo, -255.0), 254.0), min(max(hi, 1.0), 510.0)
    return (lo, hi) if hi - lo >= 1 else (lo, lo + 1.0)


def _apply_bc(v, r):
    lo, hi = r
    return np.clip((v - lo) / (hi - lo), 0, 1) * 255


def bc_base(payload):
    """Preview for Brightness & contrast: the channel on exactly the 0-255 scale the cleaner and the export use
    (no extra stretch), at most 1400 px."""
    if payload.get("ref") not in CACHE:
        raise ValueError("This file is no longer in memory. Remove it and add it again.")
    u = CACHE[payload["ref"]]
    v = u.astype(np.float32) / 257.0
    s = 1400 / max(v.shape)
    if s < 1:
        v = cv2.resize(v, (max(1, int(v.shape[1] * s)), max(1, int(v.shape[0] * s))), interpolation=cv2.INTER_AREA)
    return {"data": _png_url(np.clip(v.round(), 0, 255).astype(np.uint8)), "w": int(u.shape[1]), "h": int(u.shape[0])}


def _sb_style(st):
    """Scale bar thickness (pixels, None = auto) and colour from the settings."""
    try:
        th = float(st.get("scalebar_thick"))
        th = th if th > 0 else None
    except (TypeError, ValueError):
        th = None
    col = st.get("scalebar_color") or "white"
    return th, (col if col == "auto" or col in core.SCALEBAR_COLORS else "white")


def _own_gain(f):
    try:
        return min(max(float(f.get("gain") or 1), 0.05), 10.0)
    except (TypeError, ValueError):
        return 1.0


def _load_input(f):
    """One file of the payload as a 0-255 float array (2-D for raw channels, H x W x 3 for images)."""
    if f.get("ref"):
        if f["ref"] not in CACHE:
            raise ValueError(f"{f['name']} is no longer in memory (IF Cleaner was restarted). Remove it and add the file again.")
        return CACHE[f["ref"]].astype(np.float32) / 257.0
    return core._read_rgb(io.BytesIO(base64.b64decode(f["data"].split(",", 1)[1]))).astype(np.float32)


def export_job(payload):
    """Direct export: every image as it is (no cleaning, no merge) with the Z projection, each file's own
    crop / rotation and the scale bar applied, saved as PNG and put on one PowerPoint slide."""
    import if_clean_pptx
    from pptx.dml.color import RGBColor
    st = payload.get("settings", {})
    gain = float(st.get("brightness") or 1)
    bar_um = st.get("scalebar_um")
    bar_um = 50.0 if bar_um is None or str(bar_um).strip() == "" else float(bar_um)
    bar_th, bar_col = _sb_style(st)
    files = [f for f in payload["files"] if f["role"] != "ignore"]
    if not files:
        raise ValueError("Nothing to export: every image is set to Ignore.")
    src = lambda f: f.get("file") or payload.get("name") or "image"   # PNGs added one per channel = one sample
    multi = len({src(f) for f in files}) > 1
    panels, used, bars, rows, gains, tfs, ranges = [], set(), {}, {}, {}, {}, {}
    for f in files:
        v = _load_input(f)
        tf = _file_tf(f, st)                             # each file has its own crop / rotation
        if tf:
            v = core.transform_image(v, **tf)
        role, col = f["role"], COLORS.get(f.get("color"))
        own = _own_gain(f)
        fg = gain * own                                  # overall brightness x this channel's own
        rng = _bc(f)                                     # min / max from Brightness & contrast (replaces the gains)
        if role == "brightfield":                        # brightfield: only its own slider (the overall one is for stains)
            gr = v if v.ndim == 2 else v.mean(2)
            g = _apply_bc(gr, rng) if rng else np.clip(core.brightfield_layer(gr) * own, 0, 255)
            img, label = np.repeat(g[..., None], 3, 2), "BRIGHTFIELD"
            tcol = if_clean_pptx.label_rgb_for(img)
        else:
            if v.ndim == 2 or col:                       # one channel: shown in its colour
                c = np.array(col or (COLORS["blue"] if role == "dapi" and v.ndim == 3 else COLORS["grey"]), np.float32)
                g = v if v.ndim == 2 else v.max(2)
                img = (_apply_bc(g, rng) if rng else np.clip(g * fg, 0, 255))[..., None] * c
            else:                                        # coloured image (PNG / RGB TIF): as it is
                img = _apply_bc(v, rng) if rng else np.clip(v * fg, 0, 255)
                c = np.array(img.reshape(-1, 3)[img.reshape(-1, 3).max(1) > 60].mean(0) if (img.max(2) > 60).any() else (255, 255, 255))
            label = {"dapi": "DAPI", "merged": "MERGED"}.get(role) or (f.get("label") or f["name"]).upper()
            tcol = RGBColor(255, 255, 255) if role == "merged" else if_clean_pptx._text_rgb(c)
        img = np.clip(img, 0, 255).astype(np.uint8)
        L = core.scalebar_px(float(f["um"]), bar_um) if f.get("um") else 0
        if L:
            img = core.add_scalebar(img, L, bar_th, bar_col)
            bars[f["name"]] = {"um_per_px": float(f["um"]), "bar_px": L,
                               "thickness_px": core.scalebar_thickness(img.shape[0], bar_th), "color": bar_col}
        stem_ = re.sub(r"\.(czi|tiff?|png|jpe?g|vsi)$", "", src(f), flags=re.I)
        short = label                                    # label on the slide when there is one row per file
        if multi:
            label = stem_ if role == "brightfield" else f"{stem_} · {label}"
        key = f"{stem_} · {short}" if multi else short
        if rng:
            ranges[key] = [round(rng[0], 1), round(rng[1], 1)]
        elif abs(own - 1) > 1e-6:
            gains[key] = round(own, 2)
        if tf:
            tfs[key] = (tf, img.shape)
        fn = safe(label) or "image"
        while fn in used:
            fn += "_2"
        used.add(fn)
        panels.append((label, img, tcol, fn, f))
        rows.setdefault(stem_, []).append((short, img, tcol))

    stem = safe(payload.get("name") or "image")
    species = SPECIES.get(payload.get("species"), "Human-chimp")
    run = f"{species}/{stem}_export_{datetime.datetime.now():%Y%m%d-%H%M%S}"
    d = RESULTS / run
    d.mkdir(parents=True, exist_ok=True)
    saved = []
    for label, img, _, fn, _ in panels:
        Image.fromarray(img).save(d / f"{fn}.png")
        saved.append({"name": label, "file": f"{fn}.png", "preview": preview(img, 1200)})
    report = {"mode": "direct export: images as they are, not cleaned and not merged",
              "files": {f["name"]: f["role"] + (f" ({f.get('label')})" if f["role"] in ("nuclear", "membrane") else "")
                        + (f" [{f['note']}]" if f.get("note") else "") for f in files},
              "brightness": gain}
    if gains:
        report["channel_brightness"] = gains
    if ranges:
        report["display_range"] = ranges
    if bars:
        report["scale_bar_um"] = bar_um
        report["scale_bar_thickness"] = "auto" if bar_th is None else bar_th
        report["scale_bar_color"] = bar_col
        report["scale_bars"] = bars
        (d / "scale_bar.txt").write_text("\n".join(f"{n}: scale bar = {bar_um:g} \u00b5m ({b['bar_px']} px at {b['um_per_px']:.4f} \u00b5m/px), "
                                                   f"{b['thickness_px']} px thick, {b['color']}"
                                                   for n, b in bars.items()) + "\n", encoding="utf-8")
    zn = sorted({f["znote"] for f in files if f.get("znote")})
    if zn:
        report["z_projection"] = "; ".join(zn)
    if tfs:
        reps = {k: _tf_report(t, np.empty(s[:2], np.uint8)) for k, (t, s) in tfs.items()}
        same = len(tfs) == len(panels) and len({json.dumps(r, sort_keys=True) for r in reps.values()}) == 1
        if same:                                         # one crop / rotation for everything
            report["transform"] = next(iter(reps.values()))
        else:                                            # cropped / rotated file by file
            report["transforms"] = reps
    notes = [run, "Direct export with IF Cleaner: images as they are (not cleaned)."]
    if bars:
        notes.append(f"Scale bar = {bar_um:g} \u00b5m.")
    pptx_file = f"{stem}_slide.pptx"
    groups = list(rows.items()) if multi and any(len(g) > 1 for g in rows.values()) else None   # one row per file
    if_clean_pptx.make_export_slide(str(d / pptx_file), [(l, im, c) for l, im, c, _, _ in panels], "\n".join(notes), groups)
    with open(d / "settings_and_report.json", "w") as fh:
        json.dump({"if_cleaner_version": VERSION, "run": run, "settings": st, "report": report}, fh, indent=2, default=str)
    return {"run": run, "folder": str(d), "report": report, "images": saved, "pptx": pptx_file, "export": True}


def run_job(payload):
    files, nuclear, membrane, colors, um, order, chan_gain = {}, [], [], {}, None, [], {}
    used, bf_gain, bf_range, tfs, chan_range = set(), 1.0, None, set(), {}
    st = payload.get("settings", {})
    for f in payload["files"]:
        role = f["role"]
        if role == "ignore":
            continue
        tfs.add(json.dumps(_file_tf(f, st), sort_keys=True))
        if f.get("ref"):
            if f["ref"] not in CACHE:
                raise ValueError(f"{f['name']} is no longer in memory (IF Cleaner was restarted). Remove it and add the file again.")
            data = CACHE[f["ref"]].astype(np.float32) / 257.0
            if f.get("um"):
                um = float(f["um"])
        else:
            data = io.BytesIO(base64.b64decode(f["data"].split(",", 1)[1]))
        key = None
        if role == "dapi":
            files["DAPI"] = data
            key = "DAPI"
        elif role == "merged":
            files["merged"] = data
        elif role == "brightfield":
            files["BF"] = data
            bf_gain = _own_gain(f)
            bf_range = _bc(f)
        else:
            label = safe(f.get("label") or f["name"]).upper()
            while label in used or label in ("DAPI", "MERGED"):
                label += "_2"
            used.add(label)
            files[label] = data
            key = label
            (nuclear if role == "nuclear" else membrane).append(label)
            order.append(label)
        if key and f.get("color") in COLORS:
            colors[key] = COLORS[f["color"]]
        if key:
            chan_gain[key] = _own_gain(f)
            if _bc(f):
                chan_range[key] = _bc(f)
    if not nuclear and not membrane and "DAPI" not in files:
        raise ValueError("Mark at least one image as Nuclear stain, Membrane stain or DAPI.")
    if len(tfs) > 1:                                    # the channels of one sample must stay on top of each other
        raise ValueError("Crop / rotate is different between the images of this sample, so they would not line up. "
                         "Open Crop / rotate on one of them and press “Apply to all files” (or set the other files to Ignore).")

    a = core.build_parser().parse_args(["."])
    tf = json.loads(next(iter(tfs))) if tfs else None
    if tf:                                              # same crop / rotation for every image
        shapes = set()
        for k, v in list(files.items()):
            arr = v if isinstance(v, np.ndarray) else core._read_rgb(v)
            shapes.add(arr.shape[:2])
            files[k] = core.transform_image(arr, **tf)
        if len(shapes) > 1:
            raise ValueError("Crop / rotate needs all images to have the same size.")
    a.nucleus = st.get("nucleus") or "auto"
    for k in ("dapi_threshold", "debris_dapi", "bg_radius", "region_threshold", "gamma", "brightness"):
        if k in st and st[k] is not None:
            setattr(a, k, float(st[k]))
    a.chan_gain = chan_gain
    a.bf_gain = bf_gain
    a.chan_range = chan_range
    a.bf_range = bf_range
    a.gate = bool(st.get("gate", True))
    a.nuclear_dots = bool(st.get("nuclear_dots", False))
    a.um_per_px = um
    if st.get("scalebar_um") is not None and str(st.get("scalebar_um")).strip() != "":
        a.scalebar_um = float(st["scalebar_um"])
    a.scalebar_thickness, a.scalebar_color = _sb_style(st)
    if st.get("bf_dim") is not None:
        a.bf_dim = float(st["bf_dim"])
    a.debris = bool(st.get("debris", True))
    if not st.get("background", True):
        a.bg_radius = 0
    mr = st.get("main_region") or []
    mr = [mr] if isinstance(mr, str) else mr
    a.main_region = [str(x).upper() for x in mr if x] or None   # one or more channels

    with LOCK:                                         # one job at a time (memory)
        t0 = time.time()
        images, out, report = core.process_set(files, nuclear, membrane, a, colors)
        secs = time.time() - t0

    stem = safe(payload.get("name") or "image")
    species = SPECIES.get(payload.get("species"), "Human-chimp")
    run = f"{species}/{stem}_{datetime.datetime.now():%Y%m%d-%H%M%S}"
    d = RESULTS / run
    d.mkdir(parents=True, exist_ok=True)
    saved = []
    for name, img in images.items():
        fn = f"{stem}_{name}.png"
        Image.fromarray(img).save(d / fn)
        saved.append({"name": name, "file": fn, "preview": preview(img, 1800 if name == "QC" else 1200)})
    try:
        core.save_tif(d / f"{stem}_clean_channels.tif", out)
    except ImportError:
        pass
    settings = {k: v for k, v in vars(a).items() if k not in ("folder", "out")}
    pptx_file = None
    if st.get("pptx"):
        import if_clean_pptx
        pptx_file = f"{stem}_slide.pptx"
        if_clean_pptx.make_slide(str(d / pptx_file), images, report, order, title=run)
    zn = sorted({f["znote"] for f in payload["files"] if f.get("znote") and f["role"] != "ignore"})
    if zn:
        report["z_projection"] = "; ".join(zn)
        if any(f.get("zstep") for f in payload["files"]):
            report["z_step_um"] = next(f["zstep"] for f in payload["files"] if f.get("zstep"))
    if tf:
        report["transform"] = _tf_report(tf, next(v for k, v in images.items() if k != "QC"))
    report = json.loads(json.dumps(report, default=str))
    report["files"] = {f["name"]: f["role"] + ("" if f["role"] in ("dapi", "merged", "ignore", "brightfield") else f" ({f.get('label')})")
                       + (f", colour {f['color']}" if f.get("color") in COLORS else "")
                       + (f" [{f['note']}]" if f.get("note") else "")
                       for f in payload["files"]}
    if report.get("scale_bar_um"):
        (d / "scale_bar.txt").write_text(
            f"Scale bar on every PNG in this folder = {report['scale_bar_um']:g} \u00b5m "
            f"({report['scale_bar_px']} px at {report['pixel_size_um']:.4f} \u00b5m/px), "
            f"{report.get('scale_bar_thickness_px')} px thick, {report.get('scale_bar_color', 'white')}\n", encoding="utf-8")
    with open(d / "settings_and_report.json", "w") as fh:
        json.dump({"if_cleaner_version": VERSION, "run": run, "stem": stem, "order": order, "settings": settings, "report": report}, fh, indent=2)
    return {"run": run, "folder": str(d), "seconds": round(secs, 1), "report": report, "images": saved, "pptx": pptx_file}


def run_dir(run):
    """'Species/folder' of a results run -> its folder (only folders inside RESULTS)."""
    m = re.match(r"^((?:Mouse|Human-chimp)/)?([A-Za-z0-9._-]+)$", str(run or ""))
    if not m:
        raise ValueError("Unknown results folder.")
    base = (RESULTS / m.group(1)).resolve() if m.group(1) else RESULTS.resolve()
    d = (base / m.group(2)).resolve()
    if d.parent != base or not d.is_dir():
        raise ValueError("This results folder no longer exists.")
    return d


def make_pptx_later(p):
    """Make the PowerPoint slide for a finished clean from its saved PNGs (when the box was not ticked)."""
    import if_clean_pptx
    d = run_dir(p.get("run"))
    meta = json.loads((d / "settings_and_report.json").read_text())
    if "stem" not in meta:
        raise ValueError("This run is too old to make a slide from. Clean it again with the PowerPoint box ticked.")
    stem, fn = meta["stem"], f"{meta['stem']}_slide.pptx"
    images = {f.name[len(stem) + 1:-4]: np.array(Image.open(f).convert("RGB"))
              for f in d.glob("*.png") if f.name.startswith(stem + "_")}
    images.pop("QC", None)
    with LOCK:
        if_clean_pptx.make_slide(str(d / fn), images, meta["report"], meta.get("order") or [], title=meta["run"])
    return {"pptx": fn}


def reveal(p):
    """Open the results folder in Finder."""
    import subprocess
    d = run_dir(p.get("run"))
    subprocess.Popen(["open", str(d)] if sys.platform == "darwin" else ["explorer", str(d)])
    return {}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send(self, code, body, ctype="application/json", extra=None):
        if isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/ping":
            LAST_PING[0] = time.time()
            return self.send(200, "{}")
        if self.path == "/update":                      # version in use, and whether a newer one is ready
            return self.send(200, json.dumps(UPDATER[0].info() if UPDATER[0] else {"version": VERSION}))
        if self.path in ("/", "/index.html"):
            return self.send(200, PAGE, "text/html; charset=utf-8")
        if self.path.startswith("/vol3d?"):                # one channel of a 3D volume, as raw bytes
            try:
                from urllib.parse import urlparse, parse_qs
                q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
                body, info = vol3d_data(q)
                return self.send(200, body, "application/octet-stream", {"X-Info": json.dumps(info), "Cache-Control": "no-store"})
            except Exception as e:
                import traceback
                traceback.print_exc()
                return self.send(400, json.dumps({"error": f"{type(e).__name__}: {e}"}))
        m = re.match(r"^/(file|zip)/((?:Mouse|Human-chimp)/)?([A-Za-z0-9._-]+)(?:/([A-Za-z0-9._-]+))?$", self.path)
        if m:
            kind, sp, run, fn = m.groups()
            base = (RESULTS / sp).resolve() if sp else RESULTS.resolve()
            d = (base / run).resolve()
            if d.parent != base or not d.is_dir():
                return self.send(404, "not found", "text/plain")
            if kind == "file" and fn:
                p = d / fn
                if p.is_file():
                    ctype = "image/png" if fn.endswith(".png") else "video/mp4" if fn.endswith(".mp4") else "application/octet-stream"
                    return self.send(200, p.read_bytes(), ctype,
                                     {"Content-Disposition": f'attachment; filename="{fn}"'})
            if kind == "zip":                           # /zip/<run> = everything, /zip/<run>/pictures = PNGs only
                pics = fn == "pictures"
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED if pics else zipfile.ZIP_DEFLATED) as z:
                    for p in sorted(d.iterdir()):
                        if p.is_file() and (not pics or (p.suffix == ".png" and not p.name.endswith("_QC.png"))):
                            z.write(p, p.name)
                return self.send(200, buf.getvalue(), "application/zip",
                                 {"Content-Disposition": f'attachment; filename="{run}{"_pictures" if pics else ""}.zip"'})
        self.send(404, "not found", "text/plain")

    def do_POST(self):
        if self.path in ("/quit", "/restart"):
            if self.path == "/restart":
                if not UPDATER[0]:
                    return self.send(400, json.dumps({"error": "Only the installed app can restart itself."}))
                if LOCK.locked() or MOVIES or any(not J["done"] for J in JOBS.values()):
                    return self.send(409, json.dumps({"error": "IF Cleaner is still working. Wait until it is done, then try again."}))
                RESTART[0] = True
            self.send(200, "{}")
            threading.Thread(target=SERVER[0].shutdown, daemon=True).start()
            return
        if self.path.startswith("/open"):
            try:
                from urllib.parse import urlparse, parse_qs, unquote
                name = unquote(parse_qs(urlparse(self.path).query).get("name", ["image.tif"])[0])
                raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                return self.send(200, json.dumps(open_file(name, raw)))
            except Exception as e:
                import traceback
                traceback.print_exc()
                return self.send(400, json.dumps({"error": f"{type(e).__name__}: {e}"}))
        if self.path.startswith("/movie3d/frame?"):         # one movie frame: raw RGBA pixels (or an encoded image)
            try:
                from urllib.parse import urlparse, parse_qs
                q = parse_qs(urlparse(self.path).query)
                raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                return self.send(200, json.dumps(movie_frame(q.get("movie", [""])[0], raw,
                                                             int(q.get("w", ["0"])[0]), int(q.get("h", ["0"])[0]))))
            except Exception as e:
                return self.send(400, json.dumps({"error": f"{type(e).__name__}: {e}"}))
        if self.path not in ("/run", "/export", "/tif", "/split", "/preview", "/bcbase", "/zview", "/zapply", "/makepptx", "/reveal",
                             "/choose", "/vsiopen", "/job", "/vol3d", "/save3d", "/movie3d/start", "/movie3d/end"):
            return self.send(404, "{}")
        try:
            n = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(n))
            if self.path == "/tif":
                res = open_file("image.tif", base64.b64decode(payload["data"].split(",", 1)[1]))
            elif self.path == "/split":
                res = split_merged(payload)
            elif self.path == "/export":
                with LOCK:
                    res = export_job(payload)
            elif self.path == "/choose":
                res = choose_file(payload)
            elif self.path == "/vsiopen":
                res = open_path(payload)
            elif self.path == "/job":
                res = job_status(payload)
            elif self.path == "/makepptx":
                res = make_pptx_later(payload)
            elif self.path == "/reveal":
                res = reveal(payload)
            elif self.path == "/zview":
                res = zview(payload)
            elif self.path == "/zapply":
                res = zapply(payload)
            elif self.path == "/vol3d":
                res = vol3d_make(payload)
            elif self.path == "/save3d":
                res = save3d(payload)
            elif self.path == "/movie3d/start":
                res = movie_start(payload)
            elif self.path == "/movie3d/end":
                res = movie_end(payload)
            elif self.path == "/bcbase":                 # preview for Brightness & contrast (exact 0-255 scale)
                res = bc_base(payload)
            elif self.path == "/preview":                # larger preview of a raw channel for crop / rotate
                if payload.get("ref") not in CACHE:
                    raise ValueError("This file is no longer in memory. Remove it and add it again.")
                u = CACHE[payload["ref"]]
                res = {"data": _thumb(u, 1400), "w": int(u.shape[1]), "h": int(u.shape[0])}
            else:
                res = run_job(payload)
            self.send(200, json.dumps(res))
        except Exception as e:                          # show the problem in the page
            import traceback
            traceback.print_exc()
            self.send(400, json.dumps({"error": f"{type(e).__name__}: {e}"}))


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>IF Cleaner</title>
<style>
:root{--bg:#f3f4f8;--card:#fff;--ink:#141824;--ink2:#3b4254;--mute:#697184;--line:#e4e7ee;--line2:#d3d8e2;--acc:#5b4ff5;--acc3:#4a3fe0;--acc2:#efeefe;--ok:#0f9d66;--ok2:#e6f6ef;--bad:#cf3a30;--bad2:#fdeceb;
  --sh:0 1px 2px rgba(16,24,40,.04),0 6px 20px rgba(16,24,40,.05);--r:16px;color-scheme:light}
@media (prefers-color-scheme:dark){:root{--bg:#0e1016;--card:#171a22;--ink:#eceef3;--ink2:#c5cad5;--mute:#8e96a7;--line:#252a35;--line2:#343a49;--acc:#8a82ff;--acc3:#a29cff;--acc2:#24224a;--ok:#41d295;--ok2:#11301f;--bad:#ff7b72;--bad2:#3a1c1b;--sh:none;color-scheme:dark}}
*{box-sizing:border-box}[hidden]{display:none!important}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 -apple-system,BlinkMacSystemFont,"SF Pro Text","Segoe UI",Roboto,sans-serif;-webkit-font-smoothing:antialiased}
a{color:var(--acc)}
code{font:12px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace;background:var(--acc2);color:var(--ink2);padding:1px 5px;border-radius:5px}
/* header */
#ver{margin-left:6px;color:inherit;text-decoration:none}#ver::before{content:"· "}#ver:hover{text-decoration:underline}
#upbar{background:var(--acc2);border-bottom:1px solid var(--line)}
.upin{max-width:1240px;margin:0 auto;padding:9px 24px;display:flex;align-items:center;gap:12px;flex-wrap:wrap;font-size:13.5px;color:var(--ink2)}
.upin #uptx{flex:1 1 320px}.upin a.btn2{text-decoration:none}
header{position:sticky;top:0;z-index:5;background:color-mix(in srgb,var(--card) 88%,transparent);backdrop-filter:saturate(1.6) blur(12px);-webkit-backdrop-filter:saturate(1.6) blur(12px);border-bottom:1px solid var(--line)}
.hin{max-width:1240px;margin:0 auto;padding:12px 24px;display:flex;align-items:center;gap:14px;flex-wrap:wrap}
.brand{display:flex;align-items:center;gap:12px;min-width:0}
.brand svg{width:36px;height:36px;flex:none;border-radius:10px;box-shadow:0 4px 12px rgba(91,79,245,.3)}
.brand h1{font-size:18px;line-height:1.15;margin:0;letter-spacing:-.01em}
.brand span{display:block;color:var(--mute);font-size:12.5px}
.hright{margin-left:auto;display:flex;align-items:center;gap:10px}
#quit{display:inline-flex;align-items:center;gap:6px}
#quit svg{width:16px;height:16px}
/* layout */
main{max-width:1240px;margin:0 auto;padding:22px 24px 40px;display:grid;grid-template-columns:minmax(0,1fr) 340px;gap:20px;align-items:start}
@media (max-width:960px){main{grid-template-columns:1fr;padding:16px}}
.side{display:flex;flex-direction:column;gap:20px}
.card{background:var(--card);border:1px solid var(--line);border-radius:var(--r);padding:20px;box-shadow:var(--sh)}
.chead{display:flex;align-items:center;gap:12px;margin-bottom:16px}
.chead h2{margin:0}
.chead .sub{margin:1px 0 0;color:var(--mute);font-size:13px}
.num{width:30px;height:30px;border-radius:50%;background:var(--acc2);color:var(--acc);font-weight:700;font-size:14px;display:grid;place-items:center;flex:none}
.num svg{width:16px;height:16px}
.num.ok{background:var(--ok2);color:var(--ok)}
h2{font-size:16px;margin:0 0 10px;letter-spacing:-.01em}
.rhead{display:flex;align-items:center;gap:12px;justify-content:space-between;margin-bottom:12px}.rhead h2{margin:0}
.hint{color:var(--mute);font-size:12.5px;margin:4px 0 0;line-height:1.45}
.mute{color:var(--mute);font-weight:400}
/* drop zone */
#drop{border:1.5px dashed var(--line2);border-radius:14px;padding:30px 20px;text-align:center;color:var(--mute);cursor:pointer;transition:border-color .15s,background .15s;
  background:linear-gradient(180deg,var(--acc2),transparent 160%);display:flex;flex-direction:column;align-items:center;gap:10px}
#drop:hover{border-color:var(--acc)}
#drop.over{border-color:var(--acc);background:var(--acc2);color:var(--ink)}
#drop .dicon{width:52px;height:52px;border-radius:50%;background:var(--card);display:grid;place-items:center;color:var(--acc);box-shadow:var(--sh);border:1px solid var(--line)}
#drop .dicon svg{width:24px;height:24px}
#drop b{color:var(--ink);font-size:16px}
.fmts{display:flex;gap:6px;justify-content:center;flex-wrap:wrap;margin-top:2px}
.fmts span{font-size:11.5px;font-weight:600;letter-spacing:.04em;padding:3px 9px;border-radius:999px;background:var(--card);border:1px solid var(--line);color:var(--ink2)}
#drop small{font-size:12.5px;max-width:520px}
#drop.compact{flex-direction:row;padding:12px 16px;justify-content:flex-start;text-align:left;gap:12px}
#drop.compact .dicon{width:36px;height:36px}#drop.compact .dicon svg{width:18px;height:18px}
#drop.compact b{font-size:14.5px}
#drop.compact .fmts,#drop.compact small{display:none}
.vsiline{display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin:10px 2px 0;font-size:12.5px;color:var(--mute)}
.vsiline svg{width:15px;height:15px;color:var(--acc)}
/* file list */
.flist{margin-top:16px;display:flex;flex-direction:column;gap:12px}
.fgroup{border:1px solid var(--line);border-radius:14px;overflow:hidden;background:var(--card)}
.fhead{display:flex;align-items:center;gap:12px;padding:10px 12px 10px 14px;background:color-mix(in srgb,var(--acc2) 55%,var(--card));border-bottom:1px solid var(--line)}
.fhead .ficon{width:32px;height:32px;border-radius:9px;background:var(--card);display:grid;place-items:center;color:var(--acc);flex:none;border:1px solid var(--line)}
.fhead .ficon svg{width:17px;height:17px}
.fname{min-width:0;flex:1}
.fname b{display:block;font-size:14px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.meta{display:flex;gap:6px;flex-wrap:wrap;margin-top:3px}
.meta i{font-style:normal;font-size:11.5px;color:var(--ink2);background:var(--card);border:1px solid var(--line);border-radius:999px;padding:1px 8px}
.frow{display:grid;grid-template-columns:56px minmax(120px,1fr) auto 32px;gap:14px;align-items:center;padding:10px 12px 10px 14px}
.frow+.frow{border-top:1px solid var(--line)}
.frow.off img.thumb,.frow.off .fmain{opacity:.45}
img.thumb{width:56px;height:56px;object-fit:cover;border-radius:10px;background:#000;display:block;box-shadow:0 0 0 2px var(--card),0 0 0 4px var(--ring,var(--line2))}
.fmain{min-width:0}
.fmain b{display:block;font-size:14px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.fmain small{display:block;color:var(--mute);font-size:12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.fctl{display:flex;gap:10px;align-items:flex-end}
.fld{display:flex;flex-direction:column;gap:3px;margin:0}
.fld>span{font-size:10.5px;font-weight:600;color:var(--mute);text-transform:uppercase;letter-spacing:.06em}
.f-role{width:158px}.f-name{width:118px}.f-col{width:138px}
.colsel{position:relative;display:block}
.colsel .sw{position:absolute;left:9px;top:50%;transform:translateY(-50%);margin:0;pointer-events:none}
.colsel select{padding-left:30px}
@media (max-width:760px){.frow{grid-template-columns:56px 1fr 32px}.fctl{grid-column:1/-1;flex-wrap:wrap}}
.iconbtn{width:32px;height:32px;padding:0;border-radius:9px;background:transparent;color:var(--mute);display:grid;place-items:center}
.iconbtn:hover{background:var(--bad2);color:var(--bad)}
.iconbtn svg{width:16px;height:16px}
/* form controls */
select,input[type=text],input[type=number]{font:inherit;font-size:13.5px;padding:7px 9px;border:1px solid var(--line2);border-radius:9px;background:var(--card);color:var(--ink);width:100%;transition:border-color .15s,box-shadow .15s}
select:focus,input[type=text]:focus,input[type=number]:focus{outline:none;border-color:var(--acc);box-shadow:0 0 0 3px color-mix(in srgb,var(--acc) 22%,transparent)}
input[type=range]{width:100%;accent-color:var(--acc)}
input[type=checkbox]{accent-color:var(--acc)}
.sw{display:inline-block;width:14px;height:14px;border-radius:50%;border:1px solid rgba(0,0,0,.15);vertical-align:middle;margin-right:5px}
label.row,.lbl{display:block;margin:16px 0 6px;font-size:13.5px;font-weight:600;color:var(--ink2)}
.rowv{display:flex;align-items:center;justify-content:space-between;margin:18px 0 6px}
.rowv .lbl{margin:0}
.pill{font-size:12.5px;font-weight:600;background:var(--acc2);color:var(--acc);border-radius:999px;padding:2px 10px;font-variant-numeric:tabular-nums}
.seg{display:flex;background:color-mix(in srgb,var(--line) 70%,var(--bg));border-radius:11px;padding:3px;gap:3px;margin-top:6px}
.seg button{flex:1;border:0;border-radius:8px;background:transparent;color:var(--ink2);padding:7px 0;font-weight:600;font-size:13.5px;transition:background .15s,color .15s}
.seg button:hover:not(.on):not(:disabled){color:var(--ink)}
.seg button.on{background:var(--card);color:var(--acc);box-shadow:0 1px 3px rgba(16,24,40,.12)}
.seg button:disabled{opacity:.4;cursor:default}
#species{margin:0}#species button{padding:6px 12px;font-size:13px;white-space:nowrap}
.seg.inl{display:inline-flex;margin:0}.seg.inl button{flex:none;padding:6px 12px;font-size:13px}
.chk{display:flex;gap:9px;align-items:flex-start;margin:12px 0 0;font-size:13.5px;cursor:pointer}
.chk input{margin-top:3px}
.mrlist{display:flex;flex-wrap:wrap;gap:0 16px}.mrlist .chk{margin-top:6px}
.tgl-row{display:flex;gap:12px;align-items:center;padding:11px 13px;border:1px solid var(--line);border-radius:12px;margin-top:16px;cursor:pointer;transition:border-color .15s}
.tgl-row:hover{border-color:var(--line2)}
.tgl-row b{display:block;font-size:13.5px}.tgl-row small{display:block;color:var(--mute);font-size:12px}
input.tgl{appearance:none;-webkit-appearance:none;width:38px;height:22px;border-radius:999px;background:var(--line2);position:relative;flex:none;cursor:pointer;transition:background .15s;margin:0}
input.tgl::after{content:"";position:absolute;top:3px;left:3px;width:16px;height:16px;border-radius:50%;background:#fff;box-shadow:0 1px 2px rgba(0,0,0,.25);transition:transform .15s}
input.tgl:checked{background:var(--acc)}input.tgl:checked::after{transform:translateX(16px)}
details{margin-top:16px;border:1px solid var(--line);border-radius:12px;padding:0 13px}
details[open]{padding-bottom:14px}
summary{cursor:pointer;color:var(--ink2);font-size:13.5px;font-weight:600;list-style:none;display:flex;align-items:center;justify-content:space-between;padding:11px 0}
summary::-webkit-details-marker{display:none}
summary::after{content:"";width:8px;height:8px;border-right:2px solid var(--mute);border-bottom:2px solid var(--mute);transform:rotate(45deg) translateY(-2px);transition:transform .15s}
details[open] summary::after{transform:rotate(-135deg) translateY(-2px)}
details label.row:first-of-type{margin-top:4px}
/* buttons */
button{font:inherit;border:0;border-radius:10px;padding:10px 16px;cursor:pointer;transition:background .15s,filter .15s,box-shadow .15s}
#run{background:linear-gradient(135deg,var(--acc),#8b3fe6);color:#fff;font-weight:700;width:100%;margin-top:18px;font-size:15.5px;padding:13px 16px;box-shadow:0 6px 18px color-mix(in srgb,var(--acc) 35%,transparent)}
#run:hover:not(:disabled){filter:brightness(1.07)}
#run:disabled{opacity:.45;cursor:default;box-shadow:none}
#runhint{text-align:center;margin-top:8px}
.small{padding:7px 13px;font-size:13.5px;background:var(--acc);color:#fff;font-weight:600}
.small:hover:not(:disabled){background:var(--acc3)}
.btn2{padding:8px 14px;font-size:13.5px;font-weight:600;background:var(--acc2);color:var(--acc);white-space:nowrap}
.btn2:hover:not(:disabled){filter:brightness(.97)}
.btn2:disabled{opacity:.45;cursor:default}
.btn2.sm{padding:6px 11px;font-size:13px}
#export{width:100%;margin-top:12px;padding:11px 0;font-size:14.5px}
.link{background:none;color:var(--acc);padding:2px 0;font-size:13px;font-weight:600}
.link:hover{text-decoration:underline}
.ghost{background:transparent;color:var(--mute);padding:6px 10px}
.ghost:hover{background:var(--acc2);color:var(--ink)}
/* status line */
.status{margin-top:14px;padding:10px 13px;border-radius:11px;font-size:13.5px;white-space:pre-wrap;display:flex;gap:9px;align-items:flex-start}
.status:empty{display:none}
.status.info{background:var(--acc2);color:var(--ink2)}
.status.bad{background:var(--bad2);color:var(--bad)}
.status.busy::before{content:"";flex:none;width:14px;height:14px;margin-top:3px;border:2px solid var(--acc);border-right-color:transparent;border-radius:50%;animation:r .8s linear infinite}
.status.bad::before{content:"!";flex:none;width:18px;height:18px;border-radius:50%;background:var(--bad);color:#fff;font-weight:800;font-size:12px;display:grid;place-items:center;margin-top:1px}
.err{color:var(--bad);margin-top:10px;white-space:pre-wrap}
/* tools (Z-stack, crop / rotate) */
.tools{display:flex;flex-direction:column;gap:10px;margin-top:12px}
#zbar{display:flex;flex-direction:column;gap:10px}
.tool,.tfbar{display:flex;align-items:center;gap:12px;padding:11px 12px 11px 14px;border:1px solid var(--line);border-radius:14px;flex-wrap:wrap}
.ticon{width:34px;height:34px;border-radius:10px;background:var(--acc2);color:var(--acc);display:grid;place-items:center;flex:none}
.ticon svg{width:18px;height:18px}
.ttext{flex:1;min-width:180px}
.ttext b{display:block;font-size:13.5px}
.ttext>span{display:block;color:var(--mute);font-size:12.5px}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:4px}
.chip{display:inline-flex;align-items:center;gap:6px;padding:6px 11px;border-radius:999px;border:1px solid var(--line2);background:var(--card);color:var(--ink2);font-size:13px;font-weight:600;max-width:100%}
.chip:hover{border-color:var(--acc)}
.chip .t{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.chip .sw{margin:0;width:11px;height:11px;flex:none}
.chip.on{border-color:var(--acc);background:var(--acc2);color:var(--acc)}
.chip:not(.on){opacity:.75}.chip:not(.on) .t{text-decoration:line-through;text-decoration-color:color-mix(in srgb,var(--mute) 50%,transparent)}
.explinks{display:flex;gap:12px}
.splitbox{margin-top:12px;border:1px solid var(--line);border-radius:14px;padding:14px;background:color-mix(in srgb,var(--acc2) 55%,var(--card))}
.splitbox .srow{display:flex;gap:8px;align-items:center;margin:6px 0}
.splitbox .srow input{width:140px}.splitbox .srow select{width:auto}
/* results */
#results{grid-column:1/-1}
.stats{display:flex;gap:10px;flex-wrap:wrap;margin:4px 0 14px}
.stat{background:var(--bg);border:1px solid var(--line);border-radius:10px;padding:6px 11px;font-size:13px;color:var(--ink2)}
.legend{display:flex;gap:16px;flex-wrap:wrap;font-size:12.5px;color:var(--mute);margin:6px 0 10px}
.legend i{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:6px;vertical-align:-1px}
.qcwrap{position:relative}
.qcwrap span{position:absolute;top:10px;font-size:12px;font-weight:600;color:#fff;background:rgba(0,0,0,.55);padding:3px 10px;border-radius:999px;backdrop-filter:blur(4px)}
.qc{width:100%;border-radius:12px;background:#000;display:block}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:14px;margin-top:18px}
.grid figure{margin:0;border:1px solid var(--line);border-radius:12px;overflow:hidden;background:var(--card)}
.grid img{width:100%;aspect-ratio:1/1;object-fit:contain;background:#000;display:block;cursor:zoom-in}
.grid figcaption{font-size:13px;display:flex;justify-content:space-between;align-items:center;padding:6px 6px 6px 12px;color:var(--ink2);font-weight:600}
.spin{display:inline-block;width:14px;height:14px;border:2px solid #fff;border-right-color:transparent;border-radius:50%;animation:r .8s linear infinite;vertical-align:-2px;margin-right:8px}
.btn2 .spin{border-color:var(--acc);border-right-color:transparent}
@keyframes r{to{transform:rotate(360deg)}}
.dl{margin-top:26px;padding-top:20px;border-top:1px solid var(--line)}
.dl h2{margin:0 0 12px}
.dlrow{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px}
.dlbtn{display:flex;gap:12px;align-items:center;padding:14px 16px;border:1px solid var(--line);border-radius:14px;background:var(--card);color:var(--ink);text-decoration:none;font:inherit;text-align:left;cursor:pointer;transition:background .15s,border-color .15s}
.dlbtn:hover{border-color:var(--acc);background:var(--acc2)}
.dlbtn:disabled{opacity:.7;cursor:default}
.dlbtn svg{width:26px;height:26px;flex:none;color:var(--acc)}
.dlbtn span{min-width:0}
.dlbtn b{display:block;font-size:14.5px;font-weight:600}
.dlbtn small{display:block;color:var(--mute);font-size:12.5px;margin-top:1px}
.dlbtn.main{background:linear-gradient(135deg,var(--acc),#8b3fe6);border-color:transparent;color:#fff}
.dlbtn.main svg,.dlbtn.main small{color:#fff}.dlbtn.main small{opacity:.85}
.dlbtn.main:hover{filter:brightness(1.07)}
.dlfoot{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-top:14px;color:var(--mute);font-size:12.5px}
.dlfoot code{word-break:break-all}
.dlone{display:inline-flex;width:30px;height:30px;border-radius:8px;align-items:center;justify-content:center;color:var(--acc);flex:none}
.dlone:hover{background:var(--acc2)}
.dlone svg{width:17px;height:17px}
/* windows (Z-stack, crop / rotate, zoom) */
#zm,#tfm,#bcm{position:fixed;inset:0;background:rgba(10,12,20,.55);backdrop-filter:blur(3px);-webkit-backdrop-filter:blur(3px);display:none;align-items:center;justify-content:center;z-index:8;padding:16px}
#zm.on,#tfm.on,#bcm.on{display:flex}
.tfbox{background:var(--card);border-radius:18px;padding:20px;width:min(1000px,100%);max-height:100%;overflow:auto;box-shadow:0 24px 60px rgba(0,0,0,.3);border:1px solid var(--line)}
.tftools{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:12px 0;font-size:13.5px}
.tftools select{width:auto;max-width:100%}
.tb{padding:6px 11px;font-size:13.5px;background:var(--acc2);color:var(--ink);font-weight:600}
.tb:hover{filter:brightness(.97)}
.tb.on{background:var(--acc);color:#fff}
.zview,.tfcanvas{background:#000;border-radius:12px;display:flex;justify-content:center;align-items:center;min-height:240px;position:relative;overflow:hidden}
.tfcanvas{touch-action:none}
.zview img{max-width:100%;max-height:56vh;display:block}
.zview .ztag,.bcview .ztag{position:absolute;left:10px;top:10px;background:rgba(0,0,0,.6);color:#fff;font-size:12.5px;padding:4px 10px;border-radius:999px}
#tcv{display:block;cursor:crosshair;touch-action:none}
#zoom{position:fixed;inset:0;background:rgba(0,0,0,.92);display:none;align-items:center;justify-content:center;z-index:9;cursor:zoom-out}
#zoom img{max-width:96vw;max-height:96vh}
.fcols{display:grid;grid-template-columns:56px minmax(0,1fr) 150px 118px 140px 32px;gap:14px;padding:0 13px 0 15px;font-size:10.5px;font-weight:600;color:var(--mute);text-transform:uppercase;letter-spacing:.06em;margin-bottom:-4px}
.frow{grid-template-columns:56px minmax(0,1fr) 150px 118px 140px 32px}
.fctl{display:contents}
.fld{display:block}
.f-role,.f-name,.f-col{width:auto}
.frow img.thumb{cursor:zoom-in}
.bcb{display:inline-flex;align-items:center;gap:5px;margin-top:4px;padding:3px 9px 3px 7px;border-radius:999px;background:transparent;border:1px solid var(--line);color:var(--mute);font-size:12px;font-weight:600;max-width:100%}
.bcb svg{width:13px;height:13px;flex:none}
.bcb span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-variant-numeric:tabular-nums}
.bcb:hover{border-color:var(--acc);color:var(--acc)}
.bcb.on{background:var(--acc2);border-color:color-mix(in srgb,var(--acc) 40%,var(--line));color:var(--acc)}
.gbc{display:inline-flex;align-items:center;gap:6px;flex:none}.gbc svg{width:15px;height:15px}
#bcopen{display:inline-flex;align-items:center;gap:7px;width:100%;justify-content:center;margin-top:2px}#bcopen svg{width:16px;height:16px}
/* brightness & contrast window */
.bcbox{width:min(1200px,100%)}
.bcgrid{display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:18px;align-items:start;margin-top:10px}
@media (max-width:860px){.bcgrid{grid-template-columns:1fr}}
.bcview{background:#000;border-radius:12px;display:flex;justify-content:center;align-items:center;min-height:260px;position:relative;overflow:hidden}
.bcview canvas{display:block;max-width:100%;max-height:68vh;cursor:zoom-in}
.bcview.zoom{display:block;overflow:auto;max-height:68vh}
.bcview.zoom canvas{max-width:none;max-height:none;cursor:zoom-out}
.bcside{display:flex;flex-direction:column;gap:11px}
.bcside .chips{margin:0}
#bchist{width:100%;height:120px;border:1px solid var(--line);border-radius:10px;background:var(--bg);display:block}
.bcrange{display:flex;justify-content:space-between;font-size:12px;color:var(--mute);font-variant-numeric:tabular-nums;margin-top:-6px}
.bcs{display:grid;grid-template-columns:78px minmax(0,1fr) 62px;gap:8px;align-items:center;font-size:13px;font-weight:600;color:var(--ink2);margin:0}
.bcs input[type=number]{padding:4px 6px;font-size:12.5px}
.bcbtns{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.flist,.tools{container-type:inline-size}
/* crop / rotate per file */
.gcrop{display:inline-flex;align-items:center;gap:6px;flex:none}
.gcrop svg{width:15px;height:15px}
.gcrop.on{background:var(--acc);color:#fff}
.meta i.tfi{color:var(--acc);border-color:color-mix(in srgb,var(--acc) 40%,var(--line));background:var(--acc2)}
.gundo{flex:none}
.facts{display:flex;gap:2px;justify-content:flex-end}
.iconbtn.crop:hover{background:var(--acc2);color:var(--acc)}
.iconbtn.crop.on{background:var(--acc);color:#fff}
.flist.loose .fcols,.flist.loose .frow{grid-template-columns:56px minmax(0,1fr) 150px 118px 140px 66px}
.tfbtns{display:flex;gap:8px;align-items:center}
.sbpanel{flex-basis:100%;display:grid;grid-template-columns:minmax(0,250px) minmax(0,1fr);gap:16px;padding:6px 2px 2px;border-top:1px solid var(--line);margin-top:4px}
.sbpanel[hidden]{display:none}
.sbctl{display:flex;flex-direction:column;gap:10px;padding-top:8px}
.sbctl .fld>span{display:block;margin-bottom:4px;text-transform:none;letter-spacing:0;font-size:12.5px;color:var(--ink2)}
.sbctl .chips{margin:0}.sbctl .chip{padding:5px 10px;font-size:12.5px}
.sbprev{display:flex;flex-direction:column;gap:8px;padding-top:8px;min-width:0}
.sbhead{display:flex;gap:8px;align-items:center;font-size:12.5px;color:var(--mute)}.sbhead select{width:auto;max-width:100%;padding:4px 8px;font-size:12.5px}
.sbwrap{background:#000;border-radius:10px;display:flex;justify-content:center;align-items:center;min-height:160px;overflow:hidden}
#sbcv{display:block;max-width:100%}
@container (max-width:560px){.sbpanel{grid-template-columns:1fr}}
@container (max-width:680px){.fcols{display:none}.frow,.flist.loose .frow{grid-template-columns:56px minmax(0,1fr) auto}.fctl{display:flex;grid-column:1/-1;gap:8px;order:9}.fctl .fld{flex:1}}
@container (max-width:520px){.gcrop .t{display:none}}
.g3d{display:inline-flex;align-items:center;gap:6px;flex:none}.g3d svg{width:15px;height:15px}
@container (max-width:600px){.g3d .t{display:none}}
#v3m{position:fixed;inset:0;background:rgba(10,12,20,.6);backdrop-filter:blur(3px);-webkit-backdrop-filter:blur(3px);display:none;align-items:center;justify-content:center;z-index:9;padding:12px}
#v3m.on{display:flex}
.v3box{background:var(--card);border-radius:18px;padding:14px 16px;width:min(1560px,100%);height:min(1000px,100%);display:flex;flex-direction:column;box-shadow:0 24px 60px rgba(0,0,0,.3);border:1px solid var(--line)}
.v3box .rhead{margin-bottom:8px;justify-content:flex-start}.v3box .rhead h2{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;min-width:0}
.v3info{color:var(--mute);font-size:12px;margin-right:auto;min-width:0}
.v3grid{flex:1;min-height:0;display:grid;grid-template-columns:minmax(0,1fr) 350px;gap:14px}
.v3left{display:flex;flex-direction:column;min-height:0;gap:8px}
.v3stage{position:relative;flex:1;min-height:260px;background:#000;border-radius:12px;overflow:hidden;touch-action:none;cursor:grab;user-select:none;-webkit-user-select:none}
.v3stage.wbg{background:#fff}.v3stage.drag{cursor:grabbing}
.v3stage canvas{position:absolute;inset:0;width:100%;height:100%;display:block}
.v3views{position:absolute;left:10px;top:10px;display:flex;gap:4px;flex-wrap:wrap;z-index:2}
.v3views button{padding:4px 9px;font-size:12px;background:rgba(20,22,30,.62);color:#fff;border:1px solid rgba(255,255,255,.2);border-radius:8px;font-weight:600}
.v3views button:hover{background:rgba(90,90,110,.7)}
.v3help{position:absolute;left:10px;bottom:10px;color:rgba(255,255,255,.8);font-size:11.5px;background:rgba(20,22,30,.55);padding:3px 8px;border-radius:8px;pointer-events:none;z-index:2}
.v3load{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:10px;color:#fff;background:rgba(8,10,16,.78);text-align:center;padding:20px;font-size:13px;z-index:3}
.v3load.mv{inset:auto 0 0 0;flex-direction:row;justify-content:flex-start;padding:10px 14px;background:rgba(8,10,16,.7)}
.v3load[hidden]{display:none}.v3load .ghost{color:#fff;border:1px solid rgba(255,255,255,.35)}
.v3bar{width:min(380px,70%);height:6px;border-radius:9px;background:rgba(255,255,255,.2);overflow:hidden;flex:none}.v3bar i{display:block;height:100%;width:0;background:var(--acc);transition:width .3s}
.v3load.mv .v3bar{width:200px}
.v3cut{display:grid;grid-template-columns:auto minmax(0,1fr) minmax(0,1fr) minmax(120px,auto);gap:2px 10px;align-items:center;font-size:12.5px;color:var(--ink2)}
.v3cut .hint{margin:0}.v3cut b{font-weight:600;font-variant-numeric:tabular-nums;font-size:12px;color:var(--mute)}
.v3side{overflow:auto;min-height:0;display:flex;flex-direction:column;gap:10px;padding-right:4px}
.v3side.busy{pointer-events:none;opacity:.55}
.v3sec{border:1px solid var(--line);border-radius:12px;padding:10px 12px}
.v3sec h3{margin:0 0 6px;font-size:13px;font-weight:700;color:var(--ink)}
.v3c{border-top:1px solid var(--line);padding:9px 0 6px}.v3c:first-child{border-top:0;padding-top:2px}
.v3c.off .v3kind,.v3c.off .v3hist,.v3c.off .v3vol,.v3c.off .v3surf{opacity:.4}
.v3ch{display:flex;align-items:center;gap:8px;font-size:13px;font-weight:600;margin-bottom:6px}
.v3on{display:flex;align-items:center;gap:7px;flex:1;min-width:0;cursor:pointer}
.v3ch .sw{width:12px;height:12px;border-radius:4px;flex:none;border:1px solid var(--line2)}
.v3ch .nm{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.v3ch select{width:auto;padding:3px 6px;font-size:12px}
.v3kind.seg.inl button{padding:3px 10px;font-size:12px}
.v3hist{width:100%;height:34px;display:block;margin:6px 0 2px;border-radius:6px;background:color-mix(in srgb,var(--line) 45%,var(--card))}
.v3s{display:grid;grid-template-columns:74px minmax(0,1fr) 50px;gap:6px;align-items:center;font-size:12px;color:var(--ink2);margin-top:3px}
.v3s input[type=number]{width:100%;padding:2px 5px;font-size:12px}
.v3s b{font-weight:600;text-align:right;font-variant-numeric:tabular-nums;color:var(--mute)}
.v3c .hint{margin:4px 0 0;font-size:11.5px}
.v3c .chk{margin:5px 0 0;font-size:12px}
.v3row{display:flex;align-items:center;gap:8px;flex-wrap:wrap;font-size:12.5px;margin-top:7px}
.v3row select{width:auto;max-width:100%;padding:4px 8px;font-size:12.5px}
.v3row .chk{margin:0;font-size:12.5px;align-items:center}.v3row .chk input{margin:0}
.v3row .seg.inl button{padding:4px 10px;font-size:12px}
.v3row input[type=number]{padding:3px 6px;font-size:12.5px}
.v3keys{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}
.v3key{position:relative;display:flex;flex-direction:column;align-items:center;gap:2px;font-size:11px;color:var(--mute)}
.v3key img{height:42px;border-radius:5px;border:1px solid var(--line2);cursor:pointer;display:block}
.v3key .x{position:absolute;right:-5px;top:-5px;width:17px;height:17px;border-radius:50%;padding:0;font-size:11px;line-height:15px;background:var(--card);color:var(--mute);border:1px solid var(--line2)}
.v3saved{display:flex;flex-direction:column;gap:8px}
.v3item{display:flex;gap:8px;align-items:center;font-size:12px;color:var(--ink2);min-width:0}
.v3item img,.v3item video{width:120px;border-radius:6px;background:#000;flex:none;display:block}
.v3item span{min-width:0;overflow:hidden;text-overflow:ellipsis;word-break:break-all}
@media (max-width:980px){.v3grid{grid-template-columns:1fr;overflow:auto}.v3stage{min-height:380px}.v3side{overflow:visible}}
#run svg{width:18px;height:18px;vertical-align:-3px;margin-right:8px}
#quit{padding:7px 11px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:4px 0 12px}
.tile{border:1px solid var(--line);border-radius:12px;padding:12px 14px;background:linear-gradient(180deg,var(--acc2),transparent 140%)}
.tile b{display:block;font-size:24px;line-height:1.1;letter-spacing:-.02em;font-variant-numeric:tabular-nums}
.tile span{color:var(--mute);font-size:12.5px}
h3.qch{font-size:14px;margin:18px 0 4px}
</style></head><body>
<header><div class="hin">
 <div class="brand"><svg viewBox="0 0 36 36" aria-hidden="true"><defs><linearGradient id="lg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#5b4ff5"/><stop offset="1" stop-color="#8b3fe6"/></linearGradient></defs><rect width="36" height="36" rx="10" fill="url(#lg)"/><circle cx="18" cy="18" r="11.5" fill="none" stroke="#fff" stroke-opacity=".85" stroke-width="1.6"/><circle cx="14" cy="15" r="3.3" fill="#5fd4ff"/><circle cx="21.8" cy="15.6" r="2.7" fill="#62f29a"/><circle cx="17.4" cy="22.2" r="2.9" fill="#ff74d8"/></svg><div><h1>IF Cleaner</h1><span>Clean immunofluorescence images · your images stay on this Mac<a id="ver" target="_blank" rel="noopener" hidden></a></span></div></div>
 <div class="hright"><div class="seg" id="species" title="Mouse also removes tiny bright dots on nuclei"><button type="button" data-sp="human">Human / chimp</button><button type="button" data-sp="mouse">Mouse</button></div>
 <button id="quit" class="ghost" title="Stop IF Cleaner (your results stay saved)"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3v8"/><path d="M6.4 6.4a8 8 0 1 0 11.2 0"/></svg>Quit</button></div>
</div></header>
<div id="upbar" hidden><div class="upin"><span id="uptx"></span><a id="uplink" class="btn2 sm" target="_blank" rel="noopener" hidden>Download</a><button id="upgo" class="btn2 sm" hidden>Restart now</button><button id="upx" class="ghost" title="Hide this message">Close</button></div></div>
<main>
 <section class="card" id="addcard">
  <div class="chead"><span class="num">1</span><div><h2>Add the images of one sample</h2><p class="sub">Separate channel PNGs, or one multi-channel TIF, CZI or VSI file</p></div></div>
  <div id="drop"><div class="dicon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 16V4"/><path d="m7 9 5-5 5 5"/><path d="M4 16v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3"/></svg></div><b>Drop images here or click to choose</b>
   <div class="fmts"><span>PNG</span><span>TIF</span><span>CZI</span><span>VSI</span></div>
   <small>Each channel (e.g. OCT4, SOX17, BST2) plus DAPI or the merged-with-DAPI image — or one raw microscope file. Roles and colours are guessed from the names; check them below.</small></div>
  <input id="pick" type="file" accept="image/*,.tif,.tiff,.czi,.vsi,.ims" multiple hidden>
  <div class="vsiline"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><ellipse cx="12" cy="6" rx="8" ry="3"/><path d="M4 6v12c0 1.7 3.6 3 8 3s8-1.3 8-3V6"/><path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/></svg><span>Olympus .vsi or Imaris .ims?</span><button class="link" id="openvsi">Open from disk…</button><span>Read straight from disk, not uploaded (keep a .vsi file’s <code>_name_</code> image folder next to it).</span></div>
  <div id="flist" class="flist" hidden></div>
  <div id="split" class="splitbox" hidden></div>
  <div class="tools" id="tools" hidden>
   <div id="zbar"></div>
   <div class="tool sbtool" id="sbtool">
    <span class="ticon"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2" y="8" width="20" height="8" rx="1.5"/><path d="M6 8v3M10 8v4M14 8v3M18 8v4"/></svg></span>
    <div class="ttext"><b>Scale bar</b><span id="sbsum"></span></div>
    <button class="btn2 sm" id="sbtoggle">Change…</button>
    <div class="sbpanel" id="sbpanel" hidden>
     <div class="sbctl">
      <label class="fld"><span>Length (µm)</span><input id="scalebar_um" type="number" min="0" step="1" value="50"></label>
      <label class="fld"><span>Thickness (pixels)</span><input id="scalebar_thick" type="number" min="0" step="1" placeholder="auto"></label>
      <p class="hint" id="sbauto" style="margin:-4px 0 0"></p>
      <div class="fld"><span>Colour</span><div class="chips" id="sbcol"></div></div>
      <p class="hint" style="margin:0">Bar only, no text, bottom right. Needs the pixel size (CZI / VSI files). Length, thickness and colour are written in the results (scale_bar.txt). Length 0 = no bar.</p>
     </div>
     <div class="sbprev"><div class="sbhead"><span>Preview on</span><select id="sbon"></select></div><div class="sbwrap"><canvas id="sbcv"></canvas></div></div>
    </div>
   </div>
  </div>
  <div id="err" class="status"></div>
 </section>
 <div class="side">
 <aside class="card" id="cleancard">
  <div class="chead"><span class="num">2</span><div><h2>Clean</h2><p class="sub">Background, specks and debris without DAPI</p></div></div>
  <span class="lbl" style="margin-top:0">Strength</span>
  <div class="seg" id="strength">
   <button type="button" data-s="gentle">Gentle</button><button type="button" data-s="normal" class="on">Normal</button><button type="button" data-s="strong">Strong</button>
  </div>
  <p class="hint" id="shint"></p>

  <span class="lbl">Brightness &amp; contrast</span>
  <button class="btn2" id="bcopen" disabled></button>
  <p class="hint">Like Fiji: set the minimum and maximum of each channel and watch the picture change while you drag. Also from <b>☀</b> under each channel’s name. Used for the cleaned and the exported pictures; the .tif data is not changed.</p>

  <label class="tgl-row"><input id="pptx" type="checkbox" class="tgl"><span><b>PowerPoint slide</b><small>Also put all images and merges on one slide</small></span></label>

  <details id="adv"><summary>Advanced settings</summary>
  <label class="row">Nucleus size (pixels)</label>
  <input id="nucleus" type="text" value="auto"><p class="hint">"auto" measures it from DAPI. Type a number only if specks or nuclei are mixed up.</p>

  <div class="rowv"><span class="lbl">How dim a nucleus can be and still count</span><span class="pill" id="v_dt"></span></div>
  <input id="dapi_threshold" type="range" min="0.05" max="0.6" step="0.01" value="0.2">
  <p class="hint">Lower keeps dim / deep nuclei. Higher removes more haze.</p>

  <div class="rowv"><span class="lbl">How much DAPI a bright blob needs to be kept</span><span class="pill" id="v_dd"></span></div>
  <input id="debris_dapi" type="range" min="0" max="0.8" step="0.01" value="0.35">
  <p class="hint">Lower if real cells get a red outline in the QC image.</p>

  <label class="chk"><input id="gate" type="checkbox" checked><span>Keep nuclear signal only where DAPI is</span></label>
  <label class="chk"><input id="debris" type="checkbox" checked><span>Remove debris without DAPI</span></label>
  <label class="chk"><input id="background" type="checkbox" checked><span>Subtract uneven background</span></label>
  <label class="chk"><input id="nuclear_dots" type="checkbox"><span>Also remove tiny bright dots on top of nuclei (antibody clumps, autofluorescent vesicles). On by default for mouse.</span></label>

  <div class="rowv"><span class="lbl">Boost dim signal (gamma)</span><span class="pill" id="v_gm"></span></div>
  <input id="gamma" type="range" min="0.4" max="1" step="0.05" value="1">
  <p class="hint">1 = off. Lower brightens dim cells more than bright ones. Not linear: mention it in a figure legend.</p>


  <div class="rowv"><span class="lbl">Brightfield brightness in the merge</span><span class="pill" id="v_bf"></span></div>
  <input id="bf_dim" type="range" min="0.1" max="1" step="0.05" value="0.6">
  <p class="hint">Only when an image is set to “Brightfield”. Stains are drawn on top of it.</p>

  <label class="row">Keep channels only in their main region</label>
  <div id="main_region" class="mrlist"><span class="hint">Add images first.</span></div>
  <p class="hint">Tick one or more, e.g. OCT4 only in the epiblast sheet and SOX17 only in the hypoblast. Each ticked channel is kept in its own main region; specks outside it are removed.</p>
  </details>

  <button id="run" disabled></button>
  <p class="hint" id="runhint">Add images first.</p>
 </aside>
 <aside class="card" id="expcard">
  <div class="chead"><span class="num"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2" y="4" width="20" height="13" rx="2"/><path d="M8 21h8M12 17v4"/><path d="M6 8h7M6 12h5"/></svg></span><div><h2>Or export without cleaning</h2><p class="sub">e.g. brightfield straight to PowerPoint</p></div></div>
  <div class="rowv" style="margin-top:0"><span class="lbl">Images to export</span><span class="explinks"><button class="link" id="expall">All</button><button class="link" id="expbf">Brightfield only</button></span></div>
  <div class="chips" id="expwhat"><span class="hint">Add images first.</span></div>
  <button id="export" class="btn2" disabled></button>
  <p class="hint" id="exphint">Click an image to add or leave it out, e.g. only DAPI or only brightfield. Nothing is cleaned or merged; Z projection, each file’s crop / rotate, brightness &amp; contrast and the scale bar are applied. Several files go side by side on one slide.</p>
 </aside>
 </div>
 <section id="results" class="card" hidden></section>
</main>
<div id="zoom"><img></div>
<div id="zm"><div class="tfbox">
 <div class="rhead"><h2 id="ztitle">Z-stack</h2><button class="ghost" id="zx" title="close">✕</button></div>
 <div class="tftools"><span>Channel</span><select id="zch"></select>
  <span style="margin-left:auto">View</span><div class="seg inl" id="zviewmode"><button type="button" data-v="slice">This slice</button><button type="button" data-v="result">Result</button></div></div>
 <div class="zview"><img id="zimg" alt=""><span class="ztag" id="ztag"></span></div>
 <div class="tftools"><span>Slice</span><button class="tb" id="zprev" title="previous slice (←)">◀</button>
  <input id="zsl" type="range" min="1" max="1" step="1" value="1" style="flex:1;min-width:160px;width:auto"><button class="tb" id="znext" title="next slice (→)">▶</button>
  <b id="zlab" style="min-width:150px"></b></div>
 <div class="tftools"><span>Make</span><div class="seg inl" id="zmode"><button type="button" data-m="max">Max projection</button><button type="button" data-m="mean">Average</button><button type="button" data-m="slice">Single slice</button></div>
  <span id="zrange">of slices <input id="z0" type="number" min="1" step="1" style="width:64px"> to <input id="z1" type="number" min="1" step="1" style="width:64px">
  <button class="link" id="zset0">first = this slice</button> · <button class="link" id="zset1">last = this slice</button>
  · use every <input id="zevery" type="number" min="1" step="1" value="1" style="width:56px"> slice</span>
  <span id="zone" class="hint" style="margin:0"></span></div>
 <p class="hint" id="zest" style="margin:0 0 4px" hidden></p>
 <p class="hint">Scroll through the slices (or use ← →) to see where the structure is in focus. Max projection is the usual choice; leave out top / bottom slices that are only blur or background. Average is smoother but dimmer. The same choice is used for every channel. The display uses one brightness range for the whole stack, so dim slices look dim.</p>
 <div class="tftools"><button class="link" id="zall">All slices</button><span style="flex:1"></span><button class="ghost" id="zcancel">Cancel</button><button class="small" id="zok">Apply</button></div>
</div></div>
<div id="tfm"><div class="tfbox">
 <div class="rhead"><h2 id="tftitle">Crop / rotate</h2><button class="ghost" id="tfx" title="close">✕</button></div>
 <div class="tftools"><span id="tfshowl">Preview with</span><select id="tfshow"></select>
  <label class="chk" style="margin:0"><input id="tfgrid" type="checkbox" checked><span>Grid lines</span></label></div>
 <div class="tfcanvas" id="tfwrap"><canvas id="tcv"></canvas></div>
 <div class="tftools"><span>Rotate</span>
  <input id="tfang" type="range" min="-180" max="180" step="0.5" value="0" style="flex:1;min-width:160px;width:auto">
  <input id="tfangn" type="number" min="-180" max="180" step="0.5" value="0" style="width:84px">°
  <button class="tb" data-r="-90" title="90° anticlockwise">⟲ 90°</button><button class="tb" data-r="90" title="90° clockwise">⟳ 90°</button>
  <button class="tb" id="tffx">Flip ↔</button><button class="tb" id="tffy">Flip ↕</button></div>
 <p class="hint">Turn the structure upright with the slider (or type the angle; + = clockwise). Then drag on the image to draw a crop box: drag inside the box to move it, drag a corner to resize it. Corners outside the original image are black unless cropped away. Rotation is not a re-scaling, so the scale bar stays correct.</p>
 <p class="hint" id="tfscope"></p>
 <div class="tftools"><button class="link" id="tfnobox">Remove crop box</button><button class="link" id="tfall">Reset all</button>
  <span id="tfout" class="hint" style="margin:0 0 0 auto"></span><span class="tfbtns"><button class="ghost" id="tfcancel">Cancel</button><button class="btn2 sm" id="tfokall" hidden>Apply to all files</button><button class="small" id="tfok">Apply</button></span></div>
</div></div>
<div id="bcm"><div class="tfbox bcbox">
 <div class="rhead"><h2 id="bctitle">Brightness &amp; contrast</h2><button class="ghost" id="bcx" title="close">✕</button></div>
 <div class="bcgrid">
  <div class="bcview" id="bcview"><canvas id="bccv"></canvas><span class="ztag" id="bctag"></span></div>
  <div class="bcside">
   <div class="seg inl" id="bcmode"><button type="button" data-v="merge">All channels</button><button type="button" data-v="one">This channel</button></div>
   <div class="chips" id="bcch"></div>
   <canvas id="bchist"></canvas>
   <div class="bcrange"><span id="bclo"></span><span id="bchi"></span></div>
   <label class="bcs"><span>Minimum</span><input type="range" id="bcmin" min="0" max="255" step="1"><input type="number" id="bcminn" step="1"></label>
   <label class="bcs"><span>Maximum</span><input type="range" id="bcmax" min="0" max="255" step="1"><input type="number" id="bcmaxn" step="1"></label>
   <label class="bcs"><span>Brightness</span><input type="range" id="bcb" min="0" max="100" step="0.5"><span></span></label>
   <label class="bcs"><span>Contrast</span><input type="range" id="bcc" min="1" max="99" step="0.5"><span></span></label>
   <div class="bcbtns"><button class="tb" id="bcauto" title="Like Fiji's Auto: press again for more contrast">Auto</button><button class="tb" id="bcreset" title="Back to the image as it is">Reset</button><button class="link" id="bcall" title="Use this minimum / maximum for every stain and DAPI of this file">Same for all channels</button></div>
   <p class="hint" style="margin:0">Pick a channel, then drag. Min = black, max = full brightness, like Fiji. Click the picture to zoom in. In <b>All channels</b> DAPI is shown at 60%, as in the merged picture. Cleaning also removes the background, so it turns black in the cleaned pictures; the stains keep the look you set here.</p>
  </div>
 </div>
 <div class="tftools"><span class="hint" id="bcnote" style="margin:0"></span><span style="flex:1"></span><button class="ghost" id="bccancel">Cancel</button><button class="small" id="bcok">Apply</button></div>
</div></div>
<div id="v3m"><div class="v3box">
 <div class="rhead"><h2 id="v3title">3D view</h2><span class="v3info" id="v3info"></span><button class="ghost" id="v3x" title="Close (Esc)">✕</button></div>
 <div class="v3grid">
  <div class="v3left">
   <div class="v3stage" id="v3stage"><canvas id="v3cv"></canvas><canvas id="v3ov"></canvas>
    <div class="v3views"><button type="button" data-v="top" title="Looking down on the slices, like the 2D picture">Top</button><button type="button" data-v="bottom">Bottom</button><button type="button" data-v="front" title="From the bottom edge of the picture: Z goes up">Front</button><button type="button" data-v="side">Side</button><button type="button" data-v="reset" title="Top view, whole sample (double-click does the same)">Reset</button></div>
    <span class="v3help">Drag = turn · Shift-drag = move · Scroll = zoom · ← → ↑ ↓ = small turns</span>
    <div class="v3load" id="v3load" hidden><b id="v3loadt">Loading…</b><div class="v3bar"><i id="v3loadp"></i></div><span id="v3loads"></span><button class="ghost" id="v3stop" hidden>Cancel</button></div>
   </div>
   <div class="v3cut">
    <span class="hint">Cut away</span><span class="hint">from</span><span class="hint">to</span><button class="link" id="v3cutr" style="justify-self:start">Show all</button>
    <span>X</span><input type="range" data-c="0" min="0" max="1000" step="1"><input type="range" data-c="1" min="0" max="1000" step="1"><b id="v3cx"></b>
    <span>Y</span><input type="range" data-c="2" min="0" max="1000" step="1"><input type="range" data-c="3" min="0" max="1000" step="1"><b id="v3cy"></b>
    <span>Z</span><input type="range" data-c="4" min="0" max="1000" step="1"><input type="range" data-c="5" min="0" max="1000" step="1"><b id="v3cz"></b>
   </div>
  </div>
  <div class="v3side" id="v3side">
   <div class="v3sec"><h3>Channels</h3><div id="v3ch"></div></div>
   <div class="v3sec"><h3>Look</h3>
    <div class="v3row"><span>Volumes</span><div class="seg inl" id="v3mode"><button type="button" data-m="blend" title="Like Imaris Blend: light builds up through the sample">See-through</button><button type="button" data-m="mip" title="Like Fiji's 3D project: the brightest point along each line of sight">Brightest point (MIP)</button></div></div>
    <div class="v3row"><span>Background</span><div class="seg inl" id="v3bg"><button type="button" data-b="black">Black</button><button type="button" data-b="white">White</button></div>
     <label class="chk"><input type="checkbox" id="v3frame" checked><span>Frame</span></label></div>
    <div class="v3row"><label class="chk"><input type="checkbox" id="v3bar" checked><span>Scale bar</span></label><input type="number" id="v3barum" min="1" step="1" style="width:70px"><span>µm</span></div>
    <p class="hint" id="v3barh" style="margin:4px 0 0"></p>
    <div class="v3row"><span>Detail</span><select id="v3size"><option value="256">Quick (256 px across)</option><option value="512">Normal (512 px across)</option><option value="768">High (768 px across)</option></select></div>
    <p class="hint" style="margin:4px 0 0">Changing the detail builds the 3D view again. High needs more time and graphics memory.</p>
   </div>
   <div class="v3sec"><h3>Snapshot &amp; movie</h3>
    <div class="v3row"><span>Size</span><select id="v3out"></select></div>
    <p class="hint" style="margin:4px 0 0">What is inside the bright frame on the picture is saved.</p>
    <div class="v3row"><button class="btn2 sm" id="v3snap">Save snapshot</button></div>
    <div class="v3row" style="margin-top:12px"><div class="seg inl" id="v3mk"><button type="button" data-k="turn">Turn 360°</button><button type="button" data-k="rock">Rock</button><button type="button" data-k="cut">Cut through</button><button type="button" data-k="keys">Key frames</button></div></div>
    <p class="hint" id="v3mkh" style="margin:6px 0 0"></p>
    <div id="v3keyw" hidden><div class="v3row"><button class="tb" id="v3kadd">+ Add key frame</button><button class="link" id="v3kclr">Remove all</button></div><div class="v3keys" id="v3keys"></div></div>
    <div class="v3row"><span>Length</span><input type="number" id="v3dur" min="1" max="600" step="1" value="12" style="width:64px"><span>s at</span><select id="v3fps"><option value="24">24</option><option value="30">30</option></select><span>frames/s</span></div>
    <div class="v3row"><button class="small" id="v3movie">Make movie (MP4)</button></div>
    <p class="hint" id="v3msg" style="margin:6px 0 0"></p>
   </div>
   <div class="v3sec" id="v3savedw" hidden><h3>Saved</h3><div class="v3saved" id="v3saved"></div><div class="v3row"><button class="link" id="v3reveal">Show in Finder</button><span class="hint" id="v3where" style="margin:0"></span></div></div>
  </div>
 </div>
</div></div>
<script>
const NUC="BRA HHEX CER1 LHX1 GSC LEFTY1 LEFTY FOXH1 ELF5 ESRRB SOX3 POU3F1 TFAP2B GATA3 NR2F2 PRRX1 NKX2-1 FOXC1 FOXC2 MSGN1 TBX3 HAND2 OTX OTX1 SLUG SNAI2 OCT4 OCT3 POU5F1 SOX17 SOX2 SOX1 SOX7 SOX9 NANOG FOXF1 FOXA1 FOXA2 GATA2 GATA3 GATA4 GATA6 CDX2 PAX6 ISL1 ISLET1 ZIC2 ZIC3 TFAP2A TFAP2C HAND1 T TBXT BRACHYURY EOMES MIXL1 KLF4 KLF17 HNF4A HNF1B OTX2 PRDM1 BLIMP1 MYC KI67 P63 TP63 TEAD4 YAP CDX1 MEIS1 NKX2 NKX2-5 TBX6 MESP1 SNAI1 SNAIL TWIST1 LEF1 PH3 EDU BRDU PRDM14 TFCP2L1 DPPA3 SALL4 GATA1 RUNX1 HOXA1 HOXB1".split(" ");
const MEM="BST2 PODXL PODOCALYXIN PODOCALAXYN PHALLOIDIN PHOLLOIDIN ACTIN VIM VIMENTIN CK7 KRT7 KRT8 KRT18 KRT19 CK8 CK18 ECAD CDH1 NCAD CDH2 ZO1 TJP1 AFP LAMININ LAM COLIV COL4 EZRIN AQP3 CD31 PECAM1 FN1 FIBRONECTIN PDGFRA CD44 ITGB1 EPCAM HLA HLAG TUBULIN DAB2 TROMA1 LRP2 AMN CAV1 TTR APOA1 CLDN4 CLDN6 CRB2 PARD6 ATP1A1".split(" ");
const WLCOL={405:"blue",488:"green",514:"green",532:"green",546:"red",555:"red",561:"red",568:"red",594:"red",633:"magenta",640:"magenta",647:"magenta",660:"magenta",680:"magenta",750:"magenta"};
const WLRE=/^(.*[A-Z].*?)(405|488|514|532|546|555|561|568|594|633|640|647|660|680|750|RRX|TRITC|TXRED|CY3|CY5|FITC|AF\d{3}|A\d{3})$/;
const DYEWL={RRX:"594",TRITC:"568",TXRED:"594",CY3:"555",CY5:"647",FITC:"488"};
const wlOf=w=>w==null?null:/^\d{3}$/.test(w)?(WLCOL[w]?w:null):DYEWL[w]||((w.match(/^AF?(\d{3})$/)||[])[1]&&WLCOL[w.match(/^AF?(\d{3})$/)[1]]?w.match(/^AF?(\d{3})$/)[1]:null);
const JUNK=new Set("PROCESSED CLEAN CLEANED BRIGHT BGSUB BACKGROUND SUBTRACTED MAGENTA CYAN YELLOW GREEN RED PNG TIF IMAGE COPY FINAL".split(" "));
let items=[];
const $=s=>document.querySelector(s);
const esc=v=>String(v??"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const svg=p=>`<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${p}</svg>`;
const IC={dl:svg('<path d="M12 3v12"/><path d="m7 10 5 5 5-5"/><path d="M5 21h14"/>'),
  images:svg('<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="9" cy="9" r="2"/><path d="m21 15-5-5L5 21"/>'),
  slides:svg('<rect x="2" y="4" width="20" height="13" rx="2"/><path d="M8 21h8M12 17v4"/><path d="M6 8h7M6 12h5"/>'),
  box:svg('<rect x="2" y="3" width="20" height="5" rx="1"/><path d="M4 8v11a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8"/><path d="M10 12h4"/>'),
  folder:svg('<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>'),
  x:svg('<path d="M6 6l12 12M18 6 6 18"/>'),
  file:svg('<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/>'),
  layers:svg('<path d="m12 3 9 5-9 5-9-5z"/><path d="m3 13 9 5 9-5"/>'),
  sparkle:svg('<path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z"/><path d="M19 15l.7 2 2 .7-2 .7-.7 2-.7-2-2-.7 2-.7z"/>'),
  check:svg('<path d="m5 12.5 4.5 4.5L19 7.5"/>'),
  sun:svg('<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>'),
  split:svg('<path d="M16 3h5v5"/><path d="M8 3H3v5"/><path d="M12 22v-8.3a4 4 0 0 0-1.2-2.8L3 3"/><path d="m15 9 6-6"/>'),
  crop:svg('<path d="M6 2v14a2 2 0 0 0 2 2h14"/><path d="M18 22V8a2 2 0 0 0-2-2H2"/>'),
  cube:svg('<path d="m12 2 9 5v10l-9 5-9-5V7z"/><path d="m3 7 9 5 9-5"/><path d="M12 12v10"/>')};
const RUNL=IC.sparkle+"Clean images", EXPL="Export to PNG + PowerPoint";
function splitMarkers(w){                             // OCT4SOX17BST2 -> OCT4, SOX17, BST2 (only if the whole word is markers)
  const K=[...NUC,...MEM].filter(k=>k.length>=3), memo={};
  const go=i=>{ if(i===w.length) return []; if(i in memo) return memo[i]; let best=null;
    for(const k of K) if(w.startsWith(k,i)){ const r=go(i+k.length); if(r&&(!best||r.length+1<best.length)) best=[k,...r]; }
    return memo[i]=best; };
  const r=go(0); return r&&r.length>=2?r:null;
}
function tokens(n){                                   // FOXA2488 -> FOXA2, 488
  const t=n.replace(/\.[^.]+$/,"").toUpperCase().split(/[-_ .]+/).filter(Boolean), o=[];
  t.forEach(w=>{const m=w.match(WLRE), sp=m?null:splitMarkers(w);
    if(m&&(NUC.includes(m[1])||MEM.includes(m[1]))) o.push(m[1],wlOf(m[2])||m[2]); else if(sp) o.push(...sp); else o.push(w);});
  return o;
}
function genes(n){                                    // markers named in a file name, with their dye wavelength
  const t=tokens(n), g=[];
  t.forEach((w,i)=>{ const k=NUC.includes(w)?"nuclear":MEM.includes(w)?"membrane":null;
    if(k) g.push({gene:w,kind:k,wl:wlOf(t[i+1])}); });
  return g;
}
function guessFull(name,col){                         // uses the image colour for names like "..._c1"
  const raw=name.replace(/\.[^.]+$/,"").toUpperCase(), t=tokens(name), last=t[t.length-1]||"";
  if(/(^|[^A-Z])C\d(\+\d)+|COMPOSITE/.test(raw)) return {role:"merged",label:""};
  const g=genes(name);
  if(g.length>=2 || (/^C\d$/.test(last) && g.length)){
    if(t.includes("DAPI")&&g.length===0) return {role:"dapi",label:""};
    if(col==="blue") return {role:"dapi",label:""};
    const hit=g.find(x=>x.wl&&WLCOL[x.wl]===col);
    if(hit) return {role:hit.kind,label:hit.gene};
    if(g.length>=2) return {role:"nuclear",label:/^C\d$/.test(last)?last:g[g.length-1].gene};
  }
  if(col==="blue" && !g.length && !/MERGE/.test(raw)) return {role:"dapi",label:""};
  return guess(name);
}
async function imgColor(src){                         // dominant colour of the bright pixels
  try{
    const im=new Image(); im.src=src; await im.decode();
    const c=document.createElement("canvas"), k=Math.min(1,160/Math.max(im.width,im.height));
    c.width=Math.max(1,im.width*k|0); c.height=Math.max(1,im.height*k|0);
    const x=c.getContext("2d"); x.drawImage(im,0,0,c.width,c.height);
    const d=x.getImageData(0,0,c.width,c.height).data; let mx=0;
    for(let i=0;i<d.length;i+=4) mx=Math.max(mx,d[i],d[i+1],d[i+2]);
    const s=[0,0,0]; let n=0;
    for(let i=0;i<d.length;i+=4){const m=Math.max(d[i],d[i+1],d[i+2]); if(m>Math.max(20,mx*0.4)&&Math.min(d[i],d[i+1],d[i+2])<200){s[0]+=d[i];s[1]+=d[i+1];s[2]+=d[i+2];n++;}}
    if(!n) return null; const top=Math.max(...s);
    const key=s.map(v=>v/top>0.5?1:0).join("");
    return {"100":"red","010":"green","001":"blue","101":"magenta","011":"cyan","110":"yellow","111":"grey"}[key]||null;
  }catch(e){return null;}
}
function guess(name){
  const t=tokens(name), s=t.join("_");
  if(/MERGED?/.test(s)){ if(/WITH_DAPI|_DAPI/.test(s) && !/NO_DAPI|WITHOUT/.test(s)) return {role:"merged",label:""};
                         if(/BF|NO_DAPI|WITHOUT/.test(s)) return {role:"ignore",label:""}; return {role:"merged",label:""}; }
  for(let i=t.length-1;i>=0;i--){
    const w=t[i];
    if(w==="DAPI"||w==="HOECHST") return {role:"dapi",label:""};
    if(["BF","BRIGHTFIELD","BRIGHT","TL","DIC","PHASE","TRANS","TRANSMITTED"].includes(w)) return {role:"brightfield",label:""};
    if(NUC.includes(w)) return {role:"nuclear",label:w};
    if(MEM.includes(w)) return {role:"membrane",label:w};
  }
  const w=[...t].reverse().find(x=>!JUNK.has(x)&&!/^\d+$/.test(x)) || "CH";
  return {role:"nuclear",label:w};
}
function stem(){
  const names=items.map(i=>i.name.replace(/\.[^.]+$/,""));
  if(!names.length) return "image";
  let p=names[0]; for(const n of names) while(!n.startsWith(p)) p=p.slice(0,-1);
  p=p.replace(/[-_ .]+$/,""); return p||names[0];
}
function addFiles(list){
  [...list].forEach(f=>{
    if(/\.(vsi|ims)$/i.test(f.name)) return openVsi(f.name);
    const isTif=/\.(tiff?|czi)$/i.test(f.name);
    if(isTif) return addRaw(f);
    if(!f.type.startsWith("image/")) return;
    const r=new FileReader();
    r.onload=async()=>{ if(isTif) return addTif(f.name,r.result);
      const g=guessFull(f.name,await imgColor(r.result)); items.push({name:f.name,data:r.result,color:"auto",...g}); draw(); };
    r.readAsDataURL(f);
  });
}
const COLS=["auto","red","green","blue","magenta","cyan","yellow","grey"];
const SW={red:"#f00",green:"#0d0",blue:"#00f",magenta:"#f0f",cyan:"#0ff",yellow:"#ff0",grey:"#bbb",
  auto:"conic-gradient(#f00,#ff0,#0f0,#0ff,#00f,#f0f,#f00)"};
const PAL=["green","magenta","cyan","yellow","red"]; let palI=0;
function rawRoles(name,chans){                      // CZI / TIF channels: DAPI, brightfield, and which marker is which
  const g=genes(name), fl=chans.filter(c=>!c.bf&&!/DAPI|HOECHST/i.test((c.dye||"")+" "+c.label));
  const byEm=[...fl].sort((a,b)=>(a.em||0)-(b.em||0)), used=new Set();
  return chans.map(c=>{
    if(c.bf) return {role:"brightfield",label:""};
    if(/DAPI|HOECHST/i.test((c.dye||"")+" "+c.label)) return {role:"dapi",label:""};
    let hit=null;
    if(c.em) hit=g.filter(x=>x.wl&&!used.has(x.gene)).sort((a,b)=>Math.abs(a.wl-c.em)-Math.abs(b.wl-c.em)).find(x=>Math.abs(x.wl-c.em)<=45);
    if(!hit && g.length===fl.length && !g.some(x=>x.wl)) hit=g[byEm.indexOf(c)];
    if(hit){used.add(hit.gene); return {role:hit.kind,label:hit.gene};}
    const lt=guess(c.label); return lt.role==="dapi"?lt:{role:lt.role,label:(c.dye||c.label).toUpperCase().replace(/[^A-Z0-9]+/g,"")};
  });
}
async function addRaw(f){
  $("#err").textContent="Reading "+f.name+" … (large files take a few seconds)";
  try{
    const res=await fetch("/open?name="+encodeURIComponent(f.name),{method:"POST",body:f});
    const j=await res.json(); if(!res.ok) throw new Error(j.error||res.statusText);
    await addChannels(f,j);
  }catch(e){
    $("#err").textContent=/fetch|network|load failed/i.test(e.message)?
      "IF Cleaner is not running any more. Open IF Cleaner again from Applications.":"Could not read "+f.name+": "+e.message;
  }
}
async function openVsi(dropped){                       // VSI: ask for the file in the Mac's own dialog, then read it from disk
  const post=(u,b)=>fetch(u,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(b)});
  $("#err").textContent=dropped?`Choose “${dropped}” in the window that just opened (VSI and Imaris files are read straight from disk, not uploaded).`:"Choose the .vsi or .ims file in the window that just opened.";
  try{
    const c=await post("/choose",{prompt:dropped?`Choose ${dropped}`:"Choose an Olympus .vsi or Imaris .ims file"}), cj=await c.json();
    if(!c.ok) throw new Error(cj.error||c.statusText);
    if(cj.cancelled){ $("#err").textContent=""; return; }
    const name=cj.path.split("/").pop();
    $("#err").textContent="Reading "+name+" …"+(/\.ims$/i.test(name)?" (the middle slice at full size, about half a minute over the network)":"");
    const r=await post("/vsiopen",{path:cj.path}), j=await r.json(); if(!r.ok) throw new Error(j.error||r.statusText);
    await addChannels({name},j);
    const z=items.find(i=>i.file===name&&i.zs&&i.zs.lazy);
    if(z) zOpen(z.zs.sid);
  }catch(e){
    $("#err").textContent=/fetch|network|load failed/i.test(e.message)?
      "IF Cleaner is not running any more. Open IF Cleaner again from Applications.":"Could not open the file: "+e.message;
  }
}
async function addChannels(f,j){
  {
    const rank=c=>c.bf?1e4:/DAPI|HOECHST/i.test((c.dye||"")+" "+c.label)?-1:(c.em||5000);
    if(/\.(czi|vsi|ims)$/i.test(f.name)) j.channels.sort((a,b)=>rank(a)-rank(b));
    const raw=j.channels.filter(c=>!c.rgb), roles=rawRoles(f.name,raw);
    for(const [i,c] of j.channels.entries()){
      if(c.rgb){ const g=c.bf?{role:"brightfield",label:""}:guessFull(f.name,await imgColor(c.data)); items.push({name:f.name,data:c.data,color:"auto",um:j.um_per_px||null,file:f.name,note:c.note,...g}); continue; }
      const g=roles[raw.indexOf(c)], multi=j.channels.length>1;
      const color=c.color||(g.role==="dapi"?"grey":PAL[(palI++)%PAL.length]);
      items.push({name:multi?`${f.name} · ${c.label}${c.dye?" ("+c.dye+")":""}`:f.name,data:c.data,ref:c.ref,um:c.um,shape:c.shape,note:c.note,color,...g,
        file:f.name,...(c.zs?{zs:{...c.zs},znote:c.zs.note}:{})});
    }
    $("#err").textContent=""; draw();
  }
}
async function addTif(name,data){
  $("#err").textContent="Reading "+name+" …";
  try{
    const res=await fetch("/tif",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({data})});
    const j=await res.json(); if(!res.ok) throw new Error(j.error||res.statusText);
    const multi=j.channels.length>1;
    for(const [i,c] of j.channels.entries()){
      let g=c.rgb||!multi?guessFull(name,await imgColor(c.data)):c.label?guess(c.label):{role:"nuclear",label:"C"+(i+1)};
      if(multi&&!c.label&&c.color==="blue") g={role:"dapi",label:""};
      const color=c.rgb?"auto":(c.color||(g.role==="dapi"?"grey":PAL[(palI++)%PAL.length]));
      items.push({name:multi?`${name} · ${c.label||"channel "+(i+1)}`:name,data:c.data,note:c.note,color,...g});
    }
    $("#err").textContent=""; draw();
  }catch(e){
    $("#err").textContent=/fetch|network|load failed/i.test(e.message)?
      "IF Cleaner is not running any more. Open IF Cleaner again from Applications.":"Could not read "+name+": "+e.message;
  }
}
const ROLES={nuclear:"Nuclear stain",membrane:"Membrane stain",dapi:"DAPI",merged:"Merged with DAPI",brightfield:"Brightfield",ignore:"Ignore"};
const fileKey=it=>it.file||(it.name.includes(" · ")?it.name.split(" · ")[0]:"");
const unitOf=it=>{const k=fileKey(it); return items.filter(i=>fileKey(i)===k);};   // the channels of one file (loose images: all of them)
function draw(){
  const L=$("#flist"); L.innerHTML=""; L.hidden=!items.length;
  drop.classList.toggle("compact",items.length>0);
  $("#drop b").textContent=items.length?"Add more files":"Drop images here or click to choose";
  const groups=[], gi={};
  items.forEach((it,i)=>{const k=fileKey(it); if(!(k in gi)){gi[k]=groups.length; groups.push({key:k,idx:[]});} groups[gi[k]].idx.push(i);});
  if(items.length) L.insertAdjacentHTML("beforeend",`<div class="fcols"><span></span><span>Channel</span><span>Role</span><span>Name</span><span>Colour</span><span></span></div>`);
  L.classList.toggle("loose",groups.some(g=>!g.key));
  groups.forEach(g=>{
    const box=document.createElement("div"); box.className="fgroup";
    const first=items[g.idx[0]], n=g.idx.length;
    if(g.key){
      const ext=(g.key.match(/\.([a-z0-9]+)$/i)||[,""])[1].toUpperCase();
      const G=g.idx.map(i=>items[i]), zs=G.find(i=>i.zs), um=G.map(i=>i.um).find(Boolean);
      const t=(G.find(i=>i.tf)||{}).tf, ns=t&&G.map(natSize).find(Boolean), sz=ns?tfSize(t,...ns):null;
      box.insertAdjacentHTML("beforeend",`<div class="fhead"><span class="ficon">${IC.file}</span><div class="fname"><b title="${esc(g.key)}">${esc(g.key)}</b>
        <div class="meta">${ext?`<i>${ext}</i>`:""}<i>${n} channel${n>1?"s":""}</i>${zs?`<i>Z-stack · ${zs.zs.nz} slices</i>`:""}${um?`<i>${(+um).toFixed(3)} µm/px</i>`:""}${t?`<i class="tfi">✂ ${tfText(t)}${sz?` → ≈ ${sz[0]} × ${sz[1]} px`:""}</i>`:""}</div></div>
        ${t?`<button class="link gundo" title="Remove the crop / rotation of this file">Undo</button>`:""}
        ${zs&&zs.zs.nz>1?`<button class="btn2 sm g3d" title="3D view of this Z-stack: turn it, show surfaces, save snapshots and movies">${IC.cube}<span class="t">3D…</span></button>`:""}
        <button class="btn2 sm gbc" title="Brightness &amp; contrast of the channels of this file, with a live preview">${IC.sun}<span class="t">Brightness / contrast…</span></button>
        <button class="btn2 sm gcrop${t?" on":""}" title="Crop / rotate this file (all its channels together)">${IC.crop}<span class="t">${t?"Edit crop…":"Crop / rotate…"}</span></button>
        <button class="iconbtn gdel" title="Remove this file">${IC.x}</button></div>`);
      box.querySelector(".gdel").onclick=()=>{const del=new Set(g.idx); items=items.filter((_,i)=>!del.has(i)); draw();};
      box.querySelector(".gcrop").onclick=()=>tfOpen(G);
      box.querySelector(".gbc").onclick=()=>bcOpen(G,null);
      const b3=box.querySelector(".g3d"); if(b3) b3.onclick=()=>v3Open(G);
      const u=box.querySelector(".gundo"); if(u) u.onclick=()=>{G.forEach(i=>i.tf=null); draw();};
    }
    g.idx.forEach(i=>box.appendChild(rowOf(items[i],i,!!g.key)));
    L.appendChild(box);
  });
  $("#tools").hidden=!items.length;
  const bo=$("#bcopen"); bo.disabled=!items.some(i=>i.role!=="ignore");
  bo.innerHTML=IC.sun+(items.some(i=>i.bc)?"Brightness &amp; contrast… (set)":"Brightness &amp; contrast…");
  fillRegion(); check(); zBar(); expCheck(); sbFill();
}
function rowOf(it,i,grouped){
  const r=document.createElement("div"); r.className="frow"+(it.role==="ignore"?" off":"");
  const nm=grouped&&it.name.includes(" · ")?it.name.split(" · ").slice(1).join(" · "):it.name;
  const col=["nuclear","membrane","dapi"].includes(it.role), lab=["nuclear","membrane"].includes(it.role);
  const bf=it.role==="brightfield", gl=it.role!=="ignore";   // gl: has Brightness & contrast
  const ring=col&&it.color!=="auto"?SW[it.color]:bf?"#9aa0ab":"var(--line2)";
  const shown=(it.tf||it.bc)&&it._tt?it._tt:it.data;
  r.innerHTML=`<img class="thumb" src="${shown}" style="--ring:${ring}" title="Click to enlarge">
    <div class="fmain"><b title="${esc(it.name)}${it.note?"\n"+esc(it.note):""}">${esc(nm)}</b>${gl?
      `<button type="button" class="bcb${it.bc?" on":""}" title="Brightness &amp; contrast of this channel, with a live preview${it.role==="merged"?" (used when exporting)":""}">${IC.sun}<span>${it.bc?`min ${Math.round(it.bc.lo)} · max ${Math.round(it.bc.hi)}`:"Brightness / contrast"}</span></button>`:
      `<small title="${esc(it.note||"")}">${esc(it.note||ROLES[it.role])}</small>`}</div>
    <div class="fctl">
     <span class="fld f-role"><select class="role" title="What this image shows">${Object.entries(ROLES).map(([k,v])=>`<option value="${k}" ${k===it.role?"selected":""}>${v}</option>`).join("")}</select></span>
     <span class="fld f-name">${it.role==="merged"?`<button class="btn2 sm splitbtn" title="Unmix the merged image into one image per marker">Split…</button>`:
       `<input type="text" value="${esc(it.label)}" placeholder="marker" title="Marker name used in the file names and the slide" ${lab?"":'style="visibility:hidden"'}>`}</span>
     <span class="fld f-col">${col?`<span class="colsel"><span class="sw" style="background:${SW[it.color]}"></span><select class="col" title="Colour in the merge">${COLS.map(c=>`<option value="${c}" ${c===it.color?"selected":""}>${c==="auto"?"as in image":c}</option>`).join("")}</select></span>`:""}</span>
    </div>
    <span class="facts">${grouped?"":`<button class="iconbtn crop${it.tf?" on":""}" title="${it.tf?"Crop / rotate: "+tfText(it.tf)+" (click to change)":"Crop / rotate this image"}">${IC.crop}</button>`}<button class="iconbtn del" title="Remove">${IC.x}</button></span>`;
  if(it.tf||it.bc) tfThumb(it).then(u=>{ const im=r.querySelector("img.thumb"); if(im&&(it.tf||it.bc)) im.src=u; }).catch(()=>{});
  const cb=r.querySelector(".iconbtn.crop"); if(cb) cb.onclick=()=>tfOpen([it]);
  const bb=r.querySelector(".bcb"); if(bb) bb.onclick=()=>bcOpen(unitOf(it),it);
  r.querySelector("select.role").onchange=e=>{it.role=e.target.value; draw();};
  const cs=r.querySelector("select.col"); if(cs) cs.onchange=e=>{it.color=e.target.value; draw();};
  const inp=r.querySelector("input[type=text]"); if(inp) inp.oninput=e=>{it.label=e.target.value.toUpperCase(); fillRegion();};
  r.querySelector(".del").onclick=()=>{items.splice(i,1); draw();};
  r.querySelector("img").onclick=()=>{$("#zoom img").src=(it.tf||it.bc)&&it._tt?it._tt:it.data;$("#zoom").style.display="flex"};
  const sb=r.querySelector(".splitbtn"); if(sb) sb.onclick=()=>openSplit(it);
  return r;
}
function fillRegion(){
  const box=$("#main_region"), cur=new Set(regionPicked());
  const labs=[...new Set(items.filter(i=>["nuclear","membrane"].includes(i.role)).map(i=>i.label).filter(Boolean))];
  box.innerHTML=labs.length?labs.map(l=>`<label class="chk"><input type="checkbox" value="${l}" ${cur.has(l)?"checked":""}><span>${l}</span></label>`).join("")
    :'<span class="hint">Add images first.</span>';
}
function regionPicked(){return [...document.querySelectorAll("#main_region input:checked")].map(e=>e.value);}
function check(){
  const m=items.filter(i=>["nuclear","membrane"].includes(i.role)).length;
  const d=items.some(i=>i.role==="dapi"||i.role==="merged"), dOnly=!m&&items.some(i=>i.role==="dapi");
  const mixed=new Set(items.filter(i=>i.role!=="ignore").map(i=>tfKey(i.tf))).size>1;
  $("#run").disabled=(!m&&!dOnly)||mixed;
  const mg=items.some(i=>i.role==="merged");
  $("#runhint").textContent=!items.length?"Add images first.":mixed?"These files are cropped / rotated differently. Cleaning lays the channels of one sample on top of each other, so they need the same crop: open Crop / rotate on one file and press “Apply to all files”, or set the other files to Ignore.":dOnly?"Only DAPI: background and small specks are removed from DAPI. Debris removal needs a stain next to DAPI.":!m&&mg?"Only a merged image: press “Split into channels…” next to it.":!m?"Mark at least one image as Nuclear stain, Membrane stain or DAPI.":
     d?"Ready to clean.":"No DAPI / merged image: debris removal and the DAPI filter will be skipped.";
}
const drop=$("#drop");
(()=>{ const st=$("#err"), up=()=>{ const t=st.textContent.trim();
    const bad=/^(Could not|Something went wrong|IF Cleaner is not|Nothing)/.test(t);
    st.className="status"+(!t?"":bad?" bad":" info"+(/^(Reading|Choose)/.test(t)?" busy":"")); };
  new MutationObserver(up).observe(st,{childList:true,characterData:true,subtree:true}); })();
$("#run").innerHTML=RUNL; $("#export").textContent=EXPL; $("#bcopen").innerHTML=IC.sun+"Brightness &amp; contrast…";
drop.onclick=()=>$("#pick").click();
$("#pick").onchange=e=>{addFiles(e.target.files); e.target.value="";};
$("#openvsi").onclick=()=>openVsi(null);
["dragenter","dragover"].forEach(ev=>drop.addEventListener(ev,e=>{e.preventDefault();drop.classList.add("over")}));
["dragleave","drop"].forEach(ev=>drop.addEventListener(ev,e=>{e.preventDefault();drop.classList.remove("over")}));
drop.addEventListener("drop",e=>addFiles(e.dataTransfer.files));
const PRESETS={gentle:{dt:0.12,dd:0.2,hint:"Keeps more. Use if real cells disappear (red outlines on cells in QC)."},
  normal:{dt:0.2,dd:0.35,hint:"Good for most images."},
  strong:{dt:0.3,dd:0.5,hint:"Removes more. Use if haze or junk blobs remain."}};
const sync=()=>{$("#v_dt").textContent=$("#dapi_threshold").value;$("#v_dd").textContent=$("#debris_dapi").value;
  const m=Object.entries(PRESETS).find(([k,p])=>p.dt==+$("#dapi_threshold").value&&p.dd==+$("#debris_dapi").value);
  document.querySelectorAll("#strength button").forEach(b=>b.classList.toggle("on",!!m&&b.dataset.s===m[0]));
  $("#shint").textContent=m?m[1].hint:"Custom (set in Advanced).";};
document.querySelectorAll("#strength button").forEach(b=>b.onclick=()=>{
  const p=PRESETS[b.dataset.s]; $("#dapi_threshold").value=p.dt; $("#debris_dapi").value=p.dd; sync();});
$("#dapi_threshold").oninput=sync;$("#debris_dapi").oninput=sync;sync();
const syncB=()=>{$("#v_gm").textContent=(+$("#gamma").value).toFixed(2);$("#v_bf").textContent=(+$("#bf_dim").value).toFixed(2)};
$("#gamma").oninput=syncB;$("#bf_dim").oninput=syncB;syncB();

let species="human";
function setSpecies(sp){
  species=sp;
  document.querySelectorAll("#species button").forEach(b=>b.classList.toggle("on",b.dataset.sp===sp));
  $("#nuclear_dots").checked=(sp==="mouse");
  try{localStorage.setItem("ifc_species",sp)}catch(e){}
}
document.querySelectorAll("#species button").forEach(b=>b.onclick=()=>setSpecies(b.dataset.sp));
try{setSpecies(localStorage.getItem("ifc_species")||"human")}catch(e){setSpecies("human")}

function openSplit(it){
  const B=$("#split"); B.hidden=false;
  let rows=genes(it.name).map((g,k)=>({name:g.gene,color:g.wl?WLCOL[g.wl]:PAL[k%PAL.length]}));
  if(!rows.length) rows=[{name:"",color:"green"},{name:"",color:"red"}];
  const hasD=items.some(i=>i.role==="dapi");
  const render=()=>{
    B.innerHTML=`<b>Split “${it.name}” into channels</b>
      <p class="hint">Give each marker the colour it has <i>in this merged image</i>. ${hasD?"The DAPI image is subtracted first.":"No DAPI image added: DAPI is taken as the blue part. Adding the DAPI file (often c1) first gives a cleaner split."}</p>
      ${rows.map((r,k)=>`<div class="srow"><input type="text" data-k="${k}" value="${r.name}" placeholder="marker name">
        <span class="sw" style="background:${SW[r.color]}"></span><select data-k="${k}">${COLS.filter(c=>c!=="auto").map(c=>`<option ${c===r.color?"selected":""}>${c}</option>`).join("")}</select>
        <button class="link" data-del="${k}">remove</button></div>`).join("")}
      <div class="srow"><button class="link" id="sadd">+ add a channel</button></div>
      <div class="srow"><button class="small" id="sgo">Split</button><button class="ghost" id="scancel">Cancel</button></div>`;
    B.querySelectorAll("input[data-k]").forEach(e=>e.oninput=()=>rows[+e.dataset.k].name=e.value.toUpperCase());
    B.querySelectorAll("select[data-k]").forEach(e=>e.onchange=()=>{rows[+e.dataset.k].color=e.value;render();});
    B.querySelectorAll("[data-del]").forEach(e=>e.onclick=()=>{rows.splice(+e.dataset.del,1);render();});
    $("#sadd").onclick=()=>{rows.push({name:"",color:PAL[rows.length%PAL.length]});render();};
    $("#scancel").onclick=()=>{B.hidden=true;};
    $("#sgo").onclick=async()=>{
      const ch=rows.filter(r=>r.name.trim()); if(!ch.length) return;
      $("#sgo").disabled=true; $("#sgo").textContent="Splitting…";
      try{
        const d=items.find(i=>i.role==="dapi");
        const res=await fetch("/split",{method:"POST",headers:{"Content-Type":"application/json"},
          body:JSON.stringify({merged:it.data,dapi:d?d.data:null,channels:ch.map(r=>({name:r.name.trim(),color:r.color}))})});
        const j=await res.json(); if(!res.ok) throw new Error(j.error||res.statusText);
        it.role="ignore";
        j.channels.forEach(c=>{
          const isD=c.name==="DAPI";
          items.push({name:`${it.name} · ${c.name}`,data:c.data,note:c.note,color:c.color,tf:it.tf||null,
            role:isD?"dapi":MEM.includes(c.name)?"membrane":"nuclear",label:isD?"":c.name});
        });
        B.hidden=true; draw();
      }catch(e){ $("#sgo").disabled=false; $("#sgo").textContent="Split"; $("#err").textContent="Could not split: "+e.message; }
    };
  };
  render();
}

const fileOut=i=>({name:i.name,file:i.file||null,role:i.role,label:i.label,data:i.ref?null:i.data,ref:i.ref||null,um:i.um||null,color:i.color,
  gain:1,bc:i.bc?{lo:i.bc.lo,hi:i.bc.hi}:null,note:i.note||"",znote:i.zs?i.znote:null,zstep:i.zs?i.zs.step:null,
  tf:tfIdent(i.tf)?null:{angle:i.tf.angle,flipx:i.tf.flipx,flipy:i.tf.flipy,crop:i.tf.crop}});
let EXPC=false;                                        // true once the user picked images to export
function expCheck(){                                   // returns the images picked for export
  const L=items.filter(i=>i.role!=="ignore"), hasBF=L.some(i=>i.role==="brightfield");
  L.forEach(i=>{ if(!EXPC||i.exp===undefined) i.exp=hasBF?i.role==="brightfield":true; });   // default: brightfield, else all
  const multi=new Set(L.map(fileKey)).size>1, box=$("#expwhat");
  const nm=i=>({dapi:"DAPI",brightfield:"Brightfield",merged:"Merged"}[i.role]||i.label||i.name);
  const fs=i=>multi&&fileKey(i)?fileKey(i).replace(/\.[^.]+$/,"")+" · ":"";
  const sw=i=>["nuclear","membrane","dapi"].includes(i.role)?SW[i.color]:i.role==="brightfield"?"#9aa0ab":SW.auto;
  box.innerHTML=L.length?L.map((i,k)=>`<button type="button" class="chip${i.exp?" on":""}" data-k="${k}" title="${esc(i.name)}"><span class="sw" style="background:${sw(i)}"></span><span class="t">${esc(fs(i)+nm(i))}</span></button>`).join("")
    :'<span class="hint">Add images first.</span>';
  box.querySelectorAll(".chip").forEach(b=>b.onclick=()=>{ EXPC=true; const it=L[+b.dataset.k]; it.exp=!it.exp; expCheck(); });
  $("#expbf").hidden=!hasBF; $("#expall").hidden=!L.length;
  const P=L.filter(i=>i.exp), b=$("#export");
  if(!b.querySelector(".spin")){ b.disabled=!P.length; b.textContent=!L.length?EXPL:P.length?`Export ${P.length} image${P.length>1?"s":""} to PNG + PowerPoint`:"Pick at least one image"; }
  return P;
}
$("#expall").onclick=()=>{ EXPC=true; items.forEach(i=>i.exp=true); expCheck(); };
$("#expbf").onclick=()=>{ EXPC=true; items.forEach(i=>i.exp=i.role==="brightfield"); expCheck(); };
$("#export").onclick=async()=>{
  $("#err").textContent="";
  const L=expCheck();
  if(!L.length) return;
  const b=$("#export"); b.disabled=true; b.innerHTML='<span class="spin"></span>Exporting…';
  const payload={name:stem(),species,files:L.map(fileOut),
    settings:{brightness:1,scalebar_um:$("#scalebar_um").value===""?50:+$("#scalebar_um").value,...sbStyle()}};
  try{
    const r=await fetch("/export",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
    const j=await r.json(); if(!r.ok) throw new Error(j.error||r.statusText);
    showExport(j);
  }catch(err){
    $("#err").textContent=/fetch|network|load failed/i.test(err.message)?"IF Cleaner is not running any more. Open IF Cleaner again from Applications.":"Could not export: "+err.message;
  }
  b.textContent=EXPL; expCheck();
};
const figure=(j,i,name)=>`<figure><img src="${i.preview}"><figcaption><span>${name}</span><a class="dlone" href="/file/${j.run}/${i.file}" title="Download this picture (PNG, full size)">${IC.dl}</a></figcaption></figure>`;
const pptxLink=j=>`<a class="dlbtn" href="/file/${j.run}/${encodeURIComponent(j.pptx)}">${IC.slides}<span><b>PowerPoint slide</b><small>all images on one slide · .pptx</small></span></a>`;
function downloads(j,n,exp){
  return `<div class="dl"><h2>Download</h2><div class="dlrow">
    <a class="dlbtn main" href="/zip/${j.run}/pictures">${IC.images}<span><b>All pictures</b><small>${n} PNG image${n>1?"s":""}, full size · .zip</small></span></a>
    ${j.pptx?pptxLink(j):`<button class="dlbtn" id="mkpptx">${IC.slides}<span><b>Make PowerPoint slide</b><small>all images and merges on one slide</small></span></button>`}
    <a class="dlbtn" href="/zip/${j.run}">${IC.box}<span><b>Everything</b><small>${exp?"pictures, slide and report":"pictures, .tif data, QC image and report"} · .zip</small></span></a>
    <button class="dlbtn" id="reveal">${IC.folder}<span><b>Show in Finder</b><small>open the results folder on this Mac</small></span></button>
   </div>
   <div class="dlfoot"><span>Everything is also saved in <code>${j.folder}</code></span><button class="small restart">Start over with a new image</button></div></div>`;
}
function wireDownloads(R,j){
  const post=(url,body)=>fetch(url,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  const mk=R.querySelector("#mkpptx");
  if(mk) mk.onclick=async()=>{
    mk.disabled=true; mk.querySelector("b").textContent="Making the slide…";
    try{
      const r=await post("/makepptx",{run:j.run}), k=await r.json(); if(!r.ok) throw new Error(k.error||r.statusText);
      j.pptx=k.pptx; const t=document.createElement("div"); t.innerHTML=pptxLink(j); const a=t.firstElementChild;
      mk.replaceWith(a); a.click();
    }catch(e){ mk.disabled=false; mk.querySelector("b").textContent="Make PowerPoint slide"; mk.querySelector("small").textContent="Could not make it: "+e.message; }
  };
  R.querySelector("#reveal").onclick=async()=>{ try{ const r=await post("/reveal",{run:j.run}); if(!r.ok) throw 0; }catch(e){ R.querySelector("#reveal small").textContent="Could not open it. The path is below."; } };
}
const tfStat=rep=>{ const t=rep.transform, n=rep.transforms?Object.keys(rep.transforms).length:0;
  return t?`<span class="stat">✂ ${t.rotation_deg_clockwise?"rotated, ":""}${t.flip_left_right||t.flip_up_down?"flipped, ":""}${t.crop_fraction_x0y0x1y1?"cropped, ":""}${t.output_size_px.join(" × ")} px</span>`
    :n?`<span class="stat">✂ ${n} image${n>1?"s":""} cropped / rotated, each with its own file’s crop</span>`:""; };
const cgChips=rep=>(rep.channel_brightness?Object.entries(rep.channel_brightness).map(([k,v])=>`<span class="stat">☀ ${esc(k)} ${(+v).toFixed(1)}×</span>`).join(""):"")
  +(rep.display_range?Object.entries(rep.display_range).map(([k,v])=>`<span class="stat">☀ ${esc(k)} min ${Math.round(v[0])} · max ${Math.round(v[1])}</span>`).join(""):"");
function showExport(j){
  const R=$("#results"); R.hidden=false; const rep=j.report;
  R.innerHTML=`<div class="rhead"><div class="chead" style="margin:0"><span class="num ok">${IC.check}</span><div><h2>Exported</h2><p class="sub">${esc(j.run)}</p></div></div><button class="btn2 restart" title="Clears the page for the next image. Your results stay saved in the folder below.">Start over</button></div>
   <div class="stats"><span class="stat">${j.images.length} image${j.images.length>1?"s":""}, not cleaned</span>${rep.scale_bar_um?`<span class="stat">scale bar = ${rep.scale_bar_um} µm, ${rep.scale_bar_thickness==="auto"?"auto thickness":rep.scale_bar_thickness+" px thick"}, ${SBNAME[rep.scale_bar_color]||"white"}</span>`:`<span class="stat">no scale bar (pixel size unknown)</span>`}${cgChips(rep)}${rep.z_projection?`<span class="stat">${rep.z_projection}</span>`:""}${tfStat(rep)}</div>
   <div class="grid">${j.images.map(i=>figure(j,i,i.name)).join("")}</div>
   ${downloads(j,j.images.length,true)}`;
  R.querySelectorAll("img").forEach(im=>im.onclick=()=>{$("#zoom img").src=im.src;$("#zoom").style.display="flex"});
  R.querySelectorAll(".restart").forEach(b=>b.onclick=startOver);
  wireDownloads(R,j);
  R.scrollIntoView({behavior:"smooth"});
}
$("#run").onclick=async()=>{
  $("#err").textContent="";
  const b=$("#run"); b.disabled=true; b.innerHTML='<span class="spin"></span>Cleaning… (usually 10–60 s)';
  const payload={name:stem(),species,files:items.map(fileOut),
    settings:{nucleus:$("#nucleus").value.trim()||"auto",dapi_threshold:+$("#dapi_threshold").value,debris_dapi:+$("#debris_dapi").value,
      gate:$("#gate").checked,debris:$("#debris").checked,background:$("#background").checked,main_region:regionPicked(),
      brightness:1,gamma:+$("#gamma").value,nuclear_dots:$("#nuclear_dots").checked,
      scalebar_um:$("#scalebar_um").value===""?50:+$("#scalebar_um").value,...sbStyle(),bf_dim:+$("#bf_dim").value,pptx:$("#pptx").checked}};
  try{
    const r=await fetch("/run",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
    const j=await r.json();
    if(!r.ok) throw new Error(j.error||r.statusText);
    show(j);
  }catch(e){
    const down=/fetch|network|load failed/i.test(e.message);
    $("#err").textContent=down
      ? "IF Cleaner is not running any more (it was quit or closed). Open IF Cleaner again from Applications, then add the images and press Clean."
      : "Something went wrong: "+e.message;
  }
  b.innerHTML=RUNL; check();
};
function startOver(){                                  // back to a fresh page, as when the app is first opened
  try{history.scrollRestoration="manual"}catch(e){}
  window.scrollTo(0,0); location.reload();
}
function show(j){
  const R=$("#results"); R.hidden=false;
  const rep=j.report, qc=j.images.find(i=>i.name==="QC");
  const pretty=n=>n.replace(/_clean$/,"").replace("merged_noDAPI","merged (no DAPI)").replace("merged_brightfield","merged + brightfield").replace(/_/g," ");
  R.innerHTML=`<div class="rhead"><div class="chead" style="margin:0"><span class="num ok">${IC.check}</span><div><h2>Cleaned</h2><p class="sub">${esc(j.run)} · ${j.seconds} s</p></div></div><button class="btn2 restart" title="Clears the page for the next image. Your results stay saved in the folder below.">Start over</button></div>
   <div class="tiles"><div class="tile"><b>${rep.debris_removed}</b><span>debris removed</span></div><div class="tile"><b>${rep.specks_removed}</b><span>specks removed</span></div>
   <div class="tile"><b>${rep.nucleus_px} px</b><span>nucleus size (${rep.nucleus_size_source})</span></div></div>
   <div class="stats"><span class="stat">DAPI: ${rep.dapi}</span>${rep.scale_bar_um?`<span class="stat">scale bar = ${rep.scale_bar_um} µm (${rep.scale_bar_px} px long, ${rep.scale_bar_thickness_px} px thick, ${SBNAME[rep.scale_bar_color]||"white"})</span>`:""}${rep.brightfield?`<span class="stat">brightfield in merge</span>`:""}${cgChips(rep)}${rep.z_projection?`<span class="stat">${rep.z_projection}</span>`:""}${tfStat(rep)}</div>
   ${rep.warning?`<p class="err">${rep.warning}</p>`:""}${rep.mode?`<p class="hint">${esc(rep.mode)}</p>`:""}
   <h3 class="qch">Quality check <span class="mute">· left = before, right = after</span></h3><div class="legend"><span><i style="background:#ff2828"></i>debris removed</span><span><i style="background:#ffa000"></i>specks removed</span>
   <span><i style="background:#4682ff"></i>DAPI area (nuclear signal kept inside)</span><span><i style="background:#3cff3c"></i>main region</span></div>
   <img class="qc" src="${qc.preview}">
   <div class="grid">${j.images.filter(i=>i.name!=="QC").map(i=>figure(j,i,pretty(i.name))).join("")}</div>
   ${downloads(j,j.images.filter(i=>i.name!=="QC").length,false)}`;
  R.querySelectorAll("img").forEach(im=>im.onclick=()=>{$("#zoom img").src=im.src;$("#zoom").style.display="flex"});
  R.querySelectorAll(".restart").forEach(b=>b.onclick=startOver);
  wireDownloads(R,j);
  R.scrollIntoView({behavior:"smooth"});
}
$("#zoom").onclick=()=>$("#zoom").style.display="none";

// ------------------------------------------------ Z-stacks (one choice for all channels of a file)
const ZS={sid:null,nz:1,step:null,z:1,mode:"max",z0:1,z1:1,view:"slice",ci:0,req:0,every:1,lazy:false,spr:0.3,nch:1,busy:false};
function zBar(){
  const by={}; items.forEach(i=>{if(i.zs&&!by[i.zs.sid]) by[i.zs.sid]=i;});
  const many=Object.keys(by).length>1;
  $("#zbar").hidden=!Object.keys(by).length;
  $("#zbar").innerHTML=Object.values(by).map(i=>`<div class="tool"><span class="ticon">${IC.layers}</span>
    <div class="ttext"><b>Z-stack${many?" · "+esc(i.file):""}</b><span>${i.zs.nz} slices${i.zs.step?`, ${+i.zs.step.toFixed(2)} µm apart`:""} · now: ${esc(i.znote)}</span></div>
    <button class="btn2 sm" data-z3d="${i.zs.sid}" title="3D view: turn it, show surfaces, save snapshots and movies">3D view…</button>
    <button class="btn2 sm" data-zsid="${i.zs.sid}">Choose slices…</button></div>`).join("");
  $("#zbar").querySelectorAll("[data-zsid]").forEach(b=>b.onclick=()=>zOpen(b.dataset.zsid));
  $("#zbar").querySelectorAll("[data-z3d]").forEach(b=>b.onclick=()=>v3Open(zItems(b.dataset.z3d)));
}
const zItems=sid=>items.filter(i=>i.zs&&i.zs.sid===sid);
function zSync(){
  $("#zsl").value=ZS.z; $("#zlab").textContent=`slice ${ZS.z} of ${ZS.nz}`+(ZS.step?` (z = ${+((ZS.z-1)*ZS.step).toFixed(2)} µm)`:"");
  document.querySelectorAll("#zmode button").forEach(b=>b.classList.toggle("on",b.dataset.m===ZS.mode));
  document.querySelectorAll("#zviewmode button").forEach(b=>b.classList.toggle("on",b.dataset.v===ZS.view));
  $("#zrange").hidden=ZS.mode==="slice"; $("#z0").value=ZS.z0; $("#z1").value=ZS.z1;
  $("#zone").textContent=ZS.mode==="slice"?`uses slice ${ZS.z} (move the slider to pick it)`:"";
  $("#zevery").value=ZS.every;
  const n=ZS.mode==="slice"?1:Math.floor((Math.max(ZS.z0,ZS.z1)-Math.min(ZS.z0,ZS.z1))/ZS.every)+1;
  const sp=ZS.step&&ZS.mode!=="slice"?` (${+(ZS.every*ZS.step).toFixed(2)} µm apart)`:"";
  const sec=n*ZS.nch*ZS.spr, t=sec<60?`${Math.max(1,Math.round(sec))} s`:`${(sec/60).toFixed(1)} min`;
  $("#zest").hidden=!ZS.lazy;
  $("#zest").textContent=ZS.lazy?`This file is read from disk: Apply reads ${n} slice${n>1?"s":""}${sp} × ${ZS.nch} channels, about ${t}.`+
    (ZS.blocks?" Imaris files keep slices in blocks, so “every Nth slice” is not faster here; the time is mostly reading the file over the network.":
     ZS.mode!=="slice"&&ZS.step&&ZS.step<0.5&&ZS.every===1?" Slices are very thin; “every 5th slice” gives almost the same max projection, much faster.":""):"";
}
const zDesc=()=>ZS.mode==="slice"?`single slice ${ZS.z}`:`${ZS.mode==="max"?"max projection":"average"} of slices ${Math.min(ZS.z0,ZS.z1)}–${Math.max(ZS.z0,ZS.z1)}${ZS.every>1?`, every ${ZS.every}`:""}`;
async function zShow(){
  const id=++ZS.req, res=ZS.view==="result";
  const body=res?{sid:ZS.sid,ci:ZS.ci,mode:ZS.mode,z0:(ZS.mode==="slice"?ZS.z:ZS.z0)-1,z1:ZS.z1-1,every:ZS.every}:{sid:ZS.sid,ci:ZS.ci,mode:"slice",z0:ZS.z-1};
  if(ZS.busy) return;
  $("#ztag").textContent=(res?"result: "+zDesc():`slice ${ZS.z} of ${ZS.nz}`)+(ZS.lazy&&res&&ZS.mode!=="slice"?" · loading preview…":"");
  try{
    const r=await fetch("/zview",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
    const j=await r.json(); if(!r.ok) throw new Error(j.error||r.statusText);
    if(id===ZS.req){ $("#zimg").src=j.data;
      if(res) $("#ztag").textContent="result: "+zDesc()+(j.preview_slices?` · quick preview from ${j.preview_slices} slices`:""); }
  }catch(e){ if(id===ZS.req) $("#ztag").textContent="Could not show: "+e.message; }
}
function zOpen(sid){
  const L=zItems(sid); if(!L.length) return; const z=L[0].zs;
  Object.assign(ZS,{sid,nz:z.nz,step:z.step,mode:z.mode,z0:z.z0,z1:z.z1,view:"slice",every:z.every||1,lazy:!!z.lazy,spr:z.sec_per_read||0.3,nch:L.length,blocks:!!z.blocks});
  ZS.z=z.mode==="slice"?z.z0:Math.round((z.z0+z.z1)/2);
  if(z.lazy&&!z.chosen) Object.assign(ZS,{mode:"max",z0:1,z1:z.nz});   // file on disk: opened on its middle slice; suggest a max projection
  const rank=i=>({dapi:0,brightfield:1}[i.role]??2); L.sort((a,b)=>rank(a)-rank(b));
  $("#zch").innerHTML=L.map(i=>`<option value="${i.zs.ci}">${i.role==="dapi"?"DAPI":i.label||i.role} · ${i.name.split(" · ").pop()}</option>`).join("");
  ZS.ci=+$("#zch").value; $("#ztitle").textContent="Z-stack — "+L[0].file;
  $("#zsl").max=ZS.nz; ["#z0","#z1"].forEach(k=>$(k).max=ZS.nz);
  $("#zimg").removeAttribute("src"); $("#zm").classList.add("on"); zSync(); zShow();
}
const zClose=()=>$("#zm").classList.remove("on");
const zGo=z=>{ZS.z=Math.min(Math.max(1,z),ZS.nz); ZS.view="slice"; zSync(); zShow();};
$("#zsl").oninput=e=>zGo(+e.target.value);
$("#zprev").onclick=()=>zGo(ZS.z-1); $("#znext").onclick=()=>zGo(ZS.z+1);
$("#zch").onchange=e=>{ZS.ci=+e.target.value; zShow();};
document.querySelectorAll("#zviewmode button").forEach(b=>b.onclick=()=>{ZS.view=b.dataset.v; zSync(); zShow();});
document.querySelectorAll("#zmode button").forEach(b=>b.onclick=()=>{ZS.mode=b.dataset.m; ZS.view="result"; zSync(); zShow();});
const zRange=()=>{ZS.z0=Math.min(Math.max(1,+$("#z0").value||1),ZS.nz); ZS.z1=Math.min(Math.max(1,+$("#z1").value||ZS.nz),ZS.nz); ZS.view="result"; zSync(); zShow();};
$("#z0").onchange=zRange; $("#z1").onchange=zRange;
$("#zevery").onchange=e=>{ZS.every=Math.min(Math.max(1,Math.round(+e.target.value)||1),ZS.nz); ZS.view="result"; zSync(); zShow();};
$("#zset0").onclick=()=>{ZS.z0=ZS.z; if(ZS.z1<ZS.z0) ZS.z1=ZS.nz; ZS.view="result"; zSync(); zShow();};
$("#zset1").onclick=()=>{ZS.z1=ZS.z; if(ZS.z0>ZS.z1) ZS.z0=1; ZS.view="result"; zSync(); zShow();};
$("#zall").onclick=()=>{ZS.z0=1; ZS.z1=ZS.nz; if(ZS.mode==="slice") ZS.mode="max"; ZS.view="result"; zSync(); zShow();};
$("#zx").onclick=zClose; $("#zcancel").onclick=zClose;
$("#zm").addEventListener("pointerdown",e=>{if(e.target.id==="zm") zClose();});
document.addEventListener("keydown",e=>{
  if(!$("#zm").classList.contains("on")) return;
  if(e.key==="Escape") zClose();
  if(document.activeElement&&document.activeElement.tagName==="INPUT"&&document.activeElement.type==="number") return;
  if(e.key==="ArrowLeft"){e.preventDefault(); zGo(ZS.z-1);} if(e.key==="ArrowRight"){e.preventDefault(); zGo(ZS.z+1);}
});
$("#zok").onclick=async()=>{
  const b=$("#zok"); b.disabled=true; b.textContent="Applying…";
  const z0=ZS.mode==="slice"?ZS.z:Math.min(ZS.z0,ZS.z1), z1=ZS.mode==="slice"?ZS.z:Math.max(ZS.z0,ZS.z1);
  try{
    const post=(u,body)=>fetch(u,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
    const every=ZS.mode==="slice"?1:ZS.every, sid=ZS.sid;
    const r=await post("/zapply",{sid,mode:ZS.mode,z0:z0-1,z1:z1-1,every});
    let j=await r.json(); if(!r.ok) throw new Error(j.error||r.statusText);
    if(j.job){                                         // read from disk in the background: show progress
      ZS.busy=true; const jid=j.job, t0=Date.now(), reads=(Math.floor((z1-z0)/every)+1)*ZS.nch;
      while(true){
        await new Promise(res=>setTimeout(res,700));
        const q=await post("/job",{job:jid}), k=await q.json(); if(!q.ok) throw new Error(k.error||q.statusText);
        if(k.done){ j=k.result; ZS.spr=Math.max(0.02,(Date.now()-t0)/1000/reads); zItems(sid).forEach(it=>it.zs.sec_per_read=ZS.spr); break; }
        const pc=Math.round(100*k.progress); b.textContent=`Reading… ${pc}%`; $("#ztag").textContent=`reading slices from disk… ${pc}%`;
      }
      ZS.busy=false;
    }
    zItems(ZS.sid).forEach(it=>{
      const c=j.channels.find(x=>x.ci===it.zs.ci); if(!c) return;
      it.note=(it.note||"").includes(it.znote)?it.note.replace(it.znote,c.znote):[it.note,c.znote].filter(Boolean).join(", ");
      Object.assign(it,{ref:c.ref,data:c.data,shape:c.shape,znote:c.znote}); delete it.big; delete it.base;
      Object.assign(it.zs,{mode:ZS.mode,z0,z1,every,chosen:true});
    });
    zClose(); draw();
  }catch(e){ ZS.busy=false; $("#ztag").textContent="Could not apply: "+e.message; }
  b.disabled=false; b.textContent="Apply";
};

// ------------------------------------------------ crop / rotate (each file on its own; "Apply to all files" for one sample in several files)
const tfIdent=t=>!t||(!t.angle&&!t.flipx&&!t.flipy&&!t.crop);
const tfKey=t=>tfIdent(t)?"":[t.angle,+t.flipx,+t.flipy,(t.crop||[]).join(",")].join("|");
const E={angle:0,flipx:false,flipy:false,box:null,img:null,drag:null};   // box: centre-relative, in units of the image's long side
let TU=[];                                           // the images the open window applies to (the channels of one file)
const wrapA=a=>{a=((a+180)%360+360)%360-180; return a===-180?180:Math.round(a*10)/10;};
function tfText(t){
  const p=[];
  if(t.angle) p.push(`rotated ${Math.abs(t.angle)}° ${t.angle>0?"clockwise":"anticlockwise"}`);
  if(t.flipx) p.push("flipped ↔"); if(t.flipy) p.push("flipped ↕");
  if(t.crop) p.push("cropped");
  return p.join(", ");
}
const natSize=it=>it.shape?[it.shape[1],it.shape[0]]:(!it.ref&&!it.file&&it.nat)?it.nat:null;   // full size in pixels, when known
function tfSize(t,w,h){
  const r=t.angle*Math.PI/180, c=Math.abs(Math.cos(r)), s=Math.abs(Math.sin(r));
  let W=Math.round(w*c+h*s), H=Math.round(w*s+h*c);
  if(t.crop){W=Math.round((t.crop[2]-t.crop[0])*W); H=Math.round((t.crop[3]-t.crop[1])*H);}
  return [W,H];
}
function tfCanvas(im,t,maxSide){                     // same steps as the server: flip, rotate clockwise, crop
  const w=im.naturalWidth||im.width, h=im.naturalHeight||im.height, r=t.angle*Math.PI/180, c=Math.abs(Math.cos(r)), s=Math.abs(Math.sin(r));
  const W=w*c+h*s, H=w*s+h*c, q=t.crop||[0,0,1,1], cw=(q[2]-q[0])*W, ch=(q[3]-q[1])*H, k=Math.min(1,maxSide/Math.max(cw,ch));
  const cv=document.createElement("canvas"); cv.width=Math.max(1,Math.round(cw*k)); cv.height=Math.max(1,Math.round(ch*k));
  const x=cv.getContext("2d"); x.fillStyle="#000"; x.fillRect(0,0,cv.width,cv.height);
  x.scale(k,k); x.translate(W/2-q[0]*W,H/2-q[1]*H); x.rotate(r); x.scale(t.flipx?-1:1,t.flipy?-1:1);
  x.imageSmoothingQuality="high"; x.drawImage(im,-w/2,-h/2); return cv;
}
async function tfThumb(it){                          // the picture as it will come out (crop, min / max), for the file list
  const src=it.bc?await getBase(it):it.data;
  const k=tfKey(it.tf)+"#"+(it.bc?it.bc.lo+","+it.bc.hi:"")+"#"+src.length+src.slice(-24);
  if(it._tk!==k){
    const im=await loadImg(src);
    if(!it.file&&!it.ref) it.nat=[im.naturalWidth,im.naturalHeight];
    let c=im;
    if(it.bc){                                       // min / max on every colour component, as the server does
      const k2=Math.min(1,1200/Math.max(im.naturalWidth,im.naturalHeight));
      c=document.createElement("canvas"); c.width=Math.max(1,Math.round(im.naturalWidth*k2)); c.height=Math.max(1,Math.round(im.naturalHeight*k2));
      const x=c.getContext("2d"); x.drawImage(im,0,0,c.width,c.height);
      const d=x.getImageData(0,0,c.width,c.height), p=d.data, L=mkLut(it.bc.lo,it.bc.hi);
      for(let j=0;j<p.length;j+=4){p[j]=L[p[j]];p[j+1]=L[p[j+1]];p[j+2]=L[p[j+2]];}
      x.putImageData(d,0,0);
    }
    it._tt=tfCanvas(c,it.tf||{angle:0,flipx:false,flipy:false,crop:null},1200).toDataURL("image/jpeg",0.92); it._tk=k;
  }
  return it._tt;
}
function rb(){                                       // rotated canvas size (long side of the image = 1)
  const n=Math.max(E.w,E.h), wn=E.w/n, hn=E.h/n, r=E.angle*Math.PI/180, c=Math.abs(Math.cos(r)), s=Math.abs(Math.sin(r));
  return {W:wn*c+hn*s,H:wn*s+hn*c};
}
function outSize(){
  const r=E.angle*Math.PI/180, c=Math.abs(Math.cos(r)), s=Math.abs(Math.sin(r));
  let w=Math.round(E.ow*c+E.oh*s), h=Math.round(E.ow*s+E.oh*c);
  const cr=cropOf(); if(cr){w=Math.round((cr[2]-cr[0])*w); h=Math.round((cr[3]-cr[1])*h);}
  return [w,h];
}
function cropOf(){
  if(!E.box) return null;
  const {W,H}=rb(), f=v=>Math.min(Math.max(v,0),1);
  const c=[f(E.box.x0/W+.5),f(E.box.y0/H+.5),f(E.box.x1/W+.5),f(E.box.y1/H+.5)].map(v=>+v.toFixed(5));
  return (c[2]-c[0]<0.01||c[3]-c[1]<0.01)?null:c;
}
function tfDraw(){
  const cv=$("#tcv"); if(!E.img) return;
  const {W,H}=rb(), maxW=$("#tfwrap").clientWidth, maxH=Math.max(240,window.innerHeight*0.58);
  const k=Math.min(maxW/W,maxH/H), cw=Math.max(1,Math.round(W*k)), ch=Math.max(1,Math.round(H*k)), dpr=window.devicePixelRatio||1;
  if(cv.width!==Math.round(cw*dpr)||cv.height!==Math.round(ch*dpr)){cv.width=Math.round(cw*dpr); cv.height=Math.round(ch*dpr);}
  cv.style.width=cw+"px"; cv.style.height=ch+"px"; E.k=k; E.cw=cw; E.ch=ch;
  const x=cv.getContext("2d"), n=Math.max(E.w,E.h);
  x.setTransform(dpr,0,0,dpr,0,0); x.fillStyle="#000"; x.fillRect(0,0,cw,ch);
  x.save(); x.translate(cw/2,ch/2); x.rotate(E.angle*Math.PI/180); x.scale(E.flipx?-1:1,E.flipy?-1:1); x.scale(k/n,k/n);
  x.imageSmoothingQuality="high"; x.drawImage(E.img,-E.w/2,-E.h/2); x.restore();
  if($("#tfgrid").checked){
    x.strokeStyle="rgba(255,255,255,.22)"; x.lineWidth=1; const g=Math.max(cw,ch)/12;
    x.beginPath(); for(let gx=cw/2%g;gx<cw;gx+=g){x.moveTo(gx+.5,0);x.lineTo(gx+.5,ch);} for(let gy=ch/2%g;gy<ch;gy+=g){x.moveTo(0,gy+.5);x.lineTo(cw,gy+.5);} x.stroke();
  }
  if(E.box){
    const b=E.box, X0=cw/2+b.x0*k, Y0=ch/2+b.y0*k, X1=cw/2+b.x1*k, Y1=ch/2+b.y1*k;
    x.fillStyle="rgba(0,0,0,.6)"; x.beginPath(); x.rect(0,0,cw,ch); x.rect(X0,Y0,X1-X0,Y1-Y0); x.fill("evenodd");
    x.strokeStyle="rgba(255,255,255,.5)"; x.lineWidth=1; x.beginPath();
    for(const t of [1/3,2/3]){x.moveTo(X0+(X1-X0)*t,Y0);x.lineTo(X0+(X1-X0)*t,Y1);x.moveTo(X0,Y0+(Y1-Y0)*t);x.lineTo(X1,Y0+(Y1-Y0)*t);} x.stroke();
    x.strokeStyle="#fff"; x.lineWidth=2; x.strokeRect(X0,Y0,X1-X0,Y1-Y0);
    x.fillStyle="#fff"; for(const [hx,hy] of [[X0,Y0],[X1,Y0],[X0,Y1],[X1,Y1]]) x.fillRect(hx-5,hy-5,10,10);
  }
  const o=outSize(); $("#tfout").textContent=`result ≈ ${o[0]} × ${o[1]} px`;
}
function syncAng(){ $("#tfang").value=E.angle; $("#tfangn").value=E.angle;
  $("#tffx").classList.toggle("on",E.flipx); $("#tffy").classList.toggle("on",E.flipy); }
async function tfLoad(idx){
  const it=items[idx]; let src=it.data;
  if(it.ref){
    if(!it.big){
      const r=await fetch("/preview",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({ref:it.ref})});
      const j=await r.json(); if(!r.ok) throw new Error(j.error||r.statusText); it.big=j.data;
    }
    src=it.big;
  }
  const im=new Image(); im.src=src; await im.decode();
  E.img=im; E.w=im.naturalWidth; E.h=im.naturalHeight;
  E.ow=it.shape?it.shape[1]:E.w; E.oh=it.shape?it.shape[0]:E.h;
  tfDraw();
}
async function tfOpen(unit){
  TU=unit; const t=unit.find(i=>i.tf)?.tf||{angle:0,flipx:false,flipy:false,crop:null};
  Object.assign(E,{angle:t.angle,flipx:t.flipx,flipy:t.flipy,box:null,drag:null,img:null});
  const rank=i=>({dapi:0,brightfield:1,merged:3}[i.role]??2);
  let L=unit.filter(i=>i.role!=="ignore"); if(!L.length) L=[...unit];
  L.sort((a,b)=>rank(a)-rank(b));
  $("#tftitle").textContent="Crop / rotate · "+(fileKey(unit[0])||unit[0].name);
  $("#tfshow").innerHTML=L.map(i=>`<option value="${items.indexOf(i)}">${{dapi:"DAPI",brightfield:"Brightfield",merged:"Merged"}[i.role]||i.label||i.role} · ${esc(i.name)}</option>`).join("");
  $("#tfshow").hidden=$("#tfshowl").hidden=L.length<2;
  const others=new Set(items.filter(i=>!unit.includes(i)).map(i=>fileKey(i)||i.name)).size;
  $("#tfokall").hidden=!others;
  $("#tfscope").textContent=(unit.length>1?`“Apply” crops all ${unit.length} channels of this file together; other files keep their own crop.`:"“Apply” crops only this image; other files keep their own crop.")
    +(others?" “Apply to all files” gives every file this same crop: use it when one sample is split over several files (e.g. separate channel PNGs), so the channels still line up for cleaning.":"");
  $("#tfm").classList.add("on"); syncAng();
  const c=$("#tcv").getContext("2d"); c.clearRect(0,0,$("#tcv").width,$("#tcv").height); $("#tfout").textContent="loading…";
  try{ await tfLoad(+$("#tfshow").value); }catch(e){ $("#tfout").textContent="Could not show the preview: "+e.message; return; }
  if(t.crop){ const {W,H}=rb(), q=t.crop; E.box={x0:(q[0]-.5)*W,y0:(q[1]-.5)*H,x1:(q[2]-.5)*W,y1:(q[3]-.5)*H}; tfDraw(); }
}
const tfClose=()=>$("#tfm").classList.remove("on");
$("#tfx").onclick=tfClose; $("#tfcancel").onclick=tfClose;
$("#tfm").addEventListener("pointerdown",e=>{if(e.target.id==="tfm") tfClose();});
document.addEventListener("keydown",e=>{if(e.key==="Escape"&&$("#tfm").classList.contains("on")) tfClose();});
$("#tfshow").onchange=async e=>{try{await tfLoad(+e.target.value);}catch(err){$("#tfout").textContent=err.message;}};
$("#tfgrid").onchange=tfDraw;
const setAng=a=>{E.angle=wrapA(+a||0); syncAng(); tfDraw();};
$("#tfang").oninput=e=>setAng(e.target.value);
$("#tfangn").onchange=e=>setAng(e.target.value);
document.querySelectorAll("[data-r]").forEach(b=>b.onclick=()=>setAng(E.angle+ +b.dataset.r));
$("#tffx").onclick=()=>{E.flipx=!E.flipx; syncAng(); tfDraw();};
$("#tffy").onclick=()=>{E.flipy=!E.flipy; syncAng(); tfDraw();};
$("#tfnobox").onclick=()=>{E.box=null; tfDraw();};
$("#tfall").onclick=()=>{Object.assign(E,{angle:0,flipx:false,flipy:false,box:null}); syncAng(); tfDraw();};
function tfApply(all){
  if(!E.img){tfClose(); return;}
  const t={angle:E.angle,flipx:E.flipx,flipy:E.flipy,crop:cropOf()};
  (all?items:TU).forEach(i=>i.tf=tfIdent(t)?null:{...t});
  tfClose(); draw();
}
$("#tfok").onclick=()=>tfApply(false);
$("#tfokall").onclick=()=>tfApply(true);
window.addEventListener("resize",()=>{if($("#tfm").classList.contains("on")) tfDraw();});
(()=>{
  const cv=$("#tcv");
  const toN=e=>{const r=cv.getBoundingClientRect(); return {x:(e.clientX-r.left-E.cw/2)/E.k, y:(e.clientY-r.top-E.ch/2)/E.k};};
  const corners=b=>[[b.x0,b.y0],[b.x1,b.y0],[b.x0,b.y1],[b.x1,b.y1]];
  const hit=p=>{ const b=E.box; if(!b) return null; const tol=9/E.k;
    const ci=corners(b).findIndex(([cx,cy])=>Math.abs(cx-p.x)<tol&&Math.abs(cy-p.y)<tol);
    if(ci>=0) return {corner:ci}; return (p.x>b.x0&&p.x<b.x1&&p.y>b.y0&&p.y<b.y1)?{inside:true}:null; };
  cv.addEventListener("pointerdown",e=>{
    if(!E.img) return; cv.setPointerCapture(e.pointerId); const p=toN(e), h=hit(p);
    if(h&&h.corner!=null){ const [ax,ay]=corners(E.box)[3-h.corner]; E.drag={mode:"new",ax,ay}; }
    else if(h&&h.inside) E.drag={mode:"move",px:p.x,py:p.y,b:{...E.box}};
    else { E.drag={mode:"new",ax:p.x,ay:p.y}; E.box=null; }
  });
  cv.addEventListener("pointermove",e=>{
    if(!E.img) return; const p=toN(e);
    if(!E.drag){ const h=hit(p); cv.style.cursor=h&&h.corner!=null?([0,3].includes(h.corner)?"nwse-resize":"nesw-resize"):h?"move":"crosshair"; return; }
    const {W,H}=rb(), cl=(v,m)=>Math.min(Math.max(v,-m/2),m/2);
    if(E.drag.mode==="new"){ const px=cl(p.x,W), py=cl(p.y,H), a=E.drag;
      E.box={x0:Math.min(a.ax,px),x1:Math.max(a.ax,px),y0:Math.min(a.ay,py),y1:Math.max(a.ay,py)}; }
    else { const b=E.drag.b; const dx=Math.min(Math.max(p.x-E.drag.px,-W/2-b.x0),W/2-b.x1), dy=Math.min(Math.max(p.y-E.drag.py,-H/2-b.y0),H/2-b.y1);
      E.box={x0:b.x0+dx,x1:b.x1+dx,y0:b.y0+dy,y1:b.y1+dy}; }
    tfDraw();
  });
  const up=()=>{ if(E.drag&&E.box&&((E.box.x1-E.box.x0)*E.k<8||(E.box.y1-E.box.y0)*E.k<8)) E.box=null; E.drag=null; tfDraw(); };
  cv.addEventListener("pointerup",up); cv.addEventListener("pointercancel",up);
})();

// ------------------------------------------------ brightness & contrast (like Fiji: min / max per channel, live preview)
const COLRGB={red:[1,0,0],green:[0,1,0],blue:[0,0,1],magenta:[1,0,1],cyan:[0,1,1],yellow:[1,1,0],grey:[1,1,1]};
const loadImg=async src=>{const im=new Image(); im.src=src; await im.decode(); return im;};
function mkLut(lo,hi){ const L=new Uint8ClampedArray(256), d=Math.max(hi-lo,1e-6); for(let v=0;v<256;v++) L[v]=Math.round(Math.min(Math.max((v-lo)/d,0),1)*255); return L; }
async function getBase(it){                          // the channel on exactly the 0-255 scale the cleaner and the export use
  if(!it.ref) return it.data;
  if(!it.base){
    const r=await fetch("/bcbase",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({ref:it.ref})});
    const j=await r.json(); if(!r.ok) throw new Error(j.error||r.statusText); it.base=j.data;
  }
  return it.base;
}
const isFluo=i=>["nuclear","membrane","dapi"].includes(i.role);
const bcName=i=>({dapi:"DAPI",brightfield:"Brightfield",merged:"Merged"}[i.role]||i.label||i.name);
const BC={ch:[],sel:0,mode:"merge",w:0,h:0,raf:0,acc:null,out:null};
function bcPct(h,q){ let n=0; for(const c of h) n+=c; let t=n*q/100, s=0; for(let v=0;v<256;v++){ s+=h[v]; if(s>=t) return v; } return 255; }
function bcDefault(c){                               // the image as it is: what export / cleaning do without a setting
  if(c.it.role!=="brightfield") return [0,255];
  const lo=bcPct(c.hist,0.5), hi=bcPct(c.hist,99.5);   // brightfield is auto-stretched like the server does
  return [lo,Math.max(hi,lo+1)];
}
async function bcOpen(unit,selIt){
  const L=unit.filter(i=>i.role!=="ignore"); if(!L.length) return;
  BC.ch=[]; BC.acc=null; BC.out=null;
  $("#bctitle").textContent="Brightness & contrast · "+(fileKey(L[0])||"separate images");
  $("#bcch").innerHTML=""; $("#bctag").textContent="loading…"; $("#bcnote").textContent="";
  $("#bcview").classList.remove("zoom"); $("#bcm").classList.add("on");
  try{
    let W=0,H=0;
    for(const it of L){
      const im=await loadImg(await getBase(it));
      const t=it.tf||{angle:0,flipx:false,flipy:false,crop:null};
      let cv=tfCanvas(im,t,1200);                    // framed like the output (crop / rotation)
      if(!W){W=cv.width; H=cv.height;}
      if(cv.width!==W||cv.height!==H){ const c2=document.createElement("canvas"); c2.width=W; c2.height=H; c2.getContext("2d").drawImage(cv,0,0,W,H); cv=c2; }
      const px=cv.getContext("2d").getImageData(0,0,W,H).data, N=W*H, grey=new Uint8Array(N), hist=new Uint32Array(256);
      for(let i=0,j=0;i<N;i++,j+=4){ const g=Math.max(px[j],px[j+1],px[j+2]); grey[i]=g; hist[g]++; }
      const col=it.role==="brightfield"?[1,1,1]:it.role==="merged"?null:(it.color&&it.color!=="auto")?COLRGB[it.color]:it.ref?[1,1,1]:null;
      const c={it,px,grey,hist,col,touched:!!it.bc,autoN:0};
      [c.lo,c.hi]=it.bc?[it.bc.lo,it.bc.hi]:bcDefault(c);
      BC.ch.push(c);
    }
    BC.w=W; BC.h=H;
  }catch(e){ $("#bctag").textContent="Could not show the preview: "+e.message; return; }
  const k=selIt?BC.ch.findIndex(c=>c.it===selIt):-1;
  BC.sel=k>=0?k:Math.max(0,BC.ch.findIndex(c=>isFluo(c.it)));
  BC.mode=BC.ch.filter(c=>isFluo(c.it)).length>1?"merge":"one";
  bcChips(); bcSync(); bcRender(); bcHist();
}
function bcChips(){
  $("#bcch").innerHTML=BC.ch.map((c,k)=>{ const sw=c.it.role==="brightfield"?"#9aa0ab":isFluo(c.it)?SW[c.it.color]||SW.auto:SW.auto;
    return `<button type="button" class="chip${k===BC.sel?" on":""}" data-k="${k}" title="${esc(c.it.name)}"><span class="sw" style="background:${sw}"></span><span class="t">${esc(bcName(c.it))}${bcIsSet(c)?" ✓":""}</span></button>`; }).join("");
  $("#bcch").querySelectorAll(".chip").forEach(b=>b.onclick=()=>{ BC.sel=+b.dataset.k; bcChips(); bcSync(); bcDraw(); });
  const nf=BC.ch.filter(c=>isFluo(c.it)).length;
  document.querySelectorAll("#bcmode button").forEach(b=>{ b.classList.toggle("on",b.dataset.v===BC.mode); b.disabled=b.dataset.v==="merge"&&nf<2; });
}
const bcOne=()=>BC.mode==="one"||!isFluo(BC.ch[BC.sel].it);
const bcIsSet=c=>{ const d=bcDefault(c); return c.touched&&(Math.abs(c.lo-d[0])>=0.5||Math.abs(c.hi-d[1])>=0.5); };   // the default range = not set
function bcSync(){
  const c=BC.ch[BC.sel]; if(!c) return;
  const cl=v=>Math.min(Math.max(v,0),255), w=c.hi-c.lo, ctr=(c.lo+c.hi)/2, slope=255/w;
  $("#bcmin").value=cl(c.lo); $("#bcmax").value=cl(c.hi);
  $("#bcminn").value=Math.round(c.lo); $("#bcmaxn").value=Math.round(c.hi);
  $("#bcb").value=Math.min(Math.max(100*(1-ctr/255),0),100);
  $("#bcc").value=Math.min(Math.max(slope<=1?50*slope:100-50/slope,1),99);
  $("#bclo").textContent="min "+Math.round(c.lo); $("#bchi").textContent="max "+Math.round(c.hi);
  $("#bctag").textContent=bcOne()?bcName(c.it)+(c.it.role==="merged"?" (export only)":""):"All channels · adjusting "+bcName(c.it);
  $("#bcnote").textContent=BC.ch.some(bcIsSet)?"Set: "+BC.ch.filter(bcIsSet).map(x=>`${bcName(x.it)} ${Math.round(x.lo)}–${Math.round(x.hi)}`).join(", "):"Nothing changed yet (images are used as they are).";
}
const bcDraw=()=>{ if(!BC.raf) BC.raf=requestAnimationFrame(()=>{ BC.raf=0; bcRender(); bcHist(); }); };
function bcRender(){
  if(!BC.ch.length) return;
  const cv=$("#bccv"), W=BC.w, H=BC.h, N=W*H;
  if(cv.width!==W||cv.height!==H){ cv.width=W; cv.height=H; BC.out=null; }
  const x=cv.getContext("2d");
  if(!BC.out){ BC.out=x.createImageData(W,H); BC.acc=[new Float32Array(N),new Float32Array(N),new Float32Array(N)]; }
  const [R,G,B]=BC.acc, o=BC.out.data, one=bcOne();
  R.fill(0); G.fill(0); B.fill(0);
  for(const c of one?[BC.ch[BC.sel]]:BC.ch.filter(c=>isFluo(c.it))){
    const L=mkLut(c.lo,c.hi), f=!one&&c.it.role==="dapi"?0.6:1;
    if(c.col){ const cr=c.col[0]*f, cg=c.col[1]*f, cb=c.col[2]*f, g=c.grey;
      for(let i=0;i<N;i++){ const v=L[g[i]]; if(v){ R[i]+=v*cr; G[i]+=v*cg; B[i]+=v*cb; } } }
    else { const p=c.px; for(let i=0,j=0;i<N;i++,j+=4){ R[i]+=L[p[j]]*f; G[i]+=L[p[j+1]]*f; B[i]+=L[p[j+2]]*f; } }
  }
  for(let i=0,j=0;i<N;i++,j+=4){ o[j]=R[i]; o[j+1]=G[i]; o[j+2]=B[i]; o[j+3]=255; }
  x.putImageData(BC.out,0,0);
}
function bcHist(){
  const c=BC.ch[BC.sel]; if(!c) return;
  const cv=$("#bchist"), dpr=window.devicePixelRatio||1, Wc=cv.clientWidth||280, Hc=cv.clientHeight||120;
  if(cv.width!==Math.round(Wc*dpr)||cv.height!==Math.round(Hc*dpr)){ cv.width=Math.round(Wc*dpr); cv.height=Math.round(Hc*dpr); }
  const x=cv.getContext("2d"); x.setTransform(dpr,0,0,dpr,0,0); x.clearRect(0,0,Wc,Hc);
  const cs=getComputedStyle(document.documentElement), ink=cs.getPropertyValue("--ink2").trim()||"#444", acc=cs.getPropertyValue("--acc").trim()||"#5b4ff5";
  const pad=4, h=c.hist; let mx=1; for(let v=1;v<255;v++) mx=Math.max(mx,h[v]);
  const col=c.col?`rgb(${c.col.map(v=>Math.round(60+v*170)).join(",")})`:"#8a8f99", bw=(Wc-2*pad)/256;
  x.fillStyle=col; x.globalAlpha=.75;
  for(let v=0;v<256;v++){ const y=Math.log1p(Math.min(h[v],mx))/Math.log1p(mx)*(Hc-2*pad); if(y>0) x.fillRect(pad+v*bw,Hc-pad-y,Math.max(bw,1),y); }
  x.globalAlpha=1;
  const X=v=>pad+Math.min(Math.max(v,0),255)/255*(Wc-2*pad), Y=f=>Hc-pad-f*(Hc-2*pad), fy=v=>Math.min(Math.max((v-c.lo)/(c.hi-c.lo),0),1);
  x.strokeStyle=ink; x.lineWidth=1.6; x.beginPath(); x.moveTo(X(0),Y(fy(0)));
  for(const v of [c.lo,c.hi]) if(v>0&&v<255) x.lineTo(X(v),Y(fy(v)));
  x.lineTo(X(255),Y(fy(255))); x.stroke();
  x.strokeStyle=acc; x.lineWidth=1; x.setLineDash([3,3]);
  for(const v of [c.lo,c.hi]) if(v>=0&&v<=255){ x.beginPath(); x.moveTo(X(v),pad); x.lineTo(X(v),Hc-pad); x.stroke(); }
  x.setLineDash([]);
}
function bcSet(lo,hi){                               // keep min < max
  const c=BC.ch[BC.sel]; if(!c) return;
  if(hi-lo<1){ if(lo!==c.lo) hi=lo+1; else lo=hi-1; }
  c.lo=Math.max(-255,Math.min(lo,254)); c.hi=Math.min(510,Math.max(hi,c.lo+1)); c.touched=true;
  bcSync(); bcDraw();
  const chip=$(`#bcch .chip[data-k="${BC.sel}"] .t`); if(chip) chip.textContent=bcName(c.it)+(bcIsSet(c)?" ✓":"");
}
$("#bcmin").oninput=e=>{ const c=BC.ch[BC.sel], v=+e.target.value; bcSet(v,Math.max(c.hi,v+1)); };
$("#bcmax").oninput=e=>{ const c=BC.ch[BC.sel], v=+e.target.value; bcSet(Math.min(c.lo,v-1),v); };
$("#bcminn").onchange=e=>{ const c=BC.ch[BC.sel], v=+e.target.value||0; bcSet(v,Math.max(c.hi,v+1)); };
$("#bcmaxn").onchange=e=>{ const c=BC.ch[BC.sel], v=+e.target.value||255; bcSet(Math.min(c.lo,v-1),v); };
$("#bcb").oninput=e=>{ const c=BC.ch[BC.sel], w=c.hi-c.lo, ctr=255*(1-(+e.target.value)/100); bcSet(ctr-w/2,ctr+w/2); };
$("#bcc").oninput=e=>{ const c=BC.ch[BC.sel], C=+e.target.value, slope=C<=50?C/50:50/(100-C), w=255/slope, ctr=(c.lo+c.hi)/2; bcSet(ctr-w/2,ctr+w/2); };
$("#bcauto").onclick=()=>{                           // Fiji's Auto: ignore near-empty histogram ends; each press is stronger
  const c=BC.ch[BC.sel]; if(!c) return;
  let at=5000; for(let k=0;k<c.autoN;k++) at=at<10?5000:at/2; c.autoN++;
  const h=c.hist; let n=0; for(const v of h) n+=v;
  const limit=n/10, thr=n/at, ok=v=>{ const m=h[v]>limit?0:h[v]; return m>thr; };
  let lo=0; while(lo<255&&!ok(lo)) lo++; let hi=255; while(hi>0&&!ok(hi)) hi--;
  if(hi>lo) bcSet(lo,hi); else { c.autoN=0; [c.lo,c.hi]=bcDefault(c); c.touched=false; bcChips(); bcSync(); bcDraw(); }
};
$("#bcreset").onclick=()=>{ const c=BC.ch[BC.sel]; if(!c) return; [c.lo,c.hi]=bcDefault(c); c.touched=false; c.autoN=0; bcChips(); bcSync(); bcDraw(); };
$("#bcall").onclick=()=>{ const c=BC.ch[BC.sel]; if(!c) return;
  BC.ch.forEach(o=>{ if(isFluo(o.it)){ o.lo=c.lo; o.hi=c.hi; o.touched=true; } }); bcChips(); bcSync(); bcDraw(); };
document.querySelectorAll("#bcmode button").forEach(b=>b.onclick=()=>{ BC.mode=b.dataset.v; bcChips(); bcSync(); bcDraw(); });
$("#bccv").onclick=()=>$("#bcview").classList.toggle("zoom");
const bcClose=()=>{ $("#bcm").classList.remove("on"); BC.ch=[]; BC.acc=null; BC.out=null; };
$("#bcx").onclick=bcClose; $("#bccancel").onclick=bcClose;
$("#bcm").addEventListener("pointerdown",e=>{if(e.target.id==="bcm") bcClose();});
document.addEventListener("keydown",e=>{if(e.key==="Escape"&&$("#bcm").classList.contains("on")) bcClose();});
$("#bcok").onclick=()=>{
  BC.ch.forEach(c=>{ c.it.bc=bcIsSet(c)?{lo:Math.round(c.lo*10)/10,hi:Math.round(c.hi*10)/10}:null; });
  bcClose(); draw();
};
$("#bcopen").onclick=()=>{ const f=items.find(i=>i.role!=="ignore"); if(f) bcOpen(unitOf(f),null); };
window.addEventListener("resize",()=>{ if($("#bcm").classList.contains("on")) bcHist(); });

// ------------------------------------------------ scale bar: length, thickness, colour, with a live preview
const SBC=[["auto","Auto"],["white","White"],["black","Black"],["grey","Grey"],["yellow","Yellow"],["red","Red"],["green","Green"],["blue","Blue"],["magenta","Magenta"],["cyan","Cyan"]];
const SBNAME=Object.fromEntries(SBC.map(([k,v])=>[k,k==="auto"?"auto colour":v.toLowerCase()]));
const SBRGB={white:"#fff",black:"#000",grey:"#808080",yellow:"#ff0",red:"#f00",green:"#0f0",blue:"#00f",magenta:"#f0f",cyan:"#0ff"};
let sbColor="white", sbSel=null;
const sbStyle=()=>({scalebar_thick:+$("#scalebar_thick").value>0?+$("#scalebar_thick").value:null,scalebar_color:sbColor});
try{ const v=JSON.parse(localStorage.getItem("ifc_sb")||"null");     // remembered from last time
  if(v){ if(v.um!=null&&v.um!=="") $("#scalebar_um").value=v.um; if(v.th) $("#scalebar_thick").value=v.th; if(SBNAME[v.col]) sbColor=v.col; } }catch(e){}
const sbSave=()=>{ try{ localStorage.setItem("ifc_sb",JSON.stringify({um:$("#scalebar_um").value,th:$("#scalebar_thick").value,col:sbColor})); }catch(e){} };
const sbItems=()=>items.filter(i=>i.role!=="ignore"&&i.um);
function sbFill(){
  const L=sbItems(), um=+$("#scalebar_um").value||0, th=+$("#scalebar_thick").value;
  $("#sbsum").textContent=!um?"Off (length 0)":`${um} µm · ${th>0?th+" px thick":"auto thickness"} · ${SBNAME[sbColor]}`
    +(items.length&&!L.length?" · these images have no pixel size, so they get no bar":"");
  $("#sbcol").innerHTML=SBC.map(([k,v])=>`<button type="button" class="chip${k===sbColor?" on":""}" data-c="${k}"><span class="sw" style="background:${k==="auto"?"linear-gradient(135deg,#fff 50%,#000 50%)":SBRGB[k]}"></span><span class="t">${v}</span></button>`).join("");
  $("#sbcol").querySelectorAll(".chip").forEach(b=>b.onclick=()=>{ sbColor=b.dataset.c; sbSave(); sbFill(); });
  const multi=new Set(L.map(fileKey)).size>1;
  if(!L.includes(sbSel)) sbSel=L.find(i=>isFluo(i))||L[0]||null;
  $("#sbon").innerHTML=L.length?L.map((i,k)=>`<option value="${k}" ${i===sbSel?"selected":""}>${esc(bcName(i))}${multi?" · "+esc(fileKey(i)):""}</option>`).join(""):'<option>no image with a pixel size</option>';
  sbDraw();
}
async function sbDraw(){
  if($("#sbpanel").hidden) return;
  const cv=$("#sbcv"), it=sbSel;
  if(!it){ cv.width=1; cv.height=1; $("#sbauto").textContent=""; return; }
  const im=await loadImg((it.tf||it.bc)?await tfThumb(it):it.data);
  const ns=natSize(it)||[im.naturalWidth,im.naturalHeight], [W,H]=it.tf?tfSize(it.tf,...ns):ns;
  const box=cv.parentElement, maxW=Math.max(200,box.clientWidth), maxH=320, k=Math.min(maxW/W,maxH/H,1);
  const cw=Math.max(1,Math.round(W*k)), ch=Math.max(1,Math.round(H*k)), dpr=window.devicePixelRatio||1;
  cv.width=Math.round(cw*dpr); cv.height=Math.round(ch*dpr); cv.style.width=cw+"px"; cv.style.height=ch+"px";
  const x=cv.getContext("2d"); x.setTransform(dpr,0,0,dpr,0,0); x.imageSmoothingQuality="high"; x.drawImage(im,0,0,cw,ch);
  const c=isFluo(it)&&it.color&&it.color!=="auto"&&it.color!=="grey"?COLRGB[it.color]:null;
  if(c&&it.ref){ x.globalCompositeOperation="multiply"; x.fillStyle=`rgb(${c.map(v=>v*255).join(",")})`; x.fillRect(0,0,cw,ch); x.globalCompositeOperation="source-over"; }
  const um=+$("#scalebar_um").value||0, Lp=um>0?Math.round(um/it.um):0, tin=Math.round(+$("#scalebar_thick").value||0);
  const auto=Math.max(3,Math.floor(H/200)), th=tin>0?Math.max(1,Math.min(tin,Math.floor(H/4))):auto, m=Math.max(10,Math.floor(W/40));
  $("#sbauto").textContent=`Auto here = ${auto} px (0.5% of the ${H} px image height).`;
  if(!Lp) return;
  const X0=Math.max(0,W-m-Lp)*k, Y0=Math.max(0,H-m-th)*k, bw=(W-m)*k-X0, bh=Math.max(th*k,1);
  let col=SBRGB[sbColor]||"#fff";
  if(sbColor==="auto"){ const p=Math.max(th,10)*k, d=x.getImageData(Math.max(0,(X0-p)*dpr)|0,Math.max(0,(Y0-p)*dpr)|0,Math.max(1,(bw+2*p)*dpr)|0,Math.max(1,(bh+2*p)*dpr)|0).data;
    let s=0; for(let i=0;i<d.length;i+=4) s+=d[i]+d[i+1]+d[i+2]; col=s/(d.length/4*3)>128?"#000":"#fff"; }
  x.fillStyle=col; x.fillRect(X0,Y0,bw,bh);
}
$("#sbtoggle").onclick=()=>{ const P=$("#sbpanel"); P.hidden=!P.hidden; $("#sbtoggle").textContent=P.hidden?"Change…":"Done"; sbFill(); };
$("#scalebar_um").oninput=()=>{ sbSave(); sbFill(); };
$("#scalebar_thick").oninput=()=>{ sbSave(); sbFill(); };
$("#sbon").onchange=e=>{ sbSel=sbItems()[+e.target.value]||null; sbDraw(); };
window.addEventListener("resize",()=>{ if(!$("#sbpanel").hidden) sbDraw(); });
sbFill();

// ------------------------------------------------ 3D view: volumes and surfaces (WebGL 2 ray casting), snapshots, movies
const V3={gl:null,U:{},ch:[],vid:null,key:"",lastFile:"",dims:[1,1,1],box:[.5,.5,.5],ext:1,uxy:1,uz:1,xyKnown:false,zKnown:false,info:null,
  q:[0,0,0,1],zoom:1,pan:[0,0],clip:[0,1,0,1,0,1],mode:"blend",bg:"black",frame:true,bar:true,barUm:null,size:512,out:0,
  file:"",items:[],run:null,keys:[],saved:[],mk:"turn",durSet:false,busy:false,movie:false,stop:false,fast:false,raf:0,idle:0,drag:null,fbs:{}};
const V3OUT=[[1920,1080,"1920 × 1080 (HD, 16:9)"],[1600,1200,"1600 × 1200 (4:3)"],[1080,1080,"1080 × 1080 (square)"],[1280,720,"1280 × 720 (small, 16:9)"],[3840,2160,"3840 × 2160 (4K)"]];
const V3COL=[["grey","White"],["red","Red"],["green","Green"],["blue","Blue"],["cyan","Cyan"],["magenta","Magenta"],["yellow","Yellow"]];
const V3MK={turn:["The sample turns once around the screen’s up-down axis, starting from the view you see.",12],
  rock:["The sample turns 30° to each side and back: calmer than a full turn.",8],
  cut:["A cut moves through the sample from the first Z slice to the last, so you see inside it layer by layer (in the view you see).",10],
  keys:["Set a view (turn, zoom, cut away, which channels show), then “Add key frame”; repeat. The movie moves smoothly from each key frame to the next and fades channels in or out, like an Imaris animation.",0]};
const qmul=(a,b)=>[a[3]*b[0]+a[0]*b[3]+a[1]*b[2]-a[2]*b[1],a[3]*b[1]-a[0]*b[2]+a[1]*b[3]+a[2]*b[0],a[3]*b[2]+a[0]*b[1]-a[1]*b[0]+a[2]*b[3],a[3]*b[3]-a[0]*b[0]-a[1]*b[1]-a[2]*b[2]];
const qax=(ax,ang)=>{const n=Math.hypot(ax[0],ax[1],ax[2])||1,s=Math.sin(ang/2); return [ax[0]/n*s,ax[1]/n*s,ax[2]/n*s,Math.cos(ang/2)];};
const qnorm=q=>{const n=Math.hypot(...q)||1; return q.map(v=>v/n);};
const qmat=q=>{const [x,y,z,w]=q; return [1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)];};
const qslerp=(a,b,t)=>{let d=a[0]*b[0]+a[1]*b[1]+a[2]*b[2]+a[3]*b[3]; if(d<0){b=b.map(v=>-v); d=-d;}
  if(d>0.9995) return qnorm(a.map((v,i)=>v+(b[i]-v)*t)); const th=Math.acos(d),s=Math.sin(th); return a.map((v,i)=>(v*Math.sin((1-t)*th)+b[i]*Math.sin(t*th))/s);};
const V3VIEW={top:[0,0,0,1],bottom:qax([0,1,0],Math.PI),front:qax([1,0,0],-Math.PI/2),side:qmul(qax([0,1,0],-Math.PI/2),qax([1,0,0],-Math.PI/2))};
const v3Post=(u,b)=>fetch(u,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(b)});
const V3FS=`#version 300 es
precision highp float;
precision highp sampler3D;
uniform sampler3D T0;
uniform sampler3D T1;
uniform sampler3D T2;
uniform sampler3D T3;
uniform mat3 R;
uniform vec2 pan;
uniform float zoom,aspect,dt,dtRef,dens;
uniform vec3 boxS,clipLo,clipHi,vox,bg,col0,col1,col2,col3;
uniform int mode,nch,white;
uniform ivec4 kind;
uniform vec4 lo,hi,op,thr;
in vec2 uv;
out vec4 frag;
float S(int k,vec3 p){
  vec3 t=p/(2.0*boxS)+0.5; t.yz=1.0-t.yz;
  if(k==0) return texture(T0,t).r;
  if(k==1) return texture(T1,t).r;
  if(k==2) return texture(T2,t).r;
  return texture(T3,t).r;
}
vec3 C(int k){ return k==0?col0:(k==1?col1:(k==2?col2:col3)); }
void main(){
  vec2 s=vec2(uv.x*aspect,uv.y)*(0.6/zoom)-pan;
  vec3 ro=R*vec3(s,4.0), rd=normalize(R*vec3(0.0,0.0,-1.0));
  rd=mix(rd,vec3(1e-6),vec3(lessThan(abs(rd),vec3(1e-6))));
  vec3 bl=(clipLo-0.5)*2.0*boxS, bh=(clipHi-0.5)*2.0*boxS;
  vec3 wl=vec3(bl.x,-bh.y,-bh.z), wh=vec3(bh.x,-bl.y,-bl.z);
  vec3 t0=(wl-ro)/rd, t1=(wh-ro)/rd;
  vec3 tmn=min(t0,t1), tmx=max(t0,t1);
  float tn=max(max(tmn.x,tmn.y),tmn.z), tf=min(min(tmx.x,tmx.y),tmx.z);
  if(tf<=max(tn,0.0)){ frag=vec4(bg,1.0); return; }
  float jit=fract(sin(dot(gl_FragCoord.xy,vec2(12.9898,78.233)))*43758.5453);
  float t=max(tn,0.0)+dt*jit;
  vec3 acc=vec3(0.0); float A=0.0;
  vec4 mx=vec4(0.0), prev=vec4(-1.0);
  vec3 V=-rd, L=normalize(R*vec3(-0.35,0.45,1.0)), H=normalize(L+V);
  float sc=dt/dtRef;
  for(int i=0;i<6000;i++){
    if(t>tf||A>0.985) break;
    vec3 p=ro+rd*t;
    vec3 ce=vec3(0.0); float ae=0.0;
    for(int k=0;k<4;k++){
      if(k>=nch) break;
      int kd=kind[k];
      if(kd==0) continue;
      float v=S(k,p);
      if(kd==2){
        float th=thr[k];
        if(v>=th&&prev[k]<th){
          vec3 n=V;
          if(prev[k]>=0.0){
            float ta=t-dt, tb=t;
            for(int j=0;j<5;j++){ float tm=0.5*(ta+tb); if(S(k,ro+rd*tm)>=th) tb=tm; else ta=tm; }
            vec3 ph=ro+rd*tb;
            vec3 g=vec3(S(k,ph+vec3(vox.x,0.0,0.0))-S(k,ph-vec3(vox.x,0.0,0.0)),
                        S(k,ph+vec3(0.0,vox.y,0.0))-S(k,ph-vec3(0.0,vox.y,0.0)),
                        S(k,ph+vec3(0.0,0.0,vox.z))-S(k,ph-vec3(0.0,0.0,vox.z)))/vox;
            if(length(g)>1e-5) n=-normalize(g);
            if(dot(n,V)<0.0) n=-n;
          }
          float df=max(dot(n,L),0.0), sp=pow(max(dot(n,H),0.0),48.0);
          vec3 cs=C(k)*(0.3+0.7*df)+vec3(0.28*sp);
          float a=op[k];
          acc+=(1.0-A)*a*cs; A+=(1.0-A)*a;
        }
        prev[k]=v;
      } else {
        float a=clamp((v-lo[k])/max(hi[k]-lo[k],1e-4),0.0,1.0);
        if(mode==1) mx[k]=max(mx[k],a*(1.0-A));
        else { ce+=C(k)*a*op[k]; ae+=a*op[k]; }
      }
    }
    if(ae>0.0){
      float al=1.0-pow(1.0-clamp(ae*dens,0.0,0.995),sc);
      acc+=(1.0-A)*al*(ce/ae); A+=(1.0-A)*al;
    }
    t+=dt;
  }
  vec3 c=acc+(1.0-A)*bg;
  if(mode==1){
    for(int k=0;k<4;k++){
      if(k>=nch) break;
      if(kind[k]!=1) continue;
      float m=clamp(mx[k]*op[k],0.0,1.0);
      if(white==1) c=mix(c,C(k),m); else c+=C(k)*m;
    }
  }
  frag=vec4(clamp(c,0.0,1.0),1.0);
}`;
function v3GL(){
  if(V3.gl) return V3.gl;
  const gl=$("#v3cv").getContext("webgl2",{antialias:false,alpha:false,premultipliedAlpha:false,preserveDrawingBuffer:false});
  if(!gl) return null;
  const sh=(t,src)=>{const o=gl.createShader(t); gl.shaderSource(o,src); gl.compileShader(o);
    if(!gl.getShaderParameter(o,gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(o)); return o;};
  const pr=gl.createProgram();
  gl.attachShader(pr,sh(gl.VERTEX_SHADER,"#version 300 es\nin vec2 P; out vec2 uv; void main(){ uv=P; gl_Position=vec4(P,0.0,1.0); }"));
  gl.attachShader(pr,sh(gl.FRAGMENT_SHADER,V3FS)); gl.bindAttribLocation(pr,0,"P"); gl.linkProgram(pr);
  if(!gl.getProgramParameter(pr,gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(pr));
  const vao=gl.createVertexArray(); gl.bindVertexArray(vao);
  const b=gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER,b); gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,3,-1,-1,3]),gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0,2,gl.FLOAT,false,0,0);
  for(const n of "T0 T1 T2 T3 R pan zoom aspect dt dtRef dens boxS clipLo clipHi vox bg col0 col1 col2 col3 mode nch white kind lo hi op thr".split(" ")) V3.U[n]=gl.getUniformLocation(pr,n);
  V3.prog=pr; V3.vao=vao; V3.gl=gl;
  V3.dummy=v3Tex(null,new Uint8Array([0]),1,1,1);
  return gl;
}
function v3Tex(old,data,w,h,d){
  const gl=V3.gl; if(old) gl.deleteTexture(old);
  const t=gl.createTexture(); gl.bindTexture(gl.TEXTURE_3D,t); gl.pixelStorei(gl.UNPACK_ALIGNMENT,1);
  gl.texImage3D(gl.TEXTURE_3D,0,gl.R8,w,h,d,0,gl.RED,gl.UNSIGNED_BYTE,data);
  for(const [k,v] of [[gl.TEXTURE_MIN_FILTER,gl.LINEAR],[gl.TEXTURE_MAG_FILTER,gl.LINEAR],[gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE],[gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE],[gl.TEXTURE_WRAP_R,gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_3D,k,v);
  return t;
}
function v3FB(name,w,h){
  const gl=V3.gl; let f=V3.fbs[name];
  if(f&&f.w===w&&f.h===h) return f;
  if(f){ gl.deleteTexture(f.tex); gl.deleteFramebuffer(f.fb); }
  const tex=gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D,tex); gl.texStorage2D(gl.TEXTURE_2D,1,gl.RGBA8,w,h);
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
  const fb=gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER,fb); gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,tex,0);
  gl.bindFramebuffer(gl.FRAMEBUFFER,null);
  return V3.fbs[name]={tex,fb,w,h};
}
function v3Free(){
  const gl=V3.gl; if(!gl) return;
  V3.ch.forEach(c=>{ if(c.tex) gl.deleteTexture(c.tex); if(c.stex) gl.deleteTexture(c.stex); clearTimeout(c.timer); });
  V3.ch=[]; V3.key="";
}
const v3Col=c=>{const v=COLRGB[c.colName]||[1,1,1]; return V3.bg==="white"&&v[0]+v[1]+v[2]>2.9?[.16,.16,.16]:v;};
const v3Css=c=>"rgb("+(COLRGB[c.colName]||[1,1,1]).map(v=>Math.round(v*255)).join(",")+")";
function v3Cur(){ return {q:V3.q.slice(),zoom:V3.zoom,pan:V3.pan.slice(),clip:V3.clip.slice(),
  ch:V3.ch.map(c=>({on:c.on,op:c.op,sop:c.sop,lo:c.lo,hi:c.hi}))}; }
function v3Params(st){
  return V3.ch.map((c,k)=>{ const s=(st.ch&&st.ch[k])||c, vis=s.vis!=null?s.vis:(s.on?1:0), surf=c.kind==="surf";
    return {kind:vis<=0.001?0:surf?(c.stex?2:0):1,lo:s.lo,hi:s.hi,op:(surf?s.sop:s.op)*vis,thr:c.thr==null?128:c.thr,col:v3Col(c)}; });
}
function v3Draw(st,W,H,quality,fb){
  const gl=V3.gl,U=V3.U;
  gl.bindFramebuffer(gl.FRAMEBUFFER,fb||null); gl.viewport(0,0,W,H);
  gl.useProgram(V3.prog); gl.bindVertexArray(V3.vao);
  gl.uniformMatrix3fv(U.R,false,qmat(st.q));
  gl.uniform2f(U.pan,st.pan[0],st.pan[1]); gl.uniform1f(U.zoom,st.zoom); gl.uniform1f(U.aspect,W/H);
  const [w,h,d]=V3.dims, vx=[2*V3.box[0]/w,2*V3.box[1]/h,2*V3.box[2]/d], ref=Math.min(...vx);
  gl.uniform1f(U.dt,ref*({fast:1.6,normal:0.75,movie:0.6,fine:0.45}[quality]||0.75)); gl.uniform1f(U.dtRef,ref); gl.uniform1f(U.dens,0.25);
  gl.uniform3f(U.boxS,...V3.box); gl.uniform3f(U.vox,...vx);
  gl.uniform3f(U.clipLo,st.clip[0],st.clip[2],st.clip[4]); gl.uniform3f(U.clipHi,st.clip[1],st.clip[3],st.clip[5]);
  const white=V3.bg==="white"; gl.uniform3f(U.bg,...(white?[1,1,1]:[0,0,0])); gl.uniform1i(U.white,white?1:0);
  gl.uniform1i(U.mode,V3.mode==="mip"?1:0); gl.uniform1i(U.nch,V3.ch.length);
  const P=v3Params(st), kind=[0,0,0,0],lo=[0,0,0,0],hi=[1,1,1,1],op=[0,0,0,0],th=[.5,.5,.5,.5];
  for(let k=0;k<4;k++){
    const c=V3.ch[k], p=P[k]; gl.activeTexture(gl.TEXTURE0+k);
    if(!c){ gl.bindTexture(gl.TEXTURE_3D,V3.dummy); continue; }
    gl.bindTexture(gl.TEXTURE_3D,p.kind===2?c.stex:c.tex);
    kind[k]=p.kind; lo[k]=p.lo/255; hi[k]=p.hi/255; op[k]=p.op; th[k]=p.thr/255; gl.uniform3f(U["col"+k],...p.col);
    gl.uniform1i(U["T"+k],k);
  }
  for(let k=V3.ch.length;k<4;k++) gl.uniform1i(U["T"+k],k);
  gl.uniform4i(U.kind,...kind); gl.uniform4f(U.lo,...lo); gl.uniform4f(U.hi,...hi); gl.uniform4f(U.op,...op); gl.uniform4f(U.thr,...th);
  gl.drawArrays(gl.TRIANGLES,0,3);
}
function v3Fit(){
  const st=$("#v3stage"), dpr=Math.min(window.devicePixelRatio||1,2);
  let W=Math.max(2,Math.round(st.clientWidth*dpr)), H=Math.max(2,Math.round(st.clientHeight*dpr));
  const k=Math.min(1,Math.sqrt(2600000/(W*H))); W=Math.round(W*k); H=Math.round(H*k);
  for(const id of ["#v3cv","#v3ov"]){ const c=$(id); if(c.width!==W||c.height!==H){ c.width=W; c.height=H; } }
  return [W,H];
}
const v3OutSize=()=>V3OUT[V3.out].slice(0,2);
function v3Guide(sw,sh){ const [ow,oh]=v3OutSize(), k=Math.min(sw/ow,sh/oh), w=ow*k, h=oh*k; return {x:(sw-w)/2,y:(sh-h)/2,w,h}; }
function v3OutState(st){ const c=$("#v3cv"), g=v3Guide(c.width,c.height); return {...st,zoom:st.zoom*c.height/g.h}; }
function v3Bar(st,W,H){
  if(!V3.bar||!V3.xyKnown) return null;
  const um=+V3.barUm||0; if(!um) return null;
  const L=um*st.zoom/0.6*H/2/V3.ext;
  const tin=+$("#scalebar_thick").value, th=tin>0?Math.max(1,Math.min(Math.round(tin),Math.floor(H/4))):Math.max(3,Math.floor(H/200)), m=Math.max(10,Math.floor(W/40));
  let name=sbColor; if(name==="auto"||name===(V3.bg==="white"?"white":"black")) name=V3.bg==="white"?"black":"white";   // never the background colour
  return {x:W-m-L,y:H-m-th,w:L,h:th,col:SBRGB[name]||"#fff",name,um};
}
function v3Overlay(x,st,W,H){
  const M=qmat(st.q), s=st.zoom/0.6, asp=W/H;
  const P=p=>{ const vx=M[0]*p[0]+M[1]*p[1]+M[2]*p[2], vy=M[3]*p[0]+M[4]*p[1]+M[5]*p[2]; return [((vx+st.pan[0])*s/asp*0.5+0.5)*W,(0.5-(vy+st.pan[1])*s*0.5)*H]; };
  if(V3.frame){
    const b=V3.box, C=[]; for(let i=0;i<8;i++) C.push(P([(i&1?1:-1)*b[0],(i&2?1:-1)*b[1],(i&4?1:-1)*b[2]]));
    x.save(); x.strokeStyle=V3.bg==="white"?"rgba(0,0,0,.45)":"rgba(255,255,255,.6)"; x.lineWidth=Math.max(1,H/700); x.beginPath();
    for(let i=0;i<8;i++) for(const d of [1,2,4]) if(!(i&d)){ x.moveTo(...C[i]); x.lineTo(...C[i|d]); }
    x.stroke(); x.restore();
  }
}
function v3Req(fast){ if(fast) V3.fast=true; if(!V3.raf) V3.raf=requestAnimationFrame(v3Frame); }
function v3Frame(){
  V3.raf=0;
  if(!$("#v3m").classList.contains("on")||!V3.ch.length||V3.movie||!V3.gl) return;
  const [W,H]=v3Fit(), st=v3Cur(), gl=V3.gl;
  if(V3.fast){
    const w=Math.max(2,W>>1), h=Math.max(2,H>>1), f=v3FB("low",w,h);
    v3Draw(st,w,h,"fast",f.fb);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER,f.fb); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER,null);
    gl.blitFramebuffer(0,0,w,h,0,0,W,H,gl.COLOR_BUFFER_BIT,gl.LINEAR); gl.bindFramebuffer(gl.FRAMEBUFFER,null);
    V3.fast=false; clearTimeout(V3.idle); V3.idle=setTimeout(()=>v3Req(false),220);
  } else v3Draw(st,W,H,"normal",null);
  const ov=$("#v3ov"), x=ov.getContext("2d"); x.clearRect(0,0,W,H);
  v3Overlay(x,st,W,H);
  const g=v3Guide(W,H), [ow,oh]=v3OutSize();
  x.fillStyle=V3.bg==="white"?"rgba(120,120,130,.35)":"rgba(0,0,0,.5)";
  if(g.x>1){ x.fillRect(0,0,g.x,H); x.fillRect(g.x+g.w,0,W-g.x-g.w,H); }
  if(g.y>1){ x.fillRect(g.x,0,g.w,g.y); x.fillRect(g.x,g.y+g.h,g.w,H-g.y-g.h); }
  if(g.x>1||g.y>1){ x.strokeStyle="rgba(140,130,255,.9)"; x.lineWidth=1.5; x.strokeRect(g.x+.75,g.y+.75,g.w-1.5,g.h-1.5); }
  const bar=v3Bar(v3OutState(st),ow,oh);
  if(bar){ const k=g.h/oh; x.fillStyle=bar.col; x.fillRect(g.x+bar.x*k,g.y+bar.y*k,bar.w*k,Math.max(1,bar.h*k)); }
  $("#v3barh").textContent=!V3.xyKnown?"The pixel size is unknown, so there is no scale bar.":
    bar?`${bar.um} µm = ${Math.round(bar.w)} px in a ${ow} × ${oh} picture. Thickness and colour come from the Scale bar settings. True for distances parallel to the screen (the 3D view has no perspective).`:"";
}
function v3Render(st,W,H,quality){                 // a finished picture (canvas) of any size, drawn in tiles
  const gl=V3.gl, f=v3FB("out",W,H), px=new Uint8Array(W*H*4), T=512;
  gl.bindFramebuffer(gl.FRAMEBUFFER,f.fb); gl.enable(gl.SCISSOR_TEST);
  for(let y=0;y<H;y+=T) for(let x=0;x<W;x+=T){
    const w=Math.min(T,W-x), h=Math.min(T,H-y), tile=new Uint8Array(w*h*4);
    gl.scissor(x,y,w,h); v3Draw(st,W,H,quality||"fine",f.fb); gl.readPixels(x,y,w,h,gl.RGBA,gl.UNSIGNED_BYTE,tile);
    for(let r=0;r<h;r++) px.set(tile.subarray(r*w*4,(r+1)*w*4),((y+r)*W+x)*4);
  }
  gl.disable(gl.SCISSOR_TEST); gl.bindFramebuffer(gl.FRAMEBUFFER,null);
  const c=V3.outc||(V3.outc=document.createElement("canvas")); c.width=W; c.height=H;
  const x=c.getContext("2d",{willReadFrequently:true}), im=x.createImageData(W,H), row=W*4;
  for(let r=0;r<H;r++) im.data.set(px.subarray((H-1-r)*row,(H-r)*row),r*row);
  x.putImageData(im,0,0); v3Overlay(x,st,W,H);
  const bar=v3Bar(st,W,H); if(bar){ x.fillStyle=bar.col; x.fillRect(Math.round(bar.x),Math.round(bar.y),Math.round(bar.w),bar.h); }
  return {c,bar};
}
const v3Name=it=>it.role==="dapi"?"DAPI":(it.label||it.name.split(" · ").pop());
function v3Meta(st,W,H,bar){
  const raw=(c,v)=>+(c.raw[0]+v/255*(c.raw[1]-c.raw[0])).toFixed(1), f3=v=>+(+v).toFixed(4);
  return {source_file:V3.file,size:[W,H],detail_px:V3.size,volume_voxels:V3.dims,voxel_um:[f3(V3.uxy),f3(V3.uxy),f3(V3.uz)],
    z_spacing_known:V3.zKnown,how_built:V3.info&&V3.info.how,volumes_shown_as:V3.mode==="mip"?"brightest point (MIP)":"see-through (blend)",background:V3.bg,
    channels:V3.ch.map((c,k)=>{ const s=(st.ch&&st.ch[k])||c, on=s.vis!=null?s.vis>0:s.on;
      return {name:c.name,colour:c.colName==="grey"?"white":c.colName,shown_as:!on?"hidden":c.kind==="surf"?"surface":"volume",
        ...(c.kind==="surf"?{threshold:c.thr,threshold_raw:c.thr==null?null:raw(c,c.thr),smoothing_um:c.smooth,remove_pieces_smaller_than_um3:c.minv,
          biggest_piece_only:c.largest,pieces:c.info?c.info.pieces:null,surface_volume_um3:c.info?c.info.volume_um3:null,opacity:+(+s.sop).toFixed(2)}
          :{display_min:Math.round(s.lo),display_max:Math.round(s.hi),display_range_raw:[raw(c,s.lo),raw(c,s.hi)],opacity:+(+s.op).toFixed(2)})}; }),
    view:{rotation_quaternion:st.q.map(v=>+v.toFixed(5)),zoom:+st.zoom.toFixed(4),pan:st.pan.map(v=>+v.toFixed(4))},
    cut_away:{x:[st.clip[0],st.clip[1]],y:[st.clip[2],st.clip[3]],z:[st.clip[4],st.clip[5]]},frame_box:V3.frame,
    scale_bar:bar?{um:bar.um,px:Math.round(bar.w),thick:bar.h,color:bar.name}:null};
}
// ---- opening / loading
async function v3Open(G){
  const L=G.filter(i=>i.zs&&i.zs.nz>1&&i.ref&&i.role!=="brightfield"&&!i.rgb)
    .sort((a,b)=>(a.role==="dapi"?0:1)-(b.role==="dapi"?0:1)||a.zs.ci-b.zs.ci).slice(0,4);
  if(!L.length){ $("#err").textContent="This file has no Z-stack channel to show in 3D (brightfield is not shown in 3D)."; return; }
  try{ if(!v3GL()){ $("#err").textContent="This browser cannot show 3D pictures (it needs WebGL 2). Open IF Cleaner’s page in Safari or Chrome."; return; } }
  catch(e){ $("#err").textContent="The 3D view could not start: "+e.message; return; }
  V3.items=L; V3.file=L[0].file;
  if(V3.barUm==null) V3.barUm=+$("#scalebar_um").value||50;
  $("#v3title").textContent="3D view — "+V3.file; $("#v3m").classList.add("on");
  if(V3.file!==V3.lastFile){ V3.run=null; V3.saved=[]; V3.keys=[]; V3.lastFile=V3.file; }
  v3Static();
  const key=[L[0].zs.sid,L.map(i=>i.zs.ci).join(","),V3.size].join("|");
  if(key===V3.key&&V3.ch.length){ v3Panel(); v3Req(); return; }
  await v3Load();
}
async function v3Load(){
  const L=V3.items, z=L[0].zs, ld=$("#v3load"), slow=z.lazy&&!z.blocks;
  ld.classList.remove("mv"); ld.hidden=false; $("#v3stop").hidden=true;
  $("#v3loadt").textContent="Building the 3D view…"; $("#v3loadp").style.width="0%";
  $("#v3loads").textContent=slow?`Reading some of the ${z.nz} slices of each channel from disk. This file has no smaller copy inside, so it can take a few minutes.`:"";
  V3.busy=true; v3Free(); $("#v3side").classList.add("busy");
  try{
    let r=await v3Post("/vol3d",{sid:z.sid,cis:L.map(i=>i.zs.ci),size:V3.size,um:L[0].um}), j=await r.json(); if(!r.ok) throw new Error(j.error||r.statusText);
    const jid=j.job, t0=Date.now();
    while(true){
      await new Promise(res=>setTimeout(res,450));
      const q=await v3Post("/job",{job:jid}), k=await q.json(); if(!q.ok) throw new Error(k.error||q.statusText);
      if(k.done){ j=k.result; break; }
      const f=k.progress||0; $("#v3loadp").style.width=Math.round(100*f)+"%";
      if(f>0.04){ const left=(Date.now()-t0)/1000*(1-f)/f; $("#v3loadt").textContent=`Reading… ${Math.round(100*f)}% · about ${left<60?Math.ceil(left)+" s":(left/60).toFixed(1)+" min"} left`; }
    }
    $("#v3loadt").textContent="Sending it to the graphics card…"; $("#v3loadp").style.width="100%";
    Object.assign(V3,{vid:j.vid,dims:[j.w,j.h,j.d],uxy:j.um_xy,uz:j.um_z,xyKnown:j.xy_known,zKnown:j.z_known,info:j});
    const phys=[j.w*j.um_xy,j.h*j.um_xy,j.d*j.um_z]; V3.ext=Math.max(...phys); V3.box=phys.map(v=>v/V3.ext/2);
    const sm=Math.max(1,Math.round(4*j.um_xy)/2);
    const pc=(c,p)=>{ const h=c.hist.map(v=>Math.expm1(v)), t=h.reduce((a,b)=>a+b,0)||1; let s=0; for(let i=0;i<256;i++){ s+=h[i]; if(s/t>=p) return i; } return 255; };
    for(const [k,c] of j.chans.entries()){
      const it=L[k], rr=await fetch(`/vol3d?vid=${j.vid}&k=${k}`); if(!rr.ok) throw new Error("could not get the volume");
      const b=new Uint8Array(await rr.arrayBuffer());
      const dapi=it.role==="dapi", lo=pc(c,dapi?0.9:0.95), hi=Math.max(lo+8,pc(c,dapi?0.999:0.9995));   // the stain, not the tissue glow
      V3.ch.push({name:v3Name(it),colName:COLRGB[it.color]?it.color:"grey",on:it.role!=="ignore",kind:"vol",lo,hi,lo0:lo,hi0:hi,
        op:dapi?0.3:0.7,sop:1,hist:c.hist,raw:c.raw_range,thr:null,smooth:sm,minv:j.xy_known?1000:0,largest:false,
        info:null,tex:v3Tex(null,b,j.w,j.h,j.d),stex:null,sreq:0,auto:0});
    }
    V3.key=[z.sid,L.map(i=>i.zs.ci).join(","),V3.size].join("|");
    V3.q=[0,0,0,1]; V3.zoom=1; V3.pan=[0,0]; V3.clip=[0,1,0,1,0,1];
  }catch(e){
    $("#v3loadt").textContent="Could not build the 3D view: "+e.message; $("#v3loads").textContent=""; $("#v3loadp").style.width="0%";
    V3.busy=false; $("#v3side").classList.remove("busy"); return;
  }
  V3.busy=false; $("#v3side").classList.remove("busy"); ld.hidden=true; v3Panel(); v3Req();
}
// ---- surfaces (prepared by the server: smoothed, small pieces removed)
function v3SurfSoon(k,ms){ const c=V3.ch[k]; clearTimeout(c.timer); c.timer=setTimeout(()=>v3Surf(k),ms); }
async function v3Surf(k){
  const c=V3.ch[k]; if(!c) return; const id=++c.sreq, vid=V3.vid;
  c.busy=true; c.err=""; v3ChInfo(k);
  try{
    const r=await fetch(`/vol3d?vid=${vid}&k=${k}&smooth=${c.smooth}&thr=${c.thr==null?"auto":c.thr}&min=${c.minv||0}&largest=${c.largest?1:0}`);
    if(!r.ok){ let m=r.statusText; try{ m=(await r.json()).error||m; }catch(e){} throw new Error(m); }
    const info=JSON.parse(r.headers.get("X-Info")||"{}"), b=new Uint8Array(await r.arrayBuffer());
    if(id!==c.sreq||vid!==V3.vid||V3.ch[k]!==c) return;
    c.stex=v3Tex(c.stex,b,...V3.dims); c.info=info; c.busy=false;
    if(c.thr==null){ c.thr=info.thr; v3ChSync(k); }
    v3ChInfo(k); v3Req();
  }catch(e){ if(id===c.sreq){ c.busy=false; c.err=e.message; v3ChInfo(k); } }
}
const v3Vol=v=>v>=1e6?(v/1e6).toFixed(v>=1e7?1:2)+" million":Math.round(v).toLocaleString("en-US");
function v3ChInfo(k){
  const c=V3.ch[k], el=document.querySelector(`.v3c[data-k="${k}"] .v3sinfo`); if(!el) return;
  if(c.kind!=="surf"){ el.textContent=""; return; }
  if(c.err){ el.textContent="Could not make the surface: "+c.err; return; }
  if(c.busy){ el.textContent=c.stex?"Updating…":"Making the surface (smoothing the channel)…"; return; }
  const i=c.info; if(!i) return;
  const u=i.units_known?"µm³":"voxel units";
  el.textContent=`${i.pieces} piece${i.pieces===1?"":"s"}, ${v3Vol(i.volume_um3)} ${u} in all`+(i.pieces>1?` (largest ${v3Vol(i.largest_um3)})`:"")+
    (i.removed?` · ${i.removed} smaller piece${i.removed===1?"":"s"} left out`:"")+`. Automatic threshold: ${i.otsu}.`;
}
function v3Hist(k){
  const c=V3.ch[k], cv=document.querySelector(`.v3c[data-k="${k}"] .v3hist`); if(!cv) return;
  const W=cv.clientWidth*2||300, H=68; cv.width=W; cv.height=H; const x=cv.getContext("2d"); x.clearRect(0,0,W,H);
  const mx=Math.max(...c.hist.slice(1))||1; x.fillStyle=(getComputedStyle(document.body).getPropertyValue("--mute")||"").trim()||"#888";
  c.hist.forEach((v,i)=>{ const h=Math.min(1,v/mx)*(H-4); x.fillRect(i*W/256,H-h,Math.ceil(W/256),h); });
  x.strokeStyle=v3Css(c); x.lineWidth=3;
  if(c.kind==="surf"){ if(c.thr!=null){ const X=c.thr/255*W; x.beginPath(); x.moveTo(X,0); x.lineTo(X,H); x.stroke(); } }
  else { x.beginPath(); x.moveTo(c.lo/255*W,H-1); x.lineTo(c.hi/255*W,1); x.lineTo(W,1); x.stroke(); }
}
function v3ChSync(k){
  const c=V3.ch[k], el=document.querySelector(`.v3c[data-k="${k}"]`); if(!el) return;
  const set=(sel,v,t)=>{ const i=el.querySelector(sel); if(i&&document.activeElement!==i) i.value=v; const b=i&&i.parentElement.querySelector("b"); if(b&&t!=null) b.textContent=t; };
  set(".lo",c.lo,c.lo); set(".hi",c.hi,c.hi); set(".op",Math.round(c.op*100),Math.round(c.op*100)+"%"); set(".sop",Math.round(c.sop*100),Math.round(c.sop*100)+"%");
  set(".thr",c.thr==null?128:c.thr,c.thr==null?"auto":c.thr);
  el.classList.toggle("off",!c.on); el.querySelector(".v3on input").checked=c.on;
  el.querySelectorAll(".v3kind button").forEach(b=>b.classList.toggle("on",b.dataset.kd===c.kind));
  el.querySelector(".v3vol").hidden=c.kind!=="vol"; el.querySelector(".v3surf").hidden=c.kind!=="surf";
  v3Hist(k); v3ChInfo(k);
}
function v3AutoRange(c){                              // like Fiji's Auto: press again for more contrast
  const h=c.hist.map(v=>Math.expm1(v)), tot=h.reduce((a,b)=>a+b,0);
  c.auto=c.auto&&c.auto>=10?c.auto/2:5000;
  const lim=tot/10, thr=tot/c.auto; let a=0,b=255;
  while(a<255&&!(h[a]>thr&&h[a]<=lim)) a++;
  while(b>0&&!(h[b]>thr&&h[b]<=lim)) b--;
  if(b>a){ c.lo=a; c.hi=b; } else { c.lo=c.lo0; c.hi=c.hi0; c.auto=0; }
}
function v3Panel(){
  const j=V3.info; if(!j) return;
  $("#v3info").textContent=`${j.w} × ${j.h} × ${j.d} voxels of ${V3.uxy.toFixed(2)} × ${V3.uxy.toFixed(2)} × ${V3.uz.toFixed(2)} µm, ${j.how}`+
    (V3.zKnown?"":". Z spacing unknown: drawn as cubes")+(V3.xyKnown?"":". Pixel size unknown");
  $("#v3ch").innerHTML=V3.ch.map((c,k)=>`<div class="v3c" data-k="${k}">
   <div class="v3ch"><label class="v3on"><input type="checkbox"><span class="sw" style="background:${v3Css(c)}"></span><span class="nm" title="${esc(c.name)}">${esc(c.name)}</span></label>
    <select class="v3colsel" title="Colour">${V3COL.map(([v,t])=>`<option value="${v}"${v===c.colName?" selected":""}>${t}</option>`).join("")}</select></div>
   <div class="seg inl v3kind"><button type="button" data-kd="vol" title="The light of the stain, see-through">Volume</button><button type="button" data-kd="surf" title="A solid, shaded 3D surface around the bright regions (like Imaris Surfaces)">Surface</button></div>
   <canvas class="v3hist"></canvas>
   <div class="v3vol">
    <label class="v3s"><span>Min</span><input type="range" class="lo" min="0" max="254" step="1"><b></b></label>
    <label class="v3s"><span>Max</span><input type="range" class="hi" min="1" max="255" step="1"><b></b></label>
    <label class="v3s"><span>Opacity</span><input type="range" class="op" min="0" max="100" step="1"><b></b></label>
    <div class="v3row" style="margin-top:3px"><button class="link v3auto" title="Like Fiji's Auto: press again for more contrast">Auto</button><button class="link v3rst">Reset</button></div>
   </div>
   <div class="v3surf">
    <label class="v3s"><span>Threshold</span><input type="range" class="thr" min="1" max="254" step="1"><b></b></label>
    <label class="v3s"><span>Smoothing</span><input type="number" class="sm" min="0" max="40" step="0.5" value="${c.smooth}"><b>µm</b></label>
    <label class="v3s"><span>Leave out &lt;</span><input type="number" class="mn" min="0" step="100" value="${c.minv}"><b>µm³</b></label>
    <label class="chk"><input type="checkbox" class="lg"${c.largest?" checked":""}><span>Biggest piece only</span></label>
    <label class="v3s"><span>Opacity</span><input type="range" class="sop" min="5" max="100" step="1"><b></b></label>
    <p class="hint v3sinfo"></p>
   </div></div>`).join("");
  document.querySelectorAll("#v3ch .v3c").forEach(el=>{
    const k=+el.dataset.k, c=V3.ch[k], q=s=>el.querySelector(s);
    q(".v3on input").onchange=e=>{ c.on=e.target.checked; v3ChSync(k); v3Req(); };
    q(".v3colsel").onchange=e=>{ c.colName=e.target.value; q(".sw").style.background=v3Css(c); v3Hist(k); v3Req(); };
    el.querySelectorAll(".v3kind button").forEach(b=>b.onclick=()=>{ c.kind=b.dataset.kd; if(!c.on) c.on=true; v3ChSync(k); if(c.kind==="surf"&&!c.stex&&!c.busy) v3Surf(k); v3Req(); });
    q(".lo").oninput=e=>{ c.lo=Math.min(+e.target.value,c.hi-1); v3ChSync(k); v3Req(true); };
    q(".hi").oninput=e=>{ c.hi=Math.max(+e.target.value,c.lo+1); v3ChSync(k); v3Req(true); };
    q(".op").oninput=e=>{ c.op=+e.target.value/100; v3ChSync(k); v3Req(true); };
    q(".sop").oninput=e=>{ c.sop=+e.target.value/100; v3ChSync(k); v3Req(true); };
    q(".v3auto").onclick=()=>{ v3AutoRange(c); v3ChSync(k); v3Req(); };
    q(".v3rst").onclick=()=>{ c.lo=c.lo0; c.hi=c.hi0; c.op=c.name==="DAPI"?0.3:0.7; c.auto=0; v3ChSync(k); v3Req(); };
    q(".thr").oninput=e=>{ c.thr=+e.target.value; v3ChSync(k); v3Req(true); v3SurfSoon(k,450); };
    q(".sm").onchange=e=>{ c.smooth=Math.max(0,Math.min(40,+e.target.value||0)); e.target.value=c.smooth; v3Surf(k); };
    q(".mn").onchange=e=>{ c.minv=Math.max(0,+e.target.value||0); e.target.value=c.minv; v3Surf(k); };
    q(".lg").onchange=e=>{ c.largest=e.target.checked; v3Surf(k); };
    v3ChSync(k);
  });
  v3Static(); v3CutSync(); v3Keys(); v3Saved();
}
function v3Static(){
  document.querySelectorAll("#v3mode button").forEach(b=>b.classList.toggle("on",b.dataset.m===V3.mode));
  document.querySelectorAll("#v3bg button").forEach(b=>b.classList.toggle("on",b.dataset.b===V3.bg));
  $("#v3stage").classList.toggle("wbg",V3.bg==="white");
  $("#v3frame").checked=V3.frame; $("#v3bar").checked=V3.bar; $("#v3barum").value=V3.barUm; $("#v3size").value=V3.size;
  if(!$("#v3out").options.length) $("#v3out").innerHTML=V3OUT.map((o,i)=>`<option value="${i}">${o[2]}</option>`).join("");
  $("#v3out").value=V3.out;
  document.querySelectorAll("#v3mk button").forEach(b=>b.classList.toggle("on",b.dataset.k===V3.mk));
  $("#v3mkh").textContent=V3MK[V3.mk][0]; $("#v3keyw").hidden=V3.mk!=="keys";
  if(!V3.durSet) $("#v3dur").value=V3.mk==="keys"?Math.max(4,(V3.keys.length-1)*4):V3MK[V3.mk][1];
}
function v3CutSync(){
  document.querySelectorAll(".v3cut input[type=range]").forEach(i=>{ if(document.activeElement!==i) i.value=Math.round(V3.clip[+i.dataset.c]*1000); });
  const [w,h,d]=V3.dims, u=V3.xyKnown?"µm":"px", f=(a,b,n,um)=>`${Math.round(a*n*um)}–${Math.round(b*n*um)} ${u}`;
  const ux=V3.xyKnown?V3.uxy:1, uz=V3.xyKnown?V3.uz:1;
  $("#v3cx").textContent=f(V3.clip[0],V3.clip[1],w,ux); $("#v3cy").textContent=f(V3.clip[2],V3.clip[3],h,ux);
  $("#v3cz").textContent=V3.xyKnown?f(V3.clip[4],V3.clip[5],d,uz)+" deep":`slices ${Math.round(V3.clip[4]*d)+1}–${Math.round(V3.clip[5]*d)}`;
}
document.querySelectorAll(".v3cut input[type=range]").forEach(i=>i.oninput=()=>{
  const c=+i.dataset.c, v=+i.value/1000, o=c^1;
  V3.clip[c]=c%2?Math.max(v,V3.clip[o]+0.01):Math.min(v,V3.clip[o]-0.01); v3CutSync(); v3Req(true); });
$("#v3cutr").onclick=()=>{ V3.clip=[0,1,0,1,0,1]; v3CutSync(); v3Req(); };
document.querySelectorAll("#v3mode button").forEach(b=>b.onclick=()=>{ V3.mode=b.dataset.m; v3Static(); v3Req(); });
document.querySelectorAll("#v3bg button").forEach(b=>b.onclick=()=>{ V3.bg=b.dataset.b; v3Static(); V3.ch.forEach((c,k)=>v3Hist(k)); v3Req(); });
$("#v3frame").onchange=e=>{ V3.frame=e.target.checked; v3Req(); };
$("#v3bar").onchange=e=>{ V3.bar=e.target.checked; v3Req(); };
$("#v3barum").oninput=e=>{ V3.barUm=Math.max(0,+e.target.value||0); v3Req(); };
$("#v3size").onchange=e=>{ V3.size=+e.target.value; if(V3.items.length) v3Load(); };
$("#v3out").onchange=e=>{ V3.out=+e.target.value; v3Req(); };
document.querySelectorAll("#v3mk button").forEach(b=>b.onclick=()=>{ V3.mk=b.dataset.k; v3Static(); });
$("#v3dur").oninput=()=>{ V3.durSet=true; };
document.querySelectorAll(".v3views button").forEach(b=>b.onclick=e=>{ e.stopPropagation();
  const v=b.dataset.v; if(v==="reset"){ V3.q=[0,0,0,1]; V3.zoom=1; V3.pan=[0,0]; } else V3.q=V3VIEW[v].slice(); v3Req(); });
// ---- mouse / keys
(()=>{
  const st=$("#v3stage");
  st.addEventListener("pointerdown",e=>{ if(V3.busy||V3.movie||e.target.closest(".v3views")) return; st.setPointerCapture(e.pointerId);
    V3.drag={x:e.clientX,y:e.clientY,pan:e.shiftKey||e.altKey||e.button===2}; st.classList.add("drag"); });
  st.addEventListener("pointermove",e=>{ const d=V3.drag; if(!d) return; const dx=e.clientX-d.x, dy=e.clientY-d.y; d.x=e.clientX; d.y=e.clientY;
    if(d.pan){ const s=1.2/V3.zoom/st.clientHeight; V3.pan[0]+=dx*s; V3.pan[1]-=dy*s; }
    else { const a=Math.hypot(dx,dy)*0.008; if(a>0) V3.q=qnorm(qmul(qax([dy,dx,0],a),V3.q)); }
    v3Req(true); });
  const up=()=>{ if(!V3.drag) return; V3.drag=null; st.classList.remove("drag"); v3Req(); };
  st.addEventListener("pointerup",up); st.addEventListener("pointercancel",up);
  st.addEventListener("contextmenu",e=>e.preventDefault());
  st.addEventListener("dblclick",e=>{ if(e.target.closest(".v3views")) return; V3.q=[0,0,0,1]; V3.zoom=1; V3.pan=[0,0]; v3Req(); });
  st.addEventListener("wheel",e=>{ e.preventDefault(); if(V3.busy||V3.movie) return;
    V3.zoom=Math.min(60,Math.max(0.2,V3.zoom*Math.exp(-e.deltaY*(e.ctrlKey?0.01:0.0015)))); v3Req(true); },{passive:false});
  window.addEventListener("resize",()=>{ if($("#v3m").classList.contains("on")) v3Req(); });
})();
document.addEventListener("keydown",e=>{
  if(!$("#v3m").classList.contains("on")) return;
  if(e.key==="Escape"){ if(!V3.movie&&!V3.busy) v3Close(); return; }
  const a=document.activeElement; if(a&&(a.tagName==="INPUT"&&a.type!=="range"&&a.type!=="checkbox"||a.tagName==="SELECT")) return;
  const r={ArrowLeft:[0,-1,0],ArrowRight:[0,1,0],ArrowUp:[-1,0,0],ArrowDown:[1,0,0]}[e.key];
  if(r&&!V3.movie){ e.preventDefault(); V3.q=qnorm(qmul(qax(r,Math.PI/36),V3.q)); v3Req(); }
});
function v3Close(){ $("#v3m").classList.remove("on"); }
$("#v3x").onclick=()=>{ if(!V3.movie&&!V3.busy) v3Close(); };
// ---- key frames
function v3Keys(){
  $("#v3keys").innerHTML=V3.keys.map((k,i)=>`<span class="v3key" data-i="${i}"><img src="${k.thumb}" alt="key frame ${i+1}" title="Go to this view"><span>${i+1}</span><button class="x" title="Remove">×</button></span>`).join("")
    ||'<span class="hint" style="margin:0">No key frames yet. A movie needs at least two.</span>';
  document.querySelectorAll("#v3keys .v3key").forEach(el=>{ const i=+el.dataset.i, K=V3.keys[i];
    el.querySelector("img").onclick=()=>{ V3.q=K.q.slice(); V3.zoom=K.zoom; V3.pan=K.pan.slice(); V3.clip=K.clip.slice();
      K.ch.forEach((s,k)=>{ if(V3.ch[k]) Object.assign(V3.ch[k],{on:s.on,op:s.op,sop:s.sop,lo:s.lo,hi:s.hi}); });
      V3.ch.forEach((c,k)=>v3ChSync(k)); v3CutSync(); v3Req(); };
    el.querySelector(".x").onclick=()=>{ V3.keys.splice(i,1); v3Keys(); v3Static(); }; });
}
$("#v3kadd").onclick=()=>{
  if(!V3.ch.length) return; const st=v3Cur(), [ow,oh]=v3OutSize(), h=90, w=Math.round(h*ow/oh);
  const thumb=v3Render({...v3OutState(st),zoom:v3OutState(st).zoom},w,h,"normal").c.toDataURL("image/jpeg",0.8);
  V3.keys.push({...st,thumb}); v3Keys(); v3Static();
};
$("#v3kclr").onclick=()=>{ V3.keys=[]; v3Keys(); v3Static(); };
function v3Lerp(a,b,u){
  return {q:qslerp(a.q,b.q,u),zoom:Math.exp(Math.log(a.zoom)*(1-u)+Math.log(b.zoom)*u),pan:a.pan.map((v,i)=>v+(b.pan[i]-v)*u),
    clip:a.clip.map((v,i)=>v+(b.clip[i]-v)*u),
    ch:a.ch.map((s,k)=>{ const d=b.ch[k]||s, va=s.on?1:0, vb=d.on?1:0, L=(x,y)=>x+(y-x)*u;
      return {on:true,vis:L(va,vb),op:L(s.op,d.op),sop:L(s.sop,d.sop),lo:L(s.lo,d.lo),hi:L(s.hi,d.hi)}; })};
}
function v3Plan(kind){
  const c=v3Cur();
  if(kind==="turn") return {loop:true,f:t=>({...c,q:qnorm(qmul(qax([0,1,0],2*Math.PI*t),c.q))})};
  if(kind==="rock") return {loop:true,f:t=>({...c,q:qnorm(qmul(qax([0,1,0],Math.PI/6*Math.sin(2*Math.PI*t)),c.q))})};
  if(kind==="cut"){ const z0=c.clip[4], z1=c.clip[5]; return {loop:false,f:t=>({...c,clip:[c.clip[0],c.clip[1],c.clip[2],c.clip[3],z0+(z1-z0)*0.97*t,z1]})}; }
  const K=V3.keys.map(k=>({...k}));
  return {loop:false,f:t=>{ const n=K.length-1, x=Math.min(n-1e-9,Math.max(0,t*n)), j=Math.floor(x), u=0.5-0.5*Math.cos(Math.PI*(x-j)); return v3Lerp(K[j],K[j+1],u); }};
}
// ---- saving
function v3Saved(){
  $("#v3savedw").hidden=!V3.saved.length;
  $("#v3saved").innerHTML=V3.saved.map(s=>s.kind==="movie"?
    `<div class="v3item"><video src="${s.url||""}" muted loop playsinline controls></video><span>${esc(s.file)}<br><small>${s.note||""}</small></span></div>`:
    `<div class="v3item"><img src="${s.thumb}" alt=""><span>${esc(s.file)}<br><small>${s.note||""}</small></span></div>`).join("");
  $("#v3where").textContent=V3.run?"in "+V3.run.split("/").pop():"";
}
$("#v3reveal").onclick=async()=>{ if(V3.run) try{ await v3Post("/reveal",{run:V3.run}); }catch(e){} };
const v3Stem=()=>V3.file.replace(/\.[^.]+$/,"");
$("#v3snap").onclick=async()=>{
  if(!V3.ch.length||V3.busy) return; const b=$("#v3snap"), [W,H]=v3OutSize();
  b.disabled=true; b.textContent="Saving…"; $("#v3msg").textContent="";
  try{
    await new Promise(r=>setTimeout(r,30));
    const st=v3OutState(v3Cur()), {c,bar}=v3Render(st,W,H,"fine"), png=c.toDataURL("image/png");
    const tc=document.createElement("canvas"); tc.width=240; tc.height=Math.round(240*H/W); tc.getContext("2d").drawImage(c,0,0,tc.width,tc.height);
    const r=await v3Post("/save3d",{name:v3Stem(),species,run:V3.run,png,view:v3Meta(st,W,H,bar)}), j=await r.json(); if(!r.ok) throw new Error(j.error||r.statusText);
    V3.run=j.run; V3.saved.unshift({kind:"snap",file:j.file,thumb:tc.toDataURL("image/jpeg",0.8),note:`${W} × ${H} PNG`}); v3Saved();
    b.textContent="Saved ✓"; setTimeout(()=>b.textContent="Save snapshot",1500);
  }catch(e){ b.textContent="Save snapshot"; $("#v3msg").textContent="Could not save the snapshot: "+e.message; }
  b.disabled=false;
};
$("#v3stop").onclick=()=>{ V3.stop=true; $("#v3loadt").textContent="Stopping…"; };
$("#v3movie").onclick=async()=>{
  if(!V3.ch.length||V3.busy||V3.movie) return;
  if(V3.mk==="keys"&&V3.keys.length<2){ $("#v3mkh").textContent="Add at least two key frames first: set a view, “+ Add key frame”, change the view, add another."; return; }
  const [W,H]=v3OutSize(), fps=+$("#v3fps").value||24, dur=Math.max(1,Math.min(600,+$("#v3dur").value||10)), N=Math.max(2,Math.round(dur*fps));
  const plan=v3Plan(V3.mk), g0=v3OutState(v3Cur()), zk=g0.zoom/V3.zoom;
  const ld=$("#v3load"), ov=$("#v3ov"), ox=ov.getContext("2d");
  V3.movie=true; V3.stop=false; ld.classList.add("mv"); ld.hidden=false; $("#v3stop").hidden=false; $("#v3loads").textContent=""; $("#v3side").classList.add("busy");
  $("#v3loadt").textContent="Starting the movie…"; $("#v3loadp").style.width="0%";
  let mid=null, pending=null, t0=Date.now(); $("#v3msg").textContent="";
  try{
    const st0={...plan.f(0)}; st0.zoom*=zk; const bar0=v3Bar(st0,W,H);
    const r=await v3Post("/movie3d/start",{name:v3Stem(),species,run:V3.run,w:W,h:H,fps,
      view:{...v3Meta(st0,W,H,bar0),movie:{kind:V3.mk,frames:N,key_frames:V3.mk==="keys"?V3.keys.length:undefined}}});
    const j=await r.json(); if(!r.ok) throw new Error(j.error||r.statusText); mid=j.movie; V3.run=j.run;
    const [sw,sh]=[ov.width,ov.height], g=v3Guide(sw,sh);
    for(let i=0;i<N;i++){
      if(V3.stop) break;
      const st=plan.f(plan.loop?i/N:i/(N-1)); st.zoom*=zk;
      const {c}=v3Render(st,W,H,"movie");
      const px=c.getContext("2d",{willReadFrequently:true}).getImageData(0,0,W,H).data;   // raw pixels: the browser's JPEG encoder waits for idle time
      ox.clearRect(0,0,sw,sh); ox.drawImage(c,g.x,g.y,g.w,g.h);
      if(pending){ const pr=await pending; if(!pr.ok) throw new Error((await pr.json()).error||"frame not saved"); }
      pending=fetch(`/movie3d/frame?movie=${mid}&w=${W}&h=${H}`,{method:"POST",body:px});
      const f=(i+1)/N, left=(Date.now()-t0)/1000*(1-f)/f;
      $("#v3loadp").style.width=Math.round(100*f)+"%";
      $("#v3loadt").textContent=`Movie: frame ${i+1} of ${N}`+(i>4?` · about ${left<60?Math.ceil(left)+" s":(left/60).toFixed(1)+" min"} left`:"");
    }
    if(pending){ const pr=await pending; if(!pr.ok) throw new Error((await pr.json()).error||"frame not saved"); }
    const e=await v3Post("/movie3d/end",{movie:mid,cancel:V3.stop}), k=await e.json(); if(!e.ok) throw new Error(k.error||e.statusText);
    if(!k.cancelled){
      const fr=await fetch(`/file/${V3.run}/${encodeURIComponent(k.file)}`), url=fr.ok?URL.createObjectURL(await fr.blob()):"";
      V3.saved.unshift({kind:"movie",file:k.file,url,note:`${W} × ${H}, ${k.seconds} s, ${k.mb} MB`}); v3Saved();
    }
  }catch(err){
    if(mid) try{ await v3Post("/movie3d/end",{movie:mid,cancel:true}); }catch(e){}
    $("#v3msg").textContent="The movie could not be made: "+err.message;
  }
  V3.movie=false; V3.stop=false; ld.hidden=true; ld.classList.remove("mv"); $("#v3stop").hidden=true; $("#v3side").classList.remove("busy"); v3Req();
};
setInterval(()=>fetch("/ping").catch(()=>{}),5000); fetch("/ping");
let upHide="";                                         // versions: what is running, and whether a newer one is ready
async function upCheck(){
  let u; try{ u=await (await fetch("/update")).json(); }catch(e){ return; }
  const v=$("#ver"); v.hidden=!u.version; v.textContent="version "+u.version; if(u.page) v.href=u.page;
  const what=n=>n&&n.length?" What is new: "+n.join(" · "):"";
  let key="", tx="";
  if(u.needs_new_app){ key="app"+u.needs_new_app.version; tx=`Version ${u.needs_new_app.version} needs a new copy of the app. Download it and drag it into Applications, over the old one.`+what(u.needs_new_app.notes); }
  else if(u.ready){ key="ready"+u.ready.version; tx=`Version ${u.ready.version} is ready. It starts the next time you open IF Cleaner.`+what(u.ready.notes); }
  else if(u.updated_from){ key="new"+u.version; tx=`IF Cleaner was updated to version ${u.version}.`+what(u.notes); }
  const seen=(()=>{try{return localStorage.getItem("ifc_upseen")}catch(e){return ""}})();
  $("#upbar").hidden=!key||key===upHide||(key.startsWith("new")&&key===seen);
  $("#upbar").dataset.key=key; $("#uptx").textContent=tx;
  $("#upgo").hidden=!(key.startsWith("ready")&&u.can_restart);
  $("#uplink").hidden=!key.startsWith("app"); if(u.page) $("#uplink").href=u.page+"/releases/latest";
}
$("#upx").onclick=()=>{ upHide=$("#upbar").dataset.key; try{localStorage.setItem("ifc_upseen",upHide)}catch(e){} $("#upbar").hidden=true; };
$("#upgo").onclick=async()=>{
  if(items.length&&!confirm("Restart IF Cleaner now? The images in the list have to be added again; saved results stay.")) return;
  const r=await fetch("/restart",{method:"POST"}); if(!r.ok){ $("#uptx").textContent=(await r.json()).error; return; }
  $("#uptx").textContent="Restarting…"; $("#upgo").hidden=true;
  await new Promise(z=>setTimeout(z,1500));
  for(let i=0;i<120;i++){ try{ if((await fetch("/ping")).ok){ location.reload(); return; } }catch(e){} await new Promise(z=>setTimeout(z,500)); }
  $("#uptx").textContent="IF Cleaner did not start again. Open it from Applications.";
};
upCheck(); setInterval(upCheck,600000);
$("#quit").onclick=async()=>{try{await fetch("/quit",{method:"POST"})}catch(e){}
  document.body.innerHTML='<p style="padding:40px;font:16px sans-serif">IF Cleaner has stopped. You can close this tab.</p>'};
</script></body></html>
"""


def main(updater=None):
    """Runs until Quit. The packaged app comes in through if_clean_start.py, which passes `updater`
    and starts the server again when this returns "restart"."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    url = f"http://127.0.0.1:{PORT}"
    UPDATER[0] = updater
    try:
        srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:                                    # already running: just open it
        print(f"IF Cleaner is already running - opening {url}")
        webbrowser.open(url)
        return
    print(f"IF Cleaner running at {url}  (close this window or press Ctrl+C to stop)")
    if "--no-browser" not in sys.argv and "--serve" not in sys.argv:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    SERVER[0] = srv

    def watchdog():                                 # stop when no browser tab has pinged for 2 minutes
        while True:
            time.sleep(10)
            if time.time() - LAST_PING[0] > 120 and not LOCK.locked():
                srv.shutdown()
                return
    threading.Thread(target=watchdog, daemon=True).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    srv.server_close()
    print("IF Cleaner stopped.")
    return "restart" if RESTART[0] else None


if __name__ == "__main__":
    main()
