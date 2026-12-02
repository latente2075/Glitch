#!/usr/bin/env python3
"""
glitch_gui.py — Glitch art / databending in tempo reale (GUI Tkinter)

The image becomes a BMP, the header is kept intact and "audio effects" act
ONLY on the stream of pixel bytes. Every effect has its own slider and the
preview updates in real time.

Requirements: pip install pillow numpy   (tkinter ships with Python;
                                          on Linux: sudo apt install python3-tk)
Usage:        python3 glitch_gui.py [image.jpg] [--lang it|en]

Controls:
  - hold the mouse on the preview     -> show the original
  - double-click a slider's name      -> reset it to its default
  - Ctrl+O open, Ctrl+S save

Note: units "‰ row" are per-mille of the length of one pixel row (in bytes),
so the downscaled preview and the full-resolution export look very similar.
"""

import io
import json
import locale
import os
import random
import struct
import sys
import threading
import time

import numpy as np
from PIL import Image, ImageOps

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from PIL import ImageTk
except ImportError:  # permette di importare il motore anche senza tkinter
    tk = None


# ==========================================================================
# MOTORE (nessuna dipendenza dalla GUI)
# ==========================================================================

def split_header(bmp_bytes: bytes):
    """Separa header (BITMAPFILEHEADER + DIB) dai dati pixel."""
    if bmp_bytes[0:2] != b"BM":
        raise ValueError("Non è un BMP valido.")
    offset = struct.unpack("<I", bmp_bytes[10:14])[0]
    return bmp_bytes[:offset], bmp_bytes[offset:]


class Source:
    """Immagine -> header BMP + byte pixel (larghezza multipla di 4 => niente padding di riga)."""

    def __init__(self, img: Image.Image):
        w, h = img.size
        if w % 4:
            raise ValueError("La larghezza deve essere multipla di 4.")
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="BMP")
        self.header, pix = split_header(buf.getvalue())
        self.width, self.height = w, h
        self.stride = w * 3
        if len(pix) != self.stride * h:
            raise ValueError("Layout BMP inatteso.")
        self.pixels = np.frombuffer(pix, dtype=np.uint8)


def moving_average_causal(x: np.ndarray, w: int) -> np.ndarray:
    n = x.size
    c = np.zeros(n + 1, dtype=np.float64)
    np.cumsum(x, dtype=np.float64, out=c[1:])
    lp = x.copy()
    lp[w - 1:] = ((c[w:] - c[:-w]) / w).astype(np.float32)
    return lp


def smear_bytes(a: np.ndarray, rng, prob: float, maxlen: int) -> np.ndarray:
    """Sample & hold vettorizzato: in punti casuali congela un byte per un tratto."""
    n = a.size
    k = int(n * prob)
    if k < 1 or maxlen < 3:
        return a
    minlen = max(2, maxlen // 8)
    starts = (rng.random(k) * n).astype(np.int64)
    lens = rng.integers(minlen, maxlen + 1, k).astype(np.int32)
    last = np.full(n, -1, dtype=np.int32)
    ln = np.zeros(n, dtype=np.int32)
    last[starts] = starts
    ln[starts] = lens
    last = np.maximum.accumulate(last)
    idx = np.arange(n, dtype=np.int32)
    valid = last >= 0
    ls = np.where(valid, last, 0)
    covered = valid & ((idx - ls) < ln[ls])
    out = a.copy()
    out[covered] = a[ls[covered]]
    return out


def shuffle_blocks(a: np.ndarray, rng, swaps: int, bs: int) -> np.ndarray:
    n = a.size
    bs = max(3, bs)
    if swaps < 1 or n <= 2 * bs + 2:
        return a
    out = a.copy()
    pos = (rng.random((swaps, 2)) * (n - bs - 1)).astype(np.int64)
    for i, j in pos:
        tmp = out[i:i + bs].copy()
        out[i:i + bs] = out[j:j + bs]
        out[j:j + bs] = tmp
    return out


def apply_effects(src: Source, p: dict, seed: int) -> np.ndarray:
    n = src.pixels.size
    pm = src.stride / 1000.0  # byte per ‰ di riga
    x = src.pixels.astype(np.float32)

    # ---- 1. Livello / amplificazione ------------------------------------
    g = np.array([p["gain_b"], p["gain_g"], p["gain_r"]], dtype=np.float32) * np.float32(p["gain"])
    if not np.allclose(g, 1.0):
        v = x.reshape(-1, 3)
        v *= g
    if p["offset"]:
        x += np.float32(p["offset"])

    # ---- 2. Echo -----------------------------------------------------------
    d = int(p["echo_delay"] * pm)
    if d >= 1 and p["echo_mix"] > 0:
        base = x.copy()
        total = 1.0
        for k in range(1, int(p["echo_taps"]) + 1):
            dk = d * k
            if dk >= n:
                break
            w = p["echo_mix"] ** k
            x[dk:] += base[:-dk] * np.float32(w)
            total += w
        del base
        if p["normalize"]:
            x /= np.float32(total)

    # ---- 3. Riverbero ------------------------------------------------------
    if p["rev_amount"] > 0:
        taps = [18, 42, 81, 133, 267]  # ‰ di riga, poi scalati da "size"
        base = x.copy()
        total = 1.0
        for i, t in enumerate(taps):
            dly = max(1, int(t * p["rev_size"] * pm))
            if dly >= n:
                continue
            w = p["rev_amount"] * (p["rev_decay"] ** i)
            x[dly:] += base[:-dly] * np.float32(w)
            total += w
        del base
        if p["normalize"]:
            x /= np.float32(total)

    # ---- 4. Filtro passa-basso / enfasi (high-boost) ---------------------
    w = int(p["flt_win"] * pm)
    if 2 <= w < n and (p["lp_mix"] > 0 or p["hp_boost"] > 0):
        lp = moving_average_causal(x, w)
        x = x + (lp - x) * np.float32(p["lp_mix"]) + (x - lp) * np.float32(p["hp_boost"])
        del lp

    # ---- 5. Tremolo (modulazione d'ampiezza) -------------------------------
    if p["trem_depth"] > 0:
        per = max(2.0, p["trem_period"] * pm)
        ph = np.arange(n, dtype=np.float64) * (2 * np.pi / per)
        env = 1.0 - p["trem_depth"] * 0.5 * (1.0 + np.sin(ph))
        x *= env.astype(np.float32)
        del ph, env

    # ---- 6. Distorsione (saturazione tanh) -----------------------------------
    if p["drive"] > 0.01:
        dr = p["drive"]
        x = 127.5 + 127.5 * np.tanh(dr * (x - 127.5) / 127.5) / np.tanh(dr)

    # ---- 7. Bitcrush ---------------------------------------------------------
    lv = int(p["crush_levels"])
    if 2 <= lv < 256:
        step = 256.0 / lv
        x = np.floor(x / step) * step

    # ---- 8. Clipping duro ------------------------------------------------------
    lo, hi = p["clip_lo"], p["clip_hi"]
    if lo > 0 or hi < 255:
        hi = max(hi, lo + 1)
        x = np.clip(x, lo, hi)
        if p["stretch"]:
            x = (x - lo) / (hi - lo) * 255.0

    # ---- 9. Rumore -------------------------------------------------------------
    if p["noise"] > 0:
        rng = np.random.default_rng(seed + 101)
        x += rng.standard_normal(n, dtype=np.float32) * np.float32(p["noise"])

    # ---- Ritorno a 8 bit: clip oppure wrap (overflow) ----------------------
    x = np.rint(x)
    if p["wrap"]:
        a = np.mod(x, 256).astype(np.uint8)
    else:
        a = np.clip(x, 0, 255).astype(np.uint8)
    del x

    # ---- 10. Smear (sample & hold) ----------------------------------------------
    if p["smear_prob"] > 0:
        a = smear_bytes(a, np.random.default_rng(seed + 202), p["smear_prob"], int(p["smear_len"] * pm))

    # ---- 11. Byte shift ----------------------------------------------------------
    shift = int(p["shift_row"] * pm) + int(p["shift_fine"])
    if shift:
        a = np.roll(a, shift)

    # ---- 12. Block shuffle ---------------------------------------------------------
    if p["blk_swaps"] > 0:
        a = shuffle_blocks(a, np.random.default_rng(seed + 303), int(p["blk_swaps"]), int(p["blk_size"] * pm))

    # ---- 13. Channel pull ------------------------------------------------------------
    off = int(round(p["chan_pull"] * src.width / 1000.0))
    if off:
        px = a.reshape(-1, 3).copy()
        px[:, 0] = np.roll(px[:, 0], off)    # B
        px[:, 2] = np.roll(px[:, 2], -off)   # R
        a = px.reshape(-1)

    # ---- 14. Inversione ----------------------------------------------------------------
    if p["invert"]:
        a = 255 - a

    return a


def render_image(src: Source, p: dict, seed: int) -> Image.Image:
    a = apply_effects(src, p, seed)
    img = Image.open(io.BytesIO(src.header + a.tobytes()))
    img.load()
    return img.convert("RGB")


# ==========================================================================
# SLIDER DEFINITIONS
#   (key, min, max, default, resolution, random_range)
#   Labels live in TR ("l_<key>"), group titles in TR ("g_<id>").
# ==========================================================================

SPEC = [
    ("level", [
        ("gain", 0.0, 6.0, 1.0, 0.01, (1.3, 3.0)),
        ("gain_r", 0.0, 3.0, 1.0, 0.01, (0.5, 1.8)),
        ("gain_g", 0.0, 3.0, 1.0, 0.01, (0.5, 1.8)),
        ("gain_b", 0.0, 3.0, 1.0, 0.01, (0.5, 1.8)),
        ("offset", -128, 128, 0, 1, (-60, 60)),
    ]),
    ("echo", [
        ("echo_delay", 0, 3000, 0, 1, (30, 1500)),
        ("echo_mix", 0.0, 1.0, 0.5, 0.01, (0.3, 0.8)),
        ("echo_taps", 1, 8, 1, 1, (1, 5)),
    ]),
    ("reverb", [
        ("rev_amount", 0.0, 1.0, 0.0, 0.01, (0.3, 0.9)),
        ("rev_size", 0.1, 5.0, 1.0, 0.01, (0.5, 3.0)),
        ("rev_decay", 0.1, 0.95, 0.5, 0.01, (0.3, 0.8)),
    ]),
    ("filter", [
        ("flt_win", 2, 300, 20, 1, (10, 150)),
        ("lp_mix", 0.0, 1.0, 0.0, 0.01, (0.3, 1.0)),
        ("hp_boost", 0.0, 4.0, 0.0, 0.01, (0.5, 2.5)),
    ]),
    ("tremolo", [
        ("trem_depth", 0.0, 1.0, 0.0, 0.01, (0.3, 1.0)),
        ("trem_period", 5, 3000, 200, 1, (20, 1000)),
    ]),
    ("dist", [
        ("drive", 0.0, 10.0, 0.0, 0.05, (1.0, 6.0)),
        ("clip_lo", 0, 254, 0, 1, (0, 100)),
        ("clip_hi", 1, 255, 255, 1, (150, 255)),
        ("crush_levels", 2, 256, 256, 1, (4, 48)),
    ]),
    ("noise", [
        ("noise", 0.0, 80.0, 0.0, 0.5, (3.0, 30.0)),
    ]),
    ("smear", [
        ("smear_prob", 0.0, 0.05, 0.0, 0.0005, (0.002, 0.03)),
        ("smear_len", 5, 1500, 100, 1, (20, 500)),
    ]),
    ("shift", [
        ("shift_row", -2000, 2000, 0, 1, (-800, 800)),
        ("shift_fine", -9, 9, 0, 1, (-4, 4)),
    ]),
    ("blocks", [
        ("blk_swaps", 0, 400, 0, 1, (10, 200)),
        ("blk_size", 5, 1000, 80, 1, (20, 400)),
    ]),
    ("chan", [
        ("chan_pull", -100, 100, 0, 0.5, (-60, 60)),
    ]),
]

FLAGS = [
    ("normalize", True),
    ("wrap", False),
    ("stretch", False),
    ("invert", False),
]


# ==========================================================================
# TRANSLATIONS (runtime IT / EN switch)
# ==========================================================================

LANGS = {"it": "Italiano", "en": "English"}

TR = {
    "it": {
        # UI
        "open": "Apri…", "save": "Salva…", "reset": "Reset", "random": "Random",
        "presets": "Preset…", "seed": "Seed", "new": "Nuovo",
        "preview_px": "Anteprima px", "quality": "Qualità JPEG", "lang": "Lingua",
        "options": "Opzioni",
        "preset_save": "Salva preset…", "preset_load": "Carica preset…",
        "ft_images": "Immagini", "ft_all": "Tutti", "ft_preset": "Preset",
        "placeholder": "Ctrl+O per aprire un'immagine",
        # messages
        "st_open": "Apri un'immagine (Ctrl+O)",
        "err": "Errore",
        "err_open": "Impossibile aprire il file:\n{e}",
        "err_small": "Immagine troppo piccola.",
        "st_loaded": "{name} — {w}×{h}",
        "st_render": "{name} — anteprima {w}×{h} — {ms:.0f} ms (tieni premuto sull'immagine per l'originale)",
        "st_error": "Errore: {e}",
        "st_saving": "Elaborazione a piena risoluzione…",
        "st_saved": "Salvato: {p}",
        "st_save_err": "Errore nel salvataggio: {e}",
        "st_preset_saved": "Preset salvato: {p}",
        # groups
        "g_level": "Livello / Amplificazione", "g_echo": "Echo", "g_reverb": "Riverbero",
        "g_filter": "Filtro (passa-basso / enfasi)", "g_tremolo": "Tremolo",
        "g_dist": "Distorsione / Clipping / Bitcrush", "g_noise": "Rumore",
        "g_smear": "Smear (sample & hold)", "g_shift": "Spostamento byte",
        "g_blocks": "Blocchi scambiati", "g_chan": "Aberrazione canali",
        # sliders
        "l_gain": "Amplificazione", "l_gain_r": "Gain R", "l_gain_g": "Gain G", "l_gain_b": "Gain B",
        "l_offset": "Offset (DC)",
        "l_echo_delay": "Ritardo (‰ riga)", "l_echo_mix": "Decadimento / mix", "l_echo_taps": "Ripetizioni",
        "l_rev_amount": "Quantità", "l_rev_size": "Dimensione stanza", "l_rev_decay": "Decadimento",
        "l_flt_win": "Finestra (‰ riga)", "l_lp_mix": "Passa-basso (sfuma)", "l_hp_boost": "Enfasi bordi",
        "l_trem_depth": "Profondità", "l_trem_period": "Periodo (‰ riga)",
        "l_drive": "Distorsione (drive)", "l_clip_lo": "Clip minimo", "l_clip_hi": "Clip massimo",
        "l_crush_levels": "Bitcrush (livelli)",
        "l_noise": "Quantità",
        "l_smear_prob": "Densità", "l_smear_len": "Lunghezza max (‰ riga)",
        "l_shift_row": "Shift (‰ riga)", "l_shift_fine": "Shift fine (byte)",
        "l_blk_swaps": "Numero scambi", "l_blk_size": "Dimensione (‰ riga)",
        "l_chan_pull": "Spostamento (‰ larghezza)",
        # flags
        "f_normalize": "Compensa volume (echo/riverbero)",
        "f_wrap": "Wrap-around invece di clip (overflow)",
        "f_stretch": "Stira dinamica dopo il clipping",
        "f_invert": "Inverti",
    },
    "en": {
        "open": "Open…", "save": "Save…", "reset": "Reset", "random": "Randomize",
        "presets": "Presets…", "seed": "Seed", "new": "New",
        "preview_px": "Preview px", "quality": "JPEG quality", "lang": "Language",
        "options": "Options",
        "preset_save": "Save preset…", "preset_load": "Load preset…",
        "ft_images": "Images", "ft_all": "All files", "ft_preset": "Presets",
        "placeholder": "Press Ctrl+O to open an image",
        "st_open": "Open an image (Ctrl+O)",
        "err": "Error",
        "err_open": "Cannot open the file:\n{e}",
        "err_small": "Image too small.",
        "st_loaded": "{name} — {w}×{h}",
        "st_render": "{name} — preview {w}×{h} — {ms:.0f} ms (hold the mouse on the image to see the original)",
        "st_error": "Error: {e}",
        "st_saving": "Processing at full resolution…",
        "st_saved": "Saved: {p}",
        "st_save_err": "Save error: {e}",
        "st_preset_saved": "Preset saved: {p}",
        "g_level": "Level / Amplification", "g_echo": "Echo", "g_reverb": "Reverb",
        "g_filter": "Filter (low-pass / emphasis)", "g_tremolo": "Tremolo",
        "g_dist": "Distortion / Clipping / Bitcrush", "g_noise": "Noise",
        "g_smear": "Smear (sample & hold)", "g_shift": "Byte shift",
        "g_blocks": "Block shuffle", "g_chan": "Channel aberration",
        "l_gain": "Amplification", "l_gain_r": "Gain R", "l_gain_g": "Gain G", "l_gain_b": "Gain B",
        "l_offset": "Offset (DC)",
        "l_echo_delay": "Delay (‰ row)", "l_echo_mix": "Decay / mix", "l_echo_taps": "Repeats",
        "l_rev_amount": "Amount", "l_rev_size": "Room size", "l_rev_decay": "Decay",
        "l_flt_win": "Window (‰ row)", "l_lp_mix": "Low-pass (blend)", "l_hp_boost": "Edge emphasis",
        "l_trem_depth": "Depth", "l_trem_period": "Period (‰ row)",
        "l_drive": "Distortion (drive)", "l_clip_lo": "Clip floor", "l_clip_hi": "Clip ceiling",
        "l_crush_levels": "Bitcrush (levels)",
        "l_noise": "Amount",
        "l_smear_prob": "Density", "l_smear_len": "Max length (‰ row)",
        "l_shift_row": "Shift (‰ row)", "l_shift_fine": "Fine shift (bytes)",
        "l_blk_swaps": "Number of swaps", "l_blk_size": "Size (‰ row)",
        "l_chan_pull": "Offset (‰ width)",
        "f_normalize": "Compensate volume (echo/reverb)",
        "f_wrap": "Wrap-around instead of clip (overflow)",
        "f_stretch": "Stretch dynamics after clipping",
        "f_invert": "Invert",
    },
}

_LANG = "en"


def set_language(code: str) -> None:
    global _LANG
    _LANG = code if code in TR else "en"


def t(key: str, **kw) -> str:
    s = TR[_LANG].get(key) or TR["en"][key]
    return s.format(**kw) if kw else s


def detect_language() -> str:
    try:
        loc = locale.getlocale()[0] or locale.getdefaultlocale()[0] or ""
    except Exception:
        loc = ""
    return "it" if loc.lower().startswith("it") else "en"


# ==========================================================================
# GUI
# ==========================================================================

if tk is not None:

    class Slider(ttk.Frame):
        def __init__(self, parent, spec, var, label):
            super().__init__(parent)
            self.key, self.lo, self.hi, self.default, self.res, _ = spec
            self.var = var
            self.columnconfigure(0, weight=1)
            self.name = ttk.Label(self, text=label)
            self.name.grid(row=0, column=0, sticky="w")
            self.val = ttk.Label(self, width=8, anchor="e")
            self.val.grid(row=0, column=1, sticky="e")
            self.scale = ttk.Scale(self, from_=self.lo, to=self.hi, variable=var, command=self._snap)
            self.scale.grid(row=1, column=0, columnspan=2, sticky="ew")
            self.name.bind("<Double-Button-1>", lambda e: self.reset())
            self._trace = self.var.trace_add("write", lambda *a: self._label())
            self._label()

        def _fmt(self, v):
            if self.res >= 1:
                return f"{int(round(v))}"
            if self.res >= 0.01:
                return f"{v:.2f}"
            return f"{v:.4f}"

        def _label(self):
            try:
                self.val.configure(text=self._fmt(float(self.var.get())))
            except (tk.TclError, ValueError):
                pass

        def _snap(self, v):
            x = round(float(v) / self.res) * self.res
            if abs(x - float(self.var.get())) > 1e-12:
                self.var.set(x)

        def reset(self):
            self.var.set(self.default)

        def destroy(self):
            try:
                self.var.trace_remove("write", self._trace)
            except Exception:
                pass
            super().destroy()

    class App:
        PREVIEW_SIZES = ["480", "800", "1200", "1600"]

        def __init__(self, root, path=None, lang=None):
            self.root = root
            root.geometry("1320x820")
            root.minsize(900, 560)

            # variables live for the whole session (widgets are rebuilt on language change)
            self.vars = {s[0]: tk.DoubleVar(value=s[3]) for _, specs in SPEC for s in specs}
            self.flags = {k: tk.BooleanVar(value=d) for k, d in FLAGS}
            for v in list(self.vars.values()) + list(self.flags.values()):
                v.trace_add("write", lambda *a: self.schedule())
            self.sliders = {}

            self.original = None
            self.psrc = None
            self.porig = None
            self.current = None
            self.photo = None
            self.showing_original = False
            self._job = None
            self.path = None

            self.seed = tk.IntVar(value=1234)
            self.seed.trace_add("write", lambda *a: self.schedule())
            self.quality = tk.IntVar(value=95)
            self.prev_res = tk.StringVar(value="800")
            self.status = tk.StringVar()
            self.lang_var = tk.StringVar()

            set_language(lang or detect_language())
            self._build_ui()
            root.bind("<Control-o>", lambda e: self.open_dialog())
            root.bind("<Control-s>", lambda e: self.save())

            if path:
                self.load(path)

        # ---------------------------------------------------------------- UI
        def _build_ui(self):
            self.root.title("Glitch Lab")
            self.lang_var.set(LANGS[_LANG])
            if self.original is None:
                self.status.set(t("st_open"))

            top = ttk.Frame(self.root, padding=(6, 6))
            top.pack(side="top", fill="x")
            ttk.Button(top, text=t("open"), command=self.open_dialog).pack(side="left")
            self.btn_save = ttk.Button(top, text=t("save"), command=self.save)
            self.btn_save.pack(side="left", padx=(4, 0))
            ttk.Separator(top, orient="vertical").pack(side="left", fill="y", padx=8)
            ttk.Button(top, text=t("reset"), command=self.reset_all).pack(side="left")
            ttk.Button(top, text=t("random"), command=self.randomize).pack(side="left", padx=(4, 0))
            ttk.Button(top, text=t("presets"), command=self.preset_menu).pack(side="left", padx=(4, 0))
            ttk.Separator(top, orient="vertical").pack(side="left", fill="y", padx=8)
            ttk.Label(top, text=t("seed")).pack(side="left")
            ttk.Spinbox(top, from_=0, to=999999, width=7, textvariable=self.seed,
                        command=self.schedule).pack(side="left", padx=(4, 0))
            ttk.Button(top, text=t("new"), width=6,
                       command=lambda: self.seed.set(random.randint(0, 99999))).pack(side="left", padx=(4, 0))
            ttk.Separator(top, orient="vertical").pack(side="left", fill="y", padx=8)
            ttk.Label(top, text=t("preview_px")).pack(side="left")
            cb = ttk.Combobox(top, values=self.PREVIEW_SIZES, textvariable=self.prev_res, width=5, state="readonly")
            cb.pack(side="left", padx=(4, 0))
            cb.bind("<<ComboboxSelected>>", lambda e: self.rebuild_preview())
            ttk.Label(top, text=t("quality")).pack(side="left", padx=(12, 0))
            ttk.Spinbox(top, from_=30, to=100, width=4, textvariable=self.quality).pack(side="left", padx=(4, 0))

            # language switch (right side of the toolbar)
            lang_cb = ttk.Combobox(top, values=list(LANGS.values()), textvariable=self.lang_var,
                                   width=9, state="readonly")
            lang_cb.pack(side="right")
            ttk.Label(top, text=t("lang")).pack(side="right", padx=(0, 4))
            lang_cb.bind("<<ComboboxSelected>>", lambda e: self.root.after(1, self._on_lang))

            ttk.Label(self.root, textvariable=self.status, anchor="w", relief="sunken", padding=(6, 2)
                      ).pack(side="bottom", fill="x")

            body = ttk.Frame(self.root)
            body.pack(side="top", fill="both", expand=True)

            right = ttk.Frame(body, width=360)
            right.pack(side="right", fill="y")
            right.pack_propagate(False)
            rc = tk.Canvas(right, highlightthickness=0)
            sb = ttk.Scrollbar(right, orient="vertical", command=rc.yview)
            inner = ttk.Frame(rc)
            win = rc.create_window((0, 0), window=inner, anchor="nw")
            inner.bind("<Configure>", lambda e: rc.configure(scrollregion=rc.bbox("all")))
            rc.bind("<Configure>", lambda e: rc.itemconfigure(win, width=e.width))
            rc.configure(yscrollcommand=sb.set)
            sb.pack(side="right", fill="y")
            rc.pack(side="left", fill="both", expand=True)

            def wheel(e):
                if e.num == 4 or e.delta > 0:
                    rc.yview_scroll(-1, "units")
                else:
                    rc.yview_scroll(1, "units")
            rc.bind_all("<MouseWheel>", wheel)
            rc.bind_all("<Button-4>", wheel)
            rc.bind_all("<Button-5>", wheel)

            self.sliders = {}
            for gid, specs in SPEC:
                lf = ttk.LabelFrame(inner, text=t("g_" + gid), padding=(8, 4))
                lf.pack(fill="x", padx=6, pady=4)
                for s in specs:
                    sl = Slider(lf, s, self.vars[s[0]], t("l_" + s[0]))
                    sl.pack(fill="x", pady=1)
                    self.sliders[s[0]] = sl

            lf = ttk.LabelFrame(inner, text=t("options"), padding=(8, 4))
            lf.pack(fill="x", padx=6, pady=4)
            for key, _ in FLAGS:
                ttk.Checkbutton(lf, text=t("f_" + key), variable=self.flags[key]).pack(anchor="w")

            self.canvas = tk.Canvas(body, bg="#202020", highlightthickness=0)
            self.canvas.pack(side="left", fill="both", expand=True)
            self.canvas.bind("<Configure>", lambda e: self.redraw())
            self.canvas.bind("<ButtonPress-1>", self._press)
            self.canvas.bind("<ButtonRelease-1>", self._release)

        def _on_lang(self, _e=None):
            code = next((c for c, n in LANGS.items() if n == self.lang_var.get()), "en")
            if code == _LANG:
                return
            set_language(code)
            # rebuild the widgets; Tk variables (and therefore all values) are preserved
            for w in self.root.winfo_children():
                w.destroy()
            self._build_ui()
            if self.psrc is not None:
                self.schedule()
            else:
                self.redraw()

        # ------------------------------------------------------- parameters
        def get_params(self):
            p = {k: float(v.get()) for k, v in self.vars.items()}
            p.update({k: bool(v.get()) for k, v in self.flags.items()})
            return p

        def get_seed(self):
            try:
                return int(self.seed.get())
            except (tk.TclError, ValueError):
                return 0

        def reset_all(self):
            for _, specs in SPEC:
                for s in specs:
                    self.vars[s[0]].set(s[3])
            for key, default in FLAGS:
                self.flags[key].set(default)

        def randomize(self):
            self.reset_all()
            groups = random.sample(SPEC, k=random.randint(2, 4))
            for _, specs in groups:
                for s in specs:
                    rr = s[5]
                    if rr:
                        v = random.uniform(*rr)
                        v = round(v / s[4]) * s[4]
                        self.vars[s[0]].set(v)
            self.seed.set(random.randint(0, 99999))

        # ----------------------------------------------------------- presets
        def preset_menu(self):
            m = tk.Menu(self.root, tearoff=0)
            m.add_command(label=t("preset_save"), command=self.save_preset)
            m.add_command(label=t("preset_load"), command=self.load_preset)
            m.tk_popup(self.root.winfo_pointerx(), self.root.winfo_pointery())

        def save_preset(self):
            path = filedialog.asksaveasfilename(defaultextension=".json",
                                                filetypes=[(t("ft_preset"), "*.json")])
            if not path:
                return
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"params": self.get_params(), "seed": self.get_seed()}, f, indent=2)
            self.status.set(t("st_preset_saved", p=path))

        def load_preset(self):
            path = filedialog.askopenfilename(filetypes=[(t("ft_preset"), "*.json")])
            if not path:
                return
            with open(path, "r", encoding="utf-8") as f:
                d = json.load(f)
            for k, v in d.get("params", {}).items():
                if k in self.vars:
                    self.vars[k].set(v)
                elif k in self.flags:
                    self.flags[k].set(bool(v))
            if "seed" in d:
                self.seed.set(int(d["seed"]))

        # ------------------------------------------------------------- files
        def open_dialog(self):
            path = filedialog.askopenfilename(
                filetypes=[(t("ft_images"), "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"),
                           (t("ft_all"), "*.*")])
            if path:
                self.load(path)

        def load(self, path):
            try:
                img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
            except Exception as e:
                messagebox.showerror(t("err"), t("err_open", e=e))
                return
            w, h = img.size
            w4 = w - (w % 4)
            if w4 < 4:
                messagebox.showerror(t("err"), t("err_small"))
                return
            if w4 != w:  # width multiple of 4 => no BMP row padding
                img = img.crop((0, 0, w4, h))
            self.original = img
            self.path = path
            self.rebuild_preview()
            self.status.set(t("st_loaded", name=os.path.basename(path), w=img.size[0], h=img.size[1]))

        def rebuild_preview(self):
            if self.original is None:
                return
            L = int(self.prev_res.get())
            p = self.original.copy()
            p.thumbnail((L, L), Image.LANCZOS)
            w, h = p.size
            w4 = max(4, w - (w % 4))
            if w4 != w:
                p = p.crop((0, 0, w4, h))
            self.porig = p
            self.psrc = Source(p)
            self.schedule()

        def save(self):
            if self.original is None:
                return
            base = os.path.splitext(os.path.basename(self.path or "glitch"))[0] + "_glitch"
            path = filedialog.asksaveasfilename(
                initialfile=base, defaultextension=".jpg",
                filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")])
            if not path:
                return
            params, seed = self.get_params(), self.get_seed()
            try:
                q = int(self.quality.get())
            except (tk.TclError, ValueError):
                q = 95
            self.status.set(t("st_saving"))
            self.btn_save.state(["disabled"])
            btn = self.btn_save

            def work():
                try:
                    img = render_image(Source(self.original), params, seed)
                    if path.lower().endswith(".png"):
                        img.save(path)
                    else:
                        img.save(path, format="JPEG", quality=q)
                    msg = lambda: t("st_saved", p=path)
                except Exception as e:  # incl. MemoryError
                    msg = lambda e=e: t("st_save_err", e=e)

                def done():
                    self.status.set(msg())
                    try:
                        btn.state(["!disabled"])
                    except tk.TclError:  # button was rebuilt by a language switch
                        self.btn_save.state(["!disabled"])
                self.root.after(0, done)

            threading.Thread(target=work, daemon=True).start()

        # ------------------------------------------------------------ render
        def schedule(self, *_):
            if self.psrc is None:
                return
            if self._job is not None:
                self.root.after_cancel(self._job)
            self._job = self.root.after(25, self.render)

        def render(self):
            self._job = None
            if self.psrc is None:
                return
            t0 = time.time()
            try:
                self.current = render_image(self.psrc, self.get_params(), self.get_seed())
            except Exception as e:
                self.status.set(t("st_error", e=e))
                return
            self.redraw()
            ms = (time.time() - t0) * 1000
            name = os.path.basename(self.path) if self.path else ""
            self.status.set(t("st_render", name=name, w=self.psrc.width, h=self.psrc.height, ms=ms))

        def redraw(self):
            self.canvas.delete("all")
            cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
            img = self.porig if self.showing_original else self.current
            if img is None:
                self.canvas.create_text(cw // 2, ch // 2, fill="#888", text=t("placeholder"))
                return
            iw, ih = img.size
            s = min(cw / iw, ch / ih)
            size = (max(1, int(iw * s)), max(1, int(ih * s)))
            shown = img if size == img.size else img.resize(size, Image.BILINEAR)
            self.photo = ImageTk.PhotoImage(shown)
            self.canvas.create_image(cw // 2, ch // 2, image=self.photo)

        def _press(self, e):
            if self.porig is not None:
                self.showing_original = True
                self.redraw()

        def _release(self, e):
            self.showing_original = False
            self.redraw()


def main():
    if tk is None:
        print("tkinter not available (Linux: sudo apt install python3-tk)", file=sys.stderr)
        sys.exit(1)
    args = sys.argv[1:]
    lang = None
    if "--lang" in args:
        i = args.index("--lang")
        lang = args[i + 1] if i + 1 < len(args) else None
        del args[i:i + 2]
    root = tk.Tk()
    App(root, args[0] if args else None, lang)
    root.mainloop()


if __name__ == "__main__":
    main()
