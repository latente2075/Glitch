#!/usr/bin/env python3
"""
glitch_art.py — Glitch art / databending su file JPG

Pipeline:
  JPG -> BMP -> salvo header BMP (BITMAPFILEHEADER + DIB header) ->
  applico effetti "audio" random (echo, riverbero, bitcrush, sample&hold,
  byte-shift, block-shuffle) sui SOLI byte dei dati pixel ->
  rimetto l'header salvato -> ricompongo il BMP -> converto in JPG.

Uso:
  python3 glitch_art.py input.jpg output.jpg
  python3 glitch_art.py input.jpg output.jpg --seed 42 --intensity 0.7
  python3 glitch_art.py input.jpg output.jpg --effects echo,smear,shift
"""

import argparse
import io
import random
import struct
import sys

import numpy as np
from PIL import Image


# --------------------------------------------------------------------------
# Conversione JPG <-> BMP
# --------------------------------------------------------------------------

def jpg_to_bmp_bytes(jpg_path: str) -> bytes:
    """Apre il jpg e lo restituisce come bytes di un BMP (24 bit, no compressione)."""
    img = Image.open(jpg_path).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="BMP")
    return buf.getvalue()


def bmp_bytes_to_jpg(bmp_bytes: bytes, jpg_path: str, quality: int = 95) -> None:
    buf = io.BytesIO(bmp_bytes)
    img = Image.open(buf)
    img.save(jpg_path, format="JPEG", quality=quality)


def split_header(bmp_bytes: bytes):
    """
    Separa l'header BMP (BITMAPFILEHEADER a 14 byte + DIB header a seguire)
    dai dati pixel veri e propri. L'offset dei dati pixel è scritto nei
    byte 10-13 del BITMAPFILEHEADER, quindi lo leggiamo da lì invece di
    assumere 54 byte fissi (funziona anche con varianti di header più grandi).
    """
    if bmp_bytes[0:2] != b"BM":
        raise ValueError("Non è un BMP valido (manca la firma 'BM').")
    pixel_data_offset = struct.unpack("<I", bmp_bytes[10:14])[0]
    header = bmp_bytes[:pixel_data_offset]
    pixel_data = bmp_bytes[pixel_data_offset:]
    return header, pixel_data


def rebuild_bmp(header: bytes, pixel_data: bytes) -> bytes:
    return header + pixel_data


# --------------------------------------------------------------------------
# "Effetti audio" applicati ai byte dei pixel
# --------------------------------------------------------------------------

def fx_echo(data: bytes, delay: int = 400, decay: float = 0.5) -> bytes:
    """Eco: somma una copia attenuata e ritardata del segnale a se stesso."""
    arr = np.frombuffer(data, dtype=np.uint8).astype(np.int32)
    out = arr.copy()
    if 0 < delay < len(arr):
        out[delay:] += (arr[:-delay] * decay).astype(np.int32)
    return np.clip(out, 0, 255).astype(np.uint8).tobytes()


def fx_reverb(data: bytes, decay: float = 0.35) -> bytes:
    """Riverbero: più echi a ritardi crescenti, ciascuno più debole del precedente."""
    taps = [211, 503, 977, 1601, 3203]
    arr = np.frombuffer(data, dtype=np.uint8).astype(np.int32)
    out = arr.copy()
    for i, delay in enumerate(taps):
        d = decay ** (i + 1)
        if delay < len(arr):
            out[delay:] += (arr[:-delay] * d).astype(np.int32)
    return np.clip(out, 0, 255).astype(np.uint8).tobytes()


def fx_bitcrush(data: bytes, levels: int = 24) -> bytes:
    """Riduce la risoluzione dei valori: bande di colore piatte, tipico effetto lo-fi."""
    arr = np.frombuffer(data, dtype=np.uint8)
    step = max(1, 256 // levels)
    out = (arr // step) * step
    return out.astype(np.uint8).tobytes()


def fx_smear(data: bytes, hold_min: int = 6, hold_max: int = 60, probability: float = 0.02) -> bytes:
    """
    Sample & hold: in punti casuali, "congela" un byte e lo ripete per un
    tratto -> è l'effetto di smearing/striscio orizzontale sull'immagine.
    """
    arr = bytearray(data)
    n = len(arr)
    i = 0
    while i < n:
        if random.random() < probability:
            hold_len = random.randint(hold_min, hold_max)
            end = min(i + hold_len, n)
            val = arr[i]
            for j in range(i, end):
                arr[j] = val
            i = end
        else:
            i += 1
    return bytes(arr)


def fx_byte_shift(data: bytes, shift: int = None) -> bytes:
    """
    Trasla ciclicamente l'intero flusso di byte. Siccome ogni pixel è
    normalmente 3 byte (B,G,R), uno shift non multiplo di 3 disallinea i
    canali colore in tutta l'immagine -> glitch cromatico diffuso.
    """
    arr = np.frombuffer(data, dtype=np.uint8)
    if shift is None:
        shift = random.randint(1, max(2, len(arr) // 200))
    return np.roll(arr, shift).tobytes()


def fx_block_shuffle(data: bytes, block_size: int = 96, num_swaps: int = 40) -> bytes:
    """Scambia a caso blocchi di byte tra loro: blocchi/rettangoli di immagine spostati."""
    arr = bytearray(data)
    n = len(arr)
    if n <= block_size:
        return bytes(arr)
    for _ in range(num_swaps):
        i = random.randint(0, n - block_size - 1)
        j = random.randint(0, n - block_size - 1)
        arr[i:i + block_size], arr[j:j + block_size] = (
            arr[j:j + block_size],
            arr[i:i + block_size],
        )
    return bytes(arr)


def fx_channel_pull(data: bytes, offset: int = 3) -> bytes:
    """
    Sposta solo uno dei tre canali colore (assumendo passo RGB=3 byte),
    creando frange cromatiche tipo aberrazione cromatica esagerata.
    """
    arr = np.frombuffer(data, dtype=np.uint8).copy()
    usable = (len(arr) // 3) * 3
    if usable == 0:
        return bytes(arr)
    pixels = arr[:usable].reshape(-1, 3)
    pixels[:, 0] = np.roll(pixels[:, 0], offset)       # canale B (in BMP l'ordine è BGR)
    pixels[:, 2] = np.roll(pixels[:, 2], -offset)      # canale R
    arr[:usable] = pixels.reshape(-1)
    return arr.tobytes()


EFFECTS = {
    "echo": fx_echo,
    "reverb": fx_reverb,
    "bitcrush": fx_bitcrush,
    "smear": fx_smear,
    "shift": fx_byte_shift,
    "blocks": fx_block_shuffle,
    "channel": fx_channel_pull,
}


# --------------------------------------------------------------------------
# Pipeline principale
# --------------------------------------------------------------------------

def glitch(
    input_jpg: str,
    output_jpg: str,
    effects: list[str] = None,
    intensity: float = 0.6,
    seed: int = None,
    quality: int = 95,
) -> None:
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    if effects is None:
        # Selezione casuale: un mix di glitch colore + smearing
        all_names = list(EFFECTS.keys())
        n_pick = random.randint(2, 4)
        effects = random.sample(all_names, n_pick)

    bmp_bytes = jpg_to_bmp_bytes(input_jpg)
    header, pixel_data = split_header(bmp_bytes)

    print(f"Header BMP conservato: {len(header)} byte")
    print(f"Dati pixel: {len(pixel_data)} byte")
    print(f"Effetti applicati: {', '.join(effects)} (intensity={intensity})")

    for name in effects:
        fn = EFFECTS[name]
        if name == "echo":
            delay = int(200 + 1500 * intensity)
            pixel_data = fn(pixel_data, delay=delay, decay=0.3 + 0.4 * intensity)
        elif name == "reverb":
            pixel_data = fn(pixel_data, decay=0.2 + 0.3 * intensity)
        elif name == "bitcrush":
            levels = max(4, int(64 - 48 * intensity))
            pixel_data = fn(pixel_data, levels=levels)
        elif name == "smear":
            pixel_data = fn(
                pixel_data,
                hold_min=4,
                hold_max=int(20 + 200 * intensity),
                probability=0.005 + 0.04 * intensity,
            )
        elif name == "shift":
            pixel_data = fn(pixel_data)
        elif name == "blocks":
            pixel_data = fn(
                pixel_data,
                block_size=64,
                num_swaps=int(10 + 80 * intensity),
            )
        elif name == "channel":
            pixel_data = fn(pixel_data, offset=int(2 + 20 * intensity))

    glitched_bmp = rebuild_bmp(header, pixel_data)
    bmp_bytes_to_jpg(glitched_bmp, output_jpg, quality=quality)
    print(f"Salvato: {output_jpg}")


def main():
    parser = argparse.ArgumentParser(description="Glitch art / databending su JPG")
    parser.add_argument("input", help="File JPG di input")
    parser.add_argument("output", help="File JPG di output")
    parser.add_argument(
        "--effects",
        help=f"Lista separata da virgole tra: {', '.join(EFFECTS.keys())}. "
        "Se omesso, ne sceglie alcuni a caso.",
        default=None,
    )
    parser.add_argument(
        "--intensity", type=float, default=0.6, help="Intensità 0.0-1.0 (default 0.6)"
    )
    parser.add_argument("--seed", type=int, default=None, help="Seed per riproducibilità")
    parser.add_argument("--quality", type=int, default=95, help="Qualità JPEG output")
    args = parser.parse_args()

    effects = args.effects.split(",") if args.effects else None
    if effects:
        bad = [e for e in effects if e not in EFFECTS]
        if bad:
            print(f"Effetti non validi: {bad}. Validi: {list(EFFECTS.keys())}", file=sys.stderr)
            sys.exit(1)

    glitch(
        args.input,
        args.output,
        effects=effects,
        intensity=args.intensity,
        seed=args.seed,
        quality=args.quality,
    )


if __name__ == "__main__":
    main()
