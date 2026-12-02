# Glitch Lab

A real-time **glitch art / databending** tool for photographs. Load an image, drag the sliders, watch it fall apart, save the result.

Glitch Lab treats your image the way an audio editor treats a waveform: the picture is converted to a raw BMP, its header is set aside, and "audio effects" (echo, reverb, bitcrushing, tremolo, clipping…) are applied directly to the stream of pixel bytes. The original header is then put back, so the file stays valid and decodes into a broken, beautiful mess.

<!-- TODO: add a screenshot, e.g. docs/screenshot.jpg, and a before/after pair -->

## Features

- Live preview that updates while you move the sliders
- 11 effect groups, each with its own controls (see below)
- Deterministic randomness: the same seed always gives the same glitch
- Hold the mouse button on the preview to compare with the original
- **Randomize** button, plus save/load of presets as JSON
- Full-resolution export to JPEG or PNG, processed in the background
- Interface in **English and Italian**, switchable at runtime from the toolbar

## Requirements

- Python 3.9 or newer
- [Pillow](https://python-pillow.org/) and [NumPy](https://numpy.org/)
- Tkinter (bundled with Python on Windows and macOS; on Debian/Ubuntu: `sudo apt install python3-tk`)

```bash
pip install pillow numpy
```

## Usage

```bash
python glitch_gui.py                  # start empty, then File > Open
python glitch_gui.py photo.jpg        # open an image directly
python glitch_gui.py photo.jpg --lang it
```

The interface language defaults to your system locale (Italian if it starts with `it`, English otherwise) and can be changed at any time from the **Language** menu in the top-right corner. Slider values are kept when you switch.

| Action | How |
|---|---|
| Open / Save | `Ctrl+O` / `Ctrl+S` |
| Show the original | hold the mouse button on the preview |
| Reset one slider | double-click its name |
| Reset everything | **Reset** |
| Random glitch | **Randomize** (picks 2-4 effect groups) |
| New random pattern, same settings | **New** next to *Seed* |

## Effects

Effects are applied in this order. Every slider at its default value means "off", so the starting point is the untouched image.

| Group | What it does |
|---|---|
| **Level / Amplification** | Global gain, per-channel gain (R, G, B) and DC offset. |
| **Echo** | Adds delayed, attenuated copies of the byte stream. Delay, decay and number of repeats. |
| **Reverb** | Five echoes at increasing delays, each weaker than the last. Amount, room size, decay. |
| **Filter** | Low-pass blend (smooths along the byte stream, giving horizontal streaks) and high-boost edge emphasis. |
| **Tremolo** | Sinusoidal amplitude modulation: periodic bands of light and dark. |
| **Distortion / Clipping / Bitcrush** | `tanh` saturation, hard clip floor and ceiling, and level reduction for flat colour bands. |
| **Noise** | Gaussian noise added to the byte values. |
| **Smear** | Sample & hold: random bytes are frozen and repeated, dragging pixels sideways. |
| **Byte shift** | Cyclic shift of the whole stream. A shift that isn't a multiple of 3 misaligns the colour channels. |
| **Block shuffle** | Swaps random chunks of bytes, displacing rectangles of the image. |
| **Channel aberration** | Pulls the R and B channels in opposite directions. |

Options:

- **Compensate volume**: keeps echo and reverb from blowing out the image (on by default)
- **Wrap-around instead of clip**: values overflow modulo 256 instead of saturating, which produces harsh inverted bands
- **Stretch dynamics after clipping**: rescales the clipped range back to 0-255
- **Invert**

### About the "‰ row" units

Delays and lengths are expressed in per-mille of one pixel row (in bytes), not as absolute byte counts. This keeps the downscaled preview and the full-resolution export visually consistent. Random positions are drawn from the same seed, so they are statistically similar, not pixel-identical, between preview and export.

## Exporting

**Save** processes the original image at full resolution in a background thread and writes a JPEG (quality adjustable in the toolbar) or PNG, chosen by the file extension.

Notes:

- The image width is cropped to a multiple of 4 (at most 3 pixels on the right edge) so the BMP has no row padding and the colour channels stay aligned.
- Large files need a lot of memory, because the filter uses 64-bit accumulators. A 24 MP image can use several GB of RAM during export. Lower the filter strength or resize the image first if you run into trouble.

## Building a standalone executable

```bash
pip install pyinstaller
pyinstaller --onefile --windowed glitch_gui.py
```

The executable ends up in `dist/`.

## How it works

1. The image is saved as an uncompressed 24-bit BMP in memory.
2. The BMP header (file header + DIB header) is split off, using the pixel-data offset stored in bytes 10-13.
3. Every effect runs on the pixel bytes only, as float32 so intermediate values can exceed 0-255 until the final clip or wrap.
4. The header is re-attached and the result is decoded again as an ordinary image.

Because the header is never touched, any decoder accepts the file, whatever has happened to the pixels.

## Command line version

`glitch_art.py` is the original non-interactive script that inspired this tool (random effect selection, `--seed`, `--intensity`, `--effects`).

## License

TODO: choose a license (MIT?) and add a `LICENSE` file.
