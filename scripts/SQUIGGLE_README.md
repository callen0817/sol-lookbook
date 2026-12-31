# SŌL Squiggle Generator

Converts logos, pop cartoons, and silhouettes into steady-hand, uniform-width continuous squiggle art matching the SŌL aesthetic.

## What It Does
- **Ignores backgrounds & shadows** — handles transparent PNGs (drops soft alpha shadows) and solid-background images (Lab color distance + shadow suppression).
- **Auto-matches primary color** — samples interior foreground pixels (ignoring edge anti-aliasing) with K-means clustering and picks the dominant brand color.
- **Keeps separated parts separate** — disconnected elements (like Adidas's 3 stripes, or a crescent + star) become separate continuous paths rather than one merged blob.
- **Steady-hand continuous lines** — uniform `stroke-width`, rounded caps/joins, and smooth Catmull-Rom cubic Bézier curves.
- **Vector + Raster output** — writes infinite-resolution **SVG** (one `<path>` per separated component) and supersampled transparent **PNG**.

## Quick Start

From `c:\Users\calle\sol-squiggle`:

```powershell
# Convert a single image (writes SVG + 2048px transparent PNG to ./output)
python sol_squiggle.py path\to\image.png

# Batch-convert an entire folder
python sol_squiggle.py path\to\folder -o output
```

## Useful Options

| Flag | Default | Description |
| --- | --- | --- |
| `-o, --output` | `output` | Output folder |
| `--rows` | `30` | Approximate number of zig-zag rows (lower = bolder/looser, higher = denser) |
| `--stroke-width` | `8.5` | Consistent stroke width (in 1000-unit SVG coords) |
| `--smoothness` | `0.35` | Curve roundness: `0.0` (sharp) to `1.0` (very rounded) |
| `--method` | `auto` | `auto` (rows for simple shapes, limb-following for branching shapes), `scan`, or `skeleton` |
| `--style` | `zigzag` | `zigzag` (classic sawtooth) or `coil` (back-and-forth horizontal loops) |
| `--angle` | `auto` | Scanline direction: `auto`, `0` (horizontal), `perp`, or degrees |
| `--color` | auto | Override primary hex color (e.g. `"#111111"`) |
| `--size` | `2048` | Output PNG dimension (square pixels; e.g. `9000` to match archival prints) |
| `--bg` | transparent | Optional solid background hex (e.g. `"#ffffff"`) |
| `--bg-tol` | `28` | Background removal tolerance (raise for noisy backgrounds) |
| `--invert` | off | Invert foreground/background mask |
| `--keep-shadows` | off | Disable automatic shadow suppression |
| `--svg-only` / `--png-only` | both | Output only SVG or only PNG |

## Examples

```powershell
# Bold, minimal logo with custom color
python sol_squiggle.py logo.png --rows 22 --stroke-width 11 --color "#e63946"

# High-res 9000x9000 print export (matching your existing PNG folder)
python sol_squiggle.py character.png --size 9000 -o prints

# Force classic horizontal scanline zig-zags
python sol_squiggle.py rings.png --method scan --angle 0
```

## Files
- `sol_squiggle.py` — main CLI and vector/PNG renderer
- `skeleton_fill.py` — branch-aware centerline squiggle engine for characters & silhouettes
- `test_samples/` — synthetic test logos (Adidas-style stripes, swoosh, cartoon character, crescent + star, mouse head, interlocking rings)
- `output/` — generated previews
