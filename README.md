# sōl — IN THE ABSENCE OF (Lookbook 01)

Minimalist white print & digital lookbook for **sōl** — simplified continuous one-line silhouettes of pop culture, luxury iconography, and collective memory.

## Palindromic 37-Page Architecture

The book is constructed with exact mirror symmetry around **Page 19 (`ō`)**, the mathematical center of the 37-page edition (18 pages before, 18 pages after):

| Pages | Section | Contents |
| --- | --- | --- |
| `01` | Front Cover | `IN THE ABSENCE OF` |
| `02` | Front Endpaper | Diagonal `sōl` pattern |
| `03` | Editorial I | Mirror (`STORE/image_ead95399.jpg`) — before Blank Page I |
| `04` | Pause I | Blank white breathing page |
| `05` | Editorial II | The Collective / Large Group (`STORE/image_87b1578c.jpg`) — after Blank Page I |
| `06` | Chapter **s** | Original S word wall with negative-space `s` |
| `07 – 18` | **Act I (`s → ō`)** | 12 curated pages: *Silhouette & Symbol*, *Solitude & Stance*, *Signal & Signature* |
| **`19`** | **Chapter `ō` (CENTER)** | **Exact center of the book** — Original Ō word wall with negative-space `ō` |
| `20 – 31` | **Act II (`ō → l`)** | 12 curated pages: *Origin & Myth*, *Lineage & Nostalgia (`bkaf`)*, *Legacy & Archive Index* |
| `32` | Chapter **l** | Original L word wall with negative-space `l` |
| `33` | Editorial III | Four Figures (`STORE/image_28490c98.jpg`) — before Blank Page II |
| `34` | Pause II | Blank white breathing page |
| `35` | Editorial IV | Black Sand Angel (`STORE/image_79236210.jpg`) — after Blank Page II |
| `36` | Back Endpaper | Diagonal `sōl` pattern |
| `37` | Back Cover | Mirrored `IN THE ABSENCE OF` |

## Digital & Print Usage

- **Digital Reader**: Open `index.html` (via any static server or GitHub Pages). Supports **Single**, **Two-Page Book Spread**, **Continuous Scroll**, **37-Page Overview Index**, keyboard navigation (`←` / `→`), chapter quick-jumps (`Cover / s / ō / l / Back`), **Phase 2 Render Spec** drawer, and direct **Print / Save PDF**.
- **Print-Ready PDF**: Pre-built at [`dist/sol-in-the-absence-of-lookbook.pdf`](dist/sol-in-the-absence-of-lookbook.pdf) (`11in × 6.1875in`, exact 16:9 landscape coffee-table format). Regenerate anytime after updating artwork:
  ```bash
  python3 scripts/build_pdf.py
  ```

## Phase 2 — Crisp Re-Rendering & 3D Sculpture Plan

Every artwork page in [`data/lookbook-manifest.json`](data/lookbook-manifest.json) carries a `phase2` specification ready for asset replacement once you're ready to render:

1. **Crisp 2D Vector / Print Linework** — Re-run source PNGs through `scripts/sol_squiggle.py` (`--size 9000` for archival print) to replace early raster drawings with razor-sharp uniform strokes.
2. **Environments** — Blank white walls, white cube galleries, and minimalist collector homes.
3. **3D Sculptures (KAWS & Koons Inspired)** — Matte ceramic/alabaster/obsidian resin paired with high-reflective mirror-polished chrome & steel across scales:
   - **Bookends (10–14 in)**: Pages 16, 28
   - **Indoor Gallery / Lobby (3.5–6 ft)**: Pages 07 (Bearbrick), 10, 14, 24, 29, 30
   - **Outdoor Monuments (20–28 ft)**: Pages 11, 20

Swap any image path in `data/lookbook-manifest.json` (or overwrite the file in `assets/art/`) and re-run `python3 scripts/build_pdf.py` to update both the digital lookbook and the print PDF automatically.
