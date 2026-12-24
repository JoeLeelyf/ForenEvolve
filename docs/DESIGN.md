# Design notes — ForenEvolve project page

Source of truth for the look of `docs/index.html`. Edit this before changing tokens.

## Dials
VARIANCE 5 | MOTION 1 | DENSITY 4

## Atmosphere
Quiet, editorial, paper-like: warm off-white paper, one deep teal accent taken from the paper's
figure palette (#1c6b62), hairline rules instead of cards or shadows. The page should read like
the front matter of the paper, not like a product landing page.

## Signature element
**The research card.** One small bordered block that reproduces the paper's core artifact — a
hypothesis recorded before training, its predicted bound, and the measured change checked after
the fact. It appears once, as a full block with a left accent rule, and its vocabulary
(hypothesis → prediction → measured) recurs in the Method prose.

## Palette
- Paper (`#fbfaf6`) — page background
- Ink (`#17191c`) — text (off-black, never #000)
- Ink-2 (`#3d434a`) — secondary text
- Muted (`#666d75`) — captions and meta
- Rule (`#ded9cd`) / Rule strong (`#c4bdaa`) — hairlines
- Accent (`#1c6b62`) / Accent ink (`#124e47`) / Accent wash (`#e9f1ef`) — links, labels, the
  research-card rule, table group headers. One accent only.

## Typography
- Display: Newsreader (serif) — title, section subheads, stats are sans-serif mono
- Body: Public Sans — 68ch max measure
- Mono: IBM Plex Mono — labels, numbers, paths, BibTeX
- Fallbacks are system stacks; fonts load from Google Fonts with `display=swap`

## Components
- Links: 44px-tall bordered buttons (`.btn`), one primary filled in accent; 1px press offset
- Stats: five-column hairline strip, no cards
- Tables: hairline rows, right-aligned tabular mono numbers, tinted group headers
- Research card: 1px border, 3px accent left rule
- Copy button on the BibTeX block
- No loading/empty/error states (static content, all assets local except fonts)

## Layout
- Max width 1080px; sections use a 150px label column + content column; collapse to one column
  below 760px; nav hidden below 640px
- Sticky top bar with section anchors; no centered hero
- `scroll-padding-top` keeps anchor targets clear of the sticky bar

## Motion
CSS transitions on buttons only (background, border-color, transform). Disabled under
`prefers-reduced-motion`.

## Banned
Inter, pure black, purple/blue neon, gradients, glows, emoji, three identical cards, centred
hero, stock photos, invented numbers (all figures come from the paper or `eval/results/`).
