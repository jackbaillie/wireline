# Design

Visual system for the Wireline UI. Register: product (see PRODUCT.md). One hand-rolled stylesheet
(`src/centre/static/app.css`), no framework, no build step.

## Redesign decisions (2026-12)

The earlier "instrument deck" (monospace chrome, uppercase table heads, cyan everywhere, Library
as the front door) read as a terminal dashboard rather than a tool for builders. Committed
decisions:

- **Scene:** a builder opens Wireline in a tab next to their editor and terminal, mostly between
  coding sessions in a dim room, and on a phone right after a Telegram alert. That keeps the theme
  dark; there is no light theme.
- **Home is the front door** (`/`). It leads with what Wireline *did*: the newest proposals filed
  into project repos and the urgent alerts sent to Telegram, then recent saves, the Inbox queue and
  today's brief. `/dashboard` 301-redirects to `/`.
- **Navigation order follows product priority:** Home · Projects · Library · Wiki · Inbox · Brief.
  System health (`/ops`, titled "System") and Settings (`/config`) move to the right of the bar.
  The bar carries a global search that goes to the Library ("Everything", `?kind=all&q=`).
- **One sans for the interface.** Navigation, labels, buttons, badges, tables and data use the
  system sans with tabular numbers. Monospace is only for things that are code: file names,
  paths, unit names, journals and config editors.
- **Sections, not cards.** Pages are a heading row (h2 + a "more" link) over hairline-separated
  rows. Bordered containers are reserved for list/detail workspaces, tables, editors and empty
  states.
- **Plain words.** No internal terms in the interface: the routing table is "Where notes go",
  the local machine is "this machine" (remote SSH host labels still show), "dormant" is
  "Paused", "unavailable" is "unreachable", stored source kinds read as "X bookmark",
  "YouTube save", "Feed" (`humanize.source_label`).

## Color

OKLCH throughout. Strategy: **Restrained** — carbon neutrals (hue 245, chroma ≤0.008) plus one
interactive cyan; red/amber/green only for state; crimson/amber importance marks for how much a
proposal matters.

| Token | Value | Role |
|---|---|---|
| `--bg` | `oklch(0.165 0.005 245)` | page ground, inset inputs |
| `--panel` | `oklch(0.2 0.006 245)` | bar, workspaces, tables |
| `--surface` | `oklch(0.24 0.007 245)` | hover wash |
| `--raise` | `oklch(0.275 0.007 245)` | buttons, current nav item, tags |
| `--line` / `--line-2` | `0.315` / `0.4` | hairlines / control borders |
| `--ink` / `--ink-2` | `0.955` / `0.87` | headings and body / list titles |
| `--mute` | `oklch(0.775 0.008 245)` | meta and secondary text (≥7:1) |
| `--faint` | `oklch(0.68 0.009 245)` | separators and hints only |
| `--acc` / `--acc-hot` | `oklch(0.8 0.115 200)` / `0.88` | links, primary button, focus |
| `--acc-dim` / `--acc-wash` | `0.3 0.055 205` / `0.245 0.03 210` | current tab / selected row, decision block |
| `--ok` `--warn` `--fail` | green / amber / red | state only |
| `--importance-high` / `-medium` | crimson / amber | importance marks |

Current navigation uses a neutral `--raise` fill, not cyan: cyan stays an affordance colour.

## Typography

System sans, 14px/1.55 base. Page title 22px/650; section heading 15px/650; list titles 14–15px/600;
reading prose 15px/1.65 capped at 72–75ch; meta 12.5–13.5px in `--mute`. No uppercase, no tracked
eyebrows; hierarchy comes from size, weight and ink step.

## Brand

- **Logo:** the name only. Lowercase "wireline" set in Jost Medium (weight 500, +0.01em tracking,
  font kerning), converted to outlines so no font ships or loads. The initial "w" takes the accent;
  "ireline" takes the ink. No pictorial mark.
- **Small mark:** a Jost Bold capital "W" alone, for the favicon and anywhere the UI needs a symbol.
- **Colour:** in the UI, the "w" uses `--acc` and the rest uses `--ink`. Files used outside the UI
  use fixed hex: `static/favicon.svg` is mid cyan `#21abb8`, readable on light and dark tab bars;
  `docs/images/logo.svg` (tight viewBox, aspect about 4.3:1; the README shows it at width 360) uses
  `#0091a4` and `#737b83`, at least 3.7:1 on both GitHub themes. No `<style>` inside the SVGs:
  the UI's CSP blocks inline styles.
- **Top bar:** the wordmark is inline SVG in `base.html`, 70×16.3px (about a 20px font size),
  coloured by `.bar-logo` in `app.css`, and lifted 2.5px so its baseline sits on the nav labels'
  baseline. The link's text is a visually hidden "Wireline".
- **Font licence:** Jost, © The Jost Project Authors, SIL Open Font License 1.1. Only glyph
  outlines are embedded.

## Shell

- **Bar (desktop):** 52px, wordmark, six routes, search, health link
  (LED + "All running" / "Needs a look" / "Something failed" + last collect), Settings, Log out.
  Under 1100px the collect age hides; 720–919px the search hides.
- **Dock (phone <720px):** Home · Projects · Library · Wiki · Inbox. The bar keeps the wordmark, health and
  Settings. Brief is reached from Home.

## Pages

- **Home:** two columns (1.65fr / 1fr). Main: "Newest proposals" (importance mark, title linking to
  the proposal's anchor on Projects, two-line excerpt, project · source · filed age; newest filing
  day first, most important first within a day) and "Alerts sent" (`_alerts.html`, read-only from
  `triage_urgent_pushes`; failed sends show "not delivered" with the reason). Side: "Recent saves"
  (deliberate saves and references, not automatic briefs), "To review" (Inbox), "Today's brief".
  Single column under 1100px; side sections tile.
- **Projects:** list/detail split. Rows show name, description and "N high · N open". Detail shows
  status facts, description, then open proposals under High · Medium · Low · Not yet sorted with
  each entry's `Source:` line in plain words, `Evidence:` links and filing age lifted into a meta
  row; Done collapses. Below: "Alerts sent", then "Where notes go" (project, machine, what it gets
  notes about, sent in 30 days, last sent) and a collapsed "Paused projects".
- **Library:** defaults to **Everything**; tabs Everything · Saves · Research. Source column and
  filters use plain source labels.
- **Wiki:** unchanged split; the folder path moved into the summary's tooltip.
- **Inbox, Brief, System, Settings:** same structure, restyled; copy rewritten in plain words.

## Components

- **Buttons:** 32px (28px small), radius 6px; neutral raised, primary = cyan fill with dark ink.
  Hover, active press, focus ring and disabled states on all.
- **Inputs/selects:** 32px, inset `--bg` / `--panel`, `--line-2` border; an actively filtering
  select gets the cyan wash.
- **Tabs and chips:** tabs are 6px-radius segments, chips are pills; current = `--acc-dim`.
- **Badges:** pills with text, semantic colour on a tint of itself. Never colour alone.
- **Importance:** a 7px square mark + word (High crimson, Medium amber, Low grey mark). Never a
  pill and never a side stripe.
- **Decision block (Inbox):** the only bordered block in the detail pane, a full cyan-tinted
  border on `--acc-wash`.
- **Tables:** sentence-case heads, hairline rows, hover wash; labelled cards under 720px.
- **Empty states** say what will appear and what causes it.

## List/detail workspaces

Inbox, Library, Wiki and Projects share one split (`.split`, `.library-workspace`): list left,
selected detail right, both scrolling inside a bounded height on desktop. Selection is a URL
(`sel`), phone is list-first with `view=detail` and a back link. Every Inbox form is a plain POST +
redirect; JavaScript only enhances.

## Motion

150–200ms `cubic-bezier(0.22, 1, 0.36, 1)` on hover/selection state only; the failing LED pulses.
`prefers-reduced-motion` disables all of it.

## Delivery

`base.html` requests `/static/app.css?v=<release>`; bump it when the stylesheet
changes. Python/template changes need a UI restart. Check desktop and phone widths against a
running instance.
