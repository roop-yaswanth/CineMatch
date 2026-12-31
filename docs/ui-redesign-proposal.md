# CineMatch UI proposal

> **Status (2026-12-31):** all three phases are implemented. Choices made for Phase 2:
> Instrument Serif as the display face; the logo's amber as the brand accent (kickers and
> eyebrows, focus rings, rank numerals); rail formats ranked / wide / feature / poster.
> Onboarding, login, the Preferences panel and the person page were then reviewed running.

Written 2026-12-31 after viewing the running app at 1440px, ~880px and 375px.
The dashboard was viewed signed-in against a local stand-in backend serving
real catalogue records; onboarding and the login screen were **not** viewed.

## What already works (keep)

- The near-black monochrome palette with the white accent. It lets the artwork carry the colour.
- Title logos in the hero and the sheet, source-marked scores (IMDb / RT / Letterboxd), the gold award pills.
- The glass capsule nav on desktop and the bottom bar on phones.
- The poster caption (title > facts > reason).
- The desktop detail sheet: three balanced columns, dense without feeling crowded.

The app is carefully built. The problem is not polish, it is **sameness and scale**: most
surfaces use one card size, one header style and one small type size, so nothing tells the
eye where to go first, and nothing is recognisably CineMatch.

## What I saw

| # | Where | Problem |
|---|---|---|
| 1 | Hero, desktop | The copy sits directly on the artwork with a weak scrim. On a bright still (3 Idiots) the overview is grey text over faces and is hard to read. |
| 2 | Hero, desktop | Six stacked elements of similar weight: kicker, logo, pills, why-line, overview, trailer-consent prompt, dots. At 1440px the whole block is small against a full-bleed image. |
| 3 | Hero, both | The trailer-consent prompt lives inside the copy until answered and is as prominent as the title. On phones it is a card larger than the title, under ~100px of empty space. |
| 4 | Rails | 15 rails; all but the Top 10 share one poster size, one gap and one header. The page has no rhythm, so rail 9 looks like rail 3. |
| 5 | Rail headers | Every rail has a 10px eyebrow plus a title. On "Because you liked" rails the meaning is in the eyebrow and the big line is a bare film name ("Twin Peaks"), which reads as a section *about* that film. Several eyebrows add nothing ("From your preferences", "From your profile", "Acclaimed" over "Award winners"). |
| 6 | Card reasons | The same line repeats across a rail and is cut off ("Drama, your top ge…"). |
| 7 | Type | Body is 13px, captions 11-12px, and the scale stops at 19px. Everything is Inter. It is legible but small on a large screen, and anonymous. |
| 8 | Colour | The logo is red-to-amber, the UI accent is white, kickers are orange, loves are green. There is no single brand colour doing a job. |
| 9 | Top bar on scroll | The floating islands have no backdrop, so the brand island overlaps rail headers as they scroll under it. |
| 10 | Search | The empty state is a blank page with one line of text. |
| 11 | Explore, tablet | Three very large posters per row at ~880px; little browsing density. |

## Proposal

### Phase 1 — hierarchy fixes (no new visual language)

Contained changes; each can be judged on its own.

1. **Hero legibility.** A left-anchored gradient scrim sized to the copy block, so text always has a dark field regardless of the still. Overview in primary text colour, two lines.
2. **Hero copy order.** Kicker, logo, one facts line, the why-line. The overview moves behind the title button (the sheet has it). Fewer, larger elements.
3. **Trailer consent out of the copy.** A small "Play previews" chip beside the play control and dots, instead of a prompt in the title block. Same consent rule, less weight. Closes the gap on phones.
4. **"Because you liked" header in one line**: *Because you liked* **Twin Peaks**, with the anchor's poster thumbnail beside it.
5. **Eyebrows only where they add a fact.** Keep "Just landed", "Before 2000", "Across cultures". Drop the ones that repeat the title.
6. **Reason lines.** A shorter vocabulary that fits the card width, and at most one use of a line per visible screen of a rail.
7. **Top bar on scroll.** A soft top gradient behind the islands once the hero has scrolled away.
8. **Search empty state.** Recent searches, then genre chips that open Explore filtered.

### Phase 2 — identity (your taste decides)

These change how the product looks, so I want your choice before building.

1. **Rail cadence.** Three formats on a repeating pattern instead of one: standard posters, a wide 16:9 "spotlight" rail (already used for the Top 10) for the director and award rails, and a taller feature rail for the first language rail. The page gets a rhythm; the content of each rail does not change.
2. **Type scale.** Raise body to 14-15px on desktop and extend the scale (24 / 32 / 44) for rail titles and the hero.
3. **A display typeface for headings.** One face with character for rail titles, the hero kicker and the Top 10 numerals; Inter stays for everything else. This is the single biggest lever for "recognisably CineMatch".
4. **One brand accent.** Take the amber from the logo and give it defined jobs only: active nav indicator, kicker rule, focus ring, rank numerals. White stays the primary action colour.

### Phase 3 — not yet reviewed

Onboarding (grid picker and swipe deck), the login screen, Preferences and the person page. I
have not seen these running, so I am not proposing changes to them yet.

## Risks and limits

- Judged against a stand-in backend: real rails may be shorter or differently mixed than what I saw.
- Phase 2.3 adds a font file. It should be self-hosted through `next/font` (no new CSP origin) and checked against the performance budget.
- The rail cadence must keep `buildShelves` deterministic and rails disjoint; it changes presentation variants only.
- No change here touches consent rules, the IMDb-only score policy or the trailer pool logic.
