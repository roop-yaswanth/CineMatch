"use client";

import { useCallback, useLayoutEffect, useRef, useState, type RefObject } from "react";

/**
 * Content-aware layout for the desktop movie sheet.
 *
 * The sheet has three columns: poster (L), trailer/overview/credits (M) and
 * rate/About (R). How tall each one is depends on the film (a one-line
 * overview, four Oscar categories, no Wikipedia lead...), so one fixed
 * arrangement always leaves a dead block somewhere. Two blocks can move:
 * the release/money facts and the awards. After layout, each column is
 * measured, each block is measured at each column's width (an offscreen
 * clone), and the blocks go where the tallest column ends up shortest.
 * About this film then grows into the height that is left, so a long lead
 * reads without scrolling when there is room.
 *
 * Stable by construction: column bases are measured without the movable
 * blocks, and a block's height is measured off-screen, so moving a block
 * never changes the inputs that moved it.
 */

export type SheetSlot = "L" | "M" | "R";

export interface SheetPlacement {
  facts: SheetSlot;
  awards: SheetSlot;
  /** Max height for About's text (px); null = the stylesheet default. */
  aboutMax: number | null;
}

/** Vertical gaps the layout puts before a block in each column. */
const GAP: Record<SheetSlot, number> = { L: 24, M: 16, R: 28 };
/** About never shrinks below ~6 lines when it has that much text. */
const ABOUT_MIN = 13 * 1.6 * 6;

export interface ColumnInput {
  /** Base heights without the movable blocks; R without About's text. */
  base: Record<SheetSlot, number>;
  /** Each block's height in each column (0 = no block). */
  facts: Record<SheetSlot, number>;
  awards: Record<SheetSlot, number>;
  /** About's text in R: its full height and its smallest (0 = none). */
  about: { natural: number; min: number };
  /** The R column exists (only when the sheet can rate). */
  hasRight: boolean;
}

export interface Placement {
  facts: SheetSlot;
  awards: SheetSlot;
  /** About's text height in R. */
  about: number;
  /** Column heights, About included. */
  heights: Record<SheetSlot, number>;
}

/**
 * The best placement: About fills R down to the taller of L and M (fully
 * shown when it fits), and the score is the sheet's height plus half of any
 * About text left to scroll, so blocks don't crowd About into a slot when
 * there is room elsewhere. Ties keep poster → middle → right.
 */
export function choosePlacement(input: ColumnInput): Placement {
  const slots: SheetSlot[] = input.hasRight ? ["L", "M", "R"] : ["L", "M"];
  const { natural, min } = input.about;
  let best: (Placement & { cost: number }) | null = null;
  for (const f of slots) {
    for (const a of slots) {
      const h = { ...input.base };
      if (input.facts[f] > 0) h[f] += GAP[f] + input.facts[f];
      if (input.awards[a] > 0) h[a] += GAP[a] + input.awards[a];
      const others = Math.max(h.L, h.M);
      const about = input.hasRight && natural > 0 ? Math.max(min, Math.min(natural, others - h.R)) : 0;
      if (input.hasRight) h.R += about;
      const height = Math.max(...slots.map((s) => h[s]));
      const cost = height + 0.5 * (natural - about);
      // 8px of slack: not worth a less familiar arrangement.
      if (!best || cost < best.cost - 8) best = { facts: f, awards: a, about, heights: h, cost };
    }
  }
  return best!;
}

/** Height of `node` laid out at `width`, as it would render in `slot`. */
function measureAt(node: HTMLElement, width: number, slot: SheetSlot, host: HTMLElement): number {
  const box = document.createElement("div");
  box.style.cssText = `position:absolute;left:-10000px;top:0;visibility:hidden;pointer-events:none;width:${Math.max(0, width)}px`;
  const clone = node.cloneNode(true) as HTMLElement;
  clone.setAttribute("data-slot", slot);
  box.appendChild(clone);
  host.appendChild(box);
  const h = clone.getBoundingClientRect().height;
  host.removeChild(box);
  return h;
}

type DivRef = RefObject<HTMLDivElement | null>;

export interface SheetRefs {
  /** Element the measuring clones are attached to (inherits the sheet's fonts). */
  host: DivRef;
  /** Poster card (L base). */
  poster: DivRef;
  /** Title/meta/ratings block above M and R. */
  top: DivRef;
  /** M's own content (trailer … credits), without slots. */
  middle: DivRef;
  /** R's own content above About (the rate control). */
  rate: DivRef;
  /** About this film section. */
  about: RefObject<HTMLElement | null>;
  /** Column boxes, for their widths. */
  colL: DivRef;
  colM: DivRef;
  colR: DivRef;
  /** The movable blocks' wrappers, wherever they currently render. */
  facts: DivRef;
  awards: DivRef;
}

const DEFAULT: SheetPlacement = { facts: "L", awards: "L", aboutMax: null };

export function useBalancedSheet(refs: SheetRefs, enabled: boolean, hasRight: boolean, contentKey: unknown): SheetPlacement {
  const [placement, setPlacement] = useState<SheetPlacement>(DEFAULT);
  const frame = useRef(0);
  // Each ref is stable; the object holding them may be new every render.
  const { host: hostRef, poster: posterRef, top: topRef, middle: middleRef, rate: rateRef, about: aboutRef } = refs;
  const { colL: colLRef, colM: colMRef, colR: colRRef, facts: factsRef, awards: awardsRef } = refs;

  const relayout = useCallback(() => {
    const host = hostRef.current;
    const poster = posterRef.current;
    const top = topRef.current;
    const middle = middleRef.current;
    const colL = colLRef.current;
    const colM = colMRef.current;
    if (!host || !poster || !top || !middle || !colL || !colM) return;
    const colR = colRRef.current;
    const rate = rateRef.current;
    const about = aboutRef.current;
    const aboutText = about?.querySelector<HTMLElement>(".film-x-about-text") ?? null;

    const width = (el: HTMLElement | null) => {
      if (!el) return 0;
      const cs = getComputedStyle(el);
      return el.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
    };
    const w: Record<SheetSlot, number> = { L: width(colL), M: width(colM), R: width(colR) };

    // About: its text can be anywhere between ~6 lines and its full length.
    const aboutNatural = aboutText ? aboutText.scrollHeight : 0;
    const aboutChrome = about && aboutText ? about.getBoundingClientRect().height - aboutText.getBoundingClientRect().height : 0;
    const aboutMin = Math.min(aboutNatural, ABOUT_MIN);

    const topH = top.getBoundingClientRect().height + 20; // + the column gap
    const rightBase = hasRight && rate
      ? topH + rate.getBoundingClientRect().height + (about ? 28 + aboutChrome : 0)
      : 0;
    const base: Record<SheetSlot, number> = {
      L: poster.getBoundingClientRect().height,
      M: topH + middle.getBoundingClientRect().height,
      R: rightBase,
    };

    const sizes = (node: HTMLElement | null): Record<SheetSlot, number> => {
      const target = node?.firstElementChild as HTMLElement | null;
      if (!target) return { L: 0, M: 0, R: 0 };
      return {
        L: measureAt(target, w.L, "L", host),
        M: measureAt(target, w.M, "M", host),
        R: hasRight ? measureAt(target, w.R, "R", host) : 0,
      };
    };

    const chosen = choosePlacement({
      base,
      facts: sizes(factsRef.current),
      awards: sizes(awardsRef.current),
      about: { natural: aboutNatural, min: aboutMin },
      hasRight,
    });
    // Whole text fits: a couple of spare pixels so rounding never leaves a
    // one-pixel scroll.
    const aboutMax = hasRight && aboutText ? Math.ceil(chosen.about) + (chosen.about >= aboutNatural ? 2 : 0) : null;

    setPlacement((prev) =>
      prev.facts === chosen.facts && prev.awards === chosen.awards && prev.aboutMax === aboutMax
        ? prev
        : { facts: chosen.facts, awards: chosen.awards, aboutMax }
    );
  }, [hostRef, posterRef, topRef, middleRef, rateRef, aboutRef, colLRef, colMRef, colRRef, factsRef, awardsRef, hasRight]);

  useLayoutEffect(() => {
    if (!enabled) return;
    const schedule = () => {
      cancelAnimationFrame(frame.current);
      frame.current = requestAnimationFrame(relayout);
    };
    relayout();
    const ro = new ResizeObserver(schedule);
    for (const el of [posterRef.current, topRef.current, middleRef.current, rateRef.current, colMRef.current, colRRef.current]) {
      if (el) ro.observe(el);
    }
    // Webfonts and late images change heights after the first pass.
    document.fonts?.ready.then(schedule).catch(() => {});
    return () => {
      ro.disconnect();
      cancelAnimationFrame(frame.current);
    };
  }, [enabled, relayout, posterRef, topRef, middleRef, rateRef, colMRef, colRRef, contentKey]);

  return enabled ? placement : DEFAULT;
}
