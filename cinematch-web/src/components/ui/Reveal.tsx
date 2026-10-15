"use client";

import { useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { flushSync } from "react-dom";
import { prefersReducedMotion, springTiming } from "@/lib/motion";

/**
 * Shows/hides a block inside a flowing column (a sheet, a page) without
 * animating its height. A height animation re-lays out everything below it
 * on every frame, which is what made "Where to watch" stutter: the sheet
 * reflowed while images decoded and data arrived on the same thread.
 *
 * Here the block takes its full size at once and only transforms move (FLIP):
 * everything after it in the flow, up to the nearest scroll container, is
 * measured before and after and slides on a spring from where it was to where
 * it now is, while the block's content unrolls from its top edge. Transforms
 * run on the compositor, so a busy main thread can't stall them. Later height
 * changes (data loading in, a country with more services) glide the same way
 * instead of jumping.
 */
type Props = {
  open: boolean;
  children: ReactNode;
  style?: CSSProperties;
};

export default function Reveal({ open, children, style }: Props) {
  const [present, setPresent] = useState(open);
  // Mount in the same render that opens (state adjusted while rendering), so
  // the enter animation starts on the very first frame. With reduced motion,
  // closing unmounts at once.
  if (open && !present) setPresent(true);
  if (!open && present && prefersReducedMotion()) setPresent(false);

  const outerRef = useRef<HTMLDivElement | null>(null);
  const innerRef = useRef<HTMLDivElement | null>(null);
  const phase = useRef<"idle" | "enter" | "exit">("idle");
  const running = useRef<Animation[]>([]);
  const firstRun = useRef(true);

  useLayoutEffect(() => {
    const outer = outerRef.current;
    const inner = innerRef.current;
    if (firstRun.current) {
      // Already open on first render: no entrance, like initial={false}.
      firstRun.current = false;
      return;
    }
    if (!outer || !inner) return;
    running.current.forEach((a) => a.cancel());
    running.current = [];
    outer.style.overflow = "";
    phase.current = "idle";
    if (prefersReducedMotion()) return;

    // Where everything below sits with and without the block.
    const els = movers(outer);
    const withBlock = els.map(layoutTop);
    outer.style.display = "none";
    const withoutBlock = els.map(layoutTop);
    outer.style.display = "";

    const timing = springTiming("smooth");
    const hidden = `translateY(${-outer.offsetHeight}px)`;
    // Clip only while sliding, so popovers inside can overflow afterwards.
    outer.style.overflow = "hidden";

    if (open) {
      phase.current = "enter";
      const anims = [
        inner.animate([{ transform: hidden, opacity: 0 }, { opacity: 1, offset: 0.5 }, { transform: "none", opacity: 1 }], timing),
      ];
      els.forEach((el, i) => {
        const d = withoutBlock[i] - withBlock[i];
        if (d) anims.push(el.animate([{ transform: `translateY(${d}px)` }, { transform: "none" }], timing));
      });
      running.current = anims;
      anims[0].onfinish = () => {
        if (phase.current !== "enter") return;
        phase.current = "idle";
        outer.style.overflow = "";
        running.current = [];
      };
    } else {
      phase.current = "exit";
      const exitTiming = { ...timing, fill: "forwards" as const };
      const anims = [
        inner.animate([{ transform: "none", opacity: 1 }, { opacity: 0, offset: 0.6 }, { transform: hidden, opacity: 0 }], exitTiming),
      ];
      els.forEach((el, i) => {
        const d = withoutBlock[i] - withBlock[i];
        if (d) anims.push(el.animate([{ transform: "none" }, { transform: `translateY(${d}px)` }], exitTiming));
      });
      running.current = anims;
      anims[0].onfinish = () => {
        if (phase.current !== "exit") return;
        phase.current = "idle";
        // Unmount and drop the transforms in the same frame: the content's
        // layout moves up by exactly what its transform was holding.
        flushSync(() => setPresent(false));
        anims.forEach((a) => a.cancel());
        running.current = [];
      };
    }
  }, [open]);

  // While shown, any height change in the flow (this block's data arriving,
  // another country, images above loading) glides the content below instead
  // of letting it jump.
  useEffect(() => {
    const outer = outerRef.current;
    if (!present || !outer || typeof ResizeObserver === "undefined") return;
    let tops = new Map<HTMLElement, number>();
    let height = 0;
    let ownTop = 0;
    const record = () => {
      tops = new Map(movers(outer).map((el) => [el, layoutTop(el)]));
      height = outer.offsetHeight;
      ownTop = layoutTop(outer);
    };
    record();
    const ro = new ResizeObserver(() => {
      const prevTops = tops;
      const prevHeight = height;
      const prevOwnTop = ownTop;
      record();
      // A change above the block moves the block too; it isn't animated, so
      // neither is what follows it.
      if (phase.current === "exit" || ownTop !== prevOwnTop || prefersReducedMotion()) return;
      const timing = { ...springTiming("smooth"), composite: "add" as const };
      tops.forEach((top, el) => {
        const before = prevTops.get(el);
        if (before !== undefined && before !== top) {
          el.animate([{ transform: `translateY(${before - top}px)` }, { transform: "translateY(0)" }], timing);
        }
      });
      // Grew: hide its new bottom part until the content below has moved
      // out of the way, so the two never overlap.
      const grew = height - prevHeight;
      if (grew > 0 && phase.current === "idle") {
        outer.animate(
          [{ clipPath: `inset(0 0 ${grew}px 0 round 14px)` }, { clipPath: "inset(0 0 0 0 round 14px)" }],
          springTiming("smooth"),
        );
      }
    });
    for (let node: HTMLElement | null = outer; node; node = flowParent(node)) ro.observe(node);
    return () => ro.disconnect();
  }, [present]);

  if (!present) return null;
  return (
    <div ref={outerRef} style={{ position: "relative", zIndex: 2, ...style }}>
      <div ref={innerRef}>{children}</div>
    </div>
  );
}

/** The parent whose height change moves things below, or null at the
 *  nearest scroll container (nothing beyond it moves on screen). */
function flowParent(el: HTMLElement): HTMLElement | null {
  const p = el.parentElement;
  if (!p || p === document.body) return null;
  const o = getComputedStyle(p).overflowY;
  return o === "auto" || o === "scroll" ? null : p;
}

/** Everything after `el` in the flow: its later siblings, its parent's later
 *  siblings, and so on up to the scroll container. */
function movers(el: HTMLElement): HTMLElement[] {
  const out: HTMLElement[] = [];
  for (let node: HTMLElement | null = el; node; node = flowParent(node)) {
    for (let s = node.nextElementSibling; s; s = s.nextElementSibling) {
      if (s instanceof HTMLElement) out.push(s);
    }
  }
  return out;
}

/** Layout position, unaffected by scrolling and by running transforms. */
function layoutTop(el: HTMLElement): number {
  let top = 0;
  for (let n: HTMLElement | null = el; n; n = n.offsetParent as HTMLElement | null) top += n.offsetTop;
  return top;
}
