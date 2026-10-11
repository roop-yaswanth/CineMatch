"use client";

import { useCallback } from "react";

/**
 * Keeps a `position: fixed; bottom: 0` bar on the bottom edge of what the
 * user actually sees.
 *
 * Fixed elements are laid out against the *layout* viewport, which can
 * drift from the *visual* viewport: after a pinch-zoom (the visual viewport
 * scrolls inside the layout one), while mobile browser toolbars collapse or
 * expand mid-scroll, and in some emulators. The bar then slides partly off
 * the bottom of the screen. This follows `window.visualViewport` and
 * counter-translates (and, when zoomed, counter-scales) the bar so it stays
 * flush with the visible bottom at its normal size. When the on-screen
 * keyboard takes a large share of the height, the bar hides, as native tab
 * bars do.
 *
 * When the two viewports agree (the normal case) no transform is applied.
 * Returns a callback ref (React 19 ref cleanup).
 */
export function useVisualViewportPin<T extends HTMLElement>() {
  return useCallback((el: T | null) => {
    const vv = typeof window !== "undefined" ? window.visualViewport : null;
    if (!el || !vv) return;
    let raf = 0;

    const update = () => {
      raf = 0;
      const layoutH = window.innerHeight;
      const scale = vv.scale || 1;
      // Keyboard (or similar) covering a big part of the screen at 1x.
      const keyboard = scale < 1.01 && layoutH - vv.height > 150;
      el.style.visibility = keyboard ? "hidden" : "";
      if (keyboard) return;

      const k = 1 / scale;
      const h = el.offsetHeight;
      // Untransformed top-left is (0, layoutH - h). Move it to the visible
      // bottom-left corner, shrunk back to its 1x size.
      const tx = vv.offsetLeft;
      const ty = vv.offsetTop + vv.height - h * k - (layoutH - h);
      if (Math.abs(ty) < 0.5 && Math.abs(tx) < 0.5 && Math.abs(scale - 1) < 0.01) {
        el.style.transform = "";
        return;
      }
      el.style.transformOrigin = "0 0";
      el.style.transform = `translate3d(${tx}px, ${ty}px, 0) scale(${k})`;
    };
    const schedule = () => {
      if (!raf) raf = requestAnimationFrame(update);
    };

    update();
    vv.addEventListener("resize", schedule);
    vv.addEventListener("scroll", schedule);
    window.addEventListener("resize", schedule);
    return () => {
      vv.removeEventListener("resize", schedule);
      vv.removeEventListener("scroll", schedule);
      window.removeEventListener("resize", schedule);
      if (raf) cancelAnimationFrame(raf);
      el.style.transform = "";
      el.style.visibility = "";
    };
  }, []);
}
