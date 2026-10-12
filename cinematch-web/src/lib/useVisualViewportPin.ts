"use client";

import { useCallback } from "react";

/**
 * Keeps a `position: fixed; bottom: 0` bar on the bottom edge of what the
 * user actually sees.
 *
 * Fixed elements are laid out against the *layout* viewport. After a
 * pinch-zoom the *visual* viewport pans inside it and the bar slides partly
 * off screen. While zoomed, this follows `window.visualViewport` and
 * counter-translates and counter-scales the bar so it stays flush with the
 * visible bottom at its normal size. While a text field has focus and the
 * keyboard has taken a big share of the height, the bar hides, as native
 * tab bars do.
 *
 * At 1x it does nothing: browsers already keep fixed bars on screen while
 * their toolbars collapse, and correcting those mid-scroll (the two
 * viewports update a frame apart) made the bar jitter, or hide outright
 * in some in-app browsers whose heights differ by more than a keyboard.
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
      const active = document.activeElement as HTMLElement | null;
      const typing = !!active && (
        active.isContentEditable ||
        active.tagName === "TEXTAREA" ||
        (active.tagName === "INPUT" &&
          !/^(button|checkbox|radio|range|color|file|submit|reset|image)$/i.test((active as HTMLInputElement).type))
      );
      const keyboard = typing && layoutH - vv.height > 150;
      el.style.visibility = keyboard ? "hidden" : "";
      if (keyboard || scale < 1.01) {
        el.style.transform = "";
        return;
      }

      const k = 1 / scale;
      const h = el.offsetHeight;
      // Untransformed top-left is (0, layoutH - h). Move it to the visible
      // bottom-left corner, shrunk back to its 1x size.
      const tx = vv.offsetLeft;
      const ty = vv.offsetTop + vv.height - h * k - (layoutH - h);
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
    document.addEventListener("focusin", schedule);
    document.addEventListener("focusout", schedule);
    return () => {
      document.removeEventListener("focusin", schedule);
      document.removeEventListener("focusout", schedule);
      vv.removeEventListener("resize", schedule);
      vv.removeEventListener("scroll", schedule);
      window.removeEventListener("resize", schedule);
      if (raf) cancelAnimationFrame(raf);
      el.style.transform = "";
      el.style.visibility = "";
    };
  }, []);
}
