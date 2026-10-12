/**
 * Reaction burst: the tapped emoji springs out of its button and floats up,
 * with a few small sparks. Pure DOM + Web Animations — no React state, so it
 * costs nothing to the tree and keeps flying even after the card it came
 * from is removed from the rail. It sits above everything (hover cards,
 * modals) so it's never painted underneath the surface that was tapped.
 */

export type BurstAction = "dislike" | "like" | "love" | "watchlist";

const GLYPH: Record<BurstAction, string> = {
  dislike: "🙁",
  like: "😀",
  love: "😍",
  watchlist: "🔖",
};

const SPARKS: Record<BurstAction, string[]> = {
  dislike: [],
  like: ["✨", "✨"],
  love: ["❤️", "💖", "✨"],
  watchlist: ["✨"],
};

function removeWhenDone(anim: Animation, el: HTMLElement): void {
  anim.onfinish = anim.oncancel = () => el.remove();
}

function spawn(glyph: string, x: number, y: number, size: number): HTMLSpanElement {
  const el = document.createElement("span");
  el.textContent = glyph;
  el.setAttribute("aria-hidden", "true");
  el.style.cssText =
    `position:fixed;left:${x}px;top:${y}px;z-index:2147483647;pointer-events:none;` +
    `font-size:${size}px;line-height:1;transform:translate(-50%,-50%);will-change:transform,opacity;`;
  document.body.appendChild(el);
  return el;
}

export function emojiBurst(origin: Element, action: BurstAction): void {
  if (typeof window === "undefined" || typeof Element.prototype.animate !== "function") return;

  const r = origin.getBoundingClientRect();
  const x = r.left + r.width / 2;
  const y = r.top + r.height / 2;

  // Reduced motion (an OS setting many people have on) still gets the
  // feedback, just without movement: the emoji fades in above the button
  // and out again. It used to show nothing at all.
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    const still = spawn(GLYPH[action], x, y - 34, 26);
    removeWhenDone(still.animate(
      [{ opacity: 0 }, { opacity: 1, offset: 0.2 }, { opacity: 1, offset: 0.7 }, { opacity: 0 }],
      { duration: 900, easing: "ease-out" }
    ), still);
    return;
  }

  // Main glyph: pop, then drift up with a slight sway and fade.
  const main = spawn(GLYPH[action], x, y, 26);
  const sway = action === "dislike" ? 0 : (Math.random() < 0.5 ? -1 : 1) * 14;
  removeWhenDone(main.animate(
      [
        { transform: "translate(-50%,-50%) scale(0.4)", opacity: 0 },
        { transform: "translate(-50%,-80%) scale(1.5)", opacity: 1, offset: 0.18 },
        { transform: `translate(calc(-50% + ${sway}px),-260%) scale(1.25)`, opacity: 1, offset: 0.55 },
        { transform: `translate(calc(-50% + ${sway * 1.6}px),-420%) scale(1.1)`, opacity: 0 },
      ],
      {
        duration: action === "dislike" ? 700 : 950,
        easing: "cubic-bezier(0.22, 1, 0.36, 1)",
      }
    ), main);

  // Sparks: fan out from the button and fade.
  SPARKS[action].forEach((glyph, i, arr) => {
    const spark = spawn(glyph, x, y, 13);
    const angle = (-90 + (i - (arr.length - 1) / 2) * 50) * (Math.PI / 180);
    const dist = 44 + Math.random() * 16;
    const dx = Math.cos(angle) * dist;
    const dy = Math.sin(angle) * dist;
    removeWhenDone(spark.animate(
        [
          { transform: "translate(-50%,-50%) scale(0.3)", opacity: 0 },
          { transform: `translate(calc(-50% + ${dx * 0.6}px),calc(-50% + ${dy * 0.6}px)) scale(1)`, opacity: 1, offset: 0.4 },
          { transform: `translate(calc(-50% + ${dx}px),calc(-50% + ${dy}px)) scale(0.6)`, opacity: 0 },
        ],
        { duration: 650, delay: 60 + i * 40, easing: "ease-out", fill: "backwards" }
      ), spark);
  });
}
