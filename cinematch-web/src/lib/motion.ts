/**
 * Shared spring motion: one set of springs for framer-motion and the same
 * curves as CSS `linear()` easings for Web Animations, so a framer sheet, a
 * WAAPI slide and a CSS hover (globals.css `--ease-spring*`) all move alike.
 *
 * - snappy: buttons, popovers, small moves (~2.8% overshoot, ~0.4s).
 * - smooth: sheets, panels, anything that pushes content (~0.4%, ~0.5s).
 * - bouncy: playful feedback on a tap (~17%, ~0.55s). Use on small things.
 *
 * The linear() strings sample a damped spring (mass 1) over its settle time;
 * regenerate them together with globals.css if a spring changes.
 */

export const spring = {
  snappy: { type: "spring", stiffness: 400, damping: 30, mass: 1 },
  smooth: { type: "spring", stiffness: 300, damping: 30, mass: 1 },
  bouncy: { type: "spring", stiffness: 500, damping: 22, mass: 1 },
} as const;

const LINEAR = {
  snappy: {
    ms: 400,
    easing:
      "linear(0, 0.018, 0.065, 0.1319, 0.2113, 0.2972, 0.3849, 0.4711, 0.5531, 0.6292, 0.6983, 0.7599, 0.8138, 0.8602, 0.8993, 0.9318, 0.9582, 0.9792, 0.9955, 1.0078, 1.0166, 1.0225, 1.0262, 1.028, 1.0284, 1.0277, 1.0262, 1.0242, 1.0219, 1.0195, 1.017, 1.0146, 1.0123, 1.0101, 1.0082, 1.0065, 1.005, 1.0037, 1.0027, 1.0018, 1)",
    fallback: "cubic-bezier(0.34, 1.3, 0.64, 1)",
  },
  smooth: {
    ms: 500,
    easing:
      "linear(0, 0.0211, 0.0743, 0.1475, 0.2314, 0.3193, 0.4065, 0.4897, 0.5669, 0.637, 0.6993, 0.7539, 0.8011, 0.8413, 0.8751, 0.9031, 0.9262, 0.945, 0.96, 0.9718, 0.9811, 0.9881, 0.9935, 0.9974, 1.0001, 1.002, 1.0032, 1.0039, 1.0043, 1.0043, 1.0042, 1.0039, 1.0036, 1.0032, 1.0028, 1.0025, 1.0021, 1.0018, 1.0015, 1.0012, 1)",
    fallback: "cubic-bezier(0.22, 1, 0.36, 1)",
  },
} as const;

let linearSupported: boolean | null = null;

/** Web Animations timing for a spring: `el.animate(frames, springTiming("smooth"))`.
 *  Browsers without linear() easing get a close cubic-bezier instead (WAAPI
 *  throws on an easing it can't parse). */
export function springTiming(name: keyof typeof LINEAR): KeyframeAnimationOptions {
  if (linearSupported === null) {
    linearSupported = typeof CSS !== "undefined" && CSS.supports("transition-timing-function", "linear(0, 1)");
  }
  const s = LINEAR[name];
  return { duration: s.ms, easing: linearSupported ? s.easing : s.fallback };
}

/** True when the user asked the OS for less motion. False on the server. */
export function prefersReducedMotion(): boolean {
  return typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches === true;
}
