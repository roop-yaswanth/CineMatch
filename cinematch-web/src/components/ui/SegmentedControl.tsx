"use client";

import { useEffect, useId, useRef, type KeyboardEvent } from "react";
import { motion, useReducedMotion } from "framer-motion";

interface Option<T extends string> {
  id: T;
  label: string;
}

interface Props<T extends string> {
  options: ReadonlyArray<Option<T>>;
  value: T;
  onChange: (id: T) => void;
  ariaLabel: string;
}

/** Same spring as the nav capsule indicator, so both feel like one system. */
const PILL_SPRING = { type: "spring", stiffness: 520, damping: 40, mass: 0.9 } as const;

/**
 * Glass segmented control for mutually-exclusive views (exactly one is
 * always selected). Exposed as an ARIA tablist with roving tabindex and
 * arrow-key navigation; the frosted indicator slides between segments.
 */
export default function SegmentedControl<T extends string>({ options, value, onChange, ariaLabel }: Props<T>) {
  const layoutId = useId();
  const reduceMotion = useReducedMotion();
  const refs = useRef<Array<HTMLButtonElement | null>>([]);

  // On narrow screens the control scrolls sideways: keep the selected
  // segment in view (e.g. when opened via ?tab=upcoming or arrow keys).
  const selectedIndex = options.findIndex((o) => o.id === value);
  useEffect(() => {
    const el = refs.current[selectedIndex];
    const scroller = el?.closest(".seg-scroller") as HTMLElement | null;
    if (!el || !scroller) return;
    // Position within the scroll content, independent of offsetParent.
    const left = el.getBoundingClientRect().left - scroller.getBoundingClientRect().left + scroller.scrollLeft;
    const right = left + el.offsetWidth;
    const pad = 24;
    if (left < scroller.scrollLeft + pad) {
      scroller.scrollTo({ left: Math.max(0, left - pad), behavior: reduceMotion ? "auto" : "smooth" });
    } else if (right > scroller.scrollLeft + scroller.clientWidth - pad) {
      scroller.scrollTo({ left: right - scroller.clientWidth + pad, behavior: reduceMotion ? "auto" : "smooth" });
    }
  }, [selectedIndex, reduceMotion]);

  const onKeyDown = (e: KeyboardEvent<HTMLButtonElement>, index: number) => {
    let next = -1;
    if (e.key === "ArrowRight") next = (index + 1) % options.length;
    else if (e.key === "ArrowLeft") next = (index - 1 + options.length) % options.length;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = options.length - 1;
    if (next < 0) return;
    e.preventDefault();
    onChange(options[next].id);
    refs.current[next]?.focus();
  };

  return (
    <div className="seg-capsule" role="tablist" aria-label={ariaLabel}>
      {options.map((o, i) => {
        const selected = o.id === value;
        return (
          <button
            key={o.id}
            ref={(el) => { refs.current[i] = el; }}
            type="button"
            role="tab"
            aria-selected={selected}
            tabIndex={selected ? 0 : -1}
            data-press="off"
            className={`seg-item${selected ? " is-selected" : ""}`}
            onClick={() => onChange(o.id)}
            onKeyDown={(e) => onKeyDown(e, i)}
          >
            {selected && (
              <motion.span
                layoutId={`seg-indicator-${layoutId}`}
                className="seg-indicator"
                transition={reduceMotion ? { duration: 0 } : PILL_SPRING}
                aria-hidden="true"
              />
            )}
            <span className="seg-label">{o.label}</span>
          </button>
        );
      })}
    </div>
  );
}
