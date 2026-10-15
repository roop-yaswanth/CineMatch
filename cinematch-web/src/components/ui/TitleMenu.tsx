"use client";

import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState, type KeyboardEvent } from "react";
import { createPortal } from "react-dom";
import { AnimatePresence, motion, useReducedMotion } from "framer-motion";
import { spring } from "@/lib/motion";
import { useMounted } from "@/lib/useMounted";

export interface TitleMenuOption<T extends string> {
  id: T;
  label: string;
  description?: string;
}

interface Props<T extends string> {
  /** Small caps context line above the title, e.g. "Explore". */
  eyebrow: string;
  options: ReadonlyArray<TitleMenuOption<T>>;
  value: T;
  onChange: (id: T) => void;
}

const MENU_WIDTH = 280;

/**
 * Page title that doubles as a view switcher (mobile pattern used by Apple
 * Music / App Store): "EXPLORE / Trending ⌄" opens a frosted menu of the
 * page's views. Rendered in a portal because page titles clip overflow.
 * Keyboard: Enter/Space/↓ opens, ↑/↓/Home/End move, Esc closes and returns
 * focus to the title.
 */
export default function TitleMenu<T extends string>({ eyebrow, options, value, onChange }: Props<T>) {
  const [open, setOpen] = useState(false);
  const [pos, setPos] = useState<{ top: number; left: number } | null>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const itemRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const menuId = useId();
  const reduceMotion = useReducedMotion();
  const mounted = useMounted();
  const current = options.find((o) => o.id === value) ?? options[0];

  const place = useCallback(() => {
    const r = triggerRef.current?.getBoundingClientRect();
    if (!r) return;
    const left = Math.min(
      Math.max(12, r.left + r.width / 2 - MENU_WIDTH / 2),
      window.innerWidth - MENU_WIDTH - 12
    );
    setPos({ top: r.bottom + 8, left });
  }, []);

  useLayoutEffect(() => {
    if (!open) return;
    place();
  }, [open, place]);

  // Close on outside press, resize or scroll; focus the selected item.
  useEffect(() => {
    if (!open) return;
    const onDown = (e: PointerEvent) => {
      const t = e.target as Node;
      if (triggerRef.current?.contains(t)) return;
      if (itemRefs.current.some((el) => el?.contains(t))) return;
      setOpen(false);
    };
    const close = () => setOpen(false);
    document.addEventListener("pointerdown", onDown);
    window.addEventListener("resize", close);
    window.addEventListener("scroll", close, { passive: true });
    const idx = Math.max(0, options.findIndex((o) => o.id === value));
    const t = setTimeout(() => itemRefs.current[idx]?.focus({ preventScroll: true }), 0);
    return () => {
      clearTimeout(t);
      document.removeEventListener("pointerdown", onDown);
      window.removeEventListener("resize", close);
      window.removeEventListener("scroll", close);
    };
  }, [open, options, value]);

  const closeAndFocusTrigger = () => {
    setOpen(false);
    triggerRef.current?.focus();
  };

  const onTriggerKey = (e: KeyboardEvent<HTMLButtonElement>) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setOpen(true);
    }
  };

  const onItemKey = (e: KeyboardEvent<HTMLButtonElement>, i: number) => {
    let next = -1;
    if (e.key === "ArrowDown") next = (i + 1) % options.length;
    else if (e.key === "ArrowUp") next = (i - 1 + options.length) % options.length;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = options.length - 1;
    else if (e.key === "Escape" || e.key === "Tab") {
      if (e.key === "Escape") e.preventDefault();
      closeAndFocusTrigger();
      return;
    }
    if (next < 0) return;
    e.preventDefault();
    itemRefs.current[next]?.focus({ preventScroll: true });
  };

  const choose = (id: T) => {
    onChange(id);
    closeAndFocusTrigger();
  };

  return (
    <>
      <button
        ref={triggerRef}
        type="button"
        className="title-menu-trigger"
        aria-haspopup="menu"
        aria-expanded={open}
        aria-controls={open ? menuId : undefined}
        onClick={() => setOpen((o) => !o)}
        onKeyDown={onTriggerKey}
        data-press="off"
      >
        <span className="title-menu-eyebrow">{eyebrow}</span>
        <span className="title-menu-current">
          {current?.label}
          <svg
            className={`title-menu-chevron${open ? " is-open" : ""}`}
            width="14"
            height="14"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2.6"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <polyline points="6 9 12 15 18 9" />
          </svg>
        </span>
      </button>

      {mounted &&
        createPortal(
          <AnimatePresence>
            {open && pos && (
              <motion.div
                id={menuId}
                role="menu"
                aria-label={`${eyebrow} views`}
                className="title-menu-panel"
                style={{ top: pos.top, left: pos.left, width: MENU_WIDTH }}
                initial={reduceMotion ? { opacity: 0 } : { opacity: 0, y: -6, scale: 0.96 }}
                animate={{ opacity: 1, y: 0, scale: 1 }}
                exit={reduceMotion ? { opacity: 0 } : { opacity: 0, y: -4, scale: 0.98 }}
                transition={reduceMotion ? { duration: 0 } : { ...spring.snappy, opacity: { duration: 0.16, ease: "easeOut" } }}
              >
                {options.map((o, i) => {
                  const selected = o.id === value;
                  return (
                    <button
                      key={o.id}
                      ref={(el) => { itemRefs.current[i] = el; }}
                      type="button"
                      role="menuitemradio"
                      aria-checked={selected}
                      tabIndex={-1}
                      data-press="off"
                      className={`title-menu-item${selected ? " is-selected" : ""}`}
                      onClick={() => choose(o.id)}
                      onKeyDown={(e) => onItemKey(e, i)}
                    >
                      <span className="title-menu-item-text">
                        <span className="title-menu-item-label">{o.label}</span>
                        {o.description && <span className="title-menu-item-desc">{o.description}</span>}
                      </span>
                      {selected && (
                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                          <polyline points="20 6 9 17 4 12" />
                        </svg>
                      )}
                    </button>
                  );
                })}
              </motion.div>
            )}
          </AnimatePresence>,
          document.body
        )}
    </>
  );
}
