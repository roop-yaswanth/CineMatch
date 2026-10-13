"use client";

import { useSyncExternalStore } from "react";

/**
 * Lets a foreground trailer (the detail modal's fullscreen player) ask the
 * dashboard hero to release its own YouTube players while it runs.
 *
 * Phones keep up to two hero players alive (showing + next), each laid out
 * for 1080p. A third full-size player on top competes with them for the
 * device's video decoders, memory and bandwidth, so seeking in the trailer
 * you actually watch stalls. Holders are counted so overlapping overlays
 * can't release each other's hold.
 */
let holds = 0;
const listeners = new Set<() => void>();

function emit() {
  listeners.forEach((l) => l());
}

/** Call from an effect; returns the release function (use as its cleanup). */
export function holdHeroTrailers(): () => void {
  let released = false;
  holds += 1;
  emit();
  return () => {
    if (released) return;
    released = true;
    holds -= 1;
    emit();
  };
}

function subscribe(onChange: () => void) {
  listeners.add(onChange);
  return () => {
    listeners.delete(onChange);
  };
}

/** True while any foreground trailer wants the hero players released. */
export function useHeroTrailersHeld(): boolean {
  return useSyncExternalStore(subscribe, () => holds > 0, () => false);
}
