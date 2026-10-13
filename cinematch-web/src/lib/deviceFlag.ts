"use client";

import { useSyncExternalStore } from "react";

/**
 * A per-device on/off display setting kept in localStorage ("1" / "0";
 * missing = the default), live across components and tabs. Display choices
 * only — nothing here is sent anywhere.
 */
export function createDeviceFlag(key: string, defaultOn: boolean) {
  const event = `cinematch:flag:${key}`;

  const read = (): boolean => {
    try {
      const v = localStorage.getItem(key);
      return v === null ? defaultOn : v === "1";
    } catch {
      return defaultOn;
    }
  };

  const set = (on: boolean) => {
    try {
      localStorage.setItem(key, on ? "1" : "0");
    } catch { /* private mode: lasts for this page only */ }
    try {
      window.dispatchEvent(new Event(event));
    } catch { /* SSR */ }
  };

  const subscribe = (cb: () => void) => {
    const onStorage = (e: StorageEvent) => {
      if (e.key === key) cb();
    };
    window.addEventListener(event, cb);
    window.addEventListener("storage", onStorage);
    return () => {
      window.removeEventListener(event, cb);
      window.removeEventListener("storage", onStorage);
    };
  };

  const useFlag = (): boolean => useSyncExternalStore(subscribe, read, () => defaultOn);

  return { read, set, useFlag };
}

/** "Watch now" under the trailer button on movie/show pages (on by default). */
export const watchNowButton = createDeviceFlag("cm_watch_now_button", true);
