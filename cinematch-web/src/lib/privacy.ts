"use client";

import { useSyncExternalStore } from "react";

/**
 * Client-side privacy state. Everything here is per-device and strictly
 * necessary (it records a choice the person made), so storing it needs no
 * consent of its own under the ePrivacy Directive.
 *
 * - Age screen: CineMatch is 18+. The login screen asks for a birth year
 *   (neutral: no default, no hint of the cutoff) and keeps only the outcome.
 *   A failed screen is remembered so the year can't simply be re-picked
 *   (FTC guidance on neutral age screens).
 * - Trailer autoplay: hover/auto trailer glimpses load YouTube (Google),
 *   which writes to device storage, so they wait for an explicit "Allow".
 *   Pressing Preview is itself an explicit request and needs no prior opt-in.
 */

export const MIN_AGE = 18;

const AGE_KEY = "cm_age_screen";
const TRAILER_KEY = "cm_trailer_consent";
const TRAILER_EVENT = "cinematch:trailer_consent";
const AGE_EVENT = "cinematch:age_screen";

export type AgeScreen = "adult" | "minor" | null;
export type TrailerConsent = "granted" | "denied" | null;

function read(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function write(key: string, value: string | null) {
  try {
    if (value === null) localStorage.removeItem(key);
    else localStorage.setItem(key, value);
  } catch { /* private mode: the choice lasts for this page only */ }
}

export function readAgeScreen(): AgeScreen {
  const v = read(AGE_KEY);
  if (v === "adult") return "adult";
  // "minor:<ms>" — blocked until the date they turn 18, then asked again.
  if (v?.startsWith("minor:")) {
    const until = Number(v.slice(6));
    if (Number.isFinite(until) && Date.now() < until) return "minor";
  }
  return null;
}

/** Whole months from the birth month to the current month (day unknown). */
function monthsSince(year: number, month: number, now: Date): number {
  return (now.getFullYear() * 12 + now.getMonth() + 1) - (year * 12 + month);
}

/**
 * Whether a birth year (and, at the boundary year, month) is 18+. Returns
 * "need-month" when the year alone can't decide, so the screen only asks
 * for a month from people who turn 18 around now.
 */
export function checkAge(year: number, month: number | null, now = new Date()): "adult" | "minor" | "need-month" {
  const years = now.getFullYear() - year;
  if (years > MIN_AGE) return "adult";
  if (years < MIN_AGE) return "minor";
  if (month == null) return "need-month";
  return monthsSince(year, month, now) >= MIN_AGE * 12 ? "adult" : "minor";
}

export function recordAgeScreen(result: "adult" | "minor", year: number, month: number | null) {
  try {
    queueMicrotask(() => window.dispatchEvent(new Event(AGE_EVENT)));
  } catch { /* SSR */ }
  if (result === "adult") {
    write(AGE_KEY, "adult");
    return;
  }
  // The earliest month they could pass: their 18th-birthday month, or
  // January of that year when only the year is known (asked again then).
  const until = new Date(year + MIN_AGE, month ? month - 1 : 0, 1).getTime();
  write(AGE_KEY, `minor:${until}`);
}

function subscribeAge(cb: () => void) {
  window.addEventListener(AGE_EVENT, cb);
  return () => window.removeEventListener(AGE_EVENT, cb);
}

/** This device's age-screen outcome; `null` on the server and until answered. */
export function useAgeScreen(): AgeScreen {
  return useSyncExternalStore(subscribeAge, readAgeScreen, () => null);
}

export function readTrailerConsent(): TrailerConsent {
  const v = read(TRAILER_KEY);
  return v === "granted" || v === "denied" ? v : null;
}

export function setTrailerConsent(value: TrailerConsent) {
  write(TRAILER_KEY, value);
  try {
    window.dispatchEvent(new Event(TRAILER_EVENT));
  } catch { /* SSR */ }
}

function subscribeTrailer(cb: () => void) {
  const onStorage = (e: StorageEvent) => {
    if (e.key === TRAILER_KEY) cb();
  };
  window.addEventListener(TRAILER_EVENT, cb);
  window.addEventListener("storage", onStorage);
  return () => {
    window.removeEventListener(TRAILER_EVENT, cb);
    window.removeEventListener("storage", onStorage);
  };
}

/** Live trailer-autoplay choice; `null` on the server and until decided. */
export function useTrailerConsent(): TrailerConsent {
  return useSyncExternalStore(subscribeTrailer, readTrailerConsent, () => null);
}

/** After account deletion: forget everything this device stored for the app. */
export function wipeLocalAppData() {
  try {
    localStorage.clear();
  } catch { /* ignore */ }
  try {
    sessionStorage.clear();
  } catch { /* ignore */ }
  try {
    if ("caches" in window) {
      void caches.keys().then((keys) => Promise.all(keys.map((k) => caches.delete(k))));
    }
  } catch { /* ignore */ }
}
