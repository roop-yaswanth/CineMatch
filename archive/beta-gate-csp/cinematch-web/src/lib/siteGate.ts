// ARCHIVED from the deleted beta branch (2026-10-18). Not used by the app.
// Passcode gate: signs and checks the cm_gate pass cookie.
// Every line below is commented out on purpose; see archive/beta-gate-csp/README.md
// for how to bring it back.
//
// /**
//  * Site-wide passcode gate: nothing (pages or API) is reachable until the
//  * visitor enters the shared passcode from `SITE_PASSCODE`. Enforced in
//  * src/proxy.ts; the passcode is checked in /api/gate.
//  *
//  * - The pass cookie is `v1.<expiry>.<HMAC-SHA256(passcode, v1.<expiry>)>`:
//  *   it can't be forged or extended without the passcode, it expires on its
//  *   own (a copied cookie dies with it), and changing SITE_PASSCODE voids
//  *   every pass at once.
//  * - Fails CLOSED: in production with no SITE_PASSCODE the site stays locked
//  *   (nobody can enter) unless SITE_GATE=off is set explicitly. A forgotten
//  *   env var never quietly makes the site public. Development without a
//  *   passcode is open.
//  *
//  * Web Crypto only, so this runs in both the proxy and route handlers.
//  */
//
// export const GATE_COOKIE = "cm_gate";
// /** How long one correct entry lasts on a device. */
// export const GATE_MAX_AGE_S = 30 * 24 * 60 * 60;
//
// const VERSION = "v1";
//
// function passcode(): string {
//   return (process.env.SITE_PASSCODE ?? "").trim();
// }
//
// /** "on": passcode required. "off": explicitly disabled, or dev without one.
//  *  "locked": production without a passcode — nobody gets in. */
// export function gateMode(): "on" | "off" | "locked" {
//   if (passcode()) return "on";
//   if ((process.env.SITE_GATE ?? "").trim().toLowerCase() === "off") return "off";
//   return process.env.NODE_ENV === "production" ? "locked" : "off";
// }
//
// /** True when the passcode check applies (on or locked). */
// export function gateEnabled(): boolean {
//   return gateMode() !== "off";
// }
//
// const keyCache = new Map<string, Promise<CryptoKey>>();
// function hmacKey(secret: string): Promise<CryptoKey> {
//   let k = keyCache.get(secret);
//   if (!k) {
//     k = crypto.subtle.importKey("raw", new TextEncoder().encode(secret), { name: "HMAC", hash: "SHA-256" }, false, ["sign"]);
//     keyCache.clear(); // only the current passcode's key is ever needed
//     keyCache.set(secret, k);
//   }
//   return k;
// }
//
// async function hmacHex(secret: string, message: string): Promise<string> {
//   const sig = await crypto.subtle.sign("HMAC", await hmacKey(secret), new TextEncoder().encode(message));
//   return Array.from(new Uint8Array(sig), (b) => b.toString(16).padStart(2, "0")).join("");
// }
//
// /** Compare equal-length strings without an early exit (no timing leak). */
// function sameString(a: string, b: string): boolean {
//   if (a.length !== b.length) return false;
//   let diff = 0;
//   for (let i = 0; i < a.length; i++) diff |= a.charCodeAt(i) ^ b.charCodeAt(i);
//   return diff === 0;
// }
//
// /** A fresh pass, valid for GATE_MAX_AGE_S. */
// export async function issueGatePass(): Promise<string> {
//   const exp = Math.floor(Date.now() / 1000) + GATE_MAX_AGE_S;
//   return `${VERSION}.${exp}.${await hmacHex(passcode(), `${VERSION}.${exp}`)}`;
// }
//
// /** True when the gate is off, or the cookie is an unexpired, untampered pass. */
// export async function hasGatePass(cookieValue: string | undefined): Promise<boolean> {
//   const mode = gateMode();
//   if (mode === "off") return true;
//   if (mode === "locked" || !cookieValue) return false;
//   const m = /^v1\.(\d{10})\.([0-9a-f]{64})$/.exec(cookieValue);
//   if (!m) return false;
//   const exp = Number(m[1]);
//   const now = Math.floor(Date.now() / 1000);
//   if (exp <= now || exp > now + GATE_MAX_AGE_S + 60) return false;
//   return sameString(m[2], await hmacHex(passcode(), `${VERSION}.${exp}`));
// }
//
// /** Constant-time check of an entered passcode (both sides hashed first,
//  *  so their lengths never leak either). Always false when locked. */
// export async function passcodeMatches(input: string): Promise<boolean> {
//   const secret = passcode();
//   if (!secret) return false;
//   const label = `${VERSION}.check`;
//   const [a, b] = await Promise.all([hmacHex(label, input.trim()), hmacHex(label, secret)]);
//   return sameString(a, b);
// }
//
// /**
//  * Where to go after the gate: same-origin paths only. Parsed with the URL
//  * parser (not string checks), so tricks like "/\t/evil.com" — browsers drop
//  * the tab and read "//evil.com" — resolve to another origin and are refused.
//  */
// export function safeNextPath(raw: string | null | undefined): string {
//   if (!raw) return "/";
//   const base = "https://cinematch.invalid";
//   try {
//     const u = new URL(raw, base);
//     if (u.origin !== base) return "/";
//     const path = `${u.pathname}${u.search}${u.hash}`;
//     return path.startsWith("/gate") || path.startsWith("/api/") ? "/" : path;
//   } catch {
//     return "/";
//   }
// }
