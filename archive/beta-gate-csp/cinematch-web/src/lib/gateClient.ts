// ARCHIVED from the deleted beta branch (2026-10-18). Not used by the app.
// Passcode gate: client helpers (marked 401 detection, redirect to /gate).
// Every line below is commented out on purpose; see archive/beta-gate-csp/README.md
// for how to bring it back.
//
// /**
//  * Client side of the site passcode gate (src/lib/siteGate.ts, src/proxy.ts).
//  *
//  * Without a pass, API calls get a 401 marked with GATE_HEADER. That is NOT a
//  * dead sign-in session: treating it as one signed people out and bounced
//  * /login → /gate → /login in a loop. API helpers check `isGateResponse`
//  * first and send the browser to the passcode page instead.
//  */
//
// export const GATE_HEADER = "x-cinematch-gate";
//
// export function isGateResponse(res: Response): boolean {
//   return res.status === 401 && res.headers.get(GATE_HEADER) === "required";
// }
//
// /** Deliberately free of "401"/"unauthorized"/"session" wording, so the
//  *  session-expiry checks never mistake it for a signed-out session. */
// export class GateRequiredError extends Error {
//   readonly isGateRequired = true;
//   constructor() {
//     super("Site passcode required");
//     this.name = "GateRequiredError";
//   }
// }
//
// export function onGatePage(): boolean {
//   return typeof window !== "undefined" && window.location.pathname === "/gate";
// }
//
// /** Go to the passcode page, coming back here afterwards. No-op on it. */
// export function goToGate(): void {
//   if (typeof window === "undefined" || onGatePage()) return;
//   const here = `${window.location.pathname}${window.location.search}`;
//   window.location.replace(`/gate?next=${encodeURIComponent(here)}`);
// }
