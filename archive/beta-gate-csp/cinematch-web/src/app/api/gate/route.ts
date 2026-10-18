// ARCHIVED from the deleted beta branch (2026-10-18). Not used by the app.
// Passcode gate: POST /api/gate checks the passcode and sets the pass cookie.
// Every line below is commented out on purpose; see archive/beta-gate-csp/README.md
// for how to bring it back.
//
// import { NextRequest, NextResponse } from "next/server";
// import { clientIp, createRateLimiter } from "@/lib/rate-limit";
// import { GATE_COOKIE, GATE_MAX_AGE_S, gateEnabled, issueGatePass, passcodeMatches } from "@/lib/siteGate";
//
// // Brute-force brake: 8 tries, then one more every ~37s (8 per 5 minutes).
// const limiter = createRateLimiter(8, 8 / 300);
//
// /** POST { passcode } → sets the site-gate pass cookie when it matches. */
// export async function POST(req: NextRequest) {
//   if (!gateEnabled()) return NextResponse.json({ ok: true });
//
//   const rl = limiter.check(clientIp(req));
//   if (!rl.allowed) {
//     return NextResponse.json(
//       { ok: false, error: "too_many_attempts", retryAfter: rl.retryAfterSeconds },
//       { status: 429, headers: { "Retry-After": String(rl.retryAfterSeconds) } }
//     );
//   }
//
//   let input = "";
//   try {
//     const body = (await req.json()) as { passcode?: unknown };
//     if (typeof body.passcode === "string") input = body.passcode.slice(0, 200);
//   } catch {
//     /* malformed body: treated as a wrong passcode */
//   }
//
//   if (!(await passcodeMatches(input))) {
//     return NextResponse.json({ ok: false, error: "wrong_passcode" }, { status: 401 });
//   }
//
//   const res = NextResponse.json({ ok: true });
//   res.cookies.set(GATE_COOKIE, await issueGatePass(), {
//     httpOnly: true,
//     secure: process.env.NODE_ENV === "production",
//     // Sent only to this host (no Domain attribute) and never readable by JS.
//     sameSite: "lax",
//     path: "/",
//     maxAge: GATE_MAX_AGE_S,
//   });
//   res.headers.set("Cache-Control", "no-store");
//   return res;
// }
