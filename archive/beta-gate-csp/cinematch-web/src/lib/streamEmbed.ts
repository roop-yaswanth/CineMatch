// ARCHIVED from the deleted beta branch (2026-10-18). Not used by the app.
// CSP privacy: the private embed origin, read from a server-only env var.
// Every line below is commented out on purpose; see archive/beta-gate-csp/README.md
// for how to bring it back.
//
// /**
//  * Origin of the external stream embed used by the stream player, from the
//  * server-only STREAM_EMBED_ORIGIN (e.g. "https://player.example.com").
//  *
//  * It is deliberately not in the code: the source and the JavaScript sent to
//  * browsers never name it. Only signed-in testers past the passcode gate get
//  * it, through their page's CSP / Permissions-Policy (src/proxy.ts) and
//  * /api/stream-config. Anyone else sees policies that don't mention it.
//  * Null when unset or not a plain https origin.
//  */
// export function streamEmbedOrigin(): string | null {
//   const raw = (process.env.STREAM_EMBED_ORIGIN ?? "").trim().replace(/\/+$/, "");
//   return /^https:\/\/[a-z0-9.-]+(:\d+)?$/i.test(raw) ? raw : null;
// }
//
// /** The origin plus its subdomains, as CSP / Permissions-Policy sources. */
// export function streamEmbedSources(origin: string): string[] {
//   return [origin, origin.replace(/^https:\/\//, "https://*.")];
// }
