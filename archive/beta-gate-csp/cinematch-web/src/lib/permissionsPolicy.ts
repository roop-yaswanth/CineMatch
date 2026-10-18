// ARCHIVED from the deleted beta branch (2026-10-18). Not used by the app.
// CSP privacy: per-request Permissions-Policy (replaces the static header in next.config.ts).
// Every line below is commented out on purpose; see archive/beta-gate-csp/README.md
// for how to bring it back.
//
// import { streamEmbedSources } from "@/lib/streamEmbed";
//
// /**
//  * Permissions-Policy, built per request in src/proxy.ts (next to the CSP) so
//  * the stream embed's origin is delegated media features only on pages served
//  * to signed-in testers; everyone else gets a policy that never names it.
//  */
// export function buildPermissionsPolicy(streamOrigin: string | null): string {
//   const media = ['"https://www.youtube-nocookie.com"', '"https://www.youtube.com"'];
//   if (streamOrigin) media.push(...streamEmbedSources(streamOrigin).map((s) => `"${s}"`));
//   const delegated = `(self ${media.join(" ")})`;
//   return [
//     "accelerometer=()",
//     "ambient-light-sensor=()",
//     `autoplay=${delegated}`,
//     "battery=()",
//     "browsing-topics=()",
//     "camera=()",
//     "compute-pressure=()",
//     "display-capture=()",
//     "document-domain=()",
//     `encrypted-media=${delegated}`,
//     `fullscreen=${delegated}`,
//     "geolocation=()",
//     "gyroscope=()",
//     "magnetometer=()",
//     "microphone=()",
//     "midi=()",
//     "payment=()",
//     `picture-in-picture=${delegated}`,
//     "publickey-credentials-get=()",
//     "screen-wake-lock=()",
//     "sync-xhr=()",
//     "usb=()",
//     "xr-spatial-tracking=()",
//   ].join(", ");
// }
