# Archived: site passcode gate + CSP privacy (from the beta branch)

The `beta` branch was deleted on 2026-10-18. These two pieces were kept so
they can be brought back. **None of this is used by the app.** It sits outside
`cinematch-web/`, so it is never built, linted or deployed, and every line of
code below is commented out. The rest of beta (the stream player, Watch now,
anime playback) was dropped on purpose; it only lives in git history.

## What is here

| File (path inside `cinematch-web/`) | Piece | Purpose |
| --- | --- | --- |
| `src/lib/siteGate.ts` | Gate | Signs and checks the `cm_gate` pass cookie (HMAC of the passcode, 30 days). |
| `src/lib/gateClient.ts` | Gate | Spots the gate's marked 401 and sends the browser to `/gate`. |
| `src/app/api/gate/route.ts` | Gate | `POST /api/gate`: checks the passcode, sets the pass. |
| `src/app/gate/page.tsx`, `GateForm.tsx` | Gate | The passcode page. |
| `src/proxy.ts` | Gate + CSP | Beta's whole proxy: the passcode check runs before everything else; the CSP and Permissions-Policy are built per request. |
| `src/lib/csp.ts` | CSP | Beta's whole csp.ts: `frame-src` names a private embed origin only for signed-in testers past the gate. |
| `src/lib/permissionsPolicy.ts` | CSP | Per-request Permissions-Policy (replaces the static header in `next.config.ts`). |
| `src/lib/streamEmbed.ts` | CSP | Reads that private origin from the server-only `STREAM_EMBED_ORIGIN`. |

## Bringing it back

1. Copy each file to the same path under `cinematch-web/` and remove the
   leading `// ` from every line (and the 5-line archive header).
   `proxy.ts` and `csp.ts` are whole files from beta: merge them into the
   current versions rather than overwriting, since main has moved on.
2. Apply the small edits to shared files below (`HttpClient.ts`,
   `SessionContext.tsx`, `next.config.ts`, the privacy page).
3. Add the gate styles below to `src/app/globals.css`.
4. Environment (Vercel):
   - `SITE_PASSCODE`: the shared passcode. **The gate fails closed:** in
     production without `SITE_PASSCODE` the whole site is locked, unless
     `SITE_GATE=off` is set.
   - `STREAM_EMBED_ORIGIN`: only if an embed origin should be allowed again.
5. Bump `CACHE_VERSION` in `public/sw.js` and keep `/privacy` in step (the
   `cm_gate` cookie line below).

## Edits to shared files (diff against main as of 2026-10-18)

```diff
diff --git a/cinematch-web/next.config.ts b/cinematch-web/next.config.ts
index 0cb3e97..f3280fb 100644
--- a/cinematch-web/next.config.ts
+++ b/cinematch-web/next.config.ts
@@ -58,34 +58,9 @@ const nextConfig: NextConfig = {
             key: "Strict-Transport-Security",
             value: "max-age=31536000; includeSubDomains; preload",
           },
-          {
-            key: "Permissions-Policy",
-            value: [
-              "accelerometer=()",
-              "ambient-light-sensor=()",
-              "autoplay=(self \"https://www.youtube-nocookie.com\" \"https://www.youtube.com\")",
-              "battery=()",
-              "browsing-topics=()",
-              "camera=()",
-              "compute-pressure=()",
-              "display-capture=()",
-              "document-domain=()",
-              "encrypted-media=(self \"https://www.youtube-nocookie.com\" \"https://www.youtube.com\")",
-              "fullscreen=(self \"https://www.youtube-nocookie.com\" \"https://www.youtube.com\")",
-              "geolocation=()",
-              "gyroscope=()",
-              "magnetometer=()",
-              "microphone=()",
-              "midi=()",
-              "payment=()",
-              "picture-in-picture=(self \"https://www.youtube-nocookie.com\" \"https://www.youtube.com\")",
-              "publickey-credentials-get=()",
-              "screen-wake-lock=()",
-              "sync-xhr=()",
-              "usb=()",
-              "xr-spatial-tracking=()",
-            ].join(", "),
-          },
+          // Permissions-Policy is set per request in src/proxy.ts
+          // (lib/permissionsPolicy): the stream embed's origin appears only
+          // on pages served to signed-in testers.
           { key: "X-DNS-Prefetch-Control", value: "on" },
           // unsafe-none required by Google Identity Services (GSI) so postMessage
           // calls between Google Sign-In popups/iframes and the page are not blocked by COOP.
diff --git a/cinematch-web/src/app/privacy/page.tsx b/cinematch-web/src/app/privacy/page.tsx
index 2a25146..ce7b6a4 100644
--- a/cinematch-web/src/app/privacy/page.tsx
+++ b/cinematch-web/src/app/privacy/page.tsx
@@ -105,6 +105,10 @@ export default function PrivacyPage() {
 
       <h2>Cookies and device storage</h2>
       <ul>
+        <li>
+          <code>cm_gate</code>: an httpOnly pass showing this device entered the site
+          passcode (30 days). It holds no personal data.
+        </li>
         <li>
           <code>auth_token</code>: an httpOnly, Secure sign-in credential (7 days).
         </li>
diff --git a/cinematch-web/src/context/SessionContext.tsx b/cinematch-web/src/context/SessionContext.tsx
index 2dacd46..14f270e 100644
--- a/cinematch-web/src/context/SessionContext.tsx
+++ b/cinematch-web/src/context/SessionContext.tsx
@@ -1,5 +1,6 @@
 "use client";
 
+import { GateRequiredError, onGatePage } from "@/lib/gateClient";
 import { createContext, useContext, useEffect, useState, ReactNode, useCallback } from "react";
 import { AnimatePresence } from "framer-motion";
 import { refreshSession, refreshSessionFromCookie, signOut } from "@/domain/services/authService";
@@ -197,6 +198,7 @@ export function SessionProvider({ children }: { children: ReactNode }) {
   // Listen for global session expiration dispatched by API client (e.g. 404 Session not found)
   useEffect(() => {
     const handleExpired = () => {
+      if (onGatePage()) return;
       logout();
     };
     window.addEventListener("cinematch:session_expired", handleExpired);
@@ -206,6 +208,12 @@ export function SessionProvider({ children }: { children: ReactNode }) {
   }, [logout]);
 
   const restoreSession = useCallback(async () => {
+    // On the passcode page the API is closed (it answers 401 by design):
+    // leave the saved sign-in alone and restore it after the gate.
+    if (onGatePage()) {
+      setIsLoading(false);
+      return;
+    }
     if (inactivityExpired()) {
       clearStoredSession();
       setSession(null);
@@ -252,6 +260,9 @@ export function SessionProvider({ children }: { children: ReactNode }) {
           console.warn("[SessionProvider] Refresh returned an invalid session; keeping cached copy.");
         }
       } catch (err) {
+        // Passcode gate, not a dead session: the API helper is already
+        // heading to /gate. Keep the cached sign-in.
+        if (err instanceof GateRequiredError) return;
         const msg = err instanceof Error ? err.message : "";
         if (
           (err && typeof err === "object" && "isServerSleeping" in err) ||
diff --git a/cinematch-web/src/infrastructure/http/HttpClient.ts b/cinematch-web/src/infrastructure/http/HttpClient.ts
index 6d7ad4d..618b56b 100644
--- a/cinematch-web/src/infrastructure/http/HttpClient.ts
+++ b/cinematch-web/src/infrastructure/http/HttpClient.ts
@@ -6,6 +6,8 @@
  * Explicit inputs/outputs: request<T>(path, options) => Promise<T>, no hidden globals.
  */
 
+import { GateRequiredError, goToGate, isGateResponse } from "@/lib/gateClient";
+
 const REQUEST_TIMEOUT_MS = 6_000;
 
 export class ServerSleepingError extends Error {
@@ -55,6 +57,10 @@ export async function httpRequest<T>(path: string, options: RequestOptions = {})
     });
     clearTimeout(timeoutId);
     if (res.status === 500 || res.status === 502 || res.status === 503 || res.status === 504) throw new ServerSleepingError();
+    if (isGateResponse(res)) {
+      goToGate();
+      throw new GateRequiredError();
+    }
     if (!res.ok) {
       const text = await res.text();
       if (text.includes("SERVER_SLEEPING") || text.includes("Upstream unavailable")) throw new ServerSleepingError();
@@ -70,7 +76,7 @@ export async function httpRequest<T>(path: string, options: RequestOptions = {})
     return res.json() as Promise<T>;
   } catch (err) {
     clearTimeout(timeoutId);
-    if (err instanceof ServerSleepingError || isSessionExpiredError(err)) throw err;
+    if (err instanceof GateRequiredError || err instanceof ServerSleepingError || isSessionExpiredError(err)) throw err;
     if (err instanceof DOMException && err.name === "AbortError") throw new ServerSleepingError("Server response time exceeded timeout.");
     throw err;
   }
```

## Gate styles (`globals.css`)

```css
/* ── Site passcode gate (/gate) ───────────────────────────── */
.gate-page {
  min-height: 100dvh;
  display: grid;
  place-items: center;
  padding: 24px 16px;
  background:
    radial-gradient(900px 480px at 50% -10%, rgba(255, 64, 84, 0.12), transparent 60%),
    var(--color-bg, #07070c);
}

.gate-card {
  width: min(100%, 360px);
  display: flex;
  flex-direction: column;
  gap: 14px;
  padding: 32px 26px 28px;
  border-radius: 24px;
  border: 1px solid rgba(255, 255, 255, 0.1);
  background: linear-gradient(180deg, rgba(30, 32, 42, 0.7) 0%, rgba(14, 15, 21, 0.85) 100%);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08), 0 24px 60px rgba(0, 0, 0, 0.55);
}

.gate-brand {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 8px;
  margin-bottom: 6px;
  font-size: 20px;
  font-weight: 700;
  letter-spacing: -0.01em;
  color: #fff;
}

.gate-title {
  font-size: 14px;
  font-weight: 600;
  color: rgba(255, 255, 255, 0.75);
  text-align: center;
}

.gate-input {
  height: 48px;
  padding: 0 16px;
  border-radius: 14px;
  border: 1px solid rgba(255, 255, 255, 0.16);
  background: rgba(255, 255, 255, 0.06);
  color: #fff;
  /* 16px: iOS doesn't zoom the page on focus. */
  font-size: 16px;
  text-align: center;
  letter-spacing: 0.08em;
}

.gate-input:focus-visible {
  outline: none;
  border-color: rgba(255, 255, 255, 0.5);
}

.gate-input[aria-invalid="true"] {
  border-color: rgba(255, 99, 99, 0.7);
}

.gate-error {
  margin: -4px 0 0;
  font-size: 13px;
  text-align: center;
  color: #ff8a80;
}

.gate-submit {
  min-height: 48px;
  border-radius: 999px;
}

.gate-submit:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}
```
