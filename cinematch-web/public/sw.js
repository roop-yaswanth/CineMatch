/**
 * CineMatch Service Worker — PWA Caching Strategy
 *
 * Strategies:
 *  - TMDB Poster Images: Stale-while-revalidate (long-lived cache)
 *  - Public API Calls (CACHEABLE_API): Network-first with short-lived cache fallback.
 *    Personal endpoints (history, account export, auth, ...) are never cached.
 *  - Next.js RSC Requests (_rsc query or RSC header): Network-only (never cached)
 *  - HTML Navigation Requests: Network-first with offline shell fallback
 *  - Static Assets (_next/static/*, manifest, icons): Cache-first
 *
 * Session & Auth management is handled on the client via SessionContext.
 */

const CACHE_VERSION = "26.10.13.2";
const SHELL_CACHE = `cinematch-shell-${CACHE_VERSION}`;
const IMAGE_CACHE = `cinematch-images-${CACHE_VERSION}`;
const API_CACHE = `cinematch-api-${CACHE_VERSION}`;

// API paths whose answer is identical for every visitor, so keeping a copy for
// the offline fallback leaks nothing. Allow-list on purpose: Cache Storage is
// keyed by URL only (not by user), so anything personal (/api/history,
// /api/account/export, /api/auth, ...) must never land there, and a new
// endpoint is uncached until someone decides it is public.
const CACHEABLE_API = [
  "/api/tmdb", // also /api/tmdb-trailer and /api/tmdb-watch-providers
  "/api/search", // also /api/search/multi
  "/api/imdb/",
  "/api/movies/similar",
];

// Static shell assets — DO NOT include "/" as it is a dynamic redirect route that causes TypeError: Failed to fetch in cache.addAll
const SHELL_ASSETS = [
  "/manifest.json",
  "/icon-192.png",
  "/icon-512.png",
  "/apple-touch-icon.png",
];

// ── Install: pre-cache app shell safely ────────────────────────────────────────────
self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(SHELL_CACHE).then(async (cache) => {
      await Promise.allSettled(
        SHELL_ASSETS.map(async (asset) => {
          try {
            const res = await fetch(asset);
            if (res && res.ok && res.status === 200) {
              await cache.put(asset, res);
            }
          } catch {
            // Ignore asset fetch failures during install
          }
        })
      );
    })
  );
  self.skipWaiting();
});

// ── Activate: clean old caches ──────────────────────────────────────────────
self.addEventListener("activate", (event) => {
  const knownCaches = [SHELL_CACHE, IMAGE_CACHE, API_CACHE];
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(
        keys.filter((k) => !knownCaches.includes(k)).map((k) => caches.delete(k))
      )
    )
  );
  self.clients.claim();
});

// ── Fetch strategy ──────────────────────────────────────────────────────────
self.addEventListener("fetch", (event) => {
  const { request } = event;
  const url = new URL(request.url);

  // Only handle GET requests
  if (request.method !== "GET") return;

  // TMDB poster images — stale-while-revalidate with long cache
  if (url.hostname === "image.tmdb.org") {
    event.respondWith(staleWhileRevalidate(request, IMAGE_CACHE, 30 * 24 * 60 * 60));
    return;
  }

  // API calls — public ones: network first, fall back to short-lived cache
  // (5 min). Everything else under /api/ goes straight to the network.
  if (url.pathname.startsWith("/api/")) {
    if (CACHEABLE_API.some((p) => url.pathname.startsWith(p))) {
      event.respondWith(networkFirstWithCache(request, API_CACHE, 5 * 60));
    }
    return;
  }

  // Next.js React Server Components (RSC) requests — DO NOT intercept or cache.
  // Next.js router navigation fetches RSC payloads using ?_rsc=... or RSC request header.
  // Serving cached responses for RSC requests breaks router navigation and auth redirects.
  if (url.searchParams.has("_rsc") || request.headers.get("RSC") === "1") {
    return;
  }

  // Navigation requests (HTML pages) — Network-first, fallback to cache/shell if offline
  if (request.mode === "navigate") {
    event.respondWith(networkFirstNavigation(request, SHELL_CACHE));
    return;
  }

  // Next.js immutable static build assets & same-origin public files — cache first
  if (url.origin === self.location.origin) {
    event.respondWith(cacheFirstWithNetwork(request, SHELL_CACHE));
    return;
  }
});

// ── Helpers ──────────────────────────────────────────────────────────────────

async function staleWhileRevalidate(request, cacheName, maxAgeSeconds) {
  const cache = await caches.open(cacheName);
  const cached = await cache.match(request);

  const fetchPromise = fetch(request)
    .then((response) => {
      if (response.ok) {
        const headers = new Headers(response.headers);
        headers.set("x-cached-at", Date.now().toString());
        const cloned = new Response(response.clone().body, {
          status: response.status,
          statusText: response.statusText,
          headers,
        });
        cache.put(request, cloned);
      }
      return response;
    })
    .catch(() => null);

  if (cached) {
    const cachedAt = parseInt(cached.headers.get("x-cached-at") || "0", 10);
    const age = (Date.now() - cachedAt) / 1000;
    if (age < maxAgeSeconds) {
      return cached;
    }
    fetchPromise.catch(() => null); // fire & forget
    return cached;
  }

  return (await fetchPromise) || new Response("Offline", { status: 503 });
}

async function networkFirstWithCache(request, cacheName, maxAgeSeconds) {
  const cache = await caches.open(cacheName);
  try {
    const response = await fetch(request);
    // Honour the server: a response marked no-store/private is never kept.
    const cacheControl = response.headers.get("cache-control") || "";
    if (response.ok && !/no-store|private/i.test(cacheControl)) {
      const headers = new Headers(response.headers);
      headers.set("x-cached-at", Date.now().toString());
      const cloned = new Response(response.clone().body, {
        status: response.status,
        statusText: response.statusText,
        headers,
      });
      cache.put(request, cloned);
    }
    return response;
  } catch {
    const cached = await cache.match(request);
    if (cached) {
      const cachedAt = parseInt(cached.headers.get("x-cached-at") || "0", 10);
      const age = (Date.now() - cachedAt) / 1000;
      if (age < maxAgeSeconds) return cached;
    }
    return new Response(JSON.stringify({ error: "Offline" }), {
      status: 503,
      headers: { "Content-Type": "application/json" },
    });
  }
}

async function networkFirstNavigation(request, cacheName) {
  try {
    const response = await fetch(request);
    if (response.ok && response.status < 400) {
      const cache = await caches.open(cacheName);
      cache.put(request, response.clone());
    }
    return response;
  } catch {
    const cache = await caches.open(cacheName);
    const cached = await cache.match(request);
    if (cached) return cached;

    return new Response("Offline", {
      status: 503,
      headers: { "Content-Type": "text/html" },
    });
  }
}

async function cacheFirstWithNetwork(request, cacheName) {
  const cache = await caches.open(cacheName);
  const cached = await cache.match(request);
  if (cached) return cached;

  try {
    const response = await fetch(request);
    if (response.ok && response.status < 400) {
      cache.put(request, response.clone());
    }
    return response;
  } catch {
    return new Response("Offline", { status: 503 });
  }
}
