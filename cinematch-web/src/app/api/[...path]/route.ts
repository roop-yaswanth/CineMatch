import { NextRequest, NextResponse } from "next/server";
import { backendHeaders, clientIpHeader } from "@/lib/backendHeaders";
import { clientIp, createRateLimiter } from "@/lib/rate-limit";
import { isBlockedCountry } from "@/lib/geo";

const HF_API_URL = process.env.HF_API_URL ?? "http://localhost:8000";
const MAX_BODY_BYTES = 1_000_000; // 1 MB hard cap on bodies forwarded upstream

// Login is the most abuse-prone path (credential stuffing / enumeration). Cap
// it tighter than other proxied endpoints. 10/min sustained, burst 5.
const loginLimiter = createRateLimiter(5, 10 / 60);
// All other proxied endpoints share a more generous bucket. 120/min sustained.
const generalLimiter = createRateLimiter(40, 2);

// Path segments must be alphanumeric / dash / underscore / dot. Blocks `..`,
// encoded slashes, and any other path-traversal trickery.
const SAFE_SEGMENT = /^[A-Za-z0-9_.-]+$/;

// Allow-listed request headers forwarded to upstream. Everything else
const FORWARD_REQ_HEADERS = [
  "content-type",
  "accept",
  "accept-language",
  "x-session-id",
  "x-auth-token",
];

// Headers we copy from upstream back to the client. `set-cookie`, `server`,
// and any other identifying upstream metadata are deliberately stripped.
const FORWARD_RES_HEADERS = ["content-type", "cache-control", "etag", "last-modified"];

async function proxy(
  req: NextRequest,
  params: Promise<{ path: string[] }>
): Promise<NextResponse> {
  const { path: segments } = await params;

  if (isBlockedCountry(req.headers.get("x-vercel-ip-country"))) {
    return NextResponse.json({ error: "Not available in your region" }, { status: 451 });
  }

  // Reject any segment that doesn't match the strict allow-list. Also reject
  // exact dot/dot-dot segments even though the regex would otherwise let "."
  // through, because "." can still confuse some upstreams.
  for (const s of segments) {
    if (s === "." || s === ".." || !SAFE_SEGMENT.test(s)) {
      return NextResponse.json({ error: "Invalid path" }, { status: 400 });
    }
  }
  const path = segments.join("/");

  const isLogin = segments[0] === "login" || segments[0] === "auth";
  const limiter = isLogin ? loginLimiter : generalLimiter;
  const rl = limiter.check(clientIp(req));
  if (!rl.allowed) {
    return NextResponse.json(
      { error: "Too many requests" },
      { status: 429, headers: { "Retry-After": String(rl.retryAfterSeconds) } }
    );
  }

  // Re-serialize query params via URLSearchParams: this re-encodes any
  // sketchy characters and drops malformed pairs that browsers tolerate.
  const search = req.nextUrl.searchParams.toString();
  const url = `${HF_API_URL}/api/${path}${search ? `?${search}` : ""}`;

  const headers: Record<string, string> = {};
  for (const name of FORWARD_REQ_HEADERS) {
    const v = req.headers.get(name);
    if (v) headers[name] = v;
  }
  if (!headers["content-type"]) headers["content-type"] = "application/json";
  Object.assign(headers, backendHeaders(clientIpHeader(req))); // HF token + proxy secret + visitor IP
  const authToken = req.cookies.get("auth_token")?.value || req.headers.get("x-auth-token");
  if (authToken) headers["x-auth-token"] = authToken;

  let body: ArrayBuffer | undefined;
  if (req.method !== "GET" && req.method !== "HEAD") {
    body = await req.arrayBuffer();
    if (body.byteLength > MAX_BODY_BYTES) {
      return NextResponse.json({ error: "Request body too large" }, { status: 413 });
    }
  }

  let upstream: Response;
  // 30s timeout — HuggingFace free-tier Spaces hibernate when inactive; a waking Space
  // or deep multi-bucket generation (up to ~6 language buckets × 90-150 movies)
  // can legitimately take 12-14s on CPU, longer under queueing during a spike.
  // Must stay below Vercel's function timeout but above backend compute so slow
  // requests surface as structured SERVER_SLEEPING (inline retry) instead of aborts.
  const controller = new AbortController();
  const upstreamTimeout = setTimeout(() => controller.abort(), 30_000);
  try {
    upstream = await fetch(url, { method: req.method, headers, body, signal: controller.signal });
  } catch {
    return NextResponse.json(
      { error: "SERVER_SLEEPING", message: "Server is waking up from sleep mode. Please retry after 2 minutes." },
      { status: 500 }
    );
  } finally {
    clearTimeout(upstreamTimeout);
  }

  const responseHeaders: Record<string, string> = {};
  for (const name of FORWARD_RES_HEADERS) {
    const v = upstream.headers.get(name);
    if (v) responseHeaders[name] = v;
  }
  if (!responseHeaders["content-type"]) responseHeaders["content-type"] = "application/json";

  // Add edge-cache headers for public, non-personalized GET endpoints.
  // These query results are identical across users for the same params —
  // Vercel's CDN serves them without hitting HF Spaces after the first request.
  // Personalized endpoints (recommendations, history, preferences) are POSTs
  // and are intentionally excluded from caching.
  if (req.method === "GET" && upstream.status === 200) {
    const CACHEABLE_GET_PREFIXES = ["search", "imdb/title", "movies/similar", "movies/crosslang", "imdb/search"];
    const isCacheable = CACHEABLE_GET_PREFIXES.some((pfx) => path.startsWith(pfx));
    if (isCacheable) {
      // 5-min edge cache; serve stale for up to 1 hour while async refresh runs.
      responseHeaders["Cache-Control"] = "public, s-maxage=300, stale-while-revalidate=3600";
    }
  }

  const data = await upstream.arrayBuffer();

  const response = new NextResponse(data, {
    status: upstream.status,
    headers: responseHeaders,
  });

  if (upstream.status === 200 && isLogin) {
    try {
      const text = new TextDecoder().decode(data);
      const json = JSON.parse(text);
      if (json.auth_token) {
        const token = json.auth_token;
        delete json.auth_token;

        const newBody = new TextEncoder().encode(JSON.stringify(json));
        const newResponse = new NextResponse(newBody, {
          status: upstream.status,
          headers: responseHeaders,
        });

        const isSecure = req.nextUrl.protocol === "https:" || req.headers.get("x-forwarded-proto") === "https";
        newResponse.cookies.set("auth_token", token, {
          httpOnly: true,
          secure: isSecure,
          sameSite: "lax",
          path: "/",
          maxAge: 7 * 24 * 60 * 60, // 7 days
        });
        newResponse.cookies.set("cm_auth", "1", {
          httpOnly: false,
          secure: isSecure,
          sameSite: "lax",
          path: "/",
          maxAge: 7 * 24 * 60 * 60, // 7 days
        });

        return newResponse;
      }
    } catch {
      // Ignore JSON parse errors
    }
  }

  const accountDeleted = upstream.status === 200 && req.method === "DELETE" && path === "account";
  if (upstream.status === 401 || accountDeleted || (upstream.status === 200 && segments[0] === "logout")) {
    response.cookies.delete("auth_token");
    response.cookies.delete("cm_auth");
  }

  return response;
}

export async function GET(
  req: NextRequest,
  { params }: { params: Promise<{ path: string[] }> }
) {
  return proxy(req, params);
}

export async function POST(
  req: NextRequest,
  { params }: { params: Promise<{ path: string[] }> }
) {
  return proxy(req, params);
}

export async function PUT(
  req: NextRequest,
  { params }: { params: Promise<{ path: string[] }> }
) {
  return proxy(req, params);
}

export async function DELETE(
  req: NextRequest,
  { params }: { params: Promise<{ path: string[] }> }
) {
  return proxy(req, params);
}

export async function PATCH(
  req: NextRequest,
  { params }: { params: Promise<{ path: string[] }> }
) {
  return proxy(req, params);
}
