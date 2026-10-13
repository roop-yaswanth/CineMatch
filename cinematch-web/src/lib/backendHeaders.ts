import { clientIp } from "@/lib/rate-limit";

/**
 * Headers for every server-side call to the FastAPI backend (never sent to
 * the browser): the HF token for the private Space, and the proxy secret the
 * backend requires when PROXY_SHARED_SECRET is set on both sides.
 */
export function backendHeaders(extra: Record<string, string> = {}): Record<string, string> {
  const headers: Record<string, string> = { ...extra };
  const hfToken = process.env.HF_TOKEN ?? "";
  const proxySecret = (process.env.PROXY_SHARED_SECRET ?? "").trim();
  if (hfToken) headers.authorization = `Bearer ${hfToken}`;
  if (proxySecret) headers["x-cinematch-proxy"] = proxySecret;
  return headers;
}

/**
 * The visitor's IP, for the backend's per-IP rate limits. Without it the
 * backend only sees our server's address, so every user would share one
 * bucket (one noisy client could 429 everyone's login). The backend honours
 * it only on requests that carry a valid PROXY_SHARED_SECRET, so a forged
 * value from anywhere else is ignored. Pass the result as backendHeaders'
 * `extra`.
 */
export function clientIpHeader(req: Request): Record<string, string> {
  const ip = clientIp(req);
  return ip && ip !== "unknown" ? { "x-cinematch-client-ip": ip } : {};
}
