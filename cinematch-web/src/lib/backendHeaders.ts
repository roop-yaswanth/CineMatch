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
