/**
 * Direct "watch on <service>" links for the Where-to-watch panel.
 *
 * The provider list itself still comes from TMDB (JustWatch data); TMDB only
 * gives one link per country, to its own watch page. The Streaming
 * Availability API (api.movieofthenight.com, `/api/stream-links`) supplies a
 * link per service straight to the title on that service, which we attach to
 * the matching TMDB provider icon. No match → the TMDB link, as before.
 *
 * Pure functions only (no React / Next imports) so the server route and the
 * panel share them.
 */

export type StreamLinkType = "subscription" | "free" | "rent" | "buy" | "addon";

export type StreamLink = {
  /** The API's lower-case service id (one per streaming service). */
  service: string;
  name: string;
  type: StreamLinkType;
  link: string;
};

/** Upper-case ISO 3166-1 country code → that country's links. */
export type StreamLinksByCountry = Record<string, StreamLink[]>;

const TYPES = new Set<StreamLinkType>(["subscription", "free", "rent", "buy", "addon"]);

/**
 * Reduce the API's `streamingOptions` (country code → options) to the bits
 * the panel needs. Defensive about shape; only https links survive, so a bad
 * upstream value can never become a `javascript:` href.
 */
export function parseStreamingOptions(raw: unknown): StreamLinksByCountry {
  const out: StreamLinksByCountry = {};
  if (!raw || typeof raw !== "object") return out;
  for (const [cc, list] of Object.entries(raw as Record<string, unknown>)) {
    if (!/^[a-z]{2}$/i.test(cc) || !Array.isArray(list)) continue;
    const links: StreamLink[] = [];
    const seen = new Set<string>();
    for (const item of list) {
      const o = item as { service?: { id?: unknown; name?: unknown }; type?: unknown; link?: unknown };
      const id = typeof o?.service?.id === "string" ? o.service.id : "";
      const type = o?.type as StreamLinkType;
      const link = typeof o?.link === "string" ? o.link : "";
      if (!id || !TYPES.has(type) || !/^https:\/\//i.test(link)) continue;
      // One link per service + type (the API lists each quality separately).
      const dedupe = `${id}:${type}`;
      if (seen.has(dedupe)) continue;
      seen.add(dedupe);
      links.push({ service: id, name: typeof o.service?.name === "string" ? o.service.name : id, type, link });
    }
    if (links.length > 0) out[cc.toUpperCase()] = links;
  }
  return out;
}

/** Normalised name → the API's service id, for names that differ. */
const ALIASES: Record<string, string> = {
  amazonprimevideo: "prime",
  amazonvideo: "prime",
  primevideo: "prime",
  amazon: "prime",
  appletv: "apple",
  appletvplus: "apple",
  appletvstore: "apple",
  appleitunes: "apple",
  itunes: "apple",
  disneyplus: "disney",
  max: "hbo",
  hbomax: "hbo",
  paramountplus: "paramount",
  peacockplus: "peacock", // a "... Premium Plus" tier once "premium" is dropped
  tubitv: "tubi",
  jiohotstar: "hotstar",
  disneyplushotstar: "hotstar",
  curiositystream: "curiosity",
};

/** Comparable key for a service name from either source: lower-case
 *  letters and digits, "+" spelled "plus", tier words ("premium", "standard",
 *  "with ads") and storefront suffixes ("amazon channel") dropped, then the
 *  alias table above maps known spelling differences to the API's id. */
export function serviceKey(name: string): string {
  const n = name
    .toLowerCase()
    .replace(/\+/g, " plus ")
    .replace(/\b(amazon channel|apple tv channel|roku premium channel|with ads|standard|basic|premium)\b/g, " ")
    .replace(/[^a-z0-9]/g, "");
  return ALIASES[n] ?? n;
}

export type ProviderCategory = "flatrate" | "free" | "ads" | "rent" | "buy";

/** Which of the API's option types answer each TMDB row. */
const CATEGORY_TYPES: Record<ProviderCategory, StreamLinkType[]> = {
  flatrate: ["subscription", "addon"],
  free: ["free"],
  ads: ["free"],
  rent: ["rent"],
  buy: ["buy"],
};

/**
 * Direct link for one TMDB provider icon, or undefined to keep the TMDB link.
 * Prefers the option of the same kind (a "Rent" icon gets the rent page);
 * any option on the same service is still the title's page there.
 */
export function directLinkFor(
  links: StreamLink[] | undefined,
  providerName: string,
  category: ProviderCategory
): string | undefined {
  if (!links || links.length === 0) return undefined;
  const key = serviceKey(providerName);
  const sameService = links.filter((l) => l.service === key || serviceKey(l.name) === key);
  if (sameService.length === 0) return undefined;
  const wanted = CATEGORY_TYPES[category];
  return (sameService.find((l) => wanted.includes(l.type)) ?? sameService[0]).link;
}
