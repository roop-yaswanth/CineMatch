"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { spring } from "@/lib/motion";

import type { CountryProviders, WatchProvider, WatchProvidersResponse } from "@/app/api/tmdb-watch-providers/route";
import type { StreamLinksResponse } from "@/app/api/stream-links/route";
import { directLinkFor, type ProviderCategory, type StreamLink, type StreamLinksByCountry } from "@/lib/streamLinks";
import { officialLinkFor, unmatchedServices, type AnimeService } from "@/lib/anilist-core";

interface Props {
  tmdbId: number;
  /** TMDB ids are per type: a show and a movie can share a number. */
  kind?: "movie" | "tv";
  defaultCountry?: string; // ISO 3166-1 alpha-2, e.g. "US", "IN"
  movieTitle?: string;     // Used to build a JustWatch deep-link slug
  /** "stack" (default): one row per category, for narrow spaces and phones.
   *  "columns": country | Stream | Rent | Buy side by side, for a full-width
   *  desktop strip; each column is as wide as its icons and wraps them when
   *  space runs out. */
  layout?: "stack" | "columns";
  /** Anime: official streaming links from AniList (one per service, any
   *  country). They give matching provider icons a direct title link and
   *  list the services TMDB doesn't show for the selected country. */
  officialLinks?: AnimeService[];
}

// Map our app region labels → ISO country codes for the default-country guess.
// Multi-country regions pick a representative; user can override via dropdown.
const REGION_TO_COUNTRY: Record<string, string> = {
  USA: "US",
  India: "IN",
  Canada: "CA",
  UK: "GB",
  Europe: "DE",
  "Latin-America": "MX",
  "East Asia": "JP",
  "South-East Asia": "SG",
  "Middle-East": "AE",
  Africa: "ZA",
  Other: "US",
};

// Display names for ISO country codes — limited to those TMDB commonly returns.
// Falls back to the ISO code itself for unmapped countries.
const COUNTRY_NAMES: Record<string, string> = {
  US: "United States", GB: "United Kingdom", IN: "India", CA: "Canada",
  AU: "Australia", NZ: "New Zealand", IE: "Ireland",
  DE: "Germany", FR: "France", IT: "Italy", ES: "Spain", NL: "Netherlands",
  BE: "Belgium", PT: "Portugal", PL: "Poland", SE: "Sweden", NO: "Norway",
  DK: "Denmark", FI: "Finland", AT: "Austria", CH: "Switzerland",
  CZ: "Czech Republic", HU: "Hungary", GR: "Greece", RO: "Romania",
  RU: "Russia", UA: "Ukraine", TR: "Turkey",
  JP: "Japan", KR: "South Korea", CN: "China", HK: "Hong Kong", TW: "Taiwan",
  SG: "Singapore", MY: "Malaysia", PH: "Philippines", TH: "Thailand", ID: "Indonesia",
  VN: "Vietnam",
  BR: "Brazil", MX: "Mexico", AR: "Argentina", CL: "Chile", CO: "Colombia",
  PE: "Peru", VE: "Venezuela",
  AE: "UAE", SA: "Saudi Arabia", EG: "Egypt", IL: "Israel", QA: "Qatar",
  ZA: "South Africa", NG: "Nigeria", KE: "Kenya",
  PK: "Pakistan", BD: "Bangladesh", LK: "Sri Lanka",
};

const regionNames =
  typeof Intl !== "undefined" && typeof Intl.DisplayNames !== "undefined"
    ? new Intl.DisplayNames(["en"], { type: "region" })
    : null;

function flagEmoji(iso: string): string {
  if (!iso || iso.length !== 2) return "";
  const A = 0x1f1e6;
  const a = "A".charCodeAt(0);
  return String.fromCodePoint(A + iso.toUpperCase().charCodeAt(0) - a) +
         String.fromCodePoint(A + iso.toUpperCase().charCodeAt(1) - a);
}

function countryName(iso: string): string {
  const code = iso?.toUpperCase();
  if (!code || code.length !== 2) return iso;
  return COUNTRY_NAMES[code] ?? regionNames?.of(code) ?? code;
}






/**
 * Shared search + scrollable country list — used by both the desktop popover
 * and the mobile bottom sheet so the picker UI is consistent across viewports.
 */
function CountryListContents({
  countries,
  current,
  countryQuery,
  setCountryQuery,
  onPick,
  maxListHeight,
}: {
  countries: string[];
  current: string;
  countryQuery: string;
  setCountryQuery: (q: string) => void;
  onPick: (c: string) => void;
  maxListHeight: string;
}) {
  return (
    <>
      {/* Search field with magnifier icon */}
      <div style={{ position: "relative", marginBottom: "6px" }}>
        <svg
          width="13" height="13" viewBox="0 0 24 24" fill="none"
          stroke="rgba(255,255,255,0.4)" strokeWidth="2.5"
          strokeLinecap="round" strokeLinejoin="round"
          style={{ position: "absolute", left: "10px", top: "50%", transform: "translateY(-50%)", pointerEvents: "none" }}
        >
          <circle cx="11" cy="11" r="8" /><line x1="21" y1="21" x2="16.65" y2="16.65" />
        </svg>
        <input
          type="text"
          value={countryQuery}
          onChange={(e) => setCountryQuery(e.target.value)}
          placeholder="Search country..."
          aria-label="Search country"
          autoFocus
          style={{
            width: "100%",
            background: "rgba(255,255,255,0.06)",
            color: "#fff",
            border: "1px solid rgba(255,255,255,0.10)",
            borderRadius: "8px",
            padding: "7px 10px 7px 30px",
            // Must be ≥16px to prevent iOS Safari from auto-zooming on focus
            fontSize: "16px",
            outline: "none",
            boxSizing: "border-box",
          }}
        />
      </div>
      <div style={{ maxHeight: maxListHeight, overflowY: "auto" }}>
        {countries.length === 0 ? (
          <div style={{ padding: "10px", fontSize: "12px", color: "rgba(255,255,255,0.55)" }}>
            No matches for &ldquo;{countryQuery}&rdquo;.
          </div>
        ) : (
          countries.map((c) => {
            const selected = c === current;
            return (
              <button
                key={c}
                role="option"
                aria-selected={selected}
                onClick={() => onPick(c)}
                style={{
                  width: "100%",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: "10px",
                  border: "none",
                  borderRadius: "8px",
                  padding: "10px 12px",
                  textAlign: "left",
                  cursor: "pointer",
                  background: selected ? "rgba(255,255,255,0.14)" : "transparent",
                  color: selected ? "#fff" : "rgba(255,255,255,0.85)",
                  fontSize: "13px",
                }}
                onMouseEnter={(e) => {
                  if (!selected) (e.currentTarget as HTMLButtonElement).style.background = "rgba(255,255,255,0.06)";
                }}
                onMouseLeave={(e) => {
                  if (!selected) (e.currentTarget as HTMLButtonElement).style.background = "transparent";
                }}
              >
                <span style={{ display: "inline-flex", alignItems: "center", gap: "10px" }}>
                  <span style={{ fontSize: "16px", lineHeight: 1 }}>{flagEmoji(c)}</span>
                  <span>{countryName(c)}</span>
                </span>
                {selected && (
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round">
                    <polyline points="20 6 9 17 4 12" />
                  </svg>
                )}
              </button>
            );
          })
        )}
      </div>
    </>
  );
}

function ProviderRow({
  title,
  category,
  providers,
  link,
  directLinks,
  officialLinks,
  country,
  column = false,
  enterDelay,
}: {
  title: string;
  /** Set after a country change: fade/slide in after this many ms. */
  enterDelay?: number;
  category: ProviderCategory;
  /** Render as one column of the "columns" layout (divider on the left). */
  column?: boolean;
  providers?: WatchProvider[];
  /** TMDB's watch page for this country: the fallback for every icon. */
  link?: string;
  /** Streaming Availability links for this country (straight to the title). */
  directLinks?: StreamLink[];
  /** AniList's official links: the next best direct link for a service. */
  officialLinks?: AnimeService[];
  /** Selected country (AniList links are used for US listings only). */
  country: string;
}) {
  if (!providers || providers.length === 0) return null;
  const enter = enterDelay !== undefined;
  return (
    <div
      className={enter ? "wtw-row-in" : undefined}
      style={{
        ...(column
          ? { flex: "0 1 auto", minWidth: "52px", paddingLeft: "24px", borderLeft: "1px solid rgba(255,255,255,0.08)" }
          : { marginTop: "10px" }),
        ...(enter ? { animationDelay: `${enterDelay}ms` } : null),
      }}
    >
      <div style={{ display: "flex", alignItems: "center", gap: "6px", marginBottom: "8px" }}>
        <span style={{ fontSize: "10px", fontWeight: 700, color: "rgba(255,255,255,0.5)", textTransform: "uppercase", letterSpacing: "0.07em" }}>{title}</span>
        <span style={{ fontSize: "10px", fontWeight: 700, color: "rgba(255,255,255,0.3)", background: "rgba(255,255,255,0.07)", borderRadius: "20px", padding: "1px 6px" }}>{providers.length}</span>
      </div>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "8px" }}>
        {providers.map((p) => {
          const logoUrl = p.logo_path ? `https://image.tmdb.org/t/p/w92${p.logo_path}` : null;
          const href = directLinkFor(directLinks, p.provider_name, category) ?? officialLinkFor(p.provider_name, officialLinks ?? [], country) ?? link;
          const node = (
            <div
              key={p.provider_id}
              title={p.provider_name}
              style={{
                width: "44px",
                height: "44px",
                borderRadius: "10px",
                overflow: "hidden",
                background: "rgba(255,255,255,0.06)",
                border: "1px solid rgba(255,255,255,0.10)",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                position: "relative",
                transition: "transform 0.15s, box-shadow 0.15s",
                cursor: href ? "pointer" : "default",
              }}
              onMouseEnter={(e) => { (e.currentTarget as HTMLDivElement).style.transform = "scale(1.08)"; }}
              onMouseLeave={(e) => { (e.currentTarget as HTMLDivElement).style.transform = "scale(1)"; }}
            >
              {logoUrl ? (
                <img src={logoUrl} alt={p.provider_name} width={44} height={44} decoding="async" style={{ position: "absolute", inset: 0, width: "100%", height: "100%", objectFit: "cover" }} />
              ) : (
                <span style={{ fontSize: "9px", color: "rgba(255,255,255,0.7)", padding: "2px", textAlign: "center", lineHeight: 1.1 }}>{p.provider_name}</span>
              )}
            </div>
          );
          return href ? (
            <a key={p.provider_id} href={href} target="_blank" rel="noopener noreferrer" aria-label={`Watch on ${p.provider_name}`} style={{ textDecoration: "none" }}>
              {node}
            </a>
          ) : (
            node
          );
        })}
      </div>
    </div>
  );
}

/** AniList's official services that TMDB doesn't list for this country. */
function OfficialRow({ services, column = false, enterDelay }: { services: AnimeService[]; column?: boolean; enterDelay?: number }) {
  if (services.length === 0) return null;
  const enter = enterDelay !== undefined;
  return (
    <div
      className={enter ? "wtw-row-in" : undefined}
      style={{
        ...(column
          ? { flex: "0 1 auto", minWidth: "52px", paddingLeft: "24px", borderLeft: "1px solid rgba(255,255,255,0.08)" }
          : { marginTop: "10px" }),
        ...(enter ? { animationDelay: `${enterDelay}ms` } : null),
      }}
    >
      <div style={{ display: "flex", alignItems: "baseline", flexWrap: "wrap", gap: "4px 8px", marginBottom: "8px" }}>
        <span style={{ fontSize: "10px", fontWeight: 700, color: "rgba(255,255,255,0.5)", textTransform: "uppercase", letterSpacing: "0.07em" }}>Official sites</span>
        <span style={{ fontSize: "10.5px", color: "rgba(255,255,255,0.35)" }}>Availability varies by country</span>
      </div>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "6px" }}>
        {services.map((s) => (
          <a
            key={`${s.site}|${s.language ?? ""}`}
            className="wtw-official"
            href={s.url}
            target="_blank"
            rel="noopener noreferrer"
            aria-label={`Watch on ${s.site}${s.language ? ` (${s.language})` : ""} (opens in a new tab)`}
          >
            <span className="wtw-official-icon" style={s.color ? { background: s.color } : undefined} aria-hidden>
              {s.icon ? <img src={s.icon} alt="" width={16} height={16} decoding="async" /> : s.site.charAt(0)}
            </span>
            {s.site}
            {s.language && <span className="wtw-official-lang">{s.language}</span>}
          </a>
        ))}
      </div>
    </div>
  );
}

const watchProvidersCache = new Map<string, WatchProvidersResponse>();
const watchProvidersInFlight = new Map<string, Promise<WatchProvidersResponse>>();

const providersKey = (tmdbId: number, kind: "movie" | "tv") => `${kind}:${tmdbId}`;

export async function fetchWatchProviders(tmdbId: number, kind: "movie" | "tv" = "movie"): Promise<WatchProvidersResponse> {
  const key = providersKey(tmdbId, kind);
  if (watchProvidersCache.has(key)) {
    return watchProvidersCache.get(key)!;
  }
  if (watchProvidersInFlight.has(key)) {
    return watchProvidersInFlight.get(key)!;
  }
  const promise = fetch(`/api/tmdb-watch-providers?id=${tmdbId}${kind === "tv" ? "&kind=tv" : ""}`)
    .then((r) => {
      if (!r.ok) throw new Error("Failed to fetch watch providers");
      return r.json();
    })
    .then((d: WatchProvidersResponse) => {
      watchProvidersCache.set(key, d);
      watchProvidersInFlight.delete(key);
      return d;
    })
    .catch((err) => {
      watchProvidersInFlight.delete(key);
      throw err;
    });
  watchProvidersInFlight.set(key, promise);
  return promise;
}

const streamLinksCache = new Map<string, StreamLinksByCountry>();
const streamLinksInFlight = new Map<string, Promise<StreamLinksByCountry>>();

/** Direct per-service links (see /api/stream-links). Never throws: no links
 *  just means the icons keep TMDB's watch-page link. */
function fetchStreamLinks(tmdbId: number, kind: "movie" | "tv"): Promise<StreamLinksByCountry> {
  const key = providersKey(tmdbId, kind);
  const hit = streamLinksCache.get(key);
  if (hit) return Promise.resolve(hit);
  const pending = streamLinksInFlight.get(key);
  if (pending) return pending;
  const promise = fetch(`/api/stream-links?id=${tmdbId}${kind === "tv" ? "&kind=tv" : ""}`)
    .then((r) => (r.ok ? (r.json() as Promise<StreamLinksResponse>) : { countries: {} }))
    .then((d) => {
      const countries = d.countries ?? {};
      streamLinksCache.set(key, countries);
      return countries;
    })
    .catch(() => ({}) as StreamLinksByCountry)
    .finally(() => streamLinksInFlight.delete(key));
  streamLinksInFlight.set(key, promise);
  return promise;
}

const panelCardStyle: React.CSSProperties = {
  position: "relative",
  padding: "14px",
  background: "linear-gradient(150deg, rgba(255,255,255,0.07) 0%, rgba(255,255,255,0.03) 60%, rgba(255,255,255,0.05) 100%)",
  border: "1px solid rgba(255,255,255,0.10)",
  borderRadius: "14px",
  boxShadow: "inset 0 1px 0 rgba(255,255,255,0.10), 0 4px 16px rgba(0,0,0,0.18)",
  // No backdrop blur: the panel sits on the sheet's plain dark background,
  // where a blur shows nothing but has to be redrawn every frame it moves.
};

export default function WatchProvidersPanel({ tmdbId, kind = "movie", defaultCountry, layout = "stack", officialLinks }: Props) {
  const cached = watchProvidersCache.get(providersKey(tmdbId, kind));
  const [data, setData] = useState<WatchProvidersResponse | null>(cached ?? null);
  const [loading, setLoading] = useState(!cached);
  const [error, setError] = useState<string | null>(null);
  const [country, setCountry] = useState<string>(() => {
    if (cached) {
      const available = Object.keys(cached.results || {});
      if (available.length > 0) {
        if (defaultCountry && available.includes(defaultCountry)) return defaultCountry;
        if (available.includes("US")) return "US";
        return available[0];
      }
    }
    return defaultCountry || "US";
  });
  const [pickerOpen, setPickerOpen] = useState(false);
  const [countryQuery, setCountryQuery] = useState("");
  // The rows animate in only after the user picks a country, not on the
  // panel's own entrance (which already slides).
  const [picked, setPicked] = useState(false);
  // Direct per-service links, tagged with the title they belong to.
  const [streamLinks, setStreamLinks] = useState<{ key: string; countries: StreamLinksByCountry } | null>(null);
  const linksKey = providersKey(tmdbId, kind);
  useEffect(() => {
    if (!tmdbId) return;
    let cancelled = false;
    fetchStreamLinks(tmdbId, kind).then((countries) => {
      if (!cancelled) setStreamLinks({ key: linksKey, countries });
    });
    return () => {
      cancelled = true;
    };
  }, [tmdbId, kind, linksKey]);
  const popoverRef = useRef<HTMLDivElement | null>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);

  // Close popover on outside click / Escape
  useEffect(() => {
    if (!pickerOpen) return;
    const handleClick = (e: MouseEvent) => {
      const t = e.target as Node;
      if (popoverRef.current?.contains(t) || triggerRef.current?.contains(t)) return;
      setPickerOpen(false);
    };
    const handleKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setPickerOpen(false);
    };
    document.addEventListener("mousedown", handleClick);
    document.addEventListener("keydown", handleKey);
    return () => {
      document.removeEventListener("mousedown", handleClick);
      document.removeEventListener("keydown", handleKey);
    };
  }, [pickerOpen]);

  // Reset search whenever the popover closes
  useEffect(() => {
    /* eslint-disable react-hooks/set-state-in-effect */
    if (!pickerOpen) setCountryQuery("");
    /* eslint-enable react-hooks/set-state-in-effect */
  }, [pickerOpen]);

  useEffect(() => {
    if (!tmdbId) return;
    const cachedData = watchProvidersCache.get(providersKey(tmdbId, kind));
    if (cachedData) {
      /* eslint-disable react-hooks/set-state-in-effect */
      setData(cachedData);
      setLoading(false);
      /* eslint-enable react-hooks/set-state-in-effect */
      const available = Object.keys(cachedData.results || {});
      if (available.length > 0 && !cachedData.results[country]) {
        setCountry(available.includes(defaultCountry || "") ? (defaultCountry as string) : available[0]);
      }
      return;
    }

    let cancelled = false;
    setLoading(true);
    setError(null);
    fetchWatchProviders(tmdbId, kind)
      .then((d: WatchProvidersResponse) => {
        if (cancelled) return;
        setData(d);
        const available = Object.keys(d.results || {});
        if (available.length > 0 && !d.results[country]) {
          setCountry(available.includes(defaultCountry || "") ? (defaultCountry as string) : available[0]);
        }
      })
      .catch(() => {
        if (!cancelled) setError("Couldn't load streaming info.");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [tmdbId, kind, defaultCountry, country]);

  const availableCountries = useMemo(() => {
    if (!data) return [] as string[];
    return Object.keys(data.results)
      .filter((c) => {
        const cp = data.results[c];
        return (cp.flatrate?.length || cp.rent?.length || cp.buy?.length || cp.free?.length || cp.ads?.length);
      })
      .sort((a, b) => {
        // Default country first, then alphabetical by display name.
        if (a === country) return -1;
        if (b === country) return 1;
        return countryName(a).localeCompare(countryName(b));
      });
  }, [data, country]);

  const filteredCountries = useMemo(() => {
    const q = countryQuery.trim().toLowerCase();
    if (!q) return availableCountries;
    return availableCountries.filter((c) => {
      const name = countryName(c).toLowerCase();
      return name.includes(q) || c.toLowerCase().includes(q);
    });
  }, [availableCountries, countryQuery]);

  const current: CountryProviders | undefined = data?.results?.[country];
  const directLinks = streamLinks?.key === linksKey ? streamLinks.countries[country.toUpperCase()] : undefined;
  const official = officialLinks ?? [];
  const categories: Array<[ProviderCategory, WatchProvider[] | undefined]> = current
    ? [["flatrate", current.flatrate], ["free", current.free], ["ads", current.ads], ["rent", current.rent], ["buy", current.buy]]
    : [];
  const providerNames = categories.flatMap(([, list]) => (list ?? []).map((p) => p.provider_name));
  const officialExtra = unmatchedServices(providerNames, official);
  // Credit AniList only when one of its links is really on screen.
  const usesAniList =
    officialExtra.length > 0 ||
    categories.some(([category, list]) =>
      (list ?? []).some((p) => !directLinkFor(directLinks, p.provider_name, category) && !!officialLinkFor(p.provider_name, official, country))
    );

  if (loading) {
    return (
      <div style={{ ...panelCardStyle, display: "flex", flexDirection: "column", gap: "12px", minHeight: "110px" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <div className="skeleton-shimmer" style={{ width: "90px", height: "14px", borderRadius: "4px" }} />
          <div className="skeleton-shimmer" style={{ width: "100px", height: "26px", borderRadius: "999px" }} />
        </div>
        <div style={{ display: "flex", gap: "8px", marginTop: "4px" }}>
          <div className="skeleton-shimmer" style={{ width: "42px", height: "42px", borderRadius: "10px" }} />
          <div className="skeleton-shimmer" style={{ width: "42px", height: "42px", borderRadius: "10px" }} />
          <div className="skeleton-shimmer" style={{ width: "42px", height: "42px", borderRadius: "10px" }} />
        </div>
      </div>
    );
  }

  if ((error || !data || availableCountries.length === 0) && official.length > 0) {
    return (
      <div style={panelCardStyle}>
        <OfficialRow services={official} />
        <div style={{ marginTop: "12px", display: "flex", justifyContent: "flex-end" }}>
          <span style={{ fontSize: "10px", color: "rgba(255,255,255,0.35)" }}>
            Links by{" "}
            <a href="https://anilist.co" target="_blank" rel="noopener noreferrer" style={{ color: "rgba(255,255,255,0.55)", textDecoration: "underline", textUnderlineOffset: "2px" }}>
              AniList
            </a>
          </span>
        </div>
      </div>
    );
  }

  if (error || !data || availableCountries.length === 0) {
    return (
      <div style={panelCardStyle}>
        <p style={{ margin: 0, fontSize: "12px", color: "rgba(255,255,255,0.45)", lineHeight: 1.5 }}>
          {error
            ? "Couldn't load streaming info."
            : "No streaming data found — may be in theatres or unreleased."}
        </p>
      </div>
    );
  }

  const countryButton = (
    <button
      ref={triggerRef}
      onClick={() => setPickerOpen((s) => !s)}
      aria-expanded={pickerOpen}
      aria-haspopup="listbox"
      style={{
        display: "inline-flex",
        alignItems: "center",
        gap: "8px",
        background: pickerOpen ? "rgba(255,255,255,0.12)" : "rgba(255,255,255,0.08)",
        border: `1px solid ${pickerOpen ? "rgba(255,255,255,0.22)" : "rgba(255,255,255,0.14)"}`,
        borderRadius: "var(--radius-pill)",
        padding: "6px 12px",
        fontSize: "13px",
        fontWeight: 600,
        color: "#fff",
        cursor: "pointer",
        transition: "background 0.15s, border-color 0.15s",
      }}
    >
      <span style={{ fontSize: "15px", lineHeight: 1 }}>{flagEmoji(country)}</span>
      <span>{countryName(country)}</span>
      <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" style={{ opacity: 0.7, transform: pickerOpen ? "rotate(180deg)" : "none", transition: "transform 0.18s" }}>
        <polyline points="6 9 12 15 18 9" />
      </svg>
    </button>
  );

  /* Country picker: a popover floating under the button, so opening it never
     moves the provider columns (it used to expand inline and push them
     around while it animated). Springs in from the button's corner. */
  const alignRight = layout === "stack";
  const countryPicker = (
    <AnimatePresence>
      {pickerOpen && (
        <motion.div
          ref={popoverRef}
          role="listbox"
          initial={{ opacity: 0, y: -6, scale: 0.96 }}
          animate={{ opacity: 1, y: 0, scale: 1 }}
          exit={{ opacity: 0, y: -4, scale: 0.98, transition: { duration: 0.14, ease: "easeIn" } }}
          transition={{ ...spring.snappy, opacity: { duration: 0.16, ease: "easeOut" } }}
          style={{
            position: "absolute",
            top: "calc(100% + 8px)",
            ...(alignRight ? { right: 0 } : { left: 0 }),
            zIndex: 30,
            width: alignRight ? "min(280px, calc(100vw - 48px))" : "260px",
            transformOrigin: alignRight ? "top right" : "top left",
            padding: "10px",
            background: "rgba(24,24,28,0.97)",
            border: "1px solid rgba(255,255,255,0.12)",
            borderRadius: "12px",
            boxShadow: "0 18px 44px rgba(0,0,0,0.55), inset 0 1px 0 rgba(255,255,255,0.06)",
          }}
        >
          <CountryListContents
            countries={filteredCountries}
            current={country}
            countryQuery={countryQuery}
            setCountryQuery={setCountryQuery}
            onPick={(c) => {
              setPicked(true);
              setCountry(c);
              setPickerOpen(false);
            }}
            maxListHeight="210px"
          />
        </motion.div>
      )}
    </AnimatePresence>
  );

  const countryControl = (
    <div style={{ position: "relative" }}>
      {countryButton}
      {countryPicker}
    </div>
  );

  const rows = (column: boolean) =>
    current ? (
      <>
        {/* Keyed by country so a new country's rows remount and spring
            in, staggered left to right. */}
        <ProviderRow key={`${country}-flatrate`} enterDelay={picked ? 0 : undefined} column={column} title="Stream" category="flatrate" providers={current.flatrate} link={current.link} directLinks={directLinks} officialLinks={official} country={country} />
        <ProviderRow key={`${country}-free`} enterDelay={picked ? 35 : undefined} column={column} title="Free" category="free" providers={current.free} link={current.link} directLinks={directLinks} officialLinks={official} country={country} />
        <ProviderRow key={`${country}-ads`} enterDelay={picked ? 70 : undefined} column={column} title="With Ads" category="ads" providers={current.ads} link={current.link} directLinks={directLinks} officialLinks={official} country={country} />
        <ProviderRow key={`${country}-rent`} enterDelay={picked ? 105 : undefined} column={column} title="Rent" category="rent" providers={current.rent} link={current.link} directLinks={directLinks} officialLinks={official} country={country} />
        <ProviderRow key={`${country}-buy`} enterDelay={picked ? 140 : undefined} column={column} title="Buy" category="buy" providers={current.buy} link={current.link} directLinks={directLinks} officialLinks={official} country={country} />
        <OfficialRow key={`${country}-official`} enterDelay={picked ? 175 : undefined} column={column} services={officialExtra} />
      </>
    ) : (
      <>
        <div key={`${country}-none`} className={picked ? "wtw-row-in" : undefined} style={{ marginTop: column ? 0 : "10px", fontSize: "12px", color: "rgba(255,255,255,0.45)" }}>
          Not listed for this country.
        </div>
        <OfficialRow key={`${country}-official`} enterDelay={picked ? 35 : undefined} column={column} services={officialExtra} />
      </>
    );

  // TMDB's terms require crediting JustWatch wherever its watch-provider
  // data is shown.
  const credit = (
    <div style={{ marginTop: "12px", display: "flex", justifyContent: "flex-end", alignItems: "center" }}>
      <span style={{ fontSize: "10px", color: "rgba(255,255,255,0.35)" }}>
        Powered by{" "}
        <a
          href="https://www.justwatch.com"
          target="_blank"
          rel="noopener noreferrer"
          style={{ color: "rgba(255,255,255,0.55)", textDecoration: "underline", textUnderlineOffset: "2px" }}
        >
          JustWatch
        </a>
        {" "}· via TMDB
        {directLinks && directLinks.length > 0 && (
          <>
            {" "}· links by{" "}
            <a
              href="https://www.movieofthenight.com/about/api"
              target="_blank"
              rel="noopener noreferrer"
              style={{ color: "rgba(255,255,255,0.55)", textDecoration: "underline", textUnderlineOffset: "2px" }}
            >
              Movie of the Night
            </a>
          </>
        )}
        {usesAniList && (
          <>
            {" "}· anime links by{" "}
            <a
              href="https://anilist.co"
              target="_blank"
              rel="noopener noreferrer"
              style={{ color: "rgba(255,255,255,0.55)", textDecoration: "underline", textUnderlineOffset: "2px" }}
            >
              AniList
            </a>
          </>
        )}
      </span>
    </div>
  );

  if (layout === "columns") {
    // Desktop strip: country | Stream | Rent | Buy, always one row. Each
    // column is as wide as its icons on one line; when the row runs out of
    // room the columns narrow and wrap their own icons (a whole column
    // dropping to a new line left its divider dangling at the left edge).
    return (
      <div style={panelCardStyle}>
        <div style={{ display: "flex", alignItems: "flex-start", columnGap: "24px" }}>
          <div style={{ flex: "0 0 auto", display: "flex", flexDirection: "column", alignItems: "flex-start", gap: "8px" }}>
            <span style={{ fontSize: "10px", fontWeight: 700, color: "rgba(255,255,255,0.5)", textTransform: "uppercase", letterSpacing: "0.07em" }}>Available in</span>
            {countryControl}
          </div>
          {rows(true)}
        </div>
        {credit}
      </div>
    );
  }

  return (
    <div style={panelCardStyle}>
      {/* Country selector row — compact: no verbose label, just flag+name+chevron */}
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "10px" }}>
        <span style={{ fontSize: "11px", color: "rgba(255,255,255,0.4)", letterSpacing: "0.02em" }}>Available in</span>
        {countryControl}
      </div>
      {rows(false)}
      {credit}
    </div>
  );
}

export { REGION_TO_COUNTRY };
