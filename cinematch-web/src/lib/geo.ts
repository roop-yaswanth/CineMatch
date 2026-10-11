/**
 * Countries where CineMatch is not offered.
 *
 * - CN: PIPL (Art. 3, 38-40) applies to services offered to people in China
 *   and requires a CAC security assessment, standard contract or
 *   certification plus separate consent before personal data leaves China.
 * - RU: Federal Law 152-FZ (Art. 18(5)) requires Russian citizens' personal
 *   data to be recorded and stored first in databases located in Russia.
 *
 * CineMatch stores data with US providers (MongoDB Atlas, Hugging Face,
 * Vercel) and signs people in with Google, which is itself blocked or
 * restricted in both countries, so it can't meet either rule. Not offering
 * the service there (and saying so in the Terms) keeps it out of scope.
 *
 * The country comes from Vercel's edge (`x-vercel-ip-country`); it is absent
 * in local dev, so nothing is blocked there.
 */
export const BLOCKED_COUNTRIES = new Set(["CN", "RU"]);

export function isBlockedCountry(country: string | null | undefined): boolean {
  return !!country && BLOCKED_COUNTRIES.has(country.toUpperCase());
}
