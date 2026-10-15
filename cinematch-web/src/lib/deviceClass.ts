/**
 * Rough "is this a low-end device?" from what browsers expose, used to trim
 * memory-hungry extras (background trailer players, 4K backdrops) without
 * touching the look of the app.
 *
 * - `navigator.deviceMemory` (Chromium only) is the RAM in GB, rounded and
 *   capped at 8: 4 or less is a budget machine.
 * - `navigator.hardwareConcurrency` (all browsers) is the logical core
 *   count: 4 or fewer cores is a slow CPU for hidden video players.
 * Safari/Firefox don't report memory, so they are judged by cores alone.
 * False on the server.
 */
export function isLowEndDevice(): boolean {
  if (typeof navigator === "undefined") return false;
  const memory = (navigator as Navigator & { deviceMemory?: number }).deviceMemory;
  const cores = navigator.hardwareConcurrency;
  return (typeof memory === "number" && memory > 0 && memory <= 4) || (typeof cores === "number" && cores > 0 && cores <= 4);
}
