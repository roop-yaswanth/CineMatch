"use client";

/**
 * Compact filter dropdown pill (Explore, Likes/Watchlist).
 *
 * The visible pill is 12.5px; the real <select> sits invisibly on top at
 * 16px — iOS zooms the whole page when a control under 16px is focused,
 * which shifted fixed UI like the bottom nav out of view. Tapping still
 * opens the platform's native picker.
 *
 * Unfiltered pills show the dimension ("Language") rather than "All
 * Languages": it reads as "tap to filter" and fits a phone row.
 * `alwaysShowValue` is for view switches whose value IS the label
 * (e.g. "Watchlist" / "Loved").
 */
export default function FilterPill({
  value,
  onChange,
  options,
  active,
  ariaLabel,
  alwaysShowValue = false,
}: {
  value: string;
  onChange: (v: string) => void;
  options: Array<{ value: string; label: string }>;
  active?: boolean;
  ariaLabel: string;
  alwaysShowValue?: boolean;
}) {
  const isActive = active ?? (value !== "" && value !== options[0]?.value);
  const selectedLabel = options.find((o) => o.value === value)?.label;
  const current = (alwaysShowValue || isActive) ? selectedLabel ?? ariaLabel : ariaLabel;
  return (
    <span className="filter-pill" data-active={isActive ? "true" : undefined}>
      <span className="filter-pill-label" aria-hidden="true">{current}</span>
      <svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
        <polyline points="6 9 12 15 18 9" />
      </svg>
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="filter-pill-native"
        aria-label={ariaLabel}
      >
        {options.map((o) => (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ))}
      </select>
    </span>
  );
}
