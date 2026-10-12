"use client";

import { useId, useState } from "react";
import { checkAge, recordAgeScreen, MIN_AGE } from "@/lib/privacy";

const MONTHS = [
  "January", "February", "March", "April", "May", "June",
  "July", "August", "September", "October", "November", "December",
];

/**
 * Neutral age screen shown before sign-in (FTC COPPA guidance): it asks for
 * a birth year with no default and doesn't reveal the cutoff until after
 * the answer. The year is typed (four digits, numeric keypad on phones);
 * a month is asked only from people turning 18 around now.
 * Nothing is sent to the server; only the outcome is kept on this device.
 */
export default function AgeScreen({ blocked }: { blocked: boolean }) {
  const yearId = useId();
  const monthId = useId();
  const hintId = useId();
  const [year, setYear] = useState("");
  const [month, setMonth] = useState("");
  const thisYear = new Date().getFullYear();

  // Only a plausible four-digit year counts as an answer.
  const y = /^\d{4}$/.test(year) ? Number(year) : null;
  const validYear = y != null && y <= thisYear && y >= thisYear - 120;
  const m = month ? Number(month) : null;
  const verdict = validYear && y != null ? checkAge(y, m) : null;
  const needsMonth = verdict === "need-month";
  const ready = verdict === "adult" || verdict === "minor";
  const showYearError = year.length === 4 && !validYear;

  if (blocked) {
    return (
      <div className="age-screen" role="status">
        <p className="age-screen-title">CineMatch isn&rsquo;t available yet</p>
        <p className="age-screen-note">
          You need to be {MIN_AGE} or older to create an account.
        </p>
      </div>
    );
  }

  return (
    <form
      className="age-screen"
      onSubmit={(e) => {
        e.preventDefault();
        if (!ready || y == null) return;
        recordAgeScreen(verdict, y, m);
      }}
    >
      <label htmlFor={yearId} className="age-screen-title">What year were you born?</label>
      <div className="age-screen-row">
        <input
          id={yearId}
          className="age-screen-select age-screen-input"
          type="text"
          inputMode="numeric"
          autoComplete="bday-year"
          pattern="[0-9]{4}"
          maxLength={4}
          placeholder="YYYY"
          value={year}
          onChange={(e) => {
            setYear(e.target.value.replace(/\D/g, "").slice(0, 4));
            setMonth("");
          }}
          aria-invalid={showYearError || undefined}
          aria-describedby={showYearError ? hintId : undefined}
          required
        />
        {needsMonth && (
          <>
            <label htmlFor={monthId} className="sr-only">Month of birth</label>
            <select
              id={monthId}
              className="age-screen-select"
              value={month}
              onChange={(e) => setMonth(e.target.value)}
              required
            >
              <option value="" disabled>Month</option>
              {MONTHS.map((name, i) => (
                <option key={name} value={i + 1}>{name}</option>
              ))}
            </select>
          </>
        )}
      </div>
      {showYearError && (
        <p id={hintId} className="age-screen-error" role="alert">Enter a valid year, like 1995.</p>
      )}
      <button type="submit" className="btn btn-primary age-screen-submit" disabled={!ready}>
        Continue
      </button>
      <p className="age-screen-note">
        We only keep whether you meet the age requirement, never your birth date.
      </p>
    </form>
  );
}
