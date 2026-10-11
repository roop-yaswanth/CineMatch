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
 * the answer. A month is asked only from people turning 18 around now.
 * Nothing is sent to the server; only the outcome is kept on this device.
 */
export default function AgeScreen({ blocked }: { blocked: boolean }) {
  const yearId = useId();
  const monthId = useId();
  const [year, setYear] = useState("");
  const [month, setMonth] = useState("");
  const thisYear = new Date().getFullYear();
  const years = Array.from({ length: 101 }, (_, i) => thisYear - i);

  const y = year ? Number(year) : null;
  const m = month ? Number(month) : null;
  const verdict = y == null ? null : checkAge(y, m);
  const needsMonth = verdict === "need-month";
  const ready = verdict === "adult" || verdict === "minor";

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
      <p className="age-screen-title">Before you sign in</p>
      <div className="age-screen-row">
        <label htmlFor={yearId} className="sr-only">Year of birth</label>
        <select
          id={yearId}
          className="age-screen-select"
          value={year}
          onChange={(e) => { setYear(e.target.value); setMonth(""); }}
          required
        >
          <option value="" disabled>Year of birth</option>
          {years.map((yr) => (
            <option key={yr} value={yr}>{yr}</option>
          ))}
        </select>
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
      <button type="submit" className="btn btn-primary age-screen-submit" disabled={!ready}>
        Continue
      </button>
      <p className="age-screen-note">
        We only keep whether you meet the age requirement, never your birth date.
      </p>
    </form>
  );
}
