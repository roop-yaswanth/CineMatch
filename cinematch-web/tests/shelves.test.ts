import assert from "node:assert/strict";
import { test } from "node:test";

import { buildShelves, type StackLike } from "../src/components/dashboard/shelves";
import type { Recommendation, RecommendationPreferences } from "../src/lib/api";
import type { TasteSignals } from "../src/lib/taste";

const YEAR = new Date().getFullYear();

const prefs: RecommendationPreferences = {
  languages: ["en"],
  genres: [],
  semantic_index: "tmdb",
  include_classics: false,
  age_group: "25-34",
  region: "US",
};

/** Deterministic pseudo-random in [0,1). */
function rng(seed: number) {
  let s = seed >>> 0;
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 2 ** 32);
}

function movie(id: number, over: Partial<Recommendation> = {}): Recommendation {
  return {
    id,
    tmdb_id: id,
    title: `Film ${id}`,
    year: 2010,
    original_language: "en",
    genres: ["Drama"],
    primary_genre: "Drama",
    imdb_rating: 7,
    imdb_votes: 200_000,
    popularity: 10,
    ...over,
  };
}

/** A varied English pool: years, genres, ratings and vote counts all spread. */
function pool(n: number, seed = 1): Recommendation[] {
  const r = rng(seed);
  const genres = ["Drama", "Comedy", "Thriller", "Science Fiction"];
  return Array.from({ length: n }, (_, i) => {
    const g = genres[Math.floor(r() * genres.length)];
    return movie(i + 1, {
      year: YEAR - Math.floor(r() * 12),
      genres: [g],
      primary_genre: g,
      imdb_rating: Math.round((6 + r() * 3) * 10) / 10,
      imdb_votes: Math.floor(10 ** (2.2 + r() * 3.6)),
      score: r(),
    });
  });
}

const stacksOf = (english: Recommendation[]): StackLike[] => [
  { id: "hollywood", label: "Hollywood", subtitle: "", movies: english },
];

const shelfById = (shelves: ReturnType<typeof buildShelves>["shelves"], id: string) => shelves.find((s) => s.id === id);

test("no title appears on two rails, whatever the pool", () => {
  for (let seed = 1; seed <= 25; seed++) {
    const { heroMovies, shelves } = buildShelves(stacksOf(pool(400, seed)), prefs);
    const seen = new Map<number, string>();
    for (const m of heroMovies) seen.set(m.id, "hero");
    for (const s of shelves) {
      for (const m of s.movies) {
        assert.equal(seen.get(m.id), undefined, `seed ${seed}: ${m.id} is on ${seen.get(m.id)} and ${s.id}`);
        seen.set(m.id, s.id);
      }
    }
  }
});

test("See all opens with exactly the cards the rail shows", () => {
  for (let seed = 1; seed <= 25; seed++) {
    const { shelves } = buildShelves(stacksOf(pool(400, seed)), prefs);
    for (const s of shelves) {
      if (!s.fullMovies) continue;
      assert.deepEqual(
        s.fullMovies.slice(0, s.movies.length).map((m) => m.id),
        s.movies.map((m) => m.id),
        `seed ${seed}: ${s.id}`
      );
    }
  }
});

test("Hidden Gems leads with well-supported ratings, not with the most-voted or the flukes", () => {
  const filler = Array.from({ length: 150 }, (_, i) =>
    movie(1000 + i, { imdb_rating: 7.4, imdb_votes: 400_000 + i, genres: ["Comedy"], primary_genre: "Comedy" })
  );
  // Spread over genres too rare (< 10 titles) to earn a genre rail of their own.
  const rare = ["Western", "War", "History", "Mystery", "Fantasy"];
  const gems = [
    movie(1, { imdb_rating: 9.3, imdb_votes: 110 }), // a fluke: tiny sample
    movie(2, { imdb_rating: 8.4, imdb_votes: 4_000 }), // the real gem
    movie(3, { imdb_rating: 7.0, imdb_votes: 44_000 }), // most voted in the window, middling
    ...Array.from({ length: 12 }, (_, i) => movie(10 + i, { imdb_rating: 7.0, imdb_votes: 3_000 + i })),
  ].map((m, i) => ({ ...m, genres: [rare[i % rare.length]], primary_genre: rare[i % rare.length] }));
  const { shelves } = buildShelves(stacksOf([...filler, ...gems]), prefs);
  const rail = shelfById(shelves, "gems");
  assert.ok(rail, "gems rail exists");
  const order = rail.movies.map((m) => m.id);
  assert.equal(order[0], 2, "the well-supported 8.4 leads");
  assert.ok(order.indexOf(2) < order.indexOf(3), "ahead of the most-voted middling title");
  assert.ok(order.indexOf(2) < order.indexOf(1), "ahead of the 110-vote 9.3");
});

test("Fresh & Buzzing shows its hits newest first", () => {
  const old = Array.from({ length: 150 }, (_, i) => movie(1000 + i, { year: 2005, imdb_votes: 300_000 }));
  const fresh = Array.from({ length: 40 }, (_, i) =>
    // Older releases get the bigger vote counts, as they do in practice.
    // Rated just under the Top-10 floor and voted below the back catalogue,
    // so the earlier rails leave them for this one.
    movie(i + 1, { year: YEAR - (i % 3), imdb_rating: 6.9, imdb_votes: [20_000, 60_000, 150_000][i % 3] + i })
  );
  const { shelves } = buildShelves(stacksOf([...old, ...fresh]), prefs);
  const rail = shelfById(shelves, "fresh");
  assert.ok(rail, "fresh rail exists");
  const lead = rail.movies.slice(0, 15).map((m) => Number(m.year));
  assert.ok(new Set(lead).size > 1, "the lead spans more than one year");
  assert.deepEqual(lead, [...lead].sort((a, b) => b - a), `lead years descend: ${lead.join(",")}`);
});

test("genre rails follow the user's rated genres before pool frequency", () => {
  const mk = (from: number, n: number, g: string) =>
    Array.from({ length: n }, (_, i) => movie(from + i, { genres: [g], primary_genre: g, year: 2005 }));
  const english = [...mk(1, 200, "Drama"), ...mk(1000, 120, "Comedy"), ...mk(2000, 90, "Thriller"), ...mk(3000, 40, "Western")];
  const titleOf = (id: string, taste: TasteSignals | null) =>
    shelfById(buildShelves(stacksOf(english), prefs, null, undefined, [], taste).shelves, id);

  // No history: the most common genre, and no claim about the user.
  const cold = titleOf("genre-0", null);
  assert.equal(cold?.title, "Powerful Dramas");
  assert.equal(cold?.eyebrow, undefined);

  // A Western fan gets a Western rail first, although it is the rarest genre in the pool.
  const taste: TasteSignals = { topGenres: ["Western"], topLanguages: [], avoidGenres: [], rated: [] };
  const warm = titleOf("genre-0", taste);
  assert.equal(warm?.title, "Outlaws & Open Plains");
  assert.equal(warm?.eyebrow, "Because you're into it");
  assert.equal(titleOf("genre-1", taste)?.eyebrow, undefined);

  // Someone who keeps turning dramas down gets other genres first, although
  // Drama is the most common genre in the pool.
  const noDrama: TasteSignals = { topGenres: [], topLanguages: [], avoidGenres: ["Drama"], rated: [] };
  const railTitles = ["genre-0", "genre-1", "genre-2"].map((id) => titleOf(id, noDrama)?.title);
  assert.ok(!railTitles.includes("Powerful Dramas"), `no drama rail: ${railTitles.join(" | ")}`);
  assert.equal(railTitles.filter(Boolean).length, 3, "still three genre rails");
});

test("browse rails climb towards what the user rates up, and only then", () => {
  const mk = (from: number, n: number, over: Partial<Recommendation>) =>
    Array.from({ length: n }, (_, i) => movie(from + i, { year: 2005, ...over }));
  const english = [
    ...mk(1, 200, { genres: ["Drama"], primary_genre: "Drama" }),
    ...mk(1000, 120, { genres: ["Comedy"], primary_genre: "Comedy" }),
    ...mk(2000, 90, { genres: ["Thriller"], primary_genre: "Thriller" }),
    ...mk(3000, 60, { genres: ["Thriller"], primary_genre: "Thriller", year: YEAR }),
  ];
  const idsFor = (taste: TasteSignals | null) =>
    buildShelves(stacksOf(english), prefs, null, undefined, [], taste).shelves.map((sh) => sh.id);
  const base: TasteSignals = { topGenres: [], topLanguages: [], avoidGenres: [], rated: [] };
  const affinity = { positives: 8, genres: {}, languages: {}, recent: 0, classic: 0 };

  const cold = idsFor(null);
  assert.ok(cold.indexOf("hollywood") < cold.indexOf("fresh"), `default order: ${cold.join(",")}`);
  assert.deepEqual(idsFor(base), cold, "no affinity, no change");
  assert.deepEqual(idsFor({ ...base, affinity: { ...affinity, positives: 3, recent: 1 } }), cold, "too few ratings, no change");

  // Someone who rates up new releases gets Fresh above the language rail.
  const fresh = idsFor({ ...base, affinity: { ...affinity, recent: 0.8 } });
  assert.ok(fresh.indexOf("fresh") < fresh.indexOf("hollywood"), `fresh climbs: ${fresh.join(",")}`);
  assert.deepEqual([...fresh].sort(), [...cold].sort(), "same rails, only reordered");
  assert.equal(fresh[0], cold[0], "the Top 10 stays first");
});
