import { test } from "node:test";
import assert from "node:assert/strict";
import {
  emptyExtras,
  mergeExtras,
  hasAnyExtras,
  sparqlTmdbLiteral,
  pickSeries,
  readAwardWinners,
  buildAwardIndex,
  isAwardKey,
  type FilmExtras,
} from "@/lib/film-extras-core";

test("mergeExtras: MDBList money wins, scores borrow Wikidata links", () => {
  assert.equal(mergeExtras(null, null), null);
  assert.equal(mergeExtras(emptyExtras(), emptyExtras()), null);
  const scores: FilmExtras = {
    ...emptyExtras(),
    scores: [{ source: "tomatoes", value: "94%", fresh: true, votes: 300, url: null }],
    boxOffice: { amount: 1_000_000, currency: "USD" },
  };
  const facts: FilmExtras = {
    ...emptyExtras(),
    boxOffice: { amount: 5, currency: "USD" },
    budget: { amount: 200, currency: "USD" },
    links: [{ site: "rottentomatoes", label: "Critics", url: "https://critics.example/m/x" }],
  };
  const m = mergeExtras(scores, facts);
  assert.ok(m && hasAnyExtras(m));
  assert.equal(m.boxOffice?.amount, 1_000_000);
  assert.equal(m.budget?.amount, 200);
  assert.equal(m.scores[0].url, "https://critics.example/m/x");
});

test("sparqlTmdbLiteral only lets positive integers into a query", () => {
  assert.equal(sparqlTmdbLiteral(603), '"603"');
  for (const bad of [0, -1, 1.5, NaN, Number.MAX_SAFE_INTEGER + 2]) {
    assert.throws(() => sparqlTmdbLiteral(bad));
  }
});

test("pickSeries prefers the series named like the film, then the smallest", () => {
  const sizes = new Map([
    ["Q1", 3],
    ["Q2", 35],
    ["Q3", 1],
    ["Q4", 5],
  ]);
  const cands = [
    { qid: "Q2", name: "Shared Hero Universe", ordered: true },
    { qid: "Q1", name: "Steel Hawk trilogy", ordered: false },
    { qid: "Q3", name: "One-off", ordered: true },
  ];
  assert.equal(pickSeries(cands, sizes, "Steel Hawk 2")?.qid, "Q1");
  // Unnamed: the numbered one before the smaller one.
  assert.equal(pickSeries([{ qid: "Q4", name: "A", ordered: false }, { qid: "Q2", name: "B", ordered: true }], sizes, "Zzz")?.qid, "Q2");
  assert.equal(pickSeries([{ qid: "Q3", name: "One-off", ordered: true }], sizes, null), null);
});

test("readAwardWinners de-duplicates by TMDB id and sorts newest first", () => {
  const row = (tmdb: string, time?: string) => ({
    tmdb: { value: tmdb },
    ...(time ? { time: { value: time } } : {}),
  });
  const winners = readAwardWinners({
    results: { bindings: [row("100", "2001-03-25T00:00:00Z"), row("200", "2020-02-09T00:00:00Z"), row("100", "1999-01-01T00:00:00Z"), row("300"), row("abc"), row("0")] },
  });
  assert.deepEqual(winners, [
    { tmdbId: 200, awardYear: 2020 },
    { tmdbId: 100, awardYear: 1999 },
    { tmdbId: 300, awardYear: null },
  ]);
  assert.deepEqual(readAwardWinners(null), []);
});

test("buildAwardIndex keeps the highest-priority award per film", () => {
  assert.ok(isAwardKey("palme-dor"));
  assert.ok(!isAwardKey("toString"));
  const index = buildAwardIndex([
    { key: "palme-dor", winners: [{ tmdbId: 1, awardYear: 2019 }] },
    { key: "best-picture", winners: [{ tmdbId: 1, awardYear: 2020 }, { tmdbId: 2, awardYear: 2021 }] },
  ]);
  assert.deepEqual(index, {
    1: { award: "best-picture", year: 2020 },
    2: { award: "best-picture", year: 2021 },
  });
});
