import { test } from "node:test";
import assert from "node:assert/strict";
import type { HistoryItem } from "../src/lib/api";
import { deriveTaste } from "../src/lib/taste";

let nextId = 1;
const rated = (rating: string, genre: string, language = "en", n = 1): HistoryItem[] =>
  Array.from({ length: n }, () => {
    const id = nextId++;
    return {
      tmdb_id: id,
      title: `Film ${id}`,
      rating,
      context: "recommendation" as const,
      primary_genre: genre,
      original_language: language,
    };
  });

test("deriveTaste ranks genres by loves and likes", () => {
  const taste = deriveTaste([...rated("love", "Thriller", "en", 2), ...rated("like", "Comedy", "en", 2), ...rated("like", "Horror")]);
  assert.deepEqual(taste.topGenres, ["Thriller", "Comedy"]); // one like is not a favourite
  assert.deepEqual(taste.avoidGenres, []);
});

test("dislikes count against a genre the user also likes", () => {
  // Two likes and two dislikes: split, so not a favourite, and not avoided either.
  const split = deriveTaste([...rated("like", "Drama", "en", 2), ...rated("dislike", "Drama", "en", 2)]);
  assert.deepEqual(split.topGenres, []);
  assert.deepEqual(split.avoidGenres, []);

  // A loved genre survives one miss.
  const fan = deriveTaste([...rated("love", "Drama", "en", 2), ...rated("dislike", "Drama")]);
  assert.deepEqual(fan.topGenres, ["Drama"]);
  assert.deepEqual(fan.avoidGenres, []);
});

test("a genre is avoided only on repeated dislikes that outweigh the likes", () => {
  assert.deepEqual(deriveTaste(rated("dislike", "Horror")).avoidGenres, [], "one dislike is about the film");
  const taste = deriveTaste([
    ...rated("dislike", "Horror", "en", 4),
    ...rated("dislike", "Romance", "en", 2),
    ...rated("like", "Horror"),
    ...rated("skip", "Western", "en", 5),
  ]);
  assert.deepEqual(taste.avoidGenres, ["Horror", "Romance"], "most disliked first");
  assert.ok(!taste.avoidGenres.includes("Western"), "skips are not dislikes");
});

test("dislikes count against a language, and never enter the 'like' list", () => {
  const taste = deriveTaste([...rated("like", "Drama", "ko", 2), ...rated("dislike", "Action", "ko", 1), ...rated("love", "Drama", "te", 1)]);
  assert.deepEqual(taste.topLanguages, ["te"]); // ko nets 1, below the cut
  assert.ok(taste.rated.every((r) => r.title), "rated has titles");
  assert.equal(taste.rated.length, 3, "only the loved and liked titles");
});

test("affinity is the spread of what the user rates up", () => {
  const year = new Date().getFullYear();
  const withYear = (items: HistoryItem[], y: number) => items.map((h) => ({ ...h, year: y }));
  const taste = deriveTaste([
    ...withYear(rated("love", "Thriller", "en", 2), year),
    ...withYear(rated("like", "Drama", "ko", 2), 1995),
    ...withYear(rated("dislike", "Drama", "ko", 3), 2010),
  ]);
  const a = taste.affinity!;
  assert.equal(a.positives, 4);
  assert.deepEqual(a.genres, { Thriller: 1 }, "drama nets below zero: no share");
  assert.deepEqual(a.languages, { en: 1 });
  assert.equal(a.recent, 4 / 6);
  assert.equal(a.classic, 2 / 6);
});
