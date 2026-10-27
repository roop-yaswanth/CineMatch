import { test } from "node:test";
import assert from "node:assert/strict";
import { readTvmazeEpisode, tvmazeNextView, type TvmazeNext } from "@/lib/tvmaze-core";

test("readTvmazeEpisode keeps only well-formed episodes", () => {
  const ep = readTvmazeEpisode(
    { season: 2, number: 5, name: "The Heist", airdate: "2026-11-02", airstamp: "2026-11-03T02:00:00+00:00" },
    ["Sunday"],
    "https://www.tvmaze.com/episodes/1"
  );
  assert.deepEqual(ep, {
    season: 2,
    number: 5,
    name: "The Heist",
    airdate: "2026-11-02",
    airingAt: Date.UTC(2026, 10, 3, 2) / 1000,
    weekly: true,
    url: "https://www.tvmaze.com/episodes/1",
  });
  assert.equal(readTvmazeEpisode(null, [], null), null);
  assert.equal(readTvmazeEpisode({ season: 0, number: 1, airdate: "2026-11-02", airstamp: "2026-11-03T02:00:00Z" }, [], null), null);
  assert.equal(readTvmazeEpisode({ season: 1, number: 1, airdate: "Nov 2", airstamp: "2026-11-03T02:00:00Z" }, [], null), null);
  assert.equal(readTvmazeEpisode({ season: 1, number: 1, airdate: "2026-11-02", airstamp: "soon" }, [], null), null);
  // Placeholder names and foreign URLs are dropped, not the episode.
  const tba = readTvmazeEpisode({ season: 1, number: 1, name: "TBA", airdate: "2026-11-02", airstamp: "2026-11-03T02:00:00Z" }, ["Monday", "Tuesday"], "https://evil.example/");
  assert.equal(tba?.name, null);
  assert.equal(tba?.url, null);
  assert.equal(tba?.weekly, false);
});

const tm: TvmazeNext = {
  season: 2,
  number: 5,
  name: "The Heist",
  airdate: "2026-11-02",
  airingAt: Date.UTC(2026, 10, 3, 2) / 1000,
  weekly: false,
  url: null,
};
const now = Date.UTC(2026, 9, 27) / 1000;

test("tvmazeNextView shows TVmaze's time only when it agrees with TMDB", () => {
  // Same episode.
  const view = tvmazeNextView(tm, { season_number: 2, episode_number: 5, air_date: "2026-11-02", name: "TMDB name" }, null, now);
  assert.equal(view?.label, "S2 · E5");
  assert.equal(view?.name, "TMDB name");
  // Different S·E but the same air day: TMDB's numbering wins.
  assert.equal(tvmazeNextView(tm, { season_number: 3, episode_number: 1, air_date: "2026-11-03" }, null, now)?.label, "S3 · E1");
  // Disagrees on both episode and day.
  assert.equal(tvmazeNextView(tm, { season_number: 3, episode_number: 1, air_date: "2026-12-01" }, null, now), null);
  // In the past.
  assert.equal(tvmazeNextView(tm, null, null, tm.airingAt + 1), null);
  // No TMDB next: must come after TMDB's last aired episode.
  assert.ok(tvmazeNextView(tm, null, { season_number: 2, episode_number: 4, air_date: null }, now));
  assert.equal(tvmazeNextView(tm, null, { season_number: 2, episode_number: 5, air_date: null }, now), null);
});
