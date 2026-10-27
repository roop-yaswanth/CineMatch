import { test } from "node:test";
import assert from "node:assert/strict";
import {
  normalizeTitle,
  titleAgreement,
  isGenericEpisodeName,
  safeHttpsUrl,
  safeAniImage,
  safeYoutubeId,
  looksLikeAnime,
  formatCountdown,
  pickRoot,
  toTmdbShowForMatch,
  countsVerified,
  type AniCandidate,
} from "@/lib/anilist-core";

test("normalizeTitle folds case, accents, punctuation and roman numerals", () => {
  assert.equal(normalizeTitle("Héros: The Series"), "heros the series");
  assert.equal(normalizeTitle("Ｆｕｌｌ－Ｗｉｄｔｈ"), "full width");
  assert.equal(normalizeTitle("Psychic 100 II"), "psychic 100 2");
  assert.equal(normalizeTitle("Cat x Dog"), "cat x dog");
  assert.equal(normalizeTitle("Hana-sama: Love Is War"), normalizeTitle("hana sama love is war"));
  assert.equal(normalizeTitle("!!!"), "");
});

test("titleAgreement: equal is 1, different part numbers are 0", () => {
  assert.equal(titleAgreement("The Beginning!", "the beginning"), 1);
  assert.equal(titleAgreement("Part 2", "Part 3"), 0);
  const partial = titleAgreement("The Final Battle", "Final Battle Begins");
  assert.ok(partial > 0 && partial < 1);
  assert.equal(titleAgreement("", "anything"), 0);
});

test("isGenericEpisodeName spots placeholder names", () => {
  assert.ok(isGenericEpisodeName("Episode 12"));
  assert.ok(isGenericEpisodeName("第12話"));
  assert.ok(isGenericEpisodeName(""));
  assert.ok(!isGenericEpisodeName("The Boy Who Cried Wolf"));
});

test("URL and id guards reject unsafe input", () => {
  assert.equal(safeHttpsUrl("http://example.com/a"), "https://example.com/a");
  assert.equal(safeHttpsUrl("javascript:alert(1)"), null);
  assert.equal(safeHttpsUrl("not a url"), null);
  assert.equal(safeHttpsUrl(42), null);
  assert.equal(safeAniImage("https://s4.anilist.co/file/x.jpg"), "https://s4.anilist.co/file/x.jpg");
  assert.equal(safeAniImage("https://evil.example/s4.anilist.co/x.jpg"), null);
  assert.equal(safeYoutubeId("abcDEF_12-x", "YouTube"), "abcDEF_12-x");
  assert.equal(safeYoutubeId("abcDEF_12-x", "vimeo"), null);
  assert.equal(safeYoutubeId("short", "youtube"), null);
});

test("looksLikeAnime needs Animation plus an East Asian origin or language", () => {
  assert.ok(looksLikeAnime({ genres: ["Animation"], origin_country: ["JP"], original_language: "ja" }));
  assert.ok(looksLikeAnime({ genres: ["Animation"], origin_country: [], original_language: "ko" }));
  assert.ok(!looksLikeAnime({ genres: ["Animation"], origin_country: ["US"], original_language: "en" }));
  assert.ok(!looksLikeAnime({ genres: ["Drama"], origin_country: ["JP"], original_language: "ja" }));
});

test("formatCountdown", () => {
  assert.equal(formatCountdown(0), "now");
  assert.equal(formatCountdown(30), "in 1m");
  assert.equal(formatCountdown(3 * 3600 + 12 * 60), "in 3h 12m");
  assert.equal(formatCountdown(2 * 86400 + 4 * 3600), "in 2d 4h");
});

const cand = (over: Partial<AniCandidate>): AniCandidate => ({
  id: 1,
  title: { romaji: "Kyojin no Kabe", english: "Giant Wall", native: null },
  synonyms: null,
  format: "TV",
  status: "FINISHED",
  episodes: 25,
  popularity: 1000,
  isAdult: false,
  countryOfOrigin: "JP",
  startDate: { year: 2013, month: 4, day: 7 },
  nextAiringEpisode: null,
  relations: null,
  ...over,
});

test("pickRoot requires title, premiere, format and country to agree", () => {
  const tmdb = toTmdbShowForMatch(
    {
      name: "Giant Wall",
      original_name: "巨人の壁",
      first_air_date: "2013-04-07",
      origin_country: ["JP"],
      original_language: "ja",
      seasons: [
        { season_number: 0, episode_count: 5 },
        { season_number: 1, episode_count: 25 },
      ],
      last_episode_to_air: { season_number: 1, episode_number: 25, air_date: "2013-09-28" },
    },
    null
  );
  assert.equal(tmdb.total, 25);
  assert.equal(tmdb.airedAbs, 25);

  const right = cand({ id: 1 });
  assert.equal(pickRoot([right], tmdb)?.id, 1);
  // Each guard alone rules a candidate out.
  assert.equal(pickRoot([cand({ format: "MOVIE" })], tmdb), null);
  assert.equal(pickRoot([cand({ countryOfOrigin: "CN" })], tmdb), null);
  assert.equal(pickRoot([cand({ isAdult: true })], tmdb), null);
  assert.equal(pickRoot([cand({ startDate: { year: 2014, month: 1, day: 1 } })], tmdb), null);
  assert.equal(pickRoot([cand({ title: { romaji: "Other Show", english: null, native: null } })], tmdb), null);
  // Several matches: the closest premiere wins.
  const late = cand({ id: 2, startDate: { year: 2013, month: 5, day: 1 }, popularity: 99999 });
  assert.equal(pickRoot([late, right], tmdb)?.id, 1);
});

test("countsVerified accepts equal counts and a schedule-explained one-episode gap", () => {
  const tmdb = { airedAbs: 12, lastAirDate: "2026-10-20", nextAirDate: "2026-10-27" };
  const now = Date.UTC(2026, 9, 21) / 1000;
  assert.ok(countsVerified([{ aired: 12, status: "RELEASING" }], tmdb, null, now));
  // TMDB one ahead, AniList's next airing on TMDB's last air day.
  const lastDay = Date.UTC(2026, 9, 20) / 1000;
  assert.ok(countsVerified([{ aired: 11, status: "RELEASING" }], tmdb, lastDay + 3600, now));
  assert.ok(!countsVerified([{ aired: 11, status: "RELEASING" }], tmdb, lastDay + 10 * 86400, now));
  assert.ok(!countsVerified([{ aired: 10, status: "RELEASING" }], tmdb, lastDay, now));
  assert.ok(!countsVerified([{ aired: 0, status: null }], { ...tmdb, airedAbs: 0 }, null, now));
});
