"use client";

import { useCallback, useState } from "react";
import dynamic from "next/dynamic";

import { useSession } from "@/context/SessionContext";
import { apiRecommendationAction, invalidateHistoryCache } from "@/lib/api";
import { closeShow, openShow, useOpenShow } from "@/lib/tv";
import type { DetailMovie } from "@/components/modals/MovieDetailModal";

// Loaded on first use only: most visits never open a show.
const TvDetailModal = dynamic(() => import("@/components/tv/TvDetailModal"), { ssr: false });
const MovieDetailModal = dynamic(() => import("@/components/modals/MovieDetailModal"), { ssr: false });

/** Above any page's movie modal (100) and person overlay (1100). */
const Z = 1200;

/**
 * The app's one show page. Any screen opens it with `openShow()` (via
 * `openShowOrTmdb` / `showLinkProps` in lib/tv), so search results, people
 * pages and the person overlay inside a movie all share it.
 *
 * A film picked from a cast member's credits opens here too. It sits in the
 * same layer, hidden while a show is open, so closing a show opened from
 * that film's cast returns to the film.
 */
export default function ShowViewer() {
  const seed = useOpenShow();
  const { session } = useSession();
  const [movie, setMovie] = useState<DetailMovie | null>(null);
  const [loaded, setLoaded] = useState(false);
  if (seed && !loaded) setLoaded(true);

  const handleAction = useCallback(
    async (action: "love" | "like" | "dislike" | "watchlist" | "skip" | "remove" | "remove_rating" | "remove_watchlist") => {
      if (!session || !movie) return;
      try {
        await apiRecommendationAction(session.session_id, movie.tmdb_id ?? movie.id, action);
        invalidateHistoryCache(session.session_id);
      } catch {
        /* ignore: the modal already reflected the choice */
      }
    },
    [session, movie]
  );

  if (!loaded || !session) return null;
  const region = session.profile?.region ?? null;

  return (
    <>
      <TvDetailModal
        seed={seed}
        onClose={closeShow}
        onSelectShow={openShow}
        onSelectMovie={(m) => {
          setMovie(m);
          closeShow();
        }}
        userRegion={region}
        zIndex={Z}
      />
      {movie && (
        <MovieDetailModal
          isOpen={!seed}
          movie={movie}
          onClose={() => setMovie(null)}
          onMovieSelect={setMovie}
          onAction={handleAction}
          sessionId={session.session_id}
          userRegion={region}
          zIndex={Z}
        />
      )}
    </>
  );
}
