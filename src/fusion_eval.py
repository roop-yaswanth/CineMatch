"""fusion_eval.py — offline evidence for the recommender's fusion weights.

The live scorer (cinematchproapi/recommender.py) ranks a candidate pool by

    w_sem * semantic_n + w_cf * cf_n + w_qual * quality_score
      + w_lang * language_fit + w_genre * genre_fit + recency

This script rebuilds the first three terms exactly as the backend does and
measures, on held-out MovieLens likes, which mix of them ranks best:

  * candidates  = strict catalogue's top 3,000 by quality_score, plus the
                  titles retrieved by semantic_retrieve_from_likes_rrf (the
                  1,000 nearest to each of the 24 most recent likes), minus
                  seen titles
  * semantic_n  = min-max of the reciprocal-rank-fused score over the
                  retrieved titles (0 elsewhere)
  * cf_n        = min-max of item_emb @ user_vec over titles with a MovieLens
                  id (0 elsewhere); user_vec = normalised mean of liked items
  * quality     = catalog.build_onboarding_catalog()'s quality_score

Not modelled (MovieLens users declare no language or genre preference):
language_fit, genre_fit, recency, the per-stack Bayesian credibility scaling,
dislikes, DPP reranking and the hit-led assembly. So the result says how to
split weight BETWEEN semantic, CF and quality; it says nothing about how much
weight those three should have against language and genre.

Protocol: 977 users with 10 held-out titles each (rated >= 4, absent from CF
training). "Cold" uses the user's 8 most recent likes, "warm" their 40 most
recent (the backend switches tiers at 15). Weights are chosen on half the
users and reported on the other half, with bootstrap 95% intervals and a
paired interval for the difference against the weights in production.

Usage:  python3 src/fusion_eval.py [--index /path/to/tmdb_bge_m3_flatip.faiss]
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
D = REPO / "models" / "xsimgcl"
K_EVAL = (10, 20)
RRF_K, MAX_RRF_QUERIES = 60, 24  # semantic.py
TIERS = {"cold3": 3, "cold": 8, "warm": 40}
# (sem, cf, qual) from recommender.py's generate_language_bucket, no genre
# selection. Only their ratio matters here.
PRODUCTION = {
    ("cold3", "english"): (0.43, 0.09, 0.27),
    ("cold", "english"): (0.43, 0.09, 0.27),
    ("warm", "english"): (0.23, 0.32, 0.18),
    ("cold3", "any"): (0.34, 0.23, 0.22),
    ("cold", "any"): (0.34, 0.23, 0.22),
    ("warm", "any"): (0.14, 0.48, 0.13),
}
# The split shipped in recommender.py: semantic / CF / quality at 24 / 62 / 14
# of their combined weight for the English tiers and the cold mixed tiers.
# Warm mixed-language tiers keep production's mix (no measurable gain).
_SPLIT = (0.24, 0.62, 0.14)
PROPOSED = {
    ("cold3", "english"): _SPLIT, ("cold", "english"): _SPLIT, ("warm", "english"): _SPLIT,
    ("cold3", "any"): _SPLIT, ("cold", "any"): _SPLIT,
    ("warm", "any"): (0.14, 0.48, 0.13),
}


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)


def minmax(x: np.ndarray) -> np.ndarray:
    """text_utils.zero_safe_minmax."""
    if len(x) == 0:
        return x
    lo, hi = float(np.min(x)), float(np.max(x))
    return np.zeros_like(x, dtype=np.float32) if hi - lo < 1e-12 else ((x - lo) / (hi - lo)).astype(np.float32)


def simplex(step: float = 0.05):
    n = round(1 / step)
    for a, b in itertools.product(range(n + 1), repeat=2):
        if a + b <= n:
            yield (a * step, b * step, (n - a - b) * step)


def boot_ci(v: np.ndarray, n_boot: int = 2000, seed: int = 7) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=None)
    ap.add_argument("--emb", default=str(D / "fixed" / "item_embeddings.npy"))
    args = ap.parse_args()
    t0 = time.time()

    index_path = args.index or next(iter(sorted(glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/datasets--ml8r--cinematch/snapshots/*/outputs/tmdb/bge/tmdb_bge_m3_flatip.faiss")))), None)
    if not index_path:
        print("FAISS index not found; pass --index")
        return 1

    # The backend's own catalogue bootstrap: same junk filter, same quality_score.
    os.environ.setdefault("GPU_USAGE", "0")
    os.chdir(REPO)
    sys.path.insert(0, str(REPO / "cinematchproapi"))
    import catalog  # noqa: E402

    cat = catalog.build_onboarding_catalog()
    cat = cat[["id", "movieId", "quality_score", "original_language"]].copy()
    cat["id"] = cat["id"].astype(int)
    log(f"strict catalogue: {len(cat):,} titles ({cat.movieId.notna().mean():.0%} with a MovieLens id)", t0)

    import faiss  # noqa: E402

    index = faiss.read_index(index_path)
    log(f"FAISS index: {index.ntotal:,} vectors, d={index.d}", t0)

    item_emb = np.load(args.emb)
    imap = {int(k): v for k, v in json.load(open(D / "item_id_map.json")).items()}
    ml_to_tmdb = {int(k): int(v) for k, v in catalog.ml_to_tmdb.items() if v == v}
    tmdb_to_ml = catalog.tmdb_to_ml

    hold = pd.read_csv(D / "test_holdout.csv")
    users = sorted(int(u) for u in hold.userId.unique())
    train = pd.read_csv(D / "train_ratings.csv", dtype={"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"})
    tr = train[train.userId.isin(users)].sort_values("timestamp")
    del train
    seen = {int(u): set(ml_to_tmdb.get(int(m), -1) for m in g.movieId) for u, g in tr.groupby("userId")}
    likes = {int(u): [ml_to_tmdb[int(m)] for m in g.movieId if int(m) in ml_to_tmdb]
             for u, g in tr[tr.rating >= 4.0].groupby("userId")}
    relevant = {int(u): set(ml_to_tmdb[int(m)] for m in g.movieId if int(m) in ml_to_tmdb) for u, g in hold.groupby("userId")}

    cat_ids = cat["id"].to_numpy()
    cat_pos = {int(t): i for i, t in enumerate(cat_ids)}
    quality = cat["quality_score"].to_numpy(dtype=np.float32)
    is_en = (cat["original_language"] == "en").to_numpy()
    cf_idx = np.array([imap.get(int(m), -1) if m == m else -1 for m in cat["movieId"]], dtype=np.int64)
    quality_seed = np.zeros(len(cat), dtype=bool)
    quality_seed[np.argsort(-quality)[:3000]] = True  # generate_language_bucket's seed size
    all_rel = [t for r in relevant.values() for t in r]
    log(f"held-out titles in the strict catalogue: {np.mean([t in cat_pos for t in all_rel]):.1%}; "
        f"English: {np.mean([is_en[cat_pos[t]] for t in all_rel if t in cat_pos]):.1%}", t0)

    def vec(tmdb_id: int):
        try:
            return index.reconstruct(int(tmdb_id))
        except Exception:
            return None

    # Per (tier, user): the candidate features, computed once.
    feats: dict[str, list] = {t: [] for t in TIERS}
    for tier, n_likes in TIERS.items():
        # semantic_retrieve_from_likes_rrf: one query per liked title (the
        # 24 most recent), 1,000 neighbours each, reciprocal-rank fused.
        queries, owner, keep = [], [], []
        for u in users:
            liked = likes.get(u, [])[-n_likes:]
            vs = [v for v in (vec(t) for t in liked[-MAX_RRF_QUERIES:]) if v is not None]
            if len(vs) < 3:
                continue
            for v in vs:
                queries.append(v / (np.linalg.norm(v) + 1e-12))
                owner.append(len(keep))
            keep.append((u, liked))
        _, ids = index.search(np.asarray(queries, dtype=np.float32), 1000)
        owner = np.asarray(owner)
        rank_gain = 1.0 / (RRF_K + np.arange(1, 1001))
        for k_i, (u, liked) in enumerate(keep):
            sem_raw = np.zeros(len(cat), dtype=np.float32)
            retrieved = np.zeros(len(cat), dtype=bool)
            liked_set = set(liked)
            for row in ids[owner == k_i]:
                for rank, t in enumerate(row):
                    t = int(t)
                    if t in liked_set:
                        continue
                    p = cat_pos.get(t)
                    if p is not None:
                        sem_raw[p] += rank_gain[rank]
                        retrieved[p] = True
            cand = quality_seed | retrieved
            for t in seen[u]:
                p = cat_pos.get(t)
                if p is not None:
                    cand[p] = False
            c = np.flatnonzero(cand)
            sem_n = np.zeros(len(c), dtype=np.float32)
            r = retrieved[c]
            sem_n[r] = minmax(sem_raw[c][r])
            cf_n = np.zeros(len(c), dtype=np.float32)
            li = [imap[tmdb_to_ml[t]] for t in liked if t in tmdb_to_ml and tmdb_to_ml[t] in imap]
            has = cf_idx[c] >= 0
            if li and has.any():
                uv = item_emb[li].mean(axis=0)
                uv /= np.linalg.norm(uv) + 1e-12
                cf_n[has] = minmax(item_emb[cf_idx[c][has]] @ uv)
            rel = np.array([int(cat_ids[p]) in relevant[u] for p in c])
            feats[tier].append((u, np.stack([sem_n, cf_n, quality[c]], axis=1), rel, is_en[c], len(relevant[u]), has))
        log(f"{tier}: features for {len(feats[tier])} users ({n_likes} most recent likes)", t0)

    def per_user(tier: str, w, english_only: bool | None, fallback: bool = False) -> np.ndarray:
        """recall@10, recall@20, ndcg@10 per user. With `fallback`, a title
        that has no CF vector scores semantic with CF's weight added."""
        out = []
        wv = np.asarray(w, dtype=np.float32)
        for _, F, rel, en, n_rel, has in feats[tier]:
            if english_only is not None:
                # True: the English stack. False: every other language (the
                # world-cinema and regional stacks).
                keep = en if english_only else ~en
                F, rel, has = F[keep], rel[keep], has[keep]
                n_rel = int(rel.sum())
                if n_rel == 0:
                    continue
            s = F @ wv
            if fallback:
                s = s + np.where(has, 0.0, wv[1] * F[:, 0])
            top = np.argpartition(-s, 20)[:20]
            top = top[np.argsort(-s[top])]
            h = rel[top]
            dcg = (h[:10] / np.log2(np.arange(2, 12))).sum()
            ideal = (1 / np.log2(np.arange(2, min(n_rel, 10) + 2))).sum()
            out.append((h[:10].sum() / n_rel, h.sum() / n_rel, dcg / ideal))
        return np.asarray(out)

    grid = list(simplex(0.05))
    report: dict = {}
    for tier in TIERS:
        for stack in ("english", "non_english", "any"):
            en = {"english": True, "non_english": False, "any": None}[stack]
            table = {w: per_user(tier, w, en) for w in grid}
            n = len(next(iter(table.values())))
            tune, test = np.arange(n) % 2 == 0, np.arange(n) % 2 == 1
            best = max(grid, key=lambda w: table[w][tune, 2].mean())  # nDCG@10 on the tuning half
            # Non-English titles are served by the world-cinema stack, which
            # uses the same weights as the mixed list.
            wkey = (tier, "any" if stack == "non_english" else stack)
            prod = PRODUCTION[wkey]
            prod_n = tuple(x / sum(prod) for x in prod)
            p_res, b_res = per_user(tier, prod_n, en), table[best]
            singles = {name: table[w] for name, w in (("semantic only", (1.0, 0.0, 0.0)), ("CF only", (0.0, 1.0, 0.0)), ("quality only", (0.0, 0.0, 1.0)))}
            print(f"\n=== {tier} users, {stack} stack — {int(test.sum())} test users ===")
            print(f"{'weights (sem, cf, qual)':42s} {'recall@10':>24s} {'nDCG@10':>24s}")
            prop = PROPOSED[wkey]
            prop_n = tuple(x / sum(prop) for x in prop)
            q_res = per_user(tier, prop_n, en)
            rows = {"production " + str(tuple(round(x, 2) for x in prod_n)): p_res,
                    "shipped    " + str(tuple(round(x, 2) for x in prop_n)): q_res,
                    "tuned      " + str(tuple(round(x, 2) for x in best)): b_res, **singles}
            for name, res in rows.items():
                r, nd = boot_ci(res[test, 0]), boot_ci(res[test, 2])
                print(f"{name:48s} {r[0]:.4f} [{r[1]:.4f}, {r[2]:.4f}]   {nd[0]:.4f} [{nd[1]:.4f}, {nd[2]:.4f}]")
            diff = boot_ci(b_res[test, 2] - p_res[test, 2])
            print(f"tuned minus production, nDCG@10 (paired): {diff[0]:+.4f} [{diff[1]:+.4f}, {diff[2]:+.4f}]")
            pdiff = boot_ci(q_res[test, 2] - p_res[test, 2])
            print(f"shipped minus production, nDCG@10 (paired): {pdiff[0]:+.4f} [{pdiff[1]:+.4f}, {pdiff[2]:+.4f}]")
            # How flat is the optimum? Every mix within 2% of the best on the tuning half.
            top_val = table[best][tune, 2].mean()
            near = [w for w in grid if table[w][tune, 2].mean() >= 0.98 * top_val]
            rng_ = {k: (min(w[i] for w in near), max(w[i] for w in near)) for i, k in enumerate(("sem", "cf", "qual"))}
            print("within 2% of best on the tuning half: " + ", ".join(f"{k} {a:.2f}-{b:.2f}" for k, (a, b) in rng_.items()))
            report[f"{tier}/{stack}"] = {
                "test_users": int(test.sum()), "production": prod_n, "tuned": best,
                "production_ndcg10": boot_ci(p_res[test, 2]), "tuned_ndcg10": boot_ci(b_res[test, 2]),
                "paired_diff_ndcg10": diff, "near_optimal_range": rng_,
                "proposed": prop_n, "proposed_ndcg10": boot_ci(q_res[test, 2]), "proposed_paired_diff_ndcg10": pdiff,
            }
    (REPO / "src" / "fusion_eval_latest.json").write_text(json.dumps(report, indent=1))
    log("done; wrote src/fusion_eval_latest.json", t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
