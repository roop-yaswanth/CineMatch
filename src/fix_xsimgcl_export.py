"""fix_xsimgcl_export.py — realign the exported XSimGCL embeddings and measure them.

Why this exists
---------------
The training export saved ``model.item_embedding.weight`` / ``user_embedding.weight``
as-is. Those rows are in RecBole's *internal* id order (row 0 = [PAD], then tokens
in order of first appearance in the .inter file, which is sorted by timestamp),
while ``item_id_map.json`` / ``user_id_map.json`` map MovieLens ids to a contiguous
index over the *sorted* ids. The backend looks rows up through those maps, so every
lookup returned some other title's vector.

What it does
------------
1. Rebuilds RecBole's token → internal-id mapping from the saved .inter file.
2. Re-indexes the exported weights so row i is the item/user the id maps say it is.
3. Optionally applies XSimGCL's inference-time propagation (mean of the L LightGCN
   layers, as in ``XSimGCL.forward``); the export had saved only the layer-0 table.
4. Scores every variant on the held-out set (``test_holdout.csv``: 10 titles rated
   >= 4.0 for each of 979 users, never seen in training) against full-catalogue
   ranking, with a popularity baseline and bootstrap 95% intervals.
5. Writes the chosen variant to ``models/xsimgcl/fixed/`` (originals are untouched).

Usage:
    python3 src/fix_xsimgcl_export.py [--write raw|propagated] [--layers 3]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

REPO = Path(__file__).resolve().parents[1]
D = REPO / "models" / "xsimgcl"
KS = (10, 20, 50)


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)


def recbole_order(tokens: np.ndarray) -> np.ndarray:
    """RecBole's remap: pd.factorize over the column in file order, ids shifted
    by one for [PAD]. Returns internal_id for each contiguous token (index)."""
    codes, uniques = pd.factorize(tokens)
    internal = np.zeros(int(uniques.max()) + 1, dtype=np.int64)
    internal[uniques] = np.arange(1, len(uniques) + 1)
    return internal


def propagate(user_w: np.ndarray, item_w: np.ndarray, u: np.ndarray, i: np.ndarray, layers: int):
    """LightGCN propagation on the user-item graph (rows in *contiguous* order):
    symmetric-normalised adjacency, mean of layers 1..L (XSimGCL drops layer 0)."""
    n_u, n_i = len(user_w), len(item_w)
    r = sp.csr_matrix((np.ones(len(u), dtype=np.float32), (u, i)), shape=(n_u, n_i))
    r.data[:] = 1.0  # duplicate (user, item) pairs count once
    du = np.asarray(r.sum(axis=1)).ravel()
    di = np.asarray(r.sum(axis=0)).ravel()
    du_inv = np.where(du > 0, du ** -0.5, 0).astype(np.float32)
    di_inv = np.where(di > 0, di ** -0.5, 0).astype(np.float32)
    rn = sp.diags(du_inv) @ r @ sp.diags(di_inv)
    rn = rn.tocsr()
    rt = rn.T.tocsr()
    eu, ei = user_w.astype(np.float32), item_w.astype(np.float32)
    su, si = np.zeros_like(eu), np.zeros_like(ei)
    for _ in range(layers):
        eu, ei = rn @ ei, rt @ eu
        su += eu
        si += ei
    return su / layers, si / layers


def metrics_for(recs: np.ndarray, relevant: set[int]) -> dict[str, float]:
    out = {}
    hits = np.fromiter((m in relevant for m in recs), dtype=bool, count=len(recs))
    for k in KS:
        h = hits[:k]
        out[f"recall@{k}"] = h.sum() / len(relevant)
        dcg = (h / np.log2(np.arange(2, k + 2))).sum()
        ideal = (1 / np.log2(np.arange(2, min(len(relevant), k) + 2))).sum()
        out[f"ndcg@{k}"] = dcg / ideal
    return out


def summarise(rows: list[dict[str, float]], seed: int = 42, n_boot: int = 1000) -> dict[str, tuple[float, float, float]]:
    """Mean and bootstrap 95% interval over users."""
    df = pd.DataFrame(rows)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(df), size=(n_boot, len(df)))
    out = {}
    for c in df.columns:
        v = df[c].to_numpy()
        boots = v[idx].mean(axis=1)
        out[c] = (float(v.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", choices=["raw", "propagated", "none"], default="none")
    ap.add_argument("--layers", type=int, default=3)
    args = ap.parse_args()
    t0 = time.time()

    item_w = np.load(D / "item_embeddings.npy")
    user_w = np.load(D / "user_embeddings.npy")
    imap = {int(k): v for k, v in json.load(open(D / "item_id_map.json")).items()}
    umap = {int(k): v for k, v in json.load(open(D / "user_id_map.json")).items()}
    n_i, n_u = len(imap), len(umap)
    assert item_w.shape[0] == n_i + 1 and user_w.shape[0] == n_u + 1, "expected one [PAD] row"

    inter = pd.read_csv(D / "dataset" / "cinematch" / "cinematch.inter", sep="\t", usecols=[0, 1],
                        names=["u", "i"], header=0, dtype=np.int64)
    log(f"loaded: items {item_w.shape}, users {user_w.shape}, interactions {len(inter):,}", t0)
    u_internal = recbole_order(inter["u"].to_numpy())
    i_internal = recbole_order(inter["i"].to_numpy())
    assert len(u_internal) == n_u and len(i_internal) == n_i

    # Row c of the realigned tables = contiguous index c of the id maps.
    item_raw, user_raw = item_w[i_internal], user_w[u_internal]
    user_prop, item_prop = propagate(user_raw, item_raw, inter["u"].to_numpy(), inter["i"].to_numpy(), args.layers)
    log("realigned + propagated", t0)

    # ── Held-out evaluation ────────────────────────────────────────────────
    hold = pd.read_csv(D / "test_holdout.csv")
    train = pd.read_csv(D / "train_ratings.csv",
                        dtype={"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"})
    users = sorted(int(u) for u in hold.userId.unique() if int(u) in umap)
    tr_u = train[train.userId.isin(users)]
    seen = {int(u): g.movieId.to_numpy() for u, g in tr_u.groupby("userId")}
    liked = {int(u): g.movieId.to_numpy() for u, g in tr_u[tr_u.rating >= 4.0].groupby("userId")}
    relevant = {int(u): set(int(m) for m in g.movieId) for u, g in hold.groupby("userId")}
    pop = train[train.rating >= 3.5].groupby("movieId").size()
    del train
    inv = np.zeros(n_i, dtype=np.int64)
    for m, c in imap.items():
        inv[c] = m
    in_catalogue = np.mean([m in imap for r in relevant.values() for m in r])
    log(f"holdout: {len(users)} users, {in_catalogue:.1%} of held-out titles have an embedding", t0)

    def rank(scores: np.ndarray, u: int) -> np.ndarray:
        s = scores.copy()
        s[[imap[int(m)] for m in seen.get(u, []) if int(m) in imap]] = -np.inf
        top = np.argpartition(-s, max(KS))[: max(KS)]
        return inv[top[np.argsort(-s[top])]]

    def unit(x: np.ndarray) -> np.ndarray:
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)

    def trained_user(items: np.ndarray, usr: np.ndarray):
        return lambda u: items @ usr[umap[u]]

    def pooled(items: np.ndarray):
        """As the app builds a user: mean of the liked titles' vectors, normalised."""
        def f(u: int) -> np.ndarray:
            idx = [imap[int(m)] for m in liked.get(u, []) if int(m) in imap]
            if not idx:
                return np.zeros(len(items), dtype=np.float32)
            v = items[idx].mean(axis=0)
            return items @ (v / (np.linalg.norm(v) + 1e-12))
        return f

    pop_scores = np.zeros(n_i, dtype=np.float32)
    for m, c in pop.items():
        if int(m) in imap:
            pop_scores[imap[int(m)]] = c
    rng = np.random.default_rng(0)
    served_items = item_w[:n_i]  # what the backend reads today: row = map index

    variants = {
        "random": lambda u: rng.random(n_i, dtype=np.float32),
        "popularity": lambda u: pop_scores,
        "as served today: trained user vector": lambda u: served_items @ user_w[umap[u]],
        "as served today: pooled likes": pooled(served_items),
        "realigned raw: trained user vector": trained_user(item_raw, user_raw),
        "realigned raw: pooled likes": pooled(item_raw),
        "realigned raw, unit norm: pooled likes": pooled(unit(item_raw)),
        "realigned propagated: trained user vector": trained_user(item_prop, user_prop),
        "realigned propagated: pooled likes": pooled(item_prop),
        "realigned propagated, unit norm: pooled likes": pooled(unit(item_prop)),
    }
    results = {}
    print(f"\n{'variant':48s} {'recall@10':>22s} {'recall@50':>22s} {'ndcg@10':>22s}")
    for name, scorer in variants.items():
        rows = [metrics_for(rank(scorer(u), u), relevant[u]) for u in users]
        s = summarise(rows)
        results[name] = s
        cell = lambda k: f"{s[k][0]:.4f} [{s[k][1]:.4f}, {s[k][2]:.4f}]"
        print(f"{name:48s} {cell('recall@10'):>22s} {cell('recall@50'):>22s} {cell('ndcg@10'):>22s}", flush=True)
    log("evaluated", t0)

    out_dir = D / "fixed"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "holdout_eval.json").write_text(json.dumps(
        {"users": len(users), "ks": KS, "layers": args.layers, "interval": "bootstrap 95% over users",
         "results": {n: {k: {"mean": v[0], "lo": v[1], "hi": v[2]} for k, v in s.items()} for n, s in results.items()}},
        indent=1))
    if args.write != "none":
        items, usrs = (item_raw, user_raw) if args.write == "raw" else (item_prop, user_prop)
        np.save(out_dir / "item_embeddings.npy", items.astype(np.float32))
        np.save(out_dir / "user_embeddings.npy", usrs.astype(np.float32))
        log(f"wrote {args.write} embeddings to {out_dir} (row i = id-map index i, no [PAD] row)", t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
