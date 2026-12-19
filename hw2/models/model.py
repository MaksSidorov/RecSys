"""Модели: i2i-списки, релевантность, аттрактивность, метрики."""
import hashlib

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from catboost import CatBoostClassifier

from . import config


# --------------------------------------------------------------------------
# Текстовый энкодер
# --------------------------------------------------------------------------
class TextEncoder:
    def __init__(self, catalog, use_cache=True):
        self.catalog = catalog.reset_index(drop=True)
        self.id2idx = {int(it): i for i, it in enumerate(self.catalog["itemId"])}
        fp = hashlib.md5(",".join(str(x) for x in self.catalog["itemId"]).encode()).hexdigest()
        cache = config.CACHE_DIR / f"enc_{fp}.npz"
        if use_cache and cache.exists():
            z = np.load(cache)
            self.tfidf_mat = sparse.csr_matrix(
                (z["tfidf_data"], z["tfidf_indices"], z["tfidf_indptr"]),
                shape=tuple(z["tfidf_shape"]))
            self.embed = z["embed"]
            self.tfidf_norms = z["tfidf_norms"]
            return
        text = (self.catalog["title"].fillna("") + " " +
                self.catalog["content"].fillna("").str[: config.CONTENT_CHARS])
        self.tfidf = TfidfVectorizer(min_df=5, max_df=0.95, sublinear_tf=True,
                                     strip_accents="unicode")
        self.tfidf_mat = self.tfidf.fit_transform(text)
        self.svd = TruncatedSVD(n_components=config.EMBED_DIM, random_state=config.SEED)
        self.embed = normalize(self.svd.fit_transform(self.tfidf_mat), axis=1)
        self.tfidf_norms = np.asarray(self.tfidf_mat.power(2).sum(axis=1)).ravel() ** 0.5
        if use_cache:
            config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
            m = self.tfidf_mat.tocsr()
            np.savez_compressed(cache, tfidf_data=m.data, tfidf_indices=m.indices,
                                tfidf_indptr=m.indptr, tfidf_shape=np.array(m.shape),
                                embed=self.embed, tfidf_norms=self.tfidf_norms)

    def to_index(self, item_ids):
        return np.array([self.id2idx.get(int(it), -1) for it in item_ids], dtype=np.int64)

    def tfidf_cosine(self, a_idx, c_idx):
        out = np.zeros(len(a_idx), dtype=np.float32)
        na, nc = self.tfidf_norms[a_idx], self.tfidf_norms[c_idx]
        valid = (na > 0) & (nc > 0)
        if valid.any():
            dot = np.asarray(self.tfidf_mat[a_idx[valid]]
                             .multiply(self.tfidf_mat[c_idx[valid]]).sum(axis=1)).ravel()
            out[valid] = dot / (na[valid] * nc[valid])
        return out

    def embed_cosine(self, a_idx, c_idx):
        return (self.embed[a_idx] * self.embed[c_idx]).sum(axis=1).astype(np.float32)

    def item_feature_matrix(self):
        pop = self.catalog["popularity"].values.astype(np.float32)
        nwords = (self.catalog["title"].str.len() + self.catalog["content"].str.len()).values
        return pd.DataFrame({"pop": pop, "nwords": nwords.astype(np.float32)})


def label_related(cos_tfidf, cos_emb):
    # пара связана, если лексически близка ИЛИ почти дубликат по эмбеддингам
    return ((cos_tfidf >= config.REL_LABEL_THR) |
            (cos_emb >= config.REL_EMB_THR)).astype(np.int8)


def pair_feature_frame(a_idx, c_idx, cos_tfidf, cos_emb, pop_a, pop_c):
    return pd.DataFrame({
        "cos_tfidf": cos_tfidf, "cos_emb": cos_emb,
        "rel_max": np.maximum(cos_tfidf, cos_emb),
        "rel_diff": np.abs(cos_tfidf - cos_emb),
        "pop_a": pop_a, "pop_c": pop_c,
        "pop_ratio": np.log1p(pop_c) - np.log1p(pop_a),
    })


# --------------------------------------------------------------------------
# ALS
# --------------------------------------------------------------------------
def fit_als(user_ids, item_ids, n_users, n_items, factors=32, n_iter=20,
            reg=0.01, seed=1234):
    data = np.ones(len(user_ids), dtype=np.float32)
    R = sparse.csr_matrix((data, (user_ids, item_ids)), shape=(n_users, n_items))
    rng = np.random.RandomState(seed)
    X = rng.randn(n_users, factors).astype(np.float32) * 0.1
    Y = rng.randn(n_items, factors).astype(np.float32) * 0.1
    eye = np.eye(factors, dtype=np.float32)
    for _ in range(n_iter):
        YtY = Y.T @ Y + reg * eye
        for u in range(n_users):
            its = R.indices[R.indptr[u]:R.indptr[u + 1]]
            if len(its):
                X[u] = np.linalg.solve(YtY, Y[its].sum(axis=0))
        Rt = R.T.tocsr()
        XtX = X.T @ X + reg * eye
        for i in range(n_items):
            us = Rt.indices[Rt.indptr[i]:Rt.indptr[i + 1]]
            if len(us):
                Y[i] = np.linalg.solve(XtX, X[us].sum(axis=0))
    return X, Y


# --------------------------------------------------------------------------
# i2i
# --------------------------------------------------------------------------
def _neighbors(emb, all_ids, query_ids, k):
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(all_ids)), metric="cosine",
                          algorithm="brute", n_jobs=-1)
    nn.fit(emb)
    pos_of = {it: i for i, it in enumerate(all_ids)}
    q = np.array([pos_of[it] for it in query_ids], dtype=np.int64)
    neigh = nn.kneighbors(emb[q], return_distance=False)
    out = {}
    for j, src in enumerate(query_ids):
        out[src] = [all_ids[i] for i in neigh[j] if i != pos_of[src]][:k]
    return out


def build_content_lists(encoder, all_ids, anchors, k=config.I2I_TOP_K):
    emb = encoder.embed[np.array([encoder.id2idx[i] for i in all_ids])]
    return _neighbors(emb, all_ids, anchors, k)


def build_als_lists(sub, catalog_idx, anchors, k=config.I2I_TOP_K):
    user_ids, item_ids = [], []
    uidx = {}
    for u_i, tr in enumerate(sub["history"]):
        for it in tr:
            if it in catalog_idx:
                uidx.setdefault(u_i, len(uidx))
                user_ids.append(uidx[u_i]); item_ids.append(catalog_idx[it])
    if not uidx:
        return {}
    _, Y = fit_als(np.array(user_ids), np.array(item_ids), len(uidx), len(catalog_idx),
                   factors=config.ALS_FACTORS, n_iter=config.ALS_ITER,
                   reg=config.ALS_REG, seed=config.SEED)
    idx2id = {i: it for it, i in catalog_idx.items()}
    all_ids = [idx2id[i] for i in range(len(catalog_idx))]
    query = [a for a in anchors if a in catalog_idx]
    return _neighbors(Y, all_ids, query, k)


def build_ppr_lists(sub, catalog_idx, anchors, k=config.I2I_TOP_K,
                    alpha=config.PPR_ALPHA, walks=config.PPR_WALKS,
                    steps=config.PPR_STEPS, seed=config.SEED):
    """Personalized PageRank (случайное блуждание с возвратом) по графу
    объект--пользователь--объект. Для каждого якоря возвращаем top-k объектов
    по числу посещений. Графовая модель из второй части курса."""
    from collections import Counter
    idx2id = {i: it for it, i in catalog_idx.items()}
    n_items = len(catalog_idx)
    # списки: объект -> пользователи, пользователь -> объекты (по каталогу)
    item_users = [[] for _ in range(n_items)]
    user_items = []
    for ui, tr in enumerate(sub["history"]):
        its = [catalog_idx[it] for it in tr if it in catalog_idx]
        user_items.append(its)
        for i in its:
            item_users[i].append(ui)
    # сплющиваем в массивы для быстрой выборки
    lens_i = np.array([len(item_users[i]) for i in range(n_items)], dtype=np.int64)
    iu_ptr = np.zeros(n_items + 1, dtype=np.int64)
    iu_ptr[1:] = np.cumsum(lens_i)
    iu_users = np.concatenate([np.array(item_users[i], dtype=np.int64) for i in range(n_items)]) \
        if n_items else np.array([], dtype=np.int64)
    lens_u = np.array([len(u) for u in user_items], dtype=np.int64)
    ui_ptr = np.zeros(len(user_items) + 1, dtype=np.int64)
    ui_ptr[1:] = np.cumsum(lens_u)
    ui_items = np.concatenate([np.array(u, dtype=np.int64) for u in user_items]) \
        if user_items else np.array([], dtype=np.int64)

    rng = np.random.RandomState(seed)
    query = [a for a in anchors if a in catalog_idx]
    a0 = np.array([catalog_idx[a] for a in query], dtype=np.int64)
    A = len(a0)
    if A == 0:
        return {}
    RW = walks * steps
    visits = np.zeros((A, RW), dtype=np.int64)
    col = 0
    for _ in range(walks):
        cur = a0.copy()
        for _ in range(steps):
            restart = rng.rand(A) < (1 - alpha)
            off = rng.randint(0, np.maximum(lens_i[cur], 1), size=A)
            pos = iu_ptr[cur] + np.minimum(off, np.maximum(lens_i[cur] - 1, 0))
            u = iu_users[pos]
            off2 = rng.randint(0, np.maximum(lens_u[u], 1), size=A)
            pos2 = ui_ptr[u] + np.minimum(off2, np.maximum(lens_u[u] - 1, 0))
            nxt = ui_items[pos2]
            cur = np.where(restart, a0, nxt)
            visits[:, col] = cur
            col += 1
    out = {}
    for j in range(A):
        cnt = Counter(visits[j].tolist())
        cnt.pop(int(a0[j]), None)
        out[query[j]] = [idx2id[i] for i, _ in cnt.most_common(k)]
    return out


def merge_lists(*lists):
    keys = set().union(*[d.keys() for d in lists])
    out = {}
    for it in keys:
        seen = {}
        for d in lists:
            for cand in d.get(it, []):
                seen.setdefault(cand, None)
        out[it] = list(seen.keys())
    return out


# --------------------------------------------------------------------------
# Релевантность
# --------------------------------------------------------------------------
def build_rel_dataset(encoder, i2i_lists, max_pairs=200_000):
    rng = np.random.RandomState(config.SEED)
    pairs = [(a, c) for a in i2i_lists for c in i2i_lists[a]]
    rng.shuffle(pairs); pairs = pairs[:max_pairs]
    a_idx = encoder.to_index([p[0] for p in pairs])
    c_idx = encoder.to_index([p[1] for p in pairs])
    ok = (a_idx >= 0) & (c_idx >= 0)
    a_idx, c_idx = a_idx[ok], c_idx[ok]
    ct, ce = encoder.tfidf_cosine(a_idx, c_idx), encoder.embed_cosine(a_idx, c_idx)
    feat = encoder.item_feature_matrix()
    X = pair_feature_frame(a_idx, c_idx, ct, ce, feat["pop"].values[a_idx],
                           feat["pop"].values[c_idx])
    return X, label_related(ct, ce)


def train_rel_model(X, y):
    m = CatBoostClassifier(**config.CATBOOST_PARAMS)
    return m.fit(X, y, verbose=False)


def score_lists(model, encoder, i2i_lists):
    anchors = [a for a, c in i2i_lists.items() if c]
    if not anchors:
        return {a: pd.DataFrame() for a in i2i_lists}
    lens = [len(i2i_lists[a]) for a in anchors]
    all_c = [c for a in anchors for c in i2i_lists[a]]
    a_idx = np.array([encoder.to_index([a])[0] for a in anchors for _ in i2i_lists[a]])
    c_idx = encoder.to_index(all_c)
    ct, ce = encoder.tfidf_cosine(a_idx, c_idx), encoder.embed_cosine(a_idx, c_idx)
    feat = encoder.item_feature_matrix()
    X = pair_feature_frame(a_idx, c_idx, ct, ce, feat["pop"].values[a_idx],
                           feat["pop"].values[c_idx])
    p = model.predict_proba(X)[:, 1]
    out, start = {}, 0
    for a, n in zip(anchors, lens):
        sl = slice(start, start + n)
        out[a] = pd.DataFrame({"cand": all_c[sl], "rel_score": p[sl],
                               "cos_tfidf": ct[sl], "cos_emb": ce[sl]}) \
            .sort_values("rel_score", ascending=False).reset_index(drop=True)
        start += n
    return out


def filter_lists(scored, thr=config.REL_FILTER_P):
    return {a: df[df["rel_score"] >= thr].reset_index(drop=True)
            for a, df in scored.items()}


def list_len_stats(scored):
    return float(np.mean([len(df) for df in scored.values()]))


def related_fraction(encoder, scored):
    fracs = [label_related(df["cos_tfidf"].values, df["cos_emb"].values).mean()
             for df in scored.values() if len(df)]
    return float(np.mean(fracs)) if fracs else 0.0


def recall_at_m(sub, scored, M):
    recalls = []
    for tr, te in zip(sub["history"], sub["test"]):
        pos_anchors = [k for k, v in tr.items() if v == 1]
        cands = []
        for a in pos_anchors:
            if a in scored:
                cands += scored[a]["cand"].head(M).tolist()
        seen = set(tr.keys())
        cands = [c for c in cands if c not in seen][:M]
        test_pos = {k for k, v in te.items() if v == 1}
        if not test_pos:
            continue
        recalls.append(sum(1 for c in cands if c in test_pos) / len(test_pos))
    return float(np.mean(recalls)) if recalls else 0.0


# --------------------------------------------------------------------------
# Аттрактивность
# --------------------------------------------------------------------------
def _user_features(sub):
    rows = []
    for tr in sub["history"]:
        pos = sum(1 for v in tr.values() if v == 1)
        n = len(tr)
        rows.append({"u_hist_len": n, "u_n_pos": pos, "u_n_neg": n - pos,
                     "u_pos_frac": pos / n if n else 0.0})
    return pd.DataFrame(rows)


def build_attr_examples(sub, encoder, scored_lists):
    uf = _user_features(sub)
    feat = encoder.item_feature_matrix()
    rows, labels, meta = [], [], []
    for ui, (H, A) in enumerate(zip(sub["history"], sub["attr"])):
        if not A:
            continue
        for a in [k for k, v in H.items() if v == 1]:
            if a not in scored_lists or not len(scored_lists[a]):
                continue
            ai = encoder.to_index([a])[0]
            for rank, row in scored_lists[a].iterrows():
                cand = row["cand"]
                if cand in A:
                    ci = encoder.to_index([cand])[0]
                    rows.append({"u_hist_len": uf["u_hist_len"][ui],
                                 "u_n_pos": uf["u_n_pos"][ui],
                                 "u_n_neg": uf["u_n_neg"][ui],
                                 "u_pos_frac": uf["u_pos_frac"][ui],
                                 "pop_a": feat["pop"][ai], "nwords_a": feat["nwords"][ai],
                                 "pop_c": feat["pop"][ci], "nwords_c": feat["nwords"][ci],
                                 "rel_score": row["rel_score"],
                                 "cos_tfidf": row["cos_tfidf"],
                                 "cos_emb": row["cos_emb"], "rel_rank": rank})
                    labels.append(A[cand]); meta.append((ui, a, cand))
    return pd.DataFrame(rows), np.array(labels, dtype=np.int8), \
        pd.DataFrame(meta, columns=["user_i", "anchor", "cand"])


def train_attr_model(X, y):
    m = CatBoostClassifier(**config.CATBOOST_PARAMS)
    return m.fit(X, y, verbose=False)


def _attr_features(sub, encoder, filtered_lists):
    """Генератор признаков для всех групп (user, anchor) одним пакетом."""
    uf = _user_features(sub)
    feat = encoder.item_feature_matrix()
    grp_rows, feat_rows = [], []
    for ui, H in enumerate(sub["history"]):
        for a in [k for k, v in H.items() if v == 1]:
            df = filtered_lists.get(a)
            if df is None or not len(df):
                continue
            ai = encoder.to_index([a])[0]
            ci = encoder.to_index(df["cand"].values)
            n = len(df)
            grp_rows.append((ui, a))
            for i in range(n):
                feat_rows.append({"u_hist_len": uf["u_hist_len"][ui],
                                  "u_n_pos": uf["u_n_pos"][ui],
                                  "u_n_neg": uf["u_n_neg"][ui],
                                  "u_pos_frac": uf["u_pos_frac"][ui],
                                  "pop_a": feat["pop"][ai], "nwords_a": feat["nwords"][ai],
                                  "pop_c": feat["pop"][ci[i]], "nwords_c": feat["nwords"][ci[i]],
                                  "rel_score": df["rel_score"].values[i],
                                  "cos_tfidf": df["cos_tfidf"].values[i],
                                  "cos_emb": df["cos_emb"].values[i],
                                  "rel_rank": i})
    return pd.DataFrame(feat_rows), grp_rows


def rank_lists_by_attr(model, sub, encoder, filtered_lists):
    Xf, grp_rows = _attr_features(sub, encoder, filtered_lists)
    if not grp_rows:
        return pd.DataFrame()
    p = model.predict_proba(Xf)[:, 1]
    rows = []
    pos = 0
    for gi, (ui, a) in enumerate(grp_rows):
        n = len(filtered_lists[a])
        sl = slice(pos, pos + n)
        tmp = pd.DataFrame({"user_i": ui, "anchor": a,
                            "cand": filtered_lists[a]["cand"].values,
                            "attr_score": p[sl],
                            "rel_score": filtered_lists[a]["rel_score"].values,
                            "rel_rank": np.arange(n)})
        rows.append(tmp.sort_values("attr_score", ascending=False).reset_index(drop=True))
        pos += n
    return pd.concat(rows, ignore_index=True)


def grouped_ndcg_10(ranked, sub, k=10):
    val_by_user = {ui: V for ui, V in enumerate(sub["val"])}
    rel_vals, attr_vals = [], []
    for (ui, anchor), grp in ranked.groupby(["user_i", "anchor"]):
        V = val_by_user.get(ui, {})
        cands = set(grp["cand"])
        rel = {c for c, r in V.items() if r == 1 and c in cands}
        attr_rank = grp.sort_values("attr_score", ascending=False)["cand"].tolist()
        rel_rank = grp.sort_values("rel_score", ascending=False)["cand"].tolist()
        attr_vals.append(ndcg_at_k(attr_rank, rel, k))
        rel_vals.append(ndcg_at_k(rel_rank, rel, k))
    return (float(np.mean(rel_vals)) if rel_vals else 0.0,
            float(np.mean(attr_vals)) if attr_vals else 0.0)


# --------------------------------------------------------------------------
# Метрики
# --------------------------------------------------------------------------
def ndcg_at_k(ranking, rel, k):
    ranking = list(ranking)[:k]
    if not ranking:
        return 0.0
    dcg = sum((1.0 if x in rel else 0.0) / np.log2(i + 2)
              for i, x in enumerate(ranking))
    ideal = sorted((1.0 if x in rel else 0.0 for x in ranking), reverse=True)
    idcg = sum(h / np.log2(i + 2) for i, h in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def recall_at_k(ranking, rel, k):
    ranking = list(ranking)[:k]
    rel = set(rel)
    return sum(1 for x in ranking if x in rel) / len(rel) if rel else 0.0


# --------------------------------------------------------------------------
# Ранжирование и выдача
# --------------------------------------------------------------------------
def popularity_ranking(sub):
    pop = {}
    for tr in sub["history"]:
        for it in tr:
            pop[it] = pop.get(it, 0) + 1
    return [it for it, _ in sorted(pop.items(), key=lambda x: -x[1])]


def personal_candidates(sub, filtered_lists, ranked_df):
    attr_lut = {}
    if ranked_df is not None and len(ranked_df):
        for ui, anchor, cand, attr in zip(ranked_df["user_i"], ranked_df["anchor"],
                                          ranked_df["cand"], ranked_df["attr_score"]):
            attr_lut[(ui, anchor, cand)] = attr
    out_rows = []
    for ui, H in enumerate(sub["history"]):
        seen = set(H.keys())
        best = {}
        for a in [k for k, v in H.items() if v == 1]:
            df = filtered_lists.get(a)
            if df is None or not len(df):
                continue
            for cand, rel in zip(df["cand"], df["rel_score"]):
                if cand in seen:
                    continue
                attr = attr_lut.get((ui, a, cand), -np.inf)
                if cand not in best:
                    best[cand] = [attr, rel]
                else:
                    best[cand][0] = max(best[cand][0], attr)
                    best[cand][1] = max(best[cand][1], rel)
        for cand, (attr, rel) in best.items():
            out_rows.append((ui, cand, attr, rel))
    return pd.DataFrame(out_rows, columns=["user_i", "cand", "attr_score", "rel_score"])


def _rec_by_key(pool, key, n):
    recs = {}
    counts = {}
    for ui, cand in zip(pool.sort_values(key, ascending=False)["user_i"],
                        pool.sort_values(key, ascending=False)["cand"]):
        if counts.get(ui, 0) < n:
            recs.setdefault(ui, []).append(cand)
            counts[ui] = counts.get(ui, 0) + 1
    return recs


def evaluate_recs(sub, rec_map, n=config.REC_TOP_N):
    ndcg_list, rec_list = [], []
    for ui, te in enumerate(sub["test"]):
        test_pos = {k for k, v in te.items() if v == 1}
        if not test_pos:
            continue
        rec = rec_map.get(ui, [])
        ndcg_list.append(ndcg_at_k(rec, test_pos, n))
        rec_list.append(recall_at_k(rec, test_pos, n))
    return (float(np.mean(ndcg_list)) if ndcg_list else 0.0,
            float(np.mean(rec_list)) if rec_list else 0.0)