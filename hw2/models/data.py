"""Загрузка и подготовка данных.

user_ratings.gz: csv с колонками userId, trainRatings, testRatings.
trainRatings/testRatings -- словари {itemId: 0|1} в виде python-литералов.
item_meta.gz: csv с itemId, title, content.
"""
import ast
import csv
import gzip

import numpy as np
import pandas as pd

from . import config


def _parse(s):
    if not s or not s.strip():
        return {}
    return {int(k): int(v) for k, v in ast.literal_eval(s).items()}


def load_user_ratings(path=None):
    # кэшируем распарсенный результат, чтобы не читать большой gz каждый раз
    cache = config.CACHE_DIR / "user_ratings.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    rows = []
    with gzip.open(path or config.USER_RATINGS, "rt", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            if len(row) < 4:
                continue
            rows.append((int(row[1]), _parse(row[2]),
                         _parse(row[3]) if len(row) > 3 else {}))
    df = pd.DataFrame(rows, columns=["userId", "train", "test"])
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_pickle(cache)
    return df


def load_item_meta(path=None):
    cache = config.CACHE_DIR / "item_meta.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    with gzip.open(path or config.ITEM_META, "rt", encoding="utf-8") as f:
        df = pd.read_csv(f)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={df.columns[0]: "index", df.columns[1]: "itemId"})
    df["itemId"] = df["itemId"].astype("int64")
    for col in ("title", "content"):
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_pickle(cache)
    return df


def make_subsample(df):
    # берём первых MAX_USERS пользователей с достаточной историей и
    # положительными оценками; порядок фиксируется зерном. Тест не трогаем.
    keep = []
    for i, tr in enumerate(df["train"]):
        if len(tr) >= config.MIN_TRAIN_HISTORY and \
           sum(1 for v in tr.values() if v == 1) >= config.MIN_TRAIN_POS:
            keep.append(i)
    rng = np.random.RandomState(config.SEED)
    rng.shuffle(keep)
    return df.iloc[keep[: config.MAX_USERS]].reset_index(drop=True)


def split_user(train):
    # внутри пользователя: перемешиваем ключи и делим на историю / аттрактивность / валидацию
    keys = list(train.keys())
    if not keys:
        return {}, {}, {}
    rng = np.random.RandomState(config.SEED)
    rng.shuffle(keys)
    n = len(keys)
    nH = int(n * config.HISTORY_FRAC)
    nA = int(n * config.ATTR_FRAC)
    H = {k: train[k] for k in keys[:nH]}
    A = {k: train[k] for k in keys[nH:nH + nA]}
    V = {k: train[k] for k in keys[nH + nA:]}
    return H, A, V


def build_splits(sub):
    out = sub.copy()
    out["history"] = [dict() for _ in range(len(out))]
    out["attr"] = [dict() for _ in range(len(out))]
    out["val"] = [dict() for _ in range(len(out))]
    for i, tr in enumerate(out["train"]):
        H, A, V = split_user(tr)
        out.at[i, "history"] = H
        out.at[i, "attr"] = A
        out.at[i, "val"] = V
    return out


def build_catalog(sub, meta):
    # каталог -- объекты подвыборки, у которых есть метаданные
    counts = {}
    for tr in sub["train"]:
        for it in tr:
            counts[it] = counts.get(it, 0) + 1
    meta_ids = set(meta["itemId"])
    ids = [it for it, c in counts.items() if c >= config.MIN_ITEM_OCCURRENCE and it in meta_ids]
    catalog = meta[meta["itemId"].isin(ids)].copy()
    catalog["popularity"] = catalog["itemId"].map(counts).fillna(0).astype("int64")
    id2idx = {it: i for i, it in enumerate(catalog["itemId"])}
    return catalog, id2idx


def summarize_counts(full, sub, meta, catalog):
    full_inter = sum(len(tr) for tr in full["train"]) + sum(len(te) for te in full["test"])
    sub_inter = sum(len(tr) for tr in sub["train"]) + sum(len(te) for te in sub["test"])
    cat_set = set(catalog["itemId"])
    cat_inter = sum(1 for tr in sub["train"] for it in tr if it in cat_set)
    return pd.DataFrame([
        ("users", len(full), len(sub), len(sub)),
        ("items", len(meta), len(catalog), len(catalog)),
        ("interactions", full_inter, sub_inter, cat_inter),
    ], columns=["entity", "full", "after_user_filter", "after_catalog"])


def counts_train_test(sub):
    tp = tn = tep = ten = 0
    for tr, te in zip(sub["train"], sub["test"]):
        tp += sum(1 for v in tr.values() if v == 1)
        tn += sum(1 for v in tr.values() if v == 0)
        tep += sum(1 for v in te.values() if v == 1)
        ten += sum(1 for v in te.values() if v == 0)
    return tp, tn, tep, ten