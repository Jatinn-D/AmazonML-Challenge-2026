# =====================================================================
# Version 9 additions. v9 = v5 cleaning, shortlist and features (best single version, 0.9709)
#                         + v8 features (rarity, sound-alike codes, rank)
#                         + v7 keys and look-alike checks (house number, legal form)
#                         + NEW "does this record fit ANOTHER business better?" signals
#                         + a smarter final decision.
# Needs the cells before it: v5 core (cleaning, shortlist, features), v7 keys, v8 code.
# =====================================================================

# ---------------------------------------------------------------------
# 1. Competition signals ("fits another business better").
#    Each Source 2/3 record belongs to at most ONE business. If the record shares strong keys
#    (same name + same house number, same address ...) with some OTHER business of the full
#    Source 1 list, it is probably that other business's record, not ours.
#    The keys of ALL Source 1 businesses are used (not only the training sample), so the
#    signal looks the same in training and on the test file.
# ---------------------------------------------------------------------
# weight of each key type (order = KEY_TYPES: name, nameset, name_num, addr, addr_tok, tok2_num)
KEY_W = np.array([2, 1, 4, 3, 3, 3], np.int32)
NUM_KEYS = (2, 3, 4, 5)          # key types that contain a house number
CMP_FEATS = ["cmp_own", "cmp_other", "cmp_diff", "cmp_n_other", "cmp_other_num", "cmp_own_num", "cmp_other_rel"]

def competition_features(KA, KB, s1row, b, f):
    """KA: keys of ALL Source 1 records (row = row in the full S1 table).
    KB: keys of the candidate pool (row = b). s1row, b: the pairs. Adds CMP_FEATS to DataFrame f."""
    n = len(b)
    if n == 0:
        for c in CMP_FEATS: f[c] = np.zeros(0, np.float32)
        return
    ub = np.unique(b)
    kb = KB.filter((pl.col("cnt") <= KCAP) & pl.col("row").is_in(ub)).select(["row", "kt", "kh"]).rename({"row": "b"})
    ka = KA.filter(pl.col("cnt") <= KCAP).select(["row", "kh"]).rename({"row": "s"})
    J = kb.join(ka, on="kh").select(["b", "s", "kt"]).unique()
    wt = pl.DataFrame({"kt": np.arange(len(KEY_W), dtype=np.int8), "w": KEY_W})
    J = J.join(wt, on="kt", how="left")
    S = J.group_by(["b", "s"]).agg(pl.col("w").sum().alias("sc"),
                                   pl.col("kt").is_in(list(NUM_KEYS)).any().alias("num"))
    # per candidate record: best and second-best business, how many businesses share a key
    S = S.sort(["b", "sc"], descending=[False, True])
    top = S.group_by("b", maintain_order=True).agg(
        pl.col("s").first().alias("s1"), pl.col("sc").first().alias("sc1"),
        pl.col("sc").slice(1, 1).first().fill_null(0).alias("sc2"),
        pl.col("s").slice(1, 1).first().alias("s2"),
        pl.len().alias("nb"),
        pl.col("num").sum().alias("nnum"))
    Q = pl.DataFrame({"i": np.arange(n, dtype=np.int64), "b": np.asarray(b, np.int64), "s": np.asarray(s1row, np.int64)})
    Q = Q.join(S.select(["b", "s", "sc", "num"]).with_columns(pl.col("b").cast(pl.Int64), pl.col("s").cast(pl.Int64)),
               on=["b", "s"], how="left")
    Q = Q.join(top.with_columns(pl.col("b").cast(pl.Int64), pl.col("s1").cast(pl.Int64)), on="b", how="left").sort("i")
    own = Q["sc"].fill_null(0).to_numpy().astype(np.float32)
    own_num = Q["num"].fill_null(False).to_numpy().astype(np.int8)
    s1 = Q["s1"].fill_null(-1).to_numpy(); sc1 = Q["sc1"].fill_null(0).to_numpy(); sc2 = Q["sc2"].fill_null(0).to_numpy()
    nb = Q["nb"].fill_null(0).to_numpy(); nnum = Q["nnum"].fill_null(0).to_numpy()
    s_arr = Q["s"].to_numpy()
    other = np.where(s1 == s_arr, sc2, sc1).astype(np.float32)          # best score among OTHER businesses
    f["cmp_own"] = own
    f["cmp_other"] = other
    f["cmp_diff"] = own - other
    f["cmp_n_other"] = (nb - (own > 0)).astype(np.float32)
    f["cmp_other_num"] = (nnum - own_num).astype(np.float32)             # other businesses sharing a house-number key
    f["cmp_own_num"] = own_num
    f["cmp_other_rel"] = np.where(own + other > 0, other / np.maximum(own + other, 1), -1).astype(np.float32)

# ---------------------------------------------------------------------
# 2. All features for one block of pairs
# ---------------------------------------------------------------------
def features_v9(P, Ac, Bc, is_s3, R, KA, KB, a_s1row):
    """P: shortlist pairs (a = row in Ac, b = row in Bc) incl. v7 key columns.
    a_s1row: for each row of Ac, its row in the full Source 1 table (for the competition signals)."""
    f = features_v8(P, Ac, Bc, is_s3, R)                  # v1 + v8 features
    for c in KEY_FEATS + ["from_tfidf"]:                  # v7 key hits
        f[c] = P[c].to_numpy()
    E = exact_features(P, Ac, Bc)                         # v7 look-alike checks
    for c in EXACT_FEATS:
        f[c] = E[c].to_numpy()
    del E
    competition_features(KA, KB, a_s1row[P.a.to_numpy()], P.b.to_numpy(), f)
    f["cand_no_addr"] = (f.cand_addr_len.to_numpy() == 0).astype(np.int8)
    return f

def shortlist_v9(idx, Ac, KA, KB, a_s1row):
    """v1 TF-IDF shortlist + v7 key pairs (pairs sharing a rare key are added even if TF-IDF missed them)."""
    P = idx.query(Ac)
    return merge_key_pairs(P, key_pairs(KA, KB, a_s1row))

def prep_all(df, s1cnt):
    """v5 cleaning (Indian scripts, website names, address parts) + v7 legal form + v8 name words / sound codes.
    addr_n (used by v7 keys and v8 rarity) is v5's cleaned address skeleton."""
    D = prepare(df); add_s1freq(D, s1cnt)
    D["addr_n"] = D["addr_sk"]
    nums = D["nums"]; add_extra(D); D["nums"] = nums         # keep v5's parsed numbers
    return prepare_extra(D)

# ---------------------------------------------------------------------
# 3. Decision. v1/v8: keep a pair if p >= cut-off, each Source 2/3 record goes to its best business.
#    v9 adds a "top-1 rescue": a business with nothing above the cut-off may still keep its single best
#    candidate if that one is above a lower cut-off (an empty answer scores 0 when the business has matches).
# ---------------------------------------------------------------------
def decide_v9(pairs, thr, thr_top=None):
    lo = thr if thr_top is None else min(thr, thr_top)
    d = pairs[pairs.p >= lo].sort_values("p", ascending=False).drop_duplicates("cand_id")
    if thr_top is not None and thr_top < thr:
        first = ~d.s1_id.duplicated()                     # sorted by p: first row of each business = its best
        has_hi = d.s1_id.map(d[d.p >= thr].s1_id.value_counts()).fillna(0).to_numpy() > 0
        d = d[(d.p.to_numpy() >= thr) | (first.to_numpy() & ~has_hi)]
    else:
        d = d[d.p >= thr]
    return d.groupby("s1_id")["cand_id"].apply(set).to_dict()

def decide_polars(lf, thr, thr_top=None):
    """Same rule as decide_v9 on a polars LazyFrame(s1_row, cand_id, p) (used on the test file, low memory)."""
    lo = thr if thr_top is None else min(thr, thr_top)
    d = (lf.filter(pl.col("p") >= lo).collect()
         .sort("p", descending=True).unique(subset="cand_id", keep="first", maintain_order=True))
    if thr_top is not None and thr_top < thr:
        d = d.with_columns(pl.col("p").max().over("s1_row").alias("pmax"),
                           (pl.col("p") == pl.col("p").max().over("s1_row")).alias("is_top"))
        d = d.filter((pl.col("p") >= thr) | (pl.col("is_top") & (pl.col("pmax") < thr)))
        d = d.unique(subset=["s1_row", "cand_id"])
        # keep only one top candidate per rescued business
        d = d.sort("p", descending=True).filter(
            (pl.col("p") >= thr) | (pl.int_range(pl.len()).over("s1_row") == 0))
    return d.select(["s1_row", "cand_id", "p"])

# ---------------------------------------------------------------------
# 4. Empty-address records (idea and code from v2's thread). About half of all missed matches are
#    Source 2/3 records whose address is empty, so only the name can match them. Such a record is searched
#    the other way round: against ALL Source 1 businesses of its country (top KE by name), and a separate
#    model picks its single best owner. These records are removed from the main model's output.
# ---------------------------------------------------------------------
KE = int(os.environ.get("KE", 10))
E_DROP = ("sim_addr", "ask_tset", "ask_ratio", "ask_partial", "num_jacc", "num_contain", "state_rel", "cand_addr_len",
          "rank_s1", "gap_s1", "n_cand_s1", "kx", "hn_eq", "hn_in", "street_ratio", "street_tset", "street_partial",
          "city_jw", "loc_best", "loc_jacc", "unit_rel", "cand_has_street")

def emod_pairs(S1, E, is_s3):
    """S1: ALL prepared Source 1 records (with v7+v8 extra columns); E: prepared empty-address records.
    Returns features with columns s1_row (row in S1) and cand_id."""
    out = []
    for country in E.country.unique():
        s_rows = np.flatnonzero(S1.country.to_numpy() == country)
        Ec = E[E.country == country].reset_index(drop=True)
        if not len(s_rows) or not len(Ec): continue
        Ac = S1.iloc[s_rows].reset_index(drop=True); add_freq(Ac, Ec)      # v5 name-rarity columns
        v = TfidfVectorizer(analyzer="char", ngram_range=(3, 3), dtype=np.float32, sublinear_tf=True)
        MA = v.fit_transform(Ac.name_skc.to_numpy()).T.tocsr()
        Cm = sp_matmul_topn(v.transform(Ec.name_skc.to_numpy()), MA, top_n=KE, threshold=0.1, n_threads=N_CPU).tocoo()
        del MA
        P = pd.DataFrame({"a": Cm.col.astype(np.int64), "b": Cm.row.astype(np.int64), "sim_name": Cm.data,
                          "sim_addr": np.nan, "kx": np.int8(0)})
        F = features(P, Ac, Ec, is_s3).drop(columns=list(E_DROP), errors="ignore")
        a, b = P.a.to_numpy(), P.b.to_numpy()
        phonetic_features(a, b, Ac, Ec, F)                                  # v8 sound-alike codes
        la, lb = Ac.legal.to_numpy()[a], Ec.legal.to_numpy()[b]             # v7 legal form check
        F["legal_rel"] = np.array([-1 if (not x or not y) else int(x == y) for x, y in zip(la, lb)], np.int8)
        F["s1_row"] = s_rows[a]; F["cand_id"] = Ec.entity_id.to_numpy()[b]
        F["s1_skc"] = Ac.name_skc.to_numpy()[a]
        out.append(F); log("empty-address", country, "S3" if is_s3 else "S2", "records", len(Ec), "pairs", len(P))
        del Ac, P, Cm; gc.collect()
    return pd.concat(out, ignore_index=True) if out else None

def emod_context(F, namefreq):
    v = F.nb_tset.to_numpy() + F.nsk_jw.to_numpy() * 100 + F.sim_name.to_numpy() * 100
    t = pd.DataFrame({"c": F.cand_id.to_numpy(), "v": v}); g = t.groupby("c")["v"]
    F["r_rank"] = g.rank(ascending=False, method="min").to_numpy(np.float32)
    F["r_gap"] = (g.transform("max").to_numpy() - v).astype(np.float32)
    sec = t.sort_values(["c", "v"], ascending=[True, False]); sec["r"] = sec.groupby("c").cumcount()
    F["r_margin"] = (v - F.cand_id.map(sec[sec.r == 1].set_index("c").v).fillna(0).to_numpy()).astype(np.float32)
    F["r_n"] = g.transform("size").to_numpy(np.float32)
    F["r_n_exact"] = F.groupby("cand_id").name_exact.transform("sum").astype(np.float32)
    gs = pd.DataFrame({"s": F.s1_row.to_numpy(), "v": v}).groupby("s")["v"]
    F["f_n"] = gs.transform("size").to_numpy(np.float32)
    F["f_rank"] = gs.rank(ascending=False, method="min").to_numpy(np.float32)
    F["s1_name_freq"] = F.s1_skc.map(namefreq).fillna(1).to_numpy(np.float32)
    return F.drop(columns="s1_skc")

def name_freq(S1):
    f = S1.groupby("name_skc").size()
    return f[f > 1]

E_PARAMS = dict(n_estimators=600, learning_rate=0.05, num_leaves=127, min_child_samples=50, subsample=0.8,
                subsample_freq=1, colsample_bytree=0.8, verbose=-1)

def emod_best(e):
    """e: DataFrame(s1 key, cand_id, p). Each empty-address record -> its single best business."""
    return e.sort_values("p", ascending=False).drop_duplicates("cand_id")

# ---------------------------------------------------------------------
# 5. Stage 2 (code from v2's thread): look at all candidates of a business together.
#    One business shows up about 3 times across Source 2/3 and the copies look alike, so a candidate that
#    resembles the business's other strong candidates is more likely right. Stage 1 = a quick model on all
#    features; candidates below KEEP_P are dropped; stage 2 adds these "support" features and the final models
#    are trained on them.
# ---------------------------------------------------------------------
STAGE2 = int(os.environ.get("STAGE2", 1))
KEEP_P = 0.01        # stage-1 filter
MAX_CAND = int(os.environ.get("MAX_CAND", 20))   # organizers' update: small candidate set per business. After stage 1
                                                  # each business keeps at most this many candidates (both sources together)
MAX_CAND_E = 5       # ... plus at most this many empty-address candidates (p >= KEEP_P)

def cap_mask(key, p, k=MAX_CAND, lo=KEEP_P):
    """True for rows with p >= lo that are among the k best of their business."""
    r = pd.DataFrame({"k": key, "p": p}).groupby("k")["p"].rank(ascending=False, method="first").to_numpy()
    return (p >= lo) & (r <= k)
K_CTX = 8            # each candidate is compared with this many of the business's best candidates
S2_EXTRA = ["p1", "p1_rank", "p1_max", "p1_2nd", "p1_sum", "p1_rel", "n_hi", "n_kept",
            "sup_max", "sup_sum", "sup_cnt", "sup_name_max", "sup_addr_max", "sup_other_src"]
P1_PARAMS = dict(n_estimators=300, learning_rate=0.1, num_leaves=255, min_child_samples=100, subsample=0.8,
                 subsample_freq=1, colsample_bytree=0.8, verbose=-1)

def stage2_features(key, p1, cname, caddr, is_s3, K=K_CTX):
    d = pd.DataFrame({"key": key, "p1": p1.astype(np.float32), "row": np.arange(len(key)), "s3": is_s3})
    d = d.sort_values(["key", "p1"], ascending=[True, False], kind="stable")
    g = d.groupby("key", sort=False)
    d["p1_rank"] = (g.cumcount() + 1).astype(np.float32)
    d["p1_max"] = g.p1.transform("max")
    d["p1_2nd"] = d.key.map(d[d.p1_rank == 2].set_index("key").p1).fillna(0).to_numpy(np.float32)
    d["p1_sum"] = g.p1.transform("sum")
    d["p1_rel"] = d.p1 / d.p1_max.clip(lower=1e-6)
    d["n_hi"] = (d.p1 > 0.5).groupby(d.key).transform("sum").astype(np.float32)
    d["n_kept"] = g.p1.transform("size").astype(np.float32)
    top = d[d.p1_rank <= K][["key", "row", "p1", "s3"]]
    j = top.merge(top, on="key", suffixes=("", "_o"))
    j = j[j.row != j.row_o]
    r, ro = j.row.to_numpy(), j.row_o.to_numpy()
    sn = cpdist(cname[r].tolist(), cname[ro].tolist(), scorer=fuzz.token_set_ratio, workers=N_CPU).astype(np.float32) / 100
    sa = cpdist(caddr[r].tolist(), caddr[ro].tolist(), scorer=fuzz.token_set_ratio, workers=N_CPU).astype(np.float32) / 100
    po = j.p1_o.to_numpy()
    s = (sn + sa) / 2
    j = pd.DataFrame({"row": r, "w": po * s, "strong": ((s > 0.85) & (po > 0.5)).astype(np.int8),
                      "wn": po * sn, "wa": po * sa, "wx": np.where(j.s3.to_numpy() != j.s3_o.to_numpy(), po * s, 0)})
    agg = j.groupby("row").agg(sup_max=("w", "max"), sup_sum=("w", "sum"), sup_cnt=("strong", "sum"),
                               sup_name_max=("wn", "max"), sup_addr_max=("wa", "max"), sup_other_src=("wx", "max"))
    d = d.set_index("row").sort_index().join(agg)
    return d[S2_EXTRA].fillna(0).astype(np.float32).reset_index(drop=True)

def stage2_in_chunks(key, *cols, chunk=200_000):
    order = np.argsort(key, kind="stable"); ks = key[order]
    uk = np.unique(ks); out = []
    for i in range(0, len(uk), chunk):
        lo, hi = np.searchsorted(ks, uk[i]), np.searchsorted(ks, uk[min(i + chunk, len(uk)) - 1], side="right")
        sel = order[lo:hi]
        f = stage2_features(key[sel], *[c[sel] for c in cols]); f.index = sel; out.append(f)
    return pd.concat(out).sort_index().reset_index(drop=True)

# ---------------------------------------------------------------------
# 6. Stage 0 (v5's cheap first stage + v7 key hits): the wide shortlist (~106 per business) is scored with a few fast
#    features by a small LightGBM, and only the best K0 per business and source go on to the full (slow) features.
#    This keeps the test run inside Kaggle's 12 hours and the candidate list small.
# ---------------------------------------------------------------------
K0 = int(os.environ.get("K0", 10))
CHEAP9 = CHEAP + KEY_FEATS + ["from_tfidf"]

def cheap9(P, A, B):
    return np.hstack([cheap_features(P, A, B), P[KEY_FEATS + ["from_tfidf"]].to_numpy(np.float32)])

def recompute_context(X, cols, group):
    """Context features depend on which candidates are in the list: recompute them after pruning.
    X: float32 array (rows = kept pairs), cols: its column names, group: business (+ source) of each row."""
    ix = {c: i for i, c in enumerate(cols)}
    f = pd.DataFrame({c: X[:, ix[c]] for c in ("nsk_tset", "ask_tset", "rn_cos", "ra_cos", "nch_cos", "ph_tset")})
    context_features(f, group)                          # v5: rank_s1, gap_s1, n_cand_s1
    rank_features(np.asarray(group), f)                  # v8: combo, rk_*, gap_*, combo_lead, combo_z, n_close
    for c in f.columns:
        if c in ix:
            X[:, ix[c]] = f[c].to_numpy(np.float32)
    return X
