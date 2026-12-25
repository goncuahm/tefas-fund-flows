# ╔══════════════════════════════════════════════════════════════════╗
# ║  04 REVISION ANALYSES (run after 03, same session)               ║
# ║  C1 inference across bandwidths | C2 return chasing (Gelbach) |  ║
# ║  C3 delayed valuation | C4 lagged flows | C5 benchmarks |        ║
# ║  C6 inflows/outflows | D1 reconciling (2) and (3) | D2 block     ║
# ║  bootstrap, event-time figure, category differences | D3 extended║
# ║  controls and risk adjustment | D4 execution delays | D5 explicit║
# ║  settlement backtest | D6 data construction | D7 pension mandates║
# ║  | E1 permutation inference. Writes revision_R1_results.*        ║
# ╚══════════════════════════════════════════════════════════════════╝
import json, time
import numpy as np
import pandas as pd

T0 = time.time()
H = HEADLINE_H                     # 21
LAGS = [10, 21, 42, 63]
LOG, RES = [], {}


def say(s=""):
    print(s)
    LOG.append(str(s))


def hdr(t):
    say("\n" + "=" * 78)
    say(t)
    say("=" * 78)


def fmt(m, t):
    return f"{m*1e4:8.2f}{stars(t):<3}({t:+.2f})"


def nw_bp(x, lags=NW_LAGS):
    m, t, n = nw(x, lags)
    return dict(coef_bp=m * 1e4 if m == m else None, t=t, n=n)


CATS = MU["cats"]
ALL = list(MU["P"].columns)
EQ = [c for c in ALL if CATS[c] == "EQUITY"]
CORE_CATS = {"EQUITY", "DEBT", "GOLD", "PARTICIPATION", "VARIABLE", "MIXED", "PRECIOUS"}
CORE = [c for c in ALL if CATS[c] in CORE_CATS]
DATES = list(MU["P"].index)

# ──────────────────────────────────────────────────────────────────
#  Generic daily Fama-MacBeth engine
#   fe = "none"    : pooled cross-section, every regressor z-scored
#                    (identical to specification (1) of Table 2)
#   fe = "catdate" : category x date fixed effects, flow z-scored and
#                    other regressors demeaned within each category-day
#                    cell of >= MIN_CAT_FUNDS funds (identical to (3))
#   "fpos"/"fneg"  : positive / negative part of flow, both divided by
#                    the cross-sectional s.d. of flow, so coefficients are
#                    per one s.d. of flow and directly comparable
# ──────────────────────────────────────────────────────────────────
def _design(sub, xvars, fe):
    if fe == "none":
        sd = sub["flow"].std(ddof=0)
        cols = []
        for v in xvars:
            if v == "fpos":
                cols.append((sub["flow"].clip(lower=0) / sd).values)
            elif v == "fneg":
                cols.append((sub["flow"].clip(upper=0) / sd).values)
            else:
                cols.append(zs(sub[v]).values)
        return np.column_stack([np.ones(len(sub))] + cols), sub["y"].values
    parts_X, parts_y = [], []
    for _, g in sub.groupby("cat"):
        if len(g) < MIN_CAT_FUNDS:
            continue
        sd = g["flow"].std(ddof=0)
        if not sd > 0:
            continue
        cols = []
        for v in xvars:
            if v == "flow" or v.startswith("fl"):
                cols.append(zs(g[v]).values)
            elif v == "fpos":
                x = g["flow"].clip(lower=0) / sd
                cols.append((x - x.mean()).values)
            elif v == "fneg":
                x = g["flow"].clip(upper=0) / sd
                cols.append((x - x.mean()).values)
            else:
                cols.append((g[v] - g[v].mean()).values)
        parts_X.append(np.column_stack(cols))
        parts_y.append((g["y"] - g["y"].mean()).values)
    if not parts_X:
        return None, None
    Xc = np.vstack(parts_X)
    return np.column_stack([np.ones(len(Xc)), Xc]), np.concatenate(parts_y)


def run_fm(specs, h=H, extra=None, codes=None, yvar=None):
    """specs: {name: (xvars, fe, codes_or_None)}. Returns {name: {var: pd.Series dated}}."""
    extra = extra or {}
    out = {k: {v: {} for v in xv} for k, (xv, fe, cd) in specs.items()}
    cols_all = codes if codes is not None else ALL
    for d in DATES:
        base = {
            "y": MU["fwd"][h].loc[d, cols_all] if yvar is None else yvar.loc[d, cols_all],
            "flow": MU["F"].loc[d, cols_all],
            "r1": MU["ctrl"]["r1"].loc[d, cols_all],
            "r5": MU["ctrl"]["r5"].loc[d, cols_all],
            "r21": MU["ctrl"]["r21"].loc[d, cols_all],
        }
        for k, X in extra.items():
            base[k] = X.loc[d, cols_all] if d in X.index else pd.Series(np.nan, index=cols_all)
        df = pd.DataFrame(base)
        df["cat"] = [CATS.get(c, "OTHER") for c in df.index]
        for name, (xvars, fe, cd) in specs.items():
            need = ["y", "flow"] + [v for v in xvars if v not in ("fpos", "fneg", "flow")]
            sub = df.loc[df.index.intersection(cd)] if cd is not None else df
            sub = sub.dropna(subset=need)
            if len(sub) < MIN_FUNDS:
                continue
            X, y = _design(sub, xvars, fe)
            if X is None or len(y) < MIN_FUNDS:
                continue
            if not np.isfinite(X).all():
                continue
            b = np.linalg.lstsq(X, y, rcond=None)[0]
            for j, v in enumerate(xvars):
                out[name][v][d] = b[j + 1]
    return {k: {v: pd.Series(s).sort_index() for v, s in dv.items()} for k, dv in out.items()}


CTRL = ["r1", "r5", "r21"]

# ══════════════════════════════════════════════════════════════════
#  C1 — Newey-West lag length
# ══════════════════════════════════════════════════════════════════
hdr("C1. NEWEY-WEST LAG LENGTH, 21-DAY HORIZON")
say("  Overlapping 21-day forward returns induce MA(20) dependence in the daily")
say("  coefficient series. Columns re-estimate the t-statistic with 10, 21, 42")
say("  and 63 lags; the last column averages 21 non-overlapping subsamples")
say("  (every 21st cross-section, one per starting offset) with plain OLS")
say("  standard errors, which needs no lag choice at all.")

fm_c1 = run_fm({
    "(0) pooled, no controls":          (["flow"], "none", None),
    "(1) pooled, past-return controls": (["flow"] + CTRL, "none", None),
    "(3) category x date FE":           (["flow"] + CTRL, "catdate", None),
    "equity funds only":                (["flow"] + CTRL, "none", EQ),
    "domestic liquid core, cat x date": (["flow"] + CTRL, "catdate", CORE),
})


def nonoverlap(s, step=H):
    ms, ts = [], []
    for off in range(step):
        x = s.iloc[off::step].dropna().values
        if len(x) < 10:
            continue
        ms.append(x.mean())
        ts.append(x.mean() / (x.std(ddof=1) / np.sqrt(len(x))))
    if not ts:
        return np.nan, np.nan, np.nan, 0
    return np.mean(ms), np.median(ts), np.min(ts), len(ts)


say(f"\n  {'specification':<36}{'coef':>8}" + "".join(f"{'NW'+str(l):>9}" for l in LAGS)
    + f"{'non-ovl t (med/min)':>22}")
RES["C1"] = {}
for name, dv in fm_c1.items():
    s = dv["flow"]
    row = {f"t_nw{l}": nw(s, l)[1] for l in LAGS}
    m_no, t_med, t_min, k = nonoverlap(s)
    row.update(coef_bp=s.mean() * 1e4, n=len(s), t_nonoverlap_median=t_med,
               t_nonoverlap_min=t_min, coef_nonoverlap_bp=m_no * 1e4)
    RES["C1"][name] = row
    say(f"  {name:<36}{row['coef_bp']:8.2f}" + "".join(f"{row['t_nw'+str(l)]:>9.2f}" for l in LAGS)
        + f"{t_med:>13.2f} / {t_min:.2f}")
# Table 2 specification (2), category dummies, from the original routine
_, c2_list, _, _ = fm_variants(MU, H)
c2s = pd.Series(c2_list)
row = {f"t_nw{l}": nw(c2s, l)[1] for l in LAGS}
row["coef_bp"] = c2s.mean() * 1e4
RES["C1"]["(2) + category dummies"] = row
say(f"  {'(2) + category dummies':<36}{row['coef_bp']:8.2f}"
    + "".join(f"{row['t_nw'+str(l)]:>9.2f}" for l in LAGS) + f"{'(n/a: undated)':>22}")
say("\n  Automatic bandwidth (Newey-West 1994 rule, 4(T/100)^(2/9)) for T = "
    f"{len(fm_c1['(1) pooled, past-return controls']['flow'])}: "
    f"{int(np.floor(4 * (len(fm_c1['(1) pooled, past-return controls']['flow']) / 100) ** (2 / 9)))} lags")

# ══════════════════════════════════════════════════════════════════
#  C2 — return chasing
# ══════════════════════════════════════════════════════════════════
hdr("C2. RETURN CHASING: THREE PIECES OF DIRECT EVIDENCE")

# (a) flow-performance sensitivity: flow_t on past returns
say("\n  (a) Do flows chase past returns? Daily cross-sections of z(flow_t) on")
say("      z-scored 1-, 5- and 21-day past returns (Fama-MacBeth, NW 21 lags).")
fp = {v: {} for v in CTRL}
r2s = []
for d in DATES:
    df = pd.DataFrame({"f": MU["F"].loc[d], "r1": MU["ctrl"]["r1"].loc[d],
                       "r5": MU["ctrl"]["r5"].loc[d], "r21": MU["ctrl"]["r21"].loc[d]}).dropna()
    if len(df) < MIN_FUNDS:
        continue
    y = zs(df["f"]).values
    X = np.column_stack([np.ones(len(df))] + [zs(df[c]).values for c in CTRL])
    try:
        b = np.linalg.solve(X.T @ X, X.T @ y)
    except np.linalg.LinAlgError:
        continue
    e = y - X @ b
    r2s.append(1 - e.var() / y.var() if y.var() > 0 else np.nan)
    for j, v in enumerate(CTRL):
        fp[v][d] = b[j + 1]
RES["C2a"] = {}
for v in CTRL:
    m, t, n = nw(pd.Series(fp[v]).sort_index(), 21)
    RES["C2a"][v] = dict(coef=m, t=t, n=n)
    say(f"      past {v[1:]:>2}-day return   slope {m:+.4f}   (t = {t:+.2f})")
RES["C2a"]["mean_R2"] = float(np.nanmean(r2s))
say(f"      mean cross-sectional R^2 = {np.nanmean(r2s):.4f}")

# (b) Gelbach (2016) decomposition of the drop from (0) to (1)
say("\n  (b) Gelbach (2016) decomposition. On each day's common sample, the drop")
say("      in the flow coefficient from (0) to (1) equals sum_k Gamma_k x beta_k,")
say("      where Gamma_k is the slope of past return k on flow and beta_k is the")
say("      coefficient on past return k in (1). This identity attributes the drop")
say("      to each past-return horizon, with its own standard error.")
contrib = {v: {} for v in CTRL}
b_base, b_full = {}, {}
for d in DATES:
    df = day_frame(MU, d, None, H)
    if len(df) < MIN_FUNDS:
        continue
    zf = zs(df["flow"]).values
    Z = {v: zs(df[v]).values for v in CTRL}
    y = df["y"].values
    Xb = np.column_stack([np.ones(len(df)), zf])
    Xf = np.column_stack([np.ones(len(df)), zf] + [Z[v] for v in CTRL])
    try:
        bb = np.linalg.solve(Xb.T @ Xb, Xb.T @ y)
        bf = np.linalg.solve(Xf.T @ Xf, Xf.T @ y)
    except np.linalg.LinAlgError:
        continue
    b_base[d], b_full[d] = bb[1], bf[1]
    for j, v in enumerate(CTRL):
        gam = np.linalg.lstsq(Xb, Z[v], rcond=None)[0][1]
        contrib[v][d] = gam * bf[j + 2]
sb, sf = pd.Series(b_base).sort_index(), pd.Series(b_full).sort_index()
drop = sb - sf
RES["C2b"] = dict(base=nw_bp(sb, 21), full=nw_bp(sf, 21), drop=nw_bp(drop, 21),
                  share_explained=float(drop.mean() / sb.mean()))
say(f"      flow, no controls         {fmt(*nw(sb, 21)[:2])}")
say(f"      flow, with controls       {fmt(*nw(sf, 21)[:2])}")
say(f"      total drop                {fmt(*nw(drop, 21)[:2])}   "
    f"= {drop.mean()/sb.mean()*100:.1f}% of the raw coefficient")
for v in CTRL:
    s = pd.Series(contrib[v]).sort_index()
    m, t, n = nw(s, 21)
    RES["C2b"]["via_" + v] = dict(coef_bp=m * 1e4, t=t, share_of_drop=float(s.mean() / drop.mean()))
    say(f"        via past {v[1:]:>2}-day return  {fmt(m, t)}   "
        f"({s.mean()/drop.mean()*100:5.1f}% of the drop)")

# (c) predicted vs residual flow
say("\n  (c) Each day, flow is split into the part predicted by past returns and")
say("      the residual. Both parts are scaled by the s.d. of total flow and")
say("      entered together, with no return controls.")
pc, rc = {}, {}
for d in DATES:
    df = day_frame(MU, d, None, H)
    if len(df) < MIN_FUNDS:
        continue
    Xr = np.column_stack([np.ones(len(df))] + [df[v].values for v in CTRL])
    try:
        g = np.linalg.lstsq(Xr, df["flow"].values, rcond=None)[0]
    except np.linalg.LinAlgError:
        continue
    fhat = Xr @ g
    res = df["flow"].values - fhat
    sd = df["flow"].std(ddof=0)
    X = np.column_stack([np.ones(len(df)), (fhat - fhat.mean()) / sd, res / sd])
    b = np.linalg.lstsq(X, df["y"].values, rcond=None)[0]
    pc[d], rc[d] = b[1], b[2]
sp_, sr_ = pd.Series(pc).sort_index(), pd.Series(rc).sort_index()
RES["C2c"] = dict(predicted=nw_bp(sp_, 21), residual=nw_bp(sr_, 21),
                  diff=nw_bp(sp_ - sr_, 21))
say(f"      performance-predicted flow  {fmt(*nw(sp_, 21)[:2])}")
say(f"      residual (unexplained) flow {fmt(*nw(sr_, 21)[:2])}")
say(f"      difference                  {fmt(*nw(sp_ - sr_, 21)[:2])}")

# ══════════════════════════════════════════════════════════════════
#  C3 — delayed NAV adjustment
# ══════════════════════════════════════════════════════════════════
hdr("C3. DELAYED NAV ADJUSTMENT: TWO NEW TESTS")
R = MU["R"]

# higher-order autocorrelation, by category
say("\n  (a) Higher-order autocorrelation: mean of sum_{k=1..5} AC(k) by category")
ac = {}
for c in ALL:
    x = R[c].dropna()
    if len(x) < MIN_OBS:
        continue
    ac[c] = [x.autocorr(k) for k in range(1, 6)]
acdf = pd.DataFrame(ac, index=[f"AC{k}" for k in range(1, 6)]).T
acdf["sum5"] = acdf.sum(axis=1)
acdf["cat"] = [CATS[c] for c in acdf.index]
tab_ac = acdf.groupby("cat")[["AC1", "AC2", "AC3", "AC4", "AC5", "sum5"]].mean()
tab_ac["funds"] = acdf.groupby("cat").size()
RES["C3a"] = tab_ac.round(4).to_dict(orient="index")
say(f"      {'category':<14}{'funds':>6}" + "".join(f"{k:>8}" for k in ["AC1","AC2","AC3","AC4","AC5","sum1-5"]))
for cat, r_ in tab_ac.sort_values("sum5", ascending=False).iterrows():
    say(f"      {cat:<14}{int(r_['funds']):>6}" + "".join(f"{r_[k]:>8.3f}" for k in
                                                     ["AC1","AC2","AC3","AC4","AC5","sum5"]))

# Dimson lagged-category betas, leave-one-out category return
say("\n  (b) Dimson (1979) regressions, fund by fund: r_i,t on the leave-one-out")
say("      equal-weighted return of its own category at t, t-1 and t-2. A fund")
say("      whose NAV adjusts with a delay loads on the lagged category returns.")
say("      Flagged: lag-beta sum (b1+b2) > 0 with t > 1.96.")
LOO = pd.DataFrame(index=R.index, columns=R.columns, dtype=float)
for cat in set(CATS.values()):
    cols = [c for c in ALL if CATS[c] == cat]
    if len(cols) < 3:
        continue
    S = R[cols].sum(axis=1, min_count=1)
    N = R[cols].notna().sum(axis=1)
    for c in cols:
        LOO[c] = ((S - R[c]) / (N - 1)).where(R[c].notna() & (N > 2))
dim = {}
for c in ALL:
    m = pd.concat([R[c], LOO[c], LOO[c].shift(1), LOO[c].shift(2)], axis=1).dropna()
    if len(m) < MIN_OBS:
        continue
    y = m.iloc[:, 0].values
    X = np.column_stack([np.ones(len(m)), m.iloc[:, 1:].values])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    s2 = e @ e / (len(y) - X.shape[1])
    V = s2 * np.linalg.inv(X.T @ X)
    w = np.array([0, 0, 1, 1])
    lagsum = b @ w
    se = np.sqrt(w @ V @ w)
    dim[c] = dict(b0=b[1], b1=b[2], b2=b[3], lagsum=lagsum, t_lag=lagsum / se if se > 0 else np.nan)
dim = pd.DataFrame(dim).T
dim["cat"] = [CATS[c] for c in dim.index]
dim["stale"] = (dim["lagsum"] > 0) & (dim["t_lag"] > 1.96)
tab_dim = dim.groupby("cat").agg(funds=("b0", "size"), b0=("b0", "mean"), b1=("b1", "mean"),
                                 b2=("b2", "mean"), lagsum=("lagsum", "mean"),
                                 share_flagged=("stale", "mean"))
RES["C3b_by_category"] = tab_dim.round(4).to_dict(orient="index")
say(f"      {'category':<14}{'funds':>6}{'b0':>8}{'b1':>8}{'b2':>8}{'b1+b2':>8}{'flagged':>9}")
for cat, r_ in tab_dim.sort_values("lagsum", ascending=False).iterrows():
    say(f"      {cat:<14}{int(r_['funds']):>6}{r_['b0']:>8.3f}{r_['b1']:>8.3f}{r_['b2']:>8.3f}"
        f"{r_['lagsum']:>8.3f}{r_['share_flagged']*100:>8.1f}%")
stale = set(dim.index[dim["stale"]])
say(f"      flagged funds: {len(stale)} of {len(dim)}")

# exclusion test + expected catch-up control
say("\n  (c) Re-estimation (i) excluding every flagged fund and (ii) adding, as a")
say("      control, the catch-up a fund's own lag structure implies for the")
say("      forward window: b1_i x LOO_i,t+1 + b2_i x LOO_i,t (returns on day t+2,")
say("      the first day of the forward window, owed to category moves already")
say("      realised by the execution date).")
B1 = pd.Series(dim["b1"]).reindex(ALL)
B2 = pd.Series(dim["b2"]).reindex(ALL)
CATCH = LOO.shift(-1).mul(B1, axis=1) + LOO.mul(B2, axis=1)
clean = [c for c in ALL if c not in stale and c in dim.index]
clean_eq = [c for c in EQ if c not in stale and c in dim.index]
fm_c3 = run_fm({
    "all funds, cat x date (baseline)":   (["flow"] + CTRL, "catdate", None),
    "excl. flagged funds, cat x date":     (["flow"] + CTRL, "catdate", clean),
    "all funds + catch-up control":        (["flow"] + CTRL + ["catch"], "catdate", None),
    "equity (baseline)":                   (["flow"] + CTRL, "none", EQ),
    "equity excl. flagged":                (["flow"] + CTRL, "none", clean_eq),
    "equity + catch-up control":           (["flow"] + CTRL + ["catch"], "none", EQ),
}, extra={"catch": CATCH})
RES["C3c"] = {}
say(f"\n      {'specification':<38}{'funds':>7}{'coef (t, NW21)':>22}")
nfunds = {"all funds, cat x date (baseline)": len(ALL), "excl. flagged funds, cat x date": len(clean),
          "all funds + catch-up control": len(ALL), "equity (baseline)": len(EQ),
          "equity excl. flagged": len(clean_eq), "equity + catch-up control": len(EQ)}
for name, dv in fm_c3.items():
    m, t, n = nw(dv["flow"], 21)
    RES["C3c"][name] = dict(coef_bp=m * 1e4, t=t, n=n, funds=nfunds[name])
    extra_txt = ""
    if "catch" in dv:
        mc, tc, _ = nw(dv["catch"], 21)
        RES["C3c"][name]["catch_coef"] = mc
        RES["C3c"][name]["catch_t"] = tc
        extra_txt = f"   [catch-up slope {mc:+.3f}, t={tc:+.2f}]"
    say(f"      {name:<38}{nfunds[name]:>7}{fmt(m, t):>22}{extra_txt}")

# ══════════════════════════════════════════════════════════════════
#  C4 — lagged flows
# ══════════════════════════════════════════════════════════════════
hdr("C4. CONTROLLING FOR LAGGED FLOWS")
F = MU["F"]
FL1 = F.shift(1)
FL2_5 = F.shift(2).rolling(4, min_periods=3).sum()
FL6_21 = F.shift(6).rolling(16, min_periods=12).sum()
say("\n  Persistence: mean daily cross-sectional correlation of flow_t with lagged flow")
pers = {}
for nm, L in (("flow t-1", FL1), ("flow t-2..t-5", FL2_5), ("flow t-6..t-21", FL6_21)):
    sl = {}
    for d in DATES[25:]:
        df = pd.DataFrame({"f": F.loc[d], "l": L.loc[d]}).dropna()
        if len(df) < MIN_FUNDS:
            continue
        sl[d] = np.corrcoef(df["f"], df["l"])[0, 1]
    m, t, n = nw(pd.Series(sl).sort_index(), 21)
    pers[nm] = dict(corr=m, t=t)
    say(f"      corr(flow_t, {nm:<15}) = {m:.3f}  (t = {t:+.2f})")
RES["C4_persistence"] = pers
LAGF = ["fl1", "fl2_5", "fl6_21"]
fm_c4 = run_fm({
    "pooled (1)":                  (["flow"] + CTRL, "none", None),
    "pooled (1) + lagged flows":   (["flow"] + CTRL + LAGF, "none", None),
    "cat x date (3)":              (["flow"] + CTRL, "catdate", None),
    "cat x date (3) + lagged flows": (["flow"] + CTRL + LAGF, "catdate", None),
    "equity":                      (["flow"] + CTRL, "none", EQ),
    "equity + lagged flows":       (["flow"] + CTRL + LAGF, "none", EQ),
}, extra={"fl1": FL1, "fl2_5": FL2_5, "fl6_21": FL6_21})
RES["C4"] = {}
say(f"\n      {'specification':<32}{'flow_t':>20}{'flow t-1':>12}{'t-2..t-5':>12}{'t-6..t-21':>12}")
for name, dv in fm_c4.items():
    m, t, _ = nw(dv["flow"], 21)
    RES["C4"][name] = dict(coef_bp=m * 1e4, t=t)
    line = f"      {name:<32}{fmt(m, t):>20}"
    for v in LAGF:
        if v in dv:
            mv, tv, _ = nw(dv[v], 21)
            RES["C4"][name][v] = dict(coef_bp=mv * 1e4, t=tv)
            line += f"{mv*1e4:>7.2f}({tv:+.2f})"
    say(line)
say("      (lagged-flow regressors are z-scored, within each category-day cell")
say("       under cat x date FE, so all flow coefficients are per one s.d.)")

# ══════════════════════════════════════════════════════════════════
#  C5 — benchmarks
# ══════════════════════════════════════════════════════════════════
hdr("C5. CATEGORY-MATCHED AND EQUITY-ONLY BENCHMARKS")


def run_strategy(codes):
    held, port, turn, log = {}, [], [], []
    for i in range(21, len(DATES) - 2):
        df = day_frame(MU, DATES[i], codes, 1)
        if len(df) < MIN_FUNDS:
            continue
        rk = df["flow"].rank(method="first")
        q = np.ceil(rk / len(rk) * N_PORTFOLIOS).astype(int).clip(1, N_PORTFOLIOS)
        target = set(df.index[q == N_PORTFOLIOS])
        elig = {f for f, e in held.items() if i >= e}
        locked = set(held) - elig
        room = max(len(target) - len(locked), 0)
        # deterministic: fill free slots with the highest-flow new entrants first
        incoming = sorted(target - set(held), key=lambda f: (-df.at[f, "flow"], f))[:room]
        nh = {f: held[f] for f in locked}
        for f in (elig & target):
            nh[f] = i + HOLD_DAYS
        for f in incoming:
            nh[f] = i + HOLD_DAYS
        turn.append(len(incoming) / max(len(nh), 1))
        held = nh
        if held and (i + 2) < len(DATES):
            d2 = DATES[i + 2]
            r = MU["R"].loc[d2, list(held)].dropna()
            if len(r):
                port.append((d2, r.mean()))
                log.append((d2, list(r.index)))
    return pd.Series(dict(port)), dict(log), float(np.mean(turn))


catret = pd.DataFrame({cat: MU["R"][[c for c in ALL if CATS[c] == cat]].mean(axis=1)
                       for cat in set(CATS.values())})
port_all, log_all, turn_all = run_strategy(None)
cm = pd.Series({d: np.nanmean([catret.at[d, CATS[c]] for c in fs]) for d, fs in log_all.items()})
ew = MU["R"].loc[port_all.index].mean(axis=1)
eq_ew = MU["R"].loc[port_all.index, EQ].mean(axis=1)
comp = pd.Series([CATS[c] for fs in log_all.values() for c in fs]).value_counts(normalize=True)
say("\n  Average composition of the high-flow portfolio (share of holdings):")
say("      " + ", ".join(f"{k} {v*100:.1f}%" for k, v in comp.items()))
RES["C5_composition"] = comp.round(4).to_dict()

rf_al = RF.reindex(port_all.index)
ok = rf_al.notna()
rows = {}
for lbl, b in (("equal-weighted, all funds (paper)", ew),
               ("category-matched", cm),
               ("equity funds, equal-weighted", eq_ew)):
    dif = (port_all[ok] - b.reindex(port_all.index)[ok]).dropna()
    m10 = nw(dif, 10)
    m21 = nw(dif, 21)
    pb = perf_excess(b.reindex(port_all.index)[ok], rf_al[ok])
    rows[lbl] = dict(bench_excess_ann=pb["ann"], bench_sharpe=pb["sharpe"],
                     diff_ann_pp=dif.mean() * TRADING_DAYS * 100, t_nw10=m10[1], t_nw21=m21[1])
pp_ = perf_excess(port_all[ok], rf_al[ok])
say(f"\n  High-flow quintile: excess return {pp_['ann']:.2f}%, Sharpe {pp_['sharpe']:.2f}")
say(f"\n      {'benchmark':<36}{'excess %':>9}{'Sharpe':>8}{'diff pp/yr':>12}{'t NW10':>8}{'t NW21':>8}")
for lbl, r_ in rows.items():
    say(f"      {lbl:<36}{r_['bench_excess_ann']:>9.2f}{r_['bench_sharpe']:>8.2f}"
        f"{r_['diff_ann_pp']:>+12.2f}{r_['t_nw10']:>8.2f}{r_['t_nw21']:>8.2f}")
RES["C5"] = dict(portfolio=dict(excess_ann=pp_["ann"], sharpe=pp_["sharpe"], turnover=turn_all),
                 benchmarks=rows)

# equity-only strategy vs equity benchmark
port_eq, _, turn_eq = run_strategy(EQ)
rf_e = RF.reindex(port_eq.index)
oke = rf_e.notna()
beq = MU["R"].loc[port_eq.index, EQ].mean(axis=1)
dif = (port_eq[oke] - beq[oke]).dropna()
pe_, be_ = perf_excess(port_eq[oke], rf_e[oke]), perf_excess(beq[oke], rf_e[oke])
RES["C5_equity_strategy"] = dict(port_excess=pe_["ann"], port_sharpe=pe_["sharpe"],
                                 bench_excess=be_["ann"], bench_sharpe=be_["sharpe"],
                                 diff_ann_pp=dif.mean() * TRADING_DAYS * 100,
                                 t_nw10=nw(dif, 10)[1], t_nw21=nw(dif, 21)[1], turnover=turn_eq)
say(f"\n  Equity-only strategy (top flow quintile of equity funds) vs equity EW:")
say(f"      portfolio {pe_['ann']:.2f}% (Sharpe {pe_['sharpe']:.2f}), benchmark "
    f"{be_['ann']:.2f}% (Sharpe {be_['sharpe']:.2f}), difference "
    f"{dif.mean()*TRADING_DAYS*100:+.2f} pp/yr, t = {nw(dif,10)[1]:+.2f} (NW10), "
    f"{nw(dif,21)[1]:+.2f} (NW21), turnover {turn_eq*100:.1f}%/day")

# ══════════════════════════════════════════════════════════════════
#  C6 — inflows vs outflows
# ══════════════════════════════════════════════════════════════════
hdr("C6. INFLOWS AND OUTFLOWS SEPARATELY")
say("  flow+ = max(flow, 0) and flow- = min(flow, 0), both divided by the daily")
say("  cross-sectional s.d. of flow, entered together. A positive coefficient on")
say("  flow- means larger outflows (more negative flow) predict LOWER returns.")
fm_c6 = run_fm({
    "pooled (1)":     (["fpos", "fneg"] + CTRL, "none", None),
    "cat x date (3)": (["fpos", "fneg"] + CTRL, "catdate", None),
    "equity":         (["fpos", "fneg"] + CTRL, "none", EQ),
})
RES["C6"] = {}
say(f"\n      {'specification':<18}{'inflow (flow+)':>22}{'outflow (flow-)':>22}{'difference':>22}")
for name, dv in fm_c6.items():
    a, b = dv["fpos"], dv["fneg"]
    dd = (a - b).dropna()
    ma, ta, _ = nw(a, 21)
    mb, tb, _ = nw(b, 21)
    md, td, _ = nw(dd, 21)
    RES["C6"][name] = dict(inflow=dict(coef_bp=ma * 1e4, t=ta), outflow=dict(coef_bp=mb * 1e4, t=tb),
                           diff=dict(coef_bp=md * 1e4, t=td))
    say(f"      {name:<18}{fmt(ma, ta):>22}{fmt(mb, tb):>22}{fmt(md, td):>22}")
share_in = float((MU["F"] > 0).sum().sum() / MU["F"].notna().sum().sum())
share_out = float((MU["F"] < 0).sum().sum() / MU["F"].notna().sum().sum())
RES["C6_shares"] = dict(inflow_days=share_in, outflow_days=share_out)
say(f"\n      fund-days with inflow {share_in*100:.1f}%, with outflow {share_out*100:.1f}%")


# ╔══════════════════════════════════════════════════════════════════╗
# ║  REVIEWER 2                                                       ║
# ║   D1  reconcile specifications (2) and (3) on a common sample     ║
# ║   D2  block bootstrap, joint bands for Figure 1, category-        ║
# ║       difference tests with multiple-testing adjustment          ║
# ║   D3  longer momentum, risk and size controls; risk-adjusted      ║
# ║       forward returns                                            ║
# ║   D4  execution delays and valuation characteristics within       ║
# ║       equity funds                                               ║
# ║   D5  backtest with explicit order, settlement and cash           ║
# ║       accounting; reconciliation of 2.60 vs 2.73; holdings list  ║
# ║   D6  data construction: closures, gaps, name changes, point-in-  ║
# ║       time 120-observation rule, official TEFAS fund types        ║
# ║   D7  pension comparison on comparable mandates                   ║
# ╚══════════════════════════════════════════════════════════════════╝
from scipy import stats as _st

rng_bs = np.random.default_rng(RNG_SEED)


def read_meta(f_):
    """date, fund_code, fund_name (and kind) from one daily file, whatever the
    title column is called."""
    t_ = pd.read_csv(f_, encoding="utf-8-sig", low_memory=False)
    dc_ = find_col(t_, [r"^date$", r"tarih"])
    cc_ = find_col(t_, [r"fund_code", r"^code$"])
    tc2 = find_col(t_, [r"fund_name", r"^title$", r"unvan"])
    kc_ = find_col(t_, [r"^kind$"])
    o_ = pd.DataFrame({"date": t_[dc_], "fund_code": t_[cc_].astype(str).str.upper().str.strip(),
                       "fund_name": t_[tc2] if tc2 else ""})
    if kc_:
        o_["kind"] = t_[kc_]
    return o_



def block_boot(x, block, reps=5000):
    """Circular moving-block bootstrap of the mean of a daily coefficient
    series (calendar-time resampling). Returns (lo, hi, p_two_sided)."""
    x = pd.Series(x).dropna().values
    n = len(x)
    if n < 2 * block:
        return np.nan, np.nan, np.nan
    nb = int(np.ceil(n / block))
    xx = np.concatenate([x, x[:block]])
    means = np.empty(reps)
    for r in range(reps):
        st = rng_bs.integers(0, n, nb)
        idx = (st[:, None] + np.arange(block)[None, :]).ravel()[:n]
        means[r] = xx[idx].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    c = means - means.mean()
    p = float((np.abs(c) >= abs(x.mean())).mean())
    return lo, hi, p


def holm(pvals):
    p = np.asarray(pvals, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * p[i]))
        adj[i] = run
    return adj


# ══════════════════════════════════════════════════════════════════
#  D1 — reconcile (2) and (3)
# ══════════════════════════════════════════════════════════════════
hdr("D1. RECONCILING SPECIFICATIONS (2) AND (3) ON A COMMON SAMPLE")
say("  Common sample: each day, funds in category cells with >= MIN_CAT_FUNDS")
say("  funds and complete data, at least two such cells. Steps change ONE thing")
say("  at a time: (a) pooled, (b) + category dummies, (c) within-cell demeaning")
say("  with the same global flow scaling (must equal (b) by Frisch-Waugh-Lovell),")
say("  (d) as (c) but flow standardised within each cell (= specification (3)).")
steps = {k: {} for k in ("a", "b", "c", "d")}
for d in DATES:
    df = day_frame(MU, d, None, H)
    if len(df) < MIN_FUNDS:
        continue
    big = df["cat"].value_counts()[lambda s_: s_ >= MIN_CAT_FUNDS].index
    sub = df[df["cat"].isin(big)].copy()
    if len(sub) < MIN_FUNDS or sub["cat"].nunique() < 2:
        continue
    Z = {c: zs(sub[c]).values for c in ("flow", "r1", "r5", "r21")}
    y = sub["y"].values
    Xa = np.column_stack([np.ones(len(sub))] + [Z[c] for c in ("flow", "r1", "r5", "r21")])
    Dm = pd.get_dummies(sub["cat"], drop_first=True).astype(float).values
    Xb = np.column_stack([Xa, Dm])
    zdf = pd.DataFrame(Z, index=sub.index)
    zdf["cat"] = sub["cat"].values
    zdf["y"] = y
    gm = zdf.groupby("cat")[["flow", "r1", "r5", "r21", "y"]].transform("mean")
    W = zdf[["flow", "r1", "r5", "r21", "y"]] - gm
    Xc = np.column_stack([np.ones(len(W))] + [W[c].values for c in ("flow", "r1", "r5", "r21")])
    fz = sub.groupby("cat")["flow"].transform(lambda v: (v - v.mean()) / v.std(ddof=0)
                                              if v.std(ddof=0) > 0 else v * 0)
    Xd = Xc.copy()
    Xd[:, 1] = fz.values
    for k, X in (("a", Xa), ("b", Xb), ("c", Xc), ("d", Xd)):
        try:
            steps[k][d] = np.linalg.lstsq(X, W["y"].values if k in ("c", "d") else y, rcond=None)[0][1]
        except np.linalg.LinAlgError:
            pass
S = {k: pd.Series(v).sort_index() for k, v in steps.items()}
lab = {"a": "(a) pooled, common sample", "b": "(b) + category dummies",
       "c": "(c) within-cell demeaning, global flow scale", "d": "(d) within-cell flow scale (= (3))"}
RES["D1"] = {}
for k in "abcd":
    m, t, n = nw(S[k], 21)
    RES["D1"][lab[k]] = dict(coef_bp=m * 1e4, t_nw21=t, n=n)
    say(f"      {lab[k]:<48}{fmt(m, t)}  days={n}")
for a_, b_, nm in (("b", "a", "category dummies (b)-(a)"), ("c", "b", "FWL check (c)-(b), must be 0"),
                   ("d", "c", "within-cell scaling (d)-(c)")):
    dd = (S[a_] - S[b_]).dropna()
    m, t, _ = nw(dd, 21)
    RES["D1"][nm] = dict(coef_bp=m * 1e4, t_nw21=t, max_abs_daily=float(dd.abs().max()))
    say(f"      {nm:<48}{fmt(m, t)}   max |daily diff| = {dd.abs().max():.2e}")
say("      Original Table 2 values, for comparison: (1) 6.47, (2) 5.73, (3) 4.78.")

# ══════════════════════════════════════════════════════════════════
#  D2 — inference
# ══════════════════════════════════════════════════════════════════
hdr("D2. INFERENCE: BLOCK BOOTSTRAP, JOINT BANDS, CATEGORY DIFFERENCES")
say("\n  (a) Calendar-time circular block bootstrap of the daily coefficient")
say("      series (5,000 draws). 95% interval in bp, two-sided p-value.")
say(f"      {'specification':<36}{'coef':>8}" +
    "".join(f"{'block '+str(b):>24}" for b in (21, 42, 63)))
RES["D2a"] = {}
for name, dv in list(fm_c1.items()):
    s = dv["flow"]
    row = {"coef_bp": s.mean() * 1e4}
    line = f"      {name:<36}{s.mean()*1e4:8.2f}"
    for b in (21, 42, 63):
        lo, hi, p = block_boot(s, b)
        row[f"block{b}"] = dict(lo_bp=lo * 1e4, hi_bp=hi * 1e4, p=p)
        line += f"   [{lo*1e4:6.2f},{hi*1e4:6.2f}] p={p:.3f}"
    RES["D2a"][name] = row
    say(line)

# (b) Figure 1 with joint inference
say("\n  (b) Figure 1 rebuilt with joint inference. For every decision day the")
say("      60 single-day marginal coefficients are estimated in one pass and")
say("      cumulated, so each day contributes a whole cumulative path. Bands come")
say("      from a 63-day block bootstrap of those paths (pointwise 95% and a")
say("      simultaneous sup-t band), so covariance across horizons is retained.")
K = 60
RS = [MU["R"].shift(-(1 + k)) for k in range(1, K + 1)]


def path_for(spec):
    paths = {}
    for d in DATES:
        df = day_frame(MU, d, None, 1)
        if len(df) < MIN_FUNDS:
            continue
        if spec == "pooled":
            X = np.column_stack([np.ones(len(df))] + [zs(df[c]).values for c in ("flow", "r1", "r5", "r21")])
            rows = df.index
            Xuse = X
            demean_y = None
        else:
            big = df["cat"].value_counts()[lambda s_: s_ >= MIN_CAT_FUNDS].index
            df = df[df["cat"].isin(big)]
            if len(df) < MIN_FUNDS:
                continue
            gm = df.groupby("cat")[["r1", "r5", "r21"]].transform("mean")
            fz = df.groupby("cat")["flow"].transform(lambda v: (v - v.mean()) / v.std(ddof=0)
                                                     if v.std(ddof=0) > 0 else v * 0)
            Xuse = np.column_stack([np.ones(len(df)), fz.values] +
                                   [(df[c] - gm[c]).values for c in ("r1", "r5", "r21")])
            rows = df.index
            demean_y = df["cat"].values
        Y = np.column_stack([RS[k].loc[d, rows].values for k in range(K)])
        coefs = np.full(K, np.nan)
        for k in range(K):
            ok_ = ~np.isnan(Y[:, k])
            if ok_.sum() < MIN_FUNDS:
                continue
            y = Y[ok_, k]
            if demean_y is not None:
                y = y - pd.Series(y).groupby(demean_y[ok_]).transform("mean").values
            coefs[k] = np.linalg.lstsq(Xuse[ok_], y, rcond=None)[0][1]
        if np.isfinite(coefs).all():
            paths[d] = np.cumsum(coefs)
    return pd.DataFrame(paths).T.sort_index()


RES["D2b"] = {}
fig_data = {}
for spec in ("pooled", "catdate"):
    Pm = path_for(spec)
    A = Pm.values
    n = len(A)
    mean = A.mean(axis=0)
    block, reps = 63, 2000
    nb = int(np.ceil(n / block))
    AA = np.vstack([A, A[:block]])
    bm = np.empty((reps, K))
    for r in range(reps):
        st = rng_bs.integers(0, n, nb)
        idx = (st[:, None] + np.arange(block)[None, :]).ravel()[:n]
        bm[r] = AA[idx].mean(axis=0)
    sd = bm.std(axis=0)
    lo, hi = np.percentile(bm, 2.5, axis=0), np.percentile(bm, 97.5, axis=0)
    tmax = np.abs((bm - bm.mean(axis=0)) / sd).max(axis=1)
    crit = np.percentile(tmax, 95)
    nwt = [nw(A[:, k], max(21, k + 21))[1] for k in range(K)]
    RES["D2b"][spec] = dict(n_days=n, mean_bp=(mean * 1e4).round(3).tolist(),
                            lo_bp=(lo * 1e4).round(3).tolist(), hi_bp=(hi * 1e4).round(3).tolist(),
                            sup_t_crit=float(crit), sim_lo_bp=((mean - crit * sd) * 1e4).round(3).tolist(),
                            sim_hi_bp=((mean + crit * sd) * 1e4).round(3).tolist(),
                            t_nw_lag_k_plus_21=np.round(nwt, 2).tolist())
    fig_data[spec] = (mean, lo, hi, mean - crit * sd, mean + crit * sd)
    say(f"      {spec:<8} n={n}: day 21 {mean[20]*1e4:5.2f} bp [{lo[20]*1e4:.2f},{hi[20]*1e4:.2f}], "
        f"day 41 {mean[40]*1e4:5.2f}, day 60 {mean[59]*1e4:5.2f} bp "
        f"[{lo[59]*1e4:.2f},{hi[59]*1e4:.2f}]; sup-t critical value {crit:.2f}")
    pk = int(np.argmax(mean))
    dd = A[:, 59] - A[:, pk]
    lo_, hi_, p_ = block_boot(dd, 63)
    RES["D2b"][spec]["peak_day"] = pk + 1
    RES["D2b"][spec]["day60_minus_peak"] = dict(coef_bp=dd.mean() * 1e4, lo_bp=lo_ * 1e4,
                                               hi_bp=hi_ * 1e4, p=p_)
    say(f"               peak at day {pk+1}; day 60 minus peak {dd.mean()*1e4:+.2f} bp "
        f"[{lo_*1e4:.2f},{hi_*1e4:.2f}], p={p_:.3f}")
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (spec, ttl) in zip(axs, (("pooled", "Pooled, past-return controls"),
                                     ("catdate", "Category x date fixed effects"))):
        m_, lo_, hi_, slo, shi = fig_data[spec]
        x = np.arange(1, K + 1)
        ax.fill_between(x, slo * 1e4, shi * 1e4, color="0.85", label="simultaneous 95%")
        ax.fill_between(x, lo_ * 1e4, hi_ * 1e4, color="0.65", label="pointwise 95%")
        ax.plot(x, m_ * 1e4, color="k", lw=1.6)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(ttl, fontsize=10)
        ax.set_xlabel("trading days after the flow signal")
    axs[0].set_ylabel("cumulative coefficient (bp per s.d. of flow)")
    axs[0].legend(fontsize=8, loc="upper left")
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "figure1_event_time_joint.png"), dpi=200)
    plt.close(fig)
    say("      figure saved: figure1_event_time_joint.png")
except Exception as e:
    say(f"      (figure not saved: {e})")

# (c) category differences
say("\n  (c) Category coefficients and formal differences. Each day, separate")
say("      within-category slopes (specification (1) inside each category);")
say("      differences use only days on which both categories are estimable.")
say("      Holm adjustment across the eight category tests and across the")
say("      seven equity-minus-other differences; Wald test of equal slopes.")
REPORT_CATS = ["EQUITY", "HEDGE", "PARTICIPATION", "FUND_BASKET", "VARIABLE", "GOLD", "DEBT", "FOREIGN_FX"]
catco = {c: {} for c in REPORT_CATS}
for d in DATES:
    df = day_frame(MU, d, None, H)
    for cat in REPORT_CATS:
        g = df[df["cat"] == cat]
        if len(g) < MIN_FUNDS:
            continue
        X = np.column_stack([np.ones(len(g))] + [zs(g[c]).values for c in ("flow", "r1", "r5", "r21")])
        try:
            catco[cat][d] = np.linalg.solve(X.T @ X, X.T @ g["y"].values)[1]
        except np.linalg.LinAlgError:
            pass
CC = pd.DataFrame(catco).sort_index()
rows_c, pv = [], []
for cat in REPORT_CATS:
    m, t, n = nw(CC[cat], 21)
    p = 2 * (1 - _st.norm.cdf(abs(t))) if t == t else np.nan
    rows_c.append([cat, m * 1e4, t, n, p])
    pv.append(p)
adj = holm(pv)
RES["D2c_category"] = {}
say(f"\n      {'category':<14}{'coef (NW21)':>20}{'days':>6}{'p':>8}{'Holm p':>9}")
for (cat, m, t, n, p), a in zip(rows_c, adj):
    RES["D2c_category"][cat] = dict(coef_bp=m, t=t, days=n, p=p, p_holm=float(a))
    say(f"      {cat:<14}{m:8.2f}{stars(t):<3}({t:+.2f}){n:>6}{p:>8.3f}{a:>9.3f}")
rows_d, pvd = [], []
for cat in REPORT_CATS[1:]:
    dd = (CC["EQUITY"] - CC[cat]).dropna()
    m, t, n = nw(dd, 21)
    p = 2 * (1 - _st.norm.cdf(abs(t))) if t == t else np.nan
    rows_d.append([cat, m * 1e4, t, n, p])
    pvd.append(p)
adjd = holm(pvd)
RES["D2c_equity_minus"] = {}
say(f"\n      {'equity minus':<14}{'diff (NW21)':>20}{'days':>6}{'p':>8}{'Holm p':>9}")
for (cat, m, t, n, p), a in zip(rows_d, adjd):
    RES["D2c_equity_minus"][cat] = dict(diff_bp=m, t=t, days=n, p=p, p_holm=float(a))
    say(f"      {cat:<14}{m:8.2f}{stars(t):<3}({t:+.2f}){n:>6}{p:>8.3f}{a:>9.3f}")
# equity vs all other funds pooled (single test)
oth = {}
for d in DATES:
    df = day_frame(MU, d, None, H)
    g = df[df["cat"] != "EQUITY"]
    if len(g) < MIN_FUNDS:
        continue
    X = np.column_stack([np.ones(len(g))] + [zs(g[c]).values for c in ("flow", "r1", "r5", "r21")])
    oth[d] = np.linalg.lstsq(X, g["y"].values, rcond=None)[0][1]
dd = (CC["EQUITY"] - pd.Series(oth)).dropna()
m, t, n = nw(dd, 21)
RES["D2c_equity_minus"]["ALL_OTHER"] = dict(diff_bp=m * 1e4, t=t, days=n)
say(f"      {'all others':<14}{m*1e4:8.2f}{stars(t):<3}({t:+.2f}){n:>6}")
# Wald test of equal slopes on days where all categories are estimable
keep_c = [c for c in REPORT_CATS if CC[c].notna().sum() >= 200]
if "EQUITY" in keep_c:
    keep_c = ["EQUITY"] + [c for c in keep_c if c != "EQUITY"]
full = CC[keep_c].dropna()
if len(full) > 60:
    Dm_ = full.values[:, 1:] - full.values[:, [0]]           # others minus equity
    mu = Dm_.mean(axis=0)
    Tn, L = len(Dm_), 21
    e = Dm_ - mu
    Sg = e.T @ e / Tn
    for l in range(1, L + 1):
        G = e[l:].T @ e[:-l] / Tn
        Sg += (1 - l / (L + 1)) * (G + G.T)
    W = Tn * mu @ np.linalg.solve(Sg, mu)
    pW = 1 - _st.chi2.cdf(W, len(mu))
    RES["D2c_wald"] = dict(stat=float(W), df=len(mu), p=float(pW), days=Tn, categories=keep_c)
    say(f"\n      categories in the joint test: {', '.join(keep_c)}")
    say(f"      Wald test, all slopes equal: chi2({len(mu)}) = {W:.2f}, p = {pW:.4f}, "
        f"on {Tn} days with every category estimable")
else:
    RES["D2c_wald"] = dict(days=len(full), note="too few common days")
    say(f"\n      Wald test skipped: only {len(full)} days with every category estimable")

# ══════════════════════════════════════════════════════════════════
#  D3 — longer momentum, risk, size; risk-adjusted forward returns
# ══════════════════════════════════════════════════════════════════
hdr("D3. LONGER MOMENTUM, RISK AND SIZE CONTROLS; RISK-ADJUSTED RETURNS")
P = MU["P"]
R = MU["R"]
MKT = R.mean(axis=1)
r63 = P.pct_change(63, fill_method=None).replace([np.inf, -np.inf], np.nan)
r126 = P.pct_change(126, fill_method=None).replace([np.inf, -np.inf], np.nan)
r252 = P.pct_change(252, fill_method=None).replace([np.inf, -np.inf], np.nan)
vol60 = R.rolling(60, min_periods=40).std()
beta_m = (R.rolling(120, min_periods=60).cov(MKT)).div(MKT.rolling(120, min_periods=60).var(), axis=0)
beta_c = R.rolling(120, min_periods=60).cov(LOO) / LOO.rolling(120, min_periods=60).var()
size = np.log((MU["U"] * P).where(lambda x: x > 0))
inv = np.log(MU["INV"].where(lambda x: x > 0)) if MU["INV"] is not None else size * np.nan
age = np.log(P.notna().cumsum().where(P.notna()))
illiq = (MU["F"].abs() < 1e-12).astype(float).where(MU["F"].notna()).rolling(60, min_periods=40).mean()
EXTRA = {"r63": r63, "r126": r126, "r252": r252, "vol60": vol60, "beta_m": beta_m,
         "beta_c": beta_c, "size": size, "inv": inv, "age": age, "zero_flow": illiq}
EXTRA = {k: v for k, v in EXTRA.items() if v.notna().to_numpy().mean() > 0.05}
XC = list(EXTRA)
XC_no252 = [k for k in XC if k != "r252"]
say("  Added controls (all known at t): past 63-, 126-, 252-day returns; 60-day")
say("  volatility; 120-day betas on the equal-weighted market and on the fund's")
say("  own category (leave-one-out); log fund size; log investors; log age;")
say("  share of zero-flow days over 60 days (an illiquidity / inactivity proxy).")
fm_d3 = run_fm({
    "pooled, baseline controls":   (["flow"] + CTRL, "none", None),
    "pooled, + all controls":      (["flow"] + CTRL + XC, "none", None),
    "pooled, + all except r252":   (["flow"] + CTRL + XC_no252, "none", None),
    "cat x date, baseline":        (["flow"] + CTRL, "catdate", None),
    "cat x date, + all controls":  (["flow"] + CTRL + XC, "catdate", None),
    "cat x date, + all except r252": (["flow"] + CTRL + XC_no252, "catdate", None),
    "equity, baseline":            (["flow"] + CTRL, "none", EQ),
    "equity, + all controls":      (["flow"] + CTRL + XC, "none", EQ),
    "equity, + all except r252":   (["flow"] + CTRL + XC_no252, "none", EQ),
}, extra=EXTRA)
RES["D3_controls"] = {}
for name, dv in fm_d3.items():
    m, t, n = nw(dv["flow"], 21)
    RES["D3_controls"][name] = dict(coef_bp=m * 1e4, t=t, n=n)
    say(f"      {name:<32}{fmt(m, t)}  days={n}")

say("\n  Risk-adjusted forward returns: 21-day forward return minus beta x the")
say("  benchmark's return over the same window, with beta from the prior 120")
say("  days only (market = equal-weighted all funds; category = leave-one-out")
say("  category index).")
IM = (1 + MKT.fillna(0)).cumprod()
mk_fwd = IM.shift(-(1 + H)) / IM.shift(-1) - 1
IL = (1 + LOO.fillna(0)).cumprod()
ct_fwd = IL.shift(-(1 + H)) / IL.shift(-1) - 1
AR_m = MU["fwd"][H] - beta_m.mul(mk_fwd, axis=0)
AR_c = MU["fwd"][H] - beta_c * ct_fwd
RES["D3_riskadj"] = {}
for ylab, Y in (("market-adjusted", AR_m), ("category-beta-adjusted", AR_c)):
    out = run_fm({"pooled": (["flow"] + CTRL, "none", None),
                  "cat x date": (["flow"] + CTRL, "catdate", None),
                  "equity": (["flow"] + CTRL, "none", EQ),
                  "equity + all controls": (["flow"] + CTRL + XC, "none", EQ)},
                 extra=EXTRA, yvar=Y)
    RES["D3_riskadj"][ylab] = {}
    for name, dv in out.items():
        m, t, n = nw(dv["flow"], 21)
        RES["D3_riskadj"][ylab][name] = dict(coef_bp=m * 1e4, t=t, n=n)
        say(f"      {ylab:<24}{name:<24}{fmt(m, t)}")

# ══════════════════════════════════════════════════════════════════
#  D4 — execution delays and valuation characteristics within equity
# ══════════════════════════════════════════════════════════════════
hdr("D4. EXECUTION DELAYS AND VALUATION CHARACTERISTICS WITHIN EQUITY FUNDS")
say("  (a) Forward window started s extra trading days after the execution")
say("      date: P(t+1+s+21)/P(t+1+s) - 1. A stale-price catch-up concentrates in")
say("      the first days after the signal and should vanish quickly with s.")
RES["D4a"] = {}
for s_ in (0, 1, 2, 5, 10):
    Y = (P.shift(-(1 + s_ + H)) / P.shift(-(1 + s_)) - 1).replace([np.inf, -np.inf], np.nan)
    Y = Y.where(Y.abs() <= MAX_ABS_DAILY * np.sqrt(H) * 3)
    out = run_fm({"cat x date": (["flow"] + CTRL, "catdate", None),
                  "equity": (["flow"] + CTRL, "none", EQ)}, yvar=Y)
    RES["D4a"][f"skip{s_}"] = {}
    line = f"      skip {s_:>2} days:"
    for name, dv in out.items():
        m, t, n = nw(dv["flow"], 21)
        RES["D4a"][f"skip{s_}"][name] = dict(coef_bp=m * 1e4, t=t)
        line += f"   {name} {fmt(m, t)}"
    say(line)

say("\n  (b) Equity funds split by valuation characteristics (fund-level, full")
say("      sample): first-order autocorrelation, Dimson lag-beta sum, and index")
say("      versus non-index funds (index funds offer no scope for selection).")
titles_last = {}
try:
    _e8 = str(MU["P"].index[-1].date()).replace("-", "")
    lastf = [f_ for f_ in sorted(glob.glob(os.path.join(MUTUAL_FOLDER, "tefas_daily_*.csv")))
             if re.sub(r"\D", "", os.path.basename(f_))[:8] <= _e8][-60:]
    for f_ in lastf:
        tt = read_meta(f_)
        for a_, b_ in zip(tt["fund_code"], tt["fund_name"]):
            titles_last[a_] = b_
except Exception as e:
    say(f"      (titles not read: {e})")
is_index = {c: bool(re.search(r"ENDEKS", tr_upper(titles_last.get(c, "")))) for c in EQ}
ac1 = {c: ac[c][0] for c in EQ if c in ac}
lag_ = {c: dim.loc[c, "lagsum"] for c in EQ if c in dim.index}
RES["D4b"] = {}


def tercile_split(vals, label):
    s_ = pd.Series(vals).dropna()
    q = s_.quantile([1 / 3, 2 / 3]).values
    groups = {f"{label} low": list(s_.index[s_ <= q[0]]),
              f"{label} mid": list(s_.index[(s_ > q[0]) & (s_ <= q[1])]),
              f"{label} high": list(s_.index[s_ > q[1]])}
    return groups, q


splits = {}
g1, q1 = tercile_split(ac1, "AC(1)")
g2, q2 = tercile_split(lag_, "Dimson lag sum")
splits.update(g1)
splits.update(g2)
splits["index (ENDEKS) funds"] = [c for c in EQ if is_index.get(c)]
splits["non-index funds"] = [c for c in EQ if not is_index.get(c)]
out = run_fm({k: (["flow"] + CTRL, "none", v) for k, v in splits.items() if len(v) >= MIN_FUNDS})
say(f"      AC(1) tercile cut-offs {q1.round(3)}; lag-sum cut-offs {q2.round(3)}")
for name, dv in out.items():
    m, t, n = nw(dv["flow"], 21)
    RES["D4b"][name] = dict(coef_bp=m * 1e4, t=t, days=n, funds=len(splits[name]))
    say(f"      {name:<28}{len(splits[name]):>5} funds {fmt(m, t)}  days={n}")
for nm_, gg in (("AC(1)", g1), ("Dimson lag sum", g2)):
    hi_, lo_ = out.get(f"{nm_} high"), out.get(f"{nm_} low")
    if hi_ is not None and lo_ is not None:
        dd = (hi_["flow"] - lo_["flow"]).dropna()
        m, t, n = nw(dd, 21)
        RES["D4b"][f"{nm_} high minus low"] = dict(coef_bp=m * 1e4, t=t, days=n)
        say(f"      {nm_+' high minus low':<28}{'':>11}{fmt(m, t)}")
# interaction within equity: flow x AC(1), flow x lag sum
AC1F = pd.DataFrame({c: pd.Series(ac1.get(c, np.nan), index=DATES) for c in ALL})
LAGF_ = pd.DataFrame({c: pd.Series(lag_.get(c, np.nan), index=DATES) for c in ALL})
out = run_fm({"equity, flow x AC(1)": (["flow", "ac1", "fxac"] + CTRL, "none", EQ),
              "equity, flow x lag sum": (["flow", "lagb", "fxlag"] + CTRL, "none", EQ)},
             extra={"ac1": AC1F, "lagb": LAGF_,
                    "fxac": MU["F"].sub(MU["F"].mean(axis=1), axis=0).div(MU["F"].std(axis=1), axis=0)
                            * (AC1F - np.nanmean(list(ac1.values()))) / np.nanstd(list(ac1.values())),
                    "fxlag": MU["F"].sub(MU["F"].mean(axis=1), axis=0).div(MU["F"].std(axis=1), axis=0)
                             * (LAGF_ - np.nanmean(list(lag_.values()))) / np.nanstd(list(lag_.values()))})
for name, dv in out.items():
    key = "fxac" if "AC" in name else "fxlag"
    m, t, _ = nw(dv[key], 21)
    m0, t0, _ = nw(dv["flow"], 21)
    RES["D4b"][name] = dict(flow_bp=m0 * 1e4, flow_t=t0, interaction_bp=m * 1e4, interaction_t=t)
    say(f"      {name:<28} flow {fmt(m0, t0)}   interaction {fmt(m, t)}")

# ══════════════════════════════════════════════════════════════════
#  D5 — backtest with explicit settlement and cash accounting
# ══════════════════════════════════════════════════════════════════
hdr("D5. BACKTEST WITH EXPLICIT ORDERS, SETTLEMENT AND CASH")
say("  Day t data are seen on the morning of t+1; orders execute at the t+1")
say("  close. A buy needs settled cash at submission; sale proceeds settle")
say("  SETTLE business days after execution and only then fund new buys.")
say("  Settled idle cash earns the money-market rate; unsettled proceeds earn")
say("  nothing. Each day the book sells funds that have left the top flow")
say("  quintile, once held for the minimum period, and buys new entrants")
say("  (highest flow first) with the settled cash available, up to an equal")
say("  weight of current wealth. No leverage, no short sales.")


def backtest(codes, settle_default=2, settle_by_cat=None, cost_bp=0.0, start=21, hold=HOLD_DAYS):
    settle_by_cat = settle_by_cat or {}
    pos = {}                 # fund -> value
    bought = {}              # fund -> execution index of the purchase
    cash = 1.0               # settled cash
    pending = []             # (available_index, amount)
    wealth, dates_out, traded = [], [], []
    for i in range(start, len(DATES) - 2):
        d_sig, d_ex = DATES[i], DATES[i + 1]
        # 1) mark positions and cash to the execution-day close
        for f in list(pos):
            r = MU["R"].at[d_ex, f] if f in MU["R"].columns else np.nan
            pos[f] *= (1 + (r if r == r else 0.0))
        rf_ = RF.get(d_ex, np.nan)
        cash *= (1 + (rf_ if rf_ == rf_ else 0.0))
        # 2) release settled proceeds
        still = []
        for (k, amt) in pending:
            if k <= i + 1:
                cash += amt
            else:
                still.append((k, amt))
        pending = still
        # 3) signal from day t
        df = day_frame(MU, d_sig, codes, 1)
        if len(df) >= MIN_FUNDS:
            rk = df["flow"].rank(method="first")
            q = np.ceil(rk / len(rk) * N_PORTFOLIOS).astype(int).clip(1, N_PORTFOLIOS)
            target = set(df.index[q == N_PORTFOLIOS])
            sells = sorted(f for f in pos if f not in target and (i + 1) - bought[f] >= hold)
            for f in sells:
                amt = pos.pop(f) * (1 - cost_bp / 1e4)
                bought.pop(f, None)
                lag = settle_by_cat.get(CATS.get(f), settle_default)
                pending.append((i + 1 + lag, amt))
                traded.append(amt)
            tot = cash + sum(pos.values()) + sum(a for _, a in pending)
            w_t = tot / max(len(target), 1)
            buys = sorted((f for f in target if f not in pos),
                          key=lambda f: (-df.at[f, "flow"], f))      # deterministic order
            if buys and cash > 0:
                each = min(w_t, cash / len(buys))
                for f in buys:
                    if each <= 0:
                        break
                    pos[f] = each * (1 - cost_bp / 1e4)
                    bought[f] = i + 1
                    cash -= each
                    traded.append(each)
        tot = cash + sum(pos.values()) + sum(a for _, a in pending)
        wealth.append(tot)
        dates_out.append(d_ex)
    W = pd.Series(wealth, index=dates_out)
    ret = W.pct_change().dropna()
    return ret, float(np.sum(traded)) / max(len(W), 1) / np.mean(wealth)


ew_ret = MU["R"].mean(axis=1)
RES["D5"] = {}
cases = [("all funds, T+2, hold >= 3d", None, 2, None, 0.0, HOLD_DAYS),
         ("all funds, T+3 foreign/FX/hedge/basket, hold >= 3d", None, 2,
          {"FOREIGN_FX": 3, "HEDGE": 3, "FUND_BASKET": 3}, 0.0, HOLD_DAYS),
         ("all funds, T+2, hold >= 3d, 10 bp/trade", None, 2, None, 10.0, HOLD_DAYS),
         ("all funds, T+2, hold >= 3d, 25 bp/trade", None, 2, None, 25.0, HOLD_DAYS),
         ("all funds, T+2, hold >= 21d", None, 2, None, 0.0, 21),
         ("all funds, T+2, hold >= 21d, 25 bp/trade", None, 2, None, 25.0, 21),
         ("equity only, T+2, hold >= 3d", EQ, 2, None, 0.0, HOLD_DAYS),
         ("equity only, T+2, hold >= 21d", EQ, 2, None, 0.0, 21)]
say(f"\n      {'case':<52}{'excess %':>9}{'Sharpe':>8}{'vs EW pp':>10}{'t NW21':>8}{'turnover/d':>11}")
for lbl, codes, sd, sbc, cbp, hd in cases:
    ret, to = backtest(codes, sd, sbc, cbp, hold=hd)
    rfa = RF.reindex(ret.index)
    okk = rfa.notna()
    pf = perf_excess(ret[okk], rfa[okk])
    bench = (MU["R"].loc[ret.index, EQ].mean(axis=1) if codes is EQ else ew_ret.reindex(ret.index))
    dif = (ret[okk] - bench[okk]).dropna()
    m, t, _ = nw(dif, 21)
    RES["D5"][lbl] = dict(excess_ann=pf["ann"], sharpe=pf["sharpe"], dd=pf["dd"],
                          diff_arith_ann_pp=m * TRADING_DAYS * 100, t_nw21=t, turnover=to)
    say(f"      {lbl:<52}{pf['ann']:>9.2f}{pf['sharpe']:>8.2f}{m*TRADING_DAYS*100:>+10.2f}{t:>8.2f}{to*100:>10.1f}%")
# reconciliation of the reported Table 6 difference
say("\n  Reconciling Table 6 (original strategy):")
diff6 = (port_all[ok] - ew.reindex(port_all.index)[ok]).dropna()
pp6 = perf_excess(port_all[ok], rf_al[ok])
bb6 = perf_excess(ew.reindex(port_all.index)[ok], rf_al[ok])
comp_active = (1 + diff6).prod() ** (TRADING_DAYS / len(diff6)) - 1
RES["D5_reconcile"] = dict(excess_port=pp6["ann"], excess_bench=bb6["ann"],
                           diff_of_compounded=pp6["ann"] - bb6["ann"],
                           arithmetic_active_x252=diff6.mean() * TRADING_DAYS * 100,
                           compounded_active=comp_active * 100)
say(f"      difference of compounded excess returns  {pp6['ann']-bb6['ann']:.2f} pp")
say(f"      mean daily active return x 252           {diff6.mean()*TRADING_DAYS*100:.2f} pp  (the 2.60 in Table 6)")
say(f"      compounded daily active return           {comp_active*100:.2f} pp")
# holdings list for tax verification
hold_ct = pd.Series([c for fs in log_all.values() for c in fs]).value_counts()
hold_df = pd.DataFrame({"fund_code": hold_ct.index, "days_held": hold_ct.values,
                        "share_of_position_days": hold_ct.values / hold_ct.sum(),
                        "category": [CATS.get(c) for c in hold_ct.index],
                        "title": [titles_last.get(c, "") for c in hold_ct.index]})
hold_df.to_csv(os.path.join(OUT_DIR, "holdings_for_tax_check.csv"), index=False, encoding="utf-8-sig")
top = hold_df.head(40)
RES["D5_holdings_top40_share"] = float(top["share_of_position_days"].sum())
RES["D5_holdings_by_category"] = hold_df.groupby("category")["share_of_position_days"].sum().round(4).to_dict()
say(f"      holdings list written: holdings_for_tax_check.csv ({len(hold_df)} funds; "
    f"top 40 = {top['share_of_position_days'].sum()*100:.1f}% of position-days)")

# ══════════════════════════════════════════════════════════════════
#  D6 — data construction
# ══════════════════════════════════════════════════════════════════
hdr("D6. DATA CONSTRUCTION AND VALIDATION")
_fdate = lambda f_: re.sub(r"\D", "", os.path.basename(f_))[:8]
_end8 = str(MU["P"].index[-1].date()).replace("-", "")
files = [f_ for f_ in sorted(glob.glob(os.path.join(MUTUAL_FOLDER, "tefas_daily_*.csv")))
         if _fdate(f_) <= _end8]                       # same window as the panel
meta = []
for f_ in files:
    try:
        tt = read_meta(f_)
    except Exception:
        continue
    meta.append(tt)
meta = pd.concat(meta, ignore_index=True)
meta["fund_code"] = meta["fund_code"].astype(str).str.upper().str.strip()
meta["date"] = pd.to_datetime(meta["date"], errors="coerce")
nm_per = meta.groupby("fund_code")["fund_name"].nunique()
cat_per = meta.assign(c=meta["fund_name"].map(classify)).groupby("fund_code")["c"].nunique()
first = meta.groupby("fund_code")["date"].min()
last = meta.groupby("fund_code")["date"].max()
d0, d1 = meta["date"].min(), meta["date"].max()
alive = (MU["P"].notna())
gaps = {}
for c in ALL:
    s_ = alive[c]
    idx = np.flatnonzero(s_.values)
    if len(idx) == 0:
        continue
    span = idx[-1] - idx[0] + 1
    gaps[c] = 1 - len(idx) / span
gaps = pd.Series(gaps)
RES["D6"] = dict(
    codes_in_raw=int(meta["fund_code"].nunique()),
    codes_with_title_change=int((nm_per > 1).sum()),
    codes_with_category_change=int((cat_per > 1).sum()),
    codes_ending_before_sample_end=int((last < d1 - pd.Timedelta(days=10)).sum()),
    codes_starting_after_sample_start=int((first > d0 + pd.Timedelta(days=10)).sum()),
    universe_funds_ending_early=int(sum(last.get(c, d1) < d1 - pd.Timedelta(days=10) for c in ALL)),
    mean_missing_share_within_life=float(gaps.mean()),
    funds_with_any_gap=int((gaps > 0).sum()),
    backfill_files=int(sum(1 for f_ in files if _fdate(f_) < "20241230")),
    live_files=int(sum(1 for f_ in files if _fdate(f_) >= "20241230")),
)
for k, v in RES["D6"].items():
    say(f"      {k:<40}{v}")
if (nm_per > 1).any():
    ex = meta[meta["fund_code"].isin(nm_per[nm_per > 1].index[:5])].drop_duplicates(["fund_code", "fund_name"])
    say("      examples of title changes:")
    for _, r_ in ex.head(10).iterrows():
        say(f"         {r_['fund_code']}  {r_['date'].date()}  {r_['fund_name']}")

say("\n  Point-in-time 120-observation rule: the paper's rule counts a fund's")
say("  observations over the full sample. Here a fund enters a cross-section")
say("  only once it already has 120 past prices on that date.")
cnt = MU["P"].notna().cumsum()
Y_pit = MU["fwd"][H].where(cnt >= MIN_OBS)
out = run_fm({"pooled (1), point-in-time": (["flow"] + CTRL, "none", None),
              "cat x date (3), point-in-time": (["flow"] + CTRL, "catdate", None),
              "equity, point-in-time": (["flow"] + CTRL, "none", EQ)}, yvar=Y_pit)
RES["D6_pit"] = {}
for name, dv in out.items():
    m, t, n = nw(dv["flow"], 21)
    RES["D6_pit"][name] = dict(coef_bp=m * 1e4, t=t, n=n)
    say(f"      {name:<34}{fmt(m, t)}")

say("\n  Official TEFAS fund types (umbrella classification) vs title categories:")
off = None
try:
    import requests
    url = "https://www.tefas.gov.tr/api/DB/BindComparisonFundReturns"
    payload = {"calismatipi": "1", "fontip": "YAT", "sfontur": "", "kurucukod": "",
               "fongrup": "", "bastarih": "Başlangıç", "bittarih": "Bitiş", "fonturkod": "",
               "fonunvantip": "", "strperiod": "1,1,1,1,1,1,1", "islemdurum": ""}
    hdrs = {"User-Agent": "Mozilla/5.0", "X-Requested-With": "XMLHttpRequest",
            "Referer": "https://www.tefas.gov.tr/FonKarsilastirma.aspx"}
    rr = requests.post(url, data=payload, headers=hdrs, timeout=60)
    js = rr.json()
    data = js.get("data", js) if isinstance(js, dict) else js
    off = pd.DataFrame(data)
    say(f"      received {len(off)} rows; columns: {list(off.columns)[:12]}")
except Exception as e:
    say(f"      TEFAS request failed ({str(e)[:80]}); classification check not run")
if off is not None and len(off):
    kc = find_col(off, [r"FONKODU", r"fund_code", r"KOD"])
    tc_ = find_col(off, [r"FONTURACIKLAMA", r"SEMSIYE", r"TUR"])
    if kc and tc_:
        off[kc] = off[kc].astype(str).str.upper().str.strip()
        mp = dict(zip(off[kc], off[tc_]))
        conf = pd.crosstab(pd.Series([CATS[c] for c in ALL if c in mp], name="title category"),
                           pd.Series([mp[c] for c in ALL if c in mp], name="official type"))
        conf.to_csv(os.path.join(OUT_DIR, "category_validation.csv"), encoding="utf-8-sig")
        RES["D6_official"] = dict(matched=int(sum(c in mp for c in ALL)), crosstab=conf.to_dict())
        say(f"      matched {sum(c in mp for c in ALL)} of {len(ALL)} funds; crosstab written to "
            "category_validation.csv")
        say(conf.to_string())
    else:
        RES["D6_official"] = dict(columns=list(off.columns))

# ══════════════════════════════════════════════════════════════════
#  D7 — pension comparison on comparable mandates
# ══════════════════════════════════════════════════════════════════
hdr("D7. PENSION COMPARISON: COMPARABLE MANDATES AND COMMON DATES")
pe_mech_nomm = [c for c, k in PE["cats"].items() if k in ("KATKI", "BASLANGIC")]
pe_sel_eq = [c for c, k in PE["cats"].items() if k == "EQUITY"]
mu_eq = EQ
RES["D7"] = {}
for lbl, A_codes, B_codes in (("mandated excl. money-market vs mutual", None, pe_mech_nomm),
                              ("selectable pension equity vs mutual equity", mu_eq, pe_sel_eq)):
    _mf = MIN_FUNDS
    MIN_FUNDS = 15 if B_codes is pe_sel_eq else _mf
    (ma, mt, _), (pa, ptt, _), (dd_, dt_, n_) = regime_pair(H, MU, A_codes, PE, B_codes)
    MIN_FUNDS = _mf
    RES["D7"][lbl] = dict(mutual=dict(coef_bp=ma * 1e4, t=mt), pension=dict(coef_bp=pa * 1e4, t=ptt),
                          diff=dict(coef_bp=dd_ * 1e4, t=dt_, days=n_),
                          pension_funds=len(B_codes))
    say(f"      {lbl:<46} mutual {fmt(ma, mt)}  pension {fmt(pa, ptt)}  "
        f"diff {fmt(dd_, dt_)}  ({len(B_codes)} pension funds)")
say("      The equity comparison requires >= 15 funds per group per day (pension")
say("      equity funds are few); the other uses the usual MIN_FUNDS.")

# ══════════════════════════════════════════════════════════════════
#  E1 — permutation inference (placebo repeated N_PERM times)
# ══════════════════════════════════════════════════════════════════
hdr("E1. PERMUTATION INFERENCE: THE PLACEBO REPEATED")
N_PERM = 500
say(f"  Flow is permuted across funds within each day, {N_PERM} times, and the")
say("  full Fama-MacBeth estimate is recomputed each time. The distribution")
say("  of placebo coefficients gives an exact-style p-value for the actual")
say("  coefficient, and the share of placebo |t| > 1.96 shows whether the")
say("  Newey-West tests reject too often (nominal 5%).")


def nw_t_fast(x, L):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    e = x - x.mean()
    s = e @ e / n
    for l in range(1, L + 1):
        s += 2 * (1 - l / (L + 1)) * (e[l:] @ e[:-l]) / n
    return x.mean() / np.sqrt(s / n)


def perm_engine(codes, by_cell):
    """Store per day: cell ids, residual-maker for controls, residual y.
    by_cell=True reproduces specification (3); False the pooled (1) within
    `codes` (used for equity funds)."""
    store = []
    for d in DATES:
        df = day_frame(MU, d, codes, H)
        if by_cell:
            big = df["cat"].value_counts()[lambda s_: s_ >= MIN_CAT_FUNDS].index
            df = df[df["cat"].isin(big)]
        if len(df) < MIN_FUNDS:
            continue
        cell = pd.factorize(df["cat"] if by_cell else pd.Series(0, index=df.index))[0]
        k = cell.max() + 1
        ctrl = df[["r1", "r5", "r21"]].values.astype(float)
        cnt_ = np.bincount(cell, minlength=k)
        if by_cell:
            for j in range(3):
                ctrl[:, j] -= (np.bincount(cell, ctrl[:, j], k) / cnt_)[cell]
        y = df["y"].values.astype(float)
        y = y - (np.bincount(cell, y, k) / cnt_)[cell]
        Z = np.column_stack([np.ones(len(df)), ctrl])
        Pz = np.linalg.pinv(Z)
        ry = y - Z @ (Pz @ y)
        store.append((cell, k, cnt_, Z, Pz, ry, df["flow"].values.astype(float)))
    return store


def coef_series(store, rng_=None):
    out = np.empty(len(store))
    for i, (cell, k, cnt_, Z, Pz, ry, f) in enumerate(store):
        if rng_ is not None:
            f = rng_.permutation(f)
        m = (np.bincount(cell, f, k) / cnt_)[cell]
        v = (np.bincount(cell, (f - m) ** 2, k) / cnt_)[cell]
        fz = np.where(v > 0, (f - m) / np.sqrt(np.where(v > 0, v, 1)), 0.0)
        fr = fz - Z @ (Pz @ fz)
        den = fr @ fr
        out[i] = (fr @ ry) / den if den > 0 else np.nan
    return out


RES["E1"] = {}
rng_p = np.random.default_rng(RNG_SEED + 1)
for lbl, codes, by_cell in (("category x date FE (3)", None, True),
                            ("equity funds", EQ, False)):
    st_ = perm_engine(codes, by_cell)
    obs = coef_series(st_)
    obs_t10, obs_t21 = nw_t_fast(obs, 10), nw_t_fast(obs, 21)
    pc_, pt10, pt21 = [], [], []
    for r in range(N_PERM):
        cs_ = coef_series(st_, rng_p)
        pc_.append(np.nanmean(cs_))
        pt10.append(nw_t_fast(cs_, 10))
        pt21.append(nw_t_fast(cs_, 21))
    pc_, pt10, pt21 = map(np.array, (pc_, pt10, pt21))
    m_obs = np.nanmean(obs)
    RES["E1"][lbl] = dict(
        coef_bp=m_obs * 1e4, t_nw10=obs_t10, t_nw21=obs_t21, days=len(obs),
        perm_mean_bp=pc_.mean() * 1e4, perm_p2_5_bp=np.percentile(pc_, 2.5) * 1e4,
        perm_p97_5_bp=np.percentile(pc_, 97.5) * 1e4,
        p_perm_coef=float((np.abs(pc_) >= abs(m_obs)).mean()),
        reject_rate_nw10=float((np.abs(pt10) > 1.96).mean()),
        reject_rate_nw21=float((np.abs(pt21) > 1.96).mean()),
        t_crit95_nw10=float(np.percentile(np.abs(pt10), 95)),
        t_crit95_nw21=float(np.percentile(np.abs(pt21), 95)))
    r_ = RES["E1"][lbl]
    say(f"\n      {lbl}: actual {m_obs*1e4:.2f} bp (t NW10 {obs_t10:+.2f}, NW21 {obs_t21:+.2f}) on {len(obs)} days")
    say(f"        placebo coefficients: mean {r_['perm_mean_bp']:+.2f} bp, 95% range "
        f"[{r_['perm_p2_5_bp']:.2f}, {r_['perm_p97_5_bp']:.2f}]; permutation p = {r_['p_perm_coef']:.3f}")
    say(f"        placebo |t| > 1.96: {r_['reject_rate_nw10']*100:.1f}% with NW10, "
        f"{r_['reject_rate_nw21']*100:.1f}% with NW21 (nominal 5%)")
    say(f"        placebo-based 5% critical |t|: {r_['t_crit95_nw10']:.2f} (NW10), "
        f"{r_['t_crit95_nw21']:.2f} (NW21)")

# ──────────────────────────────────────────────────────────────────
say(f"\nDone in {(time.time()-T0)/60:.1f} minutes.")
with open(os.path.join(OUT_DIR, "revision_R1_results.txt"), "w") as f:
    f.write("\n".join(LOG))


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if o != o else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


with open(os.path.join(OUT_DIR, "revision_R1_results.json"), "w") as f:
    json.dump(_clean(RES), f, indent=1)
print("Saved revision_R1_results.txt and .json to", OUT_DIR)
