# ╔══════════════════════════════════════════════════════════════════╗
# ║  03 COMPLETE ANALYSIS: main tables                               ║
# ║  Builds the mutual and pension panels from the daily TEFAS files ║
# ║  and produces the descriptive statistics, the flow-return        ║
# ║  regressions (specifications 1-3), the regime comparison, the    ║
# ║  original long-only strategy, the robustness block, return       ║
# ║  autocorrelations, restricted universes and category estimates.  ║
# ║  All t-statistics use Newey-West with NW_LAGS lags (21 in the    ║
# ║  paper). Money-market funds form the risk-free benchmark.        ║
# ╚══════════════════════════════════════════════════════════════════╝

import os, re, glob
import numpy as np
import pandas as pd
import statsmodels.api as sm

MUTUAL_FOLDER  = "/content/drive/MyDrive/Tefas/data/"
PENSION_FOLDER = "/content/drive/MyDrive/Tefas/pension_daily/"
OUT_DIR        = "/content/drive/MyDrive/Tefas/final_output/"

HORIZONS      = [1, 5, 10, 21]
HEADLINE_H    = 21
MIN_FUNDS     = 30
MIN_CAT_FUNDS = 10
MIN_OBS       = 120
WINSOR        = 0.01
MAX_ABS_DAILY = 0.50
NW_LAGS       = 21
N_PORTFOLIOS  = 5
TRADING_DAYS  = 252
HOLD_DAYS     = 3
RNG_SEED      = 42
SAMPLE_END    = "2026-07-17"   # sample of the submitted paper; None = all files on Drive

try:
    from google.colab import drive
    if not os.path.ismount("/content/drive"):
        drive.mount("/content/drive")
except ImportError:
    pass
os.makedirs(OUT_DIR, exist_ok=True)          # only after Drive is mounted


def tr_upper(s):
    if not isinstance(s, str):
        return ""
    for a, b in {"ı":"i","İ":"I","ş":"s","Ş":"S","ğ":"g","Ğ":"G",
                 "ü":"u","Ü":"U","ö":"o","Ö":"O","ç":"c","Ç":"C"}.items():
        s = s.replace(a, b)
    return s.upper()


def find_col(df, pats):
    for p in pats:
        for c in df.columns:
            if re.search(p, c, re.I):
                return c
    return None


def nw(x, lags=NW_LAGS):
    x = pd.Series(x).dropna().values
    if len(x) < 20:
        return np.nan, np.nan, len(x)
    m = sm.OLS(x, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(m.params[0]), float(m.tvalues[0]), len(x)


def stars(t):
    if t != t:
        return ""
    a = abs(t)
    return "***" if a > 2.576 else "**" if a > 1.96 else "*" if a > 1.645 else ""


def zs(v):
    s = v.std(ddof=0)
    return (v - v.mean()) / s if s > 0 else pd.Series(0.0, index=v.index)


CATEGORY_RULES = [
    ("KATKI",         r"KATKI"),
    ("BASLANGIC",     r"BASLANGIC"),
    ("MONEY_MARKET",  r"PARA\s*PIYASASI|LIKIT|KISA\s*VADELI"),
    ("GOLD",          r"\bALTIN\b"),
    ("PRECIOUS",      r"KIYMETLI\s*MADEN|GUMUS"),
    ("FOREIGN_FX",    r"YABANCI|EUROBOND|DOVIZ|DOLAR|EURO\b"),
    ("EQUITY",        r"HISSE\s*SENEDI|\bHISSE\b|ENDEKS"),
    ("DEBT",          r"BORCLANMA|TAHVIL|BONO|DEVLET"),
    ("PARTICIPATION", r"KATILIM"),
    ("FUND_BASKET",   r"FON\s*SEPETI"),
    ("HEDGE",         r"SERBEST"),
    ("MIXED",         r"KARMA|DENGELI"),
    ("VARIABLE",      r"DEGISKEN"),
    ("STANDARD",      r"STANDART"),
    ("OKS",           r"\bOKS\b|OTOMATIK"),
]
MECHANICAL_PENSION = {"KATKI", "BASLANGIC", "MONEY_MARKET"}


def classify(title):
    u = tr_upper(title)
    for name, pat in CATEGORY_RULES:
        if re.search(pat, u):
            return name
    return "OTHER"


def build_panel(folder, pattern, label, drop_money_market):
    """[FIX A] drop_money_market controls whether money-market funds leave the
    investable universe. For the mutual panel they do, and they become the
    risk-free benchmark instead."""
    files = sorted(glob.glob(os.path.join(folder, pattern)))
    raw = pd.concat([pd.read_csv(f, encoding="utf-8-sig", low_memory=False)
                     for f in files], ignore_index=True)
    dc = find_col(raw, [r"^date$", r"tarih"])
    cc = find_col(raw, [r"fund_code", r"^code$"])
    pc = find_col(raw, [r"^price$", r"fiyat"])
    uc = find_col(raw, [r"shares_outstanding", r"number_of_shares"])
    tc = find_col(raw, [r"^title$", r"fund_name", r"unvan"])
    ic = find_col(raw, [r"investor_count", r"number_of_investors"])

    raw[dc] = pd.to_datetime(raw[dc], errors="coerce")
    for c in [pc, uc] + ([ic] if ic else []):
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    raw[cc] = raw[cc].astype(str).str.strip().str.upper()
    raw = raw.dropna(subset=[dc, pc, cc])
    if SAMPLE_END:
        raw = raw[raw[dc] <= pd.Timestamp(SAMPLE_END)]

    def pv(col):
        return (raw[[dc, cc, col]].drop_duplicates(subset=[dc, cc], keep="last")
                .pivot(index=dc, columns=cc, values=col).sort_index())

    P_all = pv(pc).where(lambda x: x > 0)
    U_all = pv(uc).where(lambda x: x > 0)
    INV = pv(ic) if ic else None
    P_all.columns.name = U_all.columns.name = None

    titles = raw.dropna(subset=[tc]).groupby(cc)[tc].last().to_dict()
    cats_all = {c: classify(titles.get(c, "")) for c in P_all.columns}
    mm_codes = [c for c, k in cats_all.items() if k == "MONEY_MARKET"]

    # ---- risk-free proxy from the excluded money-market funds ----
    rf = None
    if mm_codes:
        R_mm = P_all[mm_codes].pct_change(fill_method=None)
        R_mm = R_mm.replace([np.inf, -np.inf], np.nan).where(lambda x: x.abs() <= 0.10)
        rf = R_mm.median(axis=1)

    P, U = (P_all.drop(columns=mm_codes, errors="ignore"),
            U_all.drop(columns=mm_codes, errors="ignore")) if drop_money_market \
          else (P_all, U_all)

    keep = P.notna().sum()[lambda s: s >= MIN_OBS].index
    P, U = P[keep], U[keep]
    cats = {c: cats_all[c] for c in P.columns}
    if INV is not None:
        INV = INV.reindex(columns=P.columns)

    R = P.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    R = R.where(R.abs() <= MAX_ABS_DAILY)
    F = U.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    F = F.apply(lambda r: r.clip(r.quantile(WINSOR), r.quantile(1 - WINSOR))
                if r.notna().sum() >= 10 else r, axis=1)
    ctrl = {"r1": R,
            "r5": P.pct_change(5, fill_method=None).replace([np.inf, -np.inf], np.nan),
            "r21": P.pct_change(21, fill_method=None).replace([np.inf, -np.inf], np.nan)}
    fwd = {}
    for h in HORIZONS:
        f = (P.shift(-(1 + h)) / P.shift(-1)) - 1
        f = f.replace([np.inf, -np.inf], np.nan)
        fwd[h] = f.where(f.abs() <= MAX_ABS_DAILY * np.sqrt(h) * 3)

    print(f"  {label:<9}: {P.shape[1]:>5} funds x {P.shape[0]:>5} days "
          f"({len(mm_codes)} money-market {'excluded' if drop_money_market else 'retained'})")
    return dict(P=P, R=R, F=F, U=U, INV=INV, ctrl=ctrl, fwd=fwd,
                cats=cats, label=label, rf=rf, mm_codes=mm_codes)


print("Building panels ...")
MU = build_panel(MUTUAL_FOLDER, "tefas_daily_*.csv", "mutual", drop_money_market=True)
PE = build_panel(PENSION_FOLDER, "tefas_emk_*.csv", "pension", drop_money_market=False)
COMMON = MU["P"].index.intersection(PE["P"].index)

RF = MU["rf"]
rf_ann = (1 + RF.mean()) ** TRADING_DAYS - 1
print(f"\n  [FIX B] within-system money-market rate: {RF.mean()*100:.4f}%/day "
      f"= {rf_ann*100:.2f}% annualised, from {len(MU['mm_codes'])} excluded funds")
avg_fund_ann = (1 + MU["R"].stack().mean()) ** TRADING_DAYS - 1
print(f"          average fund: {avg_fund_ann*100:.2f}% annualised, "
      f"excess {(avg_fund_ann-rf_ann)*100:+.2f} pp")


def day_frame(D, d, codes=None, h=HEADLINE_H):
    cols = codes if codes is not None else D["P"].columns
    df = pd.concat([
        D["fwd"][h].loc[d, cols].rename("y"),
        D["F"].loc[d, cols].rename("flow"),
        D["ctrl"]["r1"].loc[d, cols].rename("r1"),
        D["ctrl"]["r5"].loc[d, cols].rename("r5"),
        D["ctrl"]["r21"].loc[d, cols].rename("r21"),
    ], axis=1).dropna()
    df["cat"] = [D["cats"].get(c, "OTHER") for c in df.index]
    return df


# ══════════════════════════════════════════════════════════════════
#  TABLE 1 — descriptives
# ══════════════════════════════════════════════════════════════════
print("\n" + "=" * 78)
print("TABLE 1 — SAMPLE")
print("=" * 78)
r_all, f_all = MU["R"].stack(), MU["F"].stack()
print(f"  funds                       {MU['P'].shape[1]:>12,}")
print(f"  trading days                {MU['P'].shape[0]:>12,}")
print(f"  fund-day observations       {int(MU['F'].notna().sum().sum()):>12,}")
print(f"  sample                      {MU['P'].index[0].date()} to {MU['P'].index[-1].date()}")
if MU["INV"] is not None:
    print(f"  median investors per fund   {MU['INV'].iloc[-1].median():>12,.0f}")
print(f"  daily return mean / sd (%)  {r_all.mean()*100:>6.3f} / {r_all.std()*100:.3f}")
print(f"  daily flow  mean / sd (%)   {f_all.mean()*100:>6.3f} / {f_all.std()*100:.3f}")
print(f"  non-zero flow (%)           {100*(MU['F'].abs()>1e-12).sum().sum()/MU['F'].notna().sum().sum():>12.1f}")
cs = [MU["F"].loc[d].corr(MU["R"].loc[d]) for d in MU["F"].index[::5]]
print(f"  mean corr(flow, return)     {np.nanmean(cs):>12.4f}")
cnt = pd.Series(MU["cats"]).value_counts()
print("  categories: " + ", ".join(f"{k}={v}" for k, v in cnt.items()))


# ══════════════════════════════════════════════════════════════════
#  TABLE 2 — nested specifications, headline result
# ══════════════════════════════════════════════════════════════════
def fm_variants(D, h, codes=None, permute=False, flow_override=None, seed=RNG_SEED):
    """Returns (c1, c2, c3, c3_dated):
         c1  pooled, past-return controls only
         c2  + category dummies
         c3  category x date fixed effects (bare list, kept for backward
             compatibility with callers that only need the NW mean/t-stat)
         c3_dated  [PATCH D] list of (date, coefficient) pairs for c3 — used
             wherever the calendar date of a category x date FE coefficient
             actually matters (i.e. the subperiod-stability check), since a
             day can be silently skipped by the MIN_FUNDS / MIN_CAT_FUNDS
             thresholds below and re-assigning dates by list position
             afterwards is unsafe.
    """
    rng = np.random.default_rng(seed)
    c1, c2, c3, c3_dated = [], [], [], []
    for d in D["P"].index:
        df = day_frame(D, d, codes, h)
        if flow_override is not None:
            df = df.join(flow_override.loc[d].rename("flow_alt"), how="left").dropna()
            df["flow"] = df["flow_alt"]
        if permute:
            df = df.copy()
            df["flow"] = rng.permutation(df["flow"].values.copy())
        if len(df) < MIN_FUNDS:
            continue
        X = np.column_stack([np.ones(len(df))] +
                            [zs(df[c]).values for c in ("flow", "r1", "r5", "r21")])
        try:
            c1.append(np.linalg.solve(X.T @ X, X.T @ df["y"].values)[1])
        except np.linalg.LinAlgError:
            pass
        big = df["cat"].value_counts()[lambda s: s >= MIN_CAT_FUNDS].index
        sub = df[df["cat"].isin(big)]
        if len(sub) >= MIN_FUNDS and sub["cat"].nunique() >= 2:
            Dm = pd.get_dummies(sub["cat"], drop_first=True).astype(float).values
            X = np.column_stack([np.ones(len(sub))] +
                                [zs(sub[c]).values for c in ("flow","r1","r5","r21")] + [Dm])
            try:
                c2.append(np.linalg.solve(X.T @ X, X.T @ sub["y"].values)[1])
            except np.linalg.LinAlgError:
                pass
        parts = []
        for cat, g in df.groupby("cat"):
            if len(g) < MIN_CAT_FUNDS:
                continue
            gg = g.copy()
            gg["flow"] = zs(gg["flow"])
            for c in ("y", "r1", "r5", "r21"):
                gg[c] = gg[c] - gg[c].mean()
            parts.append(gg)
        if not parts:
            continue
        w = pd.concat(parts, ignore_index=True)
        if len(w) < MIN_FUNDS:
            continue
        X = np.column_stack([np.ones(len(w))] + [w[c].values for c in ("flow","r1","r5","r21")])
        try:
            coef = np.linalg.solve(X.T @ X, X.T @ w["y"].values)[1]
            c3.append(coef)
            c3_dated.append((d, coef))          # [PATCH D] real date, not position
        except np.linalg.LinAlgError:
            pass
    return c1, c2, c3, c3_dated


print("\n" + "=" * 78)
print("TABLE 2 — FLOW AND FORWARD RETURNS (money-market funds excluded)")
print("=" * 78)
print(f"\n  {'horizon':<9}{'(1) pooled':>20}{'(2) + category':>20}{'(3) category x date FE':>26}")
tab2, fe_series = [], {}
for h in HORIZONS:
    a, b, c, c_dated = fm_variants(MU, h)
    ra, rb, rc = nw(a), nw(b), nw(c)
    fe_series[h] = c_dated if h == HEADLINE_H else c   # keep dates only where needed
    tab2.append(dict(h=h, p=ra[0]*1e4, pt=ra[1], d=rb[0]*1e4, dt=rb[1],
                     f=rc[0]*1e4, ft=rc[1], n=rc[2]))
    print(f"  {str(h)+'-day':<9}"
          f"{ra[0]*1e4:>11.2f}{stars(ra[1]):<3}({ra[1]:+.2f})".rjust(20) +
          f"{rb[0]*1e4:>11.2f}{stars(rb[1]):<3}({rb[1]:+.2f})".rjust(20) +
          f"{rc[0]*1e4:>11.2f}{stars(rc[1]):<3}({rc[1]:+.2f})".rjust(26))
hb = [r for r in tab2 if r["h"] == HEADLINE_H][0]
print(f"\n  within-category retains {hb['f']/hb['p']*100:.0f}% of pooled at "
      f"{HEADLINE_H} days (t={hb['ft']:+.2f}), on {hb['n']:,} cross-sections")


# ══════════════════════════════════════════════════════════════════
#  TABLE 3 — three-way regime, FULLY INTERACTED
# ══════════════════════════════════════════════════════════════════
print("\n" + "=" * 78)
print("TABLE 3 — FLOW-RETURN SENSITIVITY BY REGIME (fully interacted)")
print("=" * 78)
pe_mech = [c for c, k in PE["cats"].items() if k in MECHANICAL_PENSION]
pe_disc = [c for c, k in PE["cats"].items() if k not in MECHANICAL_PENSION]
print(f"\n  mutual, discretionary          {len(MU['P'].columns):>5}")
print(f"  pension, BEFAS-tradeable       {len(pe_disc):>5}")
print(f"  pension, BEFAS-excluded        {len(pe_mech):>5}  (katki / baslangic / money mkt)")


def regime_pair(h, A, a_codes, B, b_codes):
    """Separate slopes on the SHARED day sample, plus the fully-interacted
    difference. Reported together so the table reconciles by subtraction."""
    sa, sb, dif = [], [], []
    for d in COMMON:
        x = day_frame(A, d, a_codes, h)
        y_ = day_frame(B, d, b_codes, h)
        if len(x) < MIN_FUNDS or len(y_) < MIN_FUNDS:
            continue
        for df, store in ((x, sa), (y_, sb)):
            X = np.column_stack([np.ones(len(df))] +
                                [zs(df[c]).values for c in ("flow","r1","r5","r21")])
            try:
                store.append(np.linalg.solve(X.T @ X, X.T @ df["y"].values)[1])
            except np.linalg.LinAlgError:
                pass
        parts = []
        for df, tag in ((x, 0), (y_, 1)):
            g = df.copy()
            for c in ("flow", "r1", "r5", "r21"):
                g[c] = zs(g[c])
            g["pen"] = tag
            parts.append(g)
        P_ = pd.concat(parts, ignore_index=True)
        f, pen = P_["flow"].values, P_["pen"].values
        r1, r5, r21, yy = P_["r1"].values, P_["r5"].values, P_["r21"].values, P_["y"].values
        X = np.column_stack([np.ones(len(yy)), f, pen, f*pen,
                             r1, r5, r21, r1*pen, r5*pen, r21*pen])
        try:
            dif.append(np.linalg.solve(X.T @ X, X.T @ yy)[3])
        except np.linalg.LinAlgError:
            pass
    return nw(sa), nw(sb), nw(dif)


tab3 = []
for h in HORIZONS:
    (ma, mt, _), (da, dt, _), (dd, ddt, _) = regime_pair(h, MU, None, PE, pe_disc)
    (_,  _,  _), (na, nt, _), (nd, ndt, _) = regime_pair(h, MU, None, PE, pe_mech)
    tab3.append(dict(h=h, mu=ma*1e4, mu_t=mt, sel=da*1e4, sel_t=dt,
                     mech=na*1e4, mech_t=nt,
                     d_sel=dd*1e4, d_sel_t=ddt, d_mech=nd*1e4, d_mech_t=ndt))
print(f"\n  {'horizon':<9}{'mutual':>17}{'pension selectable':>21}{'pension alloc.-fixed':>21}")
for r in tab3:
    fmt = lambda v, t: f"{v:>9.2f}{stars(t):<3}({t:+.2f})"
    print(f"  {str(r['h'])+'-day':<9}{fmt(r['mu'],r['mu_t']):>17}"
          f"{fmt(r['sel'],r['sel_t']):>21}{fmt(r['mech'],r['mech_t']):>21}")
print(f"\n  {'horizon':<9}{'diff: selectable - mutual':>28}{'diff: alloc.-fixed - mutual':>28}")
for r in tab3:
    fmt = lambda v, t: f"{v:>9.2f}{stars(t):<3}({t:+.2f})"
    print(f"  {str(r['h'])+'-day':<9}{fmt(r['d_sel'],r['d_sel_t']):>28}"
          f"{fmt(r['d_mech'],r['d_mech_t']):>28}")
print("\n  Differences come from a fully-interacted pooled model in which every")
print("  control is allowed its own slope by regime, so each equals the")
print("  difference of the two separate slopes above and the table reconciles.")


# ══════════════════════════════════════════════════════════════════
#  TABLE 4 — economic value, EXCESS of the money-market rate
# ══════════════════════════════════════════════════════════════════
print("\n" + "=" * 78)
print("TABLE 4 — ECONOMIC VALUE, LONG-ONLY AND EXCESS OF CASH")
print("=" * 78)
dates = list(MU["P"].index)
held, port, turn = {}, [], []
for i in range(21, len(dates) - 2):
    df = day_frame(MU, dates[i], None, 1)
    if len(df) < MIN_FUNDS:
        continue
    rk = df["flow"].rank(method="first")
    q = np.ceil(rk / len(rk) * N_PORTFOLIOS).astype(int).clip(1, N_PORTFOLIOS)
    target = set(df.index[q == N_PORTFOLIOS])
    elig = {f for f, e in held.items() if i >= e}
    locked = set(held) - elig
    room = max(len(target) - len(locked), 0)
    incoming = sorted(target - set(held), key=lambda f: (-df.at[f, "flow"], f))[:room]  # fixed buy order
    nh = {f: held[f] for f in locked}
    for f in (elig & target):
        nh[f] = i + HOLD_DAYS
    for f in incoming:
        nh[f] = i + HOLD_DAYS
    turn.append(len(incoming) / max(len(nh), 1))
    held = nh
    if held and (i + 2) < len(dates):
        r = MU["R"].loc[dates[i + 2], list(held)].dropna()
        if len(r):
            port.append((dates[i + 2], r.mean()))

port = pd.Series(dict(port))
bench = MU["R"].loc[port.index].mean(axis=1)
rf_al = RF.reindex(port.index)
ok = rf_al.notna()


def perf_excess(x, rf_):
    """[PATCH C] Annualise the daily excess series by COMPOUNDING, not by
    scaling the arithmetic mean by TRADING_DAYS. gross_p/gross_b below are
    already compounded ((1+r).mean()**252 - 1), so using a different
    convention here (the old code used e.mean()*252) meant "gross minus the
    money-market rate" and "reported excess" could not be expected to
    agree, and in practice differed by several percentage points."""
    e = (pd.Series(x).reindex(rf_.index) - rf_).dropna().values
    if len(e) == 0:
        return {}
    ann = (1 + e).prod() ** (TRADING_DAYS / len(e)) - 1     # compounded, matches gross_p/gross_b
    vol = e.std() * np.sqrt(TRADING_DAYS)
    cum = np.cumprod(1 + e)
    _, t, _ = nw(e)
    return dict(ann=ann*100, vol=vol*100, sharpe=ann/vol if vol else np.nan,
                dd=float((cum/np.maximum.accumulate(cum) - 1).min())*100, t=t)


pp = perf_excess(port[ok], rf_al[ok])
bb = perf_excess(bench[ok], rf_al[ok])
gross_p = (1 + port[ok].mean()) ** TRADING_DAYS - 1
gross_b = (1 + bench[ok].mean()) ** TRADING_DAYS - 1
print(f"\n  {'':<32}{'long-only Q5':>15}{'equal-weight':>15}")
print(f"  {'gross annualised return (%)':<32}{gross_p*100:>15.2f}{gross_b*100:>15.2f}")
print(f"  {'money-market rate (%)':<32}{rf_ann*100:>15.2f}{rf_ann*100:>15.2f}")
print(f"  {'EXCESS annualised return (%)':<32}{pp['ann']:>15.2f}{bb['ann']:>15.2f}")
print(f"  {'excess volatility (%)':<32}{pp['vol']:>15.2f}{bb['vol']:>15.2f}")
print(f"  {'Sharpe (excess of cash)':<32}{pp['sharpe']:>15.2f}{bb['sharpe']:>15.2f}")
print(f"  {'max drawdown (%)':<32}{pp['dd']:>15.2f}{bb['dd']:>15.2f}")
print(f"  {'daily turnover (%)':<32}{np.mean(turn)*100:>15.1f}{'--':>15}")
# diff = (port[ok] - bench[ok]).dropna()
# _, td, _ = nw(diff)
# print(f"\n  Q5 minus equal-weight: {diff.mean()*TRADING_DAYS*100:+.2f}% annually "
#       f"(t={td:+.2f})")
# # Reconciliation check (should now be very close, small residual gap only
# # from compounding a difference vs. differencing two compounded series)
# print(f"\n  [reconciliation check] gross - MM rate vs. reported excess:")
# print(f"    Q5:  {gross_p*100 - rf_ann*100:.2f} (implied) vs {pp['ann']:.2f} (reported)")
# print(f"    EW:  {gross_b*100 - rf_ann*100:.2f} (implied) vs {bb['ann']:.2f} (reported)")



diff = (port[ok] - bench[ok]).dropna()
_, td, _ = nw(diff)
print(f"\n  Q5 minus equal-weight: {diff.mean()*TRADING_DAYS*100:+.2f}% annually "
      f"(t={td:+.2f})")

# [NEW] Break-even round-trip trading cost: the per-trade cost that would
# fully erase the Q5-vs-equal-weight annual excess return, given observed
# turnover. A round trip = one buy + one matching sell, so cost drag per
# year = avg_turnover * TRADING_DAYS * 2 * cost_bp. Solve for cost_bp.
avg_turn_q5 = np.mean(turn)
breakeven_bp = (diff.mean() * TRADING_DAYS) / (avg_turn_q5 * TRADING_DAYS * 2) * 1e4 \
               if avg_turn_q5 else np.nan
print(f"  Break-even round-trip cost (erases the +{diff.mean()*TRADING_DAYS*100:.2f}% edge): "
      f"{breakeven_bp:.1f} bp per round trip")

# ══════════════════════════════════════════════════════════════════
#  ROBUSTNESS
# ══════════════════════════════════════════════════════════════════
print("\n" + "=" * 78)
print("ROBUSTNESS — within-category coefficient at the headline horizon")
print("=" * 78)

# [PATCH D] fe_series[HEADLINE_H] is now c3_dated: a list of (date, coef)
# pairs, not a bare coefficient list. Build the series from real dates
# instead of re-assigning dates by list position.
s = pd.Series({d: c for d, c in fe_series[HEADLINE_H]}).sort_index()
n3 = len(s) // 3
print("\n  subperiods:")
for j in range(3):
    seg = s.iloc[j*n3:(j+1)*n3] if j < 2 else s.iloc[2*n3:]
    c, t, k = nw(seg)
    print(f"    {seg.index[0].date()} to {seg.index[-1].date()}  "
          f"{c*1e4:>7.2f}{stars(t):<3}(t={t:+.2f}, n={k})")

print("\n  alternative flow definitions:")
U, P_ = MU["U"], MU["P"]
alts = {
    "units growth (baseline)": MU["F"],
    "5-day units growth": U.pct_change(5, fill_method=None).replace([np.inf,-np.inf], np.nan),
    "TL flow / lagged AUM": ((U.diff() * P_) / (U.shift(1) * P_.shift(1))
                             ).replace([np.inf,-np.inf], np.nan),
}
for lbl, alt in alts.items():
    alt = alt.apply(lambda r: r.clip(r.quantile(WINSOR), r.quantile(1-WINSOR))
                    if r.notna().sum() >= 10 else r, axis=1)
    _, _, c3, _ = fm_variants(MU, HEADLINE_H, flow_override=alt)
    c, t, _ = nw(c3)
    print(f"    {lbl:<26} {c*1e4:>7.2f}{stars(t):<3}(t={t:+.2f})")

print("\n  placebo — flow randomly permuted within each day:")
_, _, cperm, _ = fm_variants(MU, HEADLINE_H, permute=True)
c, t, _ = nw(cperm)
print(f"    permuted flow              {c*1e4:>7.2f}{stars(t):<3}(t={t:+.2f})  "
      f"{'PASS' if abs(t) < 1.96 else 'FAIL — investigate'}")

if MU["INV"] is not None:
    print("\n  by investor count (a redemption moves units more in a small fund):")
    med = MU["INV"].iloc[-1].median()
    for lbl, codes in (("below median investors",
                        [c for c in MU["P"].columns if MU["INV"].iloc[-1].get(c, 0) < med]),
                       ("above median investors",
                        [c for c in MU["P"].columns if MU["INV"].iloc[-1].get(c, 0) >= med])):
        if len(codes) < MIN_FUNDS:
            continue
        _, _, c3, _ = fm_variants(MU, HEADLINE_H, codes=codes)
        c, t, _ = nw(c3)
        print(f"    {lbl:<26} {c*1e4:>7.2f}{stars(t):<3}(t={t:+.2f}, {len(codes)} funds)")


# ╔══════════════════════════════════════════════════════════════════╗
# ║  PART II — STALE-NAV TESTS                                       ║
# ╚══════════════════════════════════════════════════════════════════╝

assert len(MU["P"].columns) < 1900, (
    f"Universe has {len(MU['P'].columns)} funds — money-market exclusion "
    "did not apply. Expected about 1,796.")
print(f"\n[guard] mutual universe = {len(MU['P'].columns)} funds "
      f"(money-market excluded) — proceeding to Part II")

print("\n" + "=" * 78)
print("A. STALE-PRICING DIAGNOSTIC — first-order return autocorrelation")
print("=" * 78)
print("""
  A fund holding liquid domestic assets should show autocorrelation near
  zero. Persistent positive autocorrelation means today's NAV has not yet
  absorbed information already in the underlying market, which is the
  standard signature of stale or lagged valuation.
""")

cats_series = pd.Series(MU["cats"])
ac_rows = []
for cat in cats_series.value_counts().index:
    codes = [c for c, k in MU["cats"].items() if k == cat]
    if len(codes) < 5:
        continue
    acs = []
    for c in codes:
        r = MU["R"][c].dropna()
        if len(r) > 250:
            acs.append(r.autocorr(lag=1))
    if acs:
        ac_rows.append(dict(cat=cat, n=len(codes), ac=np.nanmean(acs),
                            ac_med=np.nanmedian(acs)))

ac_rows.sort(key=lambda r: -r["ac"])
print(f"  {'category':<16}{'funds':>7}{'mean AC(1)':>13}{'median AC(1)':>14}   flag")
for r in ac_rows:
    flag = "STALE?" if r["ac"] > 0.10 else ("elevated" if r["ac"] > 0.05 else "")
    print(f"  {r['cat']:<16}{r['n']:>7}{r['ac']:>13.4f}{r['ac_med']:>14.4f}   {flag}")

print("""
  Positive autocorrelation can indicate delayed valuation; the paper's
  further tests are in 04_revision_analyses.py (section C3/D4).
""")


print("=" * 78)
print("B. HEADLINE COEFFICIENT ON RESTRICTED UNIVERSES")
print("=" * 78)

FOREIGNISH = {"FOREIGN_FX"}
ILLIQUIDISH = {"FOREIGN_FX", "HEDGE", "FUND_BASKET"}
DOMESTIC_CORE = {"EQUITY", "DEBT", "GOLD", "PARTICIPATION", "VARIABLE",
                 "MIXED", "PRECIOUS"}

universes = {
    "all funds (baseline)":        list(MU["P"].columns),
    "excl. foreign/FX":            [c for c, k in MU["cats"].items() if k not in FOREIGNISH],
    "excl. foreign/FX + hedge":    [c for c, k in MU["cats"].items() if k not in ILLIQUIDISH],
    "domestic liquid core only":   [c for c, k in MU["cats"].items() if k in DOMESTIC_CORE],
}

print(f"\n  {'universe':<28}{'funds':>7}{'pooled':>16}{'category x date FE':>22}")
restricted = {}
for lbl, codes in universes.items():
    if len(codes) < MIN_FUNDS:
        print(f"  {lbl:<28}{len(codes):>7}   too few funds")
        continue
    c1, _, c3, _ = fm_variants(MU, HEADLINE_H, codes=codes)
    p_c, p_t, _ = nw(c1)
    f_c, f_t, n = nw(c3)
    restricted[lbl] = dict(n_funds=len(codes), pooled=p_c * 1e4, pooled_t=p_t,
                           fe=f_c * 1e4, fe_t=f_t, n_days=n)
    print(f"  {lbl:<28}{len(codes):>7}"
          f"{p_c*1e4:>10.2f}{stars(p_t):<3}({p_t:+.2f})".rjust(16)
          + f"{f_c*1e4:>10.2f}{stars(f_t):<3}({f_t:+.2f})".rjust(22))

base = restricted.get("all funds (baseline)")
core = restricted.get("domestic liquid core only")



print("\n" + "=" * 78)
print("C. FLOW-RETURN SENSITIVITY, CATEGORY BY CATEGORY")
print("=" * 78)
print("""
  Estimated within each category separately (no cross-category variation
  can contribute). Shows whether the pooled result rests on one or two
  categories or is broad-based.
""")
print(f"  {'category':<16}{'funds':>7}{'coefficient':>18}{'AC(1)':>10}")
cat_rows = []
for r in ac_rows:
    cat = r["cat"]
    codes = [c for c, k in MU["cats"].items() if k == cat]
    if len(codes) < MIN_FUNDS:
        continue
    c1, _, _, _ = fm_variants(MU, HEADLINE_H, codes=codes)
    c, t, n = nw(c1)
    if c != c:
        continue
    cat_rows.append(dict(cat=cat, n_funds=len(codes), coef=c * 1e4, t=t,
                         ac=r["ac"], n_days=n))
    print(f"  {cat:<16}{len(codes):>7}"
          f"{c*1e4:>11.2f}{stars(t):<3}({t:+.2f})".rjust(18)
          + f"{r['ac']:>10.3f}")
