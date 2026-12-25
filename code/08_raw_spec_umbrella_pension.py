# ╔══════════════════════════════════════════════════════════════════╗
# ║  08 SPEC (0); YOUNG FUNDS; OFFICIAL UMBRELLAS; PENSION (NW 21)   ║
# ║  Run after 07, same session. Needs data/tefas_umbrella_2026-12-24.csv║
# ║  copied to the Tefas folder on Drive. Writes revision_R1e_results.*║
# ╚══════════════════════════════════════════════════════════════════╝
import json
LOG, RES = [], {}

hdr("H1. SPECIFICATION (0), POOLED, NO CONTROLS (NW 21 lags)")
RES["H1"] = {}
for h_ in HORIZONS:
    o = run_fm({"(0)": (["flow"], "none", None)}, h=h_)
    m, t, d_ = nw(o["(0)"]["flow"], 21)
    m10, t10, _ = nw(o["(0)"]["flow"], 10)
    RES["H1"][int(h_)] = dict(coef_bp=m * 1e4, t_nw21=t, t_nw10=t10, days=d_)
    say(f"  {h_:>2}-day   {fmt(m, t)}   (NW10 t {t10:+.2f})  days={d_}")

hdr("H2. EQUITY FUND-DAYS MISSING A CONTROL ON THE COMMON DAYS")
oc_ = run_fm({"eq": (["flow"] + CTRL, "none", EQ)}, yvar=Y_common)
cdays_ = oc_["eq"]["flow"].dropna().index
Yeq = MU["fwd"][H].loc[cdays_, EQ]
have_y = Yeq.notna() & MU["F"].loc[cdays_, EQ].notna()
miss = have_y & ~mask.loc[cdays_, EQ]
full = have_y & mask.loc[cdays_, EQ]
hist = MU["P"][EQ].notna().cumsum().loc[cdays_]          # prices seen so far in the panel
RES["H2"] = dict(fund_days_missing=int(miss.values.sum()),
                 fund_days_full=int(full.values.sum()))
say(f"  equity fund-days with every control: {int(full.values.sum()):,}")
say(f"  equity fund-days missing a control:  {int(miss.values.sum()):,}")
for lab, msk in (("missing a control", miss), ("every control", full)):
    hv = hist.where(msk).stack()
    q = hv.quantile([.25, .5, .75]).round(0).tolist()
    s252 = float((hv < 252).mean())
    s120 = float((hv < 120).mean())
    RES["H2"][lab] = dict(hist_q25_q50_q75=q, share_hist_lt_252=s252, share_hist_lt_120=s120)
    say(f"  {lab:<20} panel history (days) q25/q50/q75 = {q};  <252 days: {s252:.1%};  <120 days: {s120:.1%}")
say("  share of missing fund-days on which each control is unavailable:")
RES["H2"]["missing_by_control"] = {}
for k, v in EXTRA.items():
    vv = v.reindex(index=cdays_, columns=EQ)
    sh = float((vv.isna() & miss).values.sum() / max(miss.values.sum(), 1))
    RES["H2"]["missing_by_control"][k] = sh
    say(f"      {k:<12} {sh:6.1%}")
n_funds = int(miss.any(axis=0).sum())
RES["H2"]["funds_with_missing_days"] = n_funds
say(f"  equity funds contributing missing fund-days: {n_funds}")

# ══════════════════════════════════════════════════════════════════
#  H3–H4  official TEFAS umbrella types (snapshot 24 Dec 2026, taken
#  from tefas.gov.tr; upload the CSV to the Tefas folder on Drive)
# ══════════════════════════════════════════════════════════════════
UMB_FILE = os.path.join(os.path.dirname(OUT_DIR.rstrip("/")), "tefas_umbrella_2026-12-24.csv")
umb = pd.read_csv(UMB_FILE).set_index("fund_code")["umbrella_type"].to_dict()

hdr("H3. TITLE-BASED CATEGORIES VS OFFICIAL TEFAS UMBRELLA TYPES")
matched = [c for c in ALL if c in umb]
say(f"  sample funds still listed on TEFAS (Dec 2026): {len(matched)} of {len(ALL)}")
xt = pd.crosstab(pd.Series([CATS[c] for c in matched], name="title category"),
                 pd.Series([umb[c] for c in matched], name="official umbrella"))
say(xt.to_string())
RES["H3"] = dict(matched=len(matched), n_all=len(ALL), crosstab=xt.to_dict())

hdr("H4. EQUITY BY OFFICIAL UMBRELLA, AND CELLS DEFINED BY UMBRELLA (21-day, NW 21)")
eq_hs = [c for c in EQ if umb.get(c) == "Hisse Senedi"]
eq_sb = [c for c in EQ if umb.get(c) == "Serbest"]
eq_na = [c for c in EQ if c not in umb]
RES["H4"] = {}
for lab, codes in (("equity, official equity umbrella", eq_hs),
                   ("equity, official Serbest (hedge) umbrella", eq_sb),
                   ("equity, no longer listed", eq_na)):
    _mf = MIN_FUNDS
    MIN_FUNDS = 15
    o = run_fm({"x": (["flow"] + CTRL, "none", codes)})
    MIN_FUNDS = _mf
    m, t, d_ = nw(o["x"]["flow"], 21)
    RES["H4"][lab] = dict(funds=len(codes), coef_bp=m * 1e4 if m == m else None, t=t, days=d_)
    say(f"  {lab:<44} {len(codes):>4} funds  {fmt(m, t)}  days={d_}")
say("  (equity sub-groups use MIN_FUNDS = 15)")
_CATS = CATS
try:
    CATS = {c: umb[c] for c in matched}
    o = run_fm({"u": (["flow"] + CTRL, "catdate", matched)})
    m, t, d_ = nw(o["u"]["flow"], 21)
    RES["H4"]["listed funds, umbrella x date FE"] = dict(coef_bp=m * 1e4, t=t, days=d_)
    say(f"  listed funds, umbrella x date FE            {len(matched):>4} funds  {fmt(m, t)}  days={d_}")
    CATS = _CATS
    o = run_fm({"c": (["flow"] + CTRL, "catdate", matched)})
    m, t, d_ = nw(o["c"]["flow"], 21)
    RES["H4"]["listed funds, title category x date FE"] = dict(coef_bp=m * 1e4, t=t, days=d_)
    say(f"  listed funds, title category x date FE      {len(matched):>4} funds  {fmt(m, t)}  days={d_}")
finally:
    CATS = _CATS

hdr("H5. PENSION COMPARISON ON COMPARABLE MANDATES, NW 21 (D7 repeated)")
_nw_saved = nw
RES["H5"] = {}
try:
    nw = lambda x, lags=21: _nw_saved(x, lags)
    for lbl, A_codes, B_codes in (("mandated excl. money-market vs mutual", None, pe_mech_nomm),
                                  ("selectable pension equity vs mutual equity", EQ, pe_sel_eq)):
        _mf = MIN_FUNDS
        MIN_FUNDS = 15 if B_codes is pe_sel_eq else _mf
        (ma, mt, _), (pa, ptt, _), (dd_, dt_, n_) = regime_pair(H, MU, A_codes, PE, B_codes)
        MIN_FUNDS = _mf
        RES["H5"][lbl] = dict(mutual=dict(coef_bp=ma * 1e4, t=mt), pension=dict(coef_bp=pa * 1e4, t=ptt),
                              diff=dict(coef_bp=dd_ * 1e4, t=dt_, days=n_), pension_funds=len(B_codes))
        say(f"  {lbl:<46} mutual {fmt(ma, mt)}  pension {fmt(pa, ptt)}  diff {fmt(dd_, dt_)}  days={n_}")
finally:
    nw = _nw_saved

with open(os.path.join(OUT_DIR, "revision_R1e_results.txt"), "w") as f:
    f.write("\n".join(LOG))
with open(os.path.join(OUT_DIR, "revision_R1e_results.json"), "w") as f:
    json.dump(RES, f, indent=2, default=float)
print(f"Saved revision_R1e_results.txt and .json to {OUT_DIR}")
