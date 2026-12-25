# ╔══════════════════════════════════════════════════════════════════╗
# ║  07 DAYS VS FUNDS; COEFFICIENT BY CALENDAR YEAR                  ║
# ║  Run after 06, same session. Writes revision_R1d_results.*       ║
# ╚══════════════════════════════════════════════════════════════════╝
import json
LOG, RES = [], {}
Y = MU["fwd"][H]
BASE = {"cat x date": (["flow"] + CTRL, "catdate", None),
        "equity": (["flow"] + CTRL, "none", EQ)}


def only_days(Ym, days):
    Z = Ym.copy()
    Z.loc[~Z.index.isin(days)] = np.nan
    return Z


hdr("G1. IS THE F1 DROP A LOSS OF DAYS OR A LOSS OF FUNDS? (21-day, baseline controls)")
say("  common days = days with enough fund-days that have every added control")
say("  (the 952 days of F1); other days = the rest of the 1183.")
oc = run_fm(BASE, yvar=Y_common)
RES["G1"] = {}
for n, spec in BASE.items():
    cdays = oc[n]["flow"].dropna().index
    rows = [("all days, all funds (Table baseline)", Y),
            ("common days, all funds", only_days(Y, cdays)),
            ("other days, all funds", only_days(Y, Y.index.difference(cdays))),
            ("common days, funds with all controls (F1)", Y_common),
            ("common days, funds missing a control", only_days(Y.where(~mask), cdays))]
    say(f"\n  {n}:   (other days run from {str(Y.index.difference(cdays).min())[:10]}"
        f" to {str(Y.index.difference(cdays).max())[:10]})")
    RES["G1"][n] = {}
    for lab, Ym in rows:
        o = run_fm({n: spec}, yvar=Ym)
        m, t, d_ = nw(o[n]["flow"], 21)
        RES["G1"][n][lab] = dict(coef_bp=m * 1e4 if m == m else None, t=t, days=d_)
        say(f"      {lab:<44}{fmt(m, t)}  days={d_}")

hdr("G2. BASELINE FLOW COEFFICIENT BY CALENDAR YEAR (full sample, NW 21)")
of = run_fm(BASE)
RES["G2"] = {}
for n in BASE:
    s = of[n]["flow"].dropna()
    say(f"\n  {n}:")
    RES["G2"][n] = {}
    for yr, g in s.groupby(pd.to_datetime(s.index).year):
        m, t, d_ = nw(g, 21)
        RES["G2"][n][int(yr)] = dict(coef_bp=m * 1e4 if m == m else None, t=t, days=d_)
        say(f"      {yr}   {fmt(m, t)}  days={d_}")

with open(os.path.join(OUT_DIR, "revision_R1d_results.txt"), "w") as f:
    f.write("\n".join(LOG))
with open(os.path.join(OUT_DIR, "revision_R1d_results.json"), "w") as f:
    json.dump(RES, f, indent=2, default=float)
print(f"Saved revision_R1d_results.txt and .json to {OUT_DIR}")
