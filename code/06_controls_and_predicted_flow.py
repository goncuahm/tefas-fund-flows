# ╔══════════════════════════════════════════════════════════════════╗
# ║  06 CONTROLS ONE GROUP AT A TIME; PREDICTED VS RESIDUAL FLOW     ║
# ║  Run after 04, same session. Writes revision_R1c_results.*       ║
# ╚══════════════════════════════════════════════════════════════════╝
import json
LOG, RES = [], {}
hdr("F1. ADDING CONTROLS ONE GROUP AT A TIME (21-day horizon)")
say("  Every row uses the same fund-days: those with ALL added controls")
say("  available, so changes come from the controls, not the sample.")
mask = MU["fwd"][H].notna()
for k, v in EXTRA.items():
    mask &= v.notna()
Y_common = MU["fwd"][H].where(mask)
GROUPS = [("baseline (1-, 5-, 21-day returns)", []),
          ("+ 63/126/252-day returns", ["r63", "r126", "r252"]),
          ("+ 60-day volatility", ["vol60"]),
          ("+ market and category betas", ["beta_m", "beta_c"]),
          ("+ log size", ["size"]),
          ("+ log investors", ["inv"]),
          ("+ log age", ["age"]),
          ("+ zero-flow share", ["zero_flow"]),
          ("all controls", XC)]
GROUPS = [(n, [x for x in g if x in EXTRA]) for n, g in GROUPS]
RES["F1"] = {}
for scope, fe, codes in (("cat x date", "catdate", None), ("equity", "none", EQ)):
    specs = {n: (["flow"] + CTRL + g, fe, codes) for n, g in GROUPS}
    out = run_fm(specs, extra=EXTRA, yvar=Y_common)
    RES["F1"][scope] = {}
    say(f"\n  {scope}:")
    for n, _ in GROUPS:
        m, t, d_ = nw(out[n]["flow"], 21)
        RES["F1"][scope][n] = dict(coef_bp=m * 1e4, t=t, days=d_)
        say(f"      {n:<40}{fmt(m, t)}  days={d_}")
# also: baseline on the full sample vs the common sample (pure sample effect)
out = run_fm({"cat x date": (["flow"] + CTRL, "catdate", None),
              "equity": (["flow"] + CTRL, "none", EQ)})
for n, dv in out.items():
    m, t, d_ = nw(dv["flow"], 21)
    RES["F1"][f"{n} full sample baseline"] = dict(coef_bp=m * 1e4, t=t, days=d_)
    say(f"  {n}, baseline on the full sample: {fmt(m, t)}  days={d_}")

hdr("F2. PREDICTED VS RESIDUAL FLOW, EACH PER ONE S.D. OF ITSELF")
pc, rc, sdr = {}, {}, []
for d in DATES:
    df = day_frame(MU, d, None, H)
    if len(df) < MIN_FUNDS:
        continue
    Xr = np.column_stack([np.ones(len(df))] + [df[v].values for v in CTRL])
    g = np.linalg.lstsq(Xr, df["flow"].values, rcond=None)[0]
    fhat = Xr @ g
    res = df["flow"].values - fhat
    if fhat.std() <= 0 or res.std() <= 0:
        continue
    X = np.column_stack([np.ones(len(df)), (fhat - fhat.mean()) / fhat.std(), res / res.std()])
    b = np.linalg.lstsq(X, df["y"].values, rcond=None)[0]
    pc[d], rc[d] = b[1], b[2]
    sdr.append(fhat.std() / df["flow"].std(ddof=0))
sp_, sr_ = pd.Series(pc).sort_index(), pd.Series(rc).sort_index()
RES["F2"] = dict(predicted=nw_bp(sp_, 21), residual=nw_bp(sr_, 21),
                 sd_predicted_over_sd_flow=float(np.mean(sdr)))
say(f"  predicted (by past returns) flow, per s.d. of itself  {fmt(*nw(sp_, 21)[:2])}")
say(f"  residual flow, per s.d. of itself                     {fmt(*nw(sr_, 21)[:2])}")
say(f"  s.d. of predicted flow / s.d. of flow: {np.mean(sdr):.3f}")

with open(os.path.join(OUT_DIR, "revision_R1c_results.txt"), "w") as f:
    f.write("\n".join(LOG))
with open(os.path.join(OUT_DIR, "revision_R1c_results.json"), "w") as f:
    json.dump(_clean(RES), f, indent=1)
print("Saved revision_R1c_results.txt and .json to", OUT_DIR)
