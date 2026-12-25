# ╔══════════════════════════════════════════════════════════════════╗
# ║  05 PORTFOLIO TABLES (run after 04, same session)                ║
# ║  Original strategy with a fixed buy order, category-matched and  ║
# ║  equity benchmarks, and the settlement-accounted backtest.       ║
# ║  Writes revision_R1b_results.*                                   ║
# ╚══════════════════════════════════════════════════════════════════╝
import json
LOG, RES = [], {}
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



hdr("TABLE 4 (paper strategy), DETERMINISTIC BUY ORDER")
port_t4, _, turn_t4 = run_strategy(None)
rf_t4 = RF.reindex(port_t4.index); ok_t4 = rf_t4.notna()
b_t4 = MU["R"].loc[port_t4.index].mean(axis=1)
pp_t4, bb_t4 = perf_excess(port_t4[ok_t4], rf_t4[ok_t4]), perf_excess(b_t4[ok_t4], rf_t4[ok_t4])
d_t4 = (port_t4[ok_t4] - b_t4[ok_t4]).dropna()
RES["T4_deterministic"] = dict(port=pp_t4, bench=bb_t4, turnover=turn_t4,
                               diff_arith_pp=d_t4.mean() * TRADING_DAYS * 100,
                               t_nw10=nw(d_t4, 10)[1], t_nw21=nw(d_t4, 21)[1],
                               diff_compounded_pp=pp_t4["ann"] - bb_t4["ann"])
say(f"  excess: portfolio {pp_t4['ann']:.2f}% (Sharpe {pp_t4['sharpe']:.2f}, DD {pp_t4['dd']:.2f}%), "
    f"EW {bb_t4['ann']:.2f}% (Sharpe {bb_t4['sharpe']:.2f}, DD {bb_t4['dd']:.2f}%)")
say(f"  difference: {d_t4.mean()*TRADING_DAYS*100:+.2f} pp/yr arithmetic (t NW10 {nw(d_t4,10)[1]:+.2f}, "
    f"NW21 {nw(d_t4,21)[1]:+.2f}); {pp_t4['ann']-bb_t4['ann']:+.2f} pp compounded; turnover {turn_t4*100:.1f}%/day")
hdr("C5. CATEGORY-MATCHED AND EQUITY-ONLY BENCHMARKS")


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


with open(os.path.join(OUT_DIR, "revision_R1b_results.txt"), "w") as f:
    f.write("\n".join(LOG))
with open(os.path.join(OUT_DIR, "revision_R1b_results.json"), "w") as f:
    json.dump(_clean(RES), f, indent=1)
print("Saved revision_R1b_results.txt and .json to", OUT_DIR)
