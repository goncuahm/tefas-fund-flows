# ╔══════════════════════════════════════════════════════════════════╗
# ║  EXPAND THE DAILY PANEL — FAST (chunked range fetch)             ║
# ║                                                                  ║
# ║  pytefas accepts a DATE RANGE per call, so we pull a month at a  ║
# ║  time instead of a day at a time. ~40 calls instead of ~870:     ║
# ║  minutes rather than hours.                                      ║
# ║                                                                  ║
# ║  Still writes ONE CSV PER DAY, so the output is identical to     ║
# ║  your existing panel and the whole thing stays resumable.        ║
# ║  If a range call fails, that chunk falls back to day-by-day      ║
# ║  automatically rather than losing the month.                     ║
# ╚══════════════════════════════════════════════════════════════════╝
# ── 0. Install & imports ─────────────────────────────────────────────
!pip install pytefas --quiet

from pytefas import Crawler
import os, re, glob, time
import pandas as pd
from datetime import date, timedelta

# ════════════════════════════════════════════════════════════════════
#  CONFIG
# ════════════════════════════════════════════════════════════════════
BASE          = "/content/drive/MyDrive/Tefas/"
TARGET_FOLDER = BASE + "data/"       # keep the same folder as your updater
BACKFILL_TO   = date(2021, 9, 1)     # sample start
KIND          = "YAT"                # "YAT" mutual | "EMK" pension
CHUNK_DAYS    = 30                   # range size per API call
CHUNK_PAUSE   = 8                    # seconds between chunks
WITH_BREAKDOWN = False               # True = also pull asset composition
# ════════════════════════════════════════════════════════════════════

try:
    from google.colab import drive
    if not os.path.exists("/content/drive/MyDrive"):
        drive.mount("/content/drive")
except ImportError:
    pass

from pytefas import Crawler
tefas = Crawler()
os.makedirs(TARGET_FOLDER, exist_ok=True)


# ── What's already on disk? ─────────────────────────────────────────
def on_disk():
    return {re.search(r"(\d{4}-\d{2}-\d{2})", f).group(1)
            for f in os.listdir(TARGET_FOLDER)
            if f.startswith("tefas_daily_") and f.endswith(".csv")}

have = on_disk()
print("=" * 70)
print("BACKFILL — chunked range fetch")
print("=" * 70)
print(f"   On disk now : {len(have):,} days"
      + (f"  ({min(have)} -> {max(have)})" if have else ""))

end = date.fromisoformat(min(have)) - timedelta(days=1) if have \
      else date.today() - timedelta(days=1)

if end < BACKFILL_TO:
    print(f"   ✅ Panel already reaches {BACKFILL_TO} — nothing to do.")
    raise SystemExit

# ── Build the chunk list ────────────────────────────────────────────
chunks, cur = [], BACKFILL_TO
while cur <= end:
    stop = min(cur + timedelta(days=CHUNK_DAYS - 1), end)
    chunks.append((cur, stop))
    cur = stop + timedelta(days=1)

print(f"   Backfilling : {BACKFILL_TO} -> {end}")
print(f"   Chunks      : {len(chunks)} x {CHUNK_DAYS}d "
      f"(~{len(chunks)*(CHUNK_PAUSE+12)/60:.0f} min estimated)\n")


def save_days(df):
    """Split a multi-day frame into one CSV per date. Returns n saved."""
    if df is None or df.empty or "date" not in df.columns:
        return 0
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    n = 0
    for d, g in df.groupby(df["date"].dt.strftime("%Y-%m-%d")):
        out = os.path.join(TARGET_FOLDER, f"tefas_daily_{d}.csv")
        if os.path.exists(out):
            continue
        g.to_csv(out, index=False, encoding="utf-8-sig")
        n += 1
    return n


def fetch_range(a, b):
    """Range fetch, optionally merged with breakdown columns."""
    info = tefas.fetch(a.strftime("%Y-%m-%d"), b.strftime("%Y-%m-%d"),
                       columns="info", kind=KIND)
    if not WITH_BREAKDOWN or info is None or info.empty:
        return info
    try:
        brk = tefas.fetch(a.strftime("%Y-%m-%d"), b.strftime("%Y-%m-%d"),
                          columns="breakdown", kind=KIND)
        if brk is not None and not brk.empty:
            return pd.merge(info, brk, on=["date", "fund_code"], how="left")
    except Exception as e:
        print(f"        (breakdown failed, keeping info only: {str(e)[:40]})")
    return info


total_saved, failed_chunks = 0, []

for i, (a, b) in enumerate(chunks, 1):
    # skip a chunk whose weekdays are all already present
    wd = [a + timedelta(days=k) for k in range((b - a).days + 1)]
    wd = [d for d in wd if d.weekday() < 5]
    if wd and all(d.strftime("%Y-%m-%d") in have for d in wd):
        print(f"   [{i:>3}/{len(chunks)}] {a} -> {b}   (already complete)")
        continue

    print(f"   [{i:>3}/{len(chunks)}] {a} -> {b} ...", end=" ", flush=True)
    try:
        df = fetch_range(a, b)
        n = save_days(df)
        total_saved += n
        print(f"✅ {n} days"
              + (f", {len(df):,} rows" if df is not None and not df.empty else ""))
    except Exception as e:
        print(f"⚠️  range failed ({str(e)[:45]}) — day-by-day fallback")
        got = 0
        for d in wd:
            ds = d.strftime("%Y-%m-%d")
            if ds in have or os.path.exists(
                    os.path.join(TARGET_FOLDER, f"tefas_daily_{ds}.csv")):
                continue
            try:
                one = tefas.fetch(ds, columns="info", kind=KIND)
                got += save_days(one)
            except Exception:
                pass
            time.sleep(3)
        total_saved += got
        if got == 0:
            failed_chunks.append((a, b))
        print(f"        fallback recovered {got} days")

    have = on_disk()
    if i < len(chunks):
        time.sleep(CHUNK_PAUSE)


# ── Report ──────────────────────────────────────────────────────────
final = on_disk()
print("\n" + "=" * 70)
print(f"   Saved this run : {total_saved:,} days")
print(f"   Panel now      : {len(final):,} days  ({min(final)} -> {max(final)})")
print(f"   Approx years   : {len(final)/252:.1f}")
if failed_chunks:
    print(f"   ⚠️  {len(failed_chunks)} chunk(s) recovered nothing:")
    for a, b in failed_chunks:
        print(f"        {a} -> {b}")
    print("   Re-run this cell to retry them.")

# ── Gap check ───────────────────────────────────────────────────────
ds = sorted(date.fromisoformat(x) for x in final)
gaps = []
for x, y in zip(ds, ds[1:]):
    span = (y - x).days
    if span > 4:      # more than a long weekend
        gaps.append((x, y, span))
if gaps:
    print(f"\n   Gaps >4 days remaining ({len(gaps)}):")
    for x, y, n in gaps[:10]:
        print(f"      {x} -> {y}  ({n} days)")
else:
    print("\n   ✅ No significant gaps — panel is contiguous.")

print("\n   Next: re-run paper3_diagnostic.py on the expanded panel.")
print("   For the regime split, repeat with KIND='EMK' into a separate")
print("   folder — that contrast is the paper's strongest addition.")