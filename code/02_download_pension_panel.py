# ╔══════════════════════════════════════════════════════════════════╗
# ║  02 DOWNLOAD THE PENSION (EMK) PANEL                             ║
# ║  Same chunked range fetch as 01, with kind="EMK" and a separate  ║
# ║  folder. Resumable: re-run after any interruption.               ║
# ╚══════════════════════════════════════════════════════════════════╝
!pip install pytefas --quiet

from pytefas import Crawler
import os, re, glob, time
import pandas as pd
from datetime import date, timedelta

# ════════════════════════════════════════════════════════════════════
BASE          = "/content/drive/MyDrive/Tefas/"
TARGET_FOLDER = BASE + "pension_daily/"     # separate from mutual data
BACKFILL_TO   = date(2021, 9, 1)            # match the mutual sample
KIND          = "EMK"                       # pension funds
CHUNK_DAYS    = 30
CHUNK_PAUSE   = 8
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


def on_disk():
    return {re.search(r"(\d{4}-\d{2}-\d{2})", f).group(1)
            for f in os.listdir(TARGET_FOLDER)
            if f.startswith("tefas_emk_") and f.endswith(".csv")}


have = on_disk()
end  = date.today() - timedelta(days=1)

print("=" * 70)
print("PENSION (EMK) PANEL DOWNLOAD")
print("=" * 70)
print(f"   Already on disk : {len(have):,} days"
      + (f"  ({min(have)} -> {max(have)})" if have else ""))

chunks, cur = [], BACKFILL_TO
while cur <= end:
    stop = min(cur + timedelta(days=CHUNK_DAYS - 1), end)
    chunks.append((cur, stop))
    cur = stop + timedelta(days=1)

print(f"   Target span     : {BACKFILL_TO} -> {end}")
print(f"   Chunks          : {len(chunks)}  "
      f"(~{len(chunks)*(CHUNK_PAUSE+12)/60:.0f} min)\n")


def save_days(df):
    if df is None or df.empty or "date" not in df.columns:
        return 0
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    n = 0
    for d, g in df.groupby(df["date"].dt.strftime("%Y-%m-%d")):
        out = os.path.join(TARGET_FOLDER, f"tefas_emk_{d}.csv")
        if os.path.exists(out):
            continue
        g.to_csv(out, index=False, encoding="utf-8-sig")
        n += 1
    return n


total, failed = 0, []
for i, (a, b) in enumerate(chunks, 1):
    wd = [a + timedelta(days=k) for k in range((b - a).days + 1)]
    wd = [d for d in wd if d.weekday() < 5]
    if wd and all(d.strftime("%Y-%m-%d") in have for d in wd):
        print(f"   [{i:>3}/{len(chunks)}] {a} -> {b}   (complete)")
        continue

    print(f"   [{i:>3}/{len(chunks)}] {a} -> {b} ...", end=" ", flush=True)
    try:
        df = tefas.fetch(a.strftime("%Y-%m-%d"), b.strftime("%Y-%m-%d"),
                         columns="info", kind=KIND)
        n = save_days(df)
        total += n
        print(f"✅ {n} days"
              + (f", {len(df):,} rows" if df is not None and not df.empty else ""))
    except Exception as e:
        print(f"⚠️  {str(e)[:40]} — falling back to day-by-day")
        got = 0
        for d in wd:
            ds = d.strftime("%Y-%m-%d")
            if os.path.exists(os.path.join(TARGET_FOLDER, f"tefas_emk_{ds}.csv")):
                continue
            try:
                got += save_days(tefas.fetch(ds, columns="info", kind=KIND))
            except Exception:
                pass
            time.sleep(3)
        total += got
        if got == 0:
            failed.append((a, b))
        print(f"        recovered {got} days")

    have = on_disk()
    if i < len(chunks):
        time.sleep(CHUNK_PAUSE)


final = on_disk()
print("\n" + "=" * 70)
print(f"   Saved this run : {total:,} days")
print(f"   Panel now      : {len(final):,} days  ({min(final)} -> {max(final)})")
if failed:
    print(f"   ⚠️  {len(failed)} chunk(s) empty — re-run to retry")

ds = sorted(date.fromisoformat(x) for x in final)
gaps = [(x, y, (y - x).days) for x, y in zip(ds, ds[1:]) if (y - x).days > 4]
print(f"   {'✅ contiguous' if not gaps else f'⚠️ {len(gaps)} gaps >4 days'}")
for x, y, n in gaps[:5]:
    print(f"      {x} -> {y} ({n}d)")

# sanity check on the columns we need
sample = sorted(glob.glob(os.path.join(TARGET_FOLDER, "tefas_emk_*.csv")))[-1]
df = pd.read_csv(sample, encoding="utf-8-sig", nrows=5)
need = {"units": r"shares_outstanding|number_of_shares",
        "price": r"^price$|fiyat", "code": r"fund_code|^code$"}
print("\n   Required columns:")
for k, p in need.items():
    hit = next((c for c in df.columns if re.search(p, c, re.I)), None)
    print(f"      {'✅' if hit else '⚠️ MISSING'} {k:<6} {hit or ''}")
print(f"\n   Next: run pension_analysis.py")