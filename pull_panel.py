#!/usr/bin/env python3
"""
pull_panel.py — Tiingo EOD data pull for the ETF market topology project.

Builds the core 40-ticker panel (plus the extended robustness branch and the
external factor proxies) from Tiingo's end-of-day endpoint, with a per-ticker
cache, a metadata audit, and the pipeline checks specified in the project doc.

Tiingo's adjustment methodology follows the CRSP standard and incorporates BOTH
splits and dividends, so `adjClose` is the correct total-return series. `close`
is raw and must not be used: several panel members (SHY, IEF, TLT, TIP, LQD,
HYG, VNQ, IYR, XLU) derive a large share of total return from distributions,
and mixing price-only bond series with total-return equity series corrupts the
stock-bond edge sign and HYG's cluster affiliation.

Usage
-----
    # credentials: either a real environment variable ...
    export TIINGO_API_KEY=...          # bash / zsh
    set TIINGO_API_KEY=...             # Windows cmd (no quotes, no spaces)
    $env:TIINGO_API_KEY = "..."        # PowerShell

    # ... or a .env file in this directory (needs `pip install python-dotenv`):
    #     TIINGO_API_KEY=your_token_here
    # Add .env to .gitignore.

    python pull_panel.py                 # fetch (cached) + checks
    python pull_panel.py --audit         # also hit the meta endpoint (2x requests)
    python pull_panel.py --force         # ignore cache, refetch everything
    python pull_panel.py --tier all      # core + extended + factor proxies

Outputs (under ./data/)
-----------------------
    raw/<TICKER>.csv          per-ticker snapshot, exactly as returned
    panel_adjclose.csv        wide adjusted-close panel (the modelling input)
    panel_returns.csv         wide log-return panel
    panel_volume.csv          wide volume panel (for the staleness check)
    inception_audit.csv       per-ticker startDate / endDate / name / exchange
    manifest.json             vendor, pull date, adjustment convention, hashes
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# Load TIINGO_API_KEY from a .env file in the working directory, if present.
# Optional: a real environment variable still works without python-dotenv
# installed, and takes precedence over .env by default.
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

# --------------------------------------------------------------------------- #
# Universe                                                                      #
# --------------------------------------------------------------------------- #

CORE = [
    # US equity core
    "SPY", "QQQ", "IWM", "RSP",
    # Sectors
    "XLY", "XLP", "XLE", "XLF", "XLV", "XLI", "XLB", "XLK", "XLU",
    # Real assets (VNQ/IYR = deliberate near-duplicate validation pair)
    "VNQ", "IYR",
    # Rates
    "SHY", "IEF", "TLT", "TIP",
    # Credit
    "LQD", "HYG",
    # Commodities
    "GLD", "SLV", "USO", "DBA", "GDX",
    # FX
    "UUP", "FXE",
    # International equity
    "EFA", "EEM", "EWJ", "EWG", "EWU", "EWA",
    "EWC", "EWZ", "EWY", "EWT", "FXI", "EWW",
]

# Short-history robustness branch. Deliberately NOT in the core panel: XLC
# (Jun 2018) and XLRE (Oct 2015) would collapse a balanced panel's common start
# to mid-2018, deleting the GFC, the euro crisis and the 2015 devaluation.
EXTENDED = ["XLRE", "XLC", "INDA"]

# External factor proxies. Used only in the latent-vs-known factor comparison.
# Held out of the topology panel to avoid circularity (comparing extracted PCs
# against assets that helped construct them is partly mechanical) and because
# all four are long-only US equity and would sit as near-duplicate nodes
# adjacent to SPY on the raw layer.
FACTOR_PROXIES = ["MTUM", "VLUE", "QUAL", "USMV"]

# The pipeline unit test: two near-identical US REIT funds. If these do not end
# up adjacent in the MST, something upstream is broken.
VALIDATION_PAIR = ("VNQ", "IYR")

TIERS = {
    "core": CORE,
    "extended": CORE + EXTENDED,
    "all": CORE + EXTENDED + FACTOR_PROXIES,
}

# --------------------------------------------------------------------------- #
# Config                                                                        #
# --------------------------------------------------------------------------- #

BASE = "https://api.tiingo.com/tiingo/daily"
START = "2003-01-01"          # well before any panel member's inception
DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"
SLEEP = 1.5                   # be polite; free tier is symbol-rate limited
TIMEOUT = 30
RETRIES = 4

# Tiingo's free tier resets on the hour, so back off in minutes, not seconds.
RATE_LIMIT_BACKOFF = [60, 300, 900, 1800]

PRICE_COLS = [
    "date", "close", "adjClose", "volume", "adjVolume",
    "divCash", "splitFactor",
]


# --------------------------------------------------------------------------- #
# HTTP                                                                          #
# --------------------------------------------------------------------------- #

def _session(token: str) -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "Content-Type": "application/json",
        "Authorization": f"Token {token}",
    })
    return s


class RateLimited(RuntimeError):
    """Raised when the vendor's rate limit is hit and backoff is exhausted."""


def _get(session: requests.Session, url: str, params: dict | None = None) -> list | dict:
    """
    GET with backoff.

    Tiingo's free tier resets hourly, so a 429 is not something to retry out of
    in seconds. Honour Retry-After when supplied; otherwise back off in long
    steps and give up with a distinct exception so the caller can abort cleanly
    rather than burning the remaining quota on doomed requests.
    """
    last = None
    for attempt in range(RETRIES):
        try:
            r = session.get(url, params=params or {}, timeout=TIMEOUT)
            if r.status_code == 429:
                hinted = r.headers.get("Retry-After")
                wait = int(hinted) if (hinted or "").isdigit() else RATE_LIMIT_BACKOFF[
                    min(attempt, len(RATE_LIMIT_BACKOFF) - 1)]
                print(f"    rate limited (429); sleeping {wait}s "
                      f"[{attempt + 1}/{RETRIES}]", file=sys.stderr)
                time.sleep(wait)
                last = RateLimited(f"429 on {url}")
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            last = e
            time.sleep(2 * (attempt + 1))
    if isinstance(last, RateLimited):
        raise last
    raise RuntimeError(f"failed after {RETRIES} attempts: {url} ({last})")


# --------------------------------------------------------------------------- #
# Metadata audit                                                                #
# --------------------------------------------------------------------------- #

def audit_from_prices(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Build the inception audit from the price data already in hand.

    The meta endpoint's `startDate` is just the earliest date price data exists
    for an asset — which is exactly `df.index[0]` on a full-history price pull.
    Since this project pulls full history anyway, calling meta separately
    doubles the request count (two endpoints per ticker, 80 calls for the
    panel) to learn something the prices already contain. On a free tier capped
    near 50 requests/hour that is the difference between a one-session pull and
    a two-session one.

    What is lost: `name`, `exchangeCode`, and the vendor's `endDate`. None are
    load-bearing here. Use `--audit` if you want them.
    """
    rows = []
    for t, f in frames.items():
        px = f["adjClose"].dropna() if "adjClose" in f else pd.Series(dtype=float)
        rows.append({
            "ticker": t,
            "name": None,
            "exchangeCode": None,
            "startDate": px.index[0] if len(px) else pd.NaT,
            "endDate": px.index[-1] if len(px) else pd.NaT,
            "n_obs": int(len(px)),
            "source": "derived_from_prices",
        })
    df = pd.DataFrame(rows)
    return df.sort_values("startDate", na_position="first").reset_index(drop=True)


def audit_universe(session: requests.Session, tickers: list[str]) -> pd.DataFrame:
    """
    Hit the meta endpoint for each ticker to recover startDate / endDate.

    This is the cheap way to find the binding inception constraint BEFORE
    pulling any prices. DBA and UUP (both 2007) are the expected binding
    members of the core panel, but verify rather than assume.
    """
    rows = []
    for i, t in enumerate(tickers, 1):
        print(f"  [{i}/{len(tickers)}] meta {t}")
        try:
            m = _get(session, f"{BASE}/{t}")
            rows.append({
                "ticker": t,
                "name": m.get("name"),
                "exchangeCode": m.get("exchangeCode"),
                "startDate": m.get("startDate"),
                "endDate": m.get("endDate"),
            })
        except RuntimeError as e:
            print(f"    WARNING: meta failed for {t}: {e}", file=sys.stderr)
            rows.append({"ticker": t, "name": None, "exchangeCode": None,
                         "startDate": None, "endDate": None})
        time.sleep(SLEEP)

    df = pd.DataFrame(rows)
    for c in ("startDate", "endDate"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    return df.sort_values("startDate", na_position="first").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Price pull                                                                    #
# --------------------------------------------------------------------------- #

def fetch_prices(session: requests.Session, ticker: str, start: str,
                 force: bool = False) -> pd.DataFrame:
    """Fetch one ticker's full EOD history, caching the raw response to CSV."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache = RAW_DIR / f"{ticker}.csv"

    if cache.exists() and not force:
        df = pd.read_csv(cache, parse_dates=["date"])
        return df.set_index("date").sort_index()

    payload = _get(session, f"{BASE}/{ticker}/prices",
                   {"startDate": start, "format": "json"})
    if not payload:
        raise RuntimeError(f"empty price payload for {ticker}")

    df = pd.DataFrame(payload)
    # Tiingo returns ISO timestamps with a UTC offset; strip tz so the index is
    # a plain trading-date index and joins across tickers cleanly.
    df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_localize(None).dt.normalize()
    keep = [c for c in PRICE_COLS if c in df.columns]
    df = df[keep].sort_values("date")
    df.to_csv(cache, index=False)
    time.sleep(SLEEP)
    return df.set_index("date")


def build_panel(session: requests.Session, tickers: list[str], start: str,
                force: bool) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """
    Fetch each ticker, skipping any already cached.

    Aborts on the first exhausted rate limit rather than continuing: once the
    hourly quota is gone, every further request fails AND consumes quota, so
    pressing on digs the hole deeper. Cached tickers are preserved, so a later
    re-run resumes exactly where this one stopped.
    """
    frames: dict[str, pd.DataFrame] = {}
    remaining: list[str] = []

    for i, t in enumerate(tickers, 1):
        cached = (RAW_DIR / f"{t}.csv").exists() and not force
        print(f"  [{i}/{len(tickers)}] {t}{' (cached)' if cached else ''}")
        try:
            frames[t] = fetch_prices(session, t, start, force)
        except RateLimited:
            remaining = tickers[i - 1:]
            print(f"\n  RATE LIMIT EXHAUSTED at {t}. Stopping.", file=sys.stderr)
            print(f"  {len(frames)} ticker(s) cached; {len(remaining)} remaining: "
                  f"{', '.join(remaining)}", file=sys.stderr)
            print("  Re-run after the quota resets (hourly on Tiingo's free "
                  "tier). Cached tickers are skipped automatically.",
                  file=sys.stderr)
            break
        except RuntimeError as e:
            print(f"    ERROR: {t} failed: {e}", file=sys.stderr)
            remaining.append(t)

    return frames, remaining


def wide(frames: dict[str, pd.DataFrame], field: str) -> pd.DataFrame:
    return pd.DataFrame({t: f[field] for t, f in frames.items() if field in f}).sort_index()


# --------------------------------------------------------------------------- #
# Checks (project doc section 2.5)                                              #
# --------------------------------------------------------------------------- #

def check_common_start(adj: pd.DataFrame) -> dict:
    """
    Check 1. Record the TRUE common start rather than assuming Feb 2008.

    The balanced panel is what shrinkage and eigendecomposition need, so the
    latest-inception member sets the sample start for the whole study.
    """
    balanced = adj.dropna(how="any")
    first_valid = adj.apply(lambda s: s.first_valid_index())
    binding = first_valid.sort_values(ascending=False)

    print("\n[check 1] common start")
    if balanced.empty:
        print("  FAIL: no date on which every ticker has data")
        return {"common_start": None, "n_obs": 0}

    start = balanced.index[0]
    print(f"  balanced panel starts {start.date()}  ({len(balanced):,} obs)")
    print("  binding tickers (latest inception first):")
    for t, d in binding.head(5).items():
        print(f"    {t:<6} {d.date() if pd.notna(d) else 'n/a'}")

    return {
        "common_start": str(start.date()),
        "n_obs": int(len(balanced)),
        "binding": {t: str(d.date()) for t, d in binding.head(5).items() if pd.notna(d)},
    }


def check_staleness(vol: pd.DataFrame, adj: pd.DataFrame,
                    window: int = 252, threshold: float = 0.05) -> dict:
    """
    Check 2. Flag thin or stale series in the early sample.

    DBA is the thinnest core member; a stale-price artifact would surface as
    spurious LOW connectivity in the network rather than as an obvious error,
    which is the failure mode worth catching before it becomes a finding.
    """
    print(f"\n[check 2] staleness — first {window} balanced trading days")
    balanced = adj.dropna(how="any")
    if balanced.empty:
        print("  skipped (no balanced panel)")
        return {}

    early = balanced.iloc[:window]
    zero_ret = (early.pct_change().abs() < 1e-10).mean()
    v = vol.reindex(early.index)
    med_vol = v.median()

    flagged = {}
    for t in early.columns:
        frac = float(zero_ret.get(t, np.nan))
        if pd.notna(frac) and frac > threshold:
            flagged[t] = round(frac, 4)

    print(f"  median early-sample volume, thinnest 5:")
    for t, mv in med_vol.sort_values().head(5).items():
        print(f"    {t:<6} {mv:>14,.0f}")
    if flagged:
        print(f"  FLAGGED (>{threshold:.0%} zero-return days):")
        for t, frac in sorted(flagged.items(), key=lambda kv: -kv[1]):
            print(f"    {t:<6} {frac:.1%}")
    else:
        print(f"  no ticker exceeds {threshold:.0%} zero-return days — clean")

    return {"flagged": flagged,
            "thinnest": {t: float(mv) for t, mv in med_vol.sort_values().head(5).items()}}


def check_validation_pair(adj: pd.DataFrame, window: int = 126) -> dict:
    """
    Check 3. VNQ/IYR are near-identical US REIT funds. Their correlation should
    be extremely high and they should be nearest neighbours in the distance
    matrix. If not, the adjustment or alignment is broken upstream.
    """
    a, b = VALIDATION_PAIR
    print(f"\n[check 3] validation pair {a}/{b}")
    if a not in adj or b not in adj:
        print("  skipped (pair not in panel)")
        return {}

    r = np.log(adj.dropna(how="any")).diff().dropna(how="all")
    if r.empty:
        print("  skipped (no balanced returns)")
        return {}

    rho = float(r[a].corr(r[b]))
    print(f"  full-sample correlation: {rho:.4f}")

    # Is each the other's nearest neighbour under d = sqrt(2(1-rho))?
    C = r.corr()
    dv = np.sqrt(2 * (1 - C.to_numpy(copy=True)))
    np.fill_diagonal(dv, np.inf)
    d = pd.DataFrame(dv, index=C.index, columns=C.columns)
    nn_a, nn_b = d[a].idxmin(), d[b].idxmin()
    mutual = (nn_a == b) and (nn_b == a)
    print(f"  nearest neighbour of {a}: {nn_a}")
    print(f"  nearest neighbour of {b}: {nn_b}")
    print(f"  {'PASS' if mutual and rho > 0.95 else 'FAIL — investigate before proceeding'}")

    # Rolling stability of the pair correlation, as an early-warning series.
    roll = r[a].rolling(window).corr(r[b])
    return {"corr": rho, "nn_a": nn_a, "nn_b": nn_b, "mutual": bool(mutual),
            "rolling_min": float(roll.min()) if roll.notna().any() else None}


def check_dividend_adjustment(frames: dict[str, pd.DataFrame],
                              tol: float = 5e-3) -> dict:
    """
    Check 4. Verify the adjusted series actually carries distributions.

    Tiingo follows CRSP methodology, so on an ex-dividend date the adjusted
    return should approximately equal the raw return grossed up by the
    distribution:

        adjClose_t / adjClose_{t-1} - 1  ~  (close_t + divCash_t) / close_{t-1} - 1

    This is the single most important check in the file. If it fails, the panel
    is silently price-only and every bond node is wrong.
    """
    print("\n[check 4] dividend adjustment")
    results = {}
    for t, f in frames.items():
        if not {"close", "adjClose", "divCash"}.issubset(f.columns):
            continue
        f = f.sort_index()
        ex = f[f["divCash"] > 0]
        if ex.empty:
            results[t] = {"n_exdiv": 0, "max_err": None}
            continue

        adj_ret = f["adjClose"].pct_change()
        # Raw total return, split-corrected.
        sf = f["splitFactor"] if "splitFactor" in f else pd.Series(1.0, index=f.index)
        raw_tr = (f["close"] * sf + f["divCash"]) / f["close"].shift(1) - 1

        err = (adj_ret - raw_tr).reindex(ex.index).abs()
        results[t] = {"n_exdiv": int(len(ex)),
                      "max_err": float(err.max()) if err.notna().any() else None}

    bad = {t: v for t, v in results.items()
           if v["max_err"] is not None and v["max_err"] > tol}
    n_paying = sum(1 for v in results.values() if v["n_exdiv"] > 0)
    print(f"  {n_paying} tickers with distributions checked")
    if bad:
        print(f"  MISMATCH on {len(bad)} ticker(s) (tol={tol}):")
        for t, v in sorted(bad.items(), key=lambda kv: -kv[1]["max_err"])[:10]:
            print(f"    {t:<6} max err {v['max_err']:.4f} over {v['n_exdiv']} ex-dates")
        print("  -> confirm you are using adjClose, not close.")
    elif n_paying == 0:
        print("  INCONCLUSIVE: no ex-dividend dates in the sample. Almost every "
              "panel member distributes, so this itself is suspicious — check "
              "that divCash is being returned.")
    else:
        print("  adjClose reconciles with close+divCash on ex-dates — adjustment confirmed")

    # Distribution share of total return: the bond nodes should be dominated by
    # it. NOTE: `close` is the RAW close and is NOT split-adjusted, so a naive
    # last/first ratio understates the price return for any ticker that has
    # split, inflating the apparent dividend contribution. Compound the
    # split-corrected daily price return instead.
    share = {}
    for t, f in frames.items():
        if not {"close", "adjClose"}.issubset(f.columns):
            continue
        b = f.dropna(subset=["close", "adjClose"]).sort_index()
        if len(b) < 2:
            continue
        sf = b["splitFactor"] if "splitFactor" in b else pd.Series(1.0, index=b.index)
        price_ret_d = (b["close"] * sf) / b["close"].shift(1) - 1
        price_tr = float((1 + price_ret_d.dropna()).prod() - 1)
        total_tr = float(b["adjClose"].iloc[-1] / b["adjClose"].iloc[0] - 1)
        yrs = max((b.index[-1] - b.index[0]).days / 365.25, 1e-9)
        # Annualised distribution yield implied by the gap. This is the
        # economically meaningful figure: ranking by raw percentage-point gap
        # just surfaces whichever names compounded hardest, burying the
        # distribution-dominated bond nodes that most need checking.
        implied_yield = float(((1 + total_tr) / (1 + price_tr)) ** (1 / yrs) - 1)
        n_splits = int((sf != 1.0).sum())
        share[t] = {"price_return": price_tr, "total_return": total_tr,
                    "years": round(yrs, 2), "implied_ann_yield": implied_yield,
                    "n_splits": n_splits}

    print("\n  implied annualised distribution yield (highest first):")
    print("  sanity check — bond and REIT nodes should top this list;")
    print("  a near-zero yield on a known distributor means the adjustment failed.")
    gaps = sorted(share.items(), key=lambda kv: -kv[1]["implied_ann_yield"])
    for t, v in gaps[:8]:
        flag = f"  [{v['n_splits']} split(s)]" if v["n_splits"] else ""
        print(f"    {t:<6} {v['implied_ann_yield']:>6.2%}/yr   "
              f"price {v['price_return']:>9.1%}  total {v['total_return']:>9.1%}{flag}")

    return {"mismatches": bad, "return_decomposition": share}


# --------------------------------------------------------------------------- #
# Manifest (project doc section 2.4 — reproducibility)                          #
# --------------------------------------------------------------------------- #

def write_manifest(tier: str, tickers: list[str], start: str,
                   checks: dict) -> None:
    """
    Back-adjusted series shift historical LEVELS on re-pull (returns are
    invariant), so the raw snapshot plus a dated manifest is what makes the
    study reproducible.
    """
    hashes = {}
    for p in sorted(RAW_DIR.glob("*.csv")):
        hashes[p.stem] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]

    manifest = {
        "vendor": "Tiingo",
        "endpoint": f"{BASE}/<ticker>/prices",
        "adjustment_convention": (
            "adjClose — CRSP methodology, incorporates BOTH splits and "
            "dividends. Back-adjusted: historical levels shift on re-pull, "
            "returns do not."
        ),
        "modelling_field": "adjClose",
        "pull_timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tier": tier,
        "n_tickers": len(tickers),
        "tickers": tickers,
        "requested_start": start,
        "validation_pair": list(VALIDATION_PAIR),
        "checks": checks,
        "file_sha256_16": hashes,
    }
    (DATA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nwrote {DATA_DIR / 'manifest.json'}")


# --------------------------------------------------------------------------- #
# Main                                                                          #
# --------------------------------------------------------------------------- #

def main() -> int:
    global SLEEP

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", choices=list(TIERS), default="core",
                    help="which universe to pull (default: core)")
    ap.add_argument("--start", default=START, help=f"start date (default {START})")
    ap.add_argument("--force", action="store_true", help="ignore cache, refetch")
    ap.add_argument("--audit-only", action="store_true",
                    help="metadata audit only, no price pulls")
    ap.add_argument("--audit", action="store_true",
                    help="force the metadata audit even if inception_audit.csv "
                         "exists (it costs one request per ticker, which on the "
                         "free tier can exhaust the hourly quota before the "
                         "price pull begins)")
    ap.add_argument("--sleep", type=float, default=SLEEP,
                    help=f"seconds between requests (default {SLEEP})")
    args = ap.parse_args()
    SLEEP = args.sleep

    token = os.environ.get("TIINGO_API_KEY")
    if not token:
        print("ERROR: TIINGO_API_KEY not found.\n"
              "  Set it in the environment, or create a .env file in this\n"
              "  directory containing a single line:\n"
              "      TIINGO_API_KEY=your_token_here\n"
              "  (.env requires `pip install python-dotenv`, and should be\n"
              "  listed in .gitignore.)", file=sys.stderr)
        return 1

    tickers = TIERS[args.tier]
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    session = _session(token)

    print(f"tier={args.tier}  n={len(tickers)}  start={args.start}\n")

    # ---- optional metadata audit (costs one request per ticker) ---------- #
    audit_path = DATA_DIR / "inception_audit.csv"
    if args.audit or args.audit_only:
        print(f"[1/3] metadata audit — {len(tickers)} extra requests")
        meta = audit_universe(session, tickers)
        meta.to_csv(audit_path, index=False)
        print(f"  wrote {audit_path}")
        print("\n  earliest available date per ticker (latest 8 inceptions):")
        for _, r in meta.dropna(subset=["startDate"]).tail(8).iterrows():
            print(f"    {r['ticker']:<6} {r['startDate'].date()}  {r['name']}")
        if args.audit_only:
            return 0
    else:
        print("[1/3] metadata audit — skipped; inception dates are derived "
              "from the price pull (saves one request per ticker). "
              "Use --audit for names and exchange codes.")

    # ---- price pull ------------------------------------------------------ #
    print("\n[2/3] price pull")
    frames, remaining = build_panel(session, tickers, args.start, args.force)
    if not frames:
        print("ERROR: nothing fetched.", file=sys.stderr)
        return 1
    if remaining:
        print(f"\n  INCOMPLETE PANEL: {len(remaining)} ticker(s) missing. "
              f"Checks below run on what was fetched and are NOT the final "
              f"word — re-run to complete before using any output.",
              file=sys.stderr)

    if not (args.audit or audit_path.exists()):
        derived = audit_from_prices(frames)
        derived.to_csv(audit_path, index=False)
        print(f"\n  derived inception audit -> {audit_path}")
        print("  latest 8 inceptions (these set the sample start):")
        for _, r in derived.dropna(subset=["startDate"]).tail(8).iterrows():
            print(f"    {r['ticker']:<6} {r['startDate'].date()}  "
                  f"{r['n_obs']:,} obs")

    adj = wide(frames, "adjClose")
    vol = wide(frames, "volume")
    rets = np.log(adj).diff()

    adj.to_csv(DATA_DIR / "panel_adjclose.csv")
    vol.to_csv(DATA_DIR / "panel_volume.csv")
    rets.to_csv(DATA_DIR / "panel_returns.csv")
    print(f"\n  wrote panel_adjclose.csv  {adj.shape[0]:,} x {adj.shape[1]}")

    # ---- checks ---------------------------------------------------------- #
    print("\n[3/3] checks")
    checks = {
        "common_start": check_common_start(adj),
        "staleness": check_staleness(vol, adj),
        "validation_pair": check_validation_pair(adj),
        "dividend_adjustment": check_dividend_adjustment(frames),
    }

    write_manifest(args.tier, tickers, args.start, checks)

    print("\nNext: fix the sample start from check 1 before running any "
          "rolling-window estimation, and confirm check 3 passed before "
          "interpreting any network output.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
