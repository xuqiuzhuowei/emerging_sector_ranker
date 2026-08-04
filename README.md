# Sector Ranker

Module to prioritize, within a sector already chosen by the analyst, which
companies deserve an in-depth look before a possible purchase.

**It does not generate a buy signal.** It only produces a priority ranking
(top 5) with a breakdown of why each company sits where it does, so the
human analyst can decide where to look first.

This is a personal project built to apply quantitative techniques — it does
not include market data, proprietary watchlists, or the name of any entity.
The tickers used during development (MRNA, IBRX, MDGL) are only public test
cases used to validate Bloomberg mnemonics, not a recommendation or a real
portfolio.

## What this repo intentionally does NOT include

Deliberately excluded: proprietary watchlists/ticker lists, generated
outputs (`output/*.xlsx`), and the internal methodology memo. Each user
supplies their own ticker list via `--tickers-file` or `--tickers` (see "How
it's run" below).

## Current status

(updated 2026-07-10)

`bloomberg_client.py` is implemented and validated against a real Terminal
(see `verify_bloomberg_fields.py`). All the calculation logic is
implemented except for a single item, deliberately out of scope for now:

- `stage1_factors/pipeline_probabilistic.py::fetch_pipeline_items` —
  intentionally unimplemented: it requires a sector-specific project/
  clinical-phase pipeline mnemonic (e.g. biotech), and the module isn't
  currently focused on a specific sector. Blocked until the target sector
  is decided.

Resolved 2026-07-10 (chronological order):
- `quality_growth.py::fetch_quality_growth_inputs` — `OPER_MARGIN` +
  `SALES_REV_TURN`, confirmed in real use against MRNA/IBRX/MDGL via
  `test_partial_pipeline.py`.
- `legal_risk_flag.py::fetch_legal_regulatory_inputs` —
  `IS_LEGAL_LITIG_SETTLE_BASIC_SH`, the only legal signal available; the
  schema was simplified to a single boolean (no count of active
  litigations or separate warning letters — see the module docstring).
- `informed_sentiment.py::fetch_analyst_revision_series` — `BEST_EPS`,
  absolute 21-session difference.
- `informed_sentiment.py::fetch_ownership_series` — confirmed that
  `NUM_INSIDER_SHARES_PURCH`/`SOLD` do work via BDH (forward-filled,
  deduplicated to actual reporting dates); confirmed that
  `TOP_20_HOLDERS_PUBLIC_FILINGS` does NOT work via BDH (0 rows,
  snapshot only) — the ownership series is based solely on insider
  activity, without holders.
- `cash_runway_gate.py::has_recent_financing_announcement` — no dedicated
  Bloomberg field (none publicly documented); implemented as a balance-
  sheet proxy (cash surplus not explained by operating cash flow, over
  the already-confirmed `BS_CASH_NEAR_CASH_ITEM`/`CF_CASH_FROM_OPER`) —
  proxy limitations documented in its docstring.

The full pipeline (`pipeline.run_sector_ranking`) no longer depends on any
unconfirmed mnemonic; the only gap is `pipeline_probabilistic`, which can
remain disabled (bucket without that sub-score) until a sector is chosen.

### Methodology improvements applied (2026-07-20)

See `Memoria_Selector_Sectores_Emergentes.pdf` §5 and §7 for the full
rationale behind each one. All tested with synthetic cases before being
accepted:

1. **Cross-sectional percentile instead of z-score** (`normalization.py`) —
   `cross_sectional_percentile` (percentile rank + inverse normal)
   replaces `cross_sectional_zscore` in `normalize_factor` and in
   combining the `quality_growth`/`innovation`/`informed_sentiment`
   sub-scores. `winsorize()` was removed (it added nothing useful
   alongside a rank transform). Verified: a single outlier no longer
   flattens the real dispersion of the other companies.
2. **Weight renormalization over available buckets** (`combine_buckets`
   in `combination/risk_parity.py`) — a bucket with no data for a company
   no longer imputes 0.0 (which, on a percentile scale, is the sector
   MEAN, biasing toward the center): its weight is renormalized across
   the buckets that are actually available. New `buckets_used` field on
   `CombinedScore` / `AnalystRankingRow`, visible in the Excel output.
3. **`fsolve` convergence check** (`distance_to_default.py`) —
   `solve_asset_value_and_volatility` now also returns a `converged` flag
   (`ier == 1`); if it doesn't converge, `SurvivalScore.distance_to_default`
   is left as `None` instead of publishing a number that might not mean
   anything.
4. **Point-in-time market cap** (`universe/point_in_time.py`) —
   `_fetch_market_cap_asof` requests `CUR_MKT_CAP` via BDH with
   `end_date=as_of_date` (previously: BDP, always TODAY's value). This
   unlocks building `bucket_history` without look-ahead bias for
   `CALIBRATED` mode.
5. **`compute_bucket_volatility` fixed** — it used to average across
   companies first (~0 by construction, measuring universe composition
   rather than volatility); now it's the median of each individual
   company's time-series volatility.
6. ~~Propagate `periods_per_year` to `quality_growth`~~ — already
   implemented (`get_historical_data_with_periodicity_fallback`).
7. **Robust regression (Theil-Sen)** instead of OLS — in
   `compute_margin_trajectory_score`, `compute_rd_intensity_trend_score`,
   and `compute_patent_activity_score`. A single anomalous quarter no
   longer dominates the slope.
8. **`divergence_score` re-normalized before classification** —
   `compute_divergence_flags` computes the raw divergence for the whole
   universe and THEN re-normalizes it cross-sectionally
   (`divergence_score_cross_sectional`, new field on `DivergenceFlag`)
   before comparing against `watch_zscore_threshold`/`high_zscore_threshold`
   — so "1.5" actually means 1.5 standard deviations of that run's real
   divergence distribution.

~~Pending: confirm `TOT_RETURN_INDEX_GROSS_DVDS`~~ — ✅ resolved
2026-07-20: confirmed on Terminal, replaces `PX_LAST` in
`momentum/price_momentum.py`. The module no longer has any known
dividend-related limitation.

### Signal enrichment (2026-07-20, 4 fields confirmed by the user in FLDS)

All tested with synthetic cases:

- **`EQY_INST_PCT_SH_OUT`** (DS211, % institutional ownership, weekly
  since 2010) — the institutional leg that was missing from
  `informed_sentiment.py` (previously only analysts + insiders). The
  bucket goes from 2 to 4 combined signals via a weighted average over
  the ones available (same principle as combination Fix 2): EPS revision
  + target-price revision (weight 1.0, daily, no staleness) + insider
  activity + institutional ownership (weight = age-based decay, both
  low-frequency).
- **`BEST_TARGET_3MO_CHG`** (BE967, 3-month target-price revision,
  already precomputed by Bloomberg) — second analyst signal in
  `fetch_target_price_revision_series`, alongside the EPS revision.
- **`BS_PATENTS_TRADEMARKS_COPY_RGHTS`** (BM803, IP value on the balance
  sheet — NOT a patent count, it's an accounting valuation, but the best
  proxy available) — new patent proxy in `innovation.py`
  (`_fetch_patent_proxy`), with explicit handling of "N.A. for this
  company" (not all companies report it).
- **`T12_PROPERTY_PATENT_LITIGATION`** (LW002, number of active patent
  litigations in the last 12 months) — first ONGOING litigation signal
  (not just already-settled cases) in `legal_risk_flag.py`.
  `classify_legal_risk_level` now has a real `WATCH` level (previously
  only NONE/HIGH, with no data for the middle tier).

## What it does (ranking flow)

```
ticker list (manual)
    -> Stage -1  archetype/            rule-based archetype detection
                                       (scaling / pre-revenue-pipeline / hybrid)
    -> Stage 0   stage0_survival/      survival:
                                       - cash runway (hard gate) if pre-revenue
                                       - Merton/KMV distance-to-default
                                         (permissive, does not exclude) otherwise
    -> Stage 1   stage1_factors/       4 factor buckets:
                                       quality_growth, innovation,
                                       pipeline_probabilistic, informed_sentiment
    -> momentum/                       volatility-adjusted momentum
                                       (confirmation, not ranking)
    -> divergence/                     price vs. fundamentals flag
                                       (side signal, not part of the score)
    -> legal_risk/                     legal/regulatory flag
                                       (cross-cutting, not part of the score)
    -> combination/                    combines the buckets via risk parity +
                                       archetype weight profile
    -> output/                         top 5 in Excel, one bucket per column
```

Each folder is an independent stage; `pipeline.py` is the single
orchestrator that chains them together.

## How it's run

Command line, via `run_ranking.py` (already functional for input reading
and argument validation; the final call into the pipeline will raise
`NotImplementedError` until each stage is implemented):

```
python run_ranking.py --sector-id biotech_us_smallcap \
    --tickers-file my_tickers.txt \
    --success-rate-table success_rates.json
```

`--tickers-file` is a .txt file with one Bloomberg ticker per line (empty
lines or lines starting with `#` are ignored); alternatively, pass
`--tickers "MRNA US Equity,MDGL US Equity"` directly on the CLI. See
`python run_ranking.py --help` for the remaining options
(`--bucket-history-dir`, `--company-names-file`, `--as-of-date`, etc.).

It can also be called directly from Python:

```python
from datetime import date
from config import SectorConfig, RankingConfig
from pipeline import run_sector_ranking

sector_cfg = SectorConfig(sector_id="biotech_us_smallcap")
ranking_cfg = RankingConfig()  # default values; adjust as needed

table = run_sector_ranking(
    sector_cfg=sector_cfg,
    ranking_cfg=ranking_cfg,
    tickers=["MRNA US Equity", "MDGL US Equity", "..."],
    as_of_date=date.today(),
    stage_success_rate_table={"phase_1": 0.6, "phase_2": 0.35, "phase_3": 0.6, ...},
    bucket_history={...},          # historical scores per bucket (for volatility)
    legal_risk_lookback_days=365,
    company_names={"MRNA US Equity": "Moderna", ...},
)
```

Requires an active Bloomberg Terminal + DAPI on the machine where it runs
(`pip install xbbg`).

## Before implementing bloomberg_client.py

`verify_bloomberg_fields.py` checks, with a single call per field against
a known ticker, that the mnemonics identified in FLDS return non-empty
data via xbbg. Run it on the machine with an active Bloomberg Terminal +
DAPI:

```
python verify_bloomberg_fields.py
python verify_bloomberg_fields.py --ticker "OTHER US Equity"
```

This development environment does not have xbbg/blpapi or a Bloomberg
Terminal, so this script cannot be validated here — it must be run on your
machine, and the result confirmed before considering the
`bloomberg_client.py` implementation final.

## Where inputs come from

| What | Where |
|---|---|
| Sector to analyze and its configuration | `config.SectorConfig` (`sector_id`, currency, pipeline granularity) |
| **List of companies to rank** | `tickers` argument of `run_sector_ranking` — **always supplied by hand by the analyst**, the module does not resolve the universe automatically (see note in `universe/point_in_time.py`) |
| Analysis date | `as_of_date` argument (normally today) |
| Success rates per phase of the probabilistic pipeline | `stage_success_rate_table` argument (a manually maintained table, not sourced from Bloomberg) |
| Thresholds/windows for each stage (minimum runway, divergence threshold, etc.) | `config.py` — each stage has its own `...Config`, all with default values documented as starting heuristics |
| Human-readable company names | `company_names` argument |

## Output

An **Excel** file (never CSV) in the `output/` folder, containing:
- top 5 candidates in the sector,
- one column per bucket (not just the total score),
- detected archetype,
- price/fundamentals divergence flag,
- legal/regulatory risk flag,
- weighting mode for that run: **provisional** (equal weights, due to
  lack of history) or **calibrated** (real risk parity) — see
  `schemas.WeightingMode`,
- a separate sheet listing companies excluded by the cash runway gate (if
  any).

## Next steps

See `Memoria_Selector_Sectores_Emergentes.pdf` for the full rationale
behind each decision (§5-§8 in particular). Consolidated work list:

### A. Confirm/look up in Bloomberg

1. ~~`TOT_RETURN_INDEX_GROSS_DVDS`~~ — ✅ confirmed 2026-07-20, already
   implemented in `momentum/price_momentum.py`.
2. **`IS_LEGAL_LITIG_SETTLE_BASIC_SH`**, **`BEST_TARGET_3MO_CHG`**,
   **`EQY_INST_PCT_SH_OUT`**, **`BS_PATENTS_TRADEMARKS_COPY_RGHTS`**,
   **`T12_PROPERTY_PATENT_LITIGATION`** — already implemented and in use
   (see "Signal enrichment" above), but never tested by
   `verify_bloomberg_fields.py` against the Terminal. Run it for
   consistency (`BEST_TARGET_3MO_CHG` needs the
   `BEST_DATA_SOURCE_OVERRIDE="BST"` override, which this script does not
   apply — see the note next to the field in the script itself).
3. ~~Patents~~ — ✅ resolved with `BS_PATENTS_TRADEMARKS_COPY_RGHTS` (IP
   value proxy, not a count — see the limitation documented in
   `innovation.py`).
4. ~~Enrich informed sentiment~~ — ✅ resolved with `BEST_TARGET_3MO_CHG`
   (target-price revision) and `EQY_INST_PCT_SH_OUT` (institutional
   ownership). Optional, lower-priority item still open: $ value of
   insider transactions / number of distinct insiders (currently only
   share count).
5. **Enrich legal risk** (partially resolved): `T12_PROPERTY_PATENT_LITIGATION`
   already provides a real `WATCH` level, but it's still limited to
   PATENT litigation. Open, lower priority:
   - Other types of litigation (not just patents).
   - Regulatory warning letters (FDA or equivalent body) — specific
     search terms: "FDA warning letter", "consent decree", "SEC
     subpoena".
   - Credit rating actions (S&P/Moody's/Fitch) as a proxy.
6. **`fetch_pipeline_items`** — intentionally disconnected until a
   specific target sector is fixed (clinical phases in biotech, backlog
   in aerospace — there is no cross-sector field). The rest of the
   bucket (`compute_risk_adjusted_pipeline_value`, `get_stage_success_rate`,
   normalization) is already written and tested.

### B. Methodology improvements — ✅ ALL APPLIED 2026-07-20

See the "Methodology improvements applied" section above for the detail
of each one (cross-sectional percentile, weight renormalization, `fsolve`
convergence, point-in-time market cap, `compute_bucket_volatility`,
`periods_per_year` — already in place, robust regression, re-normalized
`divergence_score`). Full rationale in the methodology memo, §5 and §7.

Do not change without justification: `bucket_weight_cap` (0.10) and
`revenue_near_zero_threshold` are design decisions, not tunable
heuristics — see the methodology memo §7.
