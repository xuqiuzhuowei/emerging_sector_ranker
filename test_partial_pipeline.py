"""
================================================================================
 SECTOR RANKER · test_partial_pipeline.py — manual test of what already works
================================================================================
Tests ONLY the stages already implemented and confirmed against Bloomberg,
without going through pipeline.run_sector_ranking (which currently blocks
on pipeline_probabilistic/informed_sentiment/legal_risk — see README.md):

    universe -> archetype -> survival (Stage 0) ->
    quality_growth -> innovation

Run on a machine with an active Bloomberg Terminal + DAPI:

    python test_partial_pipeline.py

Edit TICKERS and SECTOR_ID below for your actual use case.
================================================================================
"""
from datetime import date

from config import ArchetypeConfig, CashRunwayConfig, SectorConfig, SurvivalConfig
from universe.point_in_time import build_snapshot_from_ticker_list
from archetype.archetype_detection import detect_archetypes_for_universe
from stage0_survival.survival_gate import score_universe_survival
from stage1_factors.quality_growth import compute_quality_growth_bucket
from stage1_factors.innovation import compute_innovation_bucket

# ============================= EDIT HERE ======================================
SECTOR_ID = "my_test_sector"
TICKERS = ["MRNA US Equity", "IBRX US Equity", "MDGL US Equity"]
AS_OF_DATE = date.today()
# =============================================================================

sector_cfg = SectorConfig(sector_id=SECTOR_ID)

print(f"[1/5] Building universe ({len(TICKERS)} tickers)...")
snapshot = build_snapshot_from_ticker_list(TICKERS, SECTOR_ID, AS_OF_DATE)
for c in snapshot.companies:
    print(f"   {c.identifier.bbg_ticker:<20} {c.identifier.name:<30} mkt_cap={c.market_cap} {c.currency}")

print("\n[2/5] Detecting archetype (Stage -1)...")
archetypes = detect_archetypes_for_universe(snapshot, ArchetypeConfig())
for ticker, result in archetypes.items():
    print(f"   {ticker:<20} {result.archetype.value:<25} {result.rule_inputs}")

print("\n[3/5] Stage 0 (survival)...")
survival_scores = score_universe_survival(snapshot, archetypes, SurvivalConfig(), CashRunwayConfig())
for ticker, score in survival_scores.items():
    print(f"   {ticker:<20} method={score.method:<18} excluded={score.excluded}"
          f" dd={score.distance_to_default} runway={score.cash_runway_months}")

excluded = {t for t, s in survival_scores.items() if s.excluded}
if excluded:
    print(f"   Excluded by cash runway: {excluded}")

surviving = type(snapshot)(
    sector_id=snapshot.sector_id,
    as_of_date=snapshot.as_of_date,
    companies=tuple(c for c in snapshot.companies if c.identifier.bbg_ticker not in excluded),
)

print("\n[4/5] quality_growth bucket...")
qg = compute_quality_growth_bucket(surviving, sector_cfg)
for ticker, fs in qg.scores.items():
    print(f"   {ticker:<20} raw={fs.raw_value} cross_z={fs.cross_sectional_z} size_z={fs.size_neutralized_z}")

print("\n[5/5] innovation bucket...")
inno = compute_innovation_bucket(surviving, sector_cfg)
for ticker, fs in inno.scores.items():
    print(f"   {ticker:<20} raw={fs.raw_value} cross_z={fs.cross_sectional_z} size_z={fs.size_neutralized_z}")

print("\n[OK] All tested stages ran without error.")

from xbbg import blp
for field in ["TOP_20_HOLDERS_PUBLIC_FILINGS", "NUM_INSIDER_SHARES_PURCH", "NUM_INSIDER_SHARES_SOLD"]:
    df = blp.bdh(tickers="AAPL US Equity", flds=field, start_date="2024-01-01", end_date="2026-07-10", backend="pandas", validate_fields=True)
    print(field, "->", len(df), "rows")
    print(df.head())
    print()
