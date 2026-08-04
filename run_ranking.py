"""
================================================================================
 SECTOR RANKER · run_ranking.py — command-line launcher
================================================================================
Manual entry point for the analyst: reads the ticker list from a
file or the command line, assembles the configuration, and calls
pipeline.run_sector_ranking. Runs on demand — there is no scheduler.

IMPORTANT: the pipeline does not yet have the calculation logic
implemented (see README.md, "Current status"). This script is already
functional for reading inputs and validating arguments, but the final
call to run_sector_ranking will raise NotImplementedError until each
stage is implemented.

Usage
-----
Tickers from a file (one per line, blank lines or lines starting with
'#' are ignored):

    python run_ranking.py --sector-id biotech_us_smallcap \\
        --tickers-file my_tickers.txt \\
        --success-rate-table success_rates.json

Tickers directly on the command line:

    python run_ranking.py --sector-id biotech_us_smallcap \\
        --tickers "MRNA US Equity,MDGL US Equity,IBRX US Equity" \\
        --success-rate-table success_rates.json

success_rates.json (historical success rates per phase of the
probabilistic pipeline — not sourced from Bloomberg, it's external
research/config):

    {"phase_1": 0.6, "phase_2": 0.35, "phase_3": 0.6, "approval": 0.85}

Optional company_names.json ({"MRNA US Equity": "Moderna", ...}) or CSV
with columns ticker,name.

Optional bucket_history/ folder: one CSV per bucket
(quality_growth.csv, innovation.csv, pipeline_probabilistic.csv,
informed_sentiment.csv, momentum.csv) with score history. If not
provided, the pipeline starts in PROVISIONAL mode (equal weights) for
lack of history — see schemas.WeightingMode and combination/risk_parity.py.
================================================================================
"""
from __future__ import annotations
import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from config import PipelineGranularity, RankingConfig, SectorConfig
from pipeline import run_sector_ranking


def _read_tickers_from_file(path: Path) -> list[str]:
    """Reads tickers from a text file, one per line. Ignores blank
    lines and lines starting with '#' (so tickers can be commented out
    without deleting them), same convention as the rest of the repo's
    launchers (see Pipeline/Run_selector_csv.py, leer_tickers_de_todos)."""
    if not path.exists():
        raise SystemExit(f"Cannot find the tickers file: '{path}'")
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    tickers = [line.strip() for line in lines
               if line.strip() and not line.strip().startswith("#")]
    if not tickers:
        raise SystemExit(f"'{path}' is empty or only contains comments.")
    return tickers


def _read_success_rate_table(path: Path | None) -> dict[str, float]:
    """Reads the per-phase success-rate table (JSON: {"phase": probability}).
    Not sourced from Bloomberg — it's external research/config that the
    analyst maintains by hand (see stage1_factors/pipeline_probabilistic.py)."""
    if path is None:
        print("[warning] No --success-rate-table: the probabilistic "
              "pipeline bucket will have no success rates to weight by.")
        return {}
    if not path.exists():
        raise SystemExit(f"Cannot find the success-rate table: '{path}'")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _read_company_names(path: Path | None) -> dict[str, str]:
    """Reads display company names from JSON ({"ticker": "name"})
    or CSV with columns ticker,name. Optional — if missing, the output
    table will use the ticker as the name."""
    if path is None:
        return {}
    if not path.exists():
        raise SystemExit(f"Cannot find the names file: '{path}'")
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8-sig"))
    df = pd.read_csv(path, encoding="utf-8-sig")
    return dict(zip(df["ticker"], df["name"]))


def _read_bucket_history(dir_path: Path | None) -> dict[str, pd.DataFrame]:
    """Reads the per-bucket score history from a folder with one CSV
    per bucket (bucket_name.csv). If no folder is given, or it's empty,
    returns {} — the pipeline must interpret that as "not enough
    history" and use the PROVISIONAL mode from combination/risk_parity.py."""
    if dir_path is None:
        print("[warning] No --bucket-history-dir: the combination stage "
              "will start in PROVISIONAL mode (equal weights) for lack of history.")
        return {}
    if not dir_path.exists():
        raise SystemExit(f"Cannot find the bucket_history folder: '{dir_path}'")
    history = {
        csv_path.stem: pd.read_csv(csv_path, index_col=0, parse_dates=True)
        for csv_path in sorted(dir_path.glob("*.csv"))
    }
    if not history:
        print(f"[warning] '{dir_path}' has no CSV files — PROVISIONAL mode.")
    return history


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Runs the ranking for a sector already decided by the analyst.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--sector-id", required=True,
                        help='Sector identifier, e.g. "biotech_us_smallcap".')

    tickers_group = parser.add_mutually_exclusive_group(required=True)
    tickers_group.add_argument("--tickers-file", type=Path,
                               help="Text file with one Bloomberg ticker per line.")
    tickers_group.add_argument("--tickers", type=str,
                               help='Comma-separated tickers, e.g. "MRNA US Equity,MDGL US Equity".')

    parser.add_argument("--as-of-date", type=str, default=None,
                        help="Analysis date YYYY-MM-DD (default: today).")
    parser.add_argument("--currency", type=str, default="USD",
                        help="Sector reference currency (default: USD).")
    parser.add_argument("--pipeline-granularity", type=str,
                        choices=[g.value for g in PipelineGranularity],
                        default=PipelineGranularity.PROJECT_LEVEL.value,
                        help="Granularity of the probabilistic pipeline bucket.")
    parser.add_argument("--success-rate-table", type=Path, default=None,
                        help="JSON with success rates per phase of the probabilistic pipeline.")
    parser.add_argument("--bucket-history-dir", type=Path, default=None,
                        help="Folder with one history CSV per bucket (optional).")
    parser.add_argument("--company-names-file", type=Path, default=None,
                        help="Optional JSON or CSV with display company names.")
    parser.add_argument("--legal-risk-lookback-days", type=int, default=365,
                        help="Window in days for the legal/regulatory flag (default: 365).")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output folder for the Excel file (default: config.OutputConfig.output_dir).")

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    tickers = (
        _read_tickers_from_file(args.tickers_file)
        if args.tickers_file
        else [t.strip() for t in args.tickers.split(",") if t.strip()]
    )
    as_of_date = (
        datetime.strptime(args.as_of_date, "%Y-%m-%d").date()
        if args.as_of_date
        else date.today()
    )

    sector_cfg = SectorConfig(
        sector_id=args.sector_id,
        currency=args.currency,
        pipeline_granularity=PipelineGranularity(args.pipeline_granularity),
    )
    ranking_cfg = RankingConfig()
    if args.output_dir:
        ranking_cfg = RankingConfig(
            **{**ranking_cfg.__dict__, "output": ranking_cfg.output.__class__(
                **{**ranking_cfg.output.__dict__, "output_dir": args.output_dir})}
        )

    stage_success_rate_table = _read_success_rate_table(args.success_rate_table)
    bucket_history = _read_bucket_history(args.bucket_history_dir)
    company_names = _read_company_names(args.company_names_file)

    print(f"Sector: {args.sector_id}  |  {len(tickers)} tickers  |  as_of_date={as_of_date}")

    try:
        tabla = run_sector_ranking(
            sector_cfg=sector_cfg,
            ranking_cfg=ranking_cfg,
            tickers=tickers,
            as_of_date=as_of_date,
            stage_success_rate_table=stage_success_rate_table,
            bucket_history=bucket_history,
            legal_risk_lookback_days=args.legal_risk_lookback_days,
            company_names=company_names,
        )
    except NotImplementedError:
        print(
            "\n[pending] pipeline.run_sector_ranking does not yet have "
            "the calculation logic implemented (see README.md, 'Current "
            "status'). This launcher already validates and prepares all "
            "inputs correctly; the internal stages still need to be implemented."
        )
        return 1

    print(tabla)
    return 0


if __name__ == "__main__":
    sys.exit(main())
