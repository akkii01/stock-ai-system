"""One-command end-to-end pipeline runner for Northgate AI Stock Predictor & Portfolio System.

Satisfies PRD Section 14.2 & 19 reproducibility requirement:
Rebuilds dataset, math verification, EDA, ML + DL models, FinBERT sentiment,
Ledoit-Wolf MPT portfolio optimization, recommendations, and final 12-15 page report.
"""
import argparse
import time

from src.build_report import generate_written_reports
from src.clean import run_cleaning
from src.eda import run_eda
from src.features import run_feature_engineering
from src.ingest import run_ingestion
from src.math_utils import run_math_verification
from src.models_dl import train_deep_learning_models
from src.models_ml import train_classical_ml
from src.portfolio import run_portfolio_optimization
from src.recommend import run_recommendation_engine
from src.sentiment import run_sentiment_pipeline
from src.utils import setup_logger

logger = setup_logger("NorthgatePipeline")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce Northgate Quantitative Research AI Stock & Portfolio Pipeline."
    )
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config file.")
    parser.add_argument(
        "--skip-ingest",
        action="store_true",
        help="Skip live Yahoo Finance / FRED download and reuse data/raw/ parquet files.",
    )
    parser.add_argument(
        "--skip-dl",
        action="store_true",
        help="Skip PyTorch deep learning training (reuses existing models/dl_*.pt if present).",
    )
    parser.add_argument(
        "--skip-sentiment",
        action="store_true",
        help="Skip live news RSS / FinBERT scoring (reuses cached data/processed/sentiment_daily.parquet).",
    )
    args = parser.parse_args()

    t0 = time.time()
    logger.info("=== Starting Northgate End-to-End Quantitative Pipeline ===")

    if not args.skip_ingest:
        run_ingestion(args.config)
    else:
        logger.info("Skipping live ingestion (--skip-ingest flag set).")

    run_cleaning(args.config)
    run_feature_engineering(args.config)
    run_math_verification(args.config)
    run_eda(args.config)
    train_classical_ml(args.config)

    if not args.skip_dl:
        train_deep_learning_models(args.config)
    else:
        logger.info("Skipping PyTorch DL stage (--skip-dl flag set).")

    if not args.skip_sentiment:
        run_sentiment_pipeline(args.config)
    else:
        logger.info("Skipping live sentiment stage (--skip-sentiment flag set).")

    run_portfolio_optimization(args.config)
    run_recommendation_engine(args.config)
    generate_written_reports(args.config)

    elapsed = time.time() - t0
    logger.info(f"=== Northgate Pipeline Completed Successfully in {elapsed:.1f}s ===")


if __name__ == "__main__":
    main()