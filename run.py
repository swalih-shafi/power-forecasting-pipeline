"""
German Power Fair Value Pipeline - Single Entry Point

Usage:
    python run_all.py

This executes the full pipeline and produces two deliverables:
    1. outputs/daily_forecast_YYYY-MM-DD.pdf  (trader-ready report)
    2. outputs/submission_YYYY-MM-DD.csv       (out-of-sample predictions)

Output Retention Policy:
    - Final outputs are dated and archived when a new day starts
    - Re-running same day overwrites (no duplicates)
    - Archives are append-only (never deleted)
    - Supporting files are always overwritten
"""
import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))

from src.ingestion import run_ingestion
from src.qa import run_qa
from src.processing import run_processing
from src.features import run_feature_engineering
from src.models import run_forecasting
from src.curve import run_curve_translation
from src.commentary import run_commentary_generation
from src.visualization import create_all_plots
from src.report import generate_all_deliverables
from src.archive import enforce_retention_policy
from src.config import RUN_DATE


def main():
    """Run complete pipeline and generate final deliverables."""
    print("\n" + "=" * 70)
    print("GERMAN POWER FAIR VALUE PIPELINE")
    print("=" * 70)
    print(f"Run date: {RUN_DATE}")
    print(f"Run started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70 + "\n")
    
    try:
        print("STEP 0/9: Enforcing Output Retention Policy")
        print("-" * 70)
        archive_result = enforce_retention_policy()
        if archive_result["archived_count"] > 0:
            print(f"   Archived {archive_result['archived_count']} file(s) from previous run(s)")
        else:
            print("   No files to archive (same-day re-run or first run)")
        print("✓ Retention policy enforced\n")
        
        print("STEP 1/9: Data Ingestion (ENTSO-E API)")
        print("-" * 70)
        run_ingestion()
        print("✓ Ingestion complete\n")
        
        print("STEP 2/9: Data Quality Checks")
        print("-" * 70)
        qa_pass = run_qa()
        if not qa_pass:
            print("QA warnings detected, but continuing...")
        print("✓ QA complete\n")
        
        print("STEP 3/9: Data Processing")
        print("-" * 70)
        run_processing()
        print("✓ Processing complete\n")
        
        print("STEP 4/9: Feature Engineering")
        print("-" * 70)
        run_feature_engineering()
        print("✓ Feature engineering complete\n")
        
        print("STEP 5/9: Model Training & Forecasting")
        print("-" * 70)
        run_forecasting()
        print("✓ Forecasting complete\n")
        
        print("STEP 6/9: Curve Translation (incl. Peak Shape)")
        print("-" * 70)
        run_curve_translation()
        print("✓ Curve translation complete\n")
        
        print("STEP 7/9: LLM Commentary Generation")
        print("-" * 70)
        run_commentary_generation()
        print("✓ Commentary complete\n")
        
        print("STEP 8/9: Creating Visualizations")
        print("-" * 70)
        create_all_plots()
        print("✓ Visualizations complete\n")
        
        print("STEP 9/9: Generating Final Deliverables")
        print("-" * 70)
        deliverables = generate_all_deliverables()
        print("✓ Deliverables complete\n")
        
        print("=" * 70)
        print("PIPELINE COMPLETE")
        print("=" * 70)
        print(f"\nRun date: {RUN_DATE}")
        print("\nFINAL DELIVERABLES (in outputs/):")
        print(f"   • {deliverables['pdf_report'].name}")
        print(f"   • {deliverables['submission_csv'].name}")
        print("\nSupporting files: outputs/supporting/")
        print("Archives: archives/ (previous days' outputs)")
        print("Logs: logs/")
        print("\n" + "=" * 70 + "\n")
        
        return deliverables
        
    except Exception as e:
        print(f"\n✗ Pipeline failed: {e}")
        raise


if __name__ == "__main__":
    main()
