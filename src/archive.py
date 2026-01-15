"""
Output Archive Management.

Implements the output retention policy:
- Final outputs (PDF, CSV) are dated and archived when a new day's run starts
- Supporting files are always overwritten (not archived)
- Archives are append-only (never deleted or modified)

Usage:
    from src.archive import enforce_retention_policy
    enforce_retention_policy()  # Call at start of pipeline
"""
import logging
import re
import shutil
from datetime import datetime
from pathlib import Path

from src.config import OUTPUTS_DIR, ARCHIVES_DIR, SUPPORTING_DIR, RUN_DATE, LOGS_DIR

LOGS_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

DATED_FILE_PATTERNS = [
    r"daily_forecast_(\d{4}-\d{2}-\d{2})\.pdf",
    r"submission_(\d{4}-\d{2}-\d{2})\.csv",
]


def extract_date_from_filename(filename: str) -> str | None:
    """
    Extract date from a dated output filename.
    
    Args:
        filename: Name of the file (e.g., "daily_forecast_2026-01-14.pdf")
        
    Returns:
        Date string (YYYY-MM-DD) if found, None otherwise
    """
    for pattern in DATED_FILE_PATTERNS:
        match = re.match(pattern, filename)
        if match:
            return match.group(1)
    return None


def is_archivable_file(filepath: Path) -> bool:
    """
    Check if a file is a dated output that should be archived.
    
    Args:
        filepath: Path to the file
        
    Returns:
        True if file matches dated output patterns
    """
    return extract_date_from_filename(filepath.name) is not None


def archive_old_outputs(run_date: str = None) -> list[Path]:
    """
    Move outputs from previous days to the archives folder.
    
    Files from the current run_date are left in place (will be overwritten).
    Files from previous dates are moved to /archives/.
    
    Args:
        run_date: Current run date (YYYY-MM-DD). Defaults to RUN_DATE from config.
        
    Returns:
        List of paths to archived files
    """
    if run_date is None:
        run_date = RUN_DATE
    
    archived_files = []
    
    # Ensure directories exist
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    ARCHIVES_DIR.mkdir(parents=True, exist_ok=True)
    
    for filepath in OUTPUTS_DIR.iterdir():
        if filepath.is_dir():
            continue
        
        # checking if this is a dated output file
        file_date = extract_date_from_filename(filepath.name)
        if file_date is None:
            continue
        
        # if file is from a previous date, archive it
        if file_date != run_date:
            dest_path = ARCHIVES_DIR / filepath.name
            
            # if same file already exists in archives, skip
            if dest_path.exists():
                logger.info(f"Archive already exists, skipping: {filepath.name}")
                continue
            
            shutil.move(str(filepath), str(dest_path))
            archived_files.append(dest_path)
            logger.info(f"Archived: {filepath.name} -> archives/")
    
    return archived_files


def enforce_retention_policy(run_date: str = None) -> dict:
    """
    Enforce the output retention policy before a pipeline run.
    
    1. Archives outputs from previous days
    2. Ensures supporting directory exists (will be overwritten)
    3. Returns summary of actions taken
    
    Args:
        run_date: Current run date (YYYY-MM-DD). Defaults to RUN_DATE from config.
        
    Returns:
        Dict with policy enforcement summary
    """
    if run_date is None:
        run_date = RUN_DATE
    
    logger.info("=" * 60)
    logger.info(f"Enforcing output retention policy for run date: {run_date}")
    logger.info("=" * 60)
    
    archived = archive_old_outputs(run_date)

    SUPPORTING_DIR.mkdir(parents=True, exist_ok=True)
    
    summary = {
        "run_date": run_date,
        "archived_count": len(archived),
        "archived_files": [p.name for p in archived],
    }
    
    if archived:
        logger.info(f"Archived {len(archived)} file(s) from previous run(s)")
    else:
        logger.info("No files to archive (first run or same-day re-run)")
    
    logger.info("Retention policy enforced successfully")
    return summary


def get_archive_inventory() -> list[dict]:
    """
    List all archived files with their dates.
    
    Returns:
        List of dicts with file info
    """
    ARCHIVES_DIR.mkdir(parents=True, exist_ok=True)
    
    inventory = []
    for filepath in sorted(ARCHIVES_DIR.iterdir()):
        if filepath.is_file():
            file_date = extract_date_from_filename(filepath.name)
            inventory.append({
                "filename": filepath.name,
                "date": file_date,
                "size_kb": filepath.stat().st_size / 1024,
            })
    
    return inventory


if __name__ == "__main__":
    result = enforce_retention_policy()
    print(f"Archived {result['archived_count']} files")
    
    print("\nArchive inventory:")
    for item in get_archive_inventory():
        print(f"  {item['filename']} ({item['date']}) - {item['size_kb']:.1f} KB")

