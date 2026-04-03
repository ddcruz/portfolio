from pathlib import Path
import sys

# Allow running from project root without requiring editable install first.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from rag_pipeline_databricks.main import main


if __name__ == "__main__":
    main()
