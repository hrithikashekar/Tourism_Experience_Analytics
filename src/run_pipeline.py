"""Run the complete project end-to-end:  python src/run_pipeline.py"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
STEPS = ["data_cleaning.py", "eda.py", "sql_analysis.py", "train_regression.py", "train_classification.py",
         "recommender.py", "segmentation.py"]

for s in STEPS:
    print(f"\n{'=' * 70}\n>> {s}\n{'=' * 70}")
    subprocess.run([sys.executable, str(HERE / s)], check=True, cwd=HERE)
print("\nDone. Launch the app with:  streamlit run app/streamlit_app.py")
