"""Start the advisor app. Trains the models first if they are not saved yet.

    python start.py            # start the app (first run trains the models, ~5 min)
    python start.py --retrain  # train again, e.g. after changing the coalitions, then start
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / 'models' / 'advisor.joblib'

if '--retrain' in sys.argv or not MODELS.exists():
    subprocess.run([sys.executable, 'app/train.py'], cwd=ROOT, check=True)

subprocess.run([sys.executable, '-m', 'streamlit', 'run', 'app/app.py'], cwd=ROOT)
