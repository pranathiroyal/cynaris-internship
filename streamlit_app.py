"""Streamlit Community Cloud entrypoint.

Point the Cloud app at `streamlit_app.py` (repo root); this file sits next to
requirements.txt so Cloud installs the right dependencies. On first start the app
downloads the public dataset and trains the selected models (~10-20 s).
"""

import runpy
from pathlib import Path

APP = Path(__file__).parent / "src" / "disease_predictor" / "app" / "streamlit_app.py"
runpy.run_path(str(APP), run_name="__main__")
