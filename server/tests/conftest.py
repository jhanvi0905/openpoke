"""Point the app at a throwaway data directory before anything imports it.

Importing ``server`` opens several stores straight away, so a fixture would be
too late. This directory must therefore stay a plain folder: with an
``__init__.py`` pytest would import ``server`` before running this file.
Blank Langfuse keys keep tests from ever sending to the project in ``.env``.
"""

import os
import sys
import tempfile
from pathlib import Path

os.environ["OPENPOKE_DATA_DIR"] = tempfile.mkdtemp(prefix="openpoke-tests-")
for _name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "OPENPOKE_TRACE_CONTENT"):
    os.environ[_name] = ""

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
