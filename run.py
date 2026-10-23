import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = next(
    (path for path in (ROOT / ".venv/bin/python", ROOT / "backend/.venv/bin/python") if path.is_file()),
    Path(sys.executable),
)

if not shutil.which("npm"):
    raise SystemExit("npm tidak ditemukan. Install Node.js lalu jalankan ulang python run.py.")

subprocess.run(["npm", "--prefix", str(ROOT / "frontend"), "run", "build"], check=True)
os.chdir(ROOT)
os.execv(str(PYTHON), [str(PYTHON), "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"])
