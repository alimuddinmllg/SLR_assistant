import subprocess
import sys
from pathlib import Path


def test_demo_script_runs(tmp_path):
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, str(root / "examples" / "demo.py"), str(tmp_path)], capture_output=True, text=True,
                       timeout=180)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "export" / "report.html").exists()
    assert "G1: strength" in r.stdout and "rejected': 0" in r.stdout
