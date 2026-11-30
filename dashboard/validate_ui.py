"""Preparation-only browser validation entry point."""
import runpy
import sys
from pathlib import Path

if '--launch' in sys.argv:
    raise SystemExit('Training launch is disabled in UI validation.')
runpy.run_path(str(Path(__file__).with_name('validate_controls.py')), run_name='__main__')
