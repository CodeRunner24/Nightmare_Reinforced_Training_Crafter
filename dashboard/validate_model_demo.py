"""Compatibility entry point for the explicit real-agent controls check."""
import runpy
from pathlib import Path
runpy.run_path(str(Path(__file__).with_name('validate_agent_controls.py')), run_name='__main__')
