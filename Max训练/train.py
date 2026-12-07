"""Portable command entry point; Python environment activation is optional."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'code'))
from pose69train.cli import main
if __name__=='__main__':raise SystemExit(main())
