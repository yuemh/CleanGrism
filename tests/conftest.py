"""Test setup: the synthetic field's generator lives next to the tests."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
