# conftest.py — pytest configuration
import sys
from pathlib import Path

# Ensure project root is always on the Python path when running pytest
sys.path.insert(0, str(Path(__file__).parent))
