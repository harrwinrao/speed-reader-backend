import sys
import os

# Add parent directory (root) to sys.path so we can import modules from the root directory
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from main import app
