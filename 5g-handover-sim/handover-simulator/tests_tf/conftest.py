"""Setup for tests that need the real TensorFlow/Keras.

tests/conftest.py replaces tensorflow and keras with stand-ins, so these tests live in their own
folder. Run them on their own:  python -m pytest tests_tf
"""
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

SRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
