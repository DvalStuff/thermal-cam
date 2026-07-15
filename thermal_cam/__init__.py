import os

os.environ.setdefault("QT_LOGGING_RULES", "*.warning=false;*.debug=false")
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

__version__ = "0.1.0"
