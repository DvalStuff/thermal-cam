import os
import shutil
import urllib.request

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "thermal_cam")


def download_file(url: str, dest_path: str, timeout: float = 10) -> None:
    """Download to a temp file, then atomically move into place."""
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    tmp_path = dest_path + ".part"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp, open(tmp_path, "wb") as out:
            shutil.copyfileobj(resp, out)
        os.replace(tmp_path, dest_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
