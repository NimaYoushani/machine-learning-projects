"""Download MovieLens 100K from GroupLens into data/ (the dataset is not redistributed here)."""
import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
DATA = Path(__file__).resolve().parents[1] / "data"

if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    with urllib.request.urlopen(URL, timeout=60) as response:
        zipfile.ZipFile(io.BytesIO(response.read())).extractall(DATA)
    print("Saved to", DATA / "ml-100k")
