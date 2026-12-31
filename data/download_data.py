"""Download the labels and the 256 px images from the ISIC Archive (no account needed).

python data/download_data.py            labels and images
python data/download_data.py --labels   labels only
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import COLLECTIONS, IMAGE_DIR, LABEL_CSV

API = "https://api.isic-archive.com/api/v2/images/search/"
COLUMNS = ["image_id", "source", "licence", "attribution", "image_type", "patient_id", "lesion_id",
           "diagnosis_1", "diagnosis_2", "diagnosis_3", "diagnosis_4", "diagnosis_confirm_type",
           "age_approx", "sex", "anatom_site_1", "pixels_x", "pixels_y", "url"]


# One session keeps its connections open, which is much faster than reconnecting per image.
WORKERS = 16
session = requests.Session()
session.mount("https://", HTTPAdapter(pool_maxsize=WORKERS,
                                      max_retries=Retry(total=5, backoff_factor=1,
                                                        status_forcelist=[429, 500, 502, 503])))


def open_url(url, **options):
    reply = session.get(url, timeout=60, **options)
    reply.raise_for_status()
    return reply


def read_labels(source):
    """Read one collection page by page."""
    url = f"{API}?collections={COLLECTIONS[source]}&limit=100"
    rows = []
    while url:
        page = open_url(url).json()
        for record in page["results"]:
            rows.append({"image_id": record["isic_id"], "source": source,
                         "licence": record["copyright_license"], "attribution": record["attribution"],
                         **record["metadata"].get("acquisition", {}), **record["metadata"].get("clinical", {}),
                         "url": record["files"]["thumbnail_256"]["url"].split("?")[0]})
        url = page.get("next")
    print(source, len(rows), "records")
    return pd.DataFrame(rows).reindex(columns=COLUMNS)


def save_image(row):
    path = IMAGE_DIR / f"{row.image_id}.jpg"
    if not path.exists():
        # Rename only when complete, so a stopped download never leaves half a photo.
        unfinished = path.with_suffix(".part")
        unfinished.write_bytes(open_url(row.url).content)
        unfinished.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", action="store_true", help="stop after the labels")
    settings = parser.parse_args()
    if not LABEL_CSV.exists():
        pd.concat([read_labels(source) for source in COLLECTIONS]).to_csv(LABEL_CSV, index=False)
    if settings.labels:
        return

    from src.data import make_split
    table = make_split(pd.read_csv(LABEL_CSV, low_memory=False))
    needed = table[table["split"] != "unused"]
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(WORKERS) as pool:
        for done, _ in enumerate(pool.map(save_image, needed.itertuples()), start=1):
            if done % 2000 == 0:
                print(done, "of", len(needed), "images")
    print("Finished:", len(needed), "images")


if __name__ == "__main__":
    main()
