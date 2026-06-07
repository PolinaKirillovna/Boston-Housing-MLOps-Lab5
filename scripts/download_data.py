"""Download the OpenFoodFacts CSV export to data/openfoodfacts.csv.

Streams and gunzips on the fly, so the multi-GB archive is never stored
compressed-and-uncompressed at once. By default the full dataset is fetched;
set OFF_MAX_ROWS to cap the number of product rows for a quick run.
"""

import gzip
import os
from pathlib import Path
from urllib.request import Request, urlopen

URL = "https://static.openfoodfacts.org/data/en.openfoodfacts.org.products.csv.gz"
OUTPUT = Path(__file__).resolve().parent.parent / "data" / "openfoodfacts.csv"


def main() -> None:
    max_rows = int(os.getenv("OFF_MAX_ROWS", "0"))  # 0 = no cap (full dataset)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    request = Request(URL, headers={"User-Agent": "boston-mlops-lab5/1.0"})

    print(f"Downloading {URL}")
    if max_rows:
        print(f"OFF_MAX_ROWS={max_rows} (early stop)")

    written = 0
    with urlopen(request) as response, gzip.open(
        response, mode="rt", encoding="utf-8", errors="replace"
    ) as archive, OUTPUT.open("w", encoding="utf-8") as out:
        out.write(archive.readline())  # header
        for line in archive:
            out.write(line)
            written += 1
            if written % 100000 == 0:
                print(f"  {written} rows...")
            if max_rows and written >= max_rows:
                print(f"Reached OFF_MAX_ROWS={max_rows}, stopping early.")
                break

    print(f"Wrote {written} product rows to {OUTPUT}")


if __name__ == "__main__":
    main()
