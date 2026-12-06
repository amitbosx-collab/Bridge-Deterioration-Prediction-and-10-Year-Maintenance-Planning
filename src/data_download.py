"""Download and inspect historical Georgia NBI records (1992-2022) from the official FHWA archive.

Uses HTTP Range chunked downloads with automatic retry & Content-Length verification so slow
or reset connections resume cleanly without data loss.

Official source:
    https://www.fhwa.dot.gov/bridge/nbi/ascii.cfm
All raw files are saved unmodified in data/raw/fhwa_ga/ and documentation in data/raw/docs/.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import urllib.parse

import pandas as pd
import requests
from bs4 import BeautifulSoup

from src.config import RAW_DATA_DIR

FHWA_BASE = "https://www.fhwa.dot.gov/bridge/nbi/"
CODING_GUIDE_URL = "https://www.fhwa.dot.gov/bridge/mtguide.pdf"
FORMAT_GUIDE_URL = "https://www.fhwa.dot.gov/bridge/nbi/format.cfm"
HEADERS = {"User-Agent": "Academic-Bridge-Deterioration-Study/1.0"}


def download_simple_file(session: requests.Session, url: str, dest: Path, timeout: int = 120) -> bool:
    """Download a small reference file if not already cached locally."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return True
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(4):
        try:
            with session.get(url, headers=HEADERS, timeout=timeout, stream=True) as resp:
                if resp.status_code != 200:
                    continue
                with open(tmp_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if chunk:
                            f.write(chunk)
            if tmp_path.stat().st_size > 0:
                tmp_path.replace(dest)
                return True
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    if tmp_path.exists():
        tmp_path.unlink(missing_ok=True)
    return False


def resolve_georgia_delimited_url(session: requests.Session, year: int) -> Tuple[Optional[str], Optional[int]]:
    """Find the official comma-delimited Georgia NBI file URL and expected byte size via Range GET."""
    yy = f"{year % 100:02d}"
    candidates = [
        f"{FHWA_BASE}{year}/delimited/GA{yy}.txt",
        f"{FHWA_BASE}{year}/delimited/GA{yy}.csv",
    ]
    for url in candidates:
        for attempt in range(8):
            try:
                r = session.get(url, headers={**HEADERS, "Range": "bytes=0-200"}, timeout=25)
                if r.status_code in (200, 206):
                    cr = r.headers.get("Content-Range", "")
                    m = re.search(r"/(\d+)$", cr)
                    if m:
                        return url, int(m.group(1))
                    clen = r.headers.get("Content-Length")
                    return url, int(clen) if (r.status_code == 200 and clen and clen.isdigit()) else None
                if r.status_code == 404:
                    break
            except requests.RequestException:
                time.sleep(1.5 * (attempt + 1))

    # Fallback: parse ascii{year}.cfm and disclaim.cfm
    index_url = f"{FHWA_BASE}ascii{year}.cfm"
    try:
        r = session.get(index_url, headers=HEADERS, timeout=30)
        if r.status_code != 200:
            return None, None
        soup = BeautifulSoup(r.text, "html.parser")
        for a in soup.find_all("a"):
            href = a.get("href", "")
            if "delimited" in href.lower() and f"ga{yy}" in href.lower():
                disclaim_url = urllib.parse.urljoin(FHWA_BASE, href)
                r2 = session.get(disclaim_url, headers=HEADERS, timeout=30)
                soup2 = BeautifulSoup(r2.text, "html.parser")
                for a2 in soup2.find_all("a"):
                    h2 = a2.get("href", "")
                    if f"ga{yy}" in h2.lower() and (h2.lower().endswith(".txt") or h2.lower().endswith(".csv")):
                        resolved = urllib.parse.urljoin(FHWA_BASE, h2)
                        rh = session.get(resolved, headers={**HEADERS, "Range": "bytes=0-200"}, timeout=25)
                        cr = rh.headers.get("Content-Range", "")
                        m = re.search(r"/(\d+)$", cr)
                        return resolved, int(m.group(1)) if m else None
    except requests.RequestException:
        return None, None
    return None, None


def download_resumable_file(url: str, dest: Path, expected_size: Optional[int], chunk_bytes: int = 262144) -> bool:
    """Download a file via HTTP Range requests with automatic resume & size verification."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        if expected_size is None or dest.stat().st_size == expected_size:
            return True

    part_path = dest.with_suffix(dest.suffix + ".part")
    if expected_size is None:
        with requests.Session() as s:
            return download_simple_file(s, url, dest, timeout=240)

    downloaded = part_path.stat().st_size if part_path.exists() else 0
    if downloaded > expected_size:
        part_path.unlink(missing_ok=True)
        downloaded = 0

    retries = 0
    while downloaded < expected_size:
        end_byte = min(downloaded + chunk_bytes - 1, expected_size - 1)
        headers = {**HEADERS, "Range": f"bytes={downloaded}-{end_byte}"}
        try:
            with requests.Session() as session:
                resp = session.get(url, headers=headers, timeout=30)
            if resp.status_code in (200, 206) and len(resp.content) > 0:
                data = resp.content
                if resp.status_code == 200 and downloaded > 0:
                    mode = "wb"
                    downloaded = 0
                else:
                    mode = "ab"
                with open(part_path, mode) as f:
                    f.write(data)
                downloaded = part_path.stat().st_size
                retries = 0
            else:
                retries += 1
        except requests.RequestException:
            retries += 1

        if retries >= 25:
            return False
        if retries > 0:
            time.sleep(min(1.5 * retries, 12.0))

    if part_path.exists() and part_path.stat().st_size == expected_size:
        part_path.replace(dest)
        return True
    return False


def _download_year_worker(year: int, ga_dir: Path) -> Tuple[int, Optional[Path], str]:
    """Worker to download a single year's Georgia delimited file."""
    yy = f"{year % 100:02d}"
    local_txt = ga_dir / f"GA{yy}_{year}.txt"
    if local_txt.exists() and local_txt.stat().st_size > 4_000_000:
        return year, local_txt, f"cached ({local_txt.stat().st_size / 1024:.1f} KB)"

    with requests.Session() as session:
        url, expected_size = resolve_georgia_delimited_url(session, year)
    if url is None:
        return year, None, "URL not resolved"

    ok = download_resumable_file(url, local_txt, expected_size, chunk_bytes=262144)
    if ok:
        return year, local_txt, f"downloaded ({local_txt.stat().st_size / 1024:.1f} KB) from {url}"
    return year, None, f"download failed from {url}"


def download_all_georgia_nbi(start_year: int = 1992, end_year: int = 2022, max_workers: int = 2) -> Dict[int, Path]:
    """Download all available annual Georgia delimited NBI files and FHWA coding guide."""
    ga_dir = RAW_DATA_DIR / "fhwa_ga"
    docs_dir = RAW_DATA_DIR / "docs"
    ga_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)

    print("Checking FHWA Recording & Coding Guide and Format Reference...", flush=True)
    with requests.Session() as session:
        download_simple_file(session, CODING_GUIDE_URL, docs_dir / "mtguide.pdf")
        download_simple_file(session, FORMAT_GUIDE_URL, docs_dir / "format.html")

    downloaded: Dict[int, Path] = {}
    years = list(range(start_year, end_year + 1))
    print(f"Downloading Georgia NBI files for {start_year}-{end_year} (workers={max_workers})...", flush=True)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_download_year_worker, yr, ga_dir): yr for yr in years}
        for fut in as_completed(futures):
            yr, path, msg = fut.result()
            if path is not None:
                downloaded[yr] = path
                print(f"  [OK] {yr}: {msg}", flush=True)
            else:
                print(f"  [WARN] {yr}: {msg}", flush=True)

    return dict(sorted(downloaded.items()))


def inspect_raw_files(files_by_year: Optional[Dict[int, Path]] = None) -> pd.DataFrame:
    """Inspect all downloaded annual Georgia NBI files without altering them."""
    ga_dir = RAW_DATA_DIR / "fhwa_ga"
    if files_by_year is None:
        files_by_year = {}
        for p in sorted(ga_dir.glob("GA*_*.txt")):
            m = re.search(r"_(\d{4})\.txt$", p.name)
            if m:
                files_by_year[int(m.group(1))] = p

    records: List[Dict] = []
    column_sets: Dict[str, int] = {}
    for year, path in sorted(files_by_year.items()):
        try:
            df_head = pd.read_csv(path, nrows=5, low_memory=False, encoding="latin-1")
            cols = [c.strip() for c in df_head.columns]
            with open(path, "rb") as f:
                n_lines = sum(1 for _ in f) - 1
            for c in cols:
                column_sets[c] = column_sets.get(c, 0) + 1
            records.append(
                {
                    "year": year,
                    "filename": path.name,
                    "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
                    "num_records": n_lines,
                    "num_columns": len(cols),
                    "sample_columns": cols[:10],
                }
            )
        except Exception as exc:
            records.append({"year": year, "filename": path.name, "error": str(exc)})

    inv_df = pd.DataFrame(records)
    summary = {
        "years_downloaded": sorted(files_by_year.keys()),
        "total_years": len(files_by_year),
        "total_records_across_years": int(inv_df["num_records"].sum()) if "num_records" in inv_df else 0,
        "common_columns_frequency": dict(sorted(column_sets.items(), key=lambda x: (-x[1], x[0]))),
        "per_year": records,
    }
    inv_path = RAW_DATA_DIR / "dataset_inventory.json"
    inv_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    inv_df.to_csv(RAW_DATA_DIR / "dataset_inventory.csv", index=False)
    return inv_df


if __name__ == "__main__":
    downloaded = download_all_georgia_nbi(1992, 2022, max_workers=3)
    inv_df = inspect_raw_files(downloaded)
    print("\nInventory summary:", flush=True)
    print(inv_df[["year", "filename", "size_mb", "num_records", "num_columns"]].to_string(index=False), flush=True)
    print(f"\nTotal records across {len(inv_df)} years: {inv_df['num_records'].sum():,}", flush=True)
