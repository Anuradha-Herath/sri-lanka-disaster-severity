"""Download and parse the official UNDRR/DMC Sri Lanka DesInventar dataset from HDX."""

from pathlib import Path
import pandas as pd
import requests

URL = (
    "https://data.humdata.org/dataset/08c9ca36-8b95-4361-abf1-ce21bfc49184/"
    "resource/4cb4bd14-e5ba-4443-af23-948bfb05f479/download/di_report-srilanka.xls"
)
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
XLS_PATH = RAW_DIR / "di_report-srilanka.xls"
OUT_CSV = RAW_DIR / "desinventar_lka_raw.csv"


def download_xls() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if XLS_PATH.exists() and XLS_PATH.stat().st_size > 5_000_000:
        print(f"Using cached file: {XLS_PATH} ({XLS_PATH.stat().st_size:,} bytes)")
        return
    print(f"Downloading {URL} ...")
    headers = {"User-Agent": "Mozilla/5.0"}
    with requests.get(URL, headers=headers, stream=True, timeout=(30, 120)) as resp:
        resp.raise_for_status()
        with open(XLS_PATH, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1 << 16):
                if chunk:
                    f.write(chunk)
    print(f"Saved {XLS_PATH} ({XLS_PATH.stat().st_size:,} bytes)")


def parse_xls() -> pd.DataFrame:
    with open(XLS_PATH, "rb") as f:
        magic = f.read(16)
    print("File header bytes:", magic[:8])

    if magic.startswith(b"\xd0\xcf\x11\xe0"):
        xl = pd.ExcelFile(XLS_PATH, engine="xlrd")
        print("Excel (xlrd) sheets:", xl.sheet_names)
        df = max((xl.parse(s) for s in xl.sheet_names), key=len)
    elif magic.startswith(b"PK"):
        xl = pd.ExcelFile(XLS_PATH, engine="openpyxl")
        print("Excel (openpyxl) sheets:", xl.sheet_names)
        df = max((xl.parse(s) for s in xl.sheet_names), key=len)
    elif b"\t" in magic:
        try:
            df = pd.read_csv(XLS_PATH, sep="\t", encoding="utf-8", low_memory=False)
        except UnicodeDecodeError:
            df = pd.read_csv(XLS_PATH, sep="\t", encoding="latin1", low_memory=False)
    else:
        # Fallback for HTML/XML-formatted .xls exports
        tables = pd.read_html(XLS_PATH)
        print(f"HTML tables found: {len(tables)}")
        df = max(tables, key=len)

    assert len(df) > 1000, f"Expected >1000 records, got {len(df)}"
    return df


def print_summary(df: pd.DataFrame) -> None:
    print("\n=== DATASET SUMMARY ===")
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print("Columns:", list(df.columns))

    # Detect date / year column
    date_col = next((c for c in df.columns if "date" in str(c).lower() or "year" in str(c).lower()), None)
    if date_col:
        dt = pd.to_datetime(df[date_col], errors="coerce")
        years = dt.dt.year if dt.notna().sum() > 100 else pd.to_numeric(df[date_col], errors="coerce")
        print(f"Date/Year col '{date_col}': min={int(years.min())}, max={int(years.max())}")
        print(f"Rows >= 2000: {(years >= 2000).sum():,} | Rows >= 2005: {(years >= 2005).sum():,}")

    event_col = next((c for c in df.columns if "event" in str(c).lower()), None)
    if event_col:
        print(f"\nTop 15 {event_col}:")
        print(df[event_col].value_counts().head(15).to_string())

    for geo_kw in ("province", "district", "division", "location", "geography"):
        geo_col = next((c for c in df.columns if geo_kw in str(c).lower()), None)
        if geo_col:
            print(f"\nTop 15 {geo_col} (nunique={df[geo_col].nunique()}):")
            print(df[geo_col].value_counts().head(15).to_string())

    impact_kws = ("death", "injur", "miss", "house", "affect", "evacuat", "relocat", "loss", "crop", "cattle", "road")
    impact_cols = [c for c in df.columns if any(k in str(c).lower() for k in impact_kws)]
    if impact_cols:
        print("\nImpact columns (non-zero counts & percentiles of non-zero values):")
        for col in impact_cols:
            s = pd.to_numeric(df[col], errors="coerce").fillna(0)
            nz = s[s > 0]
            if len(nz) > 0:
                q = nz.quantile([0.5, 0.75, 0.9, 0.95]).to_dict()
                print(
                    f"  {str(col):24s}: nz={len(nz):6,} | "
                    f"p50={q[0.5]:.1f}, p75={q[0.75]:.1f}, p90={q[0.9]:.1f}, p95={q[0.95]:.1f}, max={nz.max():.1f}"
                )
            else:
                print(f"  {str(col):24s}: nz=0")


def main() -> None:
    download_xls()
    df = parse_xls()
    df.to_csv(OUT_CSV, index=False, encoding="utf-8")
    print(f"\nSaved raw CSV: {OUT_CSV} ({OUT_CSV.stat().st_size:,} bytes)")
    print_summary(df)


if __name__ == "__main__":
    main()
