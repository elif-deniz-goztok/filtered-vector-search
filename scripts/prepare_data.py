"""arXiv metadata'sini indirir, 1M kayitlik ornek ve filtre attribute'larini uretir.

Kullanim:  python scripts/prepare_data.py            (varsayilan: 1M kayit, seed 42)
           python scripts/prepare_data.py --n 10000  (hizli deneme)

Cikti: data/arxiv_<n>.parquet
  id        int     0..n-1 (veritabanindaki primary key)
  arxiv_id  str
  category  str     birincil arXiv kategorisi (ornek: cs.LG)  -> high correlation filtre
  year      int     ilk versiyonun yili                         -> numeric, orta correlation
  rand_cat  int     0..99, embedding'den bagimsiz rastgele      -> low correlation (categorical)
  rand_num  float   0..1000, embedding'den bagimsiz rastgele    -> low correlation (numeric)
  text      str     baslik + ". " + abstract (embedding girdisi)

Kaynak: huggingface.co/datasets/librarian-bots/arxiv-metadata-snapshot (CC0)
Ham dosyalar (~2.1 GB) data/raw altina iner; tekrar calistirilirsa yeniden indirilmez.
"""
import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REPO = "librarian-bots/arxiv-metadata-snapshot"
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
WS_RE = re.compile(r"\s+")


def first_year(versions):
    if versions is None or len(versions) == 0:
        return None
    m = YEAR_RE.search(str(versions[0].get("created", "")))
    return int(m.group(0)) if m else None


def clean(s):
    return WS_RE.sub(" ", s).strip() if isinstance(s, str) else None


def download():
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=REPO,
        repo_type="dataset",
        allow_patterns=["data/*.parquet"],
        local_dir=RAW,
    )
    files = sorted((RAW / "data").glob("*.parquet"))
    if not files:
        raise SystemExit(f"Parquet dosyasi bulunamadi: {RAW / 'data'}")
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    print("1/3 Indiriliyor (ilk seferde birkac dakika surer)...")
    files = download()
    total = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    # Biraz fazla al: bos abstract'lar atilinca yine n'e yetsin
    frac = min(1.0, args.n / total * 1.05)
    print(f"    {len(files)} dosya, {total:,} makale. Ornekleme orani: {frac:.3f}")

    print("2/3 Ornekleniyor ve temizleniyor...")
    parts = []
    for f in files:
        t = pq.read_table(f, columns=["id", "title", "abstract", "categories", "versions"])
        t = t.filter(pa.array(rng.random(t.num_rows) < frac))
        df = t.to_pandas()
        df["year"] = df["versions"].map(first_year)
        df = df.drop(columns="versions")
        parts.append(df)
        del t
    df = pd.concat(parts, ignore_index=True)
    del parts

    df["title"] = df["title"].map(clean)
    df["abstract"] = df["abstract"].map(clean)
    df = df.dropna(subset=["title", "abstract", "categories", "year"])
    df = df[df["abstract"].str.len() > 0]
    if len(df) < args.n:
        raise SystemExit(f"Yeterli kayit yok: {len(df)} < {args.n}")
    df = df.sample(n=args.n, random_state=args.seed).reset_index(drop=True)

    out = pd.DataFrame(
        {
            "id": np.arange(args.n, dtype=np.int32),
            "arxiv_id": df["id"].astype(str),
            "category": df["categories"].str.split().str[0],
            "year": df["year"].astype(np.int16),
            "rand_cat": rng.integers(0, 100, size=args.n, dtype=np.int16),
            "rand_num": np.round(rng.uniform(0, 1000, size=args.n), 2).astype(np.float32),
            "text": df["title"] + ". " + df["abstract"],
        }
    )

    print("3/3 Yaziliyor...")
    dst = ROOT / "data" / f"arxiv_{args.n}.parquet"
    out.to_parquet(dst, index=False)

    shares = out["category"].value_counts(normalize=True)
    print(f"\nKayit: {len(out):,}   Dosya: {dst}")
    print(f"Kategori sayisi: {shares.size}   "
          f"en buyuk: {shares.index[0]} (%{shares.iloc[0]*100:.1f})   "
          f"en kucuk: %{shares.iloc[-1]*100:.4f}")
    print(f"Yil araligi: {out['year'].min()}-{out['year'].max()}")
    print(f"Ortalama metin uzunlugu: {out['text'].str.len().mean():.0f} karakter")
    print(f"Sure: {time.time() - t0:.0f} sn")


if __name__ == "__main__":
    main()
