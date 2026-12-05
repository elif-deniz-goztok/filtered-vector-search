"""data/arxiv_<n>.parquet icindeki metinler icin GPU'da embedding uretir.

Kullanim:  python scripts/embed.py                 (varsayilan: data/arxiv_1000000.parquet)
           python scripts/embed.py --n 10000       (hizli deneme)

Cikti:
  data/emb_<n>.npy        float32, (n, 384), L2-normalize (cosine = inner product)
  data/emb_<n>.json       model, boyut, sure, GPU bilgisi (rapordaki setup icin)

Model: sentence-transformers/all-MiniLM-L6-v2 (384 boyut, max 256 token).
Embedding'ler normalize edildigi icin L2 distance ile cosine ayni siralamayi verir.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK = 50_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--model", default=MODEL)
    args = ap.parse_args()

    import torch
    from sentence_transformers import SentenceTransformer

    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA bulunamadi. CUDA'li PyTorch kurulu mu? README'deki kurulum adimina bakin."
        )
    gpu = torch.cuda.get_device_name(0)

    src = ROOT / "data" / f"arxiv_{args.n}.parquet"
    texts = pq.read_table(src, columns=["text"]).column("text").to_pylist()
    n = len(texts)

    model = SentenceTransformer(args.model, device="cuda")
    model.half()
    model.max_seq_length = 256
    dim = (getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension)()

    dst = ROOT / "data" / f"emb_{n}.npy"
    out = np.lib.format.open_memmap(dst, mode="w+", dtype=np.float32, shape=(n, dim))

    print(f"{n:,} metin, model {args.model} ({dim} boyut), GPU: {gpu}")
    t0 = time.time()
    for s in range(0, n, CHUNK):
        e = model.encode(
            texts[s : s + CHUNK],
            batch_size=args.batch,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        e = e.astype(np.float32)
        # fp16'da yapilan normalizasyon normlari ~5e-4 saptirir; float32'de tekrarla
        e /= np.linalg.norm(e, axis=1, keepdims=True)
        out[s : s + len(e)] = e
        done = s + len(e)
        el = time.time() - t0
        print(f"  {done:>9,}/{n:,}  {done/el:,.0f} metin/sn  kalan ~{(n-done)/(done/el)/60:.1f} dk")
    out.flush()
    elapsed = time.time() - t0

    norms = np.linalg.norm(out[: min(n, 10_000)], axis=1)
    meta = {
        "model": args.model,
        "dim": dim,
        "n": n,
        "max_seq_length": 256,
        "precision": "fp16 inference, float32 storage",
        "normalized": True,
        "seconds": round(elapsed, 1),
        "gpu": gpu,
        "torch": torch.__version__,
        "norm_check_min_max": [float(norms.min()), float(norms.max())],
    }
    (ROOT / "data" / f"emb_{n}.json").write_text(json.dumps(meta, indent=2))
    print(f"\nBitti: {dst}  ({elapsed/60:.1f} dk)")


if __name__ == "__main__":
    main()
