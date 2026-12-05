"""Workload ve ground truth uretir: her sorgu vektoru icin farkli selectivity ve
correlation'da filtreler, ve her (sorgu, filtre) cifti icin kesin top-k cevap.

Kullanim:  python scripts/gen_workload.py                 (1M, 100 sorgu)
           python scripts/gen_workload.py --n 10000 --q 20 (hizli deneme)

Girdi:  data/arxiv_<n>.parquet, data/emb_<n>.npy, data/raw (prepare_data indirdi)
Cikti:  data/queries_<n>.npy       sorgu vektorleri (q, 384), normalize
        data/workload_<n>.parquet  her satir bir (sorgu, filtre) cifti:
          qid, corr, target_sel, kind, values, lo, hi, where_sql,
          actual_sel, lift, gt_ids (en yakin 100 id, siralı), gt_sims

Sorgular: 1M'lik orneğe GIRMEYEN arXiv makaleleri (held-out). Boylece sorgu
kendi kendisini en yakin komsu olarak bulmaz.

Correlation (sorguya gore tanimlanir):
  none  rand_num BETWEEN lo AND hi  -> embedding'den bagimsiz, rastgele kolon
  pos   category IN (sorguya EN benzer kategoriler) AND rand_num <= hi
  neg   category IN (sorguya EN AZ benzer kategoriler) AND rand_num <= hi
Kategoriler hedef selectivity'yi gecene kadar alinir, fazlasi rand_num ile kesilir;
rand_num kategoriden bagimsiz oldugu icin correlation korunur ve actual_sel hedefe
esit olur.

lift = (filtresiz en yakin 1000 komsudan filtreyi gecenlerin orani) / actual_sel
  ~1: correlation yok, >1: pozitif, <1: negatif. Raporda correlation'in olculmus
  kaniti olarak kullanilir (sorgular uzerinden ortalama alin).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from prepare_data import clean

ROOT = Path(__file__).resolve().parent.parent
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SELS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
GT_K = 100
LIFT_K = 1000  # lift'i filtresiz en yakin 1000 komsu uzerinden olc (100 kucuk s'de gurultulu)


def heldout_texts(dataset_ids, q, seed):
    """data/raw'dan ornekte olmayan q makale secer."""
    rng = np.random.default_rng(seed + 1)
    files = sorted((ROOT / "data" / "raw" / "data").glob("*.parquet"))
    f = files[rng.integers(len(files))]
    t = pq.read_table(f, columns=["id", "title", "abstract"]).to_pandas()
    t = t[~t["id"].astype(str).isin(dataset_ids)]
    t["title"] = t["title"].map(clean)
    t["abstract"] = t["abstract"].map(clean)
    t = t.dropna()
    t = t[t["abstract"].str.len() > 0].sample(n=q, random_state=seed)
    return (t["title"] + ". " + t["abstract"]).tolist(), t["id"].astype(str).tolist()


def embed(texts):
    import torch
    from sentence_transformers import SentenceTransformer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = SentenceTransformer(MODEL, device=dev)
    m.max_seq_length = 256
    return m.encode(texts, batch_size=64, normalize_embeddings=True,
                    convert_to_numpy=True).astype(np.float32)


def pick_categories(order, share, s):
    """Sirali listenin basindan, toplam payi >= s olana kadar kategori alir."""
    chosen, cum = [], 0.0
    for c in order:
        chosen.append(c)
        cum += share[c]
        if cum >= s:
            break
    return chosen


def sql_in(values):
    return "category IN (" + ", ".join("'" + v.replace("'", "''") + "'" for v in values) + ")"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--q", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    t0 = time.time()

    meta = pq.read_table(ROOT / "data" / f"arxiv_{args.n}.parquet",
                         columns=["arxiv_id", "category", "rand_num"]).to_pandas()
    print("1/4 Embedding'ler bellege aliniyor...")
    emb = np.load(ROOT / "data" / f"emb_{args.n}.npy")
    # embed.py normalizasyonu fp16'da yaptigi icin normlar 1'den ~5e-4 sapabiliyor.
    # pgvector'un cosine mesafesi normu yok saydigi icin burada float32'de yeniden
    # normalize ederiz: boylece ground truth siralamasi ve benzerlikleri pgvector'un
    # hesapladigi cosine ile birebir ayni olur.
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    n = len(emb)
    cat = meta["category"].to_numpy()
    rnum = meta["rand_num"].to_numpy()
    rnum_sorted = np.sort(rnum)

    print("2/4 Held-out sorgular seciliyor ve embed ediliyor...")
    texts, qids_arxiv = heldout_texts(set(meta["arxiv_id"]), args.q, args.seed)
    Q = embed(texts)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    np.save(ROOT / "data" / f"queries_{n}.npy", Q)

    print("3/4 Kategori merkezleri...")
    codes, uniq = pd.factorize(cat)
    share = pd.Series(np.bincount(codes) / n, index=uniq)
    cent = np.zeros((len(uniq), emb.shape[1]), dtype=np.float32)
    np.add.at(cent, codes, emb)
    cent /= np.linalg.norm(cent, axis=1, keepdims=True)

    print(f"4/4 Ground truth: {args.q} sorgu x {len(SELS)} selectivity x 3 correlation...")
    rows = []
    for qi, q in enumerate(Q):
        sims = emb @ q
        top_lift = np.argpartition(-sims, LIFT_K)[:LIFT_K]
        csim = cent @ q
        order_pos = list(uniq[np.argsort(-csim)])
        order_neg = order_pos[::-1]

        for s in SELS:
            for corr in ("none", "pos", "neg"):
                if s >= 1.0 and corr != "none":
                    continue  # %100'de filtre yok; tek satir yeter
                if corr == "none":
                    lo = 0.0
                    hi = float(rnum_sorted[min(n - 1, int(np.ceil(s * n)) - 1)])
                    mask = (rnum >= lo) & (rnum <= hi)
                    rec = dict(kind="range", values=None, lo=lo, hi=hi,
                               where_sql=f"rand_num BETWEEN {lo} AND {hi!r}")
                else:
                    # En benzer (pos) / en az benzer (neg) kategorileri hedefi
                    # gecene kadar al, fazlasini bagimsiz rand_num ile kes.
                    # rand_num kategoriden bagimsiz oldugu icin correlation korunur.
                    vals = pick_categories(order_pos if corr == "pos" else order_neg, share, s)
                    in_cat = np.isin(cat, vals)
                    r_in = np.sort(rnum[in_cat])
                    need = int(np.ceil(s * n))
                    hi = float(r_in[min(len(r_in), need) - 1])
                    mask = in_cat & (rnum <= hi)
                    rec = dict(kind="category", values=vals, lo=0.0, hi=hi,
                               where_sql=f"{sql_in(vals)} AND rand_num <= {hi!r}")
                actual = mask.sum() / n
                idx = np.flatnonzero(mask)
                k = min(GT_K, len(idx))
                part = idx[np.argpartition(-sims[idx], k - 1)[:k]] if k < len(idx) else idx
                gt = part[np.argsort(-sims[part])][:GT_K]
                lift = (mask[top_lift].mean() / actual) if actual > 0 else 0.0
                rows.append(dict(qid=qi, query_arxiv_id=qids_arxiv[qi], corr=corr,
                                 target_sel=s, actual_sel=float(actual), lift=float(lift),
                                 gt_ids=gt.astype(np.int32).tolist(),
                                 gt_sims=sims[gt].astype(np.float32).tolist(), **rec))
        if (qi + 1) % 10 == 0:
            print(f"    {qi+1}/{args.q}")

    wl = pd.DataFrame(rows)
    out = ROOT / "data" / f"workload_{n}.parquet"
    wl.to_parquet(out, index=False)

    summ = (wl.groupby(["corr", "target_sel"])
              .agg(actual_sel=("actual_sel", "median"), lift_mean=("lift", "mean"),
                   gt_size=("gt_ids", lambda x: int(np.median([len(v) for v in x]))))
              .round(4))
    print("\nOzet (actual_sel ve gt_size medyan, lift ortalama):")
    print(summ.to_string())
    print(f"\n{len(wl)} (sorgu, filtre) cifti -> {out}   Sure: {time.time()-t0:.0f} sn")


if __name__ == "__main__":
    main()
