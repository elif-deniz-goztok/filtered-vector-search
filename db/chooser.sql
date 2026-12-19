-- Selectivity + correlation probe tabanli access path chooser (CMP461 P8).
--
-- filtered_knn(pred, q, k, sel_threshold, probe, probe_size, reuse):
--   1. PostgreSQL'in kendi selectivity tahminini alir (EXPLAIN, istatistiklerden).
--   2. probe = true ise: sorgunun FILTRESIZ en yakin probe_size komsusunu HNSW ile
--      alir ve kacinin filtreyi gectigini sayar (hits). Bu, filtre-vektor
--      correlation'inin calisma anindaki tahminidir:
--        hits = 0   -> komsulukta filtreyi gecen yok (negatif correlation):
--                      HNSW hic denenmez, dogrudan exact.
--        hits >= 2  -> komsulukta filtreyi gecen var: selectivity dusuk olsa
--                      bile HNSW + iterative scan.
--        hits = 1   -> karar selectivity tahminine kalir.
--      probe = false ise karar sadece selectivity tahminine gore verilir
--      (tahmin >= sel_threshold -> HNSW, degilse exact). Ablation icin.
--      reuse = true ise (v3) ve hits >= k: probe'un dondurdugu filtreyi gecen
--      satirlar zaten filtreli top-k'nin kendisidir (filtreli k. komsu filtresiz
--      ilk probe_size icindedir). Bunlar dogrudan dondurulur: ek sorgu yok
--      (path = 'probe_reuse'). Oracle'in HNSW post-filter sectigi bolgenin karsiligi.
--   3. HNSW yolu k'dan az sonuc dondururse exact'e geri doner (fallback).
-- Yeni bir index gerektirmez; papers tablosundaki HNSW ve B-tree index'leri yeterli.
--
-- pred: guvenilir bir WHERE ifadesi (workload generator uretir). Uygulamada
-- dogrudan kullanici girdisi verilmemeli.
--
-- Not: set_config(..., true) transaction sonuna kadar gecerlidir; bu yuzden her
-- yol ihtiyac duydugu planner ayarlarini kendisi acik/kapali yapar.

CREATE OR REPLACE FUNCTION filtered_knn(
    pred text,
    q vector,
    k integer DEFAULT 10,
    sel_threshold double precision DEFAULT 0.01,
    probe boolean DEFAULT true,
    probe_size integer DEFAULT 100,
    reuse boolean DEFAULT false)
RETURNS TABLE (id integer, dist double precision, path text)
LANGUAGE plpgsql AS $$
DECLARE
    plan       json;
    est_rows   double precision;
    total      double precision;
    est_sel    double precision;
    hits       integer;
    use_index  boolean;
    ids        integer[];
    dists      double precision[];
    p_ids      integer[];
    p_dists    double precision[];
    orig_ef    text;
BEGIN
    -- 1) Planner'in selectivity tahmini
    EXECUTE format('EXPLAIN (FORMAT JSON) SELECT 1 FROM papers WHERE %s', pred) INTO plan;
    est_rows := (plan -> 0 -> 'Plan' ->> 'Plan Rows')::double precision;
    SELECT greatest(reltuples, 1) INTO total FROM pg_class WHERE oid = 'papers'::regclass;
    est_sel := est_rows / total;

    -- 2) Karar
    IF probe THEN
        -- Filtresiz en yakin probe_size komsu (HNSW, iterative scan kapali)
        PERFORM set_config('enable_seqscan', 'off', true);
        PERFORM set_config('enable_bitmapscan', 'off', true);
        PERFORM set_config('enable_sort', 'off', true);
        PERFORM set_config('hnsw.iterative_scan', 'off', true);
        orig_ef := current_setting('hnsw.ef_search');
        PERFORM set_config('hnsw.ef_search', greatest(probe_size, 40)::text, true);
        EXECUTE format(
            'SELECT array_agg(s.id ORDER BY s._d), array_agg(s._d ORDER BY s._d)
             FROM (SELECT p.*, (p.embedding <=> $1)::double precision AS _d FROM papers p
                   ORDER BY p.embedding <=> $1 LIMIT $2) s WHERE %s', pred)
            INTO p_ids, p_dists USING q, probe_size;
        PERFORM set_config('hnsw.ef_search', orig_ef, true);
        hits := coalesce(cardinality(p_ids), 0);
        IF reuse AND hits >= k THEN
            RETURN QUERY SELECT u.i, u.d, 'probe_reuse'::text
                         FROM unnest(p_ids[1:k], p_dists[1:k]) AS u(i, d);
            RETURN;
        END IF;
        use_index := hits >= 2 OR (hits >= 1 AND est_sel >= sel_threshold);
    ELSE
        use_index := est_sel >= sel_threshold;
    END IF;

    -- 3a) HNSW + iterative scan
    IF use_index THEN
        PERFORM set_config('enable_seqscan', 'off', true);
        PERFORM set_config('enable_bitmapscan', 'off', true);
        PERFORM set_config('enable_sort', 'off', true);
        PERFORM set_config('hnsw.iterative_scan', 'strict_order', true);
        EXECUTE format(
            'SELECT array_agg(s.id ORDER BY s.d), array_agg(s.d ORDER BY s.d) FROM (
               SELECT p.id, (p.embedding <=> $1)::double precision AS d
               FROM papers p WHERE %s ORDER BY p.embedding <=> $1 LIMIT $2) s', pred)
            INTO ids, dists USING q, k;
        IF coalesce(cardinality(ids), 0) >= k THEN
            RETURN QUERY SELECT u.i, u.d, 'hnsw_iter'::text
                         FROM unnest(ids, dists) AS u(i, d);
            RETURN;
        END IF;
    END IF;

    -- 3b) Exact (dogrudan ya da fallback). Planner ayarlari geri acilir;
    -- "+ 0" ifadesi HNSW'nin kullanilmasini engeller, filtre B-tree ile uygulanir.
    PERFORM set_config('enable_seqscan', 'on', true);
    PERFORM set_config('enable_bitmapscan', 'on', true);
    PERFORM set_config('enable_sort', 'on', true);
    RETURN QUERY EXECUTE format(
        'SELECT p.id, (p.embedding <=> $1)::double precision, %L::text
         FROM papers p WHERE %s ORDER BY (p.embedding <=> $1) + 0 LIMIT $2',
        CASE WHEN use_index THEN 'fallback_exact' ELSE 'exact' END, pred)
        USING q, k;
END;
$$;
