-- Selectivity tabanli access path chooser (CMP461 P8).
--
-- filtered_knn(pred, q, k, sel_threshold):
--   1. PostgreSQL'in kendi selectivity tahminini alir (EXPLAIN, istatistiklerden).
--   2. Tahmini selectivity < sel_threshold ise  -> exact: B-tree/bitmap ile filtrele,
--      mesafeleri hesapla, sirala. Kesin sonuc.
--   3. Degilse -> HNSW + iterative scan. k'dan az sonuc donerse (negatif
--      correlation belirtisi) -> exact'e geri doner (fallback).
-- Yeni bir index gerektirmez; papers tablosunda HNSW ve B-tree index'leri yeterli.
--
-- pred: guvenilir bir WHERE ifadesi (workload generator uretir). Uygulamada
-- dogrudan kullanici girdisi verilmemeli.

CREATE OR REPLACE FUNCTION filtered_knn(
    pred text,
    q vector,
    k integer DEFAULT 10,
    sel_threshold double precision DEFAULT 0.01)
RETURNS TABLE (id integer, dist double precision, path text)
LANGUAGE plpgsql AS $$
DECLARE
    plan      json;
    est_rows  double precision;
    total     double precision;
    ids       integer[];
    dists     double precision[];
BEGIN
    -- 1) Planner'in selectivity tahmini
    EXECUTE format('EXPLAIN (FORMAT JSON) SELECT 1 FROM papers WHERE %s', pred) INTO plan;
    est_rows := (plan -> 0 -> 'Plan' ->> 'Plan Rows')::double precision;
    SELECT greatest(reltuples, 1) INTO total FROM pg_class WHERE oid = 'papers'::regclass;

    -- 2) Yuksek selectivity: HNSW + iterative scan
    IF est_rows / total >= sel_threshold THEN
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
        -- k'dan az sonuc: index filtreyle uyusmuyor -> exact'e dus.
        -- HNSW icin kapatilan planner ayarlari once geri acilir; yoksa exact kotu
        -- bir planla (sort ve bitmap scan kapali) calisir.
        PERFORM set_config('enable_seqscan', 'on', true);
        PERFORM set_config('enable_bitmapscan', 'on', true);
        PERFORM set_config('enable_sort', 'on', true);
        RETURN QUERY EXECUTE format(
            'SELECT p.id, (p.embedding <=> $1)::double precision, ''fallback_exact''::text
             FROM papers p WHERE %s ORDER BY (p.embedding <=> $1) + 0 LIMIT $2', pred)
            USING q, k;
        RETURN;
    END IF;

    -- 3) Dusuk selectivity: exact. "+ 0" ifadesi HNSW'nin kullanilmasini engeller.
    PERFORM set_config('enable_seqscan', 'on', true);
    PERFORM set_config('enable_bitmapscan', 'on', true);
    PERFORM set_config('enable_sort', 'on', true);
    RETURN QUERY EXECUTE format(
        'SELECT p.id, (p.embedding <=> $1)::double precision, ''exact''::text
         FROM papers p WHERE %s ORDER BY (p.embedding <=> $1) + 0 LIMIT $2', pred)
        USING q, k;
END;
$$;
