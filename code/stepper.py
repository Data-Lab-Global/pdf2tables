"""Run the extraction in short steps (each well under 3 minutes).
  python3 stepper.py find  <pdf> <year>          -> tables.pkl
  python3 stepper.py parse <year> <part> <nparts> -> part_<k>.pkl
  python3 stepper.py merge <year>                 -> data_long.csv.gz, catalogue.csv, qc.csv.gz, wide.pkl.gz
"""
import sys, os, pickle, gzip, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pdf2tables as P
import pandas as pd
WORK = os.path.expanduser('~/work/out')
cmd = sys.argv[1]
t0 = time.time()
if cmd == 'cache':                      # cache <pdf> <year> <first> <last>
    pdf, yr, a, b = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    d = f'{WORK}/{yr}'; os.makedirs(d, exist_ok=True)
    n = P.cache_pages(pdf, f'{d}/cache_{a:04d}.pkl', a, b, P.CONFIG)
    print(yr, 'cached pages', a, b, n, f'{time.time()-t0:.0f}s')
elif cmd == 'find':                     # find <pdf|-> <year>   (uses caches if present)
    pdf, yr = sys.argv[2], sys.argv[3]
    d = f'{WORK}/{yr}'; os.makedirs(d, exist_ok=True)
    caches = sorted(f for f in os.listdir(d) if f.startswith('cache_'))
    if caches:
        recs = [r for f in caches for r in pickle.load(open(f'{d}/{f}', 'rb'))]
        ts = P.find_tables(recs, P.CONFIG)
    else:
        ts = P.find_tables(pdf, P.CONFIG)
    pickle.dump(ts, open(f'{d}/tables.pkl', 'wb'))
    print(yr, 'tables', len(ts), f'{time.time()-t0:.0f}s')
elif cmd == 'parse':
    yr, k, n = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    d = f'{WORK}/{yr}'
    ts = pickle.load(open(f'{d}/tables.pkl', 'rb'))
    wides, longs, cats, qcs = {}, [], [], []
    for t in ts[k::n]:
        try:
            wide, long_t, m = P.table_frames(t, P.CONFIG)
        except Exception as e:
            cats.append(dict(table_id=t.table_id, title=t.title, qc_status=f'error: {e!r}')); continue
        if wide is None:
            continue
        wide, long_t = P.clean_rows(wide, long_t, m['stub'])
        meta = P.table_meta(t, P.CONFIG)
        q = (P.check_row_totals(t.table_id, wide, long_t, m['stub']) + P.check_col_totals(t.table_id, wide, long_t, m['stub'])
             + P.check_ranges(t.table_id, long_t) + [P.check_completeness(t, long_t, P.CONFIG)])
        nf = sum(1 for x in q if not x['ok'])
        meta.update(row_label_name=m['stub'], n_rows=len(wide), n_cols=len(m['columns']), n_values=len(long_t),
                    n_checks=len(q), n_failed=nf, qc_status='pass' if nf == 0 else f'{nf} flag(s)', issues='; '.join(m['issues']))
        cats.append(meta); wides[t.table_id] = wide
        longs.append(long_t.assign(**{c: meta[c] for c in ('level', 'title', 'geography', 'period')})); qcs += q
    pickle.dump(dict(wide=wides, long=longs, cat=cats, qc=qcs), open(f'{d}/part_{k}.pkl', 'wb'))
    print(yr, 'part', k, len(wides), f'{time.time()-t0:.0f}s')
elif cmd == 'merge':
    yr = sys.argv[2]; d = f'{WORK}/{yr}'
    parts = [pickle.load(open(f'{d}/{f}', 'rb')) for f in sorted(os.listdir(d)) if f.startswith('part_')]
    wide = {}; [wide.update(p['wide']) for p in parts]
    long_ = pd.concat([l for p in parts for l in p['long']], ignore_index=True)
    cat = pd.DataFrame([c for p in parts for c in p['cat']]); qc = pd.DataFrame([q for p in parts for q in p['qc']])
    order = {t.table_id: i for i, t in enumerate(pickle.load(open(f'{d}/tables.pkl', 'rb')))}
    cat = cat.sort_values('table_id', key=lambda s: s.map(order)).reset_index(drop=True)
    long_.to_csv(f'{d}/data_long.csv.gz', index=False); cat.to_csv(f'{d}/catalogue.csv', index=False)
    qc.to_csv(f'{d}/qc.csv.gz', index=False)
    with gzip.open(f'{d}/wide.pkl.gz', 'wb') as f: pickle.dump(wide, f)
    print(yr, 'merged', len(cat), 'tables', len(long_), 'values', f"checks {int(qc['ok'].sum())}/{len(qc)}")
