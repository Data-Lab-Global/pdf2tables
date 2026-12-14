import pickle, re, json, numpy as np, pandas as pd, harmonise as H
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
R = pickle.load(open('R_all.pkl', 'rb')); F = json.load(open('findings.json'))
def get(ed, lv, pat): return H.find(R, ed, lv, 'current', pat)
def rowlab(w, start):
    s = H.stub_of(w); m = w[w[s].astype(str).str.replace(' ', '').str.startswith(start.replace(' ', ''))]
    return m.iloc[-1] if len(m) else None
# facilities: national row, 2026 and 2021, by level; plus management rows 2026
fac = []
for ed in (2021, 2026):
    for lv in ['ECD', 'LBE', 'UBE', 'SSE']:
        w, tid = get(ed, lv, r'^physical & other facilities - national level$')
        if w is None: continue
        s = H.stub_of(w)
        for _, r in w.iterrows():
            lab = re.sub(r'\s+', ' ', str(r[s]))
            for c in w.columns:
                if str(c).startswith('%') and pd.notna(r[c]):
                    fac.append(dict(year=ed, level=lv, row=lab, item=re.sub(r'^% (Schools|Centres) (with|having|With)\s*', '', str(c), flags=re.I), value=r[c]))
fac = pd.DataFrame(fac)
F['facilities'] = fac.to_dict('records')
nat = fac[fac.row.str.startswith('National')]
print(nat.pivot_table(index=['level', 'item'], columns='year', values='value').round(1).to_string())
over = fac[(fac.value > 100)]
print('facility % > 100:', over[['year', 'level', 'row', 'item', 'value']].to_string())
# textbooks per pupil 2026 (LBE, UBE) English & Maths: national totals / national enrolment
tb = {}
for lv, enr_pat in [('LBE', r'^enrolment - by grade & gender - national level$'), ('UBE', r'^enrolment - by grade & gender - national level$')]:
    w, _ = get(2026, lv, r'^pupils textbooks.*national level$'); e, _ = get(2026, lv, enr_pat)
    rw, re_ = rowlab(w, 'National'), rowlab(e, 'National')
    for c in w.columns:
        m = re.match(r'^Grade\s*(\d+)\s*>\s*(English|Math)', str(c))
        if m:
            g = int(m.group(1))
            boys = next((re_[k] for k in e.columns if re.match(rf'^Grade\s*{g}\s*>\s*#?\s*Boys', str(k))), np.nan)
            girls = next((re_[k] for k in e.columns if re.match(rf'^Grade\s*{g}\s*>\s*#?\s*Girls', str(k))), np.nan)
            tb[f'{lv} G{g} {m.group(2)}'] = rw[c] / (boys + girls)
F['textbooks_per_pupil_2026'] = tb
print({k: round(v, 2) for k, v in tb.items()})
# teachers by nationality 2026
nt = {}
for lv in ['ECD', 'LBE', 'UBE', 'SSE']:
    w, _ = get(2026, lv, r'qualification & nationality - national level$')
    if w is None: continue
    s = H.stub_of(w)
    for _, r in w.iterrows():
        c = [k for k in w.columns if 'Share of Total' in str(k) and 'Non' in str(k)] or [k for k in w.columns if 'Non-Gambian' in str(k) and 'Share' in str(k)]
        if c: nt[f"{lv} | {re.sub(r'[ ]+', ' ', str(r[s]))}"] = r[c[0]]
F['nongambian_teacher_share_2026'] = nt
print(nt)
# double shift 2026
ds = {}
for lv in ['LBE', 'UBE', 'SSE']:
    w, _ = get(2026, lv, r'^double-shift')
    if w is None: continue
    s = H.stub_of(w)
    cols = [c for c in w.columns if re.search(r'Total.*%\s*Dbl', str(c))] or [c for c in w.columns if '% Dbl' in str(c)]
    for _, r in w.iterrows(): ds[f'{lv} | {r[s]}'] = r[cols[-1]]
F['double_shift_pct_2026'] = ds
print(ds)
# special needs 2026: national total / enrolment
sn = {}
for lv in ['ECD', 'LBE', 'UBE', 'SSE']:
    w, tid = get(2026, lv, r'^special needs children')
    if w is None: continue
    s = H.stub_of(w); r = rowlab(w, 'National') if rowlab(w, 'National') is not None else w.iloc[-1]
    tc = [c for c in w.columns if re.search(r'^(Total|National)', str(c)) and 'Total' in str(c)]
    sn[lv] = dict(rows=w[s].astype(str).tolist(), last=r.to_dict(), tid=tid)
F['special_needs_raw'] = {k: str(v)[:800] for k, v in sn.items()}
print(json.dumps({k: str(v)[:600] for k, v in sn.items()}, indent=1))
json.dump(F, open('findings.json', 'w'), indent=1, default=float)
