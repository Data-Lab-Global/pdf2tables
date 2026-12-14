import pickle, re, numpy as np, pandas as pd, harmonise as H
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
R = pickle.load(open('R_all.pkl', 'rb')); O = pickle.load(open('analysis_out.pkl', 'rb'))
A = {}
def get(ed, lv, pat, kind='current'):
    w, tid = H.find(R, ed, lv, kind, pat); return w, tid
def nat_row(w):
    s = H.stub_of(w); m = w[w[s].astype(str).str.startswith('National')]
    return m.iloc[-1] if len(m) else None

# enrolment by grade & sex, every edition -> transition & grade profile
eg = []
for ed in R:
    for lv in ['LBE', 'UBE', 'SSE']:
        w, tid = get(ed, lv, r'^enrolment - by grade & gender - national level$')
        if w is None: continue
        r = nat_row(w)
        if r is None: continue
        for c in w.columns:
            m = re.match(r'^Grade\s*(\d+)\s*>\s*#?\s*(Boys|Girls|Total)', str(c))
            if m and pd.notna(r[c]): eg.append(dict(year=ed, level=lv, grade=int(m.group(1)), sex=m.group(2), enrol=r[c]))
eg = pd.DataFrame(eg); A['enrol_grade'] = eg
tot = eg.groupby(['year', 'grade']).enrol.sum().unstack() if len(eg) else None
# repeaters by grade (2017-2025)
rp = []
for ed in R:
    for lv in ['LBE', 'UBE', 'SSE']:
        w, tid = get(ed, lv, r'^repeaters - by grade & gender - national level$')
        if w is None: continue
        r = nat_row(w)
        if r is None: continue
        for c in w.columns:
            m = re.match(r'^Grade\s*(\d+)\s*>\s*#?\s*(Boys|Girls|Total)', str(c))
            if m and pd.notna(r[c]): rp.append(dict(year=ed, level=lv, grade=int(m.group(1)), sex=m.group(2), repeaters=r[c]))
A['repeaters_grade'] = pd.DataFrame(rp)
# enrolment by age (LBE national), editions with the table
ag = []
for ed in R:
    for lv in ['LBE', 'UBE', 'SSE']:
        w, tid = get(ed, lv, r'^enrolment - by age & gender - (national|regional) level$')
        if w is None: continue
        s = H.stub_of(w)
        r = w[w[s].astype(str).str.startswith('National')]
        if not len(r): continue
        r = r.iloc[-1]
        for c in w.columns:
            if c in ('group', 'page', s) or 'Total' in str(c): continue
            if pd.notna(r[c]): ag.append(dict(year=ed, level=lv, age=str(c), enrol=r[c], source=f'{ed}:{tid}'))
A['enrol_age'] = pd.DataFrame(ag)
pickle.dump(A, open('analysis2_out.pkl', 'wb'))
print(eg.pivot_table(index=['level','year'], columns='grade', values='enrol', aggfunc='sum').to_string() if len(eg) else 'no eg')
print(A['enrol_age'].pivot_table(index=['level','year'], columns='age', values='enrol').to_string()[:3000])
