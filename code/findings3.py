import pickle, re, json, numpy as np, pandas as pd, harmonise as H
R = pickle.load(open('R_all.pkl', 'rb')); F = json.load(open('findings.json')); O = pickle.load(open('analysis_out.pkl', 'rb'))
nat = O['national']
# special needs as a share of enrolment, 2026
sn = {}
for lv, enr in [('ECD', 'Participants Total'), ('LBE', 'Total Enrolment'), ('UBE', 'Total Enrolment'), ('SSE', 'Total Enrolment')]:
    w, _ = H.find(R, 2026, lv, 'current', r'^special needs children')
    if w is None: continue
    r = w.iloc[-1]
    tot = sum(r[c] for c in w.columns if re.search(r'#(Boys|Girls)', str(c)) and not str(c).startswith('Total') and pd.notna(r[c]))
    e = nat[(nat.level == lv) & (nat['var'] == enr) & (nat.year == 2026)].value.iloc[0]
    sn[lv] = dict(sen=tot, enrol=e, pct=tot / e * 100)
F['sen_2026'] = sn
# day care centres, national history
rows = {}
for ed in R:
    w, t = H.find(R, ed, 'DCC', 'historical', r'^global figures - national level$')
    if w is None: continue
    s = H.stub_of(w)
    for _, r in w.iterrows():
        if str(r[s]).isdigit(): rows[int(r[s])] = {c: r[c] for c in w.columns if c not in ('group', 'page', s)}
F['dcc'] = pd.DataFrame(rows).T.sort_index().reset_index().rename(columns={'index': 'year'}).to_dict('records')
# ESSP 2016-2030 milestones for 2022 (ECD GER 55, UBE GER 92, SSE GER 47, UBE CR 84) vs actuals, 2013 base
r = O['rates']
def v(lv, ind, y):
    x = r[(r.level == lv) & (r.indicator == ind) & (r.geo == 'National') & (r.sex == 'Total') & (r.pop_base == '2013 projections') & (r.year == y)]
    return float(x.value.iloc[0])
F['essp'] = [dict(level=a, ind=b, target_2022=t, actual_2022=v(a, b, 2022), actual_2026=v(a, b, 2026))
             for a, b, t in [('ECD', 'GER', 55), ('UBE', 'GER', 92), ('SSE', 'GER', 47), ('UBE', 'CR', 84)]]
json.dump(F, open('findings.json', 'w'), indent=1, default=float)
print({k: F[k] for k in ['sen_2026', 'essp']})
