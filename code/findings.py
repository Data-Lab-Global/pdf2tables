import pickle, re, json, numpy as np, pandas as pd, harmonise as H
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
R = pickle.load(open('R_all.pkl', 'rb')); O = pickle.load(open('analysis_out.pkl', 'rb')); A = pickle.load(open('analysis2_out.pkl', 'rb'))
F = {}
nat, rates, mg = O['national'], O['rates'], O['management']
def nv(lv, var, y):
    x = nat[(nat.level == lv) & (nat['var'] == var) & (nat.year == y)]
    return float(x.value.iloc[0]) if len(x) else np.nan
def rate(lv, ind, y, sex='Total', geo='National', base='2013 projections'):
    x = rates[(rates.level == lv) & (rates.indicator == ind) & (rates.year == y) & (rates.sex == sex) & (rates.geo == geo) & (rates.pop_base == base)]
    return float(x.value.iloc[0]) if len(x) else np.nan
ENR = {'ECD': 'Participants Total', 'LBE': 'Total Enrolment', 'UBE': 'Total Enrolment', 'SSE': 'Total Enrolment'}
# 1 enrolment
F['enrol'] = {lv: {y: nv(lv, ENR[lv], y) for y in (2013, 2016, 2020, 2022, 2025, 2026)} for lv in ENR}
for lv in ENR:
    e = F['enrol'][lv]; F['enrol'][lv]['cagr_16_26'] = ((e[2026] / e[2016]) ** 0.1 - 1) * 100; F['enrol'][lv]['g_25_26'] = (e[2026] / e[2025] - 1) * 100
# 2 rates (2013 base)
F['rates'] = {}
for lv, inds in {'ECD': ['GER'], 'LBE': ['GIR', 'GER', 'NER', 'CR'], 'UBE': ['GER', 'CR'], 'SSE': ['GER', 'CR']}.items():
    for ind in inds:
        F['rates'][f'{lv}_{ind}'] = {str(y): {s: rate(lv, ind, y, s) for s in ('Boys', 'Girls', 'Total')} for y in (2013, 2016, 2020, 2022, 2026)}
# 3 population base effect: same year, two bases
pb = rates[(rates.geo == 'National') & (rates.sex == 'Total')].pivot_table(index=['level', 'indicator', 'year'], columns='pop_base', values='value').dropna()
pb['diff'] = pb['2003 census'] - pb['2013 projections']
F['base_effect'] = {f'{lv}_{ind}': d.loc[d.year.idxmax(), ['year', '2003 census', '2013 projections', 'diff']].to_dict()
                     for (lv, ind), d in pb.reset_index().groupby(['level', 'indicator'])}
# 4 management shares
m = mg.pivot_table(index=['level', 'year'], columns='management', values='enrolment')
m['tot'] = m[['Government', 'Grant-Aided', 'Private-Conv.', 'Madrassa']].sum(axis=1)
for c in ['Government', 'Grant-Aided', 'Private-Conv.', 'Madrassa']:
    m[c + '%'] = m[c] / m['tot'] * 100
F['management_share'] = m[[c for c in m.columns if c.endswith('%')]].round(1).reset_index().to_dict('records')
# 5 regional 2026
r26 = O['regional_2026']
F['regional_2026'] = r26.pivot_table(index=['level', 'indicator', 'geo'], columns='measure', values='value').round(2).reset_index().to_dict('records')
# 6 districts (2025 edition, 2013 base, year 2025)
d = rates[(rates.geo_type == 'district') & (rates.year == 2025) & (rates.sex == 'Total') & (rates.pop_base == '2013 projections')]
F['district_2025'] = {f'{lv}_{ind}': d[(d.level == lv) & (d.indicator == ind)].sort_values('value')[['geo', 'value']].values.tolist()
                      for lv, ind in [('LBE', 'NER'), ('LBE', 'CR'), ('UBE', 'GER'), ('UBE', 'CR'), ('SSE', 'GER'), ('SSE', 'CR'), ('ECD', 'GER')]}
# 7 grade profile, transition, repetition (Boys + Girls only)
eg = A['enrol_grade']; eg = eg[eg.sex.isin(['Boys', 'Girls'])]
g = eg.groupby(['year', 'grade']).enrol.sum().unstack()
F['grade_enrol'] = g.round(0).to_dict()
tr = {}
for y in g.index:
    if y - 1 in g.index:
        for a, b in [(6, 7), (9, 10)]:
            if pd.notna(g.loc[y, b]) and pd.notna(g.loc[y - 1, a]): tr[f'{y}_G{a}->G{b}'] = g.loc[y, b] / g.loc[y - 1, a] * 100
F['transition_proxy'] = tr
rp = A['repeaters_grade']; rp = rp[rp.sex.isin(['Boys', 'Girls'])].groupby(['year', 'grade']).repeaters.sum().unstack()
F['repetition_rate'] = (rp / g * 100).round(1).dropna(how='all').to_dict()
# 8 over-age (LBE): share 13+ and <7
ag = A['enrol_age']; ag = ag[ag.level == 'LBE'].copy()
ag['a'] = ag.age.str.lower().str.replace(' ', '')
def bucket(a):
    if a.startswith('<'): return 'under7'
    n = int(re.findall(r'\d+', a)[0]); return 'over12' if (a.startswith('>') or n >= 13) else 'official'
ag['b'] = ag.a.map(bucket)
ob = ag.groupby(['year', 'b']).enrol.sum().unstack(); ob = ob.div(ob.sum(axis=1), axis=0) * 100
F['lbe_age_shares'] = ob.round(1).to_dict()
# 9 national indicators table (PTR, %QT etc.)
ind = nat[nat['var'].str.contains(':')]
F['indicators'] = ind[ind.year.isin([2013, 2016, 2020, 2022, 2025, 2026])].pivot_table(index=['level', 'var'], columns='year', values='value').round(1).reset_index().to_dict('records')
json.dump(F, open('findings.json', 'w'), indent=1, default=float)
if __name__ == '__main__':
    print(json.dumps({k: F[k] for k in ['enrol', 'base_effect', 'transition_proxy', 'lbe_age_shares']}, indent=1, default=float)[:5000])
    print(pd.DataFrame(F['repetition_rate']).to_string())
    print(pd.DataFrame(F['indicators']).to_string())
