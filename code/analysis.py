"""Ten-edition analysis of the MoBSE Education Statistics Yearbooks (2017-2026 editions)."""
import pickle, re, numpy as np, pandas as pd
import harmonise as H
R = pickle.load(open('R_all.pkl', 'rb'))
LEVELS = ['ECD', 'LBE', 'UBE', 'SSE']
OUT = {}

# ---------- 1. national global figures & school indicators, 2010-2026 (latest edition that prints the year)
nh = H.national_history(R)
nh['cv'] = nh.variable.map(H.canon)
names = nh.groupby('cv').variable.agg(lambda s: s.value_counts().index[0])
nh['var'] = nh.cv.map(names)
latest = nh.sort_values('edition').groupby(['level', 'var', 'year']).last().reset_index()
OUT['national'] = latest[['level', 'var', 'year', 'value', 'edition', 'source']]
# revisions between first and latest release
OUT['revisions'] = H.first_and_latest(nh.assign(variable=nh['var']), ['level', 'block', 'variable'])

# ---------- 2. rates: national, regional, district; two population bases
rh = H.rate_history(R)
rh = rh[rh.geo != 'Unassigned']
def pick(df):
    return df.sort_values('edition').groupby(['level', 'indicator', 'geo', 'geo_type', 'sex', 'year', 'pop_base']).last().reset_index()
rates = pick(rh)
OUT['rates'] = rates
# current-year regional rates in the 2026 edition (8 regions)
reg26 = []
for lv in LEVELS:
    for ind, pat in H.RATE_KEYS.items():
        w, tid = H.find(R, 2026, lv, 'current', pat)
        if w is None:
            continue
        s = H.stub_of(w)
        for _, r in w.iterrows():
            for c in w.columns:
                m = re.match(r'^(ECD|LBE|UBE|SSE)-(GER|NER|GIR|CR) (Boys|Girls|Total|GPI)$', str(c).replace(' - ', '-'))
                if m and pd.notna(r[c]):
                    reg26.append(dict(level=lv, indicator=ind, geo=str(r[s]).replace('National - Total', 'National'), measure=m.group(3), value=r[c], source=f'2026:{tid}'))
OUT['regional_2026'] = pd.DataFrame(reg26)

# ---------- 3. enrolment by management (current-year national global figures, every edition)
mg = []
for ed in R:
    for lv in LEVELS:
        w, tid = H.find(R, ed, lv, 'current', r'^global figures - national level$')
        if w is None:
            continue
        s = H.stub_of(w)
        enr = next((c for c in w.columns if H.canon(c) in ('totalenrolment', 'participantstotal')), None)
        units = next((c for c in w.columns if re.search(r'(Schools|Centres)$', str(c)) and 'Perm' not in str(c)), None)
        tch = next((c for c in w.columns if H.canon(c) in ('totalteachers', 'facilitatorstotal')), None)
        for _, r in w.iterrows():
            lab = re.sub(r'\s+', ' ', str(r[s])).strip()
            key = ('Government' if lab.startswith('Gov') else 'Grant-Aided' if lab.startswith('Grant') else
                   'Private-Conv.' if lab.startswith('Private-Conv') or lab.startswith('Private Conv') else
                   'Madrassa' if lab.startswith('Madrassa') else 'National' if lab.startswith('National') else None)
            if key and enr:
                mg.append(dict(edition=ed, year=ed, level=lv, management=key, enrolment=r[enr],
                               units=r[units] if units else np.nan, teachers=r[tch] if tch else np.nan, source=f'{ed}:{tid}'))
OUT['management'] = pd.DataFrame(mg)

pickle.dump(OUT, open('analysis_out.pkl', 'wb'))
if __name__ == '__main__':
    for k, v in OUT.items():
        print(k, v.shape)
