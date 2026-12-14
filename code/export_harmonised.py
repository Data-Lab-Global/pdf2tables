"""Write the harmonised ten-edition data set to one Excel workbook and CSV files."""
import json, os, pickle, re
import numpy as np, pandas as pd
import harmonise as H

R = pickle.load(open('R_all.pkl', 'rb'))
O = pickle.load(open('analysis_out.pkl', 'rb'))
A = pickle.load(open('analysis2_out.pkl', 'rb'))
F = json.load(open('findings.json'))
OUT = 'out/harmonised'
os.makedirs(OUT, exist_ok=True)

sheets = {}
sheets['national_series'] = O['national'].rename(columns={'var': 'variable', 'edition': 'latest_edition'})
rt = O['rates']
sheets['rates_national'] = rt[rt.geo_type == 'national']
sheets['rates_regional'] = rt[rt.geo_type == 'region']
sheets['rates_district'] = rt[rt.geo_type == 'district']
sheets['regional_2026'] = O['regional_2026']
m = O['management'].copy()
# 'National' rows are the sum of the four providers: flag them so nobody adds them in twice
m['row_type'] = np.where(m.management == 'National', 'total', 'detail')
sheets['enrolment_by_provider'] = m
sheets['revisions'] = O['revisions'][O['revisions'].n_editions > 1]
eg = A['enrol_grade']; sheets['enrolment_by_grade'] = eg[eg.sex.isin(['Boys', 'Girls'])]
rp = A['repeaters_grade']; sheets['repeaters_by_grade'] = rp[rp.sex.isin(['Boys', 'Girls'])]
ea = A['enrol_age'].copy()
ea = ea[~ea.age.str.contains('Tot', case=False)]          # one stray 'National - Total' row (2025 UBE) would double the sum
ea['age'] = ea.age.str.replace('Years', 'years').str.replace(r'^>(\d)', r'> \1', regex=True)
sheets['enrolment_by_age'] = ea
sheets['implied_population'] = pd.read_csv('implied_pop.csv')
issues = [
    ('Population base', 'all rate tables', 'Rates use 2003-census populations in the 2017-2021 editions and 2013-census projections from 2022; the 2021 LBE GER is 120.4 on the old base and 104.7 on the new.'),
    ('Population base', 'all rate tables', 'No rebasing on the 2024 census (preliminary 2,422,712); denominators grow 2.6-3.3% a year against about 2.4% implied by the census.'),
    ('Arithmetic', '2026 III.4.1.1', 'Public and Private subtotal percentages added (192.7%); national total 11,620 does not equal 6,283 + 5,326.'),
    ('Cross-table', '2026 III.2.1.1 vs III.4.1.1', 'Private-Conv. and Madrassa permanent classrooms swapped (2,343 / 2,690).'),
    ('Cross-table', '2026 III.2.1.1 vs III.2.3.2', 'National LBE enrolment 449,956 vs 450,088.'),
    ('Cross-table', '2026 III.6.2.1 vs III.2.1.1 / III.6.1.1', 'LBE enrolment by shift: Private-Conv. and Madrassa totals swapped (106,931 / 52,096); the summary and by-grade tables agree with each other.'),
    ('Cross-table', '2026 V.7.1.1 vs V.2.1.1 / V.7.2.1', 'SSE teachers by gender: Private-Conv. and Madrassa swapped (572 / 463 teachers, 533 / 451 qualified); the summary and by-nationality tables agree with each other.'),
    ('Cross-table', '2026 III.7.1.1 vs III.2.1.1', 'LBE teachers: National row prints 13,495 (the 2025 figure) while the provider rows add to 13,735, as in III.2.1.1.'),
    ('Cross-table', '2026 III.3.1.1 vs IV.3.1.1', 'Basic cycle schools: Private-Conv. and Madrassa counts swapped (247 / 44).'),
    ('Range', '2026 III.8.1.1', 'Madrassa facility percentages 106-137%.'),
    ('Typo', '2026 II.5.2.1', 'ECD special needs, Public, Speaking, Level 2 girls printed as 1126; inflates totals.'),
    ('Comparability', 'facility tables 2021 vs 2026', 'LBE electricity 40% -> 87.3%; UBE library 61% -> 31.5%, safe water 90% -> 39.3%: definitions or coverage changed.'),
    ('Coverage', '2026 edition', 'District, age, repeaters-by-grade, new-entrant district and regional special-needs tables dropped (166 pages vs 434 in 2025).'),
    ('Coverage', '2026 I.1.1.2', 'Region 6 did not report day care in 2026; national total still published.'),
    ('Classification', '2026 IV.2.1.1, V.2.1.1', 'Grant-aided UBE +42% and SSE +23% in one year while government/private fell: undocumented reclassification.'),
    ('Definition', 'completion and district rates', 'Girls LBE CR 102%; district SSE GER up to 572% (Banjul) because learners are counted where they study and population where they live.'),
    ('Format', 'all editions', 'PDF only, pivot-table artefacts (Column Labels), regional tables titled National Level, 2022 text without spaces.'),
]
sheets['data_quality_issues'] = pd.DataFrame(issues, columns=['type', 'where', 'issue'])
cat = H.catalogue_all(R)
cat['k'] = cat.level + ' | ' + cat.kind + ' | ' + cat.key.str.replace(' ', '', regex=False)
avail = cat.pivot_table(index='k', columns='edition', values='table_id', aggfunc='first')
sheets['table_availability'] = avail.reset_index()
qc = pd.concat([R[y]['qc'].assign(edition=y) for y in R])
sheets['qc_summary'] = qc.groupby(['edition', 'check'])['ok'].agg(checks='size', passed='sum').reset_index()

readme = pd.DataFrame({'sheet': list(sheets), 'contents': [
    'National global figures and school/centre indicators, 2010-2026; value from the latest edition that prints the year',
    'GER, NER, GIR, CR - national, by sex, year and population base (2003 census vs 2013 projections)',
    'Same, regions (6 regions until 2021, 8 from 2022)', 'Same, districts (editions 2017-2025)',
    'Regional rates 2025/26 from the 2026 edition, incl. GPI', 'Enrolment, schools and teachers by provider, each edition; row_type total = National row (do not add it to the providers)',
    'Values printed in more than one edition: first release, latest, revision', 'Enrolment by grade and sex', 'Repeaters by grade and sex',
    'Enrolment by age (national, single school year; ages add to the level total)', 'Population implied by enrolment / GER, and implied sex ratio',
    'Data-quality issues found', 'Which table exists in which edition (table id)', 'Automatic checks passed, by edition']})
sheets = {'README': readme, **sheets}
path = f'{OUT}/MoBSE_Yearbooks_2017-2026_harmonised.xlsx'
with pd.ExcelWriter(path, engine='openpyxl') as xw:
    for name, df in sheets.items():
        df.to_excel(xw, sheet_name=name[:31], index=False)
        ws = xw.sheets[name[:31]]
        ws.freeze_panes = 'A2'
        for col in ws.columns:
            w = max(len(str(c.value or '')) for c in list(col)[:200])
            ws.column_dimensions[col[0].column_letter].width = min(60, max(9, w + 2))
for name, df in sheets.items():
    if name != 'README':
        df.to_csv(f'{OUT}/{name}.csv', index=False)
json.dump(F, open(f'{OUT}/findings.json', 'w'), indent=1, default=float)
print(path, {k: len(v) for k, v in sheets.items()})
