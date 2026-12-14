import pickle, pandas as pd
O = pickle.load(open('analysis_out.pkl', 'rb'))
n, r = O['national'], O['rates']
rows = []
for lv in ['ECD', 'LBE', 'UBE', 'SSE']:
    enr = n[(n.level == lv) & (n['var'].isin(['Total Enrolment', 'Participants Total']))].set_index('year').value
    gir = n[(n.level == lv) & (n['var'].isin(['Total Girls', 'Participants Girls']))].set_index('year').value
    for base in ['2013 projections', '2003 census']:
        g = r[(r.level == lv) & (r.indicator == 'GER') & (r.geo == 'National') & (r.pop_base == base)].pivot_table(index='year', columns='sex', values='value')
        for y in g.index:
            if y in enr.index and y in gir.index:
                pb = (enr[y] - gir[y]) / (g.loc[y, 'Boys'] / 100); pg = gir[y] / (g.loc[y, 'Girls'] / 100)
                rows.append(dict(level=lv, base=base, year=y, enrol=enr[y], pct_girls=gir[y] / enr[y] * 100, GER=g.loc[y, 'Total'],
                                 GPI=g.loc[y, 'Girls'] / g.loc[y, 'Boys'], pop_implied=enr[y] / (g.loc[y, 'Total'] / 100), sex_ratio_implied=pb / pg * 100))
pd.DataFrame(rows).to_csv('implied_pop.csv', index=False)
print(len(rows), 'rows')
