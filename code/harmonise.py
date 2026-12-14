"""Harmonise tables extracted from several editions of a yearbook into time-series panels.

Tables are matched across editions by their *title* (with the level code and year removed),
not by their number, because numbering shifts between editions.
"""
import re
import numpy as np
import pandas as pd

LEVEL_RE = re.compile(r'^(DCC|ECCD|ECD|LBE|UBE|SSE)\s*[,–-]?\s*')
YEAR_RE = re.compile(r'^(?:(20\d\d)|Historical Trend)\s*[-–]?\s*', re.I)


def norm_title(title):
    t = title.replace('–', '-').replace('—', '-')
    m = LEVEL_RE.match(t)
    level = m.group(1) if m else ''
    t = t[m.end():] if m else t
    y = YEAR_RE.match(t)
    kind = 'historical' if (y and not y.group(1)) else 'current'
    t = t[y.end():] if y else t
    t = re.sub(r'\s+', ' ', t).strip(' -').lower()
    t = t.replace('edudation', 'education').replace('infratructures', 'infrastructures')
    return level, kind, t


def catalogue_all(results):
    """results: {edition_year: res} -> one row per (edition, table) with a cross-edition key."""
    rows = []
    for ed, res in results.items():
        for _, r in res['catalogue'].iterrows():
            lv, kind, key = norm_title(r['title'])
            rows.append(dict(edition=ed, table_id=r['table_id'], level=lv, kind=kind, key=key, title=r['title'],
                             n_rows=r['n_rows'], n_cols=r['n_cols'], n_values=r['n_values'], qc_status=r['qc_status']))
    return pd.DataFrame(rows)


def find(results, ed, level, kind, key_pattern):
    """Wide table of edition `ed` whose normalised title matches key_pattern (regex)."""
    cat = results[ed]['catalogue']
    for _, r in cat.iterrows():
        lv, kd, key = norm_title(r['title'])
        # compare without spaces: some editions (e.g. 2022, WPS Writer) lose the spaces between words
        if lv == level and kd == kind and re.search(key_pattern.replace(' ', ''), key.replace(' ', '')):
            return results[ed]['wide'][r['table_id']], r['table_id']
    return None, None


def canon(name):
    """Column/variable name in a spacing- and case-free form, for matching across editions."""
    return re.sub(r'[\s\-–>]+', '', str(name)).lower().replace('enrol.', 'enrol')


def stub_of(w):
    return [c for c in w.columns if c not in ('group', 'page')][0]


def national_history(results, levels=('ECD', 'LBE', 'UBE', 'SSE')):
    """Historical national 'Global Figures' and 'School/Centre Indicators' tables -> long panel
    edition, level, year, variable, value, source."""
    out = []
    for ed in results:
        for lv in levels:
            for pat, block in ((r'^global figures - national level$', 'global'),
                               (r'^main statistics - (school|centre) indicators - national level$', 'indicators')):
                w, tid = find(results, ed, lv, 'historical', pat)
                if w is None:
                    continue
                s = stub_of(w)
                for _, r in w.iterrows():
                    yr = str(r[s]).strip()
                    if not re.fullmatch(r'20\d\d', yr):
                        continue
                    for c in w.columns:
                        if c in ('group', 'page', s) or pd.isna(r[c]):
                            continue
                        out.append(dict(edition=ed, level=lv, year=int(yr), block=block, variable=c, value=r[c],
                                        source=f'{ed}:{tid}'))
    return pd.DataFrame(out)


RATE_KEYS = {'GER': r'gross enrolment rat', 'NER': r'net enrolment rat', 'GIR': r'gross intake rat', 'CR': r'completion rate'}


def _geo_type(g):
    g = str(g)
    if g.startswith('National'):
        return 'national'
    if g.startswith('Region'):
        return 'region'
    return 'district'


def rate_history(results, levels=('ECD', 'LBE', 'UBE', 'SSE')):
    """Historical GER/NER/GIR/CR tables -> long panel (edition, level, indicator, geo, geo_type, sex, year, value).
    Handles both layouts used over the years: geography in the group and sex in the row label
    ('Region 1' / 'LBE - GER - Boys'), or geography in the row label and sex in the column ('... Boys > 2016').
    Also records the population base named in the stub ('Pop. Census 2003' or 'GBoS, 2013 - Pop. Proj.')."""
    out = []
    for ed in results:
        for lv in levels:
            for ind, pat in RATE_KEYS.items():
                w, tid = find(results, ed, lv, 'historical', pat)
                if w is None:
                    continue
                s = stub_of(w)
                base = '2003 census' if '2003' in s else ('2013 projections' if '2013' in s else '')
                ycols = [c for c in w.columns if re.search(r'(20\d\d)$', str(c))]
                for _, r in w.iterrows():
                    lab = str(r[s]).strip()
                    grp = r.get('group')
                    grp = '' if grp is None or (isinstance(grp, float) and np.isnan(grp)) else str(grp)
                    if not grp:
                        # first geography heading swallowed by the header: recover it from the stub text
                        m0 = re.search(r'\)\s*(?:Region\s*\d\w?\s+)?(.+)$', s)
                        grp = m0.group(1).strip() if m0 else 'Unassigned'
                    msex = re.search(r'(?:GER|NER|GIR|CR)\s*-\s*(Boys|Girls|Total)\s*$', lab)
                    wrapped = re.match(r'^(.*?)\s*-\s*(?:ECD|LBE|UBE|SSE)\s*-\s*\w+\s*-\s*$', grp)
                    if wrapped and lab in ('Boys', 'Girls', 'Total', ''):      # label wrapped onto two lines
                        geo, sex = wrapped.group(1), (lab or 'Total')
                    elif msex:
                        geo = grp
                        sex = msex.group(1)
                    elif lab and not re.search(r'(?:GER|NER|GIR|CR)\b', lab):
                        geo = re.sub(r'\s*-\s*Total$', '', lab).strip()      # geography in the row label
                        sex = None
                    else:
                        geo, sex = 'Unassigned', None                           # cannot tell: keep out of the series
                    geo = re.sub(r'\s*-\s*Total$', '', str(geo)).strip()
                    geo = re.sub(r'^Region\s*', 'Region ', geo)
                    for yc in ycols:
                        if pd.isna(r[yc]):
                            continue
                        sx = sex or (re.search(r'(Boys|Girls|Total)', str(yc)).group(1) if re.search(r'(Boys|Girls|Total)', str(yc)) else 'Total')
                        out.append(dict(edition=ed, level=lv, indicator=ind, geo=geo, geo_type=_geo_type(geo), sex=sx,
                                        year=int(re.search(r'(20\d\d)$', str(yc)).group(1)), value=r[yc], pop_base=base,
                                        source=f'{ed}:{tid}'))
    return pd.DataFrame(out)


def first_and_latest(panel, keys):
    """For each series point keep the first-release value (edition == year, else earliest edition)
    and the latest revision; report the revision."""
    p = panel.sort_values('edition')
    g = p.groupby(keys + ['year'], dropna=False)
    first = g.first().rename(columns={'value': 'first_value', 'edition': 'first_edition'})
    last = g.last().rename(columns={'value': 'latest_value', 'edition': 'latest_edition'})
    n = g.size().rename('n_editions')
    df = first[['first_value', 'first_edition']].join(last[['latest_value', 'latest_edition']]).join(n).reset_index()
    df['revision'] = df['latest_value'] - df['first_value']
    df['revision_pct'] = np.where(df['first_value'] != 0, df['revision'] / df['first_value'] * 100, np.nan)
    return df


def current_table_panel(results, level, key_pattern, row_filter=None):
    """A 'current-year' table that exists in every edition (e.g. teachers by qualification) -> long panel
    with the edition year as the reference year."""
    out = []
    for ed in results:
        w, tid = find(results, ed, level, 'current', key_pattern)
        if w is None:
            continue
        s = stub_of(w)
        for _, r in w.iterrows():
            lab = str(r[s])
            if row_filter and not re.search(row_filter, lab):
                continue
            for c in w.columns:
                if c in ('group', 'page', s) or pd.isna(r[c]):
                    continue
                out.append(dict(year=ed, level=level, group=r.get('group'), row=lab, variable=c, value=r[c], source=f'{ed}:{tid}'))
    return pd.DataFrame(out)
