"""Publish-ready fact sheet (A4 PDF) and social media cards (1080x1350 PNG) from the harmonised yearbook data."""
import json, pickle, html, os
import numpy as np, pandas as pd

E = html.escape
O = pickle.load(open('analysis_out.pkl', 'rb'))
F = json.load(open('findings.json'))
rates, nat = O['rates'], O['national']
OUT = 'out/factsheet'
os.makedirs(OUT, exist_ok=True)

INK, MUTED, LINE, BAND, ACC, BOY, GIRL, PANEL = '#0f1b33', '#4f5b73', '#d9dfeb', '#0b1f4b', '#c4104f', '#257de0', '#f47230', '#f3f5fa'
LEVELS = ['ECD', 'LBE', 'UBE', 'SSE']
LNAME = {'ECD': 'Early childhood', 'LBE': 'Lower basic', 'UBE': 'Upper basic', 'SSE': 'Senior secondary'}


def rate(lv, ind, y, sex='Total', geo='National'):
    x = rates[(rates.level == lv) & (rates.indicator == ind) & (rates.year == y) & (rates.sex == sex) & (rates.geo == geo) & (rates.pop_base == '2013 projections')]
    return float(x.value.iloc[0]) if len(x) else np.nan


def series(lv, ind, sex='Total'):
    x = rates[(rates.level == lv) & (rates.indicator == ind) & (rates.sex == sex) & (rates.geo == 'National') & (rates.pop_base == '2013 projections')]
    return x.sort_values('year')[['year', 'value']].values.tolist()


def enrol(lv, y):
    v = {'ECD': 'Participants Total'}.get(lv, 'Total Enrolment')
    x = nat[(nat.level == lv) & (nat['var'] == v) & (nat.year == y)]
    return float(x.value.iloc[0])


def fmt(v, d=0):
    return f'{v:,.{d}f}'


# ------------------------------------------------------------------ SVG helpers
def svg_lines(series_map, w=600, h=230, lo=None, hi=None, unit='%', accent=None, ref=None, ylabels=None, fs=12, label_fs=12, years=None):
    """series_map: {name: [[year, value], ...]}; accent = series name drawn in ACC, others grey/blue."""
    allv = [v for s in series_map.values() for _, v in s]
    lo = lo if lo is not None else np.floor(min(allv) / 10) * 10
    hi = hi if hi is not None else np.ceil(max(allv) / 10) * 10
    series_map = {k: [[int(y), float(v)] for y, v in s] for k, s in series_map.items()}
    yrs = years or sorted({y for s in series_map.values() for y, _ in s})
    ml, mr, mt, mb = 12 + 3.0 * fs, 30 + 8.5 * label_fs, 10, 12 + fs
    X = lambda yr: ml + (yr - yrs[0]) / (yrs[-1] - yrs[0]) * (w - ml - mr)
    Y = lambda v: mt + (hi - v) / (hi - lo) * (h - mt - mb)
    g = []
    step = (hi - lo) / 4
    for k in range(5):
        t = lo + k * step
        g.append(f'<line x1="{ml}" x2="{w - mr}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="{LINE}"/>'
                 f'<text x="{ml - 6}" y="{Y(t) + 4:.1f}" text-anchor="end" font-size="{fs}" fill="{MUTED}">{t:.0f}{unit}</text>')
    if ref is not None and lo < ref < hi:
        g.append(f'<line x1="{ml}" x2="{w - mr}" y1="{Y(ref):.1f}" y2="{Y(ref):.1f}" stroke="{MUTED}" stroke-dasharray="4 3"/>')
    for yr in yrs:
        if yr % 2 == 0 or yr == yrs[-1]:
            g.append(f'<text x="{X(yr):.1f}" y="{h - 6}" text-anchor="middle" font-size="{fs}" fill="{MUTED}">{yr}</text>')
    ends = []
    palette = {'Boys': BOY, 'Girls': GIRL}
    for name, s in series_map.items():
        col = ACC if name == accent else palette.get(name, '#9aa3b5')
        wdt = 3 if name == accent or name in palette else 2
        pts = ' '.join(f'{X(y):.1f},{Y(v):.1f}' for y, v in s)
        g.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{wdt}" stroke-linejoin="round"/>')
        y_, v_ = s[-1]
        g.append(f'<circle cx="{X(y_):.1f}" cy="{Y(v_):.1f}" r="4" fill="{col}"/>')
        ends.append([Y(v_), name, v_, col])
    ends.sort()
    for k in range(1, len(ends)):
        if ends[k][0] - ends[k - 1][0] < label_fs + 3:
            ends[k][0] = ends[k - 1][0] + label_fs + 3
    for yy, name, v, col in ends:
        g.append(f'<text x="{w - mr + 10}" y="{yy + 4:.1f}" font-size="{label_fs}" fill="{INK}"><tspan font-weight="700" fill="{col}">{E(name)}</tspan> {v:.1f}{unit}</text>')
    return f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Fira Sans">{"".join(g)}</svg>'


def dumbbell(rows, mx=120, big=False):
    out = []
    for lab, b, gl in rows:
        lo, hi = min(b, gl), max(b, gl)
        out.append(f'<div class="db"><span class="dl">{E(lab)}</span><span class="dt">'
                   f'<i class="dbar" style="left:{lo / mx * 100:.1f}%;width:{(hi - lo) / mx * 100:.1f}%"></i>'
                   f'<b class="dot boy" style="left:{b / mx * 100:.1f}%"></b><b class="dot girl" style="left:{gl / mx * 100:.1f}%"></b></span>'
                   f'<span class="dv"><span class="bt">{b:.0f}</span> · <span class="gt">{gl:.0f}</span></span></div>')
    ticks = ''.join(f'<span style="left:{t / mx * 100:.1f}%">{t}%</span>' for t in (0, 50, 100))
    return f'<div class="dbs"><div class="db ax"><span></span><span class="dtk">{ticks}</span><span></span></div>{"".join(out)}</div>'


def heat(regions, cols):
    """cols: [(label, {region: value}, lo, hi, higher_is_better)]"""
    head = ''.join(f'<th>{E(c[0])}</th>' for c in cols)
    body = ''
    for r in regions:
        cells = ''
        for lab, d, lo, hi, good in cols:
            v = d.get(r, np.nan)
            if np.isnan(v):
                cells += '<td>…</td>'; continue
            t = min(1, max(0, (v - lo) / (hi - lo)))
            t = t if good else 1 - t
            # low = attention (magenta tint), high = fine (blue tint)
            alpha = 0.12 + 0.55 * (1 - t)
            cells += f'<td style="background:rgba(196,16,79,{alpha:.2f})">{v:.0f}</td>'
        cls = ' class="natrow"' if r == 'National' else ''
        body += f'<tr{cls}><th>{E(r)}</th>{cells}</tr>'
    return f'<table class="heat"><thead><tr><th></th>{head}</tr></thead><tbody>{body}</tbody></table>'


# ------------------------------------------------------------------ data for the sheets
learners26 = sum(enrol(lv, 2026) for lv in LEVELS)
learners16 = sum(enrol(lv, 2016) for lv in LEVELS)
gpi = {lv: rate(lv, 'GER', 2026, 'Girls') / rate(lv, 'GER', 2026, 'Boys') for lv in LEVELS}
db_rows = [(LNAME[lv], rate(lv, 'GER', 2026, 'Boys'), rate(lv, 'GER', 2026, 'Girls')) for lv in LEVELS]
cr_rows = [(LNAME[lv], rate(lv, 'CR', 2026, 'Boys'), rate(lv, 'CR', 2026, 'Girls')) for lv in ['LBE', 'UBE', 'SSE']]
r26 = pd.DataFrame(F['regional_2026'])
REG = ['Region 1', 'Region 2W', 'Region 2E', 'Region 3', 'Region 4', 'Region 5N', 'Region 5S', 'Region 6', 'National']
def regd(lv, ind):
    x = r26[(r26.level == lv) & (r26.indicator == ind)]
    return dict(zip(x.geo, x.Total))
ds = {k.split(' | ')[1].replace('National - Total', 'National'): v for k, v in F['double_shift_pct_2026'].items() if k.startswith('LBE')}
heat_cols = [('Lower basic NER', regd('LBE', 'NER'), 50, 95, True), ('Upper basic GER', regd('UBE', 'GER'), 40, 110, True),
             ('Upper basic completion', regd('UBE', 'CR'), 30, 100, True), ('Senior sec. GER', regd('SSE', 'GER'), 15, 100, True),
             ('Senior sec. completion', regd('SSE', 'CR'), 10, 100, True), ('LBE schools on double shift', ds, 20, 90, False)]
_rn = r26[(r26.level == 'LBE') & (r26.indicator == 'NER')].set_index('geo')
reg_ner = sorted([(g, _rn.loc[g, 'Boys'], _rn.loc[g, 'Girls']) for g in REG if g != 'National'], key=lambda t: -t[1])
ms = pd.DataFrame(F['management_share']); ms26 = ms[ms.year == 2026].set_index('level')
dist = F['district_2025']
_b = rates[(rates.level == 'LBE') & (rates.indicator == 'GER') & (rates.geo == 'National') & (rates.sex == 'Total')]
base03 = _b[_b.pop_base == '2003 census'].sort_values('year')[['year', 'value']].values.tolist()
base13 = _b[_b.pop_base == '2013 projections'].sort_values('year')[['year', 'value']].values.tolist()
tb = F['textbooks_per_pupil_2026']; tb_avg = np.mean(list(tb.values()))
ind = pd.DataFrame(F['indicators']).set_index(['level', 'var'])

CSS = f'''
@page {{ size: A4; margin: 0 }}
* {{ box-sizing: border-box; margin: 0; padding: 0 }}
body {{ font-family: 'Fira Sans', sans-serif; color: {INK}; background: #fff; -webkit-print-color-adjust: exact; print-color-adjust: exact }}
.page {{ width: 210mm; height: 297mm; position: relative; overflow: hidden; page-break-after: always; padding: 0 }}
.band {{ background: {BAND}; color: #fff; padding: 11mm 13mm 9mm }}
.band h1 {{ font-weight: 800; font-size: 25pt; line-height: 1.06; letter-spacing: -.01em; max-width: 150mm }}
.band .kick {{ font-size: 9.5pt; color: #c7d2ea; margin-bottom: 3mm; letter-spacing: .02em }}
.band .lead {{ font-size: 12pt; line-height: 1.4; margin-top: 4mm; max-width: 170mm; color: #eef2fb }}
.inner {{ padding: 7mm 13mm 0 }}
h2 {{ font-weight: 800; font-size: 15pt; letter-spacing: -.01em; margin: 0 0 1.5mm }}
h2 .code {{ color: {ACC} }}
h3 {{ font-weight: 700; font-size: 10.5pt; margin: 0 0 1.5mm }}
p {{ font-size: 9.5pt; line-height: 1.45 }}
.note {{ font-size: 8pt; color: {MUTED}; line-height: 1.35 }}
.tiles {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 0; border: 1px solid {LINE}; border-radius: 3mm; overflow: hidden; margin: 5mm 0 }}
.tile {{ padding: 3.5mm 4mm; border-right: 1px solid {LINE} }}
.tile:last-child {{ border-right: 0 }}
.tile b {{ display: block; font-weight: 800; font-size: 19pt; line-height: 1.05; white-space: nowrap }}
.tile b.hot {{ color: {ACC} }}
.tile span {{ font-size: 8.5pt; color: {MUTED}; line-height: 1.3; display: block; margin-top: 1mm }}
.two {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6mm; margin-top: 4mm }}
.box {{ border: 1px solid {LINE}; border-radius: 3mm; padding: 4mm }}
.legend {{ font-size: 8.5pt; color: {MUTED}; margin: 1mm 0 2mm }}
.legend i {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin: 0 4px 0 10px; vertical-align: 0 }}
.dbs {{ display: grid; gap: 2.2mm }}
.db {{ display: grid; grid-template-columns: 30mm 1fr 17mm; gap: 3mm; align-items: center; font-size: 9pt }}
.dl {{ font-weight: 600 }}
.dt {{ position: relative; height: 16px; background: linear-gradient({LINE},{LINE}) 0 50%/100% 1px no-repeat }}
.dbar {{ position: absolute; top: 6.5px; height: 3px; background: #b9c2d3 }}
.dot {{ position: absolute; top: 2px; width: 12px; height: 12px; margin-left: -6px; border-radius: 50%; border: 2px solid #fff }}
.dot.boy {{ background: {BOY} }} .dot.girl {{ background: {GIRL} }}
.dv {{ font-variant-numeric: tabular-nums; white-space: nowrap; font-size: 8.5pt }}
.bt {{ color: {BOY}; font-weight: 700 }} .gt {{ color: {GIRL}; font-weight: 700 }}
.db.ax {{ font-size: 7.5pt; color: {MUTED} }}
.dtk {{ position: relative; height: 10px }} .dtk span {{ position: absolute; transform: translateX(-50%) }}
.heat {{ width: 100%; border-collapse: collapse; font-size: 8.8pt; margin-top: 2mm }}
.heat th, .heat td {{ padding: 1.6mm 1.5mm; text-align: center; border-bottom: 1px solid #fff }}
.heat thead th {{ font-size: 7.8pt; font-weight: 600; color: {MUTED}; vertical-align: bottom; line-height: 1.2 }}
.heat tbody th {{ text-align: left; font-weight: 600; white-space: nowrap }}
.heat td {{ font-variant-numeric: tabular-nums; font-weight: 600 }}
.heat tr.natrow th, .heat tr.natrow td {{ border-top: 2px solid {INK} }}
.stack {{ display: grid; gap: 2.5mm; margin-top: 2mm }}
.srow {{ display: grid; grid-template-columns: 30mm 1fr; gap: 3mm; align-items: center; font-size: 9pt }}
.sbar {{ display: flex; height: 16px; border-radius: 2px; overflow: hidden }}
.sbar i {{ display: block; height: 100%; color: #fff; font-style: normal; font-size: 7.5pt; line-height: 16px; text-align: center; border-right: 2px solid #fff }}
.list {{ font-size: 9.3pt; line-height: 1.42; padding-left: 4.5mm }}
.list li {{ margin-bottom: 1.6mm }}
.foot {{ position: absolute; left: 13mm; right: 13mm; bottom: 7mm; font-size: 7.6pt; color: {MUTED}; border-top: 1px solid {LINE}; padding-top: 2mm; display: flex; justify-content: space-between }}
.big {{ font-weight: 800; font-size: 34pt; line-height: 1; color: {ACC} }}
.callout {{ background: {PANEL}; border-radius: 3mm; padding: 4mm 5mm }}
'''

foot = lambda n: (f'<div class="foot"><span>Source: MoBSE Education Statistics yearbooks 2017–2026; analysis by Data Lab Global. '
                  f'Rates use GBoS 2013-census projections.</span><span>{n}/4</span></div>')

p1 = f'''<section class="page">
<div class="band"><div class="kick">THE GAMBIA · BASIC AND SECONDARY EDUCATION · 2016–2026</div>
<h1>More children in school, fewer boys finishing, and data that needs a new base</h1>
<p class="lead">Ten editions of the Ministry of Basic and Secondary Education yearbook, read side by side. Enrolment has grown by {fmt((learners26 / learners16 - 1) * 100)}% in ten years.
Girls now out-enrol boys at every level, lower basic intake has stalled, and the headline ratios still rest on 2013-census projections.</p></div>
<div class="inner">
<div class="tiles">
<div class="tile"><b>{fmt(learners26)}</b><span>learners from ECD to senior secondary, 2025/26 ({fmt(learners16)} in 2015/16)</span></div>
<div class="tile"><b class="hot">{gpi["SSE"]:.2f}</b><span>girls for every boy in senior secondary (gross enrolment, 0.95 in 2013)</span></div>
<div class="tile"><b>{rate("LBE","NER",2026):.0f}%</b><span>of children aged 7–12 in lower basic, down from {rate("LBE","NER",2020):.1f}% in 2020</span></div>
<div class="tile"><b>{rate("SSE","GER",2026):.0f}%</b><span>senior secondary gross enrolment, up from {rate("SSE","GER",2016):.1f}% in 2016</span></div>
</div>
<div class="two">
<div class="box"><h3>Gross enrolment ratio by sex, 2025/26</h3>
<div class="legend"><i style="background:{BOY};margin-left:0"></i>Boys<i style="background:{GIRL}"></i>Girls</div>{dumbbell(db_rows)}
<p class="note" style="margin-top:3mm">Ratios above 100% include over-age learners. The gap between the dots widens at each level.</p></div>
<div class="box"><h3>Completion rate by sex, 2025/26</h3>
<div class="legend"><i style="background:{BOY};margin-left:0"></i>Boys<i style="background:{GIRL}"></i>Girls</div>{dumbbell(cr_rows)}
<p class="note" style="margin-top:3mm">In upper basic, {rate("UBE","CR",2026,"Girls"):.0f}% of girls but only {rate("UBE","CR",2026,"Boys"):.0f}% of boys complete. Boys' rate is barely above 2016 ({rate("UBE","CR",2016,"Boys"):.0f}%).</p></div>
</div>
<div class="two">
<div><h2>Five things the numbers say</h2>
<ol class="list">
<li><b>Lower basic intake has stalled.</b> Grade 1 enrolment has been flat at about 83,000 since 2020; the gross intake rate fell from {rate("LBE","GIR",2020):.1f}% to {rate("LBE","GIR",2026):.1f}%.</li>
<li><b>Boys are falling behind.</b> Only {rate("LBE","NER",2026,"Boys"):.0f}% of boys aged 7–12 are in lower basic, against {rate("LBE","NER",2026,"Girls"):.0f}% of girls.</li>
<li><b>The top of the system is booming.</b> Senior secondary enrolment grew {F["enrol"]["SSE"]["g_25_26"]:.1f}% in one year.</li>
<li><b>Place decides opportunity.</b> Senior secondary GER is {regd("SSE","GER")["Region 1"]:.0f}% in Region 1 and {regd("SSE","GER")["Region 6"]:.0f}% in Region 6.</li>
<li><b>The ratios need rebasing.</b> They still use 2013-census projections; the 2024 census counted 2.42 million people (preliminary).</li>
</ol></div>
<div class="callout"><h3>What this means</h3><p>The Gambia has nearly reached parity in access for girls and now faces the opposite problem: boys who enter less, repeat more and finish less, especially in Central and Upper River regions. Policy needs a boys' participation target, more secondary places in the poorest districts, and population figures from the 2024 census.</p></div>
</div></div>{foot(1)}</section>'''

ger_series = {LNAME[lv].replace('Early childhood', 'ECD').replace('Lower basic', 'Lower basic').replace('Senior secondary', 'Senior sec.'): series(lv, 'GER') for lv in LEVELS}
cr_series = {LNAME[lv].replace('Senior secondary', 'Senior sec.'): series(lv, 'CR') for lv in ['LBE', 'UBE', 'SSE']}
g1 = F['grade_enrol']['1']
p2 = f'''<section class="page"><div class="inner" style="padding-top:11mm">
<h2>Access: growth at the top, a stall at the start</h2>
<p>Lower basic enrolment grew {F["enrol"]["LBE"]["cagr_16_26"]:.1f}% a year from 2016 to 2026 but only {F["enrol"]["LBE"]["g_25_26"]:.1f}% in the last year, below the 2.6% population growth the yearbook assumes. Upper basic and senior secondary are growing at {F["enrol"]["UBE"]["g_25_26"]:.1f}% and {F["enrol"]["SSE"]["g_25_26"]:.1f}%.</p>
<div class="two">
<div class="box"><h3>Gross enrolment ratio, % (2013-census projections)</h3>{svg_lines(ger_series, w=420, h=260, lo=20, hi=120, accent='Lower basic', ref=100)}</div>
<div class="box"><h3>Completion rate, %</h3>{svg_lines(cr_series, w=420, h=260, lo=20, hi=100, accent='Lower basic')}</div>
</div>
<div class="two" style="grid-template-columns:1.1fr .9fr">
<div class="box"><h3>Lower basic net enrolment, boys and girls, %</h3>{svg_lines({"Girls": series("LBE","NER","Girls"), "Boys": series("LBE","NER","Boys")}, w=420, h=240, lo=60, hi=100)}
<p class="note">Boys' net enrolment peaked at {rate("LBE","NER",2020,"Boys"):.1f}% in 2020 and has fallen every year since, to {rate("LBE","NER",2026,"Boys"):.1f}%.</p></div>
<div class="callout"><h3>Grade 1 enrolment is flat</h3>
<div class="big">{g1["2026"]:,.0f}</div><p class="note" style="margin:1mm 0 3mm">pupils in grade 1 in 2025/26 ({g1["2020"]:,.0f} in 2019/20)</p>
<p>The population aged 7 is projected to grow about 3% a year, so a flat grade 1 means a falling share of children starting school on time. Part of the gap may be children in Quranic schools (majalis/daara), which the school census does not cover, or a population base that overstates today's children.</p></div>
</div>
<div class="two">
<div><h3>Repetition and over-age</h3><p>Grade 1 repetition fell from 9.7% (2017) to 6.2% (2025), still three times the grade 6 rate. One lower basic pupil in five (19.1%) is 13 or older; 23.0% in madrassas.</p></div>
<div><h3>Early childhood</h3><p>ECD gross enrolment rose from {rate("ECD","GER",2016):.1f}% (2016) to {rate("ECD","GER",2026):.1f}% (2026), short of the ESSP 2022 milestone of 55%. Government ECD enrolment more than doubled; private provision has been flat since 2019.</p></div>
</div></div>{foot(2)}</section>'''

lo5 = lambda k: ', '.join(f'{a} {b:.0f}%' for a, b in dist[k][:4])
p3 = f'''<section class="page"><div class="inner" style="padding-top:11mm">
<h2>Where children are left behind</h2>
<p>Central River (Regions 5N, 5S) and Upper River (Region 6) trail on every indicator above lower basic, and they also run the most double-shift schools. Darker cells need the most attention.</p>
{heat(REG, heat_cols)}
<p class="note" style="margin-top:1.5mm">2025/26, %. Regions 2E/2W and 5N/5S are reported separately since 2022. Region 1 rates above 100% partly reflect learners from neighbouring regions.</p>
<div class="two">
<div class="box"><h3>Lowest districts, 2024/25</h3>
<p><b>Senior secondary GER:</b> {lo5("SSE_GER")}.</p><p style="margin-top:2mm"><b>Upper basic completion:</b> {lo5("UBE_CR")}.</p><p style="margin-top:2mm"><b>Lower basic NER:</b> {lo5("LBE_NER")}.</p>
<p class="note" style="margin-top:2mm">The 2026 yearbook no longer publishes district tables; these come from the 2025 edition.</p></div>
<div class="box"><h3>Who provides schooling, 2025/26</h3><div class="legend"><i style="background:{BAND};margin-left:0"></i>Government<i style="background:#5b77b3"></i>Grant-aided<i style="background:#9aa3b5"></i>Private<i style="background:{ACC}"></i>Madrassa</div>
<div class="stack">{"".join(f'<div class="srow"><span>{LNAME[lv]}</span><span class="sbar">' + "".join(f'<i style="width:{ms26.loc[lv, c + "%"]:.1f}%;background:{col}">{ms26.loc[lv, c + "%"]:.0f}</i>' for c, col in [("Government", BAND), ("Grant-Aided", "#5b77b3"), ("Private-Conv.", "#9aa3b5"), ("Madrassa", ACC)]) + '</span></div>' for lv in LEVELS)}</div>
<p class="note" style="margin-top:3mm">Madrassas teach 23.8% of lower basic pupils, up from 19.4% in 2017. In 2026 several schools appear to have been moved from government and private to grant-aided, so year-on-year shifts by provider are not reliable.</p></div>
</div>
<div class="box" style="margin-top:5mm"><h3>Lower basic net enrolment by region and sex, 2025/26</h3>
<div class="legend"><i style="background:{BOY};margin-left:0"></i>Boys<i style="background:{GIRL}"></i>Girls</div>{dumbbell(reg_ner)}
<p class="note" style="margin-top:3mm">In Region 5N fewer than half of boys aged 7–12 are in lower basic. The gap between boys and girls is widest where enrolment is lowest.</p></div>
</div>{foot(3)}</section>'''

p4 = f'''<section class="page"><div class="inner" style="padding-top:11mm">
<h2>Learning conditions</h2>
<div class="tiles">
<div class="tile"><b>{tb_avg:.2f}</b><span>English and Maths textbooks per pupil, grades 1–9 (one in three pupils without a book)</span></div>
<div class="tile"><b>{F["double_shift_pct_2026"]["LBE | National - Total"]:.0f}%</b><span>of lower basic schools run two shifts; {F["double_shift_pct_2026"]["LBE | Region 5N"]:.0f}% in Region 5N</span></div>
<div class="tile"><b>{ind.loc[("LBE","LBE: PqTR"),"2026"]:.0f}</b><span>pupils per qualified teacher in lower basic ({ind.loc[("LBE","LBE: PqTR"),"2013"]:.0f} in 2013)</span></div>
<div class="tile"><b>{ind.loc[("SSE","SSE: Enr/Clrm"),"2026"]:.0f}</b><span>pupils per classroom in senior secondary, up from {ind.loc[("SSE","SSE: Enr/Clrm"),"2013"]:.0f} in 2013</span></div>
</div>
<p>Qualified teachers have been flat at 89% in lower basic since 2022 and are 57.9% in madrassas. Internet for teaching reaches 8.3% of lower basic and 28.1% of senior secondary schools. Schools report only 1.6–1.8% of learners with special needs, well below what household surveys usually find.</p>
<div class="two" style="margin-top:6mm">
<div class="box"><h2 style="font-size:13pt">Why the ratios need care</h2>
<ul class="list">
<li>Rates used 2003-census populations until the 2021 edition. The switch to 2013 projections cut the 2021 lower basic GER from 120.4% to 104.7% with no change in schools.</li>
<li>The 2024 census (2.42 million, preliminary) implies slower population growth than the projections; true enrolment ratios may be several points higher.</li>
<li>The 2026 yearbook has arithmetic errors (subtotal percentages added to 192.7%; facility shares above 100%) and dropped district, age and repeater tables.</li>
<li>Girls' lower basic completion rate is 102%: a sign the indicator no longer fits the data.</li>
</ul></div>
<div class="box"><h2 style="font-size:13pt">Recommendations</h2>
<ol class="list">
<li>Set national targets for boys' enrolment and completion, starting in Regions 5N, 5S and 3.</li>
<li>Measure Quranic-school attendance so that out-of-school figures are real.</li>
<li>Add upper basic and senior secondary places in districts below 20% gross enrolment.</li>
<li>Provide about 400,000 more English and Maths textbooks and cut double-shifting.</li>
<li>Rebase all rates on 2024-census projections, restore the dropped tables, check totals before publication and release the data as spreadsheets.</li>
</ol></div>
</div>
<div class="two" style="margin-top:6mm">
<div class="box"><h3>Against the ESSP 2016–2030 milestones for 2022</h3>
<table class="heat" style="font-size:9pt"><thead><tr><th></th><th>Milestone</th><th>2022</th><th>2026</th></tr></thead><tbody>
{''.join(f'<tr><th>{E(lab)}</th><td>{e["target_2022"]:.0f}%</td><td>{e["actual_2022"]:.1f}%</td><td style="background:{"rgba(196,16,79,.18)" if e["actual_2026"] < e["target_2022"] else "rgba(37,125,224,.15)"}">{e["actual_2026"]:.1f}%</td></tr>' for lab, e in zip(["ECD gross enrolment", "Upper basic gross enrolment", "Senior secondary gross enrolment", "Upper basic completion"], F["essp"]))}
</tbody></table><p class="note" style="margin-top:2mm">Milestones were set on the 2003-census base; actuals use 2013 projections. They should be restated on one base.</p></div>
<div class="box"><h3>Same schools, two population bases: lower basic GER, %</h3>{svg_lines({"2003 base": [[r[0], r[1]] for r in base03], "2013 base": [[r[0], r[1]] for r in base13]}, w=420, h=230, lo=76, hi=124, accent='2013 base', ref=100)}</div>
</div>
<p class="note" style="margin-top:6mm">Method: all tables of the ten yearbooks (693,849 values) were extracted automatically and checked; 96.4% of total-equals-sum checks pass and national rates agree across editions. Full report and data: Data Lab Global.</p>
</div>{foot(4)}</section>'''

page = f'<!doctype html><html><head><meta charset="utf-8"><title>Gambia education fact sheet 2016–2026</title><style>{CSS}</style></head><body>{p1}{p2}{p3}{p4}</body></html>'
open(f'{OUT}/factsheet_A4.html', 'w').write(page)

# ------------------------------------------------------------------ social cards 1080 x 1350
CARD_CSS = f'''* {{ box-sizing: border-box; margin: 0; padding: 0 }}
body {{ width: 1080px; height: 1350px; font-family: 'Fira Sans', sans-serif; color: {INK}; background: #fff; overflow: hidden }}
.top {{ background: {BAND}; color: #fff; padding: 70px 72px 56px; height: 560px; position: relative }}
.kick {{ font-size: 24px; color: #c7d2ea; letter-spacing: .03em }}
.n {{ font-weight: 800; font-size: 190px; line-height: 1; margin-top: 30px; letter-spacing: -.02em }}
.n.hot {{ color: #ff8fb4 }}
.h {{ font-weight: 700; font-size: 46px; line-height: 1.12; margin-top: 18px; max-width: 900px }}
.body {{ padding: 50px 72px 0 }}
.body p {{ font-size: 31px; line-height: 1.4 }}
.chart {{ margin-top: 26px }}
.foot {{ position: absolute; left: 72px; right: 72px; bottom: 44px; font-size: 21px; color: {MUTED}; display: flex; justify-content: space-between; border-top: 2px solid {LINE}; padding-top: 18px }}
.dbs {{ display: grid; gap: 22px; margin-top: 30px }}
.db {{ display: grid; grid-template-columns: 290px 1fr 150px; gap: 24px; align-items: center; font-size: 30px }}
.dl {{ font-weight: 600 }}
.dt {{ position: relative; height: 34px; background: linear-gradient({LINE},{LINE}) 0 50%/100% 2px no-repeat }}
.dbar {{ position: absolute; top: 14px; height: 6px; background: #b9c2d3 }}
.dot {{ position: absolute; top: 3px; width: 28px; height: 28px; margin-left: -14px; border-radius: 50%; border: 3px solid #fff }}
.dot.boy {{ background: {BOY} }} .dot.girl {{ background: {GIRL} }}
.dv {{ font-size: 28px; white-space: nowrap }} .bt {{ color: {BOY}; font-weight: 700 }} .gt {{ color: {GIRL}; font-weight: 700 }}
.db.ax {{ font-size: 20px; color: {MUTED} }} .dtk {{ position: relative; height: 24px }} .dtk span {{ position: absolute; transform: translateX(-50%) }}
.legend {{ font-size: 26px; color: {MUTED}; margin-top: 24px }} .legend i {{ display: inline-block; width: 20px; height: 20px; border-radius: 50%; margin: 0 10px 0 26px; vertical-align: -2px }}
.bars {{ display: grid; gap: 18px; margin-top: 26px }}
.bar {{ display: grid; grid-template-columns: 210px 1fr 110px; gap: 20px; align-items: center; font-size: 29px }}
.bar .t {{ height: 38px; background: {PANEL}; position: relative }} .bar .t i {{ position: absolute; left: 0; top: 0; bottom: 0; background: {BAND} }}
.bar.low .t i {{ background: {ACC} }}
.lv {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 18px; margin-top: 34px }} .lv b {{ display: block; font-weight: 800; font-size: 54px; line-height: 1 }} .lv span {{ font-size: 23px; color: {MUTED}; line-height: 1.3; display: block; margin-top: 8px }} .bar b {{ text-align: right; font-variant-numeric: tabular-nums }}
ol {{ font-size: 31px; line-height: 1.38; padding-left: 40px }} ol li {{ margin-bottom: 16px }}
'''
def card(n, kick, num, head, body_html, hot=False):
    return (f'<!doctype html><html><head><meta charset="utf-8"><style>{CARD_CSS}</style></head><body>'
            f'<div class="top"><div class="kick">{E(kick)}</div><div class="n{" hot" if hot else ""}">{num}</div><div class="h">{head}</div></div>'
            f'<div class="body">{body_html}</div><div class="foot"><span>Source: MoBSE Education Statistics yearbooks 2017–2026 · Analysis: Data Lab Global</span><span>{n}/8</span></div></body></html>')

def card_bars(items, mx, low_n=0):
    return '<div class="bars">' + ''.join(f'<div class="bar{" low" if i >= len(items) - low_n else ""}"><span>{E(a)}</span><span class="t"><i style="width:{min(100, b / mx * 100):.1f}%"></i></span><b>{b:.0f}%</b></div>' for i, (a, b) in enumerate(items)) + '</div>'

sse = regd('SSE', 'GER')
cards = [
    card(1, 'THE GAMBIA · EDUCATION 2016–2026', f'{learners26 / 1000:.0f}k', 'learners enrolled in 2025/26 from ECD to senior secondary, 56% more than in 2015/16',
         f'<p>We read ten years of Ministry of Basic and Secondary Education yearbooks side by side. Enrolment has grown fast. But boys are falling behind, lower basic intake has stalled, and the ratios need a new population base.</p><div class="lv">' + ''.join(f'<div><b>{enrol(lv, 2026) / 1000:.0f}k</b><span>{LNAME[lv]}<br>+{(enrol(lv, 2026) / enrol(lv, 2016) - 1) * 100:.0f}% since 2016</span></div>' for lv in LEVELS) + f'</div><p style="margin-top:28px;color:{MUTED}">Swipe for the evidence →</p>'),
    card(2, 'THE REVERSE GENDER GAP', f'{gpi["SSE"]:.2f}', 'girls for every boy in senior secondary school',
         f'<p>Gross enrolment ratio by sex, 2025/26</p><div class="legend"><i style="background:{BOY};margin-left:0"></i>Boys<i style="background:{GIRL}"></i>Girls</div>' + dumbbell(db_rows) + f'<p style="margin-top:34px">Girls are {ind.loc[("LBE","LBE: %Girls"),"2026"]:.0f}% of lower basic, {ind.loc[("UBE","UBE: %Girls"),"2026"]:.0f}% of upper basic and {ind.loc[("SSE","SSE: %Girls"),"2026"]:.0f}% of senior secondary learners. In 2013 senior secondary had more boys than girls.</p>', hot=True),
    card(3, 'BOYS COMPLETE LESS', f'{rate("UBE","CR",2026,"Boys"):.0f}%', f'of boys complete upper basic, against {rate("UBE","CR",2026,"Girls"):.0f}% of girls',
         f'<p>Completion rate by sex, 2025/26</p><div class="legend"><i style="background:{BOY};margin-left:0"></i>Boys<i style="background:{GIRL}"></i>Girls</div>' + dumbbell(cr_rows) +
         f'<p style="margin-top:26px">Since 2016, girls\' upper basic completion rose 20 points. Boys\' stayed at {rate("UBE","CR",2026,"Boys"):.0f}%.</p>'),
    card(4, 'A STALL AT THE START', f'{g1["2026"] / 1000:.0f}k', 'children in grade 1, the same as in 2020',
         f'<div class="chart">{svg_lines({"Girls": series("LBE","NER","Girls"), "Boys": series("LBE","NER","Boys")}, w=940, h=420, lo=60, hi=100, fs=22, label_fs=26)}</div>'
         f'<p style="margin-top:14px">Lower basic net enrolment, %. Boys\' rate fell from {rate("LBE","NER",2020,"Boys"):.0f}% (2020) to {rate("LBE","NER",2026,"Boys"):.0f}% (2026).</p>'),
    card(5, 'PLACE DECIDES OPPORTUNITY', f'{sse["Region 6"]:.0f}%', 'senior secondary gross enrolment in Region 6, against 124% in Region 1',
         '<p>Senior secondary GER by region, 2025/26</p>' + card_bars([(k, sse[k]) for k in ['Region 1', 'Region 2W', 'Region 4', 'Region 5S', 'Region 2E', 'Region 3', 'Region 5N', 'Region 6']], 130, low_n=3)),
    card(6, 'LEARNING CONDITIONS', f'{tb_avg:.2f}', 'English and Maths textbooks per pupil in grades 1–9',
         f'<p>One pupil in three has no book. Half of lower basic schools run two shifts, rising to {F["double_shift_pct_2026"]["LBE | Region 5N"]:.0f}% in Region 5N, where children already have the least access.</p>'
         + '<p style="margin-top:20px">Lower basic schools on double shift, 2025/26</p>' + card_bars([(k.split(' | ')[1], v) for k, v in F['double_shift_pct_2026'].items() if k.startswith('LBE') and 'National' not in k], 100)),
    card(7, 'WHY THE RATIOS NEED CARE', '−15.7', 'points: what changing the population base did to the 2021 lower basic GER',
         '<p>Rates used 2003-census populations until 2021 and 2013 projections since. The 2024 census counted 2.42 million people (preliminary) and implies slower growth than the projections, so today\'s ratios may understate enrolment.</p>'
         f'<div class="chart">{svg_lines({"2003 base": base03, "2013 base": base13}, w=940, h=360, lo=76, hi=124, accent="2013 base", ref=100, fs=22, label_fs=24)}</div><p style="margin-top:8px;font-size:24px;color:{MUTED}">Lower basic GER, %, as printed in the 2017–2021 and 2022–2026 editions</p>'),
    card(8, 'WHAT SHOULD HAPPEN NEXT', '5', 'actions for MoBSE and the statistics system',
         '<ol><li>Targets for boys\' enrolment and completion, starting in Regions 5N, 5S and 3.</li><li>Count Quranic-school attendance.</li><li>More secondary places where GER is below 20%.</li><li>400,000 more textbooks; less double-shifting.</li><li>Rebase rates on the 2024 census and publish the data openly.</li></ol>'),
]
os.makedirs(f'{OUT}/cards', exist_ok=True)
for i, c in enumerate(cards, 1):
    open(f'{OUT}/cards/card_{i:02d}.html', 'w').write(c)
print('ok', len(cards))
