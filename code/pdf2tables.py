"""pdf2tables — turn statistical-report PDFs (text-based, Word-exported) into tidy data.

Approach: read every word with its position, font and colour; detect numbered
table headings; split each table into header / body using typography; derive
columns from the right edges of numbers; build multi-level column names from the
header layout (using shaded header cells for spanning headers).
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field
import pdfplumber
import pandas as pd
import numpy as np

# ----------------------------------------------------------------------------------
# Configuration (edit for other reports)
# ----------------------------------------------------------------------------------
CONFIG = dict(
    heading_re=r'^([IVX]+(?:\.\d+){1,4})\s+(.+)$',      # numbered section headings
    heading_fonts=('Arial-Bold', 'Arial-BoldMT', 'Carlito-Bold', 'Calibri-Bold'),
    title_re=r'^(DCC|ECD|LBE|UBE|SSE)\s*,',              # table titles start with level code
    footer_re=r'MoBSE\s*/\s*PPARBD|Statistical Yearbook\s*[–-]',
    prose_fonts=('Calibri', 'Carlito'),                # body-text font ends a table (Carlito = LibreOffice Calibri)
    skip_fonts=('Verdana',),                           # running heads
    chapter_level={'I': 'ECCD', 'II': 'ECD', 'III': 'LBE', 'IV': 'UBE', 'V': 'SSE'},
    line_tol=4.0,        # vertical tolerance (pt) for words on the same line
    phrase_gap=6.0,      # horizontal gap (pt) that splits header phrases
    anchor_gap=6.0,      # max gap (pt) between right edges in the same column
    snap_tol=9.0,
    label_gap=8.0,
    group_gap=5.0,       # vertical gap (pt) separating a group-label row from the header
    require_row_label=True,  # data rows start with a label at the left margin       # numbers closer than this to a label word belong to the label        # max distance (pt) from a value's right edge to its column anchor
)

NUM_RE = re.compile(r'^\(?[-–]?\d[\d,]*(\.\d+)?%?\)?$')
MISSING = {'…', '...', '..', '-', '–', '—', 'n/a', 'NA', 'x'}


def is_num(t: str) -> bool:
    return bool(NUM_RE.match(t)) or t in MISSING


def colour_key(c):
    if c is None:
        return 'black'
    try:
        c = tuple(round(float(v), 2) for v in (c if isinstance(c, (list, tuple)) else (c,)))
    except (TypeError, ValueError):
        return 'pattern'
    if len(c) == 1:
        return 'black' if c[0] <= 0.05 else ('grey' if c[0] < 0.9 else 'white')
    if len(c) == 3 and max(c) <= 0.05:
        return 'black'
    if len(c) == 4 and max(c[:3]) <= 0.05 and c[3] >= 0.95:  # CMYK black
        return 'black'
    return 'colour'


def parse_value(raw: str):
    """Return (value, unit, flag)."""
    t = raw.strip()
    if t in ('…', '...', '..'):
        return np.nan, None, 'not available (…)'
    if t in ('-', '–', '—'):
        return np.nan, None, 'dash'
    if t in ('n/a', 'NA', 'x'):
        return np.nan, None, t
    neg = t.startswith('(') and t.endswith(')')
    t2 = t.strip('()').replace(',', '').replace('–', '-')
    unit = 'percent' if t2.endswith('%') else None
    t2 = t2.rstrip('%')
    try:
        v = float(t2)
    except ValueError:
        return np.nan, None, f'unparsed: {raw}'
    if neg:
        v = -v
    if unit is None:
        unit = 'count' if ('.' not in t2) else 'ratio'
    return v, unit, None


# ----------------------------------------------------------------------------------
# Words -> lines
# ----------------------------------------------------------------------------------
@dataclass
class Line:
    page: int
    words: list
    @property
    def text(self):
        return ' '.join(w['text'] for w in self.words)
    @property
    def top(self):
        return min(w['top'] for w in self.words)
    @property
    def bottom(self):
        return max(w['bottom'] for w in self.words)
    @property
    def font(self):
        return self.words[0]['font']
    def fonts(self):
        return {w['font'] for w in self.words}


def page_words(page, pno):
    ws = page.extract_words(extra_attrs=['fontname', 'size', 'non_stroking_color'],
                            keep_blank_chars=False, use_text_flow=False)
    out = []
    for w in ws:
        f = w['fontname'].split('+')[-1]
        out.append(dict(text=w['text'], x0=w['x0'], x1=w['x1'], top=w['top'], bottom=w['bottom'],
                        size=w['size'], font=f, bold=('Bold' in f), colour=colour_key(w['non_stroking_color']),
                        page=pno))
    return out


def to_lines(words, pno, tol):
    words = sorted(words, key=lambda w: ((w['top'] + w['bottom']) / 2, w['x0']))
    lines = []
    for w in words:
        c = (w['top'] + w['bottom']) / 2
        if lines:
            L = lines[-1]
            lc = np.mean([(x['top'] + x['bottom']) / 2 for x in L])
            if abs(c - lc) <= tol:
                L.append(w)
                continue
        lines.append([w])
    return [Line(pno, sorted(L, key=lambda w: w['x0'])) for L in lines]


def filled_rects(page):
    out = []
    for r in page.rects:
        if not r.get('fill'):
            continue
        ck = colour_key(r.get('non_stroking_color'))
        if ck == 'white':
            continue
        out.append((r['x0'], r['top'], r['x1'], r['bottom']))
    return out


# ----------------------------------------------------------------------------------
# Document -> table segments
# ----------------------------------------------------------------------------------
@dataclass
class Segment:
    page: int
    title: str
    lines: list
    rects: list


@dataclass
class Table:
    table_id: str
    section: str
    title: str
    parents: list
    segments: list = field(default_factory=list)


def iter_pages(pdf_path, cfg=CONFIG, pages=None):
    """Yield (pno, lines, rects) page by page; memory is released after each page."""
    with pdfplumber.open(pdf_path) as pdf:
        for pno, page in enumerate(pdf.pages, start=1):
            if pages and pno not in pages:
                continue
            words = [w for w in page_words(page, pno) if w['font'].split('-')[0] not in cfg['skip_fonts']]
            lines = to_lines(words, pno, cfg['line_tol'])
            rects = filled_rects(page)
            page.flush_cache()
            yield pno, lines, rects


def cache_pages(pdf_path, out_pkl, first, last, cfg=CONFIG):
    """Read pages first..last (1-based, inclusive) and pickle them. Lets very long documents be read
    in several short processes; pass the list of cached pages to find_tables()."""
    import pickle
    recs = list(iter_pages(pdf_path, cfg, pages=set(range(first, last + 1))))
    with open(out_pkl, 'wb') as f:
        pickle.dump(recs, f)
    return len(recs)


def find_tables(source, cfg=CONFIG, pages=None):
    """source: a PDF path, or a list of cached (pno, lines, rects) records."""
    head_re = re.compile(cfg['heading_re'])
    title_re = re.compile(cfg['title_re'])
    foot_re = re.compile(cfg['footer_re'])
    tables: list[Table] = []
    headings = {}           # id -> text (for parents)
    pending = None          # last heading (id, text) not yet attached to a title
    current = None          # current Table
    records = iter_pages(source, cfg, pages) if isinstance(source, str) else source
    if True:
        for pno, lines, rects in records:
            seg = None
            for L in lines:
                txt = L.text.strip()
                if foot_re.search(txt):
                    seg = None
                    continue
                m = head_re.match(txt)
                if m and any(f.startswith(cfg['heading_fonts']) for f in L.fonts()):
                    hid, htxt = m.group(1), m.group(2).strip()
                    headings[hid] = htxt
                    pending = (hid, htxt)
                    seg = None
                    continue
                is_title = (title_re.match(txt) and all(w['bold'] for w in L.words)
                            and all(w['colour'] == 'black' for w in L.words)
                            and L.words[0]['font'].startswith('Tahoma') and len(txt) > 20
                            and not any(is_num(w['text']) and NUM_RE.match(w['text']) and ',' in w['text'] for w in L.words))
                if is_title:
                    if pending is not None:
                        hid, htxt = pending
                        parts = hid.split('.')
                        parents = [headings.get('.'.join(parts[:k])) for k in range(1, len(parts))]
                        current = Table(hid, htxt, txt, [p for p in parents if p])
                        tables.append(current)
                        pending = None
                    elif current is not None and txt != current.title and current.segments \
                            and current.segments[-1].title != txt:
                        # a second sub-table under the same heading
                        base = current.table_id.split('#')[0]
                        n = sum(1 for t in tables if t.table_id.split('#')[0] == base) + 1
                        current = Table(f'{base}#{n}', current.section, txt, current.parents)
                        tables.append(current)
                    if current is None:
                        continue
                    seg = Segment(pno, txt, [], rects)
                    current.segments.append(seg)
                    continue
                if seg is None:
                    continue
                if L.words[0]['font'].startswith(cfg['prose_fonts']):
                    seg = None
                    continue
                seg.lines.append(L)
    return tables


# ----------------------------------------------------------------------------------
# Segment -> header + body -> records
# ----------------------------------------------------------------------------------
def is_body_line(L):
    if any(w['colour'] == 'colour' for w in L.words):
        return True
    if any(NUM_RE.match(w['text']) and not w['bold'] for w in L.words):
        return True
    return False


YEAR_RE = re.compile(r'^(19|20)\d\d$')


def free_numbers(L, left, cfg):
    """Numeric tokens that stand on their own (not part of a label like 'Grade 1')."""
    out, prev = [], None
    ws = L.words
    for i, w in enumerate(ws):
        glued = prev is not None and not is_num(prev['text']) and w['x0'] - prev['x1'] < cfg['label_gap']
        nxt = ws[i + 1] if i + 1 < len(ws) else None
        if nxt is not None and not is_num(nxt['text']) and nxt['x0'] - w['x1'] < cfg['label_gap']:
            glued = True          # e.g. '12 Yrs Old'
        if is_num(w['text']) and any(ch.isdigit() for ch in w['text']) and not glued \
                and w['x0'] > left + 15 and not YEAR_RE.match(w['text']):
            out.append(w)
        prev = w
    return out


def table_left(lines):
    """Left edge of the table = where its data rows start (titles may sit further left)."""
    xs = [L.words[0]['x0'] for L in lines if sum(1 for w in L.words if NUM_RE.match(w['text'])) >= 2]
    return min(xs) if xs else min(w['x0'] for L in lines for w in L.words)


def split_header_body(lines, cfg):
    """Index of the first body line: first line with free-standing numbers, pulled back over
    label-only group lines (coloured, or separated from the header by a clear gap)."""
    left = table_left(lines)
    def stacked(w, i):
        """number sitting inside a wrapped header cell, e.g. 'Level / 1 / Total'"""
        for j in (i - 2, i - 1, i + 1, i + 2):
            if 0 <= j < len(lines):
                for v in lines[j].words:
                    if is_num(v['text']):
                        continue
                    vgap = max(v['top'] - w['bottom'], w['top'] - v['bottom'])
                    cx = (w['x0'] + w['x1']) / 2
                    if vgap < 3 and v['x0'] - 2 <= cx <= v['x1'] + 2:
                        return True
        return False

    def is_data(i, L):
        nums = [w for w in free_numbers(L, left, cfg) if not stacked(w, i)]
        if not nums:
            return False
        return (not cfg['require_row_label']) or L.words[0]['x0'] <= left + 12
    k = next((i for i, L in enumerate(lines) if is_data(i, L)), len(lines))
    if k >= len(lines):
        return k
    first_num_x = min(w['x0'] for w in free_numbers(lines[k], left, cfg))
    while k > 1:
        L, above = lines[k - 1], lines[k - 2]
        only_left = all(w['x1'] < first_num_x - 5 for w in L.words) and L.words[0]['x0'] <= left + 12
        coloured = any(w['colour'] == 'colour' for w in L.words)
        gap = L.top - above.bottom
        nxt = lines[k]
        indented_child = nxt.words[0]['x0'] >= L.words[0]['x0'] + 5
        if only_left and (coloured or gap >= cfg['group_gap'] or indented_child):
            k -= 1
        else:
            break
    return k


def phrases(words, gap):
    words = sorted(words, key=lambda w: w['x0'])
    out = []
    for w in words:
        if out and w['x0'] - out[-1]['x1'] <= gap and abs(w['top'] - out[-1]['top']) < 3:
            p = out[-1]
            p['text'] += ' ' + w['text']
            p['x1'] = max(p['x1'], w['x1'])
            p['bottom'] = max(p['bottom'], w['bottom'])
        else:
            out.append(dict(text=w['text'], x0=w['x0'], x1=w['x1'], top=w['top'], bottom=w['bottom']))
    return out


def parse_segment(seg: Segment, cfg=CONFIG):
    lines = seg.lines
    if not lines:
        return None
    k = split_header_body(lines, cfg)
    header, body = lines[:k], lines[k:]
    if not body:
        return None
    left = table_left(lines)

    # --- stub (row-label) header: phrases that start at the left margin
    stub_words, hdr_words = [], []
    for L in header:
        ph = phrases(L.words, cfg['phrase_gap'])
        for p in ph:
            (stub_words if p['x0'] <= left + 12 else hdr_words).append(p)
    stub_right = max([p['x1'] for p in stub_words], default=left + 30)
    stub_name = ' '.join(p['text'] for p in sorted(stub_words, key=lambda p: p['top'])) or 'Row'

    # --- split each body line into label words and candidate data words
    def split_line(L):
        label, cand, in_label = [], [], True
        for w in L.words:
            if in_label and label and w['x0'] - label[-1]['x1'] < cfg['label_gap']:
                label.append(w); continue
            if not is_num(w['text']) or w['x0'] <= stub_right - 2:
                if in_label:
                    label.append(w); continue
                label.append(w); continue
            in_label = False
            cand.append(w)
        return label, cand
    split = [split_line(L) for L in body]

    # --- column anchors: numbers are usually right-aligned, but some reports centre or
    #     left-align them; 'auto' picks the edge that gives the tightest columns
    def cluster(vals, gap):
        vals = sorted(vals); out, cur = [], []
        for x in vals:
            if cur and x - cur[-1] > gap:
                out.append(cur); cur = []
            cur.append(x)
        if cur:
            out.append(cur)
        return out
    keyf = {'right': lambda w: w['x1'], 'left': lambda w: w['x0'], 'centre': lambda w: (w['x0'] + w['x1']) / 2}
    align = cfg.get('align', 'auto')
    cands = [w for _, cand in split for w in cand]
    if not cands:
        return None
    if align == 'auto':
        scores = {k: len(cluster([f(w) for w in cands], cfg['anchor_gap'])) for k, f in keyf.items()}
        align = min(scores, key=lambda k: (scores[k], k != 'right'))
    xk = keyf[align]
    anchors = [float(np.median(c)) for c in cluster([xk(w) for w in cands], cfg['anchor_gap'])]
    # merge neighbouring anchors that never hold values on the same row (a wide value
    # such as '1126' among 2-digit numbers shifts its edge slightly)
    def rows_using(x):
        return {i for i, (_, cand) in enumerate(split) for w in cand if abs(xk(w) - x) <= cfg['anchor_gap']}
    merged = True
    while merged and len(anchors) > 1:
        merged = False
        for i in range(len(anchors) - 1):
            if anchors[i + 1] - anchors[i] < 14 and not (rows_using(anchors[i]) & rows_using(anchors[i + 1])):
                ni, nj = len(rows_using(anchors[i])), len(rows_using(anchors[i + 1]))
                keep = anchors[i] if ni >= nj else anchors[i + 1]
                anchors[i:i + 2] = [keep]
                merged = True
                break
    a = anchors
    if align == 'right':
        spans = [((a[i - 1] + 2) if i else stub_right + 1, a[i] + 4) for i in range(len(a))]
    else:
        mids = [(a[i] + a[i + 1]) / 2 for i in range(len(a) - 1)]
        spans = [((mids[i - 1]) if i else stub_right + 1, mids[i] if i < len(mids) else a[i] + 60) for i in range(len(a))]
    # anchors for snapping are kept in the chosen alignment
    # --- header phrases -> columns
    col_parts = {i: [] for i in range(len(a))}
    for p in hdr_words:
        h = p['bottom'] - p['top']
        cands = [r for r in seg.rects
                 if r[0] - 1 <= p['x0'] and r[2] + 1 >= p['x1'] and r[1] - 1 <= p['top'] and r[3] + 1 >= p['bottom']
                 and (r[3] - r[1]) <= 1.9 * h + 4 and (r[2] - r[0]) >= (p['x1'] - p['x0']) + 4
                 # a shaded band behind a whole header row is not a spanning cell
                 and not any(q is not p and abs(q['top'] - p['top']) < 3 and r[0] - 1 <= q['x0'] and q['x1'] <= r[2] + 1
                             for q in hdr_words)]
        cols = []
        if cands:
            r = min(cands, key=lambda r: r[2] - r[0])
            cols = [i for i, x in enumerate(a) if r[0] - 2 <= x <= r[2] + 4]
        spanning = len(cols) >= 2
        if not spanning:
            ov = [max(0.0, min(p['x1'], s[1]) - max(p['x0'], s[0])) for s in spans]
            if max(ov) == 0:
                # nearest anchor by centre
                c = (p['x0'] + p['x1']) / 2
                cols = [int(np.argmin([abs(c - (s[0] + s[1]) / 2) for s in spans]))]
            else:
                cols = [int(np.argmax(ov))]
        for i in cols:
            col_parts[i].append((p['top'], p['x0'], p['text'], spanning))

    names = []
    for i in range(len(a)):
        parts = sorted(col_parts[i])
        out = ''
        for j, (_, _, t, sp) in enumerate(parts):
            if j == 0:
                out = t
            else:
                prev_sp = parts[j - 1][3]
                out += (' > ' if prev_sp else ' ') + t
            if sp and j == len(parts) - 1:
                pass
        names.append(re.sub(r'\s+', ' ', out).strip() or f'col{i + 1}')
    # make unique
    seen = {}
    for i, n in enumerate(names):
        if n in seen:
            seen[n] += 1
            names[i] = f'{n} ({seen[n]})'
        else:
            seen[n] = 1

    # --- body rows
    rows = []
    group = None
    data_tops = [L.top for L, (_, cand) in zip(body, split) if cand]
    pitch = float(np.median(np.diff(data_tops))) if len(data_tops) > 2 else 99.0
    prev_data_top = None
    for L, (label, cand) in zip(body, split):
        data = {}
        # a label-only line tucked right under a data row is the rest of that row's label
        if not cand and rows and prev_data_top is not None and L.top - prev_data_top < 0.75 * pitch \
                and not any(w['colour'] == 'colour' for w in L.words):
            prev_lab = rows[-1]['row_label']
            joiner = '' if prev_lab.endswith('-') else ' '
            rows[-1]['row_label'] = (prev_lab + joiner + ' '.join(w['text'] for w in label)).strip()
            prev_data_top = L.top
            continue
        label = list(label)
        for w in cand:
            d = [abs(xk(w) - x) for x in a]
            j = int(np.argmin(d))
            if d[j] <= cfg['snap_tol']:
                data[j] = (data.get(j, '') + ' ' + w['text']).strip()
            else:
                label.append(w)
        label.sort(key=lambda w: w['x0'])
        lab = ' '.join(w['text'] for w in label).strip()
        if not data:
            if lab:
                group = lab
            continue
        rows.append(dict(group=group, row_label=lab, page=L.page, cells=data))
        prev_data_top = L.top
    return dict(stub_name=stub_name, columns=names, anchors=a, align=align, rows=rows,
                header_text=[L.text for L in header])


def table_frames(t: Table, cfg=CONFIG):
    """Return (wide DataFrame, long DataFrame) for a table (all its segments)."""
    parsed = [parse_grid(s, cfg) if hasattr(s, 'grid') else parse_segment(s, cfg) for s in t.segments]
    parsed = [p for p in parsed if p]
    if not parsed:
        return None, None, None
    cols = parsed[0]['columns']
    stub = parsed[0]['stub_name']
    wide_rows, long_rows = [], []
    last_group = None
    issues = []
    for p in parsed:
        if p['columns'] != cols:
            issues.append(f"page {p['rows'][0]['page'] if p['rows'] else '?'}: header differs from first page "
                          f"({len(p['columns'])} vs {len(cols)} cols)")
        pc = p['columns']
        for r in p['rows']:
            g = r['group'] if r['group'] is not None else last_group
            last_group = g
            rec = {'group': g, stub: r['row_label'], 'page': r['page']}
            for j, raw in r['cells'].items():
                cname = pc[j] if j < len(pc) else f'col{j + 1}'
                v, unit, flag = parse_value(raw)
                rec[cname] = v
                long_rows.append(dict(table_id=t.table_id, page=r['page'], group=g, row_label=r['row_label'],
                                      column=cname, value=v, value_raw=raw, unit=unit, flag=flag))
            wide_rows.append(rec)
    wide = pd.DataFrame(wide_rows)
    order = ['group', stub, 'page'] + [c for c in cols if c in wide.columns] + \
            [c for c in wide.columns if c not in cols and c not in ('group', stub, 'page')]
    wide = wide.reindex(columns=order)
    if wide['group'].isna().all():
        wide = wide.drop(columns='group')
    meta = dict(stub=stub, columns=cols, header_text=parsed[0]['header_text'], issues=issues)
    return wide, pd.DataFrame(long_rows), meta


# ----------------------------------------------------------------------------------
# Quality checks
# ----------------------------------------------------------------------------------
RATE_WORDS = ('GER', 'GIR', 'NER', 'NIR', 'CR', 'GPI', 'ratio', 'Ratio', 'PTR', 'PqTR', 'PCR', 'Enr/', 'per ')


def _is_count_col(long_t, col):
    u = long_t.loc[long_t['column'] == col, 'unit'].dropna()
    return len(u) > 0 and (u == 'count').all() and '%' not in col and not any(r in col for r in RATE_WORDS)


def _drop_nested_subtotals(wide, comps, cols, tol):
    """Rows such as 'Public' that equal the sum of the rows right below them ('Government' + 'Grant-Aided')
    are subtotals; leave them out so they are not counted twice."""
    if len(comps) < 3:
        return comps
    sub = wide.loc[comps, cols].fillna(0).to_numpy(float)
    drop = set()
    for i in range(len(comps)):
        for k in range(2, min(8, len(comps) - i)):
            if np.allclose(sub[i], sub[i + 1:i + 1 + k].sum(axis=0), atol=tol) and sub[i].any():
                drop.add(i)
                break
    return [c for j, c in enumerate(comps) if j not in drop]


def check_row_totals(t_id, wide, long_t, stub, tol=1.0):
    """'X Total' rows = sum of the rows above them; 'National - Total' = sum of sub-totals."""
    out = []
    count_cols = [c for c in wide.columns if c not in ('group', stub, 'page') and _is_count_col(long_t, c)]
    if not count_cols:
        return out
    since, subtotals, allrows = [], [], []
    for i, r in wide.iterrows():
        lab = str(r[stub])
        if 'Total' in lab:
            grand = lab.startswith('National') or lab.strip() == 'Total'
            comps = (subtotals or allrows) if grand else since
            comps = _drop_nested_subtotals(wide, comps, count_cols, tol)
            if not grand:
                subtotals.append(i)
            if len(comps) >= 2:
                for c in count_cols:
                    if pd.isna(r[c]):
                        continue
                    s = wide.loc[comps, c].fillna(0).sum()
                    ok = abs(s - r[c]) <= tol
                    out.append(dict(table_id=t_id, check='row total', row=f"{r.get('group') or ''} | {lab}".strip(' |'),
                                    column=c, reported=r[c], computed=s, ok=ok, page=r['page']))
            since = []
        else:
            since.append(i)
            allrows.append(i)
    return out


def _prefix(col):
    c = re.sub(r'\b(Total|T)\b', '', col)
    return re.sub(r'[\s>\-–]+$', '', re.sub(r'\s+', ' ', c)).strip(' >-–')


def check_col_totals(t_id, wide, long_t, stub, tol=1.0, min_share=0.8):
    """'... Total' columns = sum of their sibling columns (found automatically and kept only
    when the relationship holds for most rows, so unrelated columns are not tested)."""
    out = []
    cols = [c for c in wide.columns if c not in ('group', stub, 'page') and _is_count_col(long_t, c)]
    tot_cols = [c for c in cols if re.search(r'\bTotal\b', c)]
    for tc in tot_cols:
        pre = _prefix(tc)
        others = [c for c in cols if c != tc]
        cand_sets = []
        if pre:
            sib = [c for c in others if c.startswith(pre) and not re.search(r'\bTotal\b', c[len(pre):])]
            cand_sets.append(sib)
        cand_sets.append([c for c in others if re.search(r'\bTotal\b', c) and c.count('>') == 0])
        cand_sets.append([c for c in others if not re.search(r'\bTotal\b', c)])
        for comps in cand_sets:
            if len(comps) < 2:
                continue
            sub = wide[[tc] + comps].dropna(subset=[tc])
            if sub.empty:
                continue
            s = sub[comps].fillna(0).sum(axis=1)
            okmask = (s - sub[tc]).abs() <= tol
            if okmask.mean() >= min_share:
                for i in sub.index:
                    out.append(dict(table_id=t_id, check='column total',
                                    row=f"{wide.at[i, 'group'] if 'group' in wide else ''} | {wide.at[i, stub]}".strip(' |'),
                                    column=f"{tc} = " + ' + '.join(comps), reported=sub.at[i, tc], computed=s[i],
                                    ok=bool(okmask[i]), page=wide.at[i, 'page']))
                break
    return out


def check_ranges(t_id, long_t):
    out = []
    pct = long_t[(long_t['unit'] == 'percent')]
    for _, r in pct.iterrows():
        rate = any(k in r['column'] or k in str(r['row_label']) for k in ('GER', 'GIR', 'NER', 'CR', 'Rate'))
        if r['value'] < 0 or (r['value'] > 100 and not rate):
            out.append(dict(table_id=t_id, check='range', row=f"{r['group'] or ''} | {r['row_label']}".strip(' |'),
                            column=r['column'], reported=r['value'], computed=None, ok=False, page=r['page']))
    return out


def check_completeness(t, long_t, cfg=CONFIG):
    """Every number printed in the table body must appear in the output exactly once."""
    printed = 0
    for seg in t.segments:
        if hasattr(seg, 'grid'):          # ruled table: cells are given by the ruling lines
            printed += sum(len(r['cells']) for r in parse_grid(seg, cfg)['rows'])
            continue
        lines = seg.lines
        if not lines:
            continue
        k = split_header_body(lines, cfg)
        left = min(w['x0'] for L in lines for w in L.words)
        for L in lines[k:]:
            # same rule as the parser: words chained to the row label belong to it ('Region 1 - Total')
            prev, in_label = None, True
            for w in L.words:
                if in_label:
                    if prev is None and not (is_num(w['text']) and w['x0'] > left + 15):
                        prev = w; continue
                    if prev is not None and w['x0'] - prev['x1'] < cfg['label_gap']:
                        prev = w; continue
                    in_label = False
                if is_num(w['text']) and w['x0'] > left + 15:
                    printed += 1
    got = len(long_t)
    return dict(table_id=t.table_id, check='completeness', row='', column='', reported=printed, computed=got,
                ok=(printed == got), page=t.segments[0].page if t.segments else None)


# ----------------------------------------------------------------------------------
# Tidy-up, catalogue, exports
# ----------------------------------------------------------------------------------
LEVEL_IN_LABEL = re.compile(r'^(?P<pre>[A-Za-z][\w ]*?)?\s*-\s*(?P<rest>(DCC|ECD|LBE|UBE|SSE)\s*-.*)$')


def clean_rows(wide, long_t, stub):
    """'National - LBE - GER - Boys' -> group 'National', label 'LBE - GER - Boys'."""
    def fix(g, lab):
        lab = str(lab).strip()
        m = LEVEL_IN_LABEL.match(lab)
        if m:
            pre = (m.group('pre') or '').strip()
            if pre:
                g = 'National' if pre in ('National', 'Total') else pre
            lab = m.group('rest')
        lab = lab.lstrip('- ').strip()
        if lab.startswith('National') or lab in ('Total - National', 'Total'):
            g = None                     # grand-total rows belong to no group
        return g, lab
    if 'group' in wide.columns:
        fixed = [fix(g, l) for g, l in zip(wide['group'], wide[stub])]
        wide['group'] = [f[0] for f in fixed]
        wide[stub] = [f[1] for f in fixed]
    fixed = [fix(g, l) for g, l in zip(long_t['group'], long_t['row_label'])]
    long_t['group'] = [f[0] for f in fixed]
    long_t['row_label'] = [f[1] for f in fixed]
    return wide, long_t


def table_meta(t: Table, cfg=CONFIG):
    roman = t.table_id.split('.')[0]
    title = t.title
    txt = f'{title} {t.section}'
    geo = next((g for g in ('District', 'Regional', 'National', 'LGA', 'Province', 'County') if g in txt), '')
    lv = cfg.get('chapter_level') or {}
    return dict(table_id=t.table_id, level=lv.get(roman, '' if not lv else roman), chapter=roman if lv else '',
                topic=t.parents[-1] if t.parents else '', section=t.section, title=title,
                geography=geo, period='Historical trend' if 'Historical' in title else (re.search(r'(19|20)\d\d', title).group(0) if re.search(r'(19|20)\d\d', title) else ''),
                pages='-'.join(sorted({str(s.page) for s in t.segments}, key=int)))


def add_row_flags(long_t, meta):
    """Flags that stop accidental double counting when the long data are summed:
    row_type = detail / subtotal / total; table_kind = historical (a time series that repeats earlier
    years) or current. Sum only row_type == 'detail' within one table, never across historical tables."""
    lab = long_t['row_label'].astype(str)
    long_t['row_type'] = np.where(lab.str.match(r'^(National|Total\s*-\s*National|Grand Total|Total)$|^National\b'), 'total',
                                  np.where(lab.str.contains(r'\bTotal\b') | lab.str.strip().isin(['Public', 'Private']), 'subtotal', 'detail'))
    long_t['table_kind'] = 'historical' if 'Historical' in str(meta.get('title', '')) else 'current'
    return long_t


def run(pdf_path, cfg=CONFIG, verbose=True):
    """Full pipeline: returns dict with catalogue, long data, wide tables, qc."""
    tables = find_tables_any(pdf_path, cfg)
    wides, longs, cats, qcs = {}, [], [], []
    for t in tables:
        wide, long_t, m = table_frames(t, cfg)
        if wide is None:
            continue
        wide, long_t = clean_rows(wide, long_t, m['stub'])
        meta = table_meta(t, cfg)
        q = (check_row_totals(t.table_id, wide, long_t, m['stub']) +
             check_col_totals(t.table_id, wide, long_t, m['stub']) +
             check_ranges(t.table_id, long_t) + [check_completeness(t, long_t, cfg)])
        nfail = sum(1 for x in q if not x['ok'])
        meta.update(row_label_name=m['stub'], n_rows=len(wide), n_cols=len(m['columns']), n_values=len(long_t),
                    n_checks=len(q), n_failed=nfail, qc_status='pass' if nfail == 0 else f'{nfail} flag(s)',
                    issues='; '.join(m['issues']))
        cats.append(meta)
        wides[t.table_id] = wide
        long_t = add_row_flags(long_t, meta)
        long_t = long_t.assign(**{k: meta[k] for k in ('level', 'title', 'geography', 'period')})
        longs.append(long_t)
        qcs += q
    cat = pd.DataFrame(cats)
    long_all = pd.concat(longs, ignore_index=True)
    long_all = long_all[['table_id', 'level', 'title', 'geography', 'period', 'table_kind', 'page', 'group', 'row_label',
                         'row_type', 'column', 'value', 'unit', 'value_raw', 'flag']]
    qc = pd.DataFrame(qcs)
    if verbose:
        print(f"{len(cat)} tables, {len(long_all):,} values; "
              f"checks passed {qc['ok'].sum():,}/{len(qc):,}")
    return dict(catalogue=cat, long=long_all, wide=wides, qc=qc)


def dictionary(res):
    d = (res['long'].groupby(['table_id', 'column'], sort=False)
         .agg(unit=('unit', lambda s: s.dropna().mode().iat[0] if s.notna().any() else None),
              n_values=('value', 'size'), n_missing=('value', lambda s: int(s.isna().sum())),
              min=('value', 'min'), max=('value', 'max')).reset_index())
    return d


def sheet_name(tid):
    return tid.replace('#', '_')[:31]


def export(res, outdir, stem='tables', source_name=''):
    import os
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter
    os.makedirs(outdir, exist_ok=True)
    cat, long_all, qc = res['catalogue'], res['long'], res['qc']
    dic = dictionary(res)
    cat.to_csv(f'{outdir}/{stem}_catalogue.csv', index=False)
    long_all.to_csv(f'{outdir}/{stem}_data_long.csv', index=False)
    qc.to_csv(f'{outdir}/{stem}_qc_report.csv', index=False)
    dic.to_csv(f'{outdir}/{stem}_dictionary.csv', index=False)

    wb = Workbook()
    hdr_fill = PatternFill('solid', fgColor='1F3A5F')
    hdr_font = Font(bold=True, color='FFFFFF')
    band = PatternFill('solid', fgColor='EEF2F7')
    thin = Side(style='thin', color='C9D2DE')

    def write_df(ws, df, r0=1, widths=None, link_col=None):
        for j, c in enumerate(df.columns, 1):
            cell = ws.cell(r0, j, c)
            cell.fill, cell.font = hdr_fill, hdr_font
            cell.alignment = Alignment(wrap_text=True, vertical='center')
        for i, row in enumerate(df.itertuples(index=False), r0 + 1):
            for j, v in enumerate(row, 1):
                if isinstance(v, float) and np.isnan(v):
                    v = None
                cell = ws.cell(i, j, v)
                cell.border = Border(bottom=thin)
                if link_col is not None and j == link_col:
                    cell.hyperlink = f"#'{sheet_name(v)}'!A1"
                    cell.font = Font(color='1F5FAF', underline='single')
        ws.freeze_panes = ws.cell(r0 + 1, 1)
        for j, c in enumerate(df.columns, 1):
            w = (widths or {}).get(c) or min(48, max(10, int(max([len(str(c))] + [len(str(x)) for x in df[c].head(50)]) * 0.9)))
            ws.column_dimensions[get_column_letter(j)].width = w
        ws.row_dimensions[r0].height = 45

    ws = wb.active
    ws.title = 'Index'
    ws['A1'] = f'Tables extracted from: {source_name}'
    ws['A1'].font = Font(bold=True, size=13)
    ws['A2'] = ('Each table ID links to its sheet. Values are as printed; percentages are stored as numbers '
                '(50% -> 50). See QC sheet for arithmetic checks and the Dictionary sheet for columns.')
    write_df(ws, cat[['table_id', 'level', 'title', 'geography', 'period', 'pages', 'n_rows', 'n_cols',
                      'n_values', 'qc_status']], r0=4, link_col=1, widths={'title': 70})
    for tid, wide in res['wide'].items():
        m = cat.set_index('table_id').loc[tid]
        sh = wb.create_sheet(sheet_name(tid))
        sh['A1'] = f"{tid}  {m['title']}"
        sh['A1'].font = Font(bold=True, size=12)
        sh['A2'] = f"Source: {source_name}, page(s) {m['pages']}.  QC: {m['qc_status']}"
        sh['A2'].font = Font(italic=True, color='555555')
        sh['H2'] = '← Index'
        sh['H2'].hyperlink = "#'Index'!A1"
        sh['H2'].font = Font(color='1F5FAF', underline='single')
        df = wide.drop(columns=['page'])
        write_df(sh, df, r0=4)
        units = long_all[long_all.table_id == tid].groupby('column')['unit'].agg(lambda s: s.dropna().mode().iat[0] if s.notna().any() else None)
        for j, c in enumerate(df.columns, 1):
            fmt = {'percent': '0.0"%"', 'count': '#,##0', 'ratio': '0.00'}.get(units.get(c))
            if fmt:
                for i in range(5, 5 + len(df)):
                    sh.cell(i, j).number_format = fmt
        for i, lab in enumerate(df.iloc[:, 1 if 'group' in df.columns else 0], 5):
            if 'Total' in str(lab):
                for j in range(1, len(df.columns) + 1):
                    sh.cell(i, j).font = Font(bold=True)
                    sh.cell(i, j).fill = band
    for name, df in (('QC', qc[~qc.ok].sort_values('table_id') if (~qc.ok).any() else qc.head(0)),
                     ('QC_summary', qc.groupby(['table_id', 'check'])['ok'].agg(checks='size', passed='sum').reset_index()),
                     ('Dictionary', dic), ('Data_long', long_all)):
        write_df(wb.create_sheet(name), df)
    path = f'{outdir}/{stem}.xlsx'
    wb.save(path)
    return path


# ----------------------------------------------------------------------------------
# Cross-table consistency (report-specific pairs: the same figure printed in two tables)
# ----------------------------------------------------------------------------------
def lookup(res, table_id, row, column):
    w = res['wide'][table_id]
    stub = [c for c in w.columns if c not in ('group', 'page')][0]
    hit = w[w[stub].astype(str).str.strip() == row]
    if hit.empty or column not in w.columns:
        return np.nan
    return hit.iloc[0][column]


def cross_check(res, pairs, tol=0.5):
    out = []
    for (t1, r1, c1), (t2, r2, c2) in pairs:
        a, b = lookup(res, t1, r1, c1), lookup(res, t2, r2, c2)
        out.append(dict(check='cross-table', table_a=t1, row_a=r1, column_a=c1, value_a=a,
                        table_b=t2, row_b=r2, column_b=c2, value_b=b,
                        ok=bool(abs(a - b) <= tol) if not (pd.isna(a) or pd.isna(b)) else None))
    return pd.DataFrame(out)


def yearbook_pairs():
    """Pairs of cells that should agree in the MoBSE yearbook."""
    P = []
    for lvl, rom, n in (('LBE', 'III', '1'), ('UBE', 'IV', '1'), ('SSE', 'V', '1')):
        P.append(((f'{rom}.2.1.1', 'National - Total', 'Total Enrolment'),
                  (f'{rom}.2.3.1' if lvl != 'LBE' else 'III.2.3.2', 'National - Total', f'{lvl}-Total Enrolled')))
        P.append(((f'{rom}.2.1.1', 'National - Total', 'Total Enrolment'),
                  (f'{rom}.1.1.1', '2026', 'Total Enrolment')))
        for row in ('Government', 'Grant-Aided', 'Private-Conv.', 'Madrassa', 'National - Total'):
            P.append(((f'{rom}.2.1.1', row, 'Perm. Classrooms'), (f'{rom}.4.1.1', row, '# Perm. Classrooms')))
            P.append(((f'{rom}.2.1.1', row, f'{lvl} Schools'), (f'{rom}.4.1.1', row, f'{lvl} Schools')))
    P.append((('II.2.1.1', 'National - Total', 'Participants Total'), ('II.2.3.1', 'National - Total', 'ECD-Total Enrolled')))
    P.append((('II.2.1.1', 'National - Total', 'Participants Total'), ('II.1.1.1', '2026', 'Participants Total')))
    return P


# ----------------------------------------------------------------------------------
# Generic engine: profile a PDF, choose a mode, find tables in any layout
# ----------------------------------------------------------------------------------
from collections import Counter

CAPTION_RE = r'^(?:Table|TABLE|Tableau|Annex Table|Appendix Table)\s*([A-Z]?\d+(?:[.\-]\d+)*[a-z]?)\s*[:.\-–]?\s*(.*)$'
NOTE_RE = r'^(?:Source|Sources|Note|Notes|N\.?B\.?|\*)\s*[:.]'


def _norm(t):
    return re.sub(r'\d+', '#', t.strip().lower())


def page_lines(pdf_path, cfg=CONFIG, pages=None):
    """[(pno, lines, rects, page_size, ruled_bboxes)] for every page; heavy step, done once."""
    out = []
    with pdfplumber.open(pdf_path) as pdf:
        for pno, page in enumerate(pdf.pages, start=1):
            if pages and pno not in pages:
                continue
            words = [w for w in page_words(page, pno) if w['font'].split('-')[0] not in cfg.get('skip_fonts', ())]
            lines = to_lines(words, pno, cfg['line_tol'])
            ruled = []
            if cfg.get('mode') in ('caption', 'blocks', 'ruled') and (len(page.lines) + len(page.rects)) >= 6:
                try:
                    for t in page.find_tables({'vertical_strategy': 'lines', 'horizontal_strategy': 'lines'}):
                        grid = t.extract()
                        if grid and len(grid) >= 2 and max(len(r) for r in grid) >= 2:
                            ruled.append(dict(bbox=t.bbox, grid=grid))
                except Exception:
                    pass
            out.append((pno, lines, filled_rects(page), (page.width, page.height), ruled))
            page.flush_cache()
    return out


def repeated_lines(pages, min_share=0.3):
    """Running headers/footers: the same text (digits ignored) near the top or bottom of many pages."""
    cnt = Counter()
    for pno, lines, _, (W, H), _ in pages:
        seen = set()
        for L in lines:
            if L.top < 0.09 * H or L.bottom > 0.91 * H:
                seen.add(_norm(L.text))
        cnt.update(seen)
    n = max(1, len(pages))
    return {t for t, c in cnt.items() if c >= max(3, min_share * n)}


def profile_pdf(pdf_path, sample=60):
    """Quick look at a PDF: is it text-based, which layout style, which fonts."""
    with pdfplumber.open(pdf_path) as pdf:
        n = len(pdf.pages)
        idx = sorted(set(np.linspace(0, n - 1, min(sample, n)).astype(int)))
        fonts, chars, ruled, caps, numbered, numeric_lines = Counter(), [], 0, 0, 0, 0
        cap_re, num_re = re.compile(CAPTION_RE), re.compile(CONFIG['heading_re'])
        for i in idx:
            p = pdf.pages[i]
            chars.append(len(p.chars))
            for c in p.chars[:4000]:
                fonts[c['fontname'].split('+')[-1]] += 1
            if len(p.lines) + len(p.rects) > 20:
                ruled += 1
            for L in to_lines(page_words(p, i + 1), i + 1, 4.0):
                txt = L.text.strip()
                if cap_re.match(txt):
                    caps += 1
                if num_re.match(txt) and L.words[0]['bold']:
                    numbered += 1
                if len(free_numbers(L, min(w['x0'] for w in L.words) - 20, CONFIG)) >= 2:
                    numeric_lines += 1
            p.flush_cache()
    text_share = float(np.mean([c > 100 for c in chars]))
    prose = fonts.most_common(1)[0][0].split('-')[0] if fonts else ''
    if text_share < 0.5:
        mode = 'ocr-needed'
    elif numbered >= max(5, caps):
        mode = 'numbered'
    elif caps >= 2:
        mode = 'caption'
    elif ruled >= 0.3 * len(idx):
        mode = 'ruled'
    else:
        mode = 'blocks'
    return dict(pages=n, text_share=round(text_share, 2), prose_font=prose, fonts=fonts.most_common(8),
                caption_lines=caps, numbered_headings=numbered, ruled_pages=ruled, numeric_lines=numeric_lines,
                suggested_mode=mode)


def auto_config(pdf_path, base=None, verbose=True):
    """Start from CONFIG (or base) and adapt it to the document."""
    cfg = dict(base or CONFIG)
    prof = profile_pdf(pdf_path)
    cfg['mode'] = prof['suggested_mode']
    if cfg['mode'] != 'numbered':
        cfg['prose_fonts'] = (prof['prose_font'],) if prof['prose_font'] else ()
        cfg['skip_fonts'] = ()
        cfg['title_re'] = None
        cfg['footer_re'] = r'^\s*$a'          # never matches; repeated lines are detected instead
        cfg['chapter_level'] = {}
    if verbose:
        print({k: v for k, v in prof.items() if k != 'fonts'})
        print('fonts:', prof['fonts'][:5])
        print('mode ->', cfg['mode'])
    if cfg['mode'] == 'ocr-needed':
        print('This PDF is mostly images. Run OCR first, e.g.  ocrmypdf input.pdf output.pdf')
    return cfg


def _grid_segment(pno, title, ruled):
    seg = Segment(pno, title, [], [])
    seg.grid = ruled['grid']
    seg.bbox = ruled['bbox']
    return seg


def _is_prose(L, cfg, page_w):
    txt = L.text.strip()
    words = txt.split()
    nums = sum(1 for w in words if NUM_RE.match(w))
    width = L.words[-1]['x1'] - L.words[0]['x0']
    return len(words) >= 12 and nums <= 1 and width > 0.55 * page_w


def find_tables_caption(pages, cfg):
    """Tables introduced by captions such as 'Table 3.2: ...' (above the table)."""
    cap_re, note_re = re.compile(cfg.get('caption_re', CAPTION_RE)), re.compile(NOTE_RE, re.I)
    skip = repeated_lines(pages)
    tables, current, seg = [], None, None
    for pno, lines, rects, (W, H), ruled in pages:
        used_ruled = set()
        seg = None
        prev_bottom = None
        for L in lines:
            txt = L.text.strip()
            if _norm(txt) in skip:
                continue
            m = cap_re.match(txt)
            if m:
                tid, ttl = m.group(1), (m.group(2) or '').strip()
                cont = re.search(r'\(?cont(?:inued|\'d|d)?\.?\)?', ttl, re.I)
                if current is not None and (tid == current.table_id) and (cont or current.title.startswith(ttl[:20])):
                    pass                                           # continuation of the same table
                else:
                    current = Table(tid, ttl, ttl, [])
                    tables.append(current)
                # a ruled grid right under the caption is read cell by cell
                below = [(i, r) for i, r in enumerate(ruled) if i not in used_ruled and -6 <= r['bbox'][1] - L.bottom < 70]
                if below:
                    i, r = min(below, key=lambda x: x[1]['bbox'][1])
                    used_ruled.add(i)
                    current.segments.append(_grid_segment(pno, current.title, r))
                    seg = None
                else:
                    seg = Segment(pno, current.title, [], rects)
                    current.segments.append(seg)
                prev_bottom = L.bottom
                continue
            # lines inside a ruled grid already captured are skipped
            if any(r['bbox'][1] - 2 <= L.top <= r['bbox'][3] + 2 for i, r in enumerate(ruled) if i in used_ruled):
                continue
            # a ruled grid at the top of a page with no caption continues the current table
            if current is not None and seg is None and ruled:
                top_grids = [(i, r) for i, r in enumerate(ruled) if i not in used_ruled and r['bbox'][1] < L.bottom + 5]
                if top_grids and current.segments and hasattr(current.segments[-1], 'grid') \
                        and current.segments[-1].page == pno - 1:
                    i, r = top_grids[0]
                    used_ruled.add(i)
                    current.segments.append(_grid_segment(pno, current.title, r))
                    continue
            if seg is None:
                continue
            if note_re.match(txt):
                seg.note = txt
                seg = None
                continue
            body_started = any(free_numbers(x, min(w['x0'] for w in x.words) - 20, cfg) for x in seg.lines)
            gap = L.top - (prev_bottom or L.top)
            if _is_prose(L, cfg, W) or (body_started and gap > 3.2 * (L.bottom - L.top) + 6):
                seg = None
                continue
            seg.lines.append(L)
            prev_bottom = L.bottom
    return tables


def find_tables_blocks(pages, cfg):
    """No captions: a table is a run of lines with free-standing numbers plus the header lines above it;
    its title is the nearest short bold line above."""
    skip = repeated_lines(pages)
    tables = []
    for pno, lines, rects, (W, H), ruled in pages:
        lines = [L for L in lines if _norm(L.text) not in skip]
        left = min([w['x0'] for L in lines for w in L.words] or [0])
        numeric = [len(free_numbers(L, left - 20, cfg)) >= 2 for L in lines]
        i, k = 0, 0
        while i < len(lines):
            if not numeric[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(lines) and (numeric[j + 1] or (j + 2 < len(lines) and numeric[j + 2] and not _is_prose(lines[j + 1], cfg, W))):
                j += 1
            if j - i + 1 >= 3:
                h = i
                while h > 0 and not _is_prose(lines[h - 1], cfg, W) and lines[h].top - lines[h - 1].bottom < 14 and i - h < 6:
                    cand = lines[h - 1]
                    if all(w['bold'] for w in cand.words) and len(phrases(cand.words, cfg['phrase_gap'])) == 1 \
                            and len(phrases(lines[h].words, cfg['phrase_gap'])) >= 2 and len(cand.text) > 25:
                        break                      # a one-phrase bold line above the header is the title
                    h -= 1
                title = ''
                for t in range(h - 1, max(-1, h - 4), -1):
                    if all(w['bold'] for w in lines[t].words) and len(lines[t].text) < 160:
                        title = lines[t].text.strip(); break
                k += 1
                tb = Table(f'p{pno}.{k}', title, title or f'Table on page {pno}', [])
                tb.segments.append(Segment(pno, tb.title, lines[h:j + 1], rects))
                tables.append(tb)
            i = j + 1
    return tables


def find_tables_ruled(pages, cfg):
    tables = []
    for pno, lines, rects, (W, H), ruled in pages:
        for k, r in enumerate(ruled, 1):
            above = [L for L in lines if L.bottom <= r['bbox'][1] and r['bbox'][1] - L.bottom < 40]
            title = above[-1].text.strip() if above else f'Table on page {pno}'
            tb = Table(f'p{pno}.{k}', title, title, [])
            tb.segments.append(_grid_segment(pno, title, r))
            tables.append(tb)
    return tables


def find_tables_any(pdf_path, cfg=CONFIG):
    mode = cfg.get('mode', 'numbered')
    if mode == 'numbered':
        return find_tables(pdf_path, cfg)
    pages = page_lines(pdf_path, cfg)
    return {'caption': find_tables_caption, 'blocks': find_tables_blocks, 'ruled': find_tables_ruled}[mode](pages, cfg)


def parse_grid(seg, cfg=CONFIG):
    """Ruled table already split into cells by pdfplumber -> same structure as parse_segment."""
    grid = [[(c or '').replace('\n', ' ').strip() for c in row] for row in seg.grid]
    ncol = max(len(r) for r in grid)
    grid = [r + [''] * (ncol - len(r)) for r in grid]
    def numeric_share(r):
        cells = [c for c in r[1:] if c]
        return sum(1 for c in cells if is_num(c.replace(' ', ''))) / max(1, len(cells))
    k = next((i for i, r in enumerate(grid) if numeric_share(r) >= 0.5 and any(r[1:])), len(grid))
    header = grid[:k]
    # merged header cells come back empty: carry the label to the right (and down for the stub)
    filled = []
    for r in header:
        out, last = [], ''
        for j, c in enumerate(r):
            if c:
                last = c
            out.append(c if c or j == 0 else last)
        filled.append(out)
    names = []
    for j in range(1, ncol):
        parts = []
        for r in filled:
            if r[j] and (not parts or parts[-1] != r[j]):
                parts.append(r[j])
        names.append(' > '.join(parts) or f'col{j}')
    seen = {}
    for i, n in enumerate(names):
        seen[n] = seen.get(n, 0) + 1
        if seen[n] > 1:
            names[i] = f'{n} ({seen[n]})'
    stub_name = ' '.join(r[0] for r in header if r[0]) or 'Row'
    rows, group = [], None
    for r in grid[k:]:
        lab = r[0]
        cells = {j - 1: r[j].replace(' ', '') for j in range(1, ncol) if r[j] and is_num(r[j].replace(' ', ''))}
        if not cells:
            if lab:
                group = lab
            continue
        rows.append(dict(group=group, row_label=lab, page=seg.page, cells=cells))
    return dict(stub_name=stub_name, columns=names, anchors=[], align='grid', rows=rows, header_text=[' | '.join(r) for r in header])


# ----------------------------------------------------------------------------------
# Batch runner: a file or a whole folder
# ----------------------------------------------------------------------------------
def run_folder(path, out_dir='output', mode='auto', cfg_overrides=None, export_files=True, verbose=True):
    """Extract every PDF in `path` (or just `path` if it is a file). Each file gets its own
    configuration (auto-detected unless mode is given) and its own output sub-folder.
    Returns {file_stem: res}."""
    import glob
    import os
    files = [path] if path.lower().endswith('.pdf') else sorted(glob.glob(os.path.join(path, '*.pdf')))
    results, summary = {}, []
    for f in files:
        stem = os.path.splitext(os.path.basename(f))[0]
        cfg = auto_config(f, verbose=False) if mode == 'auto' else dict(CONFIG, mode=mode)
        cfg.update(cfg_overrides or {})
        if cfg['mode'] == 'ocr-needed':
            summary.append(dict(file=stem, mode='ocr-needed', tables=0, values=0, checks_passed=None))
            continue
        try:
            res = run(f, cfg, verbose=False)
        except ValueError:
            summary.append(dict(file=stem, mode=cfg['mode'], tables=0, values=0, checks_passed=None))
            continue
        res['config'] = cfg
        results[stem] = res
        if export_files:
            export(res, os.path.join(out_dir, stem), stem, source_name=os.path.basename(f))
        q = res['qc']
        summary.append(dict(file=stem, mode=cfg['mode'], tables=len(res['catalogue']), values=len(res['long']),
                            checks_passed=f"{int(q['ok'].sum())}/{len(q)}",
                            completeness=f"{int(q[q.check == 'completeness']['ok'].sum())}/{int((q.check == 'completeness').sum())}"))
        if verbose:
            print(summary[-1])
    return results, pd.DataFrame(summary)
