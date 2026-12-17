"""Conservative, bounded numeric PDF table evidence from literal layout lines.

This is not OCR or general table understanding. The reader never invents text,
fills missing cells, or crosses a page boundary. An ambiguous match abstains.
"""
from collections import Counter
from dataclasses import dataclass
import re

from src.hybrid import alias_key, tokens

_CAPTION = re.compile(r"^\s*Table\s+(\d{1,3}[a-z]?)\s*[:.]?\s+\S", re.I)
_REF = re.compile(r"\btable\s+(\d{1,3}[a-z]?)\b|表\s*(\d{1,3}[a-z]?)\b", re.I)
_VALUE = re.compile(r"(?:[+\-−]?\d[\d,.]*(?:\s*(?:[%kmbKMB]))?|[-–—])")
_METRIC = re.compile(r"\b(?:score|rate|accuracy|recall|precision|percentage|value|count|number|how many|how much|"
                     r"exact[- ]match|F1|BLEU|ROUGE)\b|得分|分数|准确率|数值|多少|命中率", re.I)
_EXACT_METRIC = {
    "exact match": r"\b(?:exact match|em)\b",
    "precision": r"\bprecision\b",
    "recall": r"\brecall\b",
    "f1": r"\bf1\b",
    "bleu": r"\bbleu\b",
    "rouge": r"\brouge\b",
}
_QUOTED = re.compile(r'["“]([^"”]{2,100})["”]')
_COMMON = set("model method setting setup reported score rate metric table performance result compare benchmark "
              "pre training retrieval corpus text exact match use both respectively corresponding "
              "experimental experiment paper evaluation according value condition mean dataset row".split())


def table_name(query):
    names = {next(x for x in m.groups() if x).casefold() for m in _REF.finditer(query)}
    return next(iter(names)) if len(names) == 1 else None


def contains_table_caption(text, name):
    return any(m[1].casefold()==name for line in text.splitlines() if (m:=_CAPTION.match(line)))


def asks_table_value(query):
    return table_name(query) is not None and bool(_METRIC.search(query))


def _cells(line):
    return [(m.group().strip(), (m.start() + m.end() - 1) / 2)
            for m in re.finditer(r"\S+(?:[ \t]\S+)*", line.rstrip())]


def _row(line):
    # Cell boundaries come only from layout gaps, not spaces inside labels.
    cells = _cells(line)
    tail = []
    for value, at in reversed(cells):
        if not _VALUE.fullmatch(value):
            break
        tail.append((value, at))
    if len(tail) < 2 or not (cells and any(ch.isalpha() for ch in cells[0][0])):
        return ()
    return tuple(reversed(tail))


def layout_grids(layout):
    """Yield the original caption/header/body lines for simple numbered grids."""
    lines = layout.splitlines()
    captions = [(i, m[1].casefold()) for i, line in enumerate(lines) if (m := _CAPTION.match(line))]
    numeric = [i for i, line in enumerate(lines) if _row(line)]
    groups = []
    for i in numeric:
        if (not groups or i - groups[-1][-1] > 4
                or any(groups[-1][-1] < j < i for j, _ in captions)):
            groups.append([])
        groups[-1].append(i)
    for gi, group in enumerate(groups):
        if len(group) < 2:
            continue
        lo, hi = group[0], group[-1]
        near = [(min(abs(i-lo),abs(i-hi)), i, name) for i, name in captions
                if lo-10 <= i < lo or hi < i <= hi+5]
        if not near:
            continue
        _, ci, name = min(near,key=lambda value:(value[1]>hi,value[0]))
        # Keep captions/headers exactly as seen. Never mix in a prior table.
        boundary = max((i for i, _ in captions if i < lo), default=-1)
        if ci > hi:
            boundary = max(boundary, (groups[gi-1][-1] if gi else -1))
        header_bound = max(boundary+1, lo-4)
        head = [(i, line) for i, line in enumerate(lines[header_bound:lo], header_bound)
                if line.strip() and len(_cells(line)) >= 2]
        if not head:
            continue
        # The snippet retains row ordering, raw spacing and multi-line heading.
        selected = {i:lines[i] for i in range(lo,hi+1) if lines[i].strip()}
        selected.update(head)
        selected[ci] = lines[ci]
        if ci < lo:
            for i in range(ci+1, min(header_bound,ci+4)):
                if lines[i].strip():
                    selected[i] = lines[i]
        body = "\n".join(selected[i] for i in sorted(selected))
        if len(body) <= 5200:
            yield name, body


@dataclass(frozen=True)
class TableMatch:
    score: int
    value: str
    quotes: tuple[str, ...]


def _column_match(query, column):
    key = alias_key(column)
    canonical = alias_key(query)
    if not key or key in _COMMON or not key[0].isalpha() or key in {"name","type","input","output"}:
        return 0
    if re.search(r"(?<!\w)"+re.escape(key)+r"(?!\w)",canonical):
        return 3 if len(key) > 2 else 2
    # Match a short printed heading to the initials of a phrase in the question.
    # This never derives a value, only aligns an already printed header.
    if re.fullmatch(r"[A-Z]{2,5}",column):
        return 2 if any("".join(w[0] for w in parts) == key
                        for parts in (canonical.split()[i:i+len(key)]
                                      for i in range(len(canonical.split())-len(key)+1))
                        if all(len(w)>2 and w not in _COMMON for w in parts)) else 0
    return 0


def _row_keywords(query, row, row_values, header):
    body = row[:max(0,int(row_values[0][1])-len(row_values[0][0])//2)].strip()
    query_terms = set(tokens(query)) - _COMMON - set(tokens(header))
    words = Counter(tokens(body))
    hits = query_terms & words.keys()
    if not hits:
        return 0
    # Direction, exclusions and quoted row names must be supported by this row.
    for phrase in _QUOTED.findall(query):
        if alias_key(phrase) not in alias_key(row) and alias_key(phrase) not in alias_key(header):
            return 0
    if re.search(r"\b(?:without|excluding|except)\b",query,re.I) and not re.search(
            r"\b(?:without|excluding|except)\b",body,re.I):
        return 0
    # A named input shared by *both* columns must be explicitly present twice.
    if re.search(r"\b(?:both|same)\b",query,re.I):
        if not any(words[t]>=2 for t in hits):
            return 0
    return len(hits) + 2*sum(words[t]>=2 for t in hits)



def _layered_column(proposals, metric_rows, requested):
    """Align a requested metric to a *separate* grouping header conservatively.

    A heading that spans several metric columns cannot itself decide a value.
    When two candidates under that heading report the same metric, abstain.
    """
    if len(metric_rows)!=1 or len(requested)!=1:
        return None
    metric_header, metric_cells = metric_rows[0]
    pattern = _EXACT_METRIC[requested[0]]
    matching = [(i,pos) for i,(name,pos) in enumerate(metric_cells) if re.fullmatch(pattern,alias_key(name))]
    if not matching:
        return None
    candidates = []
    for (group,x),(confidence,header) in proposals.items():
        if header==metric_header:
            continue
        groups = [(name,at) for name,at in _cells(header) if alias_key(name) not in {"model","name","type","method"}]
        if len(groups)<2:
            continue
        gaps = [b[1]-a[1] for a,b in zip(metric_cells,metric_cells[1:])]
        tolerance = sorted(gaps)[len(gaps)//2]
        for slot,pos in matching:
            distances = sorted((abs(at-pos),name) for name,at in groups)
            if (distances[0][1]==group and distances[0][0]<=tolerance
                    and distances[1][0]-distances[0][0]>=3):
                candidates.append((confidence,header,metric_header,slot))
    return candidates[0] if len(set(candidates))==1 else None

def match_grid(query, contents):
    """Return one uniquely matched printed column and row, never a guess."""
    canonical, printed = alias_key(query), alias_key(contents)
    requested = [metric for metric,pattern in _EXACT_METRIC.items() if re.search(pattern,canonical)]
    if len(requested)>1 or any(not re.search(_EXACT_METRIC[metric],printed) for metric in requested):
        return None
    lines = contents.splitlines()
    cap = [line for line in lines if _CAPTION.match(line)]
    if not cap or not any(_CAPTION.match(line)[1].casefold()==table_name(query) for line in cap):
        return None
    ranked_rows = [(i,line,parsed) for i,line in enumerate(lines) if (parsed:=_row(line))]
    if len(ranked_rows) < 2:
        return None
    first = ranked_rows[0][0]
    proposed_cols = {}
    for header in lines[:first]:
        if _CAPTION.match(header) or len(_cells(header)) < 2:
            continue
        for found, pos in _cells(header):
            confidence = _column_match(query,found)
            if confidence:
                proposed_cols[(found,pos)] = (confidence,header)
    if not proposed_cols:
        return None
    # Layout extraction may shift a whole row horizontally (different font
    # widths). Determine the column's ordinal from an unshifted, well-aligned
    # reference row and require exactly the same number of explicit cell slots.
    # A missing dash stays a slot and cannot be returned as a value.
    widths = Counter(len(values) for _,_,values in ranked_rows)
    common = widths.most_common()
    if len(common)>1 and common[0][1]==common[1][1]:
        return None
    width = common[0][0]
    head_lines = [line for line in lines[:first] if not _CAPTION.match(line)]
    metric_rows = []
    for line in head_lines:
        cells = _cells(line)
        if len(cells)==width and all(any(re.fullmatch(pattern,alias_key(val))
                                        for pattern in _EXACT_METRIC.values()) for val,_ in cells):
            metric_rows.append((line,cells))
    layered = _layered_column(proposed_cols,metric_rows,requested)
    if metric_rows and layered is None:
        return None
    aligned = []
    for (column,pos),(confidence,header) in proposed_cols.items():
        fits = []
        for _,_,values in ranked_rows[:4]:
            if len(values)!=width:
                continue
            hits = sorted((abs(pos-at),i) for i,(_,at) in enumerate(values))
            if hits[0][0]<=4 and hits[1][0]-hits[0][0]>=4:
                contact = sum(min(abs(center-at) for _,at in values)<=5
                              for _,center in _cells(header) if center>=values[0][1]-5)
                if contact>=2:
                    fits.append((-contact,hits[0][0],hits[0][1]))
        fits.sort()
        if fits and not (len(fits)>1 and fits[0][:2]==fits[1][:2] and fits[0][2]!=fits[1][2]):
            aligned.append((confidence,column,header,fits[0][2]))
    aligned.sort(reverse=True)
    if layered:
        confidence,header,metric_header,slot = layered
    elif (aligned and (len(aligned)==1 or aligned[0][0]>aligned[1][0])):
        confidence, _, header, slot = aligned[0]
        metric_header = ""
    else:
        return None
    candidates = []
    for _, row, values in ranked_rows:
        score = _row_keywords(query,row,values,header)
        if score:
            numeric = values[slot][0] if len(values)==width else ""
            candidates.append((score+confidence,numeric, row))
    candidates.sort(key=lambda result:-result[0])
    if not candidates or (len(candidates)>1 and candidates[0][0]==candidates[1][0]):
        return None
    score,numeric,row = candidates[0]
    if not re.search(r"\d",numeric):
        return None
    return TableMatch(score,numeric,tuple(" ".join(line.split())
                                         for line in (header,metric_header,row) if line))
