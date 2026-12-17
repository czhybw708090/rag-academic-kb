"""Conservative retrieval planning and evidence validation; no provider I/O."""
import json
import re

_FOLLOWUP_ZH = re.compile(
    r"^(?:(?:那(?:么)?|然后|所以|另外)[，、, ]*)?"
    r"(?:它(?:们)?(?=的|要|会|是|还|能|可|有|需|在|为|怎么|如何|何时|什么时候|多久|多少|呢|[？?]|$)"
    r"|(?:这个|那个|上述|前面那个|该|其)(?:方案|文档|记录|方法|模型|文件|结果|表格|论文|研究)?"
    r"(?=的|要|会|是|还|能|可|有|需|在|为|怎么|如何|何时|什么时候|多久|多少|呢|[？?]|$))"
)
_FOLLOWUP_ZH_SHORT = re.compile(
    r"^(?:那(?:么)?[，、, ]*)?(?:要?多久|要?多少|怎么做|为什么|怎么办|什么时候|有依据吗|还有吗|再举个例子)"
    r"[呢吗啊]?[？?。.!！]*$"
)
_FOLLOWUP_EN = re.compile(
    r"^(?:(?:and|so)\s+)?(?:(?:what|how) about (?:it|them|that)\b|"
    r"(?:what|when|where|why|which|how(?:\s+(?:long|much|many|often))?)\s+"
    r"(?:(?:model parameters|parameters|training examples|examples|tokens|passages|documents|days)\s+)?"
    r"(?:does|did|do|is|was|were|are|can|could|will|would|should|has|have)\s+"
    r"(?:it|they|that|those)\b)",
    re.IGNORECASE,
)
_FOLLOWUP_EN_SHORT = re.compile(
    r"^(?:(?:and|so)\s+)?(?:how long|how many|how much|why|when|what next|any evidence)[?!. ]*$",
    re.IGNORECASE,
)
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_HAN = re.compile(r"[\u3400-\u9fff]+")
_IGNORE_EN = set(
    "the a an and are as at be been but by can could did do does for from had has have how i in "
    "is it its me of on or please should so than that them then there these they this to was were "
    "what when where which who why will with would you your long much many often".split()
)
_IGNORE_ZH = re.compile(
    r"请问|告诉我|帮我|是什么|为什么|什么时候|怎么|如何|多少|多久|能否|是否|什么|哪些|哪种|"
    r"那个|这个|上述|前面|它们|它|其|该|的|了|吗|呢|啊"
)
MAX_MODEL_CHARS = 10000
_SENTENCE_BREAK = re.compile(r"(?<=[。！？])\s*|(?<=[.?!])\s+|\n+")
_ABBREVIATION = re.compile(r"\b(?:Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.$", re.I)


def _literal_units(display):
    start = 0
    for boundary in _SENTENCE_BREAK.finditer(display):
        # A printed month abbreviation is part of the same original date.
        if (_ABBREVIATION.search(display[start:boundary.start()]) and
                re.match(r"\d", display[boundary.end():])):
            continue
        yield display[start:boundary.start()]
        start = boundary.end()
    yield display[start:]


def looks_like_followup(query: str) -> bool:
    text = query.strip()
    return bool(text and len(text) <= 160 and any(pattern.search(text) for pattern in (
        _FOLLOWUP_ZH, _FOLLOWUP_ZH_SHORT, _FOLLOWUP_EN, _FOLLOWUP_EN_SHORT
    )))


def normalize_quote(text: str) -> str:
    return " ".join(text.split())


def retrieval_plan(query, chat_history, window):
    """Use only the current session's last explicit question for elliptical requests."""
    if not chat_history or window <= 0 or not looks_like_followup(query):
        return query, []
    recent = chat_history[-window:]
    for i in range(len(recent) - 1, -1, -1):
        previous_question = recent[i][0].strip()
        if previous_question and not looks_like_followup(previous_question):
            anchor = normalize_quote(previous_question)[:400]
            return f"{anchor}\n{query}", recent[i:]
    # No topic in the permitted window. Do not guess from another session.
    return query, []


def quote_candidates(content: str, *, is_pdf: bool) -> frozenset[str]:
    """Accept whole visible sentence/line units or whole short paragraphs."""
    result = set()
    for para in re.split(r"\n\s*\n", content):
        display = normalize_quote(para) if is_pdf else para
        for unit in (para, *_literal_units(display)):
            normalized = normalize_quote(unit)
            if 3 <= len(normalized) <= 800 and any(ch.isalpha() for ch in normalized):
                result.add(normalized)
    return frozenset(result)


def _terms(text: str) -> tuple[set[str], set[str]]:
    words = set()
    for match in _WORD.finditer(_HAN.sub(" ", text.casefold())):
        term = match.group()
        if len(term) >= 3 and term not in _IGNORE_EN:
            words.add(term[:-1] if len(term) > 4 and term.endswith("s") else term)
    han = set()
    for run in _HAN.findall(_IGNORE_ZH.sub(" ", text)):
        han.update(run[i:i + 2] for i in range(len(run) - 1))
    return words, han


def _shares_topic(query_terms, quote: str) -> bool:
    quote_words, quote_han = _terms(quote)
    words, han = query_terms
    # This gate screens clear off-topic same-language excerpts, not translations.
    comparable = bool((words and quote_words) or (han and quote_han))
    return not comparable or bool(words & quote_words or han & quote_han)


_LATENCY_QUESTION = re.compile(r"\b(?:latency|milliseconds?|response time)\b|毫秒|耗时|延迟", re.I)
_QUESTION_DURATION = re.compile(r"\bhow long\b|保存.{0,3}多久|多少天|保留.{0,3}多久|几天", re.I)
_DATE_QUESTION = re.compile(r"\b(?:which date|what date|which month|what month|which year|what year|when was)\b|哪年|哪月|日期", re.I)
_PERCENT_QUESTION = re.compile(r"\b(?:accuracy|precision|recall|percentage|percent|exact match)\b|准确率|召回率|百分之", re.I)
_COUNT_QUESTION = re.compile(r"\bhow many\b|多少[个篇件词项次份]|几个|几篇|几词|几项", re.I)
_NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_MONTH_YEAR = (r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
               r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?"
               r"\s+(?:\d{1,2}(?:st|nd|rd|th)?[,\s]+)?(?:19|20)\d{2}\b")
_UNIT = {
    "time": r"(?:ms|milliseconds?|sec(?:ond)?s?|minutes?|hours?|days?|weeks?|months?|years?)\b|毫秒|秒|分钟|小时|天|周|月|年",
    "milliseconds": r"(?:ms|milliseconds?)\b|毫秒",
    "count": r"(?:[kmb]\b|million\b|billion\b|trillion\b|words?\b|parameters?\b|passages?\b|"
             r"documents?\b|chunks?\b|word\s*pieces?\b|tokens?\b|examples?\b|pairs?\b|"
             r"samples?\b|training\s+instances?\b)|万|亿|个|天|篇|对|词|块|条|参数",
}
_HARD_ABBR = re.compile(r"\b(?:[A-Z]{2,}(?:[\s-]+[A-Z]{2,})+|[A-Z]{1,6}\d{1,5}[A-Z]{0,3})\b")


def _has_unit(text, kind):
    return bool(re.search(rf"(?<![\d.]){_NUMBER}\s*(?:{_UNIT[kind]})", text, re.I))


def _required_abbreviations(query, scope):
    from src.hybrid import alias_key
    aliases = {term for a in (() if scope is None else scope.aliases) for term in a.split()}
    for match in _HARD_ABBR.finditer(query):
        phrase = alias_key(match.group())
        if not phrase or set(phrase.split()) & aliases or phrase in {"pdf", "rag api"}:
            continue
        yield phrase


_PARAMETER_QUERY = re.compile(r"\bparameters?\b(?=.{0,30}\b(?:count|size))|"
                              r"\b(?:how many|count|number).{0,30}\bparameters?\b|参数量|多少参数", re.I)
_BASE_SIZE_QUERY = re.compile(r"\b(?:model sizes?|sizes? of (?:the )?models?)\b|模型规模|模型尺寸", re.I)
_GPU_QUERY = re.compile(r"\b(?:gpu|graphics card)\b.{0,30}\b(?:memory|vram)\b|gpu.{0,8}显存", re.I)
_DATE_DETAIL = re.compile(r"\b(?:month and year|year and month|dump date|release date|full date)\b|年月|具体日期", re.I)
_DOC_COUNT = re.compile(r"\bhow many\s+(?:\w+\s+){0,3}documents\b|多少(?:份|篇)?文档", re.I)
_MODEL_SCALE = re.compile(r"(?<![\w.])" + _NUMBER + r"\s*(?:[kmbt]\b|million\b|billion\b|trillion\b)", re.I)
_DOCUMENT_COUNT = re.compile(r"(?<![\w.])"+_NUMBER+r"\s*(?:[kmbt]\b|million\b|billion\b|trillion\b)?\s+"
                             r"(?:\w+\s+){0,1}documents\b|\d+(?:\.\d+)?\s*(?:万|亿)?\s*(?:份|篇)?文档", re.I)
_PARAMETERS = re.compile(r"\bparameters?\b|参数", re.I)
_MEMORY_QUANTITY = re.compile(r"(?<!\w)"+_NUMBER+r"\s*(?:[kmgt]i?b)\b", re.I)
_CARD_LABEL = re.compile(r"\b(?=[A-Z0-9-]{2,14}\b)[A-Z]+[0-9][A-Z0-9-]*\b")
_QUANTIFIER = re.compile(r"\b(?:both|base and large|respectively|each)\b|分别|两种", re.I)


def query_shape(query):
    if _GPU_QUERY.search(query):
        return "memory"
    if _PARAMETER_QUERY.search(query):
        return "parameters"
    if _BASE_SIZE_QUERY.search(query):
        return "size"
    if _DOC_COUNT.search(query):
        return "documents"
    if (_DATE_QUESTION.search(query) or _DATE_DETAIL.search(query)) and not re.search(
            r"\b(?:which|what) year\b|哪年",query,re.I):
        return "date"
    return None


def evidence_focus(query, excerpt, mode):
    """High-precision type cue; only these shapes get local evidence fallback."""
    phrase = re.sub(r"(?<=[A-Za-z])-\s+(?=[a-z])", "", excerpt)
    if mode in {"parameters", "size"}:
        amounts = _MODEL_SCALE.findall(phrase)
        if mode == "parameters" and not _PARAMETERS.search(phrase):
            return False
        if mode == "size" and not re.search(r"\b(?:base|model|generator|architecture|parameter)\b|模型",phrase,re.I):
            return False
        if not amounts or (_QUANTIFIER.search(query) and len(set(a.casefold() for a in amounts))<2):
            return False
        for required in ("generator", "base", "large"):
            if re.search(rf"\b{required}\b", query,re.I) and not re.search(rf"\b{required}\b",phrase,re.I):
                return False
    if mode == "memory":
        memory = _MEMORY_QUANTITY.search(phrase)
        if not memory or not _CARD_LABEL.search(phrase[:memory.start()]):
            return False
    if mode == "documents" and not _DOCUMENT_COUNT.search(phrase):
        return False
    if mode == "date":
        if not re.search(_MONTH_YEAR+r"|\b(?:19|20)\d{2}[–-]\d{1,2}(?:[–-]\d{1,2})?\b|(?:19|20)\d{2}年\d{1,2}月",phrase,re.I):
            return False
        if re.search(r"\b(?:dump|release|full) date\b|具体日期",query,re.I) and not re.search(
            r"\b[A-Z][a-z]+\.?\s+\d{1,2},?\s+(?:19|20)\d{2}\b|\b(?:19|20)\d{2}-\d{1,2}-\d{1,2}\b", phrase, re.I):
            return False
    if mode in {"documents","date"} and re.search(r"\bwikipedia\b",query,re.I) and not re.search(r"\bwikipedia\b",phrase,re.I):
        return False
    return True


def _best_specific_quote(source, query, scope, mode):
    from src.hybrid import tokens
    if source.get("_table"):
        return None  # Grid rows need explicit column alignment, not prose rules.
    qwords = set(tokens(query))
    ranked = []
    for quote in source["_quotes"]:
        if (_shares_topic(_terms(query),quote) and evidence_focus(query,quote,mode)
                and _evidence_has_required_shape(query,quote,source,scope)):
            exact = set(tokens(quote))
            ranked.append((len(qwords & exact), -len(quote), quote))
    return max(ranked, default=None)


def complete_specific_evidence(query, sources, scope, picked):
    """Find one type-checked literal source per named paper if the model misses it."""
    mode = query_shape(query)
    if not sources or not mode or scope is None or not scope.ids:
        return picked
    per_doc = {src.get("document_id"): (src, quote) for src,quote in reversed(picked)}
    for identity in scope.ids:
        if identity in per_doc:
            continue
        candidates = []
        for source in sources:
            if source.get("document_id")==identity and (rank:=_best_specific_quote(source,query,scope,mode)):
                candidates.append((rank,-source["index"],source))
        if not candidates:
            return []
        best, _, source = max(candidates, key=lambda x:(x[0],x[1]))
        per_doc[identity] = source,best[-1]
    return [per_doc[i] for i in scope.ids]


def prioritize_typed_evidence(docs, query, scope):
    """Keep ambiguous queries in the normal rank; promote one well-typed chunk per named source."""
    from src.pdf_grid import asks_table_value, contains_table_caption, match_grid, table_name
    if asks_table_value(query):
        name = table_name(query)
        grids = [d for d in docs if d.metadata.get("table_number")==name]
        winner = [(m.score,d) for d in grids if (m:=match_grid(query,d.page_content))]
        winner.sort(key=lambda t:-t[0])
        if len(winner)==1 or (len(winner)>1 and winner[0][0]>winner[1][0]):
            return [winner[0][1]]+[d for d in docs if d is not winner[0][1]]
        return docs
    name = table_name(query)
    if name and scope.ids:
        with_caption = [doc for doc in docs if contains_table_caption(doc.page_content,name)]
        if with_caption:
            # At least one real numbered-table caption; prose mentions do not
            # establish the location of that table.
            return with_caption[:1]+[d for d in docs if d is not with_caption[0]]
    mode = query_shape(query)
    if not mode or not scope.ids:
        return docs
    head = []
    for identity in scope.ids:
        for doc in docs:
            if (doc.metadata.get("document_id") != identity or
                    doc.metadata.get("evidence_kind") in {"pdf_table","pdf_table_grid"}):
                continue
            if any(evidence_focus(query,unit,mode) for unit in quote_candidates(doc.page_content,is_pdf=True)):
                head.append(doc)
                break
    return head+[d for d in docs if all(d is not h for h in head)]



_SETUP = re.compile(r"\b(?:using|with|under|via)\s+(?:(?:a|an|the)\s+)?"
                    r"(?P<label>[A-Za-z0-9][A-Za-z0-9/-]*(?:\s+[A-Za-z0-9][A-Za-z0-9/-]*){0,3}?)"
                    r"\s+(?:retriever|optimizer|kernel)\b",re.I)


def _named_setups(query):
    from src.hybrid import alias_key
    generic = {"same","specified","original","default","different","that","this","trained","the","its"}
    for m in _SETUP.finditer(query):
        label = alias_key(m["label"])
        if label and not set(label.split()) <= generic:
            yield label

def _evidence_has_required_shape(query, excerpt, src, scope):
    """Match observable metrics/qualifiers, not general semantic truth."""
    from src.hybrid import alias_key
    from src.pdf_grid import contains_table_caption, table_name
    if (name:=table_name(query)) and not contains_table_caption(src.get("_context") or excerpt,name):
        return False
    mode = query_shape(query)
    if mode and not evidence_focus(query, excerpt, mode):
        return False
    supporting = alias_key(src.get("_context") or excerpt)
    shown = alias_key(excerpt)
    # A generic metric number is not evidence for a specifically named setup.
    if any(not re.search(r"(?<!\w)"+re.escape(label)+r"(?!\w)",shown) for label in _named_setups(query)):
        return False
    # Named exact identifiers may sit on the header or adjoining source lines,
    # but not in an unrelated document or an earlier chat response.
    for phrase in _required_abbreviations(query, scope):
        if not re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", supporting):
            return False
    if _LATENCY_QUESTION.search(query):
        units = "milliseconds" if re.search(r"\bmilliseconds?\b|毫秒", query, re.I) else "time"
        if not _has_unit(excerpt, units):
            return False
    if _QUESTION_DURATION.search(query) and not _has_unit(excerpt, "time"):
        return False
    if _DATE_QUESTION.search(query) and not re.search(
            _MONTH_YEAR + r"|\b(?:19|20)\d{2}[–-]\d{1,2}(?:[–-]\d{1,2})?\b|(?:19|20)\d{2}年\d{1,2}月",
            excerpt, re.I):
        if not re.search(r"\bwhich year\b|\bwhat year\b|哪年",query,re.I) or not re.search(r"(?:19|20)\d{2}",excerpt):
            return False
    if _PERCENT_QUESTION.search(query):
        percentage = re.search(rf"{_NUMBER}\s*(?:%|percent\b)", excerpt, re.I)
        # A numeric row can omit the percent symbols but must still be a grid.
        table_row = src.get("_table") and len(re.findall(r"(?<!\w)\d+\.\d+(?!\w)",excerpt)) >= 2
        if not percentage and not table_row:
            return False
    if _COUNT_QUESTION.search(query) and not any((_LATENCY_QUESTION.search(query),
                                                  _QUESTION_DURATION.search(query),
                                                  _PERCENT_QUESTION.search(query))):
        if not _has_unit(excerpt, "count") and not src.get("_table"):
            return False
    return True



def validate_quotes(raw: str, sources_meta, retrieval_query: str, *, scope=None):
    """Treat model output as untrusted selections, never as an answer to render."""
    if len(raw) > MAX_MODEL_CHARS:
        return []
    raw = raw.strip()
    fenced = re.fullmatch(r"\x60{3}(?:json)?\s*(.*?)\s*\x60{3}", raw, re.IGNORECASE | re.DOTALL)
    if fenced:
        raw = fenced.group(1)
    try:
        payload = json.loads(raw)
    except (ValueError, RecursionError):
        return []
    if not isinstance(payload, dict) or set(payload) != {"evidence"}:
        return []
    picks = payload["evidence"]
    if not isinstance(picks, list) or len(picks) > 12:
        return []
    sources = {src["index"]: src for src in sources_meta}
    query_terms = _terms(retrieval_query)
    results, seen = [], set()
    for pick in picks:
        if not isinstance(pick, dict) or set(pick) != {"source", "quote"}:
            continue
        index, quote = pick["source"], pick["quote"]
        if type(index) is not int or index not in sources or not isinstance(quote, str):
            continue
        quote = normalize_quote(quote)
        src = sources[index]
        # Render the exact normalized text from the source, not a free-form claim.
        if (quote in seen or quote not in src["_quotes"] or not _shares_topic(query_terms, quote)
                or not _evidence_has_required_shape(retrieval_query, quote, src, scope)):
            continue
        seen.add(quote)
        results.append((src, quote))
        if len(results) >= 4:
            break
    expected = set(() if scope is None else scope.ids)
    cited = {src.get("document_id") for src, _ in results}
    if not results or (expected and not expected <= cited):
        results = complete_specific_evidence(retrieval_query, sources_meta, scope, results)
    # This invariant is independent of the model and of the numeric fallback.
    return results if expected <= {src.get("document_id") for src,_ in results} else []
