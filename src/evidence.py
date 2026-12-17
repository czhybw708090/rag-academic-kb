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
        for unit in (para, *_SENTENCE_BREAK.split(display)):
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


def _evidence_has_required_shape(query, excerpt, src, scope):
    """Match observable metrics/qualifiers, not general semantic truth."""
    from src.hybrid import alias_key
    shown = alias_key(excerpt)
    supporting = alias_key(src.get("_context") or excerpt)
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
    if expected and not expected <= cited:
        return []  # Do not present an incomplete comparison as answered.
    return results
