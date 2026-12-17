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


def validate_quotes(raw: str, sources_meta, retrieval_query: str):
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
        if quote in seen or quote not in src["_quotes"] or not _shares_topic(query_terms, quote):
            continue
        seen.add(quote)
        results.append((src, quote))
        if len(results) >= 4:
            break
    return results
