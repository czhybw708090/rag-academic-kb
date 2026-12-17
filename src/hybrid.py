"""Local title-aware sparse/dense retrieval; no third-party service or new data store."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import math
from pathlib import Path
import re
import unicodedata

from langchain_core.documents import Document

_STOP = set("a an and are as at be both by can could did do does for from had has have how in is it its me "
            "of on or that the their them these they this to was were what when where which who with would "
            "paper article report uses used use how many much please compare comparison original exact "
            "study authors describe according retriev retrieval".split())
_HAN = re.compile(r"[\u3400-\u9fff]+")
_LATIN = re.compile(r"[^\W_]+", re.UNICODE)
_WORDS = re.compile(r"[\w]+", re.UNICODE)
_PUBLISHER = re.compile(r"^(published as|proceedings of|arxiv:|anonymous authors|under review|copyright|submitted)", re.I)
_METHOD = re.compile(
    r"\b(?i:we (?:introduce|present|propose|call|name|refer to (?:it|our (?:model|method|approach|system)) as)|dubbed|named)\s+(?i:the\s+)?"
    r"([A-Z][A-Z\d\-]{2,}|[A-Z][A-Za-z0-9]+(?:-[a-zA-Z][A-Za-z0-9]*){1,4})\b"
)
_EXPANSION = re.compile(r"\b((?:[A-Z][a-z]+[\s-]+){1,6}[A-Z][a-z]+)\s*\(([A-Z][A-Za-z0-9]{2,12})\)")


def normal(text):
    return unicodedata.normalize("NFKC", text).replace("\u00ad", "").replace("\u2212", "-")


def tokens(text):
    value = re.sub(r"(?<=[A-Za-z]{2})-\s+(?=[a-z])", "", normal(text)).casefold()
    output = [x[:-1] if len(x) > 4 and x.endswith("s") else x
              for x in _LATIN.findall(_HAN.sub(" ", value))
              if len(x) >= 2 and x not in _STOP]
    for sequence in _HAN.findall(value):
        output.extend(sequence[n:n + 2] for n in range(len(sequence) - 1))
    return output


def alias_key(text):
    return " ".join(_WORDS.findall(normal(text).casefold()))


def paper_aliases(filename, metadata_title, first_page, *, introduction=""):
    """Use title lines, common title-acronym formation and locally declared method names."""
    if not first_page.strip():
        return ()
    raw_title = str(metadata_title or "").strip()
    if (len(raw_title) > 180 or len(raw_title.split()) < 2
            or re.search(r"\.(?:pdf|tex|docx?)$", raw_title, re.I)
            or re.search(r"\b(?:microsoft word|untitled|paper id)\b", raw_title, re.I)):
        raw_title = ""
    if not raw_title:
        close = []
        for line in first_page[:1100].splitlines():
            line = line.strip()
            if not line or _PUBLISHER.search(line) or len(line) < 8:
                continue
            if re.search(r"(@|\babstract\b|^\W*\d)", line, re.I):
                break
            if len(close) == 2 or (close and re.search(r"(\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){2,}\b.*[†‡*]|(?:[A-Z]\.\s*){2,})", line)):
                break
            close.append(line)
        raw_title = " ".join(close)[:170]
    options = set()
    if raw_title:
        chunks = re.split(r"[:\n]", raw_title, maxsplit=1)
        title = chunks[0]
        if len(chunks) == 2 and len(alias_key(title).split()) <= 3:
            options.add(alias_key(title))
        initial_phrase = re.split(r"\b(?:for|with|via|using|from|on|by|in|of|through|towards?)\b", title, maxsplit=1, flags=re.I)[0].strip()
        names = _WORDS.findall(initial_phrase)
        if len(names) >= 2:
            options.add(alias_key(initial_phrase))
        if 3 <= len(names) <= 6:
            options.add("".join(word[0].lower() for word in names))
        options.add(alias_key(raw_title))
    for match in _EXPANSION.finditer(first_page[:5500]):
        name, short = match.groups()
        if "".join(w[0].lower() for w in _WORDS.findall(name)) == short.lower():
            if raw_title and (set(tokens(name)) & set(tokens(raw_title))):
                options.update((alias_key(name), alias_key(short)))
    for match in _METHOD.finditer(first_page[:2200] + "\n" + introduction[:13500]):
        name = match.group(1)
        options.add(alias_key(name))
        parts = name.split("-")
        if 3 <= len(parts) <= 5 and all(part.isalpha() for part in parts):
            options.add("".join(part[0].lower() for part in parts))
    # A user-assigned distinctive filename can also be an explicit query.
    stem = Path(filename).stem
    if len(stem) >= 3 and not re.fullmatch(r"(?:paper|document|article|scan|pdf)[\W_\d]*", stem, re.I):
        options.add(alias_key(stem))
    return tuple(sorted(a for a in options if 3 <= len(a) <= 180 and a not in _STOP))


def evidence_id(doc):
    m = doc.metadata
    return (m.get("version_key", ""), m.get("chunk_index", -1), m.get("doc_hash", ""), doc.page_content)


@dataclass(frozen=True)
class Scope:
    ids: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    ambiguous: bool = False


class LexicalIndex:
    def __init__(self, chunks):
        self.chunks = tuple(chunks)
        self.term_counts = tuple(Counter(tokens(d.page_content)) for d in self.chunks)
        self.lengths = tuple(sum(counts.values()) for counts in self.term_counts)
        self.avg_length = sum(self.lengths) / max(len(self.chunks), 1)
        self.df = Counter(t for counts in self.term_counts for t in counts)
        self.aliases = defaultdict(set)
        self.by_id = defaultdict(list)
        for i, doc in enumerate(self.chunks):
            meta = doc.metadata
            identity = meta.get("document_id")
            if not identity:
                continue
            self.by_id[identity].append(i)
            aliases = meta.get("paper_aliases") or ""
            for alias in aliases.split("|"):
                if alias:
                    self.aliases[alias].add(identity)

    def scope(self, query):
        canonical = alias_key(query)
        hits = []
        for a, ids in self.aliases.items():
            for match in re.finditer(r"(?<!\w)" + re.escape(a) + r"(?!\w)", canonical):
                # "Self-RAG" is a different entity than the standalone "RAG".
                hits.append((match.start(), match.end(), a, ids))
        matches = []
        for hit in sorted(hits, key=lambda x: (-(x[1] - x[0]), x[0], x[2])):
            if any(hit[0] < other[1] and hit[1] > other[0] for other in matches):
                continue
            matches.append(hit)
        explicit = {next(iter(ids)) for _, _, _, ids in matches if len(ids) == 1}
        ambiguity = any(not (ids & explicit) and len(ids) > 1 for _, _, _, ids in matches)
        aliases = tuple(sorted({a for _, _, a, ids in matches if ids & explicit}, key=lambda a: (-len(a), a)))
        return Scope(tuple(sorted(explicit)), aliases, ambiguity)

    def keywords(self, query, scope):
        terms = tokens(query)
        if scope.ids:
            for a in scope.aliases:
                alias_terms = tokens(a)
                for term in alias_terms:
                    if term in terms:
                        terms.remove(term)
        return tuple(sorted(set(terms or tokens(query))))

    def _weight(self, word):
        count = self.df.get(word, 0)
        return math.log1p((len(self.chunks) - count + 0.5) / (count + 0.5))

    def candidates(self, query_terms, allowed_ids, pool):
        scored = []
        indices = ([i for identity in allowed_ids for i in self.by_id.get(identity, [])]
                   if allowed_ids else range(len(self.chunks)))
        for i in indices:
            counts = self.term_counts[i]
            length_factor = 1.2 * (0.25 + 0.75 * self.lengths[i] / max(1.0, self.avg_length))
            score = sum(self._weight(t) * counts[t] * 2.2 / (counts[t] + length_factor)
                        for t in query_terms if counts[t])
            if score:
                doc = self.chunks[i]
                scored.append((-score, evidence_id(doc), i))
        return [self.chunks[i] for _, _, i in sorted(scored)[:pool]]

    def fusion(self, dense, sparse, query_terms):
        """Reciprocal rank fusion, then rerank with weighted term coverage."""
        candidates = {}
        for ranklist in (dense, sparse):
            for i, doc in enumerate(ranklist, 1):
                key = evidence_id(doc)
                score = candidates.get(key, (0.0, doc))[0]
                candidates[key] = (score + 1 / (20 + i), doc)
        weights = {t: self._weight(t) for t in query_terms}
        total = sum(weights.values()) or 1.0
        scored = []
        for key, (rrf, doc) in candidates.items():
            overlap = set(tokens(doc.page_content))
            coverage = sum(weights[t] for t in overlap & weights.keys()) / total
            scored.append((-(rrf + 0.035 * coverage), key, doc))
        return [doc for _, _, doc in sorted(scored, key=lambda s: (s[0], s[1]))]


def balanced_finish(ranked, document_ids, k):
    """Reserve one slot per explicit paper, then use the remaining global ranks."""
    allowed = set(document_ids)
    selected, selected_ids, covered = [], set(), set()
    if allowed:
        for doc in ranked:
            identity = doc.metadata.get("document_id")
            if identity in allowed and identity not in covered:
                selected.append(doc)
                selected_ids.add(evidence_id(doc))
                covered.add(identity)
                if len(selected) == k:
                    return selected
    for doc in ranked:
        if evidence_id(doc) not in selected_ids:
            selected.append(doc)
            if len(selected) == k:
                break
    return selected
