from types import SimpleNamespace
import json

from langchain_core.documents import Document
from src.evidence import complete_specific_evidence, evidence_focus, quote_candidates, query_shape, validate_quotes
from src.hybrid import LexicalIndex, paper_aliases
from src.pdf_grid import asks_table_value, layout_grids, match_grid
from src.rag_engine import _build_context, _response


GRID = "\n".join((
    "Table 2: Held out results",
    "Method                                  Precision     Recall         F1",
    "Baseline                                 31.0          36.0        33.3",
    "Tuned (X = Archive, Y = Archive)       44.0          46.0        45.0",
    "Tuned (X = News, Y = Archive)         54.0          56.0        55.0",
    "Quiet (X = Archive, Y = Archive)     34.0          -           35.0",
))


def item(text, identity, i):
    return {"index": i, "document_id": identity, "_quotes": quote_candidates(text,is_pdf=True),
            "_context":text, "_table":False}


def test_layout_preserves_grid_including_late_rows_and_table_id():
    assert [(n,s.splitlines()[1].split()) for n,s in layout_grids(GRID)] == [
        ("2",["Method","Precision","Recall","F1"])]
    q = "In Table 2, what Recall score did the Tuned model obtain using Archive for both inputs?"
    match = match_grid(q,GRID)
    assert match and match.value=="46.0" and "44.0 46.0 45.0" in match.quotes[1]
    q = 'In Table 2, what F1 score did "Tuned" obtain with News?'
    assert match_grid(q,GRID).value=="55.0"


def test_grid_abstains_missing_column_wrong_row_missing_cell_and_tie():
    for q in (
        'What is the Exact Match score for "Baseline" in Table 2?',
        'What is the Recall score for "Turbo" in Table 2?',
        'What is the Recall score for "Quiet" in Table 2?',
        'What is the Recall score for "Baseline" in Table 7?',
        'What is the Recall score for "Tuned" in Table 2?',
        'What is the Recall score for "Tuned" without Archive in Table 2?',
    ):
        assert asks_table_value(q)
        assert not match_grid(q,GRID),q


def test_retain_exact_table_quote_and_verified_cell_in_answer():
    doc=Document(page_content=GRID,metadata={"source":"Method.pdf","page":6,"evidence_kind":"pdf_table_grid"})
    _,src=_build_context([doc])
    result=_response("",src,0,
       'What is the Recall score for "Baseline" in Table 2?')
    assert result["citation_status"]=="cited" and result["answer"].startswith("按表头和行核对的原文数值：36.0")
    assert result["sources"][0]["page"]==7
    assert all(quote in src[0]["_quotes"] for quote in result["sources"][0]["snippet"].splitlines())


def test_method_alias_from_explicit_later_intro_not_neighbor_name():
    aliases = paper_aliases("00701.pdf","Semantic Matching through Local Routing",
        "Semantic Matching through Local Routing\nAbstract. We evaluate.",
        introduction="Other approaches use RoBERTa. We refer to it as Local-Aligner.")
    assert "local aligner" in aliases and "roberta" not in aliases


def test_prose_numerical_verification_and_literal_abbreviated_date():
    q="What are the parameter counts of the base and large models?"
    out="We include the base and large sizes, with 36M and 109M parameters respectively."
    assert query_shape(q)=="parameters" and evidence_focus(q,out,"parameters")
    assert not evidence_focus(q,"Results for base and large: 38.2% and 84.9%.","parameters")
    assert not evidence_focus(q,"The base and large use 39M parameters.","parameters")
    date="We used the English Wikipedia dump from Dec. 20, 2018 for the source corpus."
    assert date in quote_candidates("Introduction. "+date,is_pdf=True)
    assert evidence_focus("What dump date from Wikipedia was used?",date,"date")


def test_cross_two_named_verified_dates_or_refuse_and_never_fill_missing_source():
    query="Compare Grid Mapping and Mesh Layout: what month and year of the Wikipedia snapshot did each use?"
    scope=SimpleNamespace(ids=("a","b"),aliases=("grid mapping","mesh layout"))
    a=item("We use the Wikipedia snapshot released in October 2017.", "a",1)
    b=item("We use the December 2021 Wikipedia dump.", "b",2)
    wrong=item("Our public benchmark was first announced in July 2019.", "b",2)
    raw=json.dumps({"evidence":[{"source":1,"quote":a["_context"]}]})
    assert {s["document_id"] for s,q in validate_quotes(raw,[a,b],query,scope=scope)}=={"a","b"}
    assert not validate_quotes(raw,[a,wrong],query,scope=scope)
    assert not complete_specific_evidence(query,[a],scope,[(a,a["_context"])])

def test_different_metric_under_same_parent_heading_never_returns_neighbor():
    multi = "\n".join((
        "Table 3: benchmark scores",
        "Method                            Dataset A                 Dataset B",
        "                           EM           F1              EM           F1",
        "Baseline                  16.0         18.0            27.0         31.0",
        "Enhanced                  21.0         23.0            37.0         41.0",
    ))
    f1 = match_grid('What is the Dataset B F1 score for "Enhanced" in Table 3?',multi)
    assert f1 and f1.value=="41.0" and len(f1.quotes)==3
    em = match_grid('What is the Dataset B exact-match score for "Enhanced" in Table 3?',multi)
    assert em and em.value=="37.0"
    assert not match_grid('What is the Dataset B score for "Enhanced" in Table 3?',multi)


def test_table_row_with_punctuation_still_literal():
    printed=GRID.replace("Baseline","Baseline et al. (2022)")
    doc=Document(page_content=printed,metadata={"source":"Method.pdf","page":6,"evidence_kind":"pdf_table_grid"})
    _,src=_build_context([doc])
    result=_response("",src,0,
       'What is the Recall score for "Baseline" in Table 2?')
    assert result["citation_status"]=="cited" and result["answer"].startswith("按表头和行核对的原文数值：36.0")


def test_a_named_qualifier_cannot_be_substituted_by_a_generic_score():
    q="What accuracy was achieved using a wavefront-distance retriever?"
    unrelated=item("We achieve an accuracy of 91%.", "a",1)
    actual=item("Using a wavefront-distance retriever yields an accuracy of 81%.", "a",1)
    payload = lambda d:json.dumps({"evidence":[{"source":1,"quote":d["_context"]}]})
    assert not validate_quotes(payload(unrelated),[unrelated],q)
    assert validate_quotes(payload(actual),[actual],q)
