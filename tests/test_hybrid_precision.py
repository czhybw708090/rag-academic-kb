from pathlib import Path
from reportlab.pdfgen import canvas
from langchain_core.documents import Document
from src.document_loader import load_single_file
from src.evidence import looks_like_followup, validate_quotes
from src.hybrid import LexicalIndex, balanced_finish, paper_aliases
import json


def paper(name, key, aliases, text):
    return Document(page_content=text, metadata={"source":name, "document_id":key,
                                                  "version_key":key, "paper_aliases":aliases,
                                                  "chunk_index":0})


def test_longest_alias_and_ambiguity():
    rows = [paper("ax.pdf", "a", "arc mapping|arc", "Distant topic text."),
            paper("bx.pdf", "b", "local arc|locarc", "Refined map."),
            paper("cx.pdf", "c", "both titles|amb", "Data for c."),
            paper("dx.pdf", "d", "other titles|amb", "Data for d.")]
    idx = LexicalIndex(rows)
    assert idx.scope("What score did Local ARC report?").ids == ("b",)
    assert idx.scope("Compare ARC Mapping and Local ARC").ids == ("a", "b")
    assert idx.scope("What is AMB?").ambiguous and not idx.scope("What is AMB?").ids
    assert idx.scope("Compare famous arcana").ids == ()
    assert [x.metadata["document_id"] for x in balanced_finish([rows[1],rows[0]],("a","b"),2)]==["b","a"]


def test_standard_bm25_channel_can_recover_match_missing_from_dense():
    a = paper("primary.pdf","one","grid allocation","Grid allocation uses benchmarks.")
    b = paper("secondary.pdf","two","mesh layout","Measured the mesh at 18 watts during calibration.")
    idx = LexicalIndex([a,b])
    terms = idx.keywords("How many watts in mesh calibration?",idx.scope("generic query"))
    sparse = idx.candidates(terms,(),5)
    assert sparse[0].metadata["document_id"]=="two"
    fused = idx.fusion([a],sparse,terms)
    assert fused[0].metadata["document_id"]=="two"


def test_title_metadata_and_followup_with_explicit_field():
    aliases = paper_aliases("00014.pdf", "Sparse Token Alignment for Efficient Models",
                            "Sparse Token Alignment (STA)\nWe introduce STA to benchmark models.")
    assert {"sta","sparse token alignment"} <= set(aliases)
    assert looks_like_followup("How many parameters does it have?")
    assert not looks_like_followup("How many parameters does Sparse Token Alignment use?")


def test_pdf_table_text_retains_original_rows_and_page(tmp_path):
    p=Path(tmp_path)/"grid.pdf"
    doc=canvas.Canvas(str(p))
    doc.setTitle("Sparse Token Alignment for Efficient Models")
    doc.drawString(55,735,"Sparse Token Alignment for Efficient Models")
    doc.drawString(55,710,"An engineering benchmark across two configurations.")
    doc.showPage()
    doc.drawString(55,735,"Table 1: Efficiency accuracy by scenario")
    for row, y in [(("Model","Speed","Accuracy","Recall"),710),
                   (("Baseline","15.5","34.1","45.2"),685),
                   (("Revised","22.6","64.3","87.0"),660)]:
        for x, val in zip([55,180,290,405],row): doc.drawString(x,y,val)
    doc.save()
    chunks=load_single_file(str(p))
    layout=[d for d in chunks if d.metadata.get("evidence_kind")=="pdf_table"]
    assert layout and layout[0].metadata["page"]==1
    assert all(v in layout[0].page_content for v in ("Baseline","34.1","Revised","64.3"))
    assert "sparse token alignment" in layout[0].metadata["paper_aliases"]


def test_cross_paper_quote_requires_both_and_exact_numeric_context():
    originals = [paper("one.pdf","one","grid allocation","Grid allocation reaches 45.6% accuracy."),
                 paper("two.pdf","two","mesh layout","Mesh layout reaches 50.4% accuracy.")]
    scope = LexicalIndex(originals).scope("Compare Grid Allocation and Mesh Layout accuracy.")
    sources = [{"index":i,"document_id":d.metadata["document_id"],
                "_quotes":{d.page_content},"_context":d.page_content} for i,d in enumerate(originals,1)]
    one={"source":1,"quote":originals[0].page_content}
    two={"source":2,"quote":originals[1].page_content}
    question="Compare Grid Allocation and Mesh Layout accuracy."
    assert not validate_quotes(json.dumps({"evidence":[one]}),sources,question,scope=scope)
    assert len(validate_quotes(json.dumps({"evidence":[one,two]}),sources,question,scope=scope))==2
    latency="Grid allocation increases latency on a Linux workstation."
    sources[0].update(_context=latency,_quotes={latency})
    assert not validate_quotes(json.dumps({"evidence":[{"source":1,"quote":latency}]}),
                               sources,"What latency in milliseconds on an M2 workstation?")
    assert not validate_quotes(json.dumps({"evidence":[two]}),sources,
                               "What accuracy did Mesh Layout get on MS MARCO?")
