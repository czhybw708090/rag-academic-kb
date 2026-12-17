"""Exercise ordinary use through both entry points without API keys or model downloads."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import io
import json
import re
import socket

from docx import Document as Word
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from reportlab.pdfgen import canvas
from streamlit.testing.v1 import AppTest
import pytest

from config import config
from src import api, rag_engine, reranker, vector_store


class LocalEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text):
        return [float(text.count("apple")), float(text.count("pear")), 1.0]


class LocalLLM:
    def __init__(self):
        self.payloads = []
        self.reply = None
        self.pick_count = 1

    def _output(self, messages):
        self.payloads.append(messages)
        if self.reply is not None:
            return self.reply
        context = messages[-1].content.split("## 参考资料\n\n", 1)[-1].split("## 用户问题", 1)[0]
        selections = [
            {"source": int(number), "quote": quote}
            for number, quote in re.findall(r"\[来源(\d+)\] 文件:[^\n]+\n内容: ([^\n]+)", context)
        ]
        return json.dumps({"evidence": selections[:self.pick_count]}, ensure_ascii=False)

    def invoke(self, messages):
        return SimpleNamespace(content=self._output(messages))

    def stream(self, messages):
        text = self._output(messages)
        yield SimpleNamespace(content=text[:8])
        yield SimpleNamespace(content=text[8:])


@pytest.fixture()
def offline(tmp_path, monkeypatch):
    def no_network(self, address):
        raise AssertionError("Tests must not open IP connections")
    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
    monkeypatch.setattr(config, "CHROMA_PERSIST_DIR", str(tmp_path / "vector"))
    monkeypatch.setattr(config, "DEEPSEEK_API_KEY", "sk-fake-local-only")
    monkeypatch.setattr(config, "OPENAI_API_KEY", "")
    monkeypatch.setattr(config, "API_KEY", "")
    monkeypatch.setattr(config, "TOP_K", 4)
    monkeypatch.setattr(config, "MEMORY_WINDOW", 6)
    monkeypatch.setattr(config, "USE_RERANK", False)
    monkeypatch.setattr(vector_store, "_store", None)
    monkeypatch.setattr(vector_store, "_embeddings", LocalEmbeddings())
    monkeypatch.setattr(rag_engine, "_llm", LocalLLM())
    monkeypatch.setattr(reranker, "_reranker_available", False)
    api.limiter.reset()


@pytest.fixture()
def sample_files():
    word = Word()
    word.add_paragraph("An apple from a Word file.")
    table = word.add_table(rows=1, cols=1)
    table.cell(0, 0).text = "Word table value"
    word_data = io.BytesIO()
    word.save(word_data)
    data = io.BytesIO()
    pdf = canvas.Canvas(data)
    pdf.drawString(40, 100, "The first page uses pear.")
    pdf.showPage()
    pdf.drawString(40, 100, "apple apple apple")
    pdf.save()
    return {
        "notes.txt": (b"pear", "text/plain"),
        "notes.md": (b"# Apple note\n\napple", "text/markdown"),
        "paper.docx": (word_data.getvalue(),
                       "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        "paper.pdf": (data.getvalue(), "application/pdf"),
    }


def upload(client, name, content, mime="text/plain", **kwargs):
    response = client.post("/api/upload", files=[("files", (name, content, mime))], **kwargs)
    assert response.status_code == 200, response.text
    return response.json()[0]


def test_real_api_routes_round_trip(offline, sample_files):
    with TestClient(api.app) as client:
        assert client.get("/api/docs").status_code == 200
        assert client.get("/health").json()["kb_chunks"] == 0
        assert client.get("/openapi.json").json()["paths"]["/health"]["get"].get("parameters") is None
        for name, (body, mime) in sample_files.items():
            entry = upload(client, name, body, mime)
            assert entry["outcome"] == "added"
            assert entry["filename"] == name and entry["new_chunks"] > 0
        answer = client.post("/api/query", json={"question": "apple apple apple", "top_k": 1})
        assert answer.status_code == 200, answer.text
        assert answer.json()["sources"][0]["source"] == "paper.pdf"
        assert answer.json()["sources"][0]["page"] == 2
        rag_engine._llm.reply = '{"evidence":[]}'
        word = client.post("/api/query", json={"question": "apple", "top_k": 4})
        assert word.status_code == 200
        assert vector_store.similarity_search("apple")[0].metadata.get("doc_hash")
        assert any("Word table value" in d.page_content
                   for d in vector_store.similarity_search("apple", 10))
        assert client.get("/health").json()["kb_documents"] == 4


def test_api_duplicate_revision_and_reopen(offline, monkeypatch):
    with TestClient(api.app) as client:
        first = upload(client, "study.txt", b"pear old")
        later = upload(client, "study.txt", b"pear old")
        assert later["outcome"] == "duplicate" and later["new_chunks"] == 0
        assert first["document_id"] == later["document_id"]
        other = upload(client, "study.txt", b"another paper with apple")
        assert other["document_id"] != first["document_id"]
        new = upload(client, "study.txt", b"pear new", data={"document_id": first["document_id"]})
        assert new["outcome"] == "updated"
        monkeypatch.setattr(vector_store, "_store", None)
        assert client.get("/health").json()["kb_chunks"] == 2
        contents = [d.page_content for d in vector_store.similarity_search("pear", 10)]
        assert "pear new" in contents and "pear old" not in contents


def test_failed_revision_does_not_replace_old(offline, monkeypatch):
    first = vector_store.ingest_file("study.txt", b"pear original")
    monkeypatch.setattr(vector_store.init_vector_store(), "add_documents",
                        lambda *_, **__: (_ for _ in ()).throw(RuntimeError("offline test")))
    with pytest.raises(vector_store.VectorStoreError, match="未被替换"):
        vector_store.ingest_file("study.txt", b"apple update", first.document_id)
    assert vector_store.similarity_search("pear")[0].page_content == "pear original"


def test_duplicate_parallel_upload(offline):
    def add(_):
        return vector_store.ingest_file("research.txt", b"same apple")
    with ThreadPoolExecutor(2) as pool:
        first, second = list(pool.map(add, range(2)))
    assert first.document_id == second.document_id
    assert {first.outcome, second.outcome} == {"added", "duplicate"}
    assert vector_store.kb_stats()["chunks"] == 1


def test_bad_files_blank_input_and_health(offline, monkeypatch):
    with TestClient(api.app) as client:
        assert upload(client, "blank.txt", b"  ")["status"] == "error"
        assert upload(client, "broken.docx", b"not a word file")["status"] == "error"
        assert client.post("/api/query", json={"question": "  "}).status_code == 422
        monkeypatch.setattr(api, "kb_stats", lambda: (_ for _ in ()).throw(RuntimeError("offline")))
        health = client.get("/health")
        assert health.status_code == 503
        assert health.json()["status"] == "unavailable"


def test_authentication_and_normal_quota(offline, monkeypatch):
    monkeypatch.setattr(config, "API_KEY", "local-test-key")
    with TestClient(api.app) as client:
        body = {"question": "What is in the index?"}
        assert client.post("/api/query", json=body).status_code == 401
        assert client.post("/api/query", json=body,
                           headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client.post("/api/query", json=body,
                           headers={"Authorization": "Bearer local-test-key"}).status_code == 200
        assert [client.get("/health").status_code for _ in range(11)] == [200] * 10 + [429]


def _consume(gen):
    pieces = []
    while True:
        try:
            pieces.append(next(gen))
        except StopIteration as stop:
            return "".join(pieces), stop.value


@pytest.mark.parametrize("reply, count", [
    ("无相关证据", 0), ("[来源99]", 0), ("[3]", 0),
    ('{"evidence":[{"source":1,"quote":"apple"}]}', 1),
])
def test_stream_and_nonstream_citations_match(offline, reply, count):
    vector_store.ingest_file("paper.txt", b"apple")
    rag_engine._llm.reply = reply
    direct = rag_engine.generate_answer("apple")
    text, streamed = _consume(rag_engine.stream_answer("apple"))
    assert text == direct["answer"] == streamed["answer"]
    assert direct["sources"] == streamed["sources"] and len(direct["sources"]) == count


def test_api_top_k_is_per_request(offline):
    for i in range(5):
        vector_store.ingest_file(f"{i}.txt", f"apple {i}".encode())
    rag_engine._llm.pick_count = 4
    with TestClient(api.app) as client:
        for k, rerank, expected in [(1, False, 1), (2, True, 2), (None, False, 4)]:
            answer = client.post("/api/query", json={"question": "apple", "top_k": k,
                                                     "use_rerank": rerank}).json()
            assert len(answer["sources"]) == expected
    assert config.TOP_K == 4 and not config.USE_RERANK


def test_rerank_and_fallback_same_candidate_count(offline, monkeypatch):
    documents = [Document(page_content="first"), Document(page_content="second")]
    model = SimpleNamespace(compute_score=lambda *a, **k: [0.2, 0.9])
    monkeypatch.setattr(reranker, "_reranker", model)
    ranked = reranker.rerank("question", documents, 2, enabled=True)
    assert [d.page_content for d in ranked] == ["second", "first"]
    model.compute_score = lambda *a, **k: [0.2]
    assert reranker.rerank("question", documents, 2, enabled=True) == documents


def test_streamlit_upload_and_eight_turns(offline, sample_files):
    app = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=20).run()
    for name, (body, mime) in sample_files.items():
        app.get("file_uploader")[0].upload(name, body, mime)
    app.run()
    next(b for b in app.button if b.label == "导入知识库").click().run()
    assert not app.exception and not app.error
    assert {m.label: m.value for m in app.metric}["文档数"] == "4"
    llm = rag_engine._llm
    turns = []
    queries = ["apple apple apple", "How long is it stored?", "How long is it stored?",
               "How long is it stored?", "apple apple apple", "How long is it stored?",
               "How long is it stored?", "How long is it stored?"]
    for question in queries:
        app.chat_input[0].set_value(question).run()
        assert not app.exception
        context = llm.payloads[-1][-1].content.split("## 参考资料")[0]
        turns.append(context.count("\n- "))
    assert turns == [0, 1, 2, 3, 0, 1, 2, 3]
    assert "第 2 页" in " ".join(x.value for x in app.text)
    app.slider(key="memory_window").set_value(0).run()
    app.chat_input[0].set_value("apple pear").run()
    assert "前序问题" not in llm.payloads[-1][-1].content
    n = len(llm.payloads)
    app.chat_input[0].set_value("How long is it stored?").run()
    assert len(llm.payloads) == n
    assert any("这句追问缺少明确的对象" in item.value for item in app.text)

    app.slider(key="top_k").set_value(1).run()
    second = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=20).run()
    assert second.slider(key="top_k").value == 4


def test_word_error_persists_and_no_citations_are_labelled(offline):
    vector_store.ingest_file("paper.txt", b"apple")
    app = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=20).run()
    app.get("file_uploader")[0].upload("bad.docx", b"not a word file").run()
    next(b for b in app.button if b.label == "导入知识库").click().run()
    assert any("bad.docx" in e.value for e in app.error)
    rag_engine._llm.reply = "无可靠依据"
    app.chat_input[0].set_value("apple").run()
    assert not app.expander
    assert any("未找到能直接回答问题" in w.value for w in app.text)
    assert all("无可靠依据" not in w.value for w in app.text)


def test_openai_config_is_not_deepseek_model(offline, monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "openai")
    monkeypatch.setattr(config, "LLM_MODEL", "deepseek-chat")
    monkeypatch.setattr(config, "OPENAI_MODEL", "")
    assert config.generation_model != "deepseek-chat"
    monkeypatch.setattr(config, "OPENAI_MODEL", "explicit-openai-model")
    assert config.generation_model == "explicit-openai-model"


def test_no_catalog_overwrite_of_old_chroma(offline, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CHROMA_PERSIST_DIR", str(tmp_path))
    (tmp_path / "chroma.sqlite3").write_bytes(b"old index")
    with pytest.raises(vector_store.VectorStoreError, match="旧版"):
        vector_store.init_vector_store()
    assert (tmp_path / "chroma.sqlite3").read_bytes() == b"old index"
    assert not (tmp_path / "rag_catalog.sqlite3").exists()

def test_reindex_previews_then_leaves_existing_catalog_alone(offline, tmp_path):
    from pathlib import Path
    from src.reindex import main
    path = tmp_path / "sources"
    path.mkdir()
    original = path / "paper.txt"
    original.write_text("apple", encoding="utf-8")
    assert main([str(path)]) == 0
    assert not Path(config.CHROMA_PERSIST_DIR).exists()
    assert main([str(path), "--apply"]) == 0
    assert vector_store.kb_stats()["documents"] == 1
    assert main([str(path), "--apply"]) == 1
    assert original.read_text() == "apple"


def test_api_respects_batch_and_total_size(offline, monkeypatch):
    monkeypatch.setattr(config, "MAX_FILE_MB", 1)
    monkeypatch.setattr(config, "MAX_BATCH_FILES", 1)
    with TestClient(api.app) as client:
        response = client.post("/api/upload", files=[
            ("files", ("one.txt", b"one")), ("files", ("two.txt", b"two")),
        ])
        assert response.status_code == 413
        response = client.post("/api/upload", files={"files": ("large.txt", b"a" * (2 * 1024**2))})
        assert response.status_code == 413
        assert vector_store.kb_stats()["documents"] == 0

def test_deepseek_default_and_retired_names(offline, monkeypatch):
    from pathlib import Path
    from src.exceptions import ConfigError
    assert "DEEPSEEK_MODEL=deepseek-flash" in (Path(config.PROJECT_ROOT) / ".env.example").read_text()
    monkeypatch.setattr(config, "DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setattr(config, "DEEPSEEK_MODEL", "deepseek-chat")
    with pytest.raises(ConfigError, match="deepseek-flash"):
        config.validate()
    selected = {}
    def constructor(**kwargs):
        selected["model"] = kwargs["model"]
        selected["url"] = kwargs["base_url"]
        return object()
    monkeypatch.setattr(config, "DEEPSEEK_MODEL", "deepseek-flash")
    monkeypatch.setattr(rag_engine, "ChatOpenAI", constructor)
    monkeypatch.setattr(rag_engine, "_llm", None)
    rag_engine._get_llm()
    assert selected == {"model": "deepseek-flash", "url": "https://api.deepseek.com"}


def test_unconfigured_generation_still_allows_local_ingest(offline, monkeypatch):
    monkeypatch.setattr(config, "DEEPSEEK_API_KEY", "")
    app = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=20).run()
    assert not app.exception and not app.error
    assert not app.chat_input
    assert any("DEEPSEEK_API_KEY" in item.value and "可以导入" in item.value for item in app.warning)
    app.get("file_uploader")[0].upload("no-generation.txt", b"pear local only", "text/plain").run()
    next(b for b in app.button if b.label == "导入知识库").click().run()
    assert {m.label: m.value for m in app.metric}["文档数"] == "1"
    with TestClient(api.app) as client:
        response = client.get("/health")
        assert response.status_code == 200 and not response.json()["generation_configured"]


def test_missing_local_embedding_dependency_has_actionable_help(offline, monkeypatch, tmp_path):
    finder = vector_store.importlib.util.find_spec
    monkeypatch.setattr(vector_store.importlib.util, "find_spec",
                        lambda name, *a, **k: None if name == "sentence_transformers" else finder(name, *a, **k))
    monkeypatch.setattr(vector_store, "_embeddings", None)
    app = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=20).run()
    assert not app.exception
    assert any("requirements-local.txt" in item.value and "INSTALL_LOCAL_EMBEDDING=1" in item.value
               for item in app.error)
    with TestClient(api.app) as client:
        response = client.get("/health")
        assert response.status_code == 503
        assert "sentence-transformers" in response.json()["error"]
    assert not (tmp_path / "vector").exists()


def test_unavailable_bge_weights_have_actionable_help(offline, monkeypatch, tmp_path):
    finder = vector_store.importlib.util.find_spec
    monkeypatch.setattr(vector_store.importlib.util, "find_spec",
                        lambda name, *a, **k: object() if name == "sentence_transformers" else finder(name, *a, **k))
    monkeypatch.setattr(vector_store, "_embeddings", None)

    def model_not_cached(**kwargs):
        raise OSError("Temporary test model is not cached")

    monkeypatch.setattr(vector_store, "HuggingFaceEmbeddings", model_not_cached)
    app = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=20).run()
    assert not app.exception
    assert any("LOCAL_EMBEDDING_MODEL" in item.value and "首次需要下载" in item.value for item in app.error)
    assert not (tmp_path / "vector").exists()


def _open_backup(monkeypatch, path):
    monkeypatch.setattr(config, "CHROMA_PERSIST_DIR", str(path))
    monkeypatch.setattr(vector_store, "_store", None)


def test_full_index_copy_restores_only_active_version(offline, tmp_path, monkeypatch):
    from shutil import copytree
    original = tmp_path / "vector"
    restored = tmp_path / "complete-backup"
    first = vector_store.ingest_file("study.txt", b"pear old")
    vector_store.ingest_file("study.txt", b"apple updated", first.document_id)
    copytree(original, restored)
    _open_backup(monkeypatch, restored)
    with TestClient(api.app) as client:
        health = client.get("/health")
        assert health.status_code == 200, health.text
        assert health.json()["kb_documents"] == health.json()["kb_chunks"] == 1
        query = client.post("/api/query", json={"question": "apple"})
        assert query.status_code == 200
        assert query.json()["sources"][0]["snippet"] == "apple updated"
    assert vector_store.init_vector_store()._collection.count() == 2  # old + active


@pytest.mark.parametrize("part", ["catalog", "chroma", "mixed", "segments"])
def test_partial_index_restore_fails_closed(offline, tmp_path, monkeypatch, part):
    from shutil import copy2, copytree
    original = tmp_path / "vector"
    old = tmp_path / "before-update"
    broken = tmp_path / "partial-backup"
    first = vector_store.ingest_file("study.txt", b"pear initial")
    copytree(original, old)
    vector_store.ingest_file("study.txt", b"apple updated", first.document_id)
    if part == "mixed":
        copytree(old, broken)
        copy2(original / vector_store._manifest_name, broken / vector_store._manifest_name)
        # Both backup halves report one live document, but only the older
        # Chroma half has vectors and none belong to the catalog's active version.
    elif part == "segments":
        broken.mkdir()
        (broken / "partial-vector-segment").mkdir()
    else:
        broken.mkdir()
        filename = vector_store._manifest_name if part == "catalog" else vector_store._chroma_name
        copy2(original / filename, broken / filename)
    files_before = {p.name for p in broken.iterdir()}
    _open_backup(monkeypatch, broken)
    with TestClient(api.app) as client:
        health = client.get("/health")
        assert health.status_code == 503, health.text
        assert health.json()["status"] == "unavailable"
        assert "恢复整个索引目录" in health.json()["error"]
        reply = client.post("/api/query", json={"question": "apple"})
        assert reply.status_code == 503
        assert "索引不完整" in reply.json()["error"]
        assert not rag_engine._llm.payloads
        assert upload(client, "other.txt", b"new file")["status"] == "error"
    app = AppTest.from_file(str(config.PROJECT_ROOT / "app.py"), default_timeout=20).run()
    assert not app.exception and not app.get("file_uploader")
    assert any("索引不完整" in item.value for item in app.error)
    assert files_before == {p.name for p in broken.iterdir()}


def test_readiness_with_later_index_error_does_not_leave_cached_store(offline, monkeypatch):
    vector_store.ingest_file("study.txt", b"apple")
    store = vector_store.init_vector_store()

    def no_vectors(*args, **kwargs):
        return {"ids": [], "embeddings": None, "metadatas": None}

    # Simulate the storage adapter reporting a failed read without changing
    # either database file. The next request must reopen and recheck the store.
    monkeypatch.setattr(store, "get", no_vectors)
    with TestClient(api.app) as client:
        assert client.get("/health").status_code == 503
        assert vector_store._store is None
        assert client.get("/health").status_code == 200


def test_active_catalog_with_no_search_results_is_not_no_evidence(offline, monkeypatch):
    vector_store.ingest_file("study.txt", b"apple")
    monkeypatch.setattr(vector_store.init_vector_store(), "similarity_search", lambda *a, **k: [])
    with TestClient(api.app) as client:
        response = client.post("/api/query", json={"question": "apple"})
        assert response.status_code == 503
        assert "索引不完整" in response.json()["error"]
        assert not rag_engine._llm.payloads

def test_exact_case_wrong_duration_never_displayed_in_api_or_stream(offline):
    vector_store.ingest_file("records.txt", "蓝鲸声学记录保存期限是137天。".encode())
    good_quote = "蓝鲸声学记录保存期限是137天。"
    wrong_quote = "蓝鲸声学记录保存期限是999天。"
    question = "蓝鲸声学记录保存多少天？"
    for pick in [wrong_quote, good_quote]:
        rag_engine._llm.reply = json.dumps({"evidence": [{"source": 1, "quote": pick}]})
        direct_text, streamed = _consume(rag_engine.stream_answer(question))
        with TestClient(api.app) as client:
            response = client.post("/api/query", json={"question": question})
        body = response.json()
        assert response.status_code == 200 and body["sources"] == streamed["sources"]
        assert direct_text == streamed["answer"] == body["answer"]
        assert "999" not in direct_text and '{"evidence"' not in direct_text
        if pick == wrong_quote:
            assert body["citation_status"] == "no_evidence" and not body["sources"]
        else:
            assert good_quote in direct_text and body["citation_status"] == "cited"
            assert body["sources"][0]["snippet"] == good_quote
    # The exact old misbehaviour: unsupported free prose with a valid source number.
    rag_engine._llm.reply = wrong_quote + " [来源1]"
    text, result = _consume(rag_engine.stream_answer(question))
    assert "999" not in text and result["sources"] == []


def test_wrong_or_partial_excerpt_is_not_shown(offline):
    vector_store.ingest_file("records.txt", "蓝鲸声学记录的期限不是137天，而是38天。".encode())
    actual = "蓝鲸声学记录的期限不是137天，而是38天。"
    rag_engine._llm.reply = json.dumps({"evidence": [
        {"source": 1, "quote": "137天"},
        {"source": 2, "quote": actual},
        {"source": True, "quote": actual},
        {"source": 1, "quote": actual},
    ]})
    text, result = _consume(rag_engine.stream_answer("蓝鲸声学记录的期限是多久？"))
    assert text.count("[来源1]") == 1 and "[来源2]" not in text
    assert result["sources"][0]["snippet"] == actual


def test_off_topic_exact_excerpt_can_be_refused(offline):
    vector_store.ingest_file("records.txt", "蓝鲸声学记录保存期限是137天。".encode())
    rag_engine._llm.reply = json.dumps({"evidence": [
        {"source": 1, "quote": "蓝鲸声学记录保存期限是137天。"},
    ]})
    got = rag_engine.generate_answer("爱尔兰商法考试有几道题？")
    assert got["citation_status"] == "no_evidence" and not got["sources"]


def test_retrieval_uses_relevant_session_only_and_no_unanchored_guess(offline, monkeypatch):
    docs = [Document(page_content="Blue whale records keep for 137 days.",
                     metadata={"source": "blues.txt"})]
    observed = []
    def capture(query, top_k):
        observed.append(query)
        return docs
    monkeypatch.setattr(vector_store, "similarity_search", capture)
    rag_engine._llm.reply = json.dumps({"evidence": [
        {"source": 1, "quote": "Blue whale records keep for 137 days."},
    ]})
    prior = [
        ("Where do sunflowers grow?", "On a sunny site."),
        ("Are blue whale records archived?", "They are. An old answer is not evidence."),
    ]
    linked = rag_engine.generate_answer("How long are they stored?", prior)
    assert linked["citation_status"] == "cited"
    assert observed[-1] == "Are blue whale records archived?\nHow long are they stored?"
    messages = rag_engine._llm.payloads[-1][-1].content
    assert "sunflowers" not in messages and "An old answer" not in messages
    rag_engine.generate_answer("How do orchids reproduce?", prior)
    assert observed[-1] == "How do orchids reproduce?"
    assert "blue whale records archived" not in rag_engine._llm.payloads[-1][-1].content
    for history, window in [(None, 6), (prior, 0), ([prior[1], ("Why?", "")], 1)]:
        n = len(observed)
        got = rag_engine.generate_answer("How long are they stored?", history, memory_window=window)
        assert not got["sources"] and "缺少明确的对象" in got["answer"]
        assert len(observed) == n
