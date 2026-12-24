"""search_expanded and check_alerts do what the LLM says, not what words match.

A local HTTP server stands in for the LLM. Requires the native extension
(``maturin develop``); skipped without it.
"""

import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

native = pytest.importorskip("mentedb._mentedb_python")

DAY_US = 86_400_000_000
ASKED = 20_523 * DAY_US  # 2026-03-11


@pytest.fixture
def llm(monkeypatch):
    """Replies with the queued objects in order, then with errors."""

    class Stub:
        replies: list = []
        prompts: list = []

    stub = Stub()
    stub.replies, stub.prompts = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            stub.prompts.append(body["messages"][1]["content"])
            status = 200 if stub.replies else 400
            content = json.dumps(stub.replies.pop(0)) if stub.replies else ""
            reply = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("MENTEDB_LLM_PROVIDER", "openai")
    monkeypatch.setenv("MENTEDB_LLM_API_KEY", "test")
    monkeypatch.setenv("MENTEDB_LLM_BASE_URL", f"http://127.0.0.1:{server.server_port}/")
    monkeypatch.delenv("MENTEDB_SYNTHESIS_MODEL", raising=False)
    yield stub
    server.shutdown()
    server.server_close()


@pytest.fixture
def db(tmp_path):
    db = native.MenteDB(str(tmp_path), embedding_provider="hash")
    yield db
    db.close()


def fill(db, n=30):
    return [db.store(f"memory number {i} about boats", "semantic") for i in range(n)]


def contents(db, results):
    return [db.get_memory(r.id)["content"] for r in results]


def test_a_failed_llm_gives_plain_recall(db, llm):
    fill(db)
    question = "how many boats in total, latest order, days ago, recommend"
    results = db.search_expanded(question, k=5)
    assert len(llm.prompts) == 1
    assert [r.id for r in results] == [h.id for h in db.search_hybrid(question, 10)][:5]


def test_one_call_plans_and_one_answers(db, llm):
    fill(db)
    db.store("the red kayak is in the shed", "semantic")
    llm.replies = [
        {"queries": ["red kayak shed"], "nouns": ["kayak"], "current": True},
        {"answer": "In the shed [1].", "calculation": "none"},
    ]
    results = db.search_expanded("how many total boats?", k=5, before=ASKED)

    assert len(llm.prompts) == 2
    assert "Wednesday, 2026-03-11" in llm.prompts[0]
    assert "the red kayak is in the shed" in llm.prompts[1]
    found = contents(db, results)
    assert found[0] == "In the shed [1]."
    assert "the red kayak is in the shed" in found
    # The question says "how many", the model does not: no exhaustive search.
    assert len(results) == 6

    # An earlier answer is not found again as a memory.
    assert "In the shed [1]." not in contents(db, db.search_expanded("the shed", k=5))


def test_a_question_that_needs_everything_gets_everything(db, llm):
    ids = fill(db)
    llm.replies = [
        {"queries": ["boats"], "complete": True, "items": ["boats"]},
        {"missing": ["number 7"]},
        {"answer": "", "calculation": "sum", "unit": "boats",
         "amounts": [{"what": "a", "amount": 2}, {"what": "b", "amount": 3}]},
    ]
    results = db.search_expanded("boats?", k=5)
    assert len(llm.prompts) == 3
    assert contents(db, results)[0].startswith("Calculated: 5 boats in total")
    # Without the model saying so, k=5 gives five.
    assert len({r.id for r in results} & set(ids)) > 5


def test_a_time_span_is_searched_by_date(db, llm):
    fill(db, 60)
    target = db.store("zebra", "semantic", created_at=ASKED - 5 * DAY_US)
    plan = {"queries": ["memory number about boats"]}
    llm.replies = [plan, {"answer": "a"}]
    before = db.search_expanded("memory number about boats", k=5, before=ASKED)
    llm.replies = [
        {**plan, "span": {"from": "2026-03-05", "to": "2026-03-07"}},
        {"answer": "a"},
    ]
    after = db.search_expanded("memory number about boats", k=5, before=ASKED)
    assert target not in {r.id for r in before}
    assert target in {r.id for r in after}


def test_alerts_come_from_the_llm(llm):
    stream = native.CognitionStream()
    for token in ["the sky ", "is green"]:
        stream.feed_token(token)
    facts = [(str(uuid.uuid4()), "the sky is blue"), (str(uuid.uuid4()), "grass grows")]
    llm.replies = [{"contradicts": [1], "restates": []}]
    alerts = stream.check_alerts(facts)
    assert [(a.alert_type, a.memory_id) for a in alerts] == [("contradiction", facts[0][0])]
    assert len(llm.prompts) == 1
    with pytest.raises(RuntimeError):
        stream.check_alerts(facts)
    assert stream.drain_buffer() == "the sky is green"


def test_no_llm_no_alerts(monkeypatch):
    monkeypatch.delenv("MENTEDB_LLM_PROVIDER", raising=False)
    stream = native.CognitionStream()
    stream.feed_token("the sky is not blue, actually")
    assert stream.check_alerts([(str(uuid.uuid4()), "the sky is blue")]) == []
