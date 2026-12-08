import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pandas as pd
import pytest
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import agent  # noqa: E402

LABELS = set(agent.SUGGESTED_ACTIONS)


@pytest.fixture(autouse=True)
def no_ollama(monkeypatch):
    """Tests run without Ollama unless a test turns it back on."""
    monkeypatch.setattr(agent, "ollama_available", lambda: False)


# ---- Saved model ------------------------------------------------------------

def test_saved_model_reproduces_notebook_validation_accuracy():
    vectorizer, classifier = agent.load_models()
    val = pd.read_csv(ROOT / "validation.csv")
    predictions = classifier.predict(vectorizer.transform(val["text_clean"]))
    assert round(accuracy_score(val["label"], predictions), 4) == 0.9912


# ---- analyze_tweet structure -------------------------------------------------

def test_result_has_all_fields():
    result = agent.analyze_tweet("@ATT why was I charged twice on my bill")
    expected = {
        "status", "original_text", "clean_text", "label", "confidence", "scores",
        "needs_human", "urgency", "urgency_score", "urgency_reasons",
        "response", "response_source", "ticket",
    }
    assert set(result) == expected
    assert result["status"] == "ok"
    assert result["label"] in LABELS
    assert 0 <= result["confidence"] <= 1
    assert abs(sum(result["scores"].values()) - 1) < 0.01


@pytest.mark.parametrize("text, label", [
    ("@ATT why was I charged twice on my bill this month", "Billing & Payment"),
    ("@Ask_Spectrum internet outage in my area all day", "Network & Connectivity"),
    ("@TMobileHelp my iphone keeps freezing after the update", "Device & Technical Support"),
    ("@VerizonSupport how do I upgrade my plan to unlimited", "Account & Plan Management"),
    ("@sprintcare I want to cancel my service and switch carriers", "Cancellation & Retention"),
])
def test_clear_tweets_get_right_label(text, label):
    result = agent.analyze_tweet(text)
    assert result["label"] == label
    assert result["needs_human"] is False


@pytest.mark.parametrize("text", [None, "", "   ", float("nan"), "@sprintcare", "😡😡", "https://t.co/x"])
def test_empty_input_is_handled(text):
    result = agent.analyze_tweet(text)
    assert result["status"] == "empty"
    assert result["label"] is None
    assert result["ticket"] is None
    assert result["needs_human"] is True


def test_unknown_words_go_to_human():
    result = agent.analyze_tweet("zzqx blorpt fnargle")
    assert result["needs_human"] is True
    assert result["response"] == agent.HUMAN_REVIEW_REPLY
    assert result["ticket"]["assigned_to"] == "Human review queue"


def test_very_long_tweet():
    result = agent.analyze_tweet("my bill is wrong " * 500)
    assert result["label"] == "Billing & Payment"
    assert result["ticket"]["summary"].endswith("...")
    assert len(result["ticket"]["summary"].split()) == 20


def test_analyze_many_keeps_order_and_length():
    texts = ["my bill is wrong", None, "no signal at home"]
    results = agent.analyze_many(texts)
    assert len(results) == 3
    assert results[1]["status"] == "empty"
    assert results[0]["label"] == "Billing & Payment"


# ---- Urgency rules ----------------------------------------------------------

def test_urgency_low_for_simple_question():
    level, score, reasons = agent.score_urgency("how do I add a line", "how do i add a line")
    assert (level, score, reasons) == ("Low", 0, [])


def test_urgency_medium_for_outage_only():
    level, score, _ = agent.score_urgency("internet is down", "internet is down")
    assert (level, score) == ("Medium", 2)


def test_urgency_high_for_repeated_outage():
    level, _, reasons = agent.score_urgency(
        "internet down AGAIN for 3 days", "internet down again for 3 days")
    assert level == "High"
    assert "Outage or service down" in reasons
    assert "Repeated or ongoing problem" in reasons


def test_urgency_high_for_emergency_alone():
    level, score, _ = agent.score_urgency(
        "cant reach 911 from my phone", "cant reach 911 from my phone")
    assert (level, score) == ("High", 4)


def test_caps_ignore_handles_and_short_words():
    assert agent.count_caps_words("@ATT @VZW OK I AM") == 0
    assert agent.count_caps_words("NOTHING WORKS here") == 2


def test_shouting_adds_a_point():
    _, quiet, _ = agent.score_urgency("my bill is wrong", "my bill is wrong")
    _, loud, _ = agent.score_urgency("my bill is wrong!!", "my bill is wrong")
    assert loud == quiet + 1


def test_urgency_with_missing_original():
    level, _, _ = agent.score_urgency(None, "")
    assert level == "Low"


def test_high_urgency_ticket_is_escalated():
    result = agent.analyze_tweet(
        "@VerizonSupport my internet has been down for 3 days AGAIN!! unacceptable")
    assert result["urgency"] == "High"
    assert result["ticket"]["suggested_action"].startswith("Escalate")


# ---- Ticket -----------------------------------------------------------------

def test_ticket_id_is_stable_for_same_text():
    a = agent.make_ticket("same text", "Billing & Payment", 0.9, "Low", False)
    b = agent.make_ticket("same text", "Billing & Payment", 0.9, "Low", False)
    assert a["ticket_id"] == b["ticket_id"]
    assert a["ticket_id"].startswith("TT-")


def test_summary_strips_handles_and_links():
    assert agent.make_summary("@ATT my bill https://t.co/x is wrong") == "my bill is wrong"


# ---- LLM reply --------------------------------------------------------------

def test_template_used_when_ollama_down():
    result = agent.analyze_tweet("@ATT my bill is wrong")
    assert result["response_source"] == "template"
    assert result["response"] == agent.TEMPLATE_REPLIES["Billing & Payment"]


class FakeMessage:
    def __init__(self, content):
        self.content = content


class FakeLLM:
    def __init__(self, content=None, error=False):
        self.content = content
        self.error = error
        self.prompts = []

    def generate(self, messages):
        self.prompts.append(messages[0]["content"][0]["text"])
        if self.error:
            raise RuntimeError("model crashed")
        return FakeMessage(self.content)


def test_llm_reply_used_when_available(monkeypatch):
    fake = FakeLLM('"So sorry about that charge. Please DM us your account number."')
    monkeypatch.setattr(agent, "ollama_available", lambda: True)
    monkeypatch.setattr(agent, "get_llm", lambda: fake)
    result = agent.analyze_tweet("@ATT why was I charged twice on my bill")
    assert result["response_source"] == "llm"
    assert result["response"] == "So sorry about that charge. Please DM us your account number."
    assert "Billing & Payment" in fake.prompts[0]


@pytest.mark.parametrize("fake", [FakeLLM(error=True), FakeLLM(""), FakeLLM(None)])
def test_llm_failure_falls_back_to_template(monkeypatch, fake):
    monkeypatch.setattr(agent, "ollama_available", lambda: True)
    monkeypatch.setattr(agent, "get_llm", lambda: fake)
    result = agent.analyze_tweet("@ATT why was I charged twice on my bill")
    assert result["response_source"] == "template"


def test_llm_skipped_when_use_llm_false(monkeypatch):
    fake = FakeLLM("should not be used")
    monkeypatch.setattr(agent, "ollama_available", lambda: True)
    monkeypatch.setattr(agent, "get_llm", lambda: fake)
    result = agent.analyze_tweet("@ATT my bill is wrong", use_llm=False)
    assert result["response_source"] == "template"
    assert fake.prompts == []


def test_llm_not_called_for_low_confidence(monkeypatch):
    fake = FakeLLM("should not be used")
    monkeypatch.setattr(agent, "ollama_available", lambda: True)
    monkeypatch.setattr(agent, "get_llm", lambda: fake)
    result = agent.analyze_tweet("zzqx blorpt fnargle")
    assert fake.prompts == []
    assert result["response"] == agent.HUMAN_REVIEW_REPLY


# ---- Real smolagents -> LiteLLM -> Ollama wiring, against a fake server -----

class FakeOllama(BaseHTTPRequestHandler):
    received = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOllama.received.append((self.path, body))
        reply = {
            "model": "qwen2.5:3b",
            "created_at": "2026-12-01T00:00:00Z",
            "message": {"role": "assistant", "content": "Sorry about the outage. Please DM us your zip code."},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 10,
            "eval_count": 12,
        }
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def test_real_litellm_call_reaches_ollama_chat_endpoint(monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), FakeOllama)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        monkeypatch.setattr(agent, "OLLAMA_URL", url)
        monkeypatch.setattr(agent, "_llm", None)
        monkeypatch.setattr(agent, "ollama_available", lambda: True)
        reply, source = agent.generate_reply(
            "@Ask_Spectrum internet down", "Network & Connectivity", "Medium")
    finally:
        server.shutdown()
        monkeypatch.setattr(agent, "_llm", None)

    assert source == "llm"
    assert reply == "Sorry about the outage. Please DM us your zip code."
    path, body = FakeOllama.received[-1]
    assert path == "/api/chat"
    assert body["model"] == "qwen2.5:3b"


# ---- Batch -------------------------------------------------------------------

def test_run_batch_with_labels_reports_correct_column():
    df = pd.read_csv(ROOT / "hard_tweets.csv")
    calls = []
    out = agent.run_batch(df, on_progress=calls.append)
    assert len(out) == 20
    assert "true_label" in out.columns and "correct" in out.columns
    assert calls[-1] == 1.0
    assert out["predicted_label"].isin(LABELS).all()


def test_run_batch_without_labels():
    df = pd.DataFrame({"text": ["my bill is wrong", None]})
    out = agent.run_batch(df)
    assert "correct" not in out.columns
    assert pd.isna(out.loc[1, "ticket_id"])


def test_run_batch_accepts_alternate_column_name():
    df = pd.DataFrame({"tweet": ["no signal at home"]})
    out = agent.run_batch(df)
    assert out.loc[0, "predicted_label"] == "Network & Connectivity"


def test_run_batch_rejects_missing_text_column():
    with pytest.raises(ValueError):
        agent.run_batch(pd.DataFrame({"body": ["x"]}))


def test_run_batch_empty_frame():
    out = agent.run_batch(pd.DataFrame({"text": []}))
    assert len(out) == 0
