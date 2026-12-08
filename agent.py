"""TelcoTriage agent (November Tasks #3 and #4).

analyze_tweet(text) cleans and classifies a tweet, scores its urgency, writes a
reply, and builds a mock support ticket. The classifier is the frozen model in
models/. The reply comes from a local Ollama model (qwen2.5:3b) through
smolagents' LiteLLMModel. If Ollama isn't running, a template reply is used
instead, so the app never crashes during a demo.
"""

import hashlib
import json
import re
import urllib.request
from datetime import datetime
from pathlib import Path

import joblib

from preprocess import clean_text, is_missing, load_vectorizer

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "classifier.joblib"

# Below this confidence the tweet goes to a human instead of trusting the label.
# Picked on the validation set: at 0.5, 7.5% of tweets are flagged and 39 of the
# 42 validation errors fall in the flagged group.
CONFIDENCE_THRESHOLD = 0.5

OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "ollama_chat/qwen2.5:3b"

# ---------------------------------------------------------------------------
# Urgency scoring rules (documented in README.md)
# Each rule adds points. Total 0-1 = Low, 2-3 = Medium, 4+ = High.
# Keyword rules run on the cleaned text; caps and "!" checks use the original.
# ---------------------------------------------------------------------------

OUTAGE_RE = re.compile(
    r"\b(outage|outages|down|no service|no signal|no internet|not working|"
    r"doesnt work|wont work|cant call|cant make calls|cant connect|"
    r"dead zone|lost service|no bars|zero bars|sos|dropped calls|"
    r"calls keep dropping|keeps dropping)\b"
)
REPEAT_RE = re.compile(
    r"\b(again|still|keeps|keep happening|keep dropping|keep crashing|"
    r"keep freezing|keep restarting|every day|everyday|every time|"
    r"third time|second time|multiple times|for days|for weeks|for hours|"
    r"\d+ (hours|hrs|days|weeks|months)|all day|all week|since yesterday|"
    r"since last)\b"
)
FRUSTRATION_RE = re.compile(
    r"\b(worst|ridiculous|unacceptable|terrible|horrible|awful|pathetic|"
    r"fed up|sick of|tired of|frustrated|frustrating|angry|furious|joke|"
    r"useless|wtf|smh|ugh)\b"
)
CHURN_RE = re.compile(r"\b(cancel|cancelling|canceling|switch|switching|leaving|leave)\b")
CRITICAL_RE = re.compile(
    r"\b(emergency|911|hospital|medical|work from home|wfh|my business|"
    r"lost my job|cant work)\b"
)

URGENCY_RULES = [
    ("Outage or service down", OUTAGE_RE, 2),
    ("Repeated or ongoing problem", REPEAT_RE, 2),
    ("Frustration language", FRUSTRATION_RE, 1),
    ("Threat to cancel or switch", CHURN_RE, 1),
    ("Safety, work or business impact", CRITICAL_RE, 4),
]

SUGGESTED_ACTIONS = {
    "Billing & Payment":
        "Review recent charges on the account and explain or reverse any incorrect charge.",
    "Network & Connectivity":
        "Check for known outages at the customer's location and run a line or signal test.",
    "Device & Technical Support":
        "Walk the customer through troubleshooting for their device, then book a repair or replacement if needed.",
    "Account & Plan Management":
        "Verify the account and help the customer change, upgrade or fix their plan settings.",
    "Cancellation & Retention":
        "Route to the retention team to understand why the customer wants to leave and present offers.",
}

TEMPLATE_REPLIES = {
    "Billing & Payment":
        "Sorry about the trouble with your bill. Please DM us your account details and we'll go through the charges with you.",
    "Network & Connectivity":
        "Sorry you're having trouble with your connection. Please DM us your zip code and we'll check for issues in your area.",
    "Device & Technical Support":
        "Sorry your device is giving you trouble. Please DM us the model and what's happening and we'll help you fix it.",
    "Account & Plan Management":
        "Happy to help with your account. Please DM us the details and we'll sort out your plan.",
    "Cancellation & Retention":
        "We're sorry to hear you're thinking of leaving. Please DM us so we can understand what went wrong and try to make it right.",
}

HUMAN_REVIEW_REPLY = (
    "Thanks for reaching out. We've passed your message to a member of our team, "
    "who will follow up with you shortly."
)

# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

_vectorizer = None
_classifier = None


def load_models():
    global _vectorizer, _classifier
    if _vectorizer is None:
        _vectorizer = load_vectorizer()
    if _classifier is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"No model at {MODEL_PATH}. Run `python train_model.py` first."
            )
        _classifier = joblib.load(MODEL_PATH)
    return _vectorizer, _classifier


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def classify(cleaned_text):
    """Return (label, confidence, all_scores) for one cleaned tweet."""
    vectorizer, classifier = load_models()
    features = vectorizer.transform([cleaned_text])
    probabilities = classifier.predict_proba(features)[0]

    scores = {}
    for label, probability in zip(classifier.classes_, probabilities):
        scores[str(label)] = round(float(probability), 4)

    best_label = max(scores, key=scores.get)
    return best_label, scores[best_label], scores


# ---------------------------------------------------------------------------
# Urgency
# ---------------------------------------------------------------------------

def count_caps_words(original_text):
    """Count shouted words like 'NOTHING WORKS', ignoring @handles and short words."""
    count = 0
    for word in str(original_text).split():
        if word.startswith("@") or word.startswith("#"):
            continue
        letters = re.sub(r"[^A-Za-z]", "", word)
        if len(letters) >= 3 and letters.isupper():
            count += 1
    return count


def score_urgency(original_text, cleaned_text):
    """Return (level, score, reasons) using the rules above."""
    score = 0
    reasons = []

    for reason, pattern, points in URGENCY_RULES:
        if pattern.search(cleaned_text):
            score += points
            reasons.append(reason)

    original = "" if is_missing(original_text) else str(original_text)
    if count_caps_words(original) >= 2 or "!!" in original:
        score += 1
        reasons.append("Shouting (caps or repeated !)")

    if score >= 4:
        level = "High"
    elif score >= 2:
        level = "Medium"
    else:
        level = "Low"
    return level, score, reasons


# ---------------------------------------------------------------------------
# LLM reply
# ---------------------------------------------------------------------------

_llm = None
_ollama_checked = False
_ollama_up = False


def ollama_available():
    """Check once whether a local Ollama server is reachable."""
    global _ollama_checked, _ollama_up
    if not _ollama_checked:
        try:
            with urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=2) as response:
                _ollama_up = response.status == 200
        except Exception:
            _ollama_up = False
        _ollama_checked = True
    return _ollama_up


def get_llm():
    global _llm
    if _llm is None:
        from smolagents import LiteLLMModel
        _llm = LiteLLMModel(model_id=OLLAMA_MODEL, api_base=OLLAMA_URL, timeout=60)
    return _llm


def build_prompt(original_text, label, urgency):
    return (
        "You are a customer support agent for a US telecom company replying on Twitter.\n"
        f"Customer tweet: \"{original_text}\"\n"
        f"Issue category: {label}\n"
        f"Urgency: {urgency}\n\n"
        "Write one reply to the customer. Rules:\n"
        "- At most 2 sentences and under 280 characters.\n"
        "- Be warm and specific to their problem.\n"
        "- Do not promise refunds, credits or fix times.\n"
        "- Ask them to send a direct message (DM) with the details we need.\n"
        "- No hashtags, no emojis, no signature.\n"
        "Reply with the message text only."
    )


def generate_reply(original_text, label, urgency, use_llm=True):
    """Return (reply_text, source) where source is 'llm' or 'template'."""
    if use_llm and ollama_available():
        try:
            messages = [{
                "role": "user",
                "content": [{"type": "text", "text": build_prompt(original_text, label, urgency)}],
            }]
            response = get_llm().generate(messages)
            reply = (response.content or "").strip().strip('"')
            if reply:
                return reply, "llm"
        except Exception:
            pass
    return TEMPLATE_REPLIES[label], "template"


# ---------------------------------------------------------------------------
# Ticket
# ---------------------------------------------------------------------------

def make_summary(original_text, max_words=20):
    """Readable one-line summary: the tweet without handles or links, trimmed."""
    text = re.sub(r"@\w+", " ", str(original_text))
    text = re.sub(r"(?:https?://|www\.)\S+", " ", text, flags=re.IGNORECASE)
    words = text.split()
    if len(words) > max_words:
        return " ".join(words[:max_words]) + "..."
    return " ".join(words)


def make_ticket(original_text, label, confidence, urgency, needs_human):
    ticket_id = "TT-" + hashlib.md5(str(original_text).encode()).hexdigest()[:6].upper()
    action = SUGGESTED_ACTIONS[label]
    if needs_human:
        action = "Low model confidence: a human should confirm the category first. " + action
    elif urgency == "High":
        action = "Escalate to a senior agent. " + action
    return {
        "ticket_id": ticket_id,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "category": label,
        "urgency": urgency,
        "confidence": confidence,
        "assigned_to": "Human review queue" if needs_human else label + " team",
        "summary": make_summary(original_text),
        "suggested_action": action,
    }


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def analyze_tweet(text, use_llm=True):
    """Run the full agent on one tweet and return a structured result."""
    cleaned = clean_text(text)

    if not cleaned:
        return {
            "status": "empty",
            "original_text": "" if is_missing(text) else str(text),
            "clean_text": "",
            "label": None,
            "confidence": 0.0,
            "scores": {},
            "needs_human": True,
            "urgency": "Low",
            "urgency_score": 0,
            "urgency_reasons": [],
            "response": "There's no text to analyze. Please enter a tweet.",
            "response_source": "none",
            "ticket": None,
        }

    label, confidence, scores = classify(cleaned)
    needs_human = confidence < CONFIDENCE_THRESHOLD
    urgency, urgency_score, reasons = score_urgency(text, cleaned)

    if needs_human:
        response, source = HUMAN_REVIEW_REPLY, "template"
    else:
        response, source = generate_reply(text, label, urgency, use_llm=use_llm)

    return {
        "status": "ok",
        "original_text": str(text),
        "clean_text": cleaned,
        "label": label,
        "confidence": confidence,
        "scores": scores,
        "needs_human": needs_human,
        "urgency": urgency,
        "urgency_score": urgency_score,
        "urgency_reasons": reasons,
        "response": response,
        "response_source": source,
        "ticket": make_ticket(text, label, confidence, urgency, needs_human),
    }


def analyze_many(texts, use_llm=False):
    """Run the agent on a list of tweets. LLM replies are off by default
    because a 3B model takes a few seconds per tweet."""
    results = []
    for text in texts:
        results.append(analyze_tweet(text, use_llm=use_llm))
    return results


def find_text_column(df):
    for candidate in ["text", "text_original", "tweet"]:
        if candidate in df.columns:
            return candidate
    return None


def run_batch(df, use_llm=False, on_progress=None):
    """Run the agent over a DataFrame of tweets for the batch tab.

    Returns a results DataFrame. If df has a `label` column, a `true_label`
    column and a `correct` column are added so accuracy can be reported.
    on_progress, if given, is called with a fraction between 0 and 1.
    """
    import pandas as pd

    text_column = find_text_column(df)
    if text_column is None:
        raise ValueError("The CSV needs a column named `text`.")

    rows = []
    total = len(df)
    for i, text in enumerate(df[text_column]):
        result = analyze_tweet(text, use_llm=use_llm)
        ticket_id = None
        if result["ticket"]:
            ticket_id = result["ticket"]["ticket_id"]
        rows.append({
            "text": result["original_text"],
            "predicted_label": result["label"],
            "confidence": result["confidence"],
            "needs_human": result["needs_human"],
            "urgency": result["urgency"],
            "response": result["response"],
            "ticket_id": ticket_id,
        })
        if on_progress is not None:
            on_progress((i + 1) / total)

    out = pd.DataFrame(rows, columns=[
        "text", "predicted_label", "confidence", "needs_human",
        "urgency", "response", "ticket_id",
    ])
    if "label" in df.columns:
        out.insert(2, "true_label", df["label"].values)
        out["correct"] = out["predicted_label"] == out["true_label"]
    return out


if __name__ == "__main__":
    import sys
    tweet = " ".join(sys.argv[1:]) or "@VerizonSupport my internet has been down for 3 days AGAIN!!"
    print(json.dumps(analyze_tweet(tweet), indent=2))
