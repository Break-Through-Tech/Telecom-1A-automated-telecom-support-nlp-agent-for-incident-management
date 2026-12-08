import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_app():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    app.run()
    return app


def test_app_starts_without_errors():
    app = load_app()
    assert not app.exception
    assert app.title[0].value.startswith("📶 TelcoTriage")


def test_example_button_fills_text_and_analyzes():
    app = load_app()
    app.button[0].click().run()
    assert "internet has been down" in app.text_area[0].value
    analyze = None
    for button in app.button:
        if button.label == "Analyze":
            analyze = button
    analyze.click().run()
    assert not app.exception
    page_text = ""
    for block in app.markdown:
        page_text += block.value
    assert "Network & Connectivity" in page_text


def test_analyze_empty_text_shows_message():
    app = load_app()
    for button in app.button:
        if button.label == "Analyze":
            button.click().run()
            break
    assert not app.exception
    assert "no text to analyze" in app.info[0].value
