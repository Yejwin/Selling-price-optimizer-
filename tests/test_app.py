"""Smoke test the Streamlit UI headless (streamlit.testing): both tabs render and both forms compute."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def _app():
    return AppTest.from_file(APP, default_timeout=180).run()


def test_app_renders_with_limitations_banners():
    at = _app()
    assert not at.exception
    assert len(at.tabs) == 2
    assert len(at.warning) == 2                      # one limitations banner per tab


def test_ecommerce_form_computes():
    at = _app()
    at.button[0].click().run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "Data-only (model response)" in labels
    assert any(l.startswith("Assumed response") for l in labels)


def test_quickcommerce_form_computes():
    at = _app()
    at.button[1].click().run()
    assert not at.exception
    assert any(m.label.startswith("Best price") for m in at.metric)
