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
    assert any(m.label == "Best price" for m in at.metric)


def test_quickcommerce_category_sets_reference_price_and_cost():
    at = _app()
    sb = next(s for s in at.selectbox if s.label == "Category" and any("Snack" in o for o in s.options))
    idx = next(i for i, o in enumerate(sb.options) if o.startswith("Coffee"))
    sb.select(sb.options[idx]).run()
    vals = {n.label: n.value for n in at.number_input}
    ref = vals["Typical market price (₹)"]
    assert ref > 0
    assert vals["Your cost per unit (₹)"] == round(ref * 0.55)          # assumed cost ratio
    at.text_input[0].input("Masala chips 150 g").run()
    at.button[1].click().run()
    assert not at.exception
    assert any("Masala chips 150 g" in m.value for m in at.markdown)
    assert any(m.label == "Best price" for m in at.metric)
    assert any("Biggest unknown" in m.value for m in at.markdown)


def test_platform_changes_default_commission():
    at = _app()
    sb = next(s for s in at.selectbox if s.label == "Platform")
    sb.select("zepto").run()
    comm = next(s for s in at.slider if s.label == "Platform commission %")
    assert comm.value == 11.0                                          # Zepto mid (assumed)


def test_ecommerce_your_profit_adds_up():
    at = _app()
    at.button[0].click().run()
    t = at.tabs[0]
    assert "Your profit" in [s.value for s in t.subheader]
    df = t.dataframe[0].value                       # Your profit table
    vals = dict(zip(df.iloc[:, 0], df.iloc[:, 1]))
    parts = sum(v for k, v in vals.items() if k != "Your profit")
    assert parts == __import__("pytest").approx(vals["Your profit"], abs=0.01)


def test_ecommerce_self_ship_shows_courier_row():
    at = _app()
    sb = next(s for s in at.selectbox if s.label == "Fulfilment channel")
    ni = next(n for n in at.number_input if n.label.startswith("Own courier"))
    sb.select("self_ship")              # form widgets apply on submit, so set both, then submit once
    ni.set_value(60.0)
    at.button[0].click().run()
    df = at.tabs[0].dataframe[0].value
    vals = dict(zip(df.iloc[:, 0], df.iloc[:, 1]))
    assert vals["Your courier (Self Ship)"] == -60.0
    assert not at.exception
