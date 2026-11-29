"""Smoke test the Streamlit UI headless (streamlit.testing): both tabs render and both forms compute."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def profit_table(tab):
    """The 'Your profit' table, found by its column name (not by position on the page)."""
    return next(d.value for d in tab.dataframe if "₹ per unit" in d.value.columns)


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
    assert "Based on Amazon data" in labels
    assert any(l.startswith("If shoppers react") for l in labels)


def test_quickcommerce_form_computes():
    at = _app()
    at.button[1].click().run()
    assert not at.exception
    assert any(m.label == "Based on Amazon data" for m in at.tabs[1].metric)


def test_quickcommerce_category_sets_reference_price_and_cost():
    at = _app()
    sb = next(s for s in at.selectbox if s.label == "Category" and any("Snack" in o for o in s.options))
    idx = next(i for i, o in enumerate(sb.options) if o.startswith("Coffee"))
    sb.select(sb.options[idx]).run()
    vals = {n.label: n.value for n in at.number_input}
    ref = vals["Typical market price (₹)"]
    assert ref > 0
    assert vals["Your cost per unit (₹)"] == round(ref * 0.55)          # assumed cost ratio
    at.text_input[0].input("Masala chips 150 g")      # inside the form: applied on submit
    at.button[1].click().run()
    assert not at.exception
    assert any("Masala chips 150 g" in m.value for m in at.markdown)
    t = at.tabs[1]
    labels = [m.label for m in t.metric]
    assert "Based on Amazon data" in labels and any(l.startswith("If shoppers react") for l in labels)
    assert {"Your profit", "What matters most"} <= {h.value for h in t.subheader}


def test_platform_changes_default_commission():
    at = _app()
    sb = next(s for s in at.selectbox if s.label == "Which app?")
    sb.select("zepto").run()
    comm = next(s for s in at.slider if s.label == "App's commission %")
    assert comm.value == 11.0                                          # Zepto mid (assumed)


def test_ecommerce_your_profit_adds_up():
    at = _app()
    at.button[0].click().run()
    t = at.tabs[0]
    assert "Your profit" in [s.value for s in t.subheader]
    df = profit_table(t)
    vals = dict(zip(df.iloc[:, 0], df.iloc[:, 1]))
    parts = sum(v for k, v in vals.items() if k != "Your profit")
    assert parts == __import__("pytest").approx(vals["Your profit"], abs=0.01)


def test_ecommerce_self_ship_shows_courier_row():
    at = _app()
    sb = next(s for s in at.selectbox if s.label == "Who ships it?")
    ni = next(n for n in at.number_input if n.label.startswith("Your courier cost"))
    sb.select("self_ship")              # form widgets apply on submit, so set both, then submit once
    ni.set_value(60.0)
    at.button[0].click().run()
    df = profit_table(at.tabs[0])
    vals = dict(zip(df.iloc[:, 0], df.iloc[:, 1]))
    assert vals["Your courier"] == -60.0
    assert not at.exception


def test_quickcommerce_matches_amazon_layout_and_profit_adds_up():
    at = _app()
    at.button[0].click().run()
    at.button[1].click().run()
    assert not at.exception
    amazon, qc = at.tabs[0], at.tabs[1]
    # same building blocks on both tabs
    for t in (amazon, qc):
        assert "Your profit" in [h.value for h in t.subheader]
        assert any(m.label == "Based on Amazon data" for m in t.metric)
        assert any(s.label == "Show profit and fees at" for s in t.selectbox)
    df = profit_table(qc)
    vals = dict(zip(df.iloc[:, 0], df.iloc[:, 1]))
    parts = sum(v for k, v in vals.items() if k != "Your profit")
    assert parts == __import__("pytest").approx(vals["Your profit"], abs=0.01)


def test_shopper_reaction_note_on_both_tabs():
    at = _app()
    at.button[0].click().run()
    at.button[1].click().run()
    for t in at.tabs:
        labels = [e.label for e in t.expander]
        assert "What does 'shoppers react' mean?" in labels
    # example: 100 sales a week, price up 10% -> 100 x 1.1^reaction
    note = next(e for e in at.tabs[0].expander if e.label.startswith("What does 'shoppers react'"))
    col = note.dataframe[0].value.iloc[:, 1].tolist()
    assert col == ["about 95", "about 87", "about 79", "about 68"]
