"""Streamlit demo UI.  Run:  streamlit run app/streamlit_app.py   ->  http://localhost:8501

Two tabs:
  1. Amazon India  - sales proxy ESTIMATED FROM DATA + official fee schedule (+ assumed scenarios)
  2. Quick commerce - SCENARIO ANALYSIS under stated assumptions
Calls src/service.py directly (the same layer the FastAPI service uses), so it runs without the API.
Prototype only: no real users, sellers or live platform data.
"""
from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import service  # noqa: E402

# dataviz reference palette (light): categorical slots in fixed order, recessive grid, text inks
SERIES = {"data-only (model response)": "#257de0", "assumed response -1.5": "#f2a600",
          "assumed response -2.5": "#f47230", "assumed response -4": "#00b894"}
TEXT, MUTED, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
THRESHOLDS = [300, 500, 1000]

st.set_page_config(page_title="Seller Pricing Optimizer (India) - prototype", page_icon="💹", layout="wide")


@st.cache_data(show_spinner=False)
def categories() -> pd.DataFrame:
    return pd.DataFrame(service.list_categories())


@st.cache_data(show_spinner=False)
def fee_categories() -> list[str]:
    return service.list_fee_categories()


@st.cache_data(show_spinner="Computing profit curves...")
def recommend(**kw) -> dict:
    return service.recommend_ecommerce(**kw)


@st.cache_data(show_spinner=False)
def qc_categories(typical_only: bool) -> list[dict]:
    return service.list_qc_categories(typical_only)


@st.cache_data(show_spinner=False)
def qc_cost_ratio() -> float:
    return float(service.qc.load_assumptions()["cost_ratio_of_reference_price"])


@st.cache_data(show_spinner="Running 27 scenarios...")
def simulate(**kw) -> dict:
    return service.simulate_quickcommerce(**kw)


def rs(x, d=0) -> str:
    return "–" if x is None else f"₹{x:,.{d}f}"


def limitations_banner(kind: str, lines: list[str]) -> None:
    st.warning(f"**{kind}** — " + lines[0])
    with st.expander("All limitations"):
        for line in lines:
            st.markdown(f"- {line}")


def style(chart: alt.Chart) -> alt.Chart:
    return chart.configure_axis(gridColor=GRID, domainColor=GRID, labelColor=MUTED, titleColor=MUTED,
                                tickColor=GRID).configure_view(strokeWidth=0).configure_legend(
        labelColor=TEXT, titleColor=MUTED, orient="bottom")


# --------------------------------------------------------------------- page ----
st.title("Seller Pricing Optimizer (India)")
st.caption("Commission-aware price recommendations for marketplace sellers. **Prototype** built on a public "
           "Amazon India listings snapshot and Amazon's published fee schedule; quick-commerce figures are "
           "assumptions. Not a live platform; no real users or sellers.")

tab_ecom, tab_qc = st.tabs(["🛒 Amazon India — estimated from data", "⚡ Quick commerce — scenario analysis"])

# ============================================================ E-COMMERCE TAB ====
with tab_ecom:
    res0 = service.LIMITATIONS_ECOMMERCE
    limitations_banner("Model-estimated, not observed", res0)
    cats = categories()

    with st.form("ecom"):
        c1, c2, c3, c4 = st.columns([2.2, 1, 1, 1.2])
        labels = [f"{r.category}  (median ₹{r.median_price:,.0f})" for r in cats.itertuples()]
        default = next((i for i, c in enumerate(cats["category"]) if c == "Men's Shoes"), 0)
        pick = c1.selectbox("Category", range(len(cats)), index=default, format_func=lambda i: labels[i])
        cost = c2.number_input("Unit cost (₹)", min_value=0.0, value=450.0, step=10.0)
        weight = c3.number_input("Shipping weight (g)", min_value=1.0, value=500.0, step=50.0)
        channel = c4.selectbox("Fulfilment channel", ["FC", "easy_ship", "self_ship"],
                               format_func={"FC": "Fulfilled by Amazon (FC)", "easy_ship": "Easy Ship",
                                            "self_ship": "Self Ship"}.get)
        with st.expander("Optional: existing listing, fee settings"):
            a1, a2, a3, a4 = st.columns(4)
            current = a1.number_input("Current price (₹, 0 = none)", min_value=0.0, value=0.0, step=10.0)
            reviews = a2.number_input("Reviews (0 = new listing)", min_value=0, value=0, step=1)
            stars = a3.number_input("Star rating (0 = none)", min_value=0.0, max_value=5.0, value=0.0, step=0.1)
            list_price = a4.number_input("List price / MRP shown (₹, 0 = none)", min_value=0.0, value=0.0)
            b1, b2, b3, b4 = st.columns(4)
            step_level = b1.selectbox("STEP level", ["standard", "premium_advanced", "basic"])
            region = b2.selectbox("Shipping region (FC)", ["national", "regional"])
            include_gst = b3.toggle("Add 18% GST on fees", value=True,
                                    help="Off = GST-registered seller claiming input tax credit")
            courier = b4.number_input("Own courier cost (Self Ship, ₹)", min_value=0.0, value=0.0)
            fee_opts = ["(category default)"] + fee_categories()
            fee_pick = st.selectbox("Amazon fee category (override)", fee_opts)
        go = st.form_submit_button("Recommend price", type="primary")

    if go or "ecom_done" in st.session_state:
        st.session_state["ecom_done"] = True
        try:
            r = recommend(category=cats.iloc[pick]["category"], cost=cost, weight_g=weight, channel=channel,
                          current_price=current or None, reviews=int(reviews), stars=stars or None,
                          list_price=list_price or None,
                          fee_category=None if fee_pick.startswith("(") else fee_pick,
                          self_ship_cost=courier if channel == "self_ship" else 0.0,
                          step_level=step_level, region=region, include_gst=include_gst)
        except Exception as e:  # surface validation problems in the UI
            st.error(f"Could not compute: {e}")
            st.stop()

        st.markdown(f"**Fee category:** {r['inputs']['fee_category']} · **Category median:** "
                    f"{rs(r['category_median_price'])} · **Search band:** {rs(r['search_band'][0])} – "
                    f"{rs(r['search_band'][1])}")
        if not r["feasible"]:
            st.error(r["message"])
            st.stop()

        d = r["data_only"]
        scen = r["assumed_response_scenarios"]
        cols = st.columns(1 + len(scen))
        cols[0].metric("Data-only (model response)", rs(d["recommended_price"]),
                       help="Uses the fitted model's own price response.")
        cols[0].caption(("⚠️ at the band cap — the data's price response is too weak to bound the price. "
                         if d["at_band_edge"] else "") + f"Unit profit {rs(d['unit_profit'])}. "
                        "*Confidence: estimated from data.*")
        for col, s in zip(cols[1:], scen):
            col.metric(f"Assumed response {s['elasticity']:g}", rs(s["recommended_price"]))
            t = s["nearest_fee_threshold"]
            near = f" · {abs(t['distance']):.0f} below ₹{t['threshold']:,}" if -50 <= t["distance"] <= 0 else ""
            col.caption(f"Unit profit {rs(s['unit_profit'])} · near-optimal {rs(s['near_optimal_range'][0])}–"
                        f"{rs(s['near_optimal_range'][1])}{near}. *Confidence: assumed response.*")

        # ---- profit curves
        curve = pd.DataFrame(r["profit_curve"])
        long = []
        for col_name, label in [("expected_profit_data_only", "data-only (model response)")] + [
                (f"expected_profit_assumed_{s['elasticity']:g}", f"assumed response {s['elasticity']:g}") for s in scen]:
            v = curve[col_name].where(curve["feasible"])
            long.append(pd.DataFrame({"price": curve["price"], "index": 100 * v / v.max(), "regime": label,
                                      "unit_profit": curve["unit_profit"]}))
        long = pd.concat(long).dropna()
        lo, hi = curve["price"].min(), curve["price"].max()
        rules = pd.DataFrame({"price": [t for t in THRESHOLDS if lo <= t <= hi]})
        x = alt.X("price:Q", title="price (₹)", scale=alt.Scale(domain=[lo, hi]))
        rule_layer = alt.Chart(rules).mark_rule(color=REF, strokeDash=[4, 4]).encode(x="price:Q") if len(rules) else None

        unit = alt.Chart(curve).mark_line(color=TEXT, strokeWidth=2).encode(
            x=x, y=alt.Y("unit_profit:Q", title="unit profit after fees (₹)"),
            tooltip=[alt.Tooltip("price:Q", format=",.0f"), alt.Tooltip("unit_profit:Q", format=",.1f"),
                     alt.Tooltip("fees:Q", format=",.1f", title="total fees")]).properties(
            height=210, title="Unit profit — drops at fee thresholds (dashed)")
        lines = alt.Chart(long).mark_line(strokeWidth=2).encode(
            x=x, y=alt.Y("index:Q", title="expected profit proxy (best = 100)", scale=alt.Scale(domain=[0, 105])),
            color=alt.Color("regime:N", title=None, scale=alt.Scale(domain=list(SERIES), range=list(SERIES.values()))),
            tooltip=["regime:N", alt.Tooltip("price:Q", format=",.0f"), alt.Tooltip("index:Q", format=".0f")]
        ).properties(height=280, title="Expected profit proxy by price-response assumption")
        top = unit + rule_layer if rule_layer is not None else unit
        bot = lines + rule_layer if rule_layer is not None else lines
        st.altair_chart(style(alt.vconcat(top, bot).resolve_scale(color="independent")), width="stretch")
        st.caption("Model-estimated, not observed. Curves are for comparing prices of this product only.")

        # ---- fee breakdown + comparison
        f1, f2 = st.columns(2)
        with f1:
            st.subheader("Fee breakdown")
            opts = {f"data-only ({rs(d['recommended_price'])})": d["fee_breakdown"]} | {
                f"assumed {s['elasticity']:g} ({rs(s['recommended_price'])})": s["fee_breakdown"] for s in scen}
            which = st.selectbox("At price", list(opts))
            fb = opts[which]
            st.dataframe(pd.DataFrame({
                "component": ["referral", "closing", "weight handling", "pick & pack", "storage", "GST on fees",
                              "total fees"],
                "₹": [fb["referral"], fb["closing"], fb["weight_handling"], fb["pick_and_pack"], fb["storage"],
                      fb["gst"], fb["total_fees"]]}), hide_index=True, width="stretch")
            st.caption(f"Referral rate at this price: {fb['referral_pct']:g}% of the whole price. "
                       "*Confidence: official fee schedule (2026-11-28).*")
        with f2:
            if r.get("current_vs_recommended"):
                st.subheader("Current vs recommended")
                cmp = pd.DataFrame(r["current_vs_recommended"])
                cmp["change in profit proxy"] = (cmp["recommended_expected_profit_proxy"]
                                                 / cmp["current_expected_profit_proxy"] - 1).map(
                    lambda v: f"{v:+.0%}" if pd.notna(v) and abs(v) < 100 else "n/a")
                st.dataframe(cmp[["regime", "current_price", "recommended_price", "current_unit_profit",
                                  "change in profit proxy"]], hide_index=True, width="stretch")
                st.caption("Each row scores both prices under the same assumption. Model-estimated, not observed.")
            else:
                st.subheader("Runner-up prices (data-only)")
                st.write(", ".join(rs(p) for p in d["runner_up_prices"]) or "–")
                st.caption(f"Uncertainty range across models and ±30% response tilt: {rs(d['uncertainty_range'][0])}"
                           f" – {rs(d['uncertainty_range'][1])}. Add a current price above to compare.")

# ======================================================== QUICK-COMMERCE TAB ====
with tab_qc:
    limitations_banner("Scenario analysis — assumptions, not data", service.LIMITATIONS_QC)

    # Category picker sits OUTSIDE the form so the price/cost defaults update as soon as it changes.
    k1, k2 = st.columns([3, 1])
    show_all = k2.toggle("Show all categories", value=False,
                         help="Off = groups dark stores typically stock (Grocery, Personal Care, Beauty, Pet, "
                              "Home & Kitchen, Mobile, Office). This list is an assumption.")
    qcats = qc_categories(not show_all)
    qlabels = [f"{c['category']}  ·  {c['parent_group']}  (median ₹{c['reference_price']:,.0f})" for c in qcats]
    qdefault = next((i for i, c in enumerate(qcats) if c["category"] == "Snack Foods"), 0)
    qpick = k1.selectbox("Product category", range(len(qcats)), index=qdefault, format_func=lambda i: qlabels[i],
                         help="Sets the reference price to the category's Amazon-snapshot median. Quick-commerce "
                              "commission data by category does not exist, so commission stays platform-level.")
    qcat = qcats[qpick]
    ref_default = float(round(qcat["reference_price"]))
    cost_default = float(round(ref_default * qc_cost_ratio()))

    with st.form("qc"):
        q1, q2, q3 = st.columns(3)
        platform = q1.selectbox("Platform", ["blinkit", "zepto", "instamart"], format_func=str.title)
        qcost = q2.number_input("Unit cost (₹)", min_value=0.0, value=cost_default, step=5.0,
                                key=f"qcost_{qcat['category']}",
                                help=f"Default = assumed {qc_cost_ratio():.0%} of the reference price. Enter your own.")
        ref = q3.number_input("Reference (typical market) price (₹)", min_value=1.0, value=ref_default, step=5.0,
                              key=f"qref_{qcat['category']}",
                              help="Default = Amazon-snapshot median for the category (often multi-packs; "
                                   "a quick-commerce single pack may be cheaper). Enter your own.")
        s1, s2, s3, s4 = st.columns(4)
        comm = s1.slider("Commission %  (third-party range 2–22)", 0.0, 30.0, 10.0, 0.5)
        disc = s2.slider("Seller-funded discount %  (assumed)", 0.0, 40.0, 5.0, 0.5)
        days = s3.slider("Days in dark store  (assumed; Zepto storage)", 0, 90, 21)
        sens = s4.slider("Demand sensitivity  (assumed)", -6.0, -0.2, -2.5, 0.1,
                         help="d log(sales) / d log(price). -0.5 ≈ what the Amazon data implies (weak, confounded).")
        qgo = st.form_submit_button("Simulate", type="primary")

    if qgo or "qc_done" in st.session_state:
        st.session_state["qc_done"] = True
        q = simulate(platform=platform, cost=qcost, reference_price=ref, category=qcat["category"],
                     commission_pct=comm, discount_pct=disc, days_in_store=days, sensitivity=sens)
        st.markdown(f"**{qcat['category']}** on **{platform.title()}** · reference price {rs(ref)} · "
                    f"cost {rs(qcost)}")
        rec = q["recommended"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Best price (your assumptions)", rs(rec["price"]))
        if rec["at_band_cap"]:
            m1.caption("⚠️ at the 1.6× cap — profit keeps rising with price under these assumptions.")
        if rec["unit_economics"]:
            ue = rec["unit_economics"]
            m2.metric("Unit profit", rs(ue["unit_profit"], 1))
            m3.metric("Margin", f"{100 * ue['unit_profit'] / rec['price']:.0f}% of price")
            st.dataframe(pd.DataFrame({
                "item": ["customer pays (after seller discount)", "commission", "per-unit platform fees",
                         "GST on fees", "your cost", "unit profit"],
                "₹": [ue["received"], -ue["commission"], -ue["per_unit_fees"], -ue["gst"], -qcost,
                      ue["unit_profit"]]}), hide_index=True)
        else:
            st.error("No price in 0.6×–1.6× of the reference price covers cost and fees under these assumptions.")
        st.caption("Not modelled for this platform (no figure found): " + ", ".join(q["not_modelled"]) +
                   ". *Confidence: third-party estimates + assumptions.*")

        st.subheader("How robust is this price?")
        rsum = q["regret_summary"]
        if rsum["median_pct"] is not None:
            st.markdown(f"If one of 27 alternative scenarios (commission × sensitivity × discount, low/your/high) is "
                        f"true instead, keeping this price loses a median **{rsum['median_pct']:.0f}%** (worst "
                        f"**{rsum['worst_pct']:.0f}%**) of the best achievable profit proxy.")
        g = pd.DataFrame(q["scenario_grid"])
        g["cell"] = g.apply(lambda x: "none" if pd.isna(x["best_price"]) else
                            f"₹{x['best_price']:,.0f}{'*' if x['at_band_cap'] else ''} ({x['regret_pct']:.0f}%)", axis=1)
        piv = g.pivot_table(index=["commission_pct", "discount_pct"], columns="sensitivity_value",
                            values="cell", aggfunc="first")
        piv.columns = [f"sensitivity {c:g}" for c in piv.columns]
        piv.index = [f"commission {c:g}%, discount {d:g}%" for c, d in piv.index]
        st.dataframe(piv, width="stretch")
        st.caption("Cell = best price for that scenario (* = band cap) and, in brackets, the profit proxy lost by "
                   "keeping your price instead. Scenario analysis, not validated.")
