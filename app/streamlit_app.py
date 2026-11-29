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


@st.cache_data(show_spinner=False)
def qc_defaults(platform: str) -> dict:
    return service.qc_platform_defaults(platform)


# Plain-language scale for the assumed demand sensitivity (d log sales / d log price).
REACTION = {"barely": -0.5, "somewhat": -1.5, "moderately": -2.5, "strongly": -4.0, "very strongly": -6.0}


@st.cache_data(show_spinner="Running 27 scenarios...")
def simulate(**kw) -> dict:
    return service.simulate_quickcommerce(**kw)


def rs(x, d=0) -> str:
    return "–" if x is None else f"₹{x:,.{d}f}"


def limitations_banner(headline: str, lines: list[str]) -> None:
    st.warning(headline)
    with st.expander("What this can and can't tell you"):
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
    limitations_banner("Estimated from a public Amazon India listings snapshot: model-estimated, not observed.",
                       service.LIMITATIONS_ECOMMERCE)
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

        # ---- your profit + fee breakdown at a chosen recommended price
        opts = {f"data-only: {rs(d['recommended_price'])}": (d["recommended_price"], d["unit_profit"],
                                                             d["fee_breakdown"])} | {
            f"assumed response {s['elasticity']:g}: {rs(s['recommended_price'])}":
                (s["recommended_price"], s["unit_profit"], s["fee_breakdown"]) for s in scen}
        which = st.selectbox("Show profit and fees at", list(opts),
                             index=min(2, len(opts) - 1),
                             help="Pick which recommended price to break down.")
        price_sel, unit_sel, fb = opts[which]
        courier_sel = courier if channel == "self_ship" else 0.0

        f1, f2 = st.columns(2)
        with f1:
            st.subheader("Your profit")
            p1, p2 = st.columns(2)
            p1.metric("Profit per unit", rs(unit_sel, 1))
            p2.metric("Margin", f"{100 * unit_sel / price_sel:.0f}%")
            rows = [("Customer pays", price_sel), ("Amazon fees (incl. GST)", -fb["total_fees"])]
            if courier_sel:
                rows.append(("Your courier (Self Ship)", -courier_sel))
            rows += [("Your cost", -cost), ("Your profit", unit_sel)]
            st.dataframe(pd.DataFrame(rows, columns=["", "₹ per unit"]), hide_index=True, width="stretch",
                         column_config={"₹ per unit": st.column_config.NumberColumn(format="₹%.1f")})
            st.caption("Profit after Amazon's fees and your cost, for one unit sold at this price.")
        with f2:
            st.subheader("Amazon fee breakdown")
            st.dataframe(pd.DataFrame({
                "component": ["referral", "closing", "weight handling", "pick & pack", "storage", "GST on fees",
                              "total fees"],
                "₹": [fb["referral"], fb["closing"], fb["weight_handling"], fb["pick_and_pack"], fb["storage"],
                      fb["gst"], fb["total_fees"]]}), hide_index=True, width="stretch",
                column_config={"₹": st.column_config.NumberColumn(format="₹%.1f")})
            st.caption(f"Referral rate at this price: {fb['referral_pct']:g}% of the whole price. "
                       "*Confidence: official fee schedule (2026-11-28).*")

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
    limitations_banner("Scenario analysis: built on assumptions and third-party fee estimates, not on sales data.",
                       service.LIMITATIONS_QC)

    # Product, category and platform sit outside the form so the defaults below update immediately.
    r1, r2, r3 = st.columns([1.4, 2, 1])
    pname = r1.text_input("Product name (optional)", placeholder="e.g. Masala chips 150 g",
                          help="Just a label for your product. The calculation uses the price and cost below.")
    show_all = st.session_state.get("qc_show_all", False)
    qcats = qc_categories(not show_all)
    qdefault = next((i for i, c in enumerate(qcats) if c["category"] == "Snack Foods"), 0)
    qpick = r2.selectbox("Category", range(len(qcats)), index=qdefault,
                         format_func=lambda i: f"{qcats[i]['category']}  (typical ₹{qcats[i]['reference_price']:,.0f})",
                         help="Fills in a typical price from the Amazon India data. Edit it if you know better.")
    platform = r3.selectbox("Platform", ["blinkit", "zepto", "instamart"], format_func=str.title)
    st.toggle("Show all categories", key="qc_show_all",
              help="Off = categories quick-commerce stores usually stock (our assumption).")
    qcat = qcats[qpick]
    pdef = qc_defaults(platform)
    ref_default = float(round(qcat["reference_price"]))
    cost_default = float(round(ref_default * qc_cost_ratio()))

    with st.form("qc"):
        f1, f2 = st.columns(2)
        ref = f1.number_input("Typical market price (₹)", min_value=1.0, value=ref_default, step=5.0,
                              key=f"qref_{qcat['category']}",
                              help="Default: median Amazon India price for this category (often multi-packs, "
                                   "so a single pack on quick commerce may be cheaper).")
        qcost = f2.number_input("Your cost per unit (₹)", min_value=0.0, value=cost_default, step=5.0,
                                key=f"qcost_{qcat['category']}",
                                help=f"Default: {qc_cost_ratio():.0%} of the typical price (an assumption).")
        with st.expander(f"Adjust assumptions (defaults for {platform.title()})"):
            a1, a2 = st.columns(2)
            c = pdef["commission"]
            comm = a1.slider("Platform commission %", 0.0, 30.0, float(c["mid"]), 0.5, key=f"comm_{platform}",
                             help=f"Third-party estimates for {platform.title()}: {c['low']:g}–{c['high']:g}%.")
            disc = a2.slider("Discount you fund %", 0.0, 40.0, float(pdef["discount"]["mid"]), 0.5,
                             help="Share of the price you give away as a discount (assumption).")
            b1, b2 = st.columns(2)
            choice = b1.select_slider("How strongly shoppers react to price", options=list(REACTION),
                                      value="moderately",
                                      help="Unknown for quick commerce. 'barely' is what the Amazon data suggests "
                                           "(likely an underestimate); the others are assumptions.")
            sens = REACTION[choice]
            if pdef["has_storage_fee"]:
                days = b2.slider("Days stock waits in the dark store", 0, 90, int(pdef["days"]["mid"]),
                                 help="Zepto charges storage per day (third-party estimate).")
            else:
                days = int(pdef["days"]["mid"])
                b2.caption(f"No storage fee figure for {platform.title()}, so days in store don't change the result.")
        qgo = st.form_submit_button("Find best price", type="primary")

    if qgo or "qc_done" in st.session_state:
        st.session_state["qc_done"] = True
        q = simulate(platform=platform, cost=qcost, reference_price=ref, category=qcat["category"],
                     product_name=pname or None, commission_pct=comm, discount_pct=disc,
                     days_in_store=days, sensitivity=sens)
        title = f"**{pname}** ({qcat['category']})" if pname else f"**{qcat['category']}**"
        st.markdown(f"{title} on **{platform.title()}** · typical price {rs(ref)} · your cost {rs(qcost)}")

        rec = q["recommended"]
        if not rec["unit_economics"]:
            st.error("No price between 0.6× and 1.6× the typical price covers your cost and the platform's fees. "
                     "Try a lower cost or a different platform.")
            st.stop()
        ue = rec["unit_economics"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Best price", rs(rec["price"]))
        m1.caption("⚠️ At the top of the search range: under these assumptions a higher price keeps paying off."
                   if rec["at_band_cap"] else f"{rec['price'] / ref - 1:+.0%} vs the typical price.")
        m2.metric("Profit per unit", rs(ue["unit_profit"], 1))
        m2.caption("After commission, fees and GST.")
        m3.metric("Margin", f"{100 * ue['unit_profit'] / rec['price']:.0f}%")
        m3.caption("Profit as a share of the price.")

        left, right = st.columns(2)
        with left:
            st.subheader("Where your money goes")
            st.dataframe(pd.DataFrame({
                "": ["Customer pays", "Platform commission", "Platform fees", "GST on fees", "Your cost",
                     "Your profit"],
                "₹ per unit": [ue["received"], -ue["commission"], -ue["per_unit_fees"], -ue["gst"], -qcost,
                               ue["unit_profit"]]}), hide_index=True, width="stretch",
                column_config={"₹ per unit": st.column_config.NumberColumn(format="₹%.1f")})
            if q["not_modelled"]:
                st.caption(f"Not included (no figures found for {platform.title()}): {', '.join(q['not_modelled'])}.")
        with right:
            st.subheader("How sure is this price?")
            by = {b["sensitivity_level"]: b for b in q["by_sensitivity"]}
            labels = {"low": "If shoppers barely react to price", "mid": "With your assumption",
                      "high": "If shoppers react strongly"}
            for lvl in ("low", "mid", "high"):
                b = by[lvl]
                price = "no profitable price" if b["best_price"] is None else rs(b["best_price"])
                cap = " (top of range)" if b["at_band_cap"] else ""
                st.markdown(f"- {labels[lvl]}: **{price}**{cap}")
            wm = pd.DataFrame(q["what_matters"]).dropna(subset=["regret_pct"])
            if len(wm):
                worst = wm.groupby("dimension")["regret_pct"].max()
                names = {"sensitivity": "how strongly shoppers react to price", "commission": "the commission rate",
                         "discount": "the discount you fund", "days": "days in the dark store"}
                top = worst.idxmax()
                others = [names[d] for d in worst.index if d != top]
                st.markdown(f"**Biggest unknown: {names[top]}.** Getting it wrong could cost up to "
                            f"{worst[top]:.0f}% of the achievable profit. " +
                            (f"Getting {' or '.join(others)} wrong costs at most {worst.drop(top).max():.0f}%."
                             if others else ""))

        with st.expander("Advanced: all 27 scenarios"):
            g = pd.DataFrame(q["scenario_grid"])
            g["cell"] = g.apply(lambda x: "none" if pd.isna(x["best_price"]) else
                                f"₹{x['best_price']:,.0f}{'*' if x['at_band_cap'] else ''} "
                                f"({x['regret_pct']:.0f}% lost)", axis=1)
            piv = g.pivot_table(index=["commission_pct", "discount_pct"], columns="sensitivity_value",
                                values="cell", aggfunc="first")
            piv.columns = [f"reaction {c:g}" for c in piv.columns]
            piv.index = [f"commission {c:g}%, discount {d:g}%" for c, d in piv.index]
            st.dataframe(piv, width="stretch")
            st.caption("Each cell: the best price if that scenario were true (* = top of range), and the share "
                       "of profit you'd lose by keeping the price recommended above.")
        st.caption(f"Assumptions used: commission {comm:g}%, discount {disc:g}%, shoppers react {choice} "
                   f"({sens:g})" + (f", {days} days in store" if pdef["has_storage_fee"] else "") +
                   ". Scenario analysis, not a forecast.")
