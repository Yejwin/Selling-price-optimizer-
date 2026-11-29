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
SERIES_COLORS = ["#257de0", "#f2a600", "#f47230", "#00b894"]   # fixed slot order: blue, yellow, orange, aqua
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


PLAIN_FEES = {"storage": "storage fee", "fulfilment": "handling fee", "inwarding": "warehouse entry fee",
              "marketing/ads": "ads", "penalties": "penalties"}


def explain_shopper_reaction() -> None:
    """Plain-language note on what 'shoppers react' means, shown on both tabs. The example numbers are
    computed from the same reaction values the price cards use, so they always match."""
    with st.expander("What does 'shoppers react' mean?"):
        st.markdown("It answers one question: **if you raise your price, how many fewer people buy?**\n\n"
                    "Example: your product sells **100 a week**. You raise the price by **10%**. Sales become:")
        cases = [("Barely (what the Amazon data suggests)", REACTION["barely"]),
                 ("Somewhat", REACTION["somewhat"]), ("Moderately", REACTION["moderately"]),
                 ("Strongly", REACTION["strongly"])]
        st.dataframe(pd.DataFrame({
            "If shoppers react...": [c for c, _ in cases],
            "Sales per week after a 10% price rise": [f"about {100 * 1.1 ** e:.0f}" for _, e in cases]}),
            hide_index=True, width="stretch")
        st.markdown("**Why it changes the best price:** a higher price gives you more profit on each sale but "
                    "fewer sales. If shoppers barely react, raising the price keeps paying off. If they react "
                    "strongly, a lower price wins.\n\n"
                    "**Why we don't know the real answer:** in the Amazon data, pricier products are often better "
                    "products, so they sell anyway - which makes shoppers look less price-sensitive than they "
                    "probably are. The only way to know for sure is to test: sell at two prices for a while and "
                    "compare.")


def reaction_name(e: float) -> str:
    """Plain word for an assumed shopper reaction (d log sales / d log price)."""
    return min(REACTION, key=lambda k: abs(REACTION[k] - e))


@st.cache_data(show_spinner="Working out 27 what-ifs...")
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
st.caption("Find the price that leaves you the most profit after marketplace fees. A student prototype using "
           "public Amazon India data and Amazon's published fees - not a live service.")

tab_ecom, tab_qc = st.tabs(["🛒 Amazon India", "⚡ Quick commerce (Blinkit, Zepto, Instamart)"])

# ============================================================ E-COMMERCE TAB ====
with tab_ecom:
    limitations_banner("These prices are estimates from public Amazon India listings and Amazon's fee list. "
                       "Use them as a guide, not a guarantee.", service.LIMITATIONS_ECOMMERCE)
    cats = categories()

    with st.form("ecom"):
        c1, c2, c3, c4 = st.columns([2.2, 1, 1, 1.2])
        labels = [f"{r.category}  (typical ₹{r.median_price:,.0f})" for r in cats.itertuples()]
        default = next((i for i, c in enumerate(cats["category"]) if c == "Men's Shoes"), 0)
        pick = c1.selectbox("Category", range(len(cats)), index=default, format_func=lambda i: labels[i])
        cost = c2.number_input("Your cost per unit (₹)", min_value=0.0, value=450.0, step=10.0,
                               help="What one unit costs you to make or buy.")
        weight = c3.number_input("Weight with packaging (g)", min_value=1.0, value=500.0, step=50.0,
                                 help="Amazon's shipping fee depends on weight.")
        channel = c4.selectbox("Who ships it?", ["FC", "easy_ship", "self_ship"],
                               format_func={"FC": "Amazon stores & ships it", "easy_ship": "Amazon picks up from you",
                                            "self_ship": "You ship it yourself"}.get,
                               help="Amazon's names: Fulfilment by Amazon (FC), Easy Ship, Self Ship.")
        with st.expander("More options (optional)"):
            a1, a2, a3, a4 = st.columns(4)
            current = a1.number_input("Your current price (₹, 0 = none)", min_value=0.0, value=0.0, step=10.0,
                                      help="Add it to compare with the suggested price.")
            reviews = a2.number_input("Number of reviews (0 = new)", min_value=0, value=0, step=1)
            stars = a3.number_input("Star rating (0 = none)", min_value=0.0, max_value=5.0, value=0.0, step=0.1)
            list_price = a4.number_input("MRP shown on the listing (₹, 0 = none)", min_value=0.0, value=0.0)
            b1, b2, b3, b4 = st.columns(4)
            step_level = b1.selectbox("Your Amazon seller level", ["standard", "premium_advanced", "basic"],
                                      format_func={"standard": "Standard (new sellers)",
                                                   "premium_advanced": "Premium / Advanced", "basic": "Basic"}.get,
                                      help="Amazon calls this STEP level. Better levels pay slightly lower fees.")
            region = b2.selectbox("Where buyers usually are", ["national", "regional"],
                                  format_func={"national": "Anywhere in India", "regional": "Same region as you"}.get,
                                  help="Shipping further costs more.")
            include_gst = b3.toggle("Include 18% GST on Amazon's fees", value=True,
                                    help="Turn off if you are GST-registered and claim this GST back.")
            courier = b4.number_input("Your courier cost per parcel (₹)", min_value=0.0, value=0.0,
                                      help="Only used when you ship it yourself.")
            fee_opts = ["(set automatically)"] + fee_categories()
            fee_pick = st.selectbox("Amazon fee type (change only if you know yours)", fee_opts)
        go = st.form_submit_button("Find best price", type="primary")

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

        st.markdown(f"**Amazon fee type:** {r['inputs']['fee_category']} · **Typical price in this category:** "
                    f"{rs(r['category_median_price'])} · **Prices checked:** {rs(r['search_band'][0])} – "
                    f"{rs(r['search_band'][1])}")
        if not r["feasible"]:
            st.error("No price in the range we checked covers your cost and Amazon's fees. "
                     "Try a lower cost or a different way of shipping.")
            st.stop()

        d = r["data_only"]
        scen = r["assumed_response_scenarios"]
        st.markdown("**The best price depends on how much higher prices put shoppers off.** Nobody knows this "
                    "exactly, so here is the best price for a few cases:")
        explain_shopper_reaction()
        cols = st.columns(1 + len(scen))
        cols[0].metric("Based on Amazon data", rs(d["recommended_price"]),
                       help="Uses only what the Amazon listings data shows.")
        cols[0].caption(("⚠️ The data shows shoppers barely react to price, so this is simply the highest price "
                         "we checked. Treat it with caution. " if d["at_band_edge"] else "")
                        + f"Profit {rs(d['unit_profit'])} per unit.")
        for col, s in zip(cols[1:], scen):
            col.metric(f"If shoppers react {reaction_name(s['elasticity'])}", rs(s["recommended_price"]),
                       help="Our guess at how shoppers respond to price - not measured.")
            t = s["nearest_fee_threshold"]
            jump = (f" Just under the ₹{t['threshold']:,} fee jump." if -50 <= t["distance"] <= 0 else "")
            col.caption(f"Profit {rs(s['unit_profit'])} per unit. Prices from {rs(s['near_optimal_range'][0])} "
                        f"to {rs(s['near_optimal_range'][1])} do almost as well.{jump}")

        # ---- profit curves
        curve = pd.DataFrame(r["profit_curve"])
        long = []
        for col_name, label in [("expected_profit_data_only", "Based on Amazon data")] + [
                (f"expected_profit_assumed_{s['elasticity']:g}", f"Shoppers react {reaction_name(s['elasticity'])}")
                for s in scen]:
            v = curve[col_name].where(curve["feasible"])
            long.append(pd.DataFrame({"price": curve["price"], "index": 100 * v / v.max(), "case": label,
                                      "unit_profit": curve["unit_profit"]}))
        long = pd.concat(long).dropna()
        lo, hi = curve["price"].min(), curve["price"].max()
        rules = pd.DataFrame({"price": [t for t in THRESHOLDS if lo <= t <= hi]})
        x = alt.X("price:Q", title="price (₹)", scale=alt.Scale(domain=[lo, hi]))
        rule_layer = alt.Chart(rules).mark_rule(color=REF, strokeDash=[4, 4]).encode(x="price:Q") if len(rules) else None

        unit = alt.Chart(curve).mark_line(color=TEXT, strokeWidth=2).encode(
            x=x, y=alt.Y("unit_profit:Q", title="profit per unit (₹)"),
            tooltip=[alt.Tooltip("price:Q", format=",.0f"), alt.Tooltip("unit_profit:Q", format=",.1f", title="profit"),
                     alt.Tooltip("fees:Q", format=",.1f", title="Amazon fees")]).properties(
            height=210, title="Your profit per unit at each price (it drops where Amazon's fees jump: dashed lines)")
        series = {"Based on Amazon data": SERIES_COLORS[0]} | {
            f"Shoppers react {reaction_name(s['elasticity'])}": SERIES_COLORS[i + 1] for i, s in enumerate(scen)}
        lines = alt.Chart(long).mark_line(strokeWidth=2).encode(
            x=x, y=alt.Y("index:Q", title="score (best price = 100)", scale=alt.Scale(domain=[0, 105])),
            color=alt.Color("case:N", title=None, scale=alt.Scale(domain=list(series), range=list(series.values()))),
            tooltip=["case:N", alt.Tooltip("price:Q", format=",.0f"), alt.Tooltip("index:Q", format=".0f", title="score")]
        ).properties(height=280, title="How good each price is, for each case (the peak is the best price)")
        top = unit + rule_layer if rule_layer is not None else unit
        bot = lines + rule_layer if rule_layer is not None else lines
        st.altair_chart(style(alt.vconcat(top, bot).resolve_scale(color="independent")), width="stretch")
        st.caption("The score combines profit per unit with how likely the product is to sell. Use it to compare "
                   "prices for this product - it is not a sales forecast.")

        # ---- your profit + fee breakdown at a chosen recommended price
        opts = {f"Based on Amazon data: {rs(d['recommended_price'])}": (d["recommended_price"], d["unit_profit"],
                                                                        d["fee_breakdown"])} | {
            f"If shoppers react {reaction_name(s['elasticity'])}: {rs(s['recommended_price'])}":
                (s["recommended_price"], s["unit_profit"], s["fee_breakdown"]) for s in scen}
        which = st.selectbox("Show profit and fees at", list(opts),
                             index=min(2, len(opts) - 1),
                             help="Pick which suggested price to break down.")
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
                rows.append(("Your courier", -courier_sel))
            rows += [("Your cost", -cost), ("Your profit", unit_sel)]
            st.dataframe(pd.DataFrame(rows, columns=["", "₹ per unit"]), hide_index=True, width="stretch",
                         column_config={"₹ per unit": st.column_config.NumberColumn(format="₹%.1f")})
            st.caption("What you keep from one sale at this price. Margin = profit as a share of the price.")
        with f2:
            st.subheader("What Amazon charges")
            st.dataframe(pd.DataFrame({
                "fee": ["Referral fee (Amazon's % of the price)", "Closing fee (fixed per sale)",
                        "Shipping fee (by weight)", "Picking & packing", "Storage", "GST on fees", "Total"],
                "₹": [fb["referral"], fb["closing"], fb["weight_handling"], fb["pick_and_pack"], fb["storage"],
                      fb["gst"], fb["total_fees"]]}), hide_index=True, width="stretch",
                column_config={"₹": st.column_config.NumberColumn(format="₹%.1f")})
            st.caption(f"At this price Amazon's referral fee is {fb['referral_pct']:g}% of the whole price. "
                       "From Amazon's official fee page (November 2026).")

        if r.get("current_vs_recommended"):
            st.subheader("Your current price vs the suggested price")
            cmp = pd.DataFrame(r["current_vs_recommended"])
            cmp["case"] = cmp["regime"].map(lambda g: "Based on Amazon data" if g == "data-only"
                                            else f"Shoppers react {reaction_name(float(g.split()[-1]))}")
            cmp["change in score"] = (cmp["recommended_expected_profit_proxy"]
                                      / cmp["current_expected_profit_proxy"] - 1).map(
                lambda v: f"{v:+.0%}" if pd.notna(v) and abs(v) < 100 else "n/a")
            st.dataframe(cmp[["case", "current_price", "recommended_price", "current_unit_profit", "change in score"]]
                         .rename(columns={"current_price": "your price", "recommended_price": "suggested price",
                                          "current_unit_profit": "your profit per unit now"}),
                         hide_index=True, width="stretch")
            st.caption("Both prices are compared under the same case. Estimates, not real sales results.")
        else:
            st.subheader("Other good prices")
            st.write(", ".join(rs(p) for p in d["runner_up_prices"]) or "–")
            st.caption(f"Double-checking with other methods puts the best price "
                       f"between {rs(d['uncertainty_range'][0])} and {rs(d['uncertainty_range'][1])}. "
                       "Add your current price under 'More options' to compare.")

# ======================================================== QUICK-COMMERCE TAB ====
with tab_qc:
    limitations_banner("These prices are what-if estimates from reported quick-commerce fees and our own guesses. "
                       "Use them as a guide, not a guarantee.", service.LIMITATIONS_QC)

    # Category and platform sit outside the form so the price, cost and commission defaults update at once.
    show_all = st.session_state.get("qc_show_all", False)
    qcats = qc_categories(not show_all)
    qdefault = next((i for i, c in enumerate(qcats) if c["category"] == "Snack Foods"), 0)
    r1, r2 = st.columns([2.2, 1.2])
    qpick = r1.selectbox("Category", range(len(qcats)), index=qdefault,
                         format_func=lambda i: f"{qcats[i]['category']}  (typical ₹{qcats[i]['reference_price']:,.0f})",
                         help="Fills in a typical price from Amazon India data. Change it if you know better.")
    platform = r2.selectbox("Which app?", ["blinkit", "zepto", "instamart"], format_func=str.title)
    qcat = qcats[qpick]
    pdef = qc_defaults(platform)
    ref_default = float(round(qcat["reference_price"]))
    cost_default = float(round(ref_default * qc_cost_ratio()))

    with st.form("qc"):
        f1, f2, f3 = st.columns([1, 1, 1.2])
        qcost = f1.number_input("Your cost per unit (₹)", min_value=0.0, value=cost_default, step=5.0,
                                key=f"qcost_{qcat['category']}",
                                help=f"What one unit costs you. Filled in as {qc_cost_ratio():.0%} of the typical "
                                     "price - a guess. Use your real cost.")
        ref = f2.number_input("Typical market price (₹)", min_value=1.0, value=ref_default, step=5.0,
                              key=f"qref_{qcat['category']}",
                              help="Filled in from typical Amazon India prices for this category. Those are often "
                                   "multi-packs, so change it to your real price if you know it.")
        pname = f3.text_input("Product name (optional)", placeholder="e.g. Masala chips 150 g",
                              help="Just a label. The calculation uses the price and cost.")
        with st.expander("More options (optional)"):
            a1, a2, a3 = st.columns(3)
            c = pdef["commission"]
            comm = a1.slider("App's commission %", 0.0, 30.0, float(c["mid"]), 0.5, key=f"comm_{platform}",
                             help=f"The app's cut of each sale. Reported range for {platform.title()}: "
                                  f"{c['low']:g}–{c['high']:g}%. Default is our pick.")
            disc = a2.slider("Discount you pay for %", 0.0, 40.0, float(pdef["discount"]["mid"]), 0.5,
                             help="Discount you fund yourself, as a % of the price.")
            if pdef["has_storage_fee"]:
                days = a3.slider("Days stock waits in the store", 0, 90, int(pdef["days"]["mid"]),
                                 help="Zepto reportedly charges storage for each day stock waits.")
            else:
                days = int(pdef["days"]["mid"])
                a3.caption(f"{platform.title()}: no storage fee figure, so waiting days don't matter here.")
        qgo = st.form_submit_button("Find best price", type="primary")
    st.toggle("Show all categories", key="qc_show_all",
              help="Off = only categories that quick-commerce apps usually sell (our guess).")

    if qgo or "qc_done" in st.session_state:
        st.session_state["qc_done"] = True
        q = simulate(platform=platform, cost=qcost, reference_price=ref, category=qcat["category"],
                     product_name=pname or None, commission_pct=comm, discount_pct=disc, days_in_store=days)
        app_name = platform.title()
        label = f"**{pname}** ({qcat['category']})" if pname else f"**{qcat['category']}**"
        st.markdown(f"{label} on **{app_name}** · **Commission:** {comm:g}% · **Typical price:** {rs(ref)} · "
                    f"**Prices checked:** {rs(q['search_band'][0])} – {rs(q['search_band'][1])}")
        cases = [c for c in q["cases"] if c["recommended_price"] is not None]
        if not cases:
            st.error("No price in the range we checked covers your cost and the app's fees. "
                     "Try a lower cost or another app.")
            st.stop()

        def case_name(c, short=False):
            if c["based_on_data"]:
                return "Based on Amazon data"
            return ("Shoppers react " if short else "If shoppers react ") + reaction_name(c["sensitivity"])

        st.markdown("**The best price depends on how much higher prices put shoppers off.** Nobody knows this "
                    "exactly, so here is the best price for a few cases:")
        explain_shopper_reaction()
        cols = st.columns(len(cases))
        for col, c in zip(cols, cases):
            col.metric(case_name(c), rs(c["recommended_price"]),
                       help=("Uses what the Amazon listings data suggests." if c["based_on_data"]
                             else "Our guess at how shoppers respond to price - not measured."))
            warn = ("⚠️ The data shows shoppers barely react to price, so this is simply the highest price we "
                    "checked. Treat it with caution. " if c["based_on_data"] and c["at_band_cap"] else
                    "⚠️ Highest price we checked. " if c["at_band_cap"] else "")
            col.caption(f"{warn}Profit {rs(c['unit_profit'])} per unit. Prices from "
                        f"{rs(c['near_optimal_range'][0])} to {rs(c['near_optimal_range'][1])} do almost as well.")

        # ---- profit curves (same two charts as the Amazon tab)
        qcurve = pd.DataFrame(q["profit_curve"])
        qlong = []
        for c in cases:
            v = qcurve[f"expected_profit_{c['sensitivity']:g}"].where(qcurve["feasible"])
            qlong.append(pd.DataFrame({"price": qcurve["price"], "index": 100 * v / v.max(),
                                       "case": case_name(c, short=True)}))
        qlong = pd.concat(qlong).dropna()
        qx = alt.X("price:Q", title="price (₹)", scale=alt.Scale(domain=[qcurve["price"].min(), qcurve["price"].max()]))
        qunit = alt.Chart(qcurve).mark_line(color=TEXT, strokeWidth=2).encode(
            x=qx, y=alt.Y("unit_profit:Q", title="profit per unit (₹)"),
            tooltip=[alt.Tooltip("price:Q", format=",.0f"), alt.Tooltip("unit_profit:Q", format=",.1f", title="profit"),
                     alt.Tooltip("fees:Q", format=",.1f", title=f"{app_name} fees")]).properties(
            height=210, title=f"Your profit per unit at each price (after {app_name}'s commission and fees)")
        qseries = {case_name(c, short=True): SERIES_COLORS[i] for i, c in enumerate(cases)}
        qlines = alt.Chart(qlong).mark_line(strokeWidth=2).encode(
            x=qx, y=alt.Y("index:Q", title="score (best price = 100)", scale=alt.Scale(domain=[0, 105])),
            color=alt.Color("case:N", title=None, scale=alt.Scale(domain=list(qseries), range=list(qseries.values()))),
            tooltip=["case:N", alt.Tooltip("price:Q", format=",.0f"), alt.Tooltip("index:Q", format=".0f", title="score")]
        ).properties(height=280, title="How good each price is, for each case (the peak is the best price)")
        st.altair_chart(style(alt.vconcat(qunit, qlines).resolve_scale(color="independent")), width="stretch")
        st.caption("The score combines profit per unit with how many shoppers a price is likely to keep. Use it to "
                   "compare prices for this product - it is not a sales forecast.")

        # ---- your profit + what the app charges, at a chosen suggested price
        qopts = {f"{case_name(c)}: {rs(c['recommended_price'])}": c for c in cases}
        qdef = next((i for i, c in enumerate(cases) if c["sensitivity"] == -2.5), 0)
        qwhich = st.selectbox("Show profit and fees at", list(qopts), index=qdef, key="qc_show_at",
                              help="Pick which suggested price to break down.")
        sel = qopts[qwhich]
        ue = sel["unit_economics"]
        g1, g2 = st.columns(2)
        with g1:
            st.subheader("Your profit")
            p1, p2 = st.columns(2)
            p1.metric("Profit per unit", rs(ue["unit_profit"], 1))
            p2.metric("Margin", f"{100 * ue['unit_profit'] / sel['recommended_price']:.0f}%")
            qrows = [("Customer pays", ue["received"]),
                     (f"{app_name} fees (incl. GST)", -(ue["commission"] + ue["per_unit_fees"] + ue["gst"])),
                     ("Your cost", -qcost), ("Your profit", ue["unit_profit"])]
            st.dataframe(pd.DataFrame(qrows, columns=["", "₹ per unit"]), hide_index=True, width="stretch",
                         column_config={"₹ per unit": st.column_config.NumberColumn(format="₹%.1f")})
            st.caption("What you keep from one sale at this price, after your discount. "
                       "Margin = profit as a share of the price.")
        with g2:
            st.subheader(f"What {app_name} charges")
            st.dataframe(pd.DataFrame({
                "fee": [f"Commission ({comm:g}% of what the customer pays)", "Per-item fees (handling, storage)",
                        "GST on fees", "Total"],
                "₹": [ue["commission"], ue["per_unit_fees"], ue["gst"],
                      ue["commission"] + ue["per_unit_fees"] + ue["gst"]]}), hide_index=True, width="stretch",
                column_config={"₹": st.column_config.NumberColumn(format="₹%.1f")})
            left_out = [PLAIN_FEES.get(x, x) for x in q["not_modelled"]]
            st.caption("Reported by other websites, not an official fee list. Left out (no figures found): "
                       f"{', '.join(left_out)}, so your real profit may be lower.")

        # ---- quick-commerce extra: which guess matters most
        st.subheader("What matters most")
        wm = pd.DataFrame(q["what_matters"]).dropna(subset=["regret_pct"])
        if len(wm):
            worst = wm.groupby("dimension")["regret_pct"].max()
            names = {"sensitivity": "how strongly shoppers react to price", "commission": "the commission rate",
                     "discount": "your discount", "days": "days in the store"}
            top = worst.idxmax()
            others = [names[d] for d in worst.index if d != top]
            st.markdown(f"**{names[top][0].upper() + names[top][1:]}.** Guessing it wrong could cost you up to "
                        f"{worst[top]:.0f}% of the profit you could make. " +
                        (f"Getting {' or '.join(others)} wrong costs at most {worst.drop(top).max():.0f}%."
                         if others else ""))
        with st.expander("More detail: the best price in 27 what-if cases"):
            g = pd.DataFrame(q["scenario_grid"])
            g["cell"] = g.apply(lambda x: "none" if pd.isna(x["best_price"]) else
                                f"₹{x['best_price']:,.0f}{'*' if x['at_band_cap'] else ''} "
                                f"(you'd miss {x['regret_pct']:.0f}%)", axis=1)
            piv = g.pivot_table(index=["commission_pct", "discount_pct"], columns="sensitivity_value",
                                values="cell", aggfunc="first")
            piv.columns = [f"shoppers react {reaction_name(c)}" for c in piv.columns]
            piv.index = [f"commission {c:g}%, your discount {d:g}%" for c, d in piv.index]
            st.dataframe(piv, width="stretch")
            st.caption("Each box: the best price if that case were true (* = highest price we checked), and how "
                       "much profit you'd miss by using the 'moderately' price instead.")
