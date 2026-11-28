"""Parse the official Amazon India fee page snapshot into config/fees_amazon_in_referral.yaml.

Source: https://sell.amazon.in/fees-and-pricing, saved once on 2026-11-28 to
data/raw/fees/amazon_in_fees_2026-11-28.html (gitignored; re-download to reproduce).

What is parsed from page TEXT (programmatically):
  - referral-fee table: category -> price bands with a percentage
  - closing-fee group membership lists (Group #, ##, A, B, C, D and the Rs 75 list)
What is NOT here (it is only in images on the page) -> transcribed by hand into
config/fees_amazon_in.yaml: closing-fee amounts per channel, weight-handling fees.

Run:  python -m src.fee_page_parser
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import yaml
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "data" / "raw" / "fees" / "amazon_in_fees_2026-11-28.html"
OUT = ROOT / "config" / "fees_amazon_in_referral.yaml"
SOURCE_URL = "https://sell.amazon.in/fees-and-pricing"
DATE_ACCESSED = "2026-11-28"

_NUM = r"(\d[\d,]*(?:\.\d+)?)"
_PCT = re.compile(r"^(\d+(?:\s*\.\s*\d+)?)\s*%")
_LE = re.compile(r"<=\s*" + _NUM + r"\s*$")
_GT = re.compile(r">\s*" + _NUM + r"\s*$")
_GT_LE = re.compile(r">\s*" + _NUM + r"\s*and\s*<=\s*" + _NUM + r"\s*$")
_DATED = re.compile(r"^\((Until|From)\s+(.+?)\)$")


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def parse_rule_line(line: str) -> tuple[float, float | None, float | None]:
    """'8.50% for item price > 1,000 and <= 50,000' -> (pct, lower_exclusive, upper_inclusive).

    Lower/upper are None when unbounded. A bare '5.00%' applies to all prices.
    """
    line = re.sub(r"\s+", " ", line.strip())
    m = _PCT.match(line)
    if not m:
        raise ValueError(f"no percentage in rule line: {line!r}")
    pct = float(re.sub(r"\s", "", m.group(1)))
    rest = line[m.end():].strip()
    if not rest:
        return pct, None, None
    rest = re.sub(r"^for item price\s*", "", rest)
    if mm := _GT_LE.search(rest):
        return pct, _num(mm.group(1)), _num(mm.group(2))
    if mm := _LE.search(rest):
        return pct, None, _num(mm.group(1))
    if mm := _GT.search(rest):
        return pct, _num(mm.group(1)), None
    raise ValueError(f"unrecognised price condition: {line!r}")


def lines_to_bands(lines: list[str]) -> list[dict]:
    """Convert rule lines into contiguous bands [{up_to: X|None, pct: P}], validating continuity."""
    parsed = [parse_rule_line(l) for l in lines]
    bands, prev_upper = [], None
    for pct, lo, hi in parsed:
        if lo != prev_upper:
            raise ValueError(f"bands not contiguous: expected lower {prev_upper}, got {lo} in {lines}")
        bands.append({"up_to": hi, "pct": pct})
        prev_upper = hi
    if bands[-1]["up_to"] is not None:
        raise ValueError(f"last band must be unbounded: {lines}")
    return bands


def split_dated_versions(lines: list[str]) -> dict[str, list[str]]:
    """Lines may contain '(Until June 9,2026)' / '(From June 10,2026)' markers that close a version."""
    versions, current = {}, []
    for l in lines:
        if m := _DATED.match(l.strip()):
            versions[f"{m.group(1).lower()} {m.group(2)}"] = current
            current = []
        else:
            current.append(l)
    if current:
        versions["current"] = current
    return versions


def _cell_lines(div) -> list[str]:
    return [x.strip() for x in div.get_text("\n").split("\n") if x.strip()]


def parse_referral(soup: BeautifulSoup) -> list[dict]:
    rows = []
    for acc in soup.select("div.accordion.accordion-type-dark"):
        section = acc.select_one(":scope > div.title").get_text(" ", strip=True)
        for cell in acc.select('div[style*="41.666"]'):
            rule_div = cell.find_next_sibling("div")
            if rule_div is None:
                continue
            name = re.sub(r"\s+", " ", cell.get_text(" ", strip=True))
            versions = split_dated_versions(_cell_lines(rule_div))
            row = {"section": re.sub(r"\s+", " ", section), "category": name}
            if list(versions) == ["current"]:
                row["bands"] = lines_to_bands(versions["current"])
            else:
                # Keep the version in force on the access date ("from ...") and record the old one.
                from_keys = [k for k in versions if k.startswith("from")]
                until_keys = [k for k in versions if k.startswith("until")]
                if len(from_keys) != 1:
                    raise ValueError(f"unexpected dated versions for {name}: {list(versions)}")
                row["bands"] = lines_to_bands(versions[from_keys[0]])
                row["effective"] = from_keys[0]
                row["superseded"] = [{"valid": k, "bands": lines_to_bands(versions[k])} for k in until_keys]
            rows.append(row)
    return rows


_GROUP = re.compile(r"\(Group\s*([#]+|[A-D])\)")


def parse_closing_groups(soup: BeautifulSoup) -> dict[str, dict]:
    """Closing-fee group membership lists (amounts are taken from the image, see fees_amazon_in.yaml)."""
    groups = {}
    for acc in soup.select("div.accordion.accordion-type-light"):
        title = re.sub(r"\s+", " ", acc.select_one(":scope > div.title").get_text(" ", strip=True))
        content = acc.select_one(":scope > div.content")
        if content is None:
            continue
        if m := _GROUP.search(title):
            key = m.group(1)
        elif "above INR 1,000" in title and "75" in title:
            key = "above_1000_select"
        else:
            continue
        members = [re.sub(r"\s+", " ", l).strip() for l in _cell_lines(content)]
        groups[key] = {"title": title, "members": members}
    return groups


def norm_name(s: str) -> str:
    """Loose key for matching names that differ only in punctuation/case/accents between page sections."""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = s.replace("&", " and ").replace("make-up", "makeup").replace("jewelry", "jewellery")
    s = re.sub(r"[^a-z0-9]+", "", s)
    return s


# The closing-fee group lists spell many categories differently from the referral table.
# Explicit, reviewable aliases (group-list spelling -> exact referral-table name).
# Deliberately NOT fuzzy matching: a wrong group silently changes the closing fee.
CLOSING_GROUP_ALIASES = {
    "Backpacks": "Backpacks, Laptop Sleeves and Bags",
    "Laptop Sleeves and Bags": "Backpacks, Laptop Sleeves and Bags",
    "Coins Collectibles": "Coin Collectibles",
    "Electronic Devices (Excluding TV, Camera & Camcorder, Camera Lenses & Accessories, GPS Devices, Speakers)":
        "Electronic Devices (except TV, Camera & Camcorder, Camera Lenses and Accessories, GPS Devices, Speakers)",
    "Flipflops": "Flip Flops, Fashion Sandals and Slippers",
    "Gas Stoves and Pressure Cookers": "Kitchen - Gas Stoves & Pressure Cookers",
    "Glassware and Ceramicware": "Kitchen - Glassware & Ceramicware",
    "Grooming and Styling": "Personal Care Appliances - Grooming and Styling",
    "Guitars": "Musical Instruments - Guitars",
    "Keyboards": "Musical Instruments - Keyboards",   # listed next to Guitars; computer keyboards are "Keyboards & Mouses"
    "Keyboards & Mouses": "Keyboards and Mouse",
    "Gym Equipment": "Gym Equipments",
    "Headphones": "Headsets, Headphones and Earphones",
    "Kid Shoes": "Kids shoes",
    "Kitchen - Containers and Storage": "Containers, Boxes, Bottles, and Kitchen Storage",
    "Kitchen - Cookware, Tableware & Dinnerware": "Cookware, Tableware & Dinnerware",
    "Kitchen - Tools, Supplies & Accessories": "Kitchen Tools & Supplies - Choppers, Knives, Bakeware & Accessories",
    "Kitchen & Bath (Fittings, accessories), Cleaning Supplies, Electricals, Hardware, Building Materials":
        "Home improvement - Kitchen & Bath (Fittings, accessories), Cleaning Supplies, Electricals, Hardware, Building Materials",
    "Large Appliances - Refrigerators": "Refrigerators",
    "Lawn and Garden - Outdoor equipment, mowers and power tools":
        "Lawn & Garden - Outdoor equipments (Saws, Lawn Mowers, Cultivator, Tiller, String Trimmers, Water Pumps, Generators, Barbeque Grills, Greenhouses)",
    "Major appliance accessories": "Major Appliances Accessories",
    "Other - Furniture": "Furniture - Other products",
    "Pen Drives": "USB Flash Drives - Pen Drives",
    "Pet Food": "Pet Foods",
    "Power, Hand Tool and Water Dispenser": "Power & Hand Tools and Water Dispensers",
    "Prescription Medicines": "Pharmacy - Prescription Medicines",
    "Safes and Lockers": "Safes and Lockers with Locking Mechanism",
    "Sports - Cricket and Badminton Equipment, Tennis, Table Tennis, Squash, Football, Volleyball, Basketball, Throwball, Swimming":
        "Sports - Cricket and Badminton Equipments, Tennis, Table Tennis, Squash, Football, Volleyball, Basketball, Throwball and Swimming",
    "Stethoscope": "Stethoscopes",
    "Suitcase & Trolleys": "Luggage - Suitcase & Trolleys",
    "Tablets": "Tablets (including Graphic Tablets)",
    "Televisions": "Television",
    "Toys - Games & Puzzles, Boards Games, Adult Games and Construction Toys":
        "Toys - Games and Puzzles, Boards Games, Adult Games and Building Sets",
    "Travel Accessories": "Luggage - Travel Accessories",
    "Vitamins & Mineral Health Supplements": "Health and Household - Vitamins & Mineral Health Supplements",
    "Warranty": "Warranty Services",
    "Baby Hardlines - Swings, Bouncers and Rockers, Carriers, Walkers Baby Safety - Guards & Locks Baby Room Decor Baby Furniture Baby Car Seats & Accessories":
        "Baby Hardlines - Swings, Bouncers and Rockers, Carriers, Walkers, Baby Safety - Guards and Locks, Baby Room Décor, Baby Furniture, Baby Car Seats and Accessories",
    "Fine Gold Coins": "Fine Jewellery - Gold Coins",
    "Fine Silver Coins": "Silver Coins & Bars",
    "3D Printer": "3D Printers",
    "Apparel - Men's T-shirts (except Tank tops and full sleeve tops)":
        "Apparel - Men's T-shirts (except Polos, Tank tops and full sleeve tops)",
    "Automotive - Oils, Lubricants": "Oils, Lubricants",
    "Automotive Accessories - Floor Mats, Seat, Car and Bike Covers":
        "Automotive Accessories (Floor Mats, Seat/Car/Bike Covers) and Riding Gear (Face Covers and Gloves)",
    "Automotive Accessories":
        "Automotive Accessories (Floor Mats, Seat/Car/Bike Covers) and Riding Gear (Face Covers and Gloves)",
    "Automotive Vehicles - 2-Wheelers, 4-Wheelers and Electric Vehicle":
        "Automotive Vehicles - 2-Wheelers, 4-Wheelers and Electric Vehicles",
    "Business & Scientific Supplies": "Business and Industrial Supplies - Scientific Supplies",
    "Cases, Covers, Skins & Screen Guards": "Cases, Covers and Skins, and Screen Guards",
    "Deodorants": "Deodrants",   # the referral table spells it "Deodrants"
    "Fragrance": "Beauty - Fragrance",
    "Lawn and Garden - Chemical Pest Control, Mosquito Nets, Bird Control, Plant Protection, Foggers":
        "Lawn & Garden- Chemical Pest Control, Bird control, Plant protection, Foggers",
    "Lawn and Garden - Solar Devices, Inverters, Charge Controller, Battery, Lights, Solar Gadgets":
        "Lawn & Garden - Solar Devices (Panels, Inverters, Charge controller, Battery, Lights, Solar gadgets)",
    "Medical Equipment, Sexual Wellness, Adult Incontinence, Elderly Care":
        "Health and Household - Medical Equipment, Sexual Wellness, Adult Incontinence, Elderly Care",
    "Office - Electronic Devices": "Office products - Electronic Devices",
    "Other Indoor Lighting": "Indoor Lighting - Others",
    "Indoor Lighting - Other products": "Indoor Lighting - Others",
    "Sleepwear": "Apparel - Sleepwear",
    "Cables and Adapters – Electronics, Computers and Wireless": "Cables and Adapters - Electronics, PC and Wireless",
    "Cables and Adapters": "Cables and Adapters - Electronics, PC and Wireless",
    "Grocery and Gourmet - Hampers and gifting": "Grocery - Hampers and gifting",
    "Fine Jewelry - Solitaire": "Fine Jewellery - unstudded and solitaire",
    "Fine Un-studded Jewelry": "Fine Jewellery - unstudded and solitaire",
    "Fine Studded Jewelry": "Fine Jewellery - studded",
    "Health and Household - Household Cleaning, Laundry, Air Fresheners, Personal Hygiene (Handwash, Feminine Hygiene, Oral Care)":
        "Health and Household - Household Cleaning, Laundry, Air Fresheners, Personal Hygiene (Hand Wash )",
}
# Group-list names with no matching referral category on the page (reported, not guessed).
CLOSING_GROUP_NO_REFERRAL = {"Home Entertainment Others", "Home Entertainment – Other products"}

LOW_GROUPS = {"#", "A", "B"}     # items priced Rs 0-300
MID_GROUPS = {"##", "C", "D"}    # items priced Rs 301-500


def assign_closing_groups(referral: list[dict], groups: dict[str, dict]) -> list[str]:
    """Attach closing_group_0_300 / closing_group_301_500 / closing_above_1000_select to each
    referral row. Returns a list of problems (unmatched names, conflicting groups)."""
    by_norm = {norm_name(r["category"]): r for r in referral}
    problems = []
    low, mid, select = {}, {}, set()
    for g, v in groups.items():
        for member in v["members"]:
            if member in CLOSING_GROUP_NO_REFERRAL:
                problems.append(f"group {g}: '{member}' has no referral category on the page (ignored)")
                continue
            target = CLOSING_GROUP_ALIASES.get(member, member)
            row = by_norm.get(norm_name(target))
            if row is None:
                problems.append(f"group {g}: unmatched member '{member}'")
                continue
            cat = row["category"]
            if g == "above_1000_select":
                select.add(cat)
                continue
            bucket = low if g in LOW_GROUPS else mid
            if cat in bucket and bucket[cat] != g:
                problems.append(f"'{cat}' listed in two groups for the same band: {bucket[cat]} and {g}")
            bucket[cat] = g
    for r in referral:
        c = r["category"]
        r["closing_group_0_300"] = low.get(c, "#")
        r["closing_group_301_500"] = mid.get(c, "##")
        r["closing_above_1000_select"] = c in select
        r["closing_group_source"] = (
            "listed" if (c in low or c in mid) else "not listed -> Standard Fee column (#/##)"
        )
    return problems


def main() -> None:
    soup = BeautifulSoup(SNAPSHOT.read_text(encoding="utf-8"), "lxml")
    referral = parse_referral(soup)
    groups = parse_closing_groups(soup)

    # De-duplicate: a few categories appear twice on the page with identical rules.
    seen, unique, dupes = {}, [], []
    for r in referral:
        k = r["category"]
        if k in seen:
            if seen[k]["bands"] != r["bands"]:
                raise ValueError(f"category listed twice with different rules: {k}")
            dupes.append(k)
            continue
        seen[k] = r
        unique.append(r)

    problems = assign_closing_groups(unique, groups)
    for p in problems:
        print("NOTE:", p)
    if any(p.startswith(("group", "'")) and "unmatched" in p or "two groups" in p for p in problems):
        raise SystemExit("closing-group matching problems; fix CLOSING_GROUP_ALIASES")

    doc = {
        "source_url": SOURCE_URL,
        "date_accessed": DATE_ACCESSED,
        "confidence": "official",
        "generated_by": "python -m src.fee_page_parser (do not edit by hand)",
        "notes": [
            "Referral fee = item price x pct of the band the WHOLE price falls in "
            "(page example: Apparel - Baby at Rs 1,450 x 7% = Rs 101.5). Not marginal.",
            "Bands: up_to is inclusive ('<= 1,000'); the next band starts above it ('> 1,000').",
            "Page footnote: fees exclude GST; 18% GST applies to all fees.",
            f"Duplicate rows dropped (identical rules): {sorted(set(dupes))}",
            "closing_group_* come from the page's group lists (text). Group-list names were matched to "
            "referral names via CLOSING_GROUP_ALIASES in src/fee_page_parser.py. Categories in no list get "
            "the 'Standard Fee' column (#/##), as labelled in the official closing-fee image.",
            *[f"Closing-group note: {p}" for p in problems],
        ],
        "referral": unique,
        "closing_fee_groups": {
            k: {"title": v["title"], "members": v["members"]} for k, v in groups.items()
        },
    }
    OUT.write_text(
        "# GENERATED from the official Amazon India fee page snapshot. Do not edit by hand.\n"
        + yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=120),
        encoding="utf-8",
    )
    print(f"referral categories: {len(unique)} (dropped {len(dupes)} duplicate rows)")
    print("closing groups:", {k: len(v["members"]) for k, v in groups.items()})
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
