"""Agent 7: failure trend analysis (README section 6).

This compares CLAIM COUNTS between two six month windows. It is not a failure
rate, because we have no data on how many units were sold.
"""
import pandas as pd

import config
import vectordb

WINDOW_MONTHS = 6
EMERGING_RATIO = 2.0   # recent count is at least double the earlier count
RISING_RATIO = 1.3
MIN_RECENT = 5         # fewer claims than this is too small to call a pattern


def analyse(claims, part_number, as_of=None):
    """Compare the last 6 months with the 6 months before that."""
    as_of = pd.Timestamp(as_of) if as_of else claims["claim_date"].max()
    middle = as_of - pd.DateOffset(months=WINDOW_MONTHS)
    start = middle - pd.DateOffset(months=WINDOW_MONTHS)

    rows = claims[claims["part_number"] == part_number]
    recent = int(((rows["claim_date"] > middle) & (rows["claim_date"] <= as_of)).sum())
    previous = int(((rows["claim_date"] > start) & (rows["claim_date"] <= middle)).sum())
    ratio = round(recent / previous, 1) if previous else None

    if recent >= MIN_RECENT and (ratio is None or ratio >= EMERGING_RATIO):
        label = "EMERGING"
    elif recent >= MIN_RECENT and ratio >= RISING_RATIO:
        label = "RISING"
    elif recent + previous < MIN_RECENT:
        label = "INSUFFICIENT DATA"
    else:
        label = "STABLE"

    actions = []
    if label == "EMERGING":
        actions = ["Supplier investigation", "8D recommendation"]
        category = rows["component_category"].iloc[0]
        if config.CATEGORY_RISK.get(category, {}).get("safety") == "HIGH":
            actions.append("Field-campaign investigation")

    if ratio is not None:
        change = f"claim volume changed {ratio}x ({previous} to {recent})"
    else:
        change = f"{recent} recent claims and none in the earlier window"

    return {"part_number": part_number, "as_of": as_of.strftime("%Y-%m-%d"),
            "recent_claims": recent, "previous_claims": previous, "ratio": ratio,
            "label": label, "suggested_actions": actions,
            "summary": f"{label}: {change}, last {WINDOW_MONTHS} months against the {WINDOW_MONTHS} before"}


def run(state):
    claims, _, _ = vectordb.load_data()
    return {"trend": analyse(claims, state["claim"]["part_number"])}


if __name__ == "__main__":
    # Scan every part in the history
    claims, _, _ = vectordb.load_data()
    print(f"Claim volume trend as of {claims['claim_date'].max():%Y-%m-%d}\n")
    for part_number in sorted(claims["part_number"].unique()):
        result = analyse(claims, part_number)
        print(f"{part_number}: {result['summary']}")
        if result["suggested_actions"]:
            print(f"    Suggested: {', '.join(result['suggested_actions'])}")
