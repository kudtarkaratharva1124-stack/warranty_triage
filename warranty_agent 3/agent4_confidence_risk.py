"""Agent 4: score confidence and risk. This gives inputs only, it makes no decision.

Everything here is calculated in code, so every number can be explained.
"""
from collections import Counter
from statistics import median

import config
import vectordb
from textutils import split_codes, text_matches

# Points for each factor named in the README. They add up to 100.
WEIGHTS = {"part_number": 20, "symptom": 20, "technician_finding": 20,
           "model": 10, "dtc": 15, "tsb": 15}
FULL_SUPPORT = 3          # this many matching claims earns full points for a factor
STRONG_CLAIMS = 5
STRONG_SCORE = 75
WEAK_SCORE = 45
FINANCIAL_HIGH = 50000    # rupees
FINANCIAL_MEDIUM = 15000
FIELD_HIGH = 10           # claims in the last 6 months
FIELD_MEDIUM = 4
DANGER_WORDS = ["fire", "smoke", "brake failure", "loss of power", "stall", "loss of steering"]


def linked_root_cause(cause, retrieval):
    """The recorded root cause that the cited evidence points to most often."""
    records = {c["claim_id"]: c["root_cause"] for c in retrieval["claims"]}
    records.update({t["tsb_id"]: t["root_cause"] for t in retrieval["tsbs"]})
    counts = Counter(records[i] for i in cause["evidence_ids"] if records.get(i))
    return counts.most_common(1)[0][0] if counts else ""


def find_support(claim, root_cause, claims, tsbs):
    """All past claims and TSBs for this part that recorded this root cause."""
    rows = claims[(claims["part_number"] == claim["part_number"])
                  & (claims["root_cause"] == root_cause)
                  & (claims["claim_id"] != claim["claim_id"])]
    bulletins = tsbs[(tsbs["part_number"] == claim["part_number"]) & (tsbs["root_cause"] == root_cause)]
    return rows, bulletins


def score_confidence(claim, rows, bulletins):
    codes = set(claim["dtc_codes"])
    counts = {
        "part_number": len(rows),
        "symptom": sum(text_matches(claim["complaint"], t) for t in rows["complaint"]),
        "technician_finding": sum(text_matches(claim["technician_finding"], t) for t in rows["technician_finding"]),
        "model": int((rows["model"].str.lower() == claim["model"].lower()).sum()),
        "dtc": sum(bool(codes & split_codes(t)) for t in rows["dtc_codes"]),
        "tsb": len(bulletins),
    }
    factors = []
    for name, weight in WEIGHTS.items():
        needed = 1 if name == "tsb" else FULL_SUPPORT
        points = round(weight * min(counts[name] / needed, 1), 1)
        factors.append({"factor": name, "matches": int(counts[name]), "points": points, "out_of": weight})
    score = round(sum(f["points"] for f in factors))

    if score < WEAK_SCORE or (len(rows) < 2 and len(bulletins) == 0):
        strength = "WEAK"
    elif score >= STRONG_SCORE and len(rows) >= STRONG_CLAIMS:
        strength = "STRONG"
    else:
        strength = "MODERATE"
    return score, strength, factors


def level(value, high, medium):
    if value >= high:
        return "HIGH"
    return "MEDIUM" if value >= medium else "LOW"


def score_risk(claim, part, rows, trend):
    table = []

    def add(name, rating, reason):
        table.append({"factor": name, "level": rating, "reason": reason})

    if len(rows):
        cost = median(rows["claim_cost_inr"])
        add("financial", level(cost, FINANCIAL_HIGH, FINANCIAL_MEDIUM),
            f"median past claim cost Rs {cost:,.0f}")
    elif part:
        cost = float(part["unit_cost_inr"])
        add("financial", level(cost, FINANCIAL_HIGH, FINANCIAL_MEDIUM), f"part cost Rs {cost:,.0f}")
    else:
        add("financial", "UNKNOWN", "no cost data")

    category = part["component_category"] if part else ""
    known = config.CATEGORY_RISK.get(category)
    safety = known["safety"] if known else "UNKNOWN"
    reason = f"category '{category}'" if known else "part category not known"
    text = f"{claim['complaint']} {claim['technician_finding']}".lower()
    danger = [w for w in DANGER_WORDS if w in text]
    if danger:
        safety, reason = "HIGH", f"claim mentions {', '.join(danger)}"
    add("safety", safety, reason)
    add("criticality", known["criticality"] if known else "UNKNOWN", f"category '{category or 'unknown'}'")

    trend_level = {"EMERGING": "HIGH", "RISING": "MEDIUM", "STABLE": "LOW"}.get(trend["label"], "UNKNOWN")
    add("failure_trend", trend_level, trend["summary"])
    add("field_impact", level(trend["recent_claims"], FIELD_HIGH, FIELD_MEDIUM),
        f"{trend['recent_claims']} claims for this part in the last 6 months")

    levels = [row["level"] for row in table]
    safety_level = table[1]["level"]
    if safety_level == "HIGH" or levels.count("HIGH") >= 2:
        overall = "HIGH"
    elif "HIGH" in levels or "UNKNOWN" in levels or levels.count("MEDIUM") >= 2:
        overall = "MEDIUM"
    else:
        overall = "LOW"
    return overall, table


def run(state):
    claim, retrieval = state["claim"], state["retrieval"]
    claims, tsbs, _ = vectordb.load_data()
    causes = state["diagnosis"]["causes"]
    root_cause = linked_root_cause(causes[0], retrieval) if causes else ""
    rows, bulletins = find_support(claim, root_cause, claims, tsbs)

    score, strength, factors = score_confidence(claim, rows, bulletins)
    overall, table = score_risk(claim, retrieval["part"], rows, state["trend"])
    levels = {row["factor"]: row["level"] for row in table}

    return {"assessment": {
        "linked_root_cause": root_cause,
        "confidence": score,
        "evidence_strength": strength,
        "confidence_factors": factors,
        "overall_risk": overall,
        "financial_impact": levels["financial"],
        "safety_relevance": levels["safety"],
        "failure_trend": state["trend"]["label"],
        "risk_table": table,
        "supporting_claim_ids": rows.sort_values("claim_date", ascending=False)["claim_id"].tolist(),
        "supporting_tsb_ids": bulletins["tsb_id"].tolist(),
    }}


if __name__ == "__main__":
    from graph import run_cli
    run_cli("assessment")
