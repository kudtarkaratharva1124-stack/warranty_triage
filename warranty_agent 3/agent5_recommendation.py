"""Agent 5: make ONE final decision: APPROVE, REJECT or ESCALATE.

Plain rules, checked in order. The first rule that applies decides.
"""
import argparse
import re
from datetime import date

import pandas as pd

# All decision thresholds are here. These are assumptions an engineer should confirm.
RULES = {
    "min_confidence_to_approve": 75,
    "escalate_safety_levels": ["HIGH", "UNKNOWN"],
    "escalate_financial_levels": ["HIGH", "UNKNOWN"],
    "escalate_trends": ["EMERGING"],
}
EXCLUSIONS = ["impact damage", "accident damage", "flood damage", "unauthorised modification",
              "unauthorized modification", "aftermarket tuning", "misuse", "tampering"]
NEGATIONS = ["no", "not", "without", "nil"]


def find_exclusions(text):
    """Find exclusion phrases, skipping ones such as 'no impact damage'."""
    found = []
    # A negation only counts inside the same sentence or clause
    for clause in re.split(r"[.;,]|\bbut\b", text.lower()):
        for phrase in EXCLUSIONS:
            position = clause.find(phrase)
            if position == -1:
                continue
            before = re.findall(r"[a-z]+", clause[:position])[-4:]
            if not any(word in NEGATIONS for word in before):
                found.append(phrase)
    return found


def check_coverage(claim, part):
    """Is the claim inside the warranty limits? Returns (status, reasons)."""
    if not part:
        return "UNKNOWN", ["part number is not in the parts list"]
    problems, unknown = [], []

    km_limit = int(part["warranty_km"])
    if claim.get("mileage_km"):
        if int(claim["mileage_km"]) > km_limit:
            problems.append(f"mileage {claim['mileage_km']} km is over the {km_limit} km limit")
    else:
        unknown.append("mileage is missing")

    month_limit = int(part["warranty_months"])
    if claim.get("sale_date"):
        end = pd.Timestamp(claim["sale_date"]) + pd.DateOffset(months=month_limit)
        claim_date = pd.Timestamp(claim.get("claim_date") or date.today())
        if claim_date > end:
            problems.append(f"{month_limit} month warranty ended on {end:%Y-%m-%d}")
    else:
        unknown.append("sale date is missing")

    if problems:
        return "OUT", problems
    if unknown:
        return "UNKNOWN", unknown
    return "IN", ["within mileage and time limits"]


def decide(inputs):
    """inputs is a plain dictionary so this can be tested on its own."""
    def result(decision, reasons):
        return {"decision": decision, "reasons": reasons,
                "needs_human_signoff": decision != "APPROVE",
                "coverage": inputs["coverage"]}

    if inputs["missing_fields"]:
        return result("ESCALATE", [f"required fields are missing: {', '.join(inputs['missing_fields'])}"])
    if not inputs["has_diagnosis"]:
        return result("ESCALATE", ["no root cause is supported by evidence"])

    # Safety goes to an engineer even if the claim also looks rejectable
    if inputs["safety_relevance"] in RULES["escalate_safety_levels"]:
        reasons = [f"safety relevance is {inputs['safety_relevance']}"]
        if inputs["coverage"] == "OUT" or inputs["exclusions"]:
            reasons.append("also check coverage: " + "; ".join(inputs["coverage_reasons"] + inputs["exclusions"]))
        return result("ESCALATE", reasons)

    if inputs["coverage"] == "OUT":
        return result("REJECT", inputs["coverage_reasons"])
    if inputs["exclusions"]:
        return result("REJECT", [f"technician finding mentions: {', '.join(inputs['exclusions'])}"])

    reasons = []
    if inputs["evidence_strength"] == "WEAK":
        reasons.append("evidence is WEAK")
    if inputs["confidence"] < RULES["min_confidence_to_approve"]:
        reasons.append(f"confidence {inputs['confidence']}% is below {RULES['min_confidence_to_approve']}%")
    if inputs["financial_impact"] in RULES["escalate_financial_levels"]:
        reasons.append(f"financial impact is {inputs['financial_impact']}")
    if inputs["failure_trend"] in RULES["escalate_trends"]:
        reasons.append("this part shows an emerging failure pattern")
    if inputs["coverage"] == "UNKNOWN":
        reasons.append("warranty coverage cannot be confirmed: " + "; ".join(inputs["coverage_reasons"]))
    if reasons:
        return result("ESCALATE", reasons)

    return result("APPROVE", [f"confidence {inputs['confidence']}% with {inputs['evidence_strength']} evidence",
                              "within warranty and no high risk factor"])


def run(state):
    claim, assessment = state["claim"], state["assessment"]
    coverage, coverage_reasons = check_coverage(claim, state["retrieval"]["part"])
    inputs = {
        **{k: assessment[k] for k in ["confidence", "evidence_strength", "safety_relevance",
                                      "financial_impact", "failure_trend"]},
        "missing_fields": state["missing_fields"],
        "has_diagnosis": bool(state["diagnosis"]["causes"]),
        "coverage": coverage,
        "coverage_reasons": coverage_reasons,
        "exclusions": find_exclusions(claim["technician_finding"]),
    }
    return {"recommendation": decide(inputs)}


# The example from section 3 of the README
README_EXAMPLE = {"confidence": 94, "evidence_strength": "STRONG", "safety_relevance": "HIGH",
                  "financial_impact": "HIGH", "failure_trend": "EMERGING", "missing_fields": [],
                  "has_diagnosis": True, "coverage": "IN", "coverage_reasons": [], "exclusions": []}


if __name__ == "__main__":
    import sys
    if "--example" in sys.argv:
        changes = argparse.ArgumentParser(description="Try the decision rules")
        changes.add_argument("--example", action="store_true")
        changes.add_argument("--confidence", type=int, default=94)
        changes.add_argument("--strength", default="STRONG", choices=["STRONG", "MODERATE", "WEAK"])
        changes.add_argument("--safety", default="HIGH", choices=["HIGH", "MEDIUM", "LOW", "UNKNOWN"])
        changes.add_argument("--financial", default="HIGH", choices=["HIGH", "MEDIUM", "LOW", "UNKNOWN"])
        changes.add_argument("--trend", default="EMERGING", choices=["EMERGING", "RISING", "STABLE"])
        args = changes.parse_args()
        example = {**README_EXAMPLE, "confidence": args.confidence, "evidence_strength": args.strength,
                   "safety_relevance": args.safety, "financial_impact": args.financial,
                   "failure_trend": args.trend}
        outcome = decide(example)
        print("Decision:", outcome["decision"])
        for reason in outcome["reasons"]:
            print(" -", reason)
    else:
        from graph import run_cli
        run_cli("recommendation")
