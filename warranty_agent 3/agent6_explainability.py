"""Agent 6: answer "WHY?" with counts and IDs taken from the data."""
import json
import re

from pydantic import BaseModel

import config
import vectordb
from textutils import split_codes, text_matches

SHOWN_CLAIMS = 5


class Why(BaseModel):
    explanation: str


def count_facts(claim, claims):
    """README section 4 style counts across all past claims for this part."""
    rows = claims[(claims["part_number"] == claim["part_number"]) & (claims["claim_id"] != claim["claim_id"])]
    codes = set(claim["dtc_codes"])
    return {
        "same_part": int(len(rows)),
        "same_symptom": int(sum(text_matches(claim["complaint"], t) for t in rows["complaint"])),
        "same_technician_finding": int(sum(text_matches(claim["technician_finding"], t)
                                           for t in rows["technician_finding"])),
        "same_dtc": int(sum(bool(codes & split_codes(t)) for t in rows["dtc_codes"])),
    }


def template_explanation(facts):
    counts = facts["counts"]
    lines = [f"Decision {facts['decision']} because {'; '.join(facts['reasons'])}."]
    if facts["root_cause"]:
        lines.append(f"The most likely root cause is: {facts['root_cause']}.")
        lines.append(f"The same part number appears in {counts['same_part']} past claims, with a matching "
                     f"symptom in {counts['same_symptom']} and a matching technician finding in "
                     f"{counts['same_technician_finding']} of them.")
    if facts["tsb_ids"]:
        lines.append(f"Relevant TSB: {', '.join(facts['tsb_ids'])}.")
    return " ".join(lines)


def unsupported_items(text, facts):
    """IDs or numbers in the LLM text that are not in the verified facts."""
    allowed = json.dumps(facts).upper().replace(",", "")
    allowed_tokens = set(re.findall(r"[A-Z0-9]+(?:[-.][A-Z0-9]+)*", allowed))
    allowed_numbers = set(re.findall(r"\d+(?:\.\d+)?", allowed))
    bad = []
    for token in re.findall(r"[A-Z0-9]+(?:[-.][A-Z0-9]+)*", text.upper().replace(",", "")):
        if not any(ch.isdigit() for ch in token) or token in allowed_tokens:
            continue
        numbers = re.findall(r"\d+(?:\.\d+)?", token)
        is_id = re.match(r"(C|TSB)-?\d", token)
        if is_id or not all(n in allowed_numbers for n in numbers):
            bad.append(token)
    return bad


def explain_with_llm(facts):
    system = ("Explain this warranty recommendation to an engineer in at most 5 plain sentences. "
              "Use only the facts given. Do not add numbers, IDs or claims of your own. "
              "Do not change the decision.")
    return config.ask_llm(Why, system, json.dumps(facts, indent=1)).explanation


def run(state):
    claim, assessment = state["claim"], state["assessment"]
    claims, _, _ = vectordb.load_data()
    recommendation = state["recommendation"]
    causes = state["diagnosis"]["causes"]

    facts = {
        "decision": recommendation["decision"],
        "reasons": recommendation["reasons"],
        "root_cause": causes[0]["root_cause"] if causes else "",
        "counts": count_facts(claim, claims),
        "supporting_claim_ids": assessment["supporting_claim_ids"][:SHOWN_CLAIMS],
        "total_supporting_claims": len(assessment["supporting_claim_ids"]),
        "tsb_ids": assessment["supporting_tsb_ids"],
        "confidence_percent": assessment["confidence"],
        "evidence_strength": assessment["evidence_strength"],
        "financial_impact": assessment["financial_impact"],
        "safety_relevance": assessment["safety_relevance"],
        "trend": state["trend"]["summary"],
        "suggested_actions": state["trend"]["suggested_actions"],
    }

    text, source, warnings = template_explanation(facts), "template", []
    if config.MODES["use_llm"]:
        written = explain_with_llm(facts)
        bad = unsupported_items(written, facts)
        if bad:
            warnings.append(f"LLM explanation rejected, it contained unverified items: {bad}")
        else:
            text, source = written, "llm"

    return {"explanation": {"why": text, "written_by": source, "facts": facts, "warnings": warnings}}


if __name__ == "__main__":
    from graph import run_cli
    run_cli("explanation")
