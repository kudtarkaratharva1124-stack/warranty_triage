"""Run one warranty claim through all the agents and print a report."""
import json

import config
from graph import read_claim_file, read_flags, run_claim


def print_report(state):
    claim, assessment = state["claim"], state["assessment"]
    recommendation, explanation = state["recommendation"], state["explanation"]
    facts = explanation["facts"]

    llm = f"{config.LLM_PROVIDER} LLM" if config.MODES["use_llm"] else "rules only, no LLM"
    print("=" * 70)
    print(f"WARRANTY CLAIM {claim['claim_id'] or '(no ID)'}   [{llm}; {config.MODES['embeddings']} embeddings]")
    print("=" * 70)
    print(f"Vehicle : {claim['model']} {claim['model_year']}   VIN {claim['vin'] or '-'}")
    print(f"Part    : {claim['part_number'] or '-'}   Mileage {claim['mileage_km'] or '-'} km")
    print(f"Problem : {claim['complaint'] or '-'}")

    print("\nLIKELY ROOT CAUSES")
    if not state["diagnosis"]["causes"]:
        print("  None supported by evidence")
    for number, cause in enumerate(state["diagnosis"]["causes"], 1):
        print(f"  {number}. {cause['root_cause']}")
        print(f"     Evidence: {', '.join(cause['evidence_ids'])}")

    print(f"\nCONFIDENCE (top cause): {assessment['confidence']}%   Evidence: {assessment['evidence_strength']}")
    for f in assessment["confidence_factors"]:
        print(f"  {f['factor']:20} {f['points']:>5} / {f['out_of']:<3} ({f['matches']} matches)")

    print(f"\nRISK: {assessment['overall_risk']}")
    for row in assessment["risk_table"]:
        print(f"  {row['factor']:15} {row['level']:8} {row['reason']}")

    print(f"\nFINAL DECISION: {recommendation['decision']}")
    for reason in recommendation["reasons"]:
        print(f"  - {reason}")
    if recommendation["needs_human_signoff"]:
        print("  Needs human sign-off")

    counts = facts["counts"]
    print("\nWHY?")
    print(f"  {explanation['why']}")
    print(f"  Same part in {counts['same_part']} claims, same symptom in {counts['same_symptom']}, "
          f"same technician finding in {counts['same_technician_finding']}, same DTC in {counts['same_dtc']}")
    shown = ", ".join(facts["supporting_claim_ids"]) or "none"
    print(f"  Supporting claims ({facts['total_supporting_claims']} total): {shown}")
    print(f"  Relevant TSB: {', '.join(facts['tsb_ids']) or 'none'}")
    if facts["suggested_actions"]:
        print(f"  Suggested actions: {', '.join(facts['suggested_actions'])}")

    warnings = (state["ingestion_warnings"] + state["diagnosis"]["warnings"] + explanation["warnings"])
    if warnings:
        print("\nWARNINGS")
        for warning in warnings:
            print(f"  ! {warning}")


def main():
    args = read_flags("Automotive Warranty AI Agent", with_claim=True)
    state = run_claim(read_claim_file(args.claim_file))
    if args.json:
        print(json.dumps(state, indent=2, default=str))
    else:
        print_report(state)


if __name__ == "__main__":
    main()
