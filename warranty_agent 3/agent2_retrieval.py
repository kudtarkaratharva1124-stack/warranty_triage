"""Agent 2: find similar past claims, TSBs and part details."""
import vectordb
from textutils import split_codes

TOP_CLAIMS = 8
TOP_TSBS = 3
MIN_SIMILARITY = 0.35

# Extra score added on top of semantic similarity for exact matches
BONUS = {"part": 0.4, "dtc": 0.2, "model": 0.1}


def score_item(similarity, same_part, same_dtc, same_model):
    return round(similarity + BONUS["part"] * same_part + BONUS["dtc"] * same_dtc
                 + BONUS["model"] * same_model, 3)


def is_relevant(similarity, same_part, same_dtc):
    return same_part or same_dtc or similarity >= MIN_SIMILARITY


def run(state):
    claim = state["claim"]
    claims, tsbs, parts = vectordb.load_data()
    claim_index, tsb_index = vectordb.index_all()

    query = " ".join([claim["complaint"], claim["technician_finding"], " ".join(claim["dtc_codes"])]).strip()
    codes = set(claim["dtc_codes"])
    model = claim["model"].lower()
    part = claim["part_number"]

    found_claims = []
    if query:
        scores = vectordb.similarities(claim_index, query)
    else:
        scores = {}
    for _, row in claims.iterrows():
        if row["claim_id"] == claim["claim_id"]:
            continue  # a claim must never be its own evidence
        similarity = scores.get(row["claim_id"], 0.0)
        same_part = bool(part) and row["part_number"] == part
        same_dtc = bool(codes & split_codes(row["dtc_codes"]))
        same_model = bool(model) and row["model"].lower() == model
        if not is_relevant(similarity, same_part, same_dtc):
            continue
        item = row.to_dict()
        item["claim_date"] = row["claim_date"].strftime("%Y-%m-%d")
        item["claim_cost_inr"] = float(row["claim_cost_inr"])
        item["similarity"] = similarity
        item["score"] = score_item(similarity, same_part, same_dtc, same_model)
        found_claims.append(item)

    found_tsbs = []
    scores = vectordb.similarities(tsb_index, query) if query else {}
    for _, row in tsbs.iterrows():
        similarity = scores.get(row["tsb_id"], 0.0)
        same_part = bool(part) and row["part_number"] == part
        same_dtc = bool(codes & split_codes(row["dtc_codes"]))
        same_model = bool(model) and model in [m.strip().lower() for m in row["models"].split(";")]
        if not is_relevant(similarity, same_part, same_dtc):
            continue
        item = row.to_dict()
        item["similarity"] = similarity
        item["score"] = score_item(similarity, same_part, same_dtc, same_model)
        found_tsbs.append(item)

    found_claims.sort(key=lambda x: (-x["score"], x["claim_id"]))
    found_tsbs.sort(key=lambda x: (-x["score"], x["tsb_id"]))
    part_rows = parts[parts["part_number"] == part]

    return {"retrieval": {
        "claims": found_claims[:TOP_CLAIMS],
        "tsbs": found_tsbs[:TOP_TSBS],
        "part": part_rows.iloc[0].to_dict() if len(part_rows) else None,
    }}


if __name__ == "__main__":
    from graph import run_cli
    run_cli("retrieval")
