"""LangGraph wiring. Also holds the small command line helper used by the agent files."""
import argparse
import json
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

import config
import agent1_ingestion
import agent2_retrieval
import agent3_diagnosis
import agent4_confidence_risk
import agent5_recommendation
import agent6_explainability
import agent7_trend


class State(TypedDict, total=False):
    raw_text: str
    claim: dict
    ingestion_warnings: list
    missing_fields: list
    retrieval: dict
    diagnosis: dict
    trend: dict
    assessment: dict
    recommendation: dict
    explanation: dict


# Order matters. Trend runs before the risk step because risk uses it.
STEPS = [
    ("ingestion", agent1_ingestion.run),
    ("retrieval", agent2_retrieval.run),
    ("diagnosis", agent3_diagnosis.run),
    ("trend", agent7_trend.run),
    ("assessment", agent4_confidence_risk.run),
    ("recommendation", agent5_recommendation.run),
    ("explanation", agent6_explainability.run),
]
# Node names must differ from the state keys above
NODE = {name: f"{name}_agent" for name, _ in STEPS}


def build_graph(last_step="explanation"):
    """Chain the agents. last_step lets us stop early to test one agent."""
    graph = StateGraph(State)
    previous = START
    for name, function in STEPS:
        graph.add_node(NODE[name], function)
        graph.add_edge(previous, NODE[name])
        previous = NODE[name]
        if name == last_step:
            break
    graph.add_edge(previous, END)
    return graph.compile()


def read_claim_file(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Claim file not found: {path}")
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8-sig")


def read_flags(description, with_claim=False):
    parser = argparse.ArgumentParser(description=description)
    if with_claim:
        parser.add_argument("claim_file", help="claim document (.txt or .pdf)")
        parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    parser.add_argument("--no-llm", action="store_true", help="use rules instead of the LLM")
    parser.add_argument("--hash-embeddings", action="store_true", help="offline test embeddings")
    args = parser.parse_args()
    config.MODES["use_llm"] = not args.no_llm
    config.MODES["embeddings"] = "hash" if args.hash_embeddings else "minilm"
    return args


def run_claim(raw_text, last_step="explanation"):
    return build_graph(last_step).invoke({"raw_text": raw_text})


def run_cli(step):
    """Run the pipeline up to one agent and print what that agent produced."""
    args = read_flags(f"Run the pipeline up to the {step} step", with_claim=True)
    state = run_claim(read_claim_file(args.claim_file), step)
    if step == "ingestion":
        output = {k: state[k] for k in ["claim", "missing_fields", "ingestion_warnings"]}
    else:
        output = state[step]
    print(json.dumps(output, indent=2, default=str))
