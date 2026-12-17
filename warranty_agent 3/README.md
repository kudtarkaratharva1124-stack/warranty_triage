# Automotive Warranty AI Agent

A "Virtual Warranty Engineer": reads a claim, finds evidence, diagnoses, scores confidence and risk,
makes one decision (APPROVE / REJECT / ESCALATE) and explains why.

## Flow
Ingestion -> Retrieval -> Diagnosis -> Trend -> Confidence + Risk -> Recommendation -> Explainability

| File | Job |
|---|---|
| main.py | runs a claim through everything |
| app.py | Streamlit screen: runs a claim through every agent and shows each step |
| graph.py | LangGraph wiring and command line flags |
| config.py | settings, LLM setup, category risk table |
| vectordb.py | data loading, embeddings, ChromaDB |
| textutils.py | small shared text helpers |
| agent1_ingestion.py | claim text to checked fields |
| agent2_retrieval.py | semantic search plus part, DTC and model matching |
| agent3_diagnosis.py | top 1-3 causes, citations checked |
| agent4_confidence_risk.py | confidence score and risk table (code only) |
| agent5_recommendation.py | the final decision (rules only) |
| agent6_explainability.py | counts, supporting IDs and the "why" |
| agent7_trend.py | claim volume trend |

## Setup
    python -m venv venv
    venv\Scripts\activate            (Windows)
    source venv/bin/activate         (Mac or Linux)
    pip install -r requirements.txt

For the LLM, copy .env.example to .env and add your key. Use only an LLM approved for the data you send.

## Run
    python main.py data/claim_turbo.txt
    python main.py data/claim_turbo.txt --no-llm --hash-embeddings    (fully offline)

--no-llm uses rules. Ingestion then needs "Label: value" lines, as in the sample claims.
--hash-embeddings is a crude word-overlap stand-in for testing, not real semantic search.

## Streamlit screen
    streamlit run app.py

- The LLM is always used first. If the LLM service cannot be reached (network down or timeout),
  the claim is analysed again with the rule-based engine and the screen clearly says so.
- The left sidebar contains only the app name and links to Analyse claim, Trend scan and
  Knowledge base. The knowledge base loads silently at startup. Configuration or loading
  errors appear in the main area and disable analysis. There is no permanent status panel.
- On Analyse claim, upload a PDF or TXT file and select Analyse claim. The live progress
  box shows each agent's timing. The decision, confidence, evidence, risk and coverage
  appear above the results. Use the left menu to review each agent's output, starting
  with Recommendation, or select Export to download JSON. If analysis stops, the screen
  identifies the failed step and shows the error. Invalid keys and model IDs do not trigger fallback.
- Trend scan: claim volume trend for every part.
- Knowledge base: the past claims, TSBs and parts used as evidence.

## Limits
- The data in data/ is synthetic and very clean, so confidence scores look higher than real data would give.
- Confidence is a points score of matching evidence, not a probability that the diagnosis is right.
- Citations are checked to exist in the retrieved evidence, not that they logically prove the cause.
- The trend is claim volume, not failure rate: there is no units-sold data.
- Safety categories (config.py) and decision thresholds (agent5) are assumptions to be confirmed.
- No accuracy evaluation in this version.
