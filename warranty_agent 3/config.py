"""Settings and LLM setup shared by all the agents."""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")

CLAIMS_CSV = BASE_DIR / "data" / "warranty_claims.csv"
TSB_CSV = BASE_DIR / "data" / "tsbs.csv"
PARTS_CSV = BASE_DIR / "data" / "parts.csv"
CHROMA_DIR = BASE_DIR / "chroma_db"

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "anthropic")   # "anthropic" or "openai"
LLM_MODEL = os.getenv("LLM_MODEL", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "")             # for a local or company server
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# These two are switched by command line flags
MODES = {"use_llm": True, "embeddings": "minilm"}

# How safety relevant and how critical each component category is.
# These are assumptions for the demo. An engineer should confirm them.
CATEGORY_RISK = {
    "Braking": {"safety": "HIGH", "criticality": "HIGH"},
    "Steering": {"safety": "HIGH", "criticality": "HIGH"},
    "Turbocharging": {"safety": "HIGH", "criticality": "HIGH"},
    "Cooling": {"safety": "MEDIUM", "criticality": "HIGH"},
    "Electrical": {"safety": "MEDIUM", "criticality": "MEDIUM"},
    "HVAC": {"safety": "LOW", "criticality": "LOW"},
    "Infotainment": {"safety": "LOW", "criticality": "LOW"},
}


def get_llm():
    """Create the chat model chosen in the .env file."""
    if LLM_PROVIDER == "anthropic":
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set. Add it to .env or run with --no-llm")
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=LLM_MODEL or "claude-sonnet-5-5", max_tokens=2000)

    if LLM_PROVIDER == "openai":
        # Works with OpenAI and with OpenAI-compatible servers such as Ollama
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set. Add it to .env or run with --no-llm")
        if not LLM_MODEL:
            raise RuntimeError("LLM_MODEL is not set in .env")
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=LLM_MODEL, base_url=LLM_BASE_URL or None)

    raise RuntimeError(f"Unknown LLM_PROVIDER: {LLM_PROVIDER}")


def ask_llm(schema, system, user):
    """Ask the LLM and get the answer back as a Pydantic object."""
    options = {"method": "json_schema"} if LLM_PROVIDER == "anthropic" else {}
    model = get_llm().with_structured_output(schema, **options)
    answer = model.invoke([("system", system), ("human", user)])
    if answer is None:
        raise RuntimeError("The LLM did not return a structured answer")
    return answer
