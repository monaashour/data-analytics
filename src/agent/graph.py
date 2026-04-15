"""LangGraph workflow for querying and explaining the CSV dataset."""

import os
import re
from dataclasses import dataclass
from typing import Any, Dict

import pandas as pd
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph
from langgraph.runtime import Runtime
from pydantic import SecretStr
from typing_extensions import TypedDict

load_dotenv()

# ============================================================
# LOAD CSV
# ============================================================
CSV_PATH = os.getenv("CSV_PATH", "data.csv")
df = pd.read_csv(CSV_PATH)

# Clean data
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
df["Pipeline_amount_millions_euro"] = pd.to_numeric(
    df["Pipeline_amount_millions_euro"], errors="coerce"
)

df = df.dropna(subset=["Pipeline_amount_millions_euro"])


# ============================================================
# STATE
# ============================================================
class Context(TypedDict):
    """Runtime context values passed to graph nodes."""

    my_configurable_param: str


@dataclass
class State:
    """State object flowing through the graph."""

    prompt: str = ""
    mode: str = ""          # "explain" or "compute"
    result: str = ""
    response: str = ""


# ============================================================
# LLM
# ============================================================
def get_llm() -> ChatOpenAI:
    """Create the chat model client used by graph nodes."""
    model = os.getenv("OPENAI_MODEL") or "gpt-4o-mini"
    api_key = os.getenv("OPENAI_API_KEY")
    api_key_secret = SecretStr(api_key) if api_key else None

    return ChatOpenAI(
        model=model,
        api_key=api_key_secret,
        base_url=os.getenv("OPENAI_BASE_URL"),
        temperature=0,
    )


# ============================================================
# MODE DETECTOR
# ============================================================
async def decide_mode(state: State) -> Dict[str, Any]:
    """Classify the user prompt as dataset explanation or computation."""
    prompt = state.prompt.lower()

    # If user asks about structure → explain
    if any(word in prompt for word in [
        "what is this file",
        "columns",
        "describe",
        "structure",
        "what does it contain"
    ]):
        return {"mode": "explain"}

    # Otherwise → compute on data
    return {"mode": "compute"}


# ============================================================
# EXPLAIN FILE
# ============================================================
async def explain_file(state: State) -> Dict[str, Any]:
    """Return an LLM-generated explanation of the dataset columns and sample rows."""
    llm = get_llm()

    context = f"""
Columns: {list(df.columns)}

Sample rows:
{df.head(5).to_dict(orient="records")}
"""

    response = await llm.ainvoke(
        [
            {
                "role": "system",
                "content": (
                    "Explain this dataset clearly in simple business terms.\n"
                    "Describe what each column represents."
                ),
            },
            {
                "role": "user",
                "content": context,
            },
        ]
    )

    return {"response": response.content}


# ============================================================
# COMPUTE USING PANDAS (REAL DATA!)
# ============================================================
async def compute_answer(state: State) -> Dict[str, Any]:
    """Compute deterministic answers from dataframe operations when possible."""
    prompt = state.prompt.lower()

    try:
        # 🔹 Total pipeline
        if "total" in prompt or "sum" in prompt:
            total = df["Pipeline_amount_millions_euro"].sum()
            return {"result": f"Total pipeline: {total:.2f}"}

        # 🔹 By SVP
        if "by svp" in prompt or "per svp" in prompt:
            grouped = df.groupby("svp_name")["Pipeline_amount_millions_euro"].sum()
            return {"result": grouped.to_string()}

        # 🔹 Trend over time
        if "trend" in prompt or "over time" in prompt:
            grouped = df.groupby("Date")["Pipeline_amount_millions_euro"].sum()
            return {"result": grouped.to_string()}

        # 🔹 Filter by year
        if "202" in prompt:
            year_match = re.search(r"20\d{2}", prompt)
            if year_match is None:
                return {"result": "Please provide a valid 4-digit year (e.g., 2024)."}
            year = int(year_match.group())
            filtered = df[df["Year"] == year]
            total = filtered["Pipeline_amount_millions_euro"].sum()
            return {"result": f"Pipeline in {year}: {total:.2f}"}

        # 🔹 Default fallback
        return {"result": df.head(10).to_string()}

    except Exception as e:
        return {"result": f"Error processing data: {str(e)}"}


# ============================================================
# FINAL RESPONSE
# ============================================================
async def generate_response(state: State, runtime: Runtime[Context]) -> Dict[str, Any]:
    """Generate a concise natural-language response from computed results."""
    del runtime
    llm = get_llm()

    response = await llm.ainvoke(
        [
            {
                "role": "system",
                "content": "Answer clearly and briefly.",
            },
            {
                "role": "user",
                "content": f"""
User question:
{state.prompt}

Computed result:
{state.result}
""",
            },
        ]
    )

    return {"response": response.content}


# ============================================================
# ROUTING
# ============================================================
def route_mode(state: State) -> str:
    """Route execution to the correct node based on inferred mode."""
    return "explain_file" if state.mode == "explain" else "compute_answer"


# ============================================================
# GRAPH
# ============================================================
graph = (
    StateGraph(State, context_schema=Context)

    .add_node("decide_mode", decide_mode)
    .add_node("explain_file", explain_file)
    .add_node("compute_answer", compute_answer)
    .add_node("generate_response", generate_response)

    .add_edge("__start__", "decide_mode")

    .add_conditional_edges(
        "decide_mode",
        route_mode,
        {
            "explain_file": "explain_file",
            "compute_answer": "compute_answer",
        },
    )

    .add_edge("compute_answer", "generate_response")
    .add_edge("explain_file", "__end__")
    .add_edge("generate_response", "__end__")

    .compile(name="Simple Smart CSV Agent")
)