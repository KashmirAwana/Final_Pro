import os
import re
import json
from time import perf_counter
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from models import ConceptNode

load_dotenv()

_LLM = None

SYSTEM_PROMPT = (
    "You are a scientific analyst. Convert the provided research paper text "
    "into a structured JSON tree of concepts.\n"
    "Level 1: Main method or topic.\n"
    "Level 2: Sub-components, algorithms, or theories.\n"
    "Level 3: Key details, parameters, or specific findings.\n\n"
    "Return ONLY valid JSON matching this schema (no markdown, no prose):\n"
    "{{\n"
    '  "id": "unique_snake_case_id",\n'
    '  "label": "Concept Name",\n'
    '  "summary": "Brief 1-2 sentence summary",\n'
    '  "children": [ {{ ... recursive ... }} ]\n'
    "}}\n"
    "Each id must be unique within the tree. Keep labels under 60 characters."
)


def _get_llm() -> ChatOpenAI:
    global _LLM
    if _LLM is not None:
        return _LLM

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is not set. Add it to your environment or .env before uploading a paper.")

    started = perf_counter()
    print("[startup] creating OpenAI client", flush=True)
    _LLM = ChatOpenAI(
        model="gpt-4o-mini",
        api_key=api_key,
        temperature=0.1,
    )
    print(f"[startup] OpenAI client ready in {perf_counter() - started:.2f}s", flush=True)
    return _LLM


def _extract_json(text: str) -> str:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        return fence.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start:end + 1]
    return text


def generate_concept_tree(text: str) -> ConceptNode:
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "Extracted paper text:\n\n{text}"),
    ])
    print(f"[llm] sending {len(text)} characters to gpt-4o-mini", flush=True)
    started = perf_counter()
    chain = prompt | _get_llm()
    response = chain.invoke({"text": text})
    print(f"[llm] response received in {perf_counter() - started:.2f}s", flush=True)

    raw = _extract_json(response.content)
    try:
        data = json.loads(raw)
        return ConceptNode.model_validate(data)
    except Exception as e:
        print(f"Error parsing LLM response: {e}")
        print(f"Raw response: {raw[:500]}")
        raise ValueError(f"Failed to generate valid concept tree: {e}")


if __name__ == "__main__":
    sample = (
        "This paper introduces the Transformer architecture. It relies on Attention "
        "mechanisms, specifically Self-Attention and Multi-Head Attention."
    )
    tree = generate_concept_tree(sample)
    print(tree.model_dump_json(indent=2))
