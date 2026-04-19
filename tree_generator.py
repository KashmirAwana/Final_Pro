import os
import re
import json
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from models import ConceptNode

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=api_key,
    temperature=0.1,
)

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
    chain = prompt | llm
    response = chain.invoke({"text": text[:12000]})

    raw = _extract_json(response.content)
    try:
        data = json.loads(raw)
        return ConceptNode.model_validate(data)
    except Exception as e:
        print(f"Error parsing Gemini response: {e}")
        print(f"Raw response: {raw[:500]}")
        raise ValueError(f"Failed to generate valid concept tree: {e}")


if __name__ == "__main__":
    sample = (
        "This paper introduces the Transformer architecture. It relies on Attention "
        "mechanisms, specifically Self-Attention and Multi-Head Attention."
    )
    tree = generate_concept_tree(sample)
    print(tree.model_dump_json(indent=2))
