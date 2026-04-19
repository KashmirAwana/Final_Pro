import os
import shutil
from pathlib import Path
from time import perf_counter
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from pdf_parser import extract_text_by_section
from tree_generator import generate_concept_tree
from graph_manager import GraphManager
from models import PaperSchema

app = FastAPI(title="ScholarGraph API")

# CORS: comma-separated list in ALLOWED_ORIGINS, or "*" in dev.
_origins = os.getenv("ALLOWED_ORIGINS", "*")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in _origins.split(",")] if _origins != "*" else ["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "uploads"))
UPLOAD_DIR.mkdir(exist_ok=True)

gm = GraphManager(persist_directory=os.getenv("CHROMA_DIR", "./chroma_db"))

CONTEXT_SECTION_ORDER = ("Abstract", "Introduction", "Methods", "Results", "Conclusion", "Full Content")
MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "6000"))
MAX_SECTION_CHARS = int(os.getenv("MAX_SECTION_CHARS", "1800"))


def _log_stage(filename: str, stage: str, started: float):
    print(f"[upload:{filename}] {stage} in {perf_counter() - started:.2f}s", flush=True)


def _build_context_text(sections: dict[str, str]) -> str:
    chunks = []
    total = 0

    for name in CONTEXT_SECTION_ORDER:
        content = sections.get(name)
        if not content:
            continue

        cleaned = " ".join(content.split())
        remaining = MAX_CONTEXT_CHARS - total
        if remaining <= 0:
            break

        excerpt = cleaned[: min(MAX_SECTION_CHARS, remaining)]
        if excerpt:
            chunks.append(f"{name}:\n{excerpt}")
            total += len(excerpt)

    if not chunks:
        return ""

    return "\n\n".join(chunks)


class ProcessResponse(BaseModel):
    status: str
    message: str
    paper_title: str


@app.post("/upload", response_model=ProcessResponse)
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")

    request_started = perf_counter()
    file_path = UPLOAD_DIR / file.filename
    print(f"[upload:{file.filename}] started", flush=True)

    save_started = perf_counter()
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    _log_stage(file.filename, "saved upload", save_started)

    try:
        parse_started = perf_counter()
        sections = extract_text_by_section(str(file_path))
        _log_stage(file.filename, "parsed PDF", parse_started)

        context_text = _build_context_text(sections)
        print(
            f"[upload:{file.filename}] using {len(context_text)} chars from sections: {', '.join(sections.keys())}",
            flush=True,
        )

        llm_started = perf_counter()
        root_concept = generate_concept_tree(context_text)
        _log_stage(file.filename, "generated concept tree", llm_started)

        paper_title = file_path.stem
        paper = PaperSchema(title=paper_title, root_concept=root_concept)

        embed_started = perf_counter()
        gm.embed_and_store(paper)
        _log_stage(file.filename, "embedded and stored concepts", embed_started)

        link_started = perf_counter()
        gm.link_concepts(paper)
        _log_stage(file.filename, "linked concepts", link_started)
        _log_stage(file.filename, "finished request", request_started)

        return ProcessResponse(
            status="success",
            message=f"Processed {file.filename}",
            paper_title=paper_title,
        )
    except Exception as e:
        print(f"[upload:{file.filename}] failed after {perf_counter() - request_started:.2f}s: {e}", flush=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/graph")
async def get_graph():
    return gm.get_graph_json()


@app.get("/papers")
async def get_papers():
    return {"papers": gm.list_papers()}


@app.post("/reset")
async def reset_graph():
    gm.clear()
    return {"status": "ok"}


@app.get("/graph/mermaid")
async def get_mermaid():
    graph_data = gm.get_graph_json()
    nodes = graph_data.get("nodes", [])
    links = graph_data.get("links", [])

    if not nodes:
        return {"mermaid": "graph TD\n    empty[\"Upload a paper to begin\"]"}

    def wrap_label(label: str, max_chars: int = 22) -> str:
        words = label.split()
        lines, current, length = [], [], 0
        for w in words:
            if length + len(w) > max_chars and current:
                lines.append(" ".join(current))
                current, length = [w], len(w)
            else:
                current.append(w)
                length += len(w) + 1
        if current:
            lines.append(" ".join(current))
        return "<br/>".join(lines)

    node_label = {n["id"]: wrap_label(n["label"].replace('"', "'")) for n in nodes}

    lines = ["graph TD"]
    for n in nodes:
        lines.append(f'    {n["id"]}["{node_label[n["id"]]}"]')
    for link in links:
        src, tgt = link["source"], link["target"]
        ltype = link.get("type", "hierarchical")
        if ltype == "hierarchical":
            lines.append(f"    {src} --> {tgt}")
        else:
            weight = link.get("weight", 0.0)
            lines.append(f'    {src} -. "{weight:.2f}" .-> {tgt}')

    return {"mermaid": "\n".join(lines)}


# Serve the frontend from static/ at "/". Registered LAST so API routes take priority.
app.mount("/", StaticFiles(directory="static", html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
