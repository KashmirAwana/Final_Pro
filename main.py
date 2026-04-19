import os
import shutil
from pathlib import Path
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


class ProcessResponse(BaseModel):
    status: str
    message: str
    paper_title: str


@app.post("/upload", response_model=ProcessResponse)
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")

    file_path = UPLOAD_DIR / file.filename
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        sections = extract_text_by_section(str(file_path))

        context_parts = [sections[s] for s in ("Abstract", "Introduction", "Conclusion") if s in sections]
        if context_parts:
            context_text = "\n\n".join(context_parts)
        else:
            context_text = "\n\n".join(sections.values())[:8000]

        root_concept = generate_concept_tree(context_text)

        paper_title = file_path.stem
        paper = PaperSchema(title=paper_title, root_concept=root_concept)

        gm.embed_and_store(paper)
        gm.link_concepts(paper)

        return ProcessResponse(
            status="success",
            message=f"Processed {file.filename}",
            paper_title=paper_title,
        )
    except Exception as e:
        print(f"Error processing {file.filename}: {e}")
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
