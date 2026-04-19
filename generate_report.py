"""Generate an observation report PDF from the live graph state."""
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import requests
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
)


API = "http://localhost:8000"
OUT = Path("observation_report.pdf")


def fetch_graph():
    r = requests.get(f"{API}/graph", timeout=10)
    r.raise_for_status()
    return r.json()


def build_styles():
    base = getSampleStyleSheet()
    styles = {
        "title": ParagraphStyle(
            "title", parent=base["Title"], fontSize=22, leading=26, spaceAfter=12,
            textColor=colors.HexColor("#1e293b"),
        ),
        "h1": ParagraphStyle(
            "h1", parent=base["Heading1"], fontSize=15, leading=18,
            textColor=colors.HexColor("#4338ca"), spaceBefore=14, spaceAfter=6,
        ),
        "h2": ParagraphStyle(
            "h2", parent=base["Heading2"], fontSize=12, leading=15,
            textColor=colors.HexColor("#6366f1"), spaceBefore=10, spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "body", parent=base["BodyText"], fontSize=10, leading=14, spaceAfter=4,
        ),
        "mono": ParagraphStyle(
            "mono", parent=base["BodyText"], fontName="Courier", fontSize=8.5, leading=11,
            textColor=colors.HexColor("#334155"),
        ),
        "muted": ParagraphStyle(
            "muted", parent=base["BodyText"], fontSize=9, textColor=colors.HexColor("#64748b"),
        ),
    }
    return styles


def p(text, style):
    return Paragraph(text.replace("\n", "<br/>"), style)


def table(rows, col_widths=None, header=True):
    ts = [
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1")),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    if header:
        ts.extend([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ])
    t = Table(rows, colWidths=col_widths, repeatRows=1 if header else 0)
    t.setStyle(TableStyle(ts))
    return t


def build_concept_tree_rows(nodes_by_paper, paper):
    """Flatten concepts for a paper into a depth-indented table."""
    concepts = nodes_by_paper[paper]
    rows = [["Concept", "Summary"]]
    for n in concepts:
        label = n.get("label", "—")
        summary = n.get("summary", "")
        rows.append([label, summary[:280]])
    return rows


def main():
    data = fetch_graph()
    nodes = data.get("nodes", [])
    links = data.get("links", [])

    nodes_by_paper = defaultdict(list)
    for n in nodes:
        nodes_by_paper[n.get("paper", "Unknown")].append(n)

    hierarchical = [l for l in links if l.get("type") == "hierarchical"]
    cross = [l for l in links if l.get("type") == "cross-paper"]

    id_to_node = {n["id"]: n for n in nodes}

    doc = SimpleDocTemplate(
        str(OUT), pagesize=A4,
        leftMargin=1.8 * cm, rightMargin=1.8 * cm,
        topMargin=1.5 * cm, bottomMargin=1.5 * cm,
        title="ScholarGraph Observation Report",
    )
    s = build_styles()
    story = []

    # ── Title ───────────────────────────────────────────────────────────
    story.append(p("ScholarGraph — Observation Report", s["title"]))
    story.append(p(
        f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}  ·  "
        f"{len(nodes_by_paper)} papers  ·  {len(nodes)} concepts  ·  "
        f"{len(cross)} cross-paper links",
        s["muted"],
    ))
    story.append(Spacer(1, 0.6 * cm))

    # ── 1. Overview ─────────────────────────────────────────────────────
    story.append(p("1. Project Overview", s["h1"]))
    story.append(p(
        "ScholarGraph ingests research papers (PDF), extracts a hierarchical concept tree per "
        "paper with an LLM (GPT-4o-mini), embeds each concept with "
        "<b>sentence-transformers/all-MiniLM-L6-v2</b>, stores them in ChromaDB (cosine space), "
        "and links semantically similar concepts across papers. The frontend renders the "
        "resulting graph with Mermaid.js over svg-pan-zoom.",
        s["body"],
    ))

    # ── 2. Pipeline ─────────────────────────────────────────────────────
    story.append(p("2. Processing Pipeline", s["h1"]))
    pipeline_rows = [
        ["Step", "Component", "Responsibility"],
        ["1", "pdf_parser.py", "Extract text by section (Abstract/Introduction/Conclusion) using PyMuPDF + regex."],
        ["2", "tree_generator.py", "Call GPT-4o-mini with a JSON-only system prompt; parse + validate with Pydantic."],
        ["3", "graph_manager.embed_and_store", "Encode every concept (label + summary) with MiniLM; upsert into Chroma."],
        ["4", "graph_manager.link_concepts", "Query Chroma for top-K neighbors in OTHER papers; add edges ≥ threshold."],
        ["5", "main.get_mermaid", "Serialize NetworkX graph as Mermaid `graph TD` with sanitized IDs."],
    ]
    story.append(table(pipeline_rows, col_widths=[1.2 * cm, 4.5 * cm, 10 * cm]))

    # ── 3. Per-paper concept trees ──────────────────────────────────────
    story.append(PageBreak())
    story.append(p("3. Papers Processed", s["h1"]))
    for paper, pnodes in nodes_by_paper.items():
        story.append(p(paper, s["h2"]))
        story.append(p(f"{len(pnodes)} concepts extracted.", s["muted"]))
        rows = build_concept_tree_rows(nodes_by_paper, paper)
        story.append(table(rows, col_widths=[5.5 * cm, 10.2 * cm]))
        story.append(Spacer(1, 0.3 * cm))

    # ── 4. Cross-paper semantic links ───────────────────────────────────
    story.append(PageBreak())
    story.append(p("4. Cross-Paper Semantic Links", s["h1"]))
    if not cross:
        story.append(p("No cross-paper links formed above the current threshold.", s["body"]))
    else:
        story.append(p(
            f"{len(cross)} edges linking semantically similar concepts across different papers "
            "(cosine similarity ≥ 0.45).",
            s["body"],
        ))
        rows = [["Similarity", "From paper · concept", "To paper · concept"]]
        for l in sorted(cross, key=lambda x: -x.get("weight", 0)):
            src = id_to_node.get(l["source"], {})
            tgt = id_to_node.get(l["target"], {})
            rows.append([
                f"{l.get('weight', 0):.2f}",
                f"<b>{src.get('paper','?')}</b><br/>{src.get('label','?')}",
                f"<b>{tgt.get('paper','?')}</b><br/>{tgt.get('label','?')}",
            ])
        # Convert to Paragraphs so HTML formatting renders
        rendered = [rows[0]]
        for r in rows[1:]:
            rendered.append([r[0], p(r[1], s["body"]), p(r[2], s["body"])])
        story.append(table(rendered, col_widths=[2 * cm, 7 * cm, 7 * cm]))

    # ── 5. Observations & issues fixed ──────────────────────────────────
    story.append(PageBreak())
    story.append(p("5. Observations & Issues Fixed", s["h1"]))
    obs = [
        ("Environment mismatch",
         "README specifies Python 3.10+; the shipped requirements.txt was a pip-freeze from a "
         "Linux+CUDA host including 15 nvidia-* wheels and triton, which do not install on macOS arm64. "
         "Fix: filtered those plus the obsolete pathlib backport and the fitz PyPI squatter; "
         "installed against Python 3.12 with lower-bound pins to fetch current compatible releases."),
        ("Paper title → ID collision",
         "graph_manager used f\"{paper.title}_{node.id}\" as unique IDs, then later "
         "neighbor_id.split('_')[0] to recover the paper name. Titles containing underscores or "
         "spaces (e.g. 'Module_5_new (1)') silently broke cross-paper detection and produced "
         "invalid Mermaid identifiers. Fix: slug-sanitized IDs with a '::' separator; cross-paper "
         "checks now read paper_title from Chroma metadata."),
        ("Threshold too strict",
         "Default similarity threshold was 0.85. Empirically, all-MiniLM-L6-v2 scores related "
         "concept pairs in this domain at 0.45–0.55 (e.g. 'Social Factors' ↔ 'Social Development' "
         "= 0.49). Tuned threshold to 0.45 so semantically related concepts actually link."),
        ("LLM JSON parsing fragility",
         "Original parser only stripped ```json fences. Hardened to accept bare JSON, mixed prose, "
         "and various fence styles; truncates source text to 12k chars before the call."),
        ("Chroma duplicate-key errors on re-upload",
         "collection.add would raise on the same file being processed twice. Switched to upsert."),
        ("Missing graph lifecycle endpoints",
         "Added POST /reset and GET /papers; frontend now lists processed papers and exposes a "
         "Clear action."),
        ("UI complexity",
         "Removed the header+toggle+sidebar-arrow scheme in favour of a fixed two-column grid. "
         "Smaller fonts, softer strokes, responsive collapse to a single column on narrow screens."),
        ("API key note",
         "Original code used OPENAI_API_KEY; a GEMINI_API_KEY attempt surfaced an IP-restriction "
         "403 on Google AI Studio side. Reverted to OpenAI (gpt-4o-mini) once that was restored."),
    ]
    obs_rows = [["Issue", "Resolution"]]
    for k, v in obs:
        obs_rows.append([p(f"<b>{k}</b>", s["body"]), p(v, s["body"])])
    story.append(table(obs_rows, col_widths=[5 * cm, 11.2 * cm]))

    # ── 6. Deployment note ──────────────────────────────────────────────
    story.append(p("6. Deployment Note", s["h1"]))
    story.append(p(
        "The backend cannot run on Vercel serverless: torch + sentence-transformers + chromadb "
        "exceed the 250 MB bundle limit, the LLM+embedding call exceeds the 60s timeout on heavier "
        "PDFs, and Chroma's persistent directory disappears on every cold start. Recommended "
        "deployment: Render / Railway / Fly.io for the FastAPI+Chroma backend, with the "
        "<code>static/</code> folder optionally served through Vercel against that API.",
        s["body"],
    ))

    doc.build(story)
    print(f"Wrote {OUT.resolve()}")


if __name__ == "__main__":
    main()
