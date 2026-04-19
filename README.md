# ScholarGraph 

ScholarGraph is an AI-powered research assistant that transforms complex research papers into interactive, navigable knowledge graphs. It automatically extracts key concepts, links related ideas across different papers, and provides a beautiful full-screen visualization.

---

## Quick Setup Guide

This project is built with Python and FastAPI. Follow these steps to get it running on your local machine (Linux, macOS, or Windows).

### 1. Prerequisites

- **Python 3.10+** installed.
- **OpenAI API Key**: You'll need this to generate the concept trees.

### 2. Installation

Extract the zip file, open your terminal (or Command Prompt) in the project folder, and run:

```bash
# Create a virtual environment
python -m venv .venv

# Activate the environment
# On Linux/macOS:
source .venv/bin/activate
# On Windows:
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Configuration

Create a file named `.env` in the root directory (if it doesn't exist) and add your OpenAI API key:

```env
OPENAI_API_KEY=your_actual_api_key_here
```

### 4. Start the Application

Run the following command to start the server:

```bash
python main.py
```

Now, open your browser and go to:
**[http://localhost:8000](http://localhost:8000)**

---

## How to Use

1. **Sidebar Toggle**: Click the blue arrow tab on the left to show/hide the upload panel.
2. **Upload PDF**: Drag and drop a research paper (PDF) into the upload area or click to browse.
3. **Explore the Graph**:
   - **Click and Drag** to pan around.
   - **Mouse Wheel** to zoom in and out.
   - **Controls**: Use the buttons in the top-right to Reset, Zoom In, or Zoom Out.
4. **Automatic Linking**: As you upload more papers, the system will automatically find semantic connections between them!

---

## Project Structure

- `main.py`: The heart of the application (FastAPI server).
- `tree_generator.py`: AI logic using OpenAI (GPT-4o-mini) to extract concepts.
- `graph_manager.py`: Manages concept storage and semantic linking via ChromaDB.
- `pdf_parser.py`: Handles high-quality text extraction from PDFs.
- `static/`: The interactive web interface (Mermaid.js, Pan-Zoom, etc.).
- `chroma_db/`: Your local database where all extracted knowledge is saved.
- `requirements.txt`: List of all required Python packages.

---

## Deploying (Render + Vercel)

The backend runs on **Render** (FastAPI + ChromaDB + torch), the frontend on **Vercel**
(static `index.html` + `style.css` + `config.js`).

### 1. Push to GitHub
```bash
git add -A
git commit -m "Prepare for Render + Vercel deploy"
git push origin main
```

### 2. Backend → Render
1. Go to <https://dashboard.render.com> → **New +** → **Blueprint**.
2. Connect the `Scholar_Paper` repo. Render will read `render.yaml` and scaffold a `scholargraph-api` web service with a 1 GB persistent disk mounted at `/var/data`.
3. Under the service's **Environment** tab, set:
   - `OPENAI_API_KEY` = your key.
   - `ALLOWED_ORIGINS` = your Vercel URL (set after step 3). Use `*` for now if unknown.
4. Click **Create Blueprint**. First build takes ~8–12 min (torch + transformers download).
5. Once `GET https://scholargraph-api.onrender.com/papers` returns `{"papers":[]}`, the backend is live. Copy that URL.

### 3. Frontend → Vercel
1. Go to <https://vercel.com/new> → import the same repo.
2. Framework preset: **Other**. Build command auto-picks up from `vercel.json`.
3. Under **Environment Variables**, add `API_BASE` = the Render URL from step 2 (e.g. `https://scholargraph-api.onrender.com`).
4. Click **Deploy**. Vercel runs `build_frontend.sh` which writes that URL into `static/config.js`, then publishes `static/`.
5. After deploy, copy the Vercel URL and go back to Render → set `ALLOWED_ORIGINS` to that exact URL, then redeploy the backend.

### 4. Verify
Open the Vercel URL, drag in a PDF. The browser should call `https://<render-url>/upload` and the graph should render.

### Local development
Runs exactly as before with everything on one host:
```bash
source .venv/bin/activate
python main.py
# → http://localhost:8000
```

---

## Tech Stack

- **LLM**: GPT-4o-mini (via LangChain)
- **Vector Database**: ChromaDB
- **Embeddings**: Sentence-Transformers
- **Visualization**: Mermaid.js & svg-pan-zoom
- **Backend**: FastAPI
