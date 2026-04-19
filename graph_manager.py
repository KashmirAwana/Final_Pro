import re
import math
import hashlib
import chromadb
import networkx as nx
from time import perf_counter
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any
from models import PaperSchema, ConceptNode


def _slug(s: str) -> str:
    """Sanitize a string for use in IDs (Mermaid-safe, no collisions with separators)."""
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_") or "paper"


class GraphManager:
    ID_SEP = "::"  # unlikely to appear in LLM-generated concept ids

    def __init__(self, persist_directory: str = "./chroma_db"):
        self.persist_directory = persist_directory
        self.client = None
        self.collection = None
        self.embedder = None
        self.graph = nx.Graph()

    def _get_client(self):
        if self.client is None:
            print("[startup] opening ChromaDB client", flush=True)
            self.client = chromadb.PersistentClient(path=self.persist_directory)
        return self.client

    def _get_collection(self):
        if self.collection is None:
            print("[startup] opening ChromaDB collection", flush=True)
            self.collection = self._get_client().get_or_create_collection(
                name="scholar_graph",
                metadata={"hnsw:space": "cosine"},
            )
        return self.collection

    def _load_embedder(self):
        started = perf_counter()
        try:
            print("[startup] loading cached sentence-transformers model", flush=True)
            embedder = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
            print(f"[startup] embedder ready in {perf_counter() - started:.2f}s", flush=True)
            return embedder
        except Exception as exc:
            print(
                "Warning: could not load cached sentence-transformers model "
                f"'all-MiniLM-L6-v2'. Falling back to local hash embeddings. Error: {exc}"
            )
            return _HashEmbedder()

    def _get_embedder(self):
        if self.embedder is None:
            self.embedder = self._load_embedder()
        return self.embedder

    def _get_all_nodes_recursive(self, node: ConceptNode) -> List[ConceptNode]:
        nodes = [node]
        for child in node.children:
            nodes.extend(self._get_all_nodes_recursive(child))
        return nodes

    def _unique_id(self, paper_title: str, node_id: str) -> str:
        return f"{_slug(paper_title)}{self.ID_SEP}{_slug(node_id)}"

    def embed_and_store(self, paper: PaperSchema):
        all_nodes = self._get_all_nodes_recursive(paper.root_concept)
        embedder = self._get_embedder()
        collection = self._get_collection()

        ids, embeddings, metadatas, documents = [], [], [], []

        for node in all_nodes:
            unique_id = self._unique_id(paper.title, node.id)
            text_to_embed = f"{node.label}: {node.summary}"
            encoded = embedder.encode(text_to_embed)
            embedding = encoded.tolist() if hasattr(encoded, "tolist") else list(encoded)
            node.embedding = embedding

            ids.append(unique_id)
            embeddings.append(embedding)
            metadatas.append({
                "label": node.label,
                "original_id": node.id,
                "paper_title": paper.title,
            })
            documents.append(text_to_embed)

            self.graph.add_node(
                unique_id,
                label=node.label,
                summary=node.summary,
                type="concept",
                paper=paper.title,
            )

        if ids:
            collection.upsert(
                ids=ids,
                embeddings=embeddings,
                metadatas=metadatas,
                documents=documents,
            )

    def link_concepts(self, paper: PaperSchema, threshold: float = 0.45) -> nx.Graph:
        collection = self._get_collection()
        self._add_tree_edges(paper.root_concept, paper.title)

        all_nodes = self._get_all_nodes_recursive(paper.root_concept)

        for node in all_nodes:
            if not node.embedding:
                continue

            unique_id = self._unique_id(paper.title, node.id)

            results = collection.query(
                query_embeddings=[node.embedding],
                n_results=10,
                where={"paper_title": {"$ne": paper.title}},
            )

            ids_row = results["ids"][0]
            dists_row = results["distances"][0]
            metas_row = results["metadatas"][0]

            for i, neighbor_id in enumerate(ids_row):
                if neighbor_id == unique_id:
                    continue
                similarity = 1 - dists_row[i]
                if similarity < threshold:
                    continue
                neighbor_paper = metas_row[i].get("paper_title", "")
                if neighbor_paper == paper.title:
                    continue
                self.graph.add_edge(
                    unique_id,
                    neighbor_id,
                    weight=float(similarity),
                    type="cross-paper",
                )

        return self.graph

    def _add_tree_edges(self, node: ConceptNode, paper_title: str):
        for child in node.children:
            u_id = self._unique_id(paper_title, node.id)
            v_id = self._unique_id(paper_title, child.id)
            self.graph.add_edge(u_id, v_id, type="hierarchical")
            self._add_tree_edges(child, paper_title)

    def clear(self):
        """Reset the in-memory graph and ChromaDB collection."""
        try:
            self._get_client().delete_collection("scholar_graph")
        except Exception:
            pass
        self.collection = self._get_client().get_or_create_collection(
            name="scholar_graph",
            metadata={"hnsw:space": "cosine"},
        )
        self.graph = nx.Graph()

    def list_papers(self) -> List[str]:
        return sorted({data.get("paper") for _, data in self.graph.nodes(data=True) if data.get("paper")})

    def get_graph_json(self) -> Dict[str, Any]:
        return nx.node_link_data(self.graph, edges="links")


class _HashEmbedder:
    """Deterministic offline fallback used when the HF model is unavailable."""

    def __init__(self, dimensions: int = 384):
        self.dimensions = dimensions

    def encode(self, text: str) -> List[float]:
        vector = [0.0] * self.dimensions
        for token in re.findall(r"\w+", text.lower()):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[bucket] += sign

        norm = math.sqrt(sum(value * value for value in vector))
        if norm:
            vector = [value / norm for value in vector]
        return vector
