# src/add_embeddings.py
import os
from datetime import datetime
from typing import List, Dict, Any

from neo4j import GraphDatabase, Driver
from sentence_transformers import SentenceTransformer
import numpy as np

# --- CONFIGURATION ---
NEO4J_URI = os.getenv("NEO4J_URI", "neo4j://127.0.0.1:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "#Atheeth0512")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# Label to embed: change to "SpokenSegment" if that's what you actually used.
TARGET_LABEL = os.getenv("TARGET_LABEL", "TextChunk")

# If True, overwrite existing embeddings. Otherwise skip nodes with embeddings.
FORCE_OVERWRITE = True

# Batch size for calling the embedding model
BATCH_SIZE = 128


class EmbeddingUpdater:
    def __init__(self, uri: str, user: str, password: str, model_name: str):
        try:
            self.driver: Driver = GraphDatabase.driver(uri, auth=(user, password))
            print("Connected to Neo4j")
        except Exception as e:
            raise RuntimeError(f"Failed to connect to Neo4j: {e}")

        print(" Loading embedding model...", model_name)
        self.model = SentenceTransformer(model_name)
        print("Embedding model loaded.")

        self.model_name = model_name

    def close(self):
        if getattr(self, "driver", None):
            self.driver.close()
            print(" Closed Neo4j connection")

    def _get_nodes_to_embed(self) -> List[Dict[str, Any]]:
        """
        Returns list of {id: internal_id, text: text} for nodes that need embeddings.
        Uses internal id(...) to be robust.
        """
        with self.driver.session() as session:
            if FORCE_OVERWRITE:
                query = f"""
                MATCH (n:{TARGET_LABEL})
                WHERE n.text IS NOT NULL AND n.text <> ''
                RETURN id(n) AS node_id, n.text AS text
                """
            else:
                # Only nodes where embedding is missing or null
                query = f"""
                MATCH (n:{TARGET_LABEL})
                WHERE n.text IS NOT NULL AND n.text <> '' AND n.embedding IS NULL
                RETURN id(n) AS node_id, n.text AS text
                """
            res = session.run(query)
            rows = [{"id": record["node_id"], "text": record["text"]} for record in res]
        return rows

    def _write_embeddings_batch(self, rows: List[Dict[str, Any]], embeddings: List[List[float]]):
        """
        Writes embeddings using UNWIND in a single query for efficiency.
        Each element in rows must correspond to an embedding in embeddings by index.
        """
        # Build list of maps for UNWIND
        maps = []
        for row, emb in zip(rows, embeddings):
            maps.append({"id": row["id"], "emb": list(map(float, emb))})

        with self.driver.session() as session:
            query = """
            UNWIND $rows AS r
            MATCH (n)
            WHERE id(n) = r.id
            SET n.embedding = r.emb,
                n.embedding_model = $model,
                n.embedding_created_at = $created_at
            """
            session.run(query, rows=maps, model=self.model_name, created_at=datetime.utcnow().isoformat())

    def update_embeddings(self):
        nodes = self._get_nodes_to_embed()
        if not nodes:
            print("No nodes found that require embeddings.")
            return

        print(f"Found {len(nodes)} nodes to embed (label={TARGET_LABEL}).")

        texts = [n["text"] for n in nodes]

        # Encode in batches (memory-friendly)
        for i in range(0, len(texts), BATCH_SIZE):
            batch_texts = texts[i : i + BATCH_SIZE]
            batch_rows = nodes[i : i + BATCH_SIZE]
            print(f" Generating embeddings for batch {i // BATCH_SIZE + 1} ({len(batch_texts)} items)...")
            batch_embeddings = self.model.encode(batch_texts, show_progress_bar=True, convert_to_numpy=True)

            # ensure shape is (N, D)
            if isinstance(batch_embeddings, np.ndarray):
                batch_embeddings = batch_embeddings.tolist()

            print(" Writing batch embeddings to Neo4j...")
            self._write_embeddings_batch(batch_rows, batch_embeddings)

        print(f" Successfully added embeddings for {len(nodes)} nodes.")


def main():
    updater = EmbeddingUpdater(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, EMBEDDING_MODEL)
    try:
        updater.update_embeddings()
    finally:
        updater.close()


if __name__ == "__main__":
    main()
