# app.py
from flask import Flask, request, jsonify
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer
import numpy as np
import os
from graph_rag_module import graph_rag_answer

NEO4J_URI = os.getenv("NEO4J_URI", "neo4j://127.0.0.1:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "#Atheeth0512")

MODEL_NAME = "all-MiniLM-L6-v2"
TOP_K = 5

app = Flask(__name__)
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
embed_model = SentenceTransformer(MODEL_NAME)

def cosine_sim(a: np.ndarray, b: np.ndarray):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

def fetch_all_embeddings():
    with driver.session() as session:
        res = session.run("""
            MATCH (t:TextChunk)
            WHERE t.embedding IS NOT NULL
            RETURN id(t) AS id, t.text AS text, t.embedding AS embedding, t.embedding_model AS model
        """)
        rows = []
        for r in res:
            rows.append({
                "id": r["id"],
                "text": r["text"],
                "embedding": np.array(r["embedding"], dtype=float)
            })
    return rows

# cache embeddings in memory for speed (re-run script to refresh)
EMBED_CACHE = fetch_all_embeddings()
print(f"Loaded {len(EMBED_CACHE)} embeddings into memory.")

@app.route("/query", methods=["POST"])
def query():
    payload = request.json
    q_text = payload.get("query", "")
    k = payload.get("k", TOP_K)
    if not q_text:
        return jsonify({"error":"empty query"}), 400

    q_emb = embed_model.encode([q_text], convert_to_numpy=True)[0]
    sims = []
    for item in EMBED_CACHE:
        s = cosine_sim(q_emb, item["embedding"])
        sims.append({"id": item["id"], "text": item["text"], "score": s})

    sims_sorted = sorted(sims, key=lambda x: x["score"], reverse=True)[:k]

    result = graph_rag_answer(q_text, sims_sorted)

    # Return the final answer and provenance
    return jsonify(result)
    

if __name__ == "__main__":
    app.run(port=5000, debug=True)
