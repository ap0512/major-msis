
import ollama
from neo4j import GraphDatabase
from typing import List, Dict
import textwrap

# Reuse your driver and LLM client
NEO4J_URI = "neo4j://127.0.0.1:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "#Atheeth0512"
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
ollama_client = ollama.Client()

# Config
MAX_CHUNK_CHARS = 1000       # truncate chunk text to this many chars to control prompt size
MAX_ENTITIES_PER_CHUNK = 10  # how many mentions to include per chunk
MAX_GRAPH_FACTS = 50         # safety limit
LLM_MODEL = "llama3"
TOP_K = 5

def fetch_entities_for_chunks(chunk_ids: List[int]) -> Dict[int, List[Dict]]:
    """
    Returns mapping: chunk_id -> list of entity dicts {id, labels, props}
    """
    cypher = """
    UNWIND $chunk_ids AS cid
    MATCH (c:TextChunk) WHERE id(c) = cid
    OPTIONAL MATCH (c)-[:MENTIONS]->(e)
    RETURN cid, collect(DISTINCT {id: id(e), labels: labels(e), props: properties(e)}) AS entities
    """
    out = {}
    with driver.session() as session:
        res = session.run(cypher, chunk_ids=chunk_ids)
        for rec in res:
            cid = rec["cid"]
            ents = rec["entities"] or []
            # optionally trim to top N entities
            out[cid] = ents[:MAX_ENTITIES_PER_CHUNK]
    return out

def fetch_entity_relationships(entity_ids: List[int]) -> List[Dict]:
    """
    Returns list of relationships among given entity ids: {a_id, rel_type, b_id}
    """
    if not entity_ids: 
        return []
    cypher = """
    WITH $entity_ids AS eids
    MATCH (a) WHERE id(a) IN eids
    MATCH (a)-[r]->(b) WHERE id(b) IN eids
    RETURN id(a) AS a_id, type(r) AS rel_type, id(b) AS b_id
    """
    with driver.session() as session:
        res = session.run(cypher, entity_ids=entity_ids)
        return [ {"a_id": r["a_id"], "rel_type": r["rel_type"], "b_id": r["b_id"]} for r in res ]

def build_graph_facts(chunk_to_entities: Dict[int, List[Dict]], relationships: List[Dict]) -> List[str]:
    """
    Build short bullet facts from entities and relationships.
    Example fact: "Speaker Jensen Huang (CEO) is EXECUTIVE_OF NVIDIA (Organization)."
    """
    facts = []
    # Entities facts per chunk
    for cid, ents in chunk_to_entities.items():
        for e in ents:
            labels = e.get("labels", [])
            props = e.get("props", {})
            name = props.get("name") or props.get("title") or props.get("label") or "<unknown>"
            label_str = ",".join(labels) if labels else "Entity"
            facts.append(f"Chunk {cid} mentions {label_str} — {name}.")
            if len(facts) >= MAX_GRAPH_FACTS:
                return facts

    # Relationship facts
    for rel in relationships:
        a_id = rel["a_id"]; b_id = rel["b_id"]; rtype = rel["rel_type"]
        facts.append(f"Entity {a_id} -[{rtype}]-> Entity {b_id}.")
        if len(facts) >= MAX_GRAPH_FACTS:
            break

    return facts

def assemble_prompt(question: str, top_chunks: List[Dict], graph_facts: List[str]) -> str:
    """
    top_chunks: list of {"id": id, "text": text, "score": s}
    graph_facts: short bullet strings
    """
    # header/instructions
    instr = (
        "You are a concise assistant. Use ONLY the provided information (CHUNKS and GRAPH FACTS) to answer the question. "
        "Do NOT invent facts. Provide a short (1-3 sentence) answer and then a SOURCES line listing chunk ids and entity ids used.\n\n"
    )

    # Graph facts (bullets)
    facts_section = "GRAPH FACTS:\n"
    for f in graph_facts:
        facts_section += f"- {f}\n"
    if not graph_facts:
        facts_section += "- (no structured facts available)\n"

    # Chunks (truncate each chunk text to MAX_CHUNK_CHARS)
    chunks_section = "\nCHUNKS:\n"
    for c in top_chunks:
        txt = c["text"][:MAX_CHUNK_CHARS].strip()
        chunks_section += f"CHUNK_ID: {c['id']}\n{txt}\n---\n"

    # wrap up
    prompt = instr + facts_section + "\n" + chunks_section + f"\nQUESTION: {question}\n\nAnswer without mentioning the source CHUNKS or ENTITIES (1-3 sentences). Then print SOURCES: <comma-separated chunk ids and entity ids>."
    return prompt

def graph_rag_answer(question: str, top_chunks: List[Dict]) -> Dict:
    """
    Full pipeline: traverse graph for top_chunks, assemble prompt, call LLM, return answer + provenance.
    top_chunks is list of dicts returned by your retriever e.g. {"id": 24, "text": "...", "score":0.9}
    """
    chunk_ids = [c["id"] for c in top_chunks]
    # 1) get entities mentioned by these chunks
    chunk_to_entities = fetch_entities_for_chunks(chunk_ids)

    # 2) gather unique entity ids for optional relationship fetch
    entity_ids = []
    for ents in chunk_to_entities.values():
        for e in ents:
            if e and "id" in e:
                entity_ids.append(e["id"])
    entity_ids = list(set(entity_ids))

    # 3) optional: fetch relationships among these entities
    relationships = fetch_entity_relationships(entity_ids)

    # 4) build short graph facts
    graph_facts = build_graph_facts(chunk_to_entities, relationships)

    # 5) assemble prompt
    prompt = assemble_prompt(question, top_chunks, graph_facts)

     # 6) call Ollama and extract plain text answer
    try:
        response = ollama_client.chat(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}]
        )

        # #  get only the actual text output from the model
        # content = ""
        # if hasattr(response, "message") and hasattr(response.message, "content"):
        #     content = response.message.content
        # elif isinstance(response, dict):
        #     content = response.get("message", {}).get("content", "")
        # else:
        #     content = str(response)

        content = ""
        if isinstance(response, dict):
            msg = response.get("message")
            if isinstance(msg, dict):
                content = msg.get("content", "")
            else:
                # fallback if message is string or different shape
                content = str(msg)
        else:
            content = str(response)


    except Exception as e:
        return {
            "error": f"LLM call failed: {e}",
            "graph_facts": graph_facts,
            "chunks": [{"id": c["id"], "score": c["score"]} for c in top_chunks]
        }

    #  Parse the text into answer and sources cleanly
    answer = content.strip()
    sources = None
    if "SOURCES:" in content:
        parts = content.rsplit("SOURCES:", 1)
        answer = parts[0].strip()
        sources = parts[1].strip()

    #  Return the final structured output
    return {
        "answer": answer,           # clean text answer only
        "sources": sources,         # list of chunk/entity IDs
        "graph_facts": graph_facts, # supporting facts used
        "chunks": [{"id": c["id"], "score": c["score"]} for c in top_chunks]
    }
