import os
import json
from pathlib import Path
import ollama
from pydantic import BaseModel, Field
from typing import List, Union

from neo4j import GraphDatabase, Driver

# --- Pydantic Models 
class Speaker(BaseModel):
    name: str = Field(description="The name of the person speaking.")
    title: str = Field(description="The title of the speaker, e.g., 'CEO'.")

class Organization(BaseModel):
    name: str = Field(description="The name of the company or organization.")

class Product(BaseModel):
    name: str = Field(description="The name of a product, technology, or service.")

class KeyConcept(BaseModel):
    name: str = Field(description="An important theme, strategy, or topic discussed.")
    
class FinancialMetric(BaseModel):
    name: str = Field(description="A specific financial term or data point mentioned.")

Node = Union[Speaker, Organization, Product, KeyConcept, FinancialMetric]

class Relationship(BaseModel):
    source: str = Field(description="Name of the source node.")
    target: str = Field(description="Name of the target node.")
    type: str = Field(description="The type of the relationship between source and target.")

class KnowledgeGraph(BaseModel):
    nodes: List[Node] = Field(description="List of all entities (nodes) extracted from the text.")
    relationships: List[Relationship] = Field(description="List of all relationships between the entities.")


# --- Ollama Knowledge Extractor ---
class OllamaKnowledgeGraphExtractor:
    def __init__(self, model_name="llama3"):
        self.model_name = model_name
        try:
            self.client = ollama.Client()
            print(f"Initialized Ollama client with model '{self.model_name}'")
        except Exception as e:
            # Keep the exception but allow the program to continue so you see the message
            print(f"Failed to initialize Ollama client: {e}")
            self.client = None

    def _generate_prompt(self, text: str):
        return f"""
        You are a top-tier algorithm for extracting information in JSON format.
        Extract all entities and relationships from the following text based on the provided schema.
        Respond with a JSON object that strictly follows this Pydantic schema:
        {KnowledgeGraph.model_json_schema()}

        Here is an example of the expected output format:
        {{
          "nodes": [
            {{
              "name": "Jensen Huang",
              "title": "CEO"
            }},
            {{
              "name": "NVIDIA"
            }}
          ],
          "relationships": [
            {{
              "source": "Jensen Huang",
              "target": "NVIDIA",
              "type": "IS_EXECUTIVE_OF"
            }}
          ]
        }}

        Here is the text to analyze:
        ---
        {text}
        ---
        """

    def extract(self, text: str) -> KnowledgeGraph:
        print(" Extracting knowledge from text chunk using Ollama...")
        if not getattr(self, "client", None):
            print(" Ollama client is not initialized. Returning empty graph.")
            return KnowledgeGraph(nodes=[], relationships=[])

        try:
            prompt = self._generate_prompt(text)
            response = self.client.chat(
                model=self.model_name,
                messages=[{'role': 'user', 'content': prompt}],
                format='json'
            )
            # Ollama returns a dict like {'message': {'content': '...'}}
            json_response = json.loads(response['message']['content'])
            graph = KnowledgeGraph.model_validate(json_response)
            print(f"Extracted {len(graph.nodes)} nodes and {len(graph.relationships)} relationships.")
            return graph
        except Exception as e:
            print(f"Error during Ollama extraction: {e}")
            return KnowledgeGraph(nodes=[], relationships=[])


# --- Neo4j Database Interaction (UPDATED) ---
class Neo4jDatabase:
    def __init__(self, uri, user, password):
        try:
            self.driver: Driver = GraphDatabase.driver(uri, auth=(user, password))
            print(" Connected to Neo4j")
        except Exception as e:
            print(f"Could not connect to Neo4j: {e}")
            self.driver = None

    def close(self):
        if getattr(self, "driver", None):
            self.driver.close()
            print(" Closed Neo4j connection")

    def import_graph(self, text_chunk: str, graph: KnowledgeGraph):
        """
        Imports the extracted graph, AND the text chunk itself, linking them together.
        """
        if not getattr(self, "driver", None):
            print("Neo4j driver not initialized. Skipping import.")
            return

        print("💾 Importing graph into Neo4j...")
        with self.driver.session() as session:
            # 1. Create the TextChunk node (use a truncated id if text is too long)
            session.run("MERGE (c:TextChunk {text: $text})", text=text_chunk)

            # 2. Create all extracted entity nodes
            for node in graph.nodes:
                node_label = node.__class__.__name__
                node_properties = node.model_dump()
                query = f"MERGE (n:{node_label} {{name: $name}}) SET n += $props"
                session.run(query, name=node.name, props=node_properties)

            # 3. Create relationships BETWEEN extracted entities
            for rel in graph.relationships:
                # Add label checks if you want to be more specific (optional)
                query = f"""
                MATCH (a {{name: $source_name}}), (b {{name: $target_name}})
                MERGE (a)-[r:{rel.type}]->(b)
                """
                session.run(query, source_name=rel.source, target_name=rel.target)

            # 4. Create relationships FROM the TextChunk TO the entities it mentions
            for node in graph.nodes:
                node_label = node.__class__.__name__
                query = f"""
                MATCH (c:TextChunk {{text: $text}})
                MATCH (e:{node_label} {{name: $name}})
                MERGE (c)-[r:MENTIONS]->(e)
                """
                session.run(query, text=text_chunk, name=node.name)

        print("Graph import complete.")
    
def chunker(text, max_chars=3000):
    """Split long text into manageable chunks."""
    chunks = []
    current_chunk = []
    current_len = 0

    for paragraph in text.split("\n"):
        if current_len + len(paragraph) > max_chars:
            chunks.append(" ".join(current_chunk))
            current_chunk = [paragraph]
            current_len = len(paragraph)
        else:
            current_chunk.append(paragraph)
            current_len += len(paragraph)
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks


def main():
    # --- CONFIGURATION ---
    PROCESSED_JSON_FILENAME = "nvidia_audio_processed.json" # UPDATE THIS
    NEO4J_URI = "neo4j://127.0.0.1:7687"
    NEO4J_USER = "neo4j"
    NEO4J_PASSWORD = "#Atheeth0512" # UPDATE THIS
    # ---------------------

    base_path = Path(__file__).resolve().parent.parent
    processed_file_path = base_path / "data" / "processed" / PROCESSED_JSON_FILENAME

    print(f"Loading processed file: {processed_file_path}")
    with open(processed_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    pdf_text = data.get("pdf_text", "")
    segments = data['whisper_transcription']['segments']

    CHUNK_SIZE = 35
    text_chunks = []
    current_chunk = ""
    for i, segment in enumerate(segments):
        current_chunk += segment['text'] + " "
        if (i + 1) % CHUNK_SIZE == 0 or (i + 1) == len(segments):
            text_chunks.append(current_chunk.strip())
            current_chunk = ""

    if pdf_text:
        pdf_chunks = chunker(pdf_text, max_chars=3000)
        print(f"PDF split into {len(pdf_chunks)} chunks.")
        text_chunks.extend(pdf_chunks)

    print(f"Divided transcript into {len(text_chunks)} chunks.")

    extractor = OllamaKnowledgeGraphExtractor()
    db = Neo4jDatabase(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)

    # Process chunks and import (still processing 10 for testing)
    for i, chunk in enumerate(text_chunks[:10]):
        print(f"\n--- Processing Chunk {i+1}/{min(10, len(text_chunks))} ---")
        if not chunk:
            print("Skipping empty chunk.")
            continue

        extracted_graph = extractor.extract(chunk)
        if extracted_graph.nodes:
            db.import_graph(chunk, extracted_graph)
        else:
            print("No nodes extracted for this chunk; skipping DB import.")

    db.close()
    print("\n✨ All chunks processed. Knowledge graph construction is complete.")


if __name__ == "__main__":
    main()
