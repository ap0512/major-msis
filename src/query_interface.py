# src/query_interface.py

import ollama
from neo4j import GraphDatabase, Driver
from sentence_transformers import SentenceTransformer

# --- CONFIGURATION ---
NEO4J_URI = "neo4j://127.0.0.1:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "#Atheeth0512" # UPDATE THIS
EMBEDDING_MODEL = 'all-MiniLM-L6-v2' 
GENERATOR_MODEL = 'llama3'
VECTOR_INDEX_NAME = 'text-chunk-embeddings'
# ---------------------

class QueryEngine:
    def __init__(self, neo4j_driver, embedding_model, generator_model):
        self.driver: Driver = neo4j_driver
        self.embedding_model = embedding_model
        self.generator_model = generator_model
        self.ollama_client = ollama.Client()

    def _get_query_embedding(self, query: str) -> list[float]:
        """Generates an embedding for the user's query."""
        return self.embedding_model.encode(query).tolist()

    def _vector_search(self, query_embedding: list[float], k: int = 3) -> list[str]:
        """Finds the top k most similar text chunks using vector search."""
        print("Searching for relevant text chunks...")
        with self.driver.session() as session:
            query = f"""
            CALL db.index.vector.queryNodes($index_name, $k, $embedding)
            YIELD node
            RETURN node.text AS text
            """
            result = session.run(query, 
                                 index_name=VECTOR_INDEX_NAME, 
                                 k=k, 
                                 embedding=query_embedding)
            return [record["text"] for record in result]

    def _graph_expansion(self, text_chunks: list[str]) -> str:
        """Finds entities mentioned in the retrieved text chunks for richer context."""
        print("Expanding context with graph connections...")
        with self.driver.session() as session:
            # We must pass the list of text_chunks to the query
            query = """
            UNWIND $chunks AS chunkText
            MATCH (c:TextChunk {text: chunkText})-[:MENTIONS]->(e)
            RETURN c.text AS chunk, labels(e)[0] AS entityType, e.name AS entityName
            """
            result = session.run(query, chunks=text_chunks)
            
            # Organize the results into a readable string
            context_map = {}
            for record in result:
                chunk = record["chunk"]
                if chunk not in context_map:
                    context_map[chunk] = []
                entity = f"{record['entityName']} ({record['entityType']})"
                if entity not in context_map[chunk]:
                    context_map[chunk].append(entity)

            if not context_map:
                return "No entities found for these chunks."

            expanded_context = "CONTEXTUAL INFORMATION:\n"
            for chunk, entities in context_map.items():
                expanded_context += f"\n* The following chunk of text:\n  '{chunk}'\n"
                expanded_context += f"  ...mentions these entities: {', '.join(entities)}\n"
            
            return expanded_context

    def _generate_answer(self, user_question: str, context: str) -> str:
        """Generates an answer using the LLM based on the retrieved context."""
        print("Generating answer...")
        system_prompt = f"""You are a helpful Q&A assistant for an earnings call.
        You will be given a user's question and a block of context.
        Your task is to answer the user's question based *only* on the provided context.
        Do not make up information. If the context does not contain the answer, say "I'm sorry, I don't have enough information from the call to answer that question."

        CONTEXT:
        {context}
        """
        
        response = self.ollama_client.chat(
            model=self.generator_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_question}
            ]
        )
        return response['message']['content']

    def run_query(self, user_question: str):
        """Orchestrates the entire RAG pipeline."""
        # 1. Get query embedding
        query_embedding = self._get_query_embedding(user_question)
        
        # 2. Retrieve: Get relevant text chunks
        retrieved_chunks = self._vector_search(query_embedding)
        if not retrieved_chunks:
            print("No relevant text chunks found.")
            return

        # 3. Augment: Get connected entities
        expanded_context = self._graph_expansion(retrieved_chunks)
        
        # 4. Generate: Create an answer
        final_answer = self._generate_answer(user_question, expanded_context)
        
        print("\n" + "="*50)
        print("Final Answer:\n")
        print(final_answer)
        print("="*50 + "\n")

    def start_chat(self):
        """Starts an interactive chat loop."""
        print(" Multimodal GraphRAG Query Interface ✨")
        print(" (Type 'exit' to quit)")
        while True:
            try:
                question = input("Ask a question about the earnings call: ")
                if question.lower() == 'exit':
                    print("Goodbye!")
                    break
                if not question:
                    continue
                
                self.run_query(question)
                
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                print(f"An error occurred: {e}")

def main():
    try:
        # Initialize resources
        neo4j_driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        embedding_model = SentenceTransformer(EMBEDDING_MODEL)
        
        # Check Neo4j connection
        neo4j_driver.verify_connectivity()
        print("Neo4j connection successful.")
        
        # Check Ollama is running
        ollama.Client().list()
        print("Ollama connection successful.")

        # Start the engine
        engine = QueryEngine(
            neo4j_driver=neo4j_driver,
            embedding_model=embedding_model,
            generator_model=GENERATOR_MODEL
        )
        engine.start_chat()

    except Exception as e:
        print(f"Failed to initialize the query engine: {e}")
        print("Please ensure Neo4j and Ollama are running and configuration is correct.")
    finally:
        if 'neo4j_driver' in locals() and neo4j_driver:
            neo4j_driver.close()
            print("\nNeo4j connection closed.")

if __name__ == "__main__":
    main()