"""
ReAct Agent Module with LangChain v1.0
Contains necessary functions to create and execute the AI agent
"""
import json
import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_openai import OpenAIEmbeddings
import numpy as np
from supabase import create_client

# Load environment variables
load_dotenv()


def create_search_tool():
    """
    Creates a tool to search in the vector database
    doing similarity search completely in Python
    
    Returns:
        function: Configured search function
    """
    # Supabase Configuration
    supabase_url = os.getenv("SUPABASE_URL")
    supabase_key = os.getenv("SUPABASE_SERVICE_KEY")
    client = create_client(supabase_url, supabase_key)
    
    # Embedding model
    embedding_model = OpenAIEmbeddings(model='text-embedding-ada-002')
    
    def calculate_cosine_similarity(vec1, vec2):
        """Calculates cosine similarity between two vectors"""
        vec1 = np.array(vec1)
        vec2 = np.array(vec2)
        return 1 - np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
    
    def search_knowledge_base(query: str) -> str:
        """
        Searches information in the knowledge base
        
        Args:
            query: Search query
            
        Returns:
            str: Formatted found information
        """
        try:
            # 1. Convert query to embedding
            print("🔍 Generating query embedding...")
            query_embedding = embedding_model.embed_query(query)
            
            # 2. Get all documents from the table
            print("📥 Getting documents from Supabase...")
            result = client.table('documents_langchain_sales_assistant').select('*').execute()
            
            if not result.data:
                return "No documents in knowledge base."
            
            print(f"📚 Total documents in DB: {len(result.data)}")
            
            # 3. Calculate similarity for each document
            documents_with_score = []
            for doc in result.data:
                if doc.get('embedding'):
                    # Convert Supabase embedding (can come as string or list)
                    doc_embedding = doc['embedding']
                    if isinstance(doc_embedding, str):
                        doc_embedding = json.loads(doc_embedding)
                    
                    # Convert to float array
                    doc_embedding = [float(x) for x in doc_embedding]
                    
                    score = calculate_cosine_similarity(query_embedding, doc_embedding)
                    documents_with_score.append({
                        'content': doc.get('content', ''),
                        'metadata': doc.get('metadata', {}),
                        'score': score
                    })
            
            # 4. Sort by similarity (lower score = more similar ??? wait cosine similarity is usually higher is better but here code says 1 - dot product.. let's check line 38)
            # Line 38: return 1 - np.dot... so 0 is same, 1 is opposite? No cosine distance?
            # actually if it returns 1 - dot/norm*norm, then 0 means identical (if normalized dot is 1).
            # So smaller score is better similarity distance.
            # 4. Sort by similarity (lower score = more similar)
            documents_with_score.sort(key=lambda x: x['score'])
            
            # 5. Take top 5
            top_docs = documents_with_score[:5]
            
            if not top_docs:
                return "No relevant information found in knowledge base."
            
            # 6. Format results
            result_text = "Information found in knowledge base:\n\n"
            for i, doc in enumerate(top_docs, 1):
                content = doc['content']
                score = doc['score']
                result_text += f"Fragment {i} (similarity: {1-score:.3f}):\n{content}\n\n"
            
            print(f"✅ Documents retrieved: {len(top_docs)}")
            return result_text
            
        except Exception as e:
            print(f"❌ Error searching: {e}")
            import traceback
            traceback.print_exc()
            return f"Error searching: {str(e)}"
    
    return search_knowledge_base


def create_react_agent():
    """
    Creates an agent using LangChain v1.0 with create_agent
    
    Returns:
        Agent: Configured ReAct agent instance
    """
    # Create search tool using @tool decorator
    search_func = create_search_tool()
    
    @tool
    def SearchAIAcademy(query: str) -> str:
        """Useful for searching information about AI-ACADEMY. Use this tool when you need to answer questions about AI-ACADEMY, its programs, teachers, or any related information."""
        return search_func(query)
    
    tools = [SearchAIAcademy]
    
    # Create agent with new LangChain v1.0 API
    agent = create_agent(
        model="gpt-4",
        tools=tools,
        system_prompt="""You are a helpful assistant for AI-ACADEMY. 
        
Your goal is to help users by answering their questions about AI-ACADEMY, its programs, teachers, and all related information.

When you receive a question:
1. Analyze what information you need
2. Use the SearchAIAcademy tool to get relevant information from the knowledge base
3. Formulate a clear and useful answer based on the found information

If you don't find relevant information, politely say so and suggest how you might help in another way."""
    )
    
    return agent
