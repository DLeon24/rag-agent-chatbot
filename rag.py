import os

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import SupabaseVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from supabase import create_client

# Load environment variables
load_dotenv()


def run_rag_pipeline():
    """
    Load PDF, split into chunks, embed and store in Supabase.
    Returns the number of chunks indexed.
    """
    # Step 1: Document Loader
    path = "knowledge-base/AIPerupe_Academy.pdf"
    loader = PyPDFLoader(path)
    documents = loader.load()

    # Step 2: Chunking
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=200,
    )
    chunks = text_splitter.split_documents(documents=documents)

    # Step 3: Embeddings
    embedding_model = OpenAIEmbeddings(model="text-embedding-ada-002")

    # Step 4: VectorStore - Store embeddings in Supabase
    supabase_url = os.getenv("SUPABASE_URL")
    supabase_key = os.getenv("SUPABASE_SERVICE_KEY")
    if not supabase_url or not supabase_key:
        raise ValueError("SUPABASE_URL and SUPABASE_SERVICE_KEY must be set")

    client = create_client(supabase_url, supabase_key)
    SupabaseVectorStore.from_documents(
        documents=chunks,
        embedding=embedding_model,
        client=client,
        table_name="documents_langchain_sales_assistant",
        query_name="match_documents_langchain_sales_assistant",
    )
    return len(chunks)


if __name__ == "__main__":
    run_rag_pipeline()
