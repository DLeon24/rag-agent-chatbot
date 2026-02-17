import os

from dotenv import load_dotenv
from langchain_classic.chains import RetrievalQA
from langchain_community.vectorstores import SupabaseVectorStore
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from supabase import create_client

# Load environment variables
load_dotenv()

def create_basic_agent():
    """
    Creates a basic agent that queries the vector database.
    """
    # Supabase configuration
    supabase_url = os.getenv("SUPABASE_URL")
    supabase_key = os.getenv("SUPABASE_SERVICE_KEY")
    client = create_client(supabase_url, supabase_key)

    # Embedding model (same as used for loading)
    embedding_model = OpenAIEmbeddings(model='text-embedding-ada-002')

    # Connect to existing vectorstore
    vectorstore = SupabaseVectorStore(
        client=client,
        embedding=embedding_model,
        table_name="documents_langchain_sales_assistant",
        query_name="match_documents_langchain_sales_assistant"
    )

    # Create retriever
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5}  # Retrieve the 5 most relevant documents
    )

    # Language model
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.7
    )

    # Custom prompt / System instruction
    prompt_template = """You are an expert sales assistant on AI-ACADEMY. Use the following information to answer the user's question clearly and accurately.
    Context:
    {context}

    Question: {question}

    Detailed answer:"""

    PROMPT = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )

    # Create RetrievalQA chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT}
    )

    return qa_chain

if __name__ == '__main__':
    create_basic_agent()