"""
DocuMind RAG Pipeline
Handles document loading, vector store creation, and QA chain setup.
"""

import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI


# Load environment variables from .env file
load_dotenv(override=True)


def load_documents(file_path: str):
    """
    Load documents from a file path.
    Supports PDF (.pdf) and plain text (.txt) files.

    Args:
        file_path: Absolute path to the document file.

    Returns:
        List of Document objects with page content and metadata.

    Raises:
        ValueError: If the file type is not supported.
    """
    if file_path.endswith(".pdf"):
        loader = PyPDFLoader(file_path)
    elif file_path.endswith(".txt"):
        loader = TextLoader(file_path, encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {file_path}")

    documents = loader.load()
    return documents


def build_vectorstore(docs):
    """
    Split documents into chunks, generate embeddings, and store in ChromaDB.

    Args:
        docs: List of Document objects from load_documents().

    Returns:
        Chroma vectorstore instance with embedded document chunks.
    """
    # Split documents into smaller chunks for better retrieval
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=len,
    )
    chunks = text_splitter.split_documents(docs)

    # Initialize HuggingFace embedding model
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Create in-memory ChromaDB vectorstore
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
    )

    return vectorstore


from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel

def get_qa_chain(vectorstore):
    """
    Build an LCEL QA chain using Groq LLaMA3 and the vectorstore retriever.

    Args:
        vectorstore: Chroma vectorstore instance from build_vectorstore().

    Returns:
        LCEL chain that accepts a dict with 'query' and returns answers and source documents.

    Raises:
        ValueError: If GROQ_API_KEY is not set in environment.
    """
    # Validate API key
    openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
    if not openrouter_api_key:
        raise ValueError(
            "OPENROUTER_API_KEY not found. Please set it in your .env file."
        )

    # Initialize OpenRouter using OpenAI compatibility
    llm = ChatOpenAI(
        model="google/gemini-2.0-flash-001",
        openai_api_key=openrouter_api_key,
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=0.3,
    )

    # Configure retriever to fetch top 3 most relevant chunks
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 3}
    )

    # Define prompt template
    system_prompt = (
        "Use the following pieces of retrieved context to answer the question. "
        "If you don't know the answer, say that you don't know. "
        "Context:\n\n{context}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{query}"),
    ])

    # Format documents to string
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # The chain that processes the context and query through LLM
    rag_chain_from_docs = (
        RunnablePassthrough.assign(context=(lambda x: format_docs(x["source_documents"])))
        | prompt
        | llm
        | StrOutputParser()
    )

    # The full chain that first retrieves docs, then runs the LLM chain
    retrieve_docs = (lambda x: x["query"]) | retriever

    qa_chain = RunnableParallel(
        {"source_documents": retrieve_docs, "query": lambda x: x["query"]}
    ).assign(result=rag_chain_from_docs)

    return qa_chain

