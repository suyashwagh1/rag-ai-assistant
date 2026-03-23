# rag_engine.py
# This file contains ALL the AI logic.
# app.py imports and calls these functions.
 
import os
import tempfile
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings


def get_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


def load_pdf(file_bytes, filename):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    loader = PyPDFLoader(tmp_path)
    docs = loader.load()

    os.unlink(tmp_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(docs)
    return chunks


def load_url(url):
    loader = WebBaseLoader(url)
    docs = loader.load()

    if not docs:
        raise ValueError("This website blocked scraping or returned no content.")

    docs = [doc for doc in docs if doc.page_content.strip()]

    if not docs:
        raise ValueError("No readable text found on this page.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(docs)

    if not chunks:
        raise ValueError("Could not split content into usable chunks.")

    return chunks
 
 
# ─────────────────────────────────────────────
# 4. ADD TO VECTOR STORE
# Takes chunks + existing vector store (or None),
# and returns an updated FAISS vector store.
# ─────────────────────────────────────────────
def add_to_vector_store(chunks, existing_store, embeddings):
    """
    Args:
        chunks: list of Document objects from load_pdf or load_url
        existing_store: a FAISS vector store (or None if first time)
        embeddings: the HuggingFace embeddings model
 
    Returns:
        updated FAISS vector store
    """
    if existing_store is None:
        # First document — create a brand new FAISS store
        return FAISS.from_documents(chunks, embeddings)
    else:
        # Already have documents — add to the existing store
        existing_store.add_documents(chunks)
        return existing_store
 
 
# ─────────────────────────────────────────────
# 5. SEARCH DOCUMENTS
# Given a question, finds the 3 most relevant
# chunks from the FAISS vector store.
# ─────────────────────────────────────────────
def search_documents(question, vector_store, k=3):
    """
    Args:
        question: the user's question string
        vector_store: the FAISS store to search
        k: how many chunks to return (default 3)
 
    Returns:
        a single string combining the top k chunks
        OR empty string if no store exists
    """
    if vector_store is None:
        return ""
 
    # similarity_search converts the question to a vector
    # then finds the k nearest document chunks
    results = vector_store.similarity_search(question, k=k)
    return "\n\n".join([doc.page_content for doc in results])
 
 
# ─────────────────────────────────────────────
# 6. WEB SEARCH
# Runs a DuckDuckGo search and returns results
# as a plain string. No API key needed.
# ─────────────────────────────────────────────
def web_search(question):
    """
    Args:
        question: the user's question string
 
    Returns:
        string of web search results
        OR error message if search fails
    """
    try:
        search = DuckDuckGoSearchRun()
        return search.run(question), True   # (results, success=True)
    except Exception as e:
        return f"Web search failed: {e}", False  # (error msg, success=False)
 
 
# ─────────────────────────────────────────────
# 7. BUILD MEMORY STRING
# Takes the chat history list and converts
# the last N messages into a formatted string
# so the LLM understands the conversation so far.
# ─────────────────────────────────────────────
def build_memory(messages, last_n=6):
    """
    Args:
        messages: list of dicts like {"role": "user", "content": "..."}
        last_n: how many recent messages to include (default 6 = 3 exchanges)
 
    Returns:
        a formatted string like:
        "User: hello
         Assistant: hi there
         User: what is python?"
    """
    history = ""
    # [:-1] skips the current message, [-last_n:] takes only last N
    for msg in messages[:-1][-last_n:]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history += f"{role}: {msg['content']}\n"
    return history
 
 
# ─────────────────────────────────────────────
# 8. BUILD PROMPT
# Creates the LangChain prompt template.
# The {placeholders} get filled with real values
# at runtime when we call chain.stream(...)
# ─────────────────────────────────────────────
def build_prompt():
    """
    Returns a ChatPromptTemplate with 3 placeholders:
    - {history}  → past conversation
    - {context}  → web search + document results
    - {question} → the user's current question
    """
    return ChatPromptTemplate.from_template("""
You are a smart, friendly real-time AI assistant.
You search the web to give up-to-date, accurate answers.
Everything used to build you is 100% free and open source.
 
--- Conversation History ---
{history}
 
--- Context (Web Search + Documents) ---
{context}
 
Instructions:
- Use the context above to answer the question accurately.
- If the context does not have the answer, use your own knowledge and say so.
- Be clear, concise, and helpful.
- Never make up facts — if unsure, say so.
 
User's Question: {question}
 
Your Answer:
""")
 
 
# ─────────────────────────────────────────────
# 9. GET LLM
# Creates and returns the Groq LLM instance.
# Streaming=True means it yields word by word.
# ─────────────────────────────────────────────
def get_llm(api_key, model_name):
    """
    Args:
        api_key: the Groq API key string
        model_name: e.g. "llama3-8b-8192"
 
    Returns:
        a ChatGroq LLM instance ready to stream
    """
    return ChatGroq(
        groq_api_key=api_key,
        model_name=model_name,
        streaming=True   # Enables word-by-word output
    )
 
 
# ─────────────────────────────────────────────
# 10. STREAM RESPONSE
# This is the main function that puts it all
# together and yields response chunks one by one.
# app.py calls this in a for loop to stream text.
# ─────────────────────────────────────────────
def stream_response(question, history, web_results, doc_results, api_key, model_name):
    """
    Args:
        question: the user's current question
        history: formatted memory string from build_memory()
        web_results: string from web_search()
        doc_results: string from search_documents()
        api_key: Groq API key
        model_name: e.g. "llama3-8b-8192"
 
    Yields:
        string chunks of the response (word by word)
    """
    # Combine web + document results into one context block
    context_parts = [f"Web Search Results:\n{web_results}"]
    if doc_results:
        context_parts.append(f"Document / URL Knowledge:\n{doc_results}")
    context = "\n\n---\n\n".join(context_parts)
 
    # Build the chain: prompt → LLM
    # The | pipe sends prompt output directly into the LLM
    prompt = build_prompt()
    llm = get_llm(api_key, model_name)
    chain = prompt | llm
 
    # Stream the response chunk by chunk
    for chunk in chain.stream({
        "history": history,
        "context": context,
        "question": question
    }):
        yield chunk.content  # Each chunk is a small piece of text