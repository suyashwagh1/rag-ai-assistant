# app.py
# This file contains ONLY the Streamlit UI.
# All AI logic lives in rag_engine.py
# This file just: shows things, takes input, calls rag_engine functions
 
import os
import streamlit as st
from dotenv import load_dotenv
import os

load_dotenv()
 
# Import all our AI functions from the separate engine file
from rag_engine import (
    get_embeddings,
    load_pdf,
    load_url,
    add_to_vector_store,
    search_documents,
    web_search,
    build_memory,
    stream_response
)
 
 
# ─────────────────────────────────────────────
# PAGE CONFIG
# Must be the first Streamlit command in the file
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Real-Time AI Assistant",
    page_icon="🤖",
    layout="wide"
)
 
 
# ─────────────────────────────────────────────
# CUSTOM CSS
# Just styling — source badges below each message
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .source-badge {
        display: inline-block;
        background: #1e293b;
        color: #94a3b8;
        font-size: 12px;
        padding: 3px 10px;
        border-radius: 20px;
        margin-right: 6px;
        margin-top: 6px;
    }
</style>
""", unsafe_allow_html=True)
 
 
# ─────────────────────────────────────────────
# SESSION STATE
# Streamlit reruns the whole script on every interaction.
# Session state is how we remember things between reruns.
# ─────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []        # Full chat history
 
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None  # FAISS store for PDFs/URLs
 
if "loaded_sources" not in st.session_state:
    st.session_state.loaded_sources = []  # List of loaded file/URL names
 
 
# ─────────────────────────────────────────────
# API KEY
# Reads from HF Spaces secret automatically.
# If not set, user must paste it in the sidebar.
# ─────────────────────────────────────────────
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
 
 
# ─────────────────────────────────────────────
# CACHE EMBEDDINGS
# @st.cache_resource loads this ONCE and reuses it.
# Without this, it would reload on every message!
# ─────────────────────────────────────────────
@st.cache_resource
def cached_embeddings():
    return get_embeddings()  # calls rag_engine.get_embeddings()
 
 
# ══════════════════════════════════════════════
# SIDEBAR — settings, uploads, sources
# ══════════════════════════════════════════════
with st.sidebar:
    st.title("🤖 AI Assistant")
    st.divider()
 
    # ── API Key ──────────────────────────────
    if not GROQ_API_KEY:
        st.subheader("🔑 Groq API Key")
        api_input = st.text_input(
            "Enter your free key",
            type="password",
            placeholder="gsk_..."
        )
        if api_input:
            GROQ_API_KEY = api_input
        st.markdown("👉 [Get free key → console.groq.com](https://console.groq.com)")
    else:
        st.success("✅ API Key loaded!")
 
    st.divider()
 
    # ── Model Selector ───────────────────────
   
 
    # ── PDF Upload ───────────────────────────
    st.subheader("📄 Upload a PDF")
    uploaded_file = st.file_uploader(
        "PDF",
        type="pdf",
        label_visibility="collapsed"
    )
 
    if uploaded_file and st.button("➕ Load PDF", use_container_width=True):
        with st.spinner("Reading PDF..."):
            try:
                # Call rag_engine to process the PDF
                chunks = load_pdf(uploaded_file.read(), uploaded_file.name)
 
                # Add chunks to FAISS vector store
                st.session_state.vector_store = add_to_vector_store(
                    chunks,
                    st.session_state.vector_store,
                    cached_embeddings()
                )
 
                # Track source name for display
                label = f"📄 {uploaded_file.name}"
                if label not in st.session_state.loaded_sources:
                    st.session_state.loaded_sources.append(label)
 
                st.success(f"✅ Loaded: {uploaded_file.name}")
 
            except Exception as e:
                st.error(f"❌ Error loading PDF: {e}")
 
    st.divider()
 
    # ── URL Loader ───────────────────────────
    st.subheader("🌐 Load from URL")
    url_input = st.text_input(
        "URL",
        placeholder="https://example.com",
        label_visibility="collapsed"
    )
 
    if st.button("➕ Load URL", use_container_width=True):
        if url_input:
            with st.spinner("Reading page..."):
                try:
                    # Call rag_engine to fetch and process the URL
                    chunks = load_url(url_input)
 
                    # Add chunks to FAISS vector store
                    st.session_state.vector_store = add_to_vector_store(
                        chunks,
                        st.session_state.vector_store,
                        cached_embeddings()
                    )
 
                    label = f"🔗 {url_input[:35]}..."
                    if label not in st.session_state.loaded_sources:
                        st.session_state.loaded_sources.append(label)
 
                    st.success("✅ URL loaded!")
 
                except Exception as e:
                    st.error(f"❌ Error loading URL: {e}")
        else:
            st.warning("Please enter a URL first.")
 
    st.divider()
 
    # ── Active Sources List ───────────────────
    if st.session_state.loaded_sources:
        st.subheader("✅ Active Sources")
        for src in st.session_state.loaded_sources:
            st.markdown(f"- {src}")
        st.divider()
 
    # ── Clear Chat ───────────────────────────
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
 
 
# ══════════════════════════════════════════════
# MAIN CHAT AREA
# ══════════════════════════════════════════════
st.title("🤖 Real-Time AI Assistant")
st.caption("100% Free · **Groq (Llama 3)** · **LangChain** · **RAG** · **DuckDuckGo**")
 
# Block the app if no API key is set
if not GROQ_API_KEY:
    st.warning("⚠️ Please enter your free Groq API key in the sidebar to start!")
    st.info("👉 Get one free at: https://console.groq.com — takes 30 seconds")
    st.stop()  # Stops the script here — nothing below runs without a key
 
 
# ── Display Past Messages ────────────────────
# Loop through history and render each message bubble
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):  # "user" or "assistant"
        st.markdown(msg["content"])
 
        # Show source badges below assistant messages
        if msg.get("sources"):
            badges = "".join([
                f'<span class="source-badge">{s}</span>'
                for s in msg["sources"]
            ])
            st.markdown(f"<div style='margin-top:8px'>{badges}</div>", unsafe_allow_html=True)
 
 
# ── Chat Input ───────────────────────────────
# st.chat_input stays pinned at the bottom of the page
if user_input := st.chat_input("Ask me anything..."):
 
    # Save and show user message immediately
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)
 
    # Show assistant response
    with st.chat_message("assistant"):
        sources_used = []
 
        # ── Step 1: Web Search ────────────────
        # Calls rag_engine.web_search()
        results, success = web_search(user_input)
        if success:
            web_results = results
            sources_used.append("🌐 Web Search")
        else:
            web_results = ""
 
        # ── Step 2: Search Documents ──────────
        # Calls rag_engine.search_documents()
        doc_results = search_documents(user_input, st.session_state.vector_store)
        if doc_results:
            sources_used.append("📄 Your Documents")
 
        # ── Step 3: Build Memory ──────────────
        # Calls rag_engine.build_memory()
        history = build_memory(st.session_state.messages)
 
        # ── Step 4: Stream the Response ───────
        # Calls rag_engine.stream_response() which yields chunks
        response_box = st.empty()   # Placeholder we update word by word
        full_response = ""
 
        try:
            for chunk in stream_response(
                question=user_input,
                history=history,
                web_results=web_results,
                doc_results=doc_results,
                api_key=GROQ_API_KEY,
                model_name="llama-3.1-8b-instant"  
            ):
                full_response += chunk
                response_box.markdown(full_response + "▌")  # ▌ = blinking cursor
 
        except Exception as e:
            full_response = f"❌ Something went wrong: {e}"
 
        # Final render without cursor
        response_box.markdown(full_response)
 
        # Show source badges
        if sources_used:
            badges = "".join([
                f'<span class="source-badge">{s}</span>'
                for s in sources_used
            ])
            st.markdown(f"<div style='margin-top:8px'>{badges}</div>", unsafe_allow_html=True)
 
    # ── Step 5: Save to History ───────────────
    st.session_state.messages.append({
        "role": "assistant",
        "content": full_response,
        "sources": sources_used
    })