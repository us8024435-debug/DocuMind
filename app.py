"""
DocuMind - Intelligent Document Assistant
Streamlit frontend for the RAG pipeline.
"""

import os
import tempfile
import streamlit as st
from src.rag_pipeline import load_documents, build_vectorstore, get_qa_chain


# ── Page Configuration ──────────────────────────────────────
st.set_page_config(
    page_title="DocuMind - Intelligent Document Assistant",
    page_icon="🧠",
    layout="centered",
)

# ── Title ────────────────────────────────────────────────────
st.title("🧠 DocuMind - Intelligent Document Assistant")
st.markdown("Upload a document and ask questions — powered by **OpenRouter** and **RAG**.")
st.divider()

# ── Session State Initialization ─────────────────────────────
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "documents_loaded" not in st.session_state:
    st.session_state.documents_loaded = False

# ── File Upload Section ──────────────────────────────────────
uploaded_file = st.file_uploader(
    "📄 Upload a document (PDF or TXT)",
    type=["pdf", "txt"],
    help="Supported formats: PDF, TXT",
)

if uploaded_file is not None:
    # Only process if this is a new file or first upload
    if not st.session_state.documents_loaded:
        with st.spinner("⚙️ Processing document..."):
            # Save uploaded file to a temp location
            suffix = os.path.splitext(uploaded_file.name)[1]
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            try:
                # Load and process the document
                docs = load_documents(tmp_path)

                # Build the vector store
                vectorstore = build_vectorstore(docs)

                # Store in session state
                st.session_state.vectorstore = vectorstore
                st.session_state.documents_loaded = True

                st.success(
                    f"✅ **{uploaded_file.name}** processed successfully! "
                    f"({len(docs)} page(s) loaded). Ask your questions below."
                )
            except Exception as e:
                st.error(f"❌ Error processing document: {e}")
            finally:
                # Clean up temp file
                os.unlink(tmp_path)
    else:
        st.success("✅ Document is ready. Ask your questions below.")

# ── Question Input Section ───────────────────────────────────
if st.session_state.documents_loaded:
    st.divider()
    query = st.text_input(
        "🔍 Ask a question about your document",
        placeholder="e.g., What is the main topic of this document?",
    )

    if query:
        with st.spinner("🤔 Thinking..."):
            try:
                # Build QA chain and invoke
                qa_chain = get_qa_chain(st.session_state.vectorstore)
                result = qa_chain.invoke({"query": query})

                # Display the answer
                st.markdown("### 💡 Answer")
                st.markdown(f"**{result['result']}**")

                # Display source chunks in an expander
                source_docs = result.get("source_documents", [])
                if source_docs:
                    with st.expander(f"📚 Source Chunks ({len(source_docs)} retrieved)"):
                        for i, doc in enumerate(source_docs, 1):
                            st.markdown(f"**Chunk {i}:**")
                            st.caption(
                                f"Source: {doc.metadata.get('source', 'N/A')} | "
                                f"Page: {doc.metadata.get('page', 'N/A')}"
                            )
                            st.text(doc.page_content)
                            if i < len(source_docs):
                                st.divider()

            except ValueError as e:
                st.error(f"⚠️ Configuration error: {e}")
            except Exception as e:
                st.error(f"❌ Error generating answer: {e}")

# ── Sidebar Info ─────────────────────────────────────────────
with st.sidebar:
    st.header("ℹ️ About DocuMind")
    st.markdown(
        """
        **DocuMind** uses Retrieval-Augmented Generation
        to answer questions about your documents.

        **Tech Stack:**
        - 🦜 LangChain
        - 🧠 OpenRouter
        - 🗄️ ChromaDB
        - 🤗 HuggingFace Embeddings
        """
    )
    st.divider()
    st.caption("Built with ❤️ using Streamlit")
