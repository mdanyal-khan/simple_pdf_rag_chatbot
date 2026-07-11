try:
    # Streamlit Community Cloud runs an old system sqlite3 that Chroma
    # can't use. This swaps in the newer pysqlite3-binary if available
    # (installed via requirements.txt). Safe to skip locally on Windows,
    # where pysqlite3-binary isn't available and isn't needed.
    __import__("pysqlite3")
    import sys
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import os
import tempfile

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint, ChatHuggingFace
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from dotenv import load_dotenv
load_dotenv()

st.set_page_config(page_title="PDF RAG Chatbot", page_icon="📄")
st.title("📄 PDF RAG Chatbot")
st.caption("Upload a PDF, then ask questions about it.")

# --- Check for HF token ---
if "HUGGINGFACEHUB_API_TOKEN" not in os.environ:
    st.error(
        "HUGGINGFACEHUB_API_TOKEN is not set. Add it to a .env file in this "
        "folder as:\nHUGGINGFACEHUB_API_TOKEN=hf_your_token_here"
    )
    st.stop()

HF_TOKEN = os.environ["HUGGINGFACEHUB_API_TOKEN"].strip()

if not HF_TOKEN.startswith("hf_"):
    st.error(
        f"Your Hugging Face token doesn't look valid (it starts with "
        f"{HF_TOKEN[:6]!r} instead of 'hf_...'). This usually means it was "
        f"pasted with extra quotes, spaces, or a stray character in your "
        f".env file or Streamlit Secrets. Fix it and reboot the app."
    )
    st.stop()

# --- Cache the embeddings model so it only loads once ---
@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# --- Cache the LLM so it only connects once ---
@st.cache_resource
def get_llm():
    llm_endpoint = HuggingFaceEndpoint(
        repo_id="Qwen/Qwen2.5-7B-Instruct",  # currently live on HF Inference Providers
        task="conversational",
        max_new_tokens=512,
        temperature=0.5,
        huggingfacehub_api_token=HF_TOKEN,
    )
    return ChatHuggingFace(llm=llm_endpoint)

# --- Session state to hold the processed RAG chain ---
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None
if "processed_filename" not in st.session_state:
    st.session_state.processed_filename = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- File upload ---
uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file is not None and uploaded_file.name != st.session_state.processed_filename:
    with st.spinner("Processing PDF... (loading, chunking, embedding)"):
        # Save the uploaded file to a temp path so PyPDFLoader can read it
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_path = tmp_file.name

        try:
            loader = PyPDFLoader(tmp_path)
            documents = loader.load()

            if len(documents) == 0:
                st.error("Could not load any pages from this PDF. The file may be corrupted.")
                st.stop()

            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            docs = text_splitter.split_documents(documents)

            # Drop chunks that are empty/whitespace-only (can happen with scanned PDFs)
            docs = [d for d in docs if d.page_content and d.page_content.strip()]

            if len(docs) == 0:
                st.error(
                    "No extractable text was found in this PDF. It's likely a scanned "
                    "or image-only document. This app needs a text-based PDF — try "
                    "running it through OCR first (e.g. Adobe Acrobat's 'Recognize Text', "
                    "or a tool like ocrmypdf) and upload the result."
                )
                st.stop()

            st.caption(f"Loaded {len(documents)} page(s), split into {len(docs)} chunk(s).")

            embeddings = get_embeddings()
            vectorstore = Chroma.from_documents(docs, embeddings)
            retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

            llm = get_llm()

            system_prompt = (
                "Use the given pieces of retrieved context to answer the question. "
                "If you don't know the answer, say that you don't know.\n\n"
                "Context:\n{context}"
            )
            prompt = ChatPromptTemplate.from_messages([
                ("system", system_prompt),
                ("human", "{input}"),
            ])

            question_answer_chain = create_stuff_documents_chain(llm, prompt)
            rag_chain = create_retrieval_chain(retriever, question_answer_chain)

            st.session_state.rag_chain = rag_chain
            st.session_state.processed_filename = uploaded_file.name
            st.session_state.messages = []  # reset chat history for new document

            st.success(f"'{uploaded_file.name}' processed! You can now ask questions below.")
        finally:
            os.remove(tmp_path)

# --- Chat interface ---
if st.session_state.rag_chain is not None:
    # Show past messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Question input
    query = st.chat_input("Ask a question about the document...")

    if query:
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = st.session_state.rag_chain.invoke({"input": query})
                answer = response["answer"]
                st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})
else:
    st.info("Upload a PDF above to get started.")