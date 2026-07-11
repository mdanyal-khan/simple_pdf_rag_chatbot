# PDF RAG Chatbot

A Streamlit app that lets you upload a PDF and ask questions about it. It uses:
- **LangChain** for the RAG pipeline
- **Chroma** as the vector store
- **HuggingFace `sentence-transformers/all-MiniLM-L6-v2`** for local embeddings (free, runs on your machine)
- **Qwen2.5-7B-Instruct** via Hugging Face Inference Providers as the chat model

---

## Project files

```
pdf_rag_chatbot/
├── app.py              # the Streamlit app
├── requirements.txt    # Python dependencies
├── .env                # your HF token (create this yourself, never commit it)
└── README.md
```

---

## Quick Start (copy-paste commands)

For someone cloning this repo fresh on their own system:

```bash
# 1. Clone the repo
git clone https://github.com/mdanyal-khan/simple_pdf_rag_chatbot.git
cd simple_pdf_rag_chatbot

# 2. Create a virtual environment
python -m venv venv

# 3. Activate it
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt

# 5. Create a .env file in this folder with your Hugging Face token
#    (get a free token at https://huggingface.co/settings/tokens)
#    Windows (PowerShell):
echo HUGGINGFACEHUB_API_TOKEN=hf_your_token_here > .env
#    macOS/Linux:
echo "HUGGINGFACEHUB_API_TOKEN=hf_your_token_here" > .env

# 6. Run the app
streamlit run app.py
```

The app opens automatically at `http://localhost:8501`. Every new user needs their **own** Hugging Face token — it's free to create, but don't reuse or share one token across machines.

---

## 1. Prerequisites

- Python 3.10 or higher
- A free Hugging Face account and access token
  → Get one at https://huggingface.co/settings/tokens (create a **Read** token)

---

## 2. Setup

**a) Create and activate a virtual environment**

```bash
python -m venv venv
```

Windows:
```bash
venv\Scripts\activate
```
macOS/Linux:
```bash
source venv/bin/activate
```

**b) Install dependencies**

```bash
pip install -r requirements.txt
```

**c) Add your Hugging Face token**

Create a file named `.env` in the project folder with exactly this content (replace with your real token):

```dotenv
HUGGINGFACEHUB_API_TOKEN=hf_your_token_here
```

⚠️ Never commit `.env` to GitHub or share your token — treat it like a password. Add `.env` to your `.gitignore`.

---

## 3. Run the app locally

```bash
streamlit run app.py
```

This opens the app in your browser at `http://localhost:8501`.

**Using it:**
1. Upload a PDF using the file uploader (must have selectable/extractable text — scanned image-only PDFs won't work without OCR).
2. Wait for the "processed!" confirmation — this loads, chunks, and embeds the document (only happens once per upload).
3. Type a question in the chat box at the bottom and press Enter.
4. Ask as many follow-up questions as you like — the document stays loaded until you upload a new one.

---

## 4. Deploying to the web (Streamlit Community Cloud, free)

1. Push `app.py` and `requirements.txt` to a GitHub repo (do **not** push `.env`).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app** → select your repo, branch, and `app.py` as the main file.
4. Under **Advanced settings → Secrets**, add:
   ```toml
   HUGGINGFACEHUB_API_TOKEN = "hf_your_token_here"
   ```
5. Click **Deploy**. First deploy can take a few minutes while dependencies install.

---

## Troubleshooting

| Problem | Likely cause |
|---|---|
| `RuntimeError: Set HUGGINGFACEHUB_API_TOKEN...` | `.env` file missing, misplaced, or malformed — must be in the same folder as `app.py` |
| `BadRequestError: ... is not a chat model` | The chosen model isn't currently deployed on any HF Inference Provider — check the model's page on huggingface.co for "Inference Providers" before switching models |
| `ValueError: Expected Embeddings to be non-empty list...` | The PDF has no extractable text (likely scanned/image-only) — try a text-based PDF, or run it through OCR first |
| `Your system has an unsupported version of sqlite3` (only on Streamlit Cloud) | Make sure `pysqlite3-binary` is in `requirements.txt` — the app already patches `sqlite3` at startup to work around this |
| `ModuleNotFoundError: No module named 'langchain.chains'` | LangChain v1+ moved chain helpers to `langchain-classic` — make sure it's installed and imports use `langchain_classic.chains` |
