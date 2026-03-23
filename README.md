# 🤖 Real-Time AI Assistant — RAG + LangChain

> A **100% free**, real-time AI assistant that searches the web, reads your PDFs, and remembers your conversation — all powered by open-source tools. No OpenAI. No paid APIs. No cost.

[![Python](https://img.shields.io/badge/Python-3.9+-blue?style=flat-square&logo=python)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red?style=flat-square&logo=streamlit)](https://streamlit.io)
[![LangChain](https://img.shields.io/badge/LangChain-0.2+-green?style=flat-square)](https://langchain.com)
[![Groq](https://img.shields.io/badge/Groq-Free-orange?style=flat-square)](https://console.groq.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)

---
LIVE DEMO- https://rag-ai-assistant.streamlit.app/
## ✨ Features

| Feature | Description |
|--------|-------------|
| 🔍 **Real-time web search** | Searches DuckDuckGo live — no API key needed |
| 🧠 **Conversation memory** | Remembers your last 3 exchanges for context |
| ⚡ **Streaming output** | Responses appear word by word, like ChatGPT |
| 📄 **PDF support** | Upload any PDF and ask questions from it |
| 🌐 **URL support** | Paste any webpage as a knowledge source |
| 🏷️ **Source badges** | Every answer shows exactly where it came from |
| 🆓 **100% free** | No OpenAI, no paid APIs, no hidden costs |

---

## 🛠️ Tech Stack

| Tool | Purpose | Cost |
|------|---------|------|
| [Groq](https://console.groq.com) | LLM — runs Llama 3 (faster than GPT-4!) | ✅ Free |
| [LangChain](https://langchain.com) | AI framework — connects all components | ✅ Free |
| [DuckDuckGo Search](https://pypi.org/project/duckduckgo-search/) | Web search — no API key needed | ✅ Free |
| [FAISS](https://github.com/facebookresearch/faiss) | Vector database — stores document knowledge | ✅ Free |
| [HuggingFace Embeddings](https://huggingface.co) | Text embeddings — runs locally on CPU | ✅ Free |
| [Streamlit](https://streamlit.io) | Chat UI — runs in the browser | ✅ Free |

---

## 🏗️ How It Works

```
User asks a question
        ↓
DuckDuckGo searches the web → returns live results
        ↓
FAISS searches your PDFs/URLs → returns relevant chunks
        ↓
LangChain combines: History + Web Results + Doc Results
        ↓
Groq (Llama 3) reads the full context → streams an answer
        ↓
Streamlit shows it word by word with source badges
```

This is called **RAG (Retrieval Augmented Generation)** — the AI retrieves fresh information first, then generates an answer based on it. This means it is always up to date.

---

## 📁 Project Structure

```
rag-ai-assistant/
├── app.py              # Main Streamlit app — all logic lives here
├── requirements.txt    # Python dependencies
├── README.md           # This file (required for HF Spaces)
└── .gitignore          # Files Git should ignore
```

---

## 🚀 Quick Start — Run Locally

### Step 1 — Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/rag-ai-assistant.git
cd rag-ai-assistant
```

### Step 2 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — Get a free Groq API key
1. Go to [console.groq.com](https://console.groq.com)
2. Sign up for free — takes 30 seconds
3. Click **API Keys → Create new key**
4. Copy the key

### Step 4 — Run the app
```bash
streamlit run app.py
```

The app opens at `http://localhost:8501` — paste your Groq key in the sidebar and start chatting!

---

## ☁️ Deploy to Hugging Face Spaces (Free)

### Step 1 — Push to GitHub
```bash
git init
git add .
git commit -m "Initial commit"
git remote add origin https://github.com/YOUR_USERNAME/rag-ai-assistant.git
git push -u origin main
```

### Step 2 — Create a HF Space
1. Go to [huggingface.co](https://huggingface.co) → **Spaces → New Space**
2. Name it `rag-ai-assistant`
3. SDK → choose **Streamlit**
4. Click **Create Space**

### Step 3 — Upload your files
Go to **Files → Upload files** and upload:
- `app.py`
- `requirements.txt`
- `README.md`
- `.gitignore`

### Step 4 — Add your API key as a secret
1. Go to **Settings → Variables and Secrets**
2. Click **New Secret**
3. Name: `GROQ_API_KEY` — Value: your Groq key
4. Save → your app restarts and goes live 🎉

Your live URL will be:
```
https://huggingface.co/spaces/YOUR_USERNAME/rag-ai-assistant
```

---

## 💡 Usage Tips

- **Just ask anything** — the assistant searches the web in real time
- **Upload a PDF** in the sidebar to ask questions from your own documents
- **Paste a URL** in the sidebar to add any webpage as a knowledge source
- **Switch models** in the sidebar — try `llama3-70b` for harder questions
- **Clear chat** anytime using the button in the sidebar

---

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Open an issue for bugs or feature requests
- Fork the repo and submit a pull request
- Star the repo if you find it useful ⭐

---

## 📄 License

This project is licensed under the **MIT License** — free to use, modify, and distribute.

---

## 🙏 Acknowledgements

Built with:
- [LangChain](https://langchain.com) — the backbone of the AI logic
- [Groq](https://groq.com) — blazing fast free LLM inference
- [Streamlit](https://streamlit.io) — effortless Python web apps
- [Meta Llama 3](https://ai.meta.com/llama/) — the open-source LLM powering it all

---

