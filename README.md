<div align="center">

![MedChat Banner](assets/banner.en.svg)

<br />

[![Python 3.12](https://img.shields.io/badge/Python-3.12-0B5D56?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-LCEL-122321?style=for-the-badge&logo=langchain&logoColor=white)](https://python.langchain.com/)
[![Pinecone](https://img.shields.io/badge/Pinecone-Serverless-1E3A38?style=for-the-badge&logo=pinecone&logoColor=white)](https://www.pinecone.io/)
[![Ollama](https://img.shields.io/badge/Ollama-qwen2.5:3b-0F2D2A?style=for-the-badge&logo=ollama&logoColor=white)](https://ollama.com/)
[![Flask](https://img.shields.io/badge/Flask-3.1-1F2937?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Docker](https://img.shields.io/badge/Docker-CPU_Slim-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![CI](https://img.shields.io/github/actions/workflow/status/LucasEstrela-FullStack/Medchat/ci.yml?style=for-the-badge&label=CI)](https://github.com/LucasEstrela-FullStack/Medchat/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-059669?style=for-the-badge)](LICENSE)

<p>
  🌎 <strong>English</strong> · <a href="README.pt-BR.md">Português (Brasil)</a>
</p>

<p>
  <strong>PDF-grounded medical Q&amp;A chatbot</strong> combining Pinecone semantic search with free local LLM inference via Ollama.
</p>

<p>
  <a href="#-architecture">Architecture</a> ·
  <a href="#-running-locally">Running locally</a> ·
  <a href="#-http-routes">HTTP routes</a> ·
  <a href="#-local-docker">Docker</a> ·
  <a href="#-deployment-options">Deploy</a> ·
  <a href="#-tests">Tests</a>
</p>

</div>

---

## ✨ Highlights

- 📄 **Idempotent PDF ingestion**: loads medical PDFs from `data/`, trims metadata with null-safe filtering (`source` and optional `page`), splits text into 500-character chunks (20-character overlap), and assigns deterministic SHA-256 chunk IDs so re-indexing updates Pinecone without duplicate vectors.
- 🧠 **Zero API cost for embeddings and generation**: computes local 384-dimensional multilingual vectors (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, configurable via `EMBEDDING_MODEL`) and generates replies with `qwen2.5:3b` on Ollama.
- 🎯 **Concise, cited answers**: retrieves the top 3 matches from Pinecone (`cosine`) in a single query, answers in up to three sentences, and returns PDF filenames and page numbers (`Accept: application/json`).
- ♿ **Accessible clinical web UI**: Flask + vanilla HTML/CSS/JS with PDF source citation chips, WCAG AA contrast, keyboard navigation, `aria-live="polite"`, zero external CDNs, and zero `innerHTML`.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    PDF["📄 PDFs in data/"] --> Loader["PyPDFLoader + DirectoryLoader"]
    Loader --> Split["RecursiveCharacterTextSplitter (500 / 20)"]
    Split --> Embed["🔢 paraphrase-multilingual-MiniLM-L12-v2 (384 dims)"]
    Embed --> Pinecone["🌲 Pinecone Serverless (cosine)"]
    User["💬 Flask Web UI (/)"] --> API["⚡ POST /get (LCEL)"]
    API --> Pinecone
    Pinecone -->|"Top 3 chunks"| Ollama["🦙 Local ChatOllama (qwen2.5:3b)"]
    Ollama --> User
```

- **Ingestion (`src/helper.py`, `store_index.py`)**: validates `data/`, extracts PDF pages, strips extraneous and null metadata, splits chunks, and computes deterministic SHA-256 IDs for idempotent Pinecone re-indexing.
- **Retrieval & generation (`app.py`, `src/prompt.py`)**: builds a modern LCEL pipeline (`langchain-core`, no legacy `langchain.chains`) with lazy initialization; queries Pinecone once per question and returns the answer with deduplicated PDF source citations (filename and 1-indexed page).
- **System prompt (`src/prompt.py`, configured in Portuguese by default)**:
  > *"Você é um assistente médico para tarefas de resposta a perguntas. Utilize o seguinte contexto recuperado para responder à pergunta. Se você não souber a resposta, diga que não sabe. Use no máximo três frases para manter a resposta concisa."*

---

## 🧰 Tech stack

| Layer | Technology | Role in the project |
| --- | --- | --- |
| 🐍 Runtime | **Python 3.12 + `uv`** | Reproducible environment and fast dependency resolution via `uv.lock`. |
| 🔗 Orchestration | **LangChain (`langchain-core` LCEL)** | Explicit retrieval-and-generation chain compatible with LangChain 1.x. |
| 🔢 Embeddings | **`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`** | Local 384-dim multilingual CPU embeddings, configurable via `EMBEDDING_MODEL`. |
| 🌲 Vector store | **Pinecone Serverless** | Cosine similarity search with idempotent SHA-256 chunk IDs. |
| 🦙 LLM | **Ollama (`qwen2.5:3b`)** | Free, private local inference with strong Portuguese and English support. |
| 🌐 Web & UI | **Flask + vanilla HTML/CSS/JS** | Lightweight HTTP server and responsive UI with PDF citation display and zero CDNs. |
| 🐳 Container | **Docker (`python:3.12-slim` + Gunicorn)** | Slim image with CPU-only PyTorch, Gunicorn (`--workers 1 --threads 4`), non-root user, and dynamic `PORT` `HEALTHCHECK`. |

---

## 🗂️ Project structure

```text
Medchat/
├── app.py                  # Flask server and LCEL chain (Pinecone + Ollama)
├── store_index.py          # CLI script to load, split, and index PDFs into Pinecone
├── src/
│   ├── helper.py           # PDF loader, metadata filter, text splitter, and embeddings
│   └── prompt.py           # System prompt and ChatPromptTemplate
├── templates/chat.html     # Accessible MedChat web interface
├── static/style.css        # Responsive clinical-editorial stylesheet (WCAG AA)
├── tests/test_pipeline.py  # Offline pytest suite for PDF, chunks, prompt, embeddings, and Flask
├── assets/
│   ├── banner.svg          # Vector README banner (Portuguese)
│   └── banner.en.svg       # Vector README banner (English)
├── data/                   # Local folder for medical PDFs (git-ignored)
├── .github/workflows/ci.yml # GitHub Actions CI pipeline (uv + Python 3.12 + pytest)
├── Dockerfile              # Container with CPU-only PyTorch, Gunicorn, and dynamic healthcheck
├── LICENSE                 # MIT License
├── pyproject.toml          # Dependencies and pytest configuration
├── README.md               # English documentation
├── README.pt-BR.md         # Portuguese documentation
└── .env.example            # Environment variable template
```

---

## 🚀 Running locally

### Prerequisites

- **Git**, **uv**, and **Python 3.12** (`>=3.12,<3.13`)
- **Ollama** installed and running locally
- **Free Pinecone account** with an active API key
- **Docker** *(optional, for local container execution)*

### Step-by-step (PowerShell)

1. **Clone the repository:**

```powershell
git clone https://github.com/LucasEstrela-FullStack/Medchat.git
Set-Location Medchat
```

2. **Create and configure `.env`:**

```powershell
Copy-Item .env.example .env
```

Open `.env` and replace `your_pinecone_api_key_here` with your Pinecone key in `PINECONE_API_KEY`.

3. **Pull the local Ollama model:**

```powershell
ollama pull qwen2.5:3b
```

4. **Add medical PDFs and install dependencies:**

Drop one or more `.pdf` files into `data/` (`data/*.pdf` is git-ignored), then run:

```powershell
uv sync --python 3.12
```

5. **Index PDFs into Pinecone:**

```powershell
uv run python store_index.py
```

6. **Start the Flask server:**

```powershell
uv run python app.py
```

Open **`http://localhost:8080`** in your browser.

<details>
<summary>⚙️ <strong>View all environment variables and defaults</strong></summary>

<br />

| Variable | Default | Description |
| --- | --- | --- |
| `PINECONE_API_KEY` | *(required)* | Pinecone API key. The placeholder value is rejected at startup. |
| `PINECONE_INDEX_NAME` | `medchat` | Serverless index name in Pinecone. |
| `PINECONE_CLOUD` | `aws` | Cloud provider used by `store_index.py` when creating the index. |
| `PINECONE_REGION` | `us-east-1` | Cloud region used by `store_index.py` when creating the index. |
| `DATA_DIR` | `data` | Directory containing `*.pdf` files read by `store_index.py`. |
| `EMBEDDING_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 384-dim Hugging Face embedding model used for indexing and retrieval. |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Model name loaded via Ollama. |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama API URL (`http://host.docker.internal:11434` in Docker). |
| `PORT` | `8080` | Flask HTTP listening port. |
| `FLASK_DEBUG` | `0` | Set to `1` to enable Flask debug mode. |

</details>

---

## 🔌 HTTP routes

| Route | Method | Behavior |
| --- | --- | --- |
| `/` | `GET` | Renders the MedChat web interface. |
| `/health` | `GET` | Returns `{"status": "ok"}` (HTTP `200`). |
| `/get` | `POST` | Accepts form field `msg` or JSON `{"msg": "..."}`. Returns plain text by default, or `{"answer": "...", "sources": [{"source": "...", "page": 12}]}` when the client sends `Accept: application/json` (or `X-Response-Format: json`). Status codes: `200`, `400`, `503`, `502`. |

PowerShell JSON request example (with PDF source citations):

```powershell
Invoke-RestMethod -Uri "http://localhost:8080/get" -Method Post `
  -Headers @{ Accept = "application/json" } `
  -Body @{ msg = "What are common symptoms of hypertension?" }
```

Expected JSON payload (also rendered as citation chips in the web UI):

```json
{
  "answer": "Commonly reported symptoms include headaches, dizziness, and blurred vision.",
  "sources": [
    { "source": "clinical-manual.pdf", "page": 12 }
  ]
}
```

---

## 🐳 Local Docker

With Ollama running on the host and PDFs already indexed in Pinecone:

```powershell
docker build -t medchat .
docker run --rm -p 8080:8080 --env-file .env -e OLLAMA_BASE_URL=http://host.docker.internal:11434 medchat
```

> [!TIP]
> The image runs `python:3.12-slim` with CPU-only PyTorch, executes as a non-root user (`appuser`), and serves Flask through **Gunicorn** (`--workers 1 --threads 4 --timeout 120`) — 1 worker prevents duplicating PyTorch and embeddings in RAM while 4 threads handle concurrent requests. The `HEALTHCHECK` reads `PORT` dynamically (`http://localhost:$PORT/health`), so Hugging Face Spaces (`PORT=7860`), Render, and Railway work out of the box. On Linux hosts, pass `--add-host=host.docker.internal:host-gateway` so the container reaches host Ollama.

---

## 🧪 Tests

```powershell
uv run pytest -v
```

The test suite runs offline (no Pinecone key or running Ollama needed) and verifies:

- ✅ Loading an in-memory PDF and raising `FileNotFoundError` on an empty folder
- ✅ Null-safe metadata filtering (`source`, optional `page`), deterministic SHA-256 chunk IDs, and `RecursiveCharacterTextSplitter` chunking
- ✅ Exact system prompt and `{context}` + `{input}` formatting
- ✅ **384-dimensional** embeddings from `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- ✅ Flask routes `/`, `/health`, and `/get` (plain text and JSON with `sources`; `200`, `400`, `503`) with a mocked chain

---

## ☁️ Deployment options

> [!NOTE]
> `paraphrase-multilingual-MiniLM-L12-v2` (PyTorch CPU) uses ~1–1.5 GB RAM and Ollama (`qwen2.5:3b`) uses ~2.5–4 GB RAM. Free 512 MB serverless tiers (such as Vercel or Render Free) will run out of memory unless local inference is swapped for an external API.

| Platform | Estimated cost | Keeps local Ollama? | Best fit |
| --- | --- | --- | --- |
| 🤗 **Hugging Face Spaces (Docker SDK)** | **Free** (2 vCPU, 16 GB RAM) | Yes (CPU) or API | Free public portfolio demo reusing `Dockerfile` (`PORT=7860`). |
| ☁️ **Oracle Cloud Always Free (ARM)** | **Free** (4 OCPU, 24 GB RAM) | Yes (`docker-compose`) | Running `medchat` + `ollama` 24/7 at $0 with private data. |
| 🖥️ **VPS (Hetzner / DigitalOcean / Hostinger)** | ~$5–10/mo (4–8 GB RAM) | Yes (`docker-compose`) | Predictable hosting with Caddy/Nginx and automatic HTTPS. |
| 🚄 **Railway / Fly.io / Render (paid)** | ~$5–15/mo | Best with Groq/Gemini API | Lower ops overhead and a smaller container footprint. |

---

<details>
<summary>🛠️ <strong>Troubleshooting common issues</strong></summary>

<br />

- **HTTP `503` on query**: `PINECONE_API_KEY` is empty or still set to `your_pinecone_api_key_here` in `.env`.
- **HTTP `502` on query**: Ollama is stopped, `qwen2.5:3b` was not pulled, or `store_index.py` has not created the index yet.
- **`FileNotFoundError` in `store_index.py`**: add at least one `.pdf` file inside `data/`.
- **Hugging Face download stalls on Windows**: set `$env:HF_HUB_DISABLE_XET="1"` on the first run to download `paraphrase-multilingual-MiniLM-L12-v2` cleanly.

</details>

---

## 🗺️ Roadmap

- [x] Display source PDF filename and page number alongside each answer
- [ ] Stream generated tokens (SSE) in the chat UI
- [ ] Multi-turn conversation history with bounded context window
- [ ] `docker-compose.yml` bundling `medchat` + `ollama` for VPS deployment

---

## 📄 License

Distributed under the MIT License. See [LICENSE](LICENSE) for details.

---

> [!WARNING]
> **🩺 Medical disclaimer:** MedChat is strictly for informational and educational purposes. It does not replace professional medical advice, diagnosis, or treatment.

<div align="center">
  <sub>Last reviewed: 2026-12-10 · Maintained at <a href="https://github.com/LucasEstrela-FullStack/Medchat">LucasEstrela-FullStack/Medchat</a></sub>
</div>
