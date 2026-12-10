<div align="center">

![Banner do MedChat](assets/banner.svg)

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
  🌎 <strong>Português (Brasil)</strong> · <a href="README.en.md">English</a>
</p>

<p>
  <strong>Chatbot médico de perguntas e respostas baseado em PDFs</strong>, combinando busca semântica no Pinecone com geração local gratuita via Ollama.
</p>

<p>
  <a href="#-arquitetura">Arquitetura</a> ·
  <a href="#-como-rodar-localmente">Como rodar</a> ·
  <a href="#-rotas-http">Rotas HTTP</a> ·
  <a href="#-docker-local">Docker</a> ·
  <a href="#-opções-de-deploy">Deploy</a> ·
  <a href="#-testes">Testes</a>
</p>

</div>

---

## ✨ Destaques

- 📄 **Ingestão idempotente de PDFs**: carrega arquivos médicos de `data/`, filtra metadados com segurança contra valores nulos (`source` e `page` opcional), divide em chunks de 500 caracteres (sobreposição de 20) e gera IDs SHA-256 determinísticos para reindexar sem duplicar vetores no Pinecone.
- 🧠 **Zero custo de API para embeddings e LLM**: gera vetores multilíngues de 384 dimensões localmente (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, configurável via `EMBEDDING_MODEL`) e responde com `qwen2.5:3b` no Ollama.
- 🎯 **Respostas concisas com citações de fonte**: recupera os 3 trechos mais próximos no Pinecone (`cosine`) em uma única consulta, responde em português em até três frases e retorna arquivo PDF e página citada (`Accept: application/json`).
- ♿ **Interface clínica acessível**: Flask + HTML/CSS/JS puro com chips de citações de PDF, contraste WCAG AA, navegação por teclado, `aria-live="polite"`, sem CDNs externos e sem `innerHTML`.

---

## 🏗️ Arquitetura

```mermaid
flowchart LR
    PDF["📄 PDFs em data/"] --> Loader["PyPDFLoader + DirectoryLoader"]
    Loader --> Split["RecursiveCharacterTextSplitter (500 / 20)"]
    Split --> Embed["🔢 paraphrase-multilingual-MiniLM-L12-v2 (384 dims)"]
    Embed --> Pinecone["🌲 Pinecone Serverless (cosine)"]
    User["💬 Interface Web Flask (/)"] --> API["⚡ POST /get (LCEL)"]
    API --> Pinecone
    Pinecone -->|"Top 3 trechos"| Ollama["🦙 ChatOllama local (qwen2.5:3b)"]
    Ollama --> User
```

- **Ingestão (`src/helper.py`, `store_index.py`)**: valida a pasta `data/`, extrai páginas dos PDFs, remove metadados excedentes e nulos, aplica chunking e gera IDs SHA-256 determinísticos para reindexação idempotente no Pinecone.
- **Recuperação e geração (`app.py`, `src/prompt.py`)**: usa LCEL moderno (`langchain-core`, sem `langchain.chains` legado) com inicialização lazy; consulta o Pinecone uma vez por pergunta e devolve resposta + fontes citadas deduplicadas (nome do arquivo e página 1-indexada).
- **Prompt do sistema (`src/prompt.py`)**:
  > *"Você é um assistente médico para tarefas de resposta a perguntas. Utilize o seguinte contexto recuperado para responder à pergunta. Se você não souber a resposta, diga que não sabe. Use no máximo três frases para manter a resposta concisa."*

---

## 🧰 Stack técnica

| Camada | Tecnologia | Papel no projeto |
| --- | --- | --- |
| 🐍 Runtime | **Python 3.12 + `uv`** | Ambiente reproduzível e instalação rápida com `uv.lock`. |
| 🔗 Orquestração | **LangChain (`langchain-core` LCEL)** | Cadeia explícita de recuperação e geração compatível com LangChain 1.x. |
| 🔢 Embeddings | **`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`** | Vetores multilíngues locais de 384 dimensões em CPU, configuráveis via `EMBEDDING_MODEL`. |
| 🌲 Banco vetorial | **Pinecone Serverless** | Busca por similaridade (`cosine`) com reindexação idempotente por IDs SHA-256. |
| 🦙 LLM | **Ollama (`qwen2.5:3b`)** | Geração 100% local, privada e gratuita com bom português. |
| 🌐 Web e UI | **Flask + HTML/CSS/JS puro** | Servidor leve e interface responsiva com exibição de citações de PDF sem CDN. |
| 🐳 Container | **Docker (`python:3.12-slim` + Gunicorn)** | Imagem enxuta com PyTorch CPU-only, Gunicorn (`--workers 1 --threads 4`), usuário não-root e `HEALTHCHECK` dinâmico por `PORT`. |

---

## 🗂️ Estrutura do projeto

```text
Medchat/
├── app.py                  # Servidor Flask e cadeia LCEL (Pinecone + Ollama)
├── store_index.py          # CLI para carregar PDFs, dividir e indexar no Pinecone
├── src/
│   ├── helper.py           # Loader de PDF, filtro de metadados, splitter e embeddings
│   └── prompt.py           # Prompt médico em português e ChatPromptTemplate
├── templates/chat.html     # Interface acessível do MedChat (pt-BR)
├── static/style.css        # Tema clínico editorial, responsivo e WCAG AA
├── tests/test_pipeline.py  # Testes offline de PDF, chunking, prompt, embeddings e Flask
├── assets/
│   ├── banner.svg          # Identidade visual vetorial do README (PT-BR)
│   └── banner.en.svg       # Identidade visual vetorial do README (EN)
├── data/                   # Pasta local para seus PDFs médicos (ignorada pelo Git)
├── .github/workflows/ci.yml # Pipeline GitHub Actions (uv + Python 3.12 + pytest)
├── Dockerfile              # Container com PyTorch CPU-only, Gunicorn e healthcheck dinâmico
├── LICENSE                 # Licença MIT
├── pyproject.toml          # Dependências e configuração do pytest
├── README.md               # Documentação em português
├── README.en.md            # Documentação em inglês
└── .env.example            # Modelo de variáveis de ambiente
```

---

## 🚀 Como rodar localmente

### Pré-requisitos

- **Git**, **uv** e **Python 3.12** (`>=3.12,<3.13`)
- **Ollama** instalado e em execução na máquina
- **Conta gratuita no Pinecone** com API key ativa
- **Docker** *(opcional, para execução em container local)*

### Passo a passo (PowerShell)

1. **Clone o repositório:**

```powershell
git clone https://github.com/LucasEstrela-FullStack/Medchat.git
Set-Location Medchat
```

2. **Crie e configure o `.env`:**

```powershell
Copy-Item .env.example .env
```

Abra `.env` e substitua `your_pinecone_api_key_here` pela sua chave real em `PINECONE_API_KEY`.

3. **Baixe o modelo local no Ollama:**

```powershell
ollama pull qwen2.5:3b
```

4. **Adicione seus PDFs médicos e sincronize as dependências:**

Coloque um ou mais arquivos `.pdf` dentro de `data/` (arquivos `data/*.pdf` ficam fora do Git) e execute:

```powershell
uv sync --python 3.12
```

5. **Indexe os PDFs no Pinecone:**

```powershell
uv run python store_index.py
```

6. **Inicie o servidor Flask:**

```powershell
uv run python app.py
```

Acesse **`http://localhost:8080`** no navegador.

<details>
<summary>⚙️ <strong>Ver todas as variáveis de ambiente e padrões</strong></summary>

<br />

| Variável | Padrão | Descrição |
| --- | --- | --- |
| `PINECONE_API_KEY` | *(obrigatória)* | Chave da API do Pinecone. O valor de exemplo é rejeitado na inicialização. |
| `PINECONE_INDEX_NAME` | `medchat` | Nome do índice serverless no Pinecone. |
| `PINECONE_CLOUD` | `aws` | Provedor usado por `store_index.py` ao criar o índice. |
| `PINECONE_REGION` | `us-east-1` | Região usada por `store_index.py` ao criar o índice. |
| `DATA_DIR` | `data` | Diretório com os arquivos `*.pdf` lidos por `store_index.py`. |
| `EMBEDDING_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Modelo Hugging Face de 384 dimensões usado na indexação e consulta. |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Modelo carregado pelo Ollama. |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Endereço da API do Ollama (`http://host.docker.internal:11434` no Docker). |
| `PORT` | `8080` | Porta HTTP do servidor Flask. |
| `FLASK_DEBUG` | `0` | Defina `1` para ativar o modo debug do Flask. |

</details>

---

## 🔌 Rotas HTTP

| Rota | Método | Comportamento |
| --- | --- | --- |
| `/` | `GET` | Renderiza a interface web do MedChat. |
| `/health` | `GET` | Retorna `{"status": "ok"}` (HTTP `200`). |
| `/get` | `POST` | Aceita formulário (`msg`) ou JSON (`{"msg": "..."}`). Retorna texto plano por padrão ou `{"answer": "...", "sources": [{"source": "...", "page": 12}]}` quando o cliente envia `Accept: application/json` (ou `X-Response-Format: json`). Códigos: `200`, `400`, `503`, `502`. |

Exemplo de consulta retornando resposta e citações em JSON via PowerShell:

```powershell
Invoke-RestMethod -Uri "http://localhost:8080/get" -Method Post `
  -Headers @{ Accept = "application/json" } `
  -Body @{ msg = "Quais os sintomas comuns de hipertensão?" }
```

Resposta JSON esperada (também exibida como chips de fontes na interface web):

```json
{
  "answer": "Os sintomas mais relatados incluem dor de cabeça, tontura e visão turva.",
  "sources": [
    { "source": "manual-clinico.pdf", "page": 12 }
  ]
}
```

---

## 🐳 Docker local

Com o Ollama ativo no host e o índice já populado no Pinecone:

```powershell
docker build -t medchat .
docker run --rm -p 8080:8080 --env-file .env -e OLLAMA_BASE_URL=http://host.docker.internal:11434 medchat
```

> [!TIP]
> A imagem usa `python:3.12-slim` com PyTorch CPU-only, roda como usuário não-root (`appuser`) e serve a aplicação com **Gunicorn** (`--workers 1 --threads 4 --timeout 120`) — 1 worker evita duplicar PyTorch/embeddings em RAM e 4 threads atendem requisições concorrentes. O `HEALTHCHECK` lê `PORT` dinamicamente (`http://localhost:$PORT/health`), funcionando direto no Hugging Face Spaces (`PORT=7860`), Render e Railway. No Linux, adicione `--add-host=host.docker.internal:host-gateway` para alcançar o Ollama do host.

---

## 🧪 Testes

```powershell
uv run pytest -v
```

A suíte executa offline (sem precisar de chave Pinecone ou Ollama rodando) e valida:

- ✅ Carregamento de PDF gerado em memória e erro `FileNotFoundError` em pasta vazia
- ✅ Filtro de metadados sem valores nulos (`source`, `page` opcional), IDs SHA-256 determinísticos e chunking com `RecursiveCharacterTextSplitter`
- ✅ Prompt médico exato em português e formatação de `{context}` + `{input}`
- ✅ Vetor de **384 dimensões** gerado por `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- ✅ Rotas Flask `/`, `/health` e `/get` (texto plano e JSON com `sources`; códigos `200`, `400`, `503`) com cadeia simulada

---

## ☁️ Opções de deploy

> [!NOTE]
> `paraphrase-multilingual-MiniLM-L12-v2` (PyTorch CPU) consome ~1–1,5 GB de RAM e o Ollama (`qwen2.5:3b`) consome ~2,5–4 GB de RAM. Planos serverless de 512 MB (como Vercel ou Render Free) não comportam a stack inteira sem trocar o modelo local por API externa.

| Plataforma | Custo estimado | Mantém Ollama local? | Melhor caso de uso |
| --- | --- | --- | --- |
| 🤗 **Hugging Face Spaces (Docker SDK)** | **Grátis** (2 vCPU, 16 GB RAM) | Sim (CPU) ou API | Demo pública de portfólio reaproveitando o `Dockerfile` (`PORT=7860`). |
| ☁️ **Oracle Cloud Always Free (ARM)** | **Grátis** (4 OCPU, 24 GB RAM) | Sim (`docker-compose`) | Rodar `medchat` + `ollama` 24/7 com custo zero e dados privados. |
| 🖥️ **VPS (Hetzner / DigitalOcean / Hostinger)** | ~US$ 5–10/mês (4–8 GB RAM) | Sim (`docker-compose`) | Ambiente previsível com Caddy/Nginx + HTTPS automático. |
| 🚄 **Railway / Fly.io / Render (pago)** | ~US$ 5–15/mês | Melhor usar Groq/Gemini API | Menos operação de servidor e container mais leve. |

---

<details>
<summary>🛠️ <strong>Solução de problemas comuns</strong></summary>

<br />

- **HTTP `503` ao enviar pergunta**: `PINECONE_API_KEY` está vazia ou ainda com `your_pinecone_api_key_here` no `.env`.
- **HTTP `502` ao enviar pergunta**: Ollama não está rodando, `qwen2.5:3b` não foi baixado ou `store_index.py` ainda não criou o índice.
- **`FileNotFoundError` no `store_index.py`**: adicione pelo menos um arquivo `.pdf` em `data/`.
- **Download travado no Hugging Face (Windows)**: execute `$env:HF_HUB_DISABLE_XET="1"` antes da primeira execução para baixar `paraphrase-multilingual-MiniLM-L12-v2` sem bloqueio.

</details>

---

## 🗺️ Roadmap

- [x] Exibir o nome do arquivo PDF e número da página citados em cada resposta
- [ ] Streaming de tokens (SSE) na interface do chat
- [ ] Histórico multi-turno com janela controlada de contexto
- [ ] `docker-compose.yml` combinando `medchat` + `ollama` para deploy em VPS

---

## 📄 Licença

Distribuído sob a licença MIT. Veja [LICENSE](LICENSE) para detalhes.

---

> [!WARNING]
> **🩺 Aviso médico:** O MedChat tem finalidade estritamente informativa e educacional. Ele não substitui consulta, diagnóstico ou prescrição médica profissional.

<div align="center">
  <sub>Última revisão: 2026-12-10 · Mantido em <a href="https://github.com/LucasEstrela-FullStack/Medchat">LucasEstrela-FullStack/Medchat</a></sub>
</div>
