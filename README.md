# MedChat

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-LCEL-1C3C3C)](https://python.langchain.com/)
[![Pinecone](https://img.shields.io/badge/Pinecone-Serverless-000000)](https://www.pinecone.io/)
[![Ollama](https://img.shields.io/badge/Ollama-qwen2.5:3b-111111)](https://ollama.com/)
[![Flask](https://img.shields.io/badge/Flask-3.1-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Docker](https://img.shields.io/badge/Docker-Local-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)

Chatbot médico de perguntas e respostas baseado em PDFs, usando busca vetorial no Pinecone e geração local gratuita com Ollama.

## O que o projeto faz

O MedChat lê arquivos PDF médicos colocados em `data/`, divide o texto em trechos de 500 caracteres, gera vetores numéricos localmente com Sentence Transformers e indexa tudo no Pinecone. Quando o usuário faz uma pergunta na interface Flask, o sistema recupera os 3 trechos mais semelhantes e pede ao modelo `qwen2.5:3b` (no Ollama local) uma resposta concisa em português, limitada a três frases e restrita ao contexto recuperado.

## Arquitetura

```mermaid
flowchart LR
    PDF["PDFs em data/"] --> Loader["PyPDFLoader + DirectoryLoader"]
    Loader --> Split["RecursiveCharacterTextSplitter (500 / 20)"]
    Split --> Embed["all-MiniLM-L6-v2 (384 dims)"]
    Embed --> Pinecone["Pinecone Serverless (cosine)"]
    User["Interface Web Flask (/)"] --> API["POST /get (LCEL)"]
    API --> Pinecone
    Pinecone -->|"Top 3 trechos"| Ollama["ChatOllama local (qwen2.5:3b)"]
    Ollama --> User
```

- **Ingestão (`src/helper.py`, `store_index.py`)**: carrega `*.pdf` de `data/`, mantém apenas os metadados `source` e `page`, faz chunking com sobreposição de 20 caracteres, gera embeddings de 384 dimensões e cria/popula o índice serverless no Pinecone.
- **Recuperação e geração (`app.py`, `src/prompt.py`)**: monta uma cadeia LCEL (`langchain-core`) sem dependências legadas de `langchain.chains`, combina os 3 trechos recuperados com o prompt médico em português e consulta o Ollama local.
- **Interface web (`templates/chat.html`, `static/style.css`)**: página Flask responsiva e acessível (WCAG AA, navegação por teclado, `aria-live="polite"`, sem CDNs externos e sem `innerHTML`).

## Stack técnica

| Camada | Tecnologia | Motivo da escolha |
| --- | --- | --- |
| Linguagem e ambiente | Python 3.12 + `uv` | Resolução rápida de dependências e compatibilidade estável com PyTorch. |
| Orquestração RAG | LangChain (`langchain-core` LCEL) | Pipeline explícito e compatível com LangChain 1.x. |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Roda localmente em CPU, 384 dimensões, sem custo de API. |
| Banco vetorial | Pinecone Serverless | Plano gratuito suficiente para busca por similaridade (`cosine`). |
| LLM | Ollama (`qwen2.5:3b`) | 100% gratuito, privado na máquina local e bom desempenho em português. |
| API e UI | Flask + HTML/CSS/JS puro | Servidor leve e interface funcional sem dependências de CDN. |
| Container | Docker (`python:3.12-slim`) | Imagem enxuta com PyTorch CPU-only, usuário não-root e `HEALTHCHECK`. |

## Estrutura do projeto

```text
medchat/
├── app.py                  # Servidor Flask e cadeia LCEL (Pinecone + Ollama)
├── store_index.py          # Script CLI para extrair, dividir e indexar PDFs no Pinecone
├── src/
│   ├── helper.py           # Loader de PDF, filtro de metadados, splitter e embeddings
│   └── prompt.py           # Prompt do sistema em português e ChatPromptTemplate
├── templates/chat.html     # Interface web acessível do MedChat
├── static/style.css        # Estilos clínicos responsivos sem CDNs externos
├── tests/test_pipeline.py  # Testes offline de PDF, chunking, prompt, embeddings e rotas
├── data/                   # Pasta local para seus PDFs médicos (ignorada pelo Git)
├── Dockerfile              # Container local com PyTorch CPU-only e healthcheck
├── pyproject.toml          # Dependências e configuração do pytest
└── .env.example            # Modelo de variáveis de ambiente
```

## Pré-requisitos

- **Git**, **uv** e **Python 3.12** (`>=3.12,<3.13`)
- **Ollama** instalado e em execução localmente
- **Conta gratuita no Pinecone** com API key ativa
- **Docker** (opcional, para execução em container local)

## Como rodar localmente

### 1. Clonar o repositório

```powershell
git clone https://github.com/LucasEstrela-FullStack/Medchat.git
Set-Location Medchat
```

### 2. Configurar variáveis de ambiente

```powershell
Copy-Item .env.example .env
```

Edite `.env` e substitua `your_pinecone_api_key_here` pela sua chave real do Pinecone em `PINECONE_API_KEY`.

### 3. Baixar o modelo local no Ollama

```powershell
ollama pull qwen2.5:3b
```

### 4. Adicionar PDFs médicos e instalar dependências

Coloque um ou mais arquivos `.pdf` na pasta `data/` (arquivos `data/*.pdf` não entram no Git) e sincronize o ambiente:

```powershell
uv sync --python 3.12
```

### 5. Indexar os PDFs no Pinecone

```powershell
uv run python store_index.py
```

O script cria o índice `medchat` (`dimension=384`, `metric="cosine"`) caso ele ainda não exista e envia os fragmentos.

### 6. Iniciar a aplicação Flask

```powershell
uv run python app.py
```

Abra `http://localhost:8080` no navegador.

## Variáveis de ambiente

| Variável | Padrão | Descrição |
| --- | --- | --- |
| `PINECONE_API_KEY` | *(obrigatória)* | Chave da API do Pinecone. O valor de exemplo é rejeitado na inicialização. |
| `PINECONE_INDEX_NAME` | `medchat` | Nome do índice serverless no Pinecone. |
| `PINECONE_CLOUD` | `aws` | Provedor usado por `store_index.py` ao criar o índice. |
| `PINECONE_REGION` | `us-east-1` | Região usada por `store_index.py` ao criar o índice. |
| `DATA_DIR` | `data` | Diretório com os arquivos `*.pdf` lidos por `store_index.py`. |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Modelo carregado pelo Ollama. |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Endereço da API do Ollama (`http://host.docker.internal:11434` no Docker). |
| `PORT` | `8080` | Porta HTTP do servidor Flask. |
| `FLASK_DEBUG` | `0` | Defina `1` para ativar o modo debug do Flask. |

## Rotas HTTP e exemplo de chamada

| Rota | Método | Resposta |
| --- | --- | --- |
| `/` | `GET` | Interface web HTML do MedChat. |
| `/health` | `GET` | `{"status": "ok"}` (HTTP 200). |
| `/get` | `POST` | Aceita formulário (`msg`) ou JSON (`{"msg": "..."}`). Retorna texto plano (200), erro de validação (400), configuração ausente (503) ou falha de provedor (502). |

Exemplo via PowerShell:

```powershell
Invoke-RestMethod -Uri "http://localhost:8080/get" -Method Post -Body @{ msg = "Quais os sintomas comuns de hipertensão?" }
```

## Execução com Docker local (opcional)

Com o Ollama ativo no host e os PDFs já indexados no Pinecone:

```powershell
docker build -t medchat .
docker run --rm -p 8080:8080 --env-file .env -e OLLAMA_BASE_URL=http://host.docker.internal:11434 medchat
```

A imagem instala PyTorch CPU-only, executa como usuário não-root (`appuser`) e monitora a saúde em `http://localhost:8080/health`.

## Testes

```powershell
uv run pytest -v
```

A suíte valida offline:
- carregamento de PDF e erro quando `data/` está vazio;
- filtro de metadados (`source`, `page`) e chunking;
- prompt médico exato em português;
- dimensão `384` do modelo `sentence-transformers/all-MiniLM-L6-v2`;
- rotas Flask `/`, `/health` e `/get` (200, 400 e 503 com cadeia simulada).

## Opções de deploy

Como o `all-MiniLM-L6-v2` (PyTorch CPU) consome ~1–1,5 GB de RAM e o Ollama (`qwen2.5:3b`) consome ~2,5–4 GB de RAM, plataformas serverless de 512 MB (Vercel, Render Free) não suportam a stack inteira sem ajustes.

| Opção | Custo estimado | Mantém Ollama local? | Quando escolher |
| --- | --- | --- | --- |
| **Hugging Face Spaces (Docker SDK)** | Grátis (2 vCPU, 16 GB RAM) | Sim (em CPU) ou via API | Melhor opção gratuita para portfólio Python + PyTorch + Docker. |
| **Oracle Cloud Always Free (ARM)** | Grátis (até 4 OCPU, 24 GB RAM) | Sim (Docker Compose) | Melhor opção gratuita para manter Ollama + MedChat 24/7. |
| **VPS (Hetzner / DigitalOcean / Hostinger)** | ~US$ 5–10/mês (4–8 GB RAM) | Sim (Docker Compose) | Simples, previsível e fácil de expor com Caddy/Nginx + HTTPS. |
| **Render / Railway / Fly.io** | ~US$ 5–15/mês | Melhor trocar LLM por Groq/Gemini API | Menor manutenção de servidor; reduz consumo de RAM do container. |

## Problemas comuns

- **HTTP 503 ao enviar pergunta**: `PINECONE_API_KEY` ausente ou ainda com valor de exemplo no `.env`.
- **HTTP 502 ao enviar pergunta**: Ollama parado, modelo `qwen2.5:3b` não baixado ou índice ainda não criado com `store_index.py`.
- **`FileNotFoundError` no `store_index.py`**: nenhum arquivo `.pdf` encontrado dentro de `data/`.
- **Download travado no Hugging Face (Windows)**: defina `$env:HF_HUB_DISABLE_XET="1"` na primeira execução para baixar `all-MiniLM-L6-v2` normalmente.

## Próximas evoluções

- [ ] Exibir fonte e número da página do PDF citados na resposta.
- [ ] Streaming de tokens (SSE) na interface web.
- [ ] Histórico de conversa multi-turno com janela controlada.
- [ ] `docker-compose.yml` combinando `medchat` + serviço `ollama` para deploy em VPS.

## Aviso médico

Este projeto tem finalidade estritamente informativa e educacional. Ele não substitui consulta, diagnóstico ou prescrição médica profissional.
