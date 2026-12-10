# MedChat

Chatbot local de perguntas e respostas médicas baseado em RAG (Retrieval-Augmented Generation). O sistema extrai texto de PDFs médicos locais, gera embeddings com Sentence Transformers, indexa os vetores no Pinecone (plano gratuito) e responde em português usando um LLM local via Ollama, com interface web em Flask e suporte opcional a Docker local.

## Arquitetura

```text
PDFs em data/
  -> PyPDFLoader + metadados mínimos (source, page)
  -> RecursiveCharacterTextSplitter (500 caracteres, sobreposição 20)
  -> HuggingFaceEmbeddings (sentence-transformers/all-MiniLM-L6-v2, 384 dimensões)
  -> Pinecone Serverless (métrica cosine, aws / us-east-1)
  -> Cadeia LCEL (top-k = 3) + ChatOllama local (qwen2.5:3b, temperature = 0.2)
  -> Interface web Flask em http://localhost:8080
```

- **Ingestão (`src/helper.py`, `store_index.py`)**: carrega arquivos `*.pdf` de `data/`, remove metadados excedentes, divide o conteúdo em chunks de 500 caracteres (sobreposição de 20) e envia vetores de 384 dimensões para um índice serverless no Pinecone.
- **Recuperação e geração (`app.py`, `src/prompt.py`)**: usa LCEL (`langchain-core`) para recuperar os 3 trechos mais relevantes do Pinecone e instruir o modelo local `qwen2.5:3b` no Ollama a responder em até três frases com base no contexto recuperado.
- **Interface web (`templates/chat.html`, `static/style.css`)**: aplicação Flask local sem dependências externas de CDN, com rotas `GET /`, `GET /health` e `POST /get`.
- **Containerização local (`Dockerfile`, `.dockerignore`)**: imagem `python:3.12-slim` com `uv`, PyTorch CPU-only, usuário não-root e `HEALTHCHECK` em `/health`, voltada apenas para execução local (sem deploy na AWS).

## Pré-requisitos

- **uv** e **Python 3.12** (`>=3.12,<3.13`)
- **Ollama** instalado e em execução na máquina local
- **Conta gratuita no Pinecone** com uma API key ativa
- **Docker** (opcional, para rodar em container local)

## Configuração e execução local (PowerShell)

1. Crie o arquivo `.env` a partir do modelo:

```powershell
Copy-Item .env.example .env
```

2. Abra `.env` e substitua `your_pinecone_api_key_here` pela sua chave real em `PINECONE_API_KEY`.

3. Baixe o modelo local no Ollama:

```powershell
ollama pull qwen2.5:3b
```

4. Adicione um ou mais arquivos PDF médicos na pasta `data/` (arquivos `data/*.pdf` ficam fora do Git).

5. Instale as dependências do projeto:

```powershell
uv sync --python 3.12
```

6. Indexe os PDFs no Pinecone (cria o índice automaticamente se ele ainda não existir):

```powershell
uv run python store_index.py
```

7. Inicie o servidor Flask:

```powershell
uv run python app.py
```

Acesse `http://localhost:8080` no navegador.

## Variáveis de ambiente

| Variável | Padrão | Descrição |
| --- | --- | --- |
| `PINECONE_API_KEY` | *(obrigatória)* | Chave da API do Pinecone. O valor de exemplo é rejeitado na inicialização. |
| `PINECONE_INDEX_NAME` | `medchat` | Nome do índice serverless no Pinecone. |
| `PINECONE_CLOUD` | `aws` | Provedor de nuvem usado por `store_index.py` ao criar o índice. |
| `PINECONE_REGION` | `us-east-1` | Região usada por `store_index.py` ao criar o índice. |
| `DATA_DIR` | `data` | Diretório com os arquivos `*.pdf` lidos por `store_index.py`. |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Modelo carregado no Ollama. |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Endereço da API do Ollama (`http://host.docker.internal:11434` no Docker). |
| `PORT` | `8080` | Porta HTTP do servidor Flask. |
| `FLASK_DEBUG` | `0` | Defina `1` para ativar o modo debug do Flask. |

## Execução com Docker local (opcional)

Com o Ollama em execução no host e o índice já criado no Pinecone, construa e execute o container localmente:

```powershell
docker build -t medchat .
docker run --rm -p 8080:8080 --env-file .env -e OLLAMA_BASE_URL=http://host.docker.internal:11434 medchat
```

A imagem instala PyTorch em versão CPU-only, roda com usuário não-root e verifica a saúde da aplicação em `http://localhost:8080/health`.

## Testes

Execute a suíte automatizada com:

```powershell
uv run pytest -v
```

Os testes validam o carregamento e chunking de PDF, o prompt em português, a dimensão dos embeddings (`384`) e as rotas Flask (`/`, `/health`, `/get`) usando uma cadeia simulada — sem exigir chave do Pinecone ou Ollama em execução.

## Aviso médico

Apenas informativo — não substitui orientação médica profissional. Não utilize as respostas deste chatbot para diagnóstico, prescrição ou decisões clínicas; procure sempre um profissional de saúde qualificado.
