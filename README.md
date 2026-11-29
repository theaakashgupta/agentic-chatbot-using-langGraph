# Agentic Chatbot with LangGraph

A multi-tool agentic chatbot built with LangGraph and Streamlit, with
persistent conversations (SQLite checkpointing), PDF RAG, and a
human-in-the-loop approval step for sensitive actions.

## Features

- **Tool-using agent** (LangGraph `StateGraph` + `ToolNode`):
  - Web search (Tavily)
  - Calculator
  - Live stock prices (Alpha Vantage)
  - Current weather (OpenWeather)
  - PDF question answering (RAG with FAISS)
- **Human-in-the-loop**: the `purchase_stock` tool pauses the graph with
  `interrupt()` and waits for an explicit Approve / Reject in the UI.
- **Persistent multi-thread chat**: every conversation is checkpointed in
  SQLite and listed in the sidebar with a friendly title.
- **PDF upload**: attach a PDF in the chat input; it is chunked, embedded
  and indexed into FAISS for the RAG tool.
- **Provider fallback**: uses Mistral, OpenAI or Gemini depending on which
  API keys are configured, and falls over to the next provider if one
  fails at request time.

## Setup

```bash
pip install -r requirements.txt
```

Set the keys for the providers/tools you want in the environment
(or a `.env` file):

| Variable | Purpose |
| --- | --- |
| `MISTRAL_API_KEY` | Mistral chat model (preferred if set) |
| `OPENAI_API_KEY` | OpenAI chat model + embeddings fallback |
| `GOOGLE_API_KEY` | Gemini chat model (default if nothing else) |
| `TAVILY_API_KEY` | Web search tool |
| `OPENWEATHER_API_KEY` | Weather tool |
| `ALPHA_VANTAGE_API_KEY` | Stock price tool |

Run:

```bash
streamlit run app.py
```

## Deploy

- Streamlit Community Cloud: point it at `app.py` and add the same
  variables in the app Secrets.
- Docker: `docker build -f dockerfile .` then run exposing port 8501.
