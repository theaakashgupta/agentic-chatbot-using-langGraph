# Agentic Chatbot with LangGraph

A multi-tool agentic chatbot built with LangGraph and Streamlit, with
persistent conversations (SQLite checkpointing), PDF RAG, and a
human-in-the-loop approval step before it "buys" a stock.

## Features

- **Tool-using agent** (LangGraph `StateGraph` + `ToolNode`):
  - Web search (Tavily)
  - Calculator
  - Stock quotes (Alpha Vantage)
  - Current weather (OpenWeather)
  - PDF question answering (RAG with FAISS)
- **Human-in-the-loop**: the `purchase_stock` tool pauses the graph with
  `interrupt()` and waits for an explicit Approve / Reject in the UI.
- **Persistent multi-thread chat**: every conversation is checkpointed in
  SQLite and listed in the sidebar.
- **PDF upload**: attach a PDF in the chat input; it is chunked, embedded
  and indexed into FAISS for the RAG tool.
- **Provider fallback**: uses whichever chat provider has a key and falls
  over to the next one if a provider fails at request time.

## Configuration

The app needs one chat provider key. Everything else is optional: a tool
without its key still loads, and simply tells the user it is not
configured instead of breaking the app.

| Variable | Purpose |
| --- | --- |
| `OPENAI_API_KEY` | OpenAI chat model (default provider when present) |
| `MISTRAL_API_KEY` | Mistral chat model |
| `GOOGLE_API_KEY` | Gemini chat model |
| `XAI_API_KEY` | Grok chat model (OpenAI-compatible) |
| `TAVILY_API_KEY` | Web search tool |
| `OPENWEATHER_API_KEY` | Weather tool |
| `ALPHA_VANTAGE_API_KEY` | Stock quote tool |
| `LLM_PROVIDER` | Optional. Force one provider: `openai`, `mistral`, `gemini`, `grok`, `ollama` or `pollinations`. Leave unset to use whichever key is configured. |

Optional model overrides: `OPENAI_MODEL`, `MISTRAL_MODEL`, `GEMINI_MODEL`,
`GROK_MODEL`, `OLLAMA_MODEL`.

Provider order when `LLM_PROVIDER` is unset: OpenAI, Mistral, Gemini, Grok,
then a local Ollama if one is running. The keyless public "pollinations"
endpoint is only used when `LLM_PROVIDER=pollinations` is set explicitly,
because its anonymous tier is rate limited and rejects tool-calling streams.

Local development can use a `.env` file. On Streamlit Community Cloud the
same keys go in the app's **Secrets**; `backend.py` copies them into the
environment at startup, so no other change is needed.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy

- Streamlit Community Cloud: point it at `app.py`, add the keys above in
  the app Secrets, and reboot.
- Docker: `docker build -f dockerfile .`, then run it exposing port 8501.

## Notes

- Conversations and the PDF index are written to the working directory
  (`chatbot.db`, `faiss_db/`), so they reset when the container restarts.
- Stock purchases are simulated; no brokerage account is involved.
