from langgraph.graph import StateGraph, START
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, SystemMessage, AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mistralai import ChatMistralAI
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
import sqlite3
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_tavily import TavilySearch
from langchain_core.tools import tool
import math
import requests
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
import os
from typing import Any
from langgraph.types import interrupt


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _load_streamlit_secrets_into_env():
    """
    Copy Streamlit secrets into the process environment.

    Streamlit Community Cloud hands secrets to the app through ``st.secrets``
    and not through environment variables, so anything that reads
    ``os.getenv`` would never see them. Real environment variables win, so
    local runs and Docker keep working exactly as before.
    """

    try:
        import streamlit as st

        for key, value in st.secrets.items():

            if isinstance(value, (str, int, float, bool)) and key not in os.environ:
                os.environ[key] = str(value)

    except Exception:
        # Not running under Streamlit, or the app has no secrets configured.
        pass


_load_streamlit_secrets_into_env()
load_dotenv()


# LLM_PROVIDER is optional. Leave it unset to use whichever provider has a
# key, or set it to force one: openai | mistral | gemini | grok | ollama |
# pollinations.
llm_provider = (os.getenv("LLM_PROVIDER") or "").strip().lower()

ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")


def ollama_available(base_url):
    try:
        response = requests.get(f"{base_url}/api/tags", timeout=2)
        return response.ok
    except Exception:
        return False


def _provider_factories():
    """
    Return (name, required_setting, factory) for every provider whose
    credentials are present.
    """

    providers = []

    if os.getenv("OPENAI_API_KEY"):
        providers.append((
            "OpenAI",
            "OPENAI_API_KEY",
            lambda: ChatOpenAI(
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                temperature=0.7,
            ),
        ))

    if os.getenv("MISTRAL_API_KEY"):
        providers.append((
            "Mistral",
            "MISTRAL_API_KEY",
            lambda: ChatMistralAI(
                model=os.getenv("MISTRAL_MODEL", "open-mistral-nemo"),
                temperature=0.7,
            ),
        ))

    # Google's own docs name this key GEMINI_API_KEY, so accept both.
    if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
        providers.append((
            "Gemini",
            "GOOGLE_API_KEY",
            lambda: ChatGoogleGenerativeAI(
                model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
                temperature=0.7,
            ),
        ))

    grok_api_key = os.getenv("XAI_API_KEY") or os.getenv("GROK_API_KEY")

    if grok_api_key:
        providers.append((
            "Grok",
            "XAI_API_KEY",
            lambda: ChatOpenAI(
                model=os.getenv("GROK_MODEL", "grok-4.7"),
                temperature=0.7,
                api_key=grok_api_key,
                base_url=os.getenv("GROK_BASE_URL", "https://api.x.ai/v1"),
            ),
        ))

    # Ollama is a local-only option, so it is probed only when it is asked for.
    if llm_provider == "ollama" or os.getenv("OLLAMA_BASE_URL"):

        if ollama_available(ollama_base_url):
            providers.append((
                "Ollama",
                "OLLAMA_BASE_URL",
                lambda: ChatOllama(
                    model=os.getenv("OLLAMA_MODEL", "qwen2.5:0.5b"),
                    base_url=ollama_base_url,
                    temperature=0.7,
                    keep_alive=-1,
                ),
            ))

    # Keyless public endpoint, opt-in only. Its anonymous tier is rate limited
    # and rejects tool-calling streams, so it must never be an automatic
    # fallback for a deployed app.
    if llm_provider == "pollinations":
        providers.append((
            "Pollinations",
            "POLLINATIONS_MODEL",
            lambda: ChatOpenAI(
                model=os.getenv("POLLINATIONS_MODEL", "openai"),
                api_key="keyless",
                base_url="https://text.pollinations.ai/openai",
                temperature=0.7,
            ),
        ))

    return providers


_PROVIDER_ALIASES = {
    "openai": "OpenAI",
    "mistral": "Mistral",
    "gemini": "Gemini",
    "google": "Gemini",
    "grok": "Grok",
    "xai": "Grok",
    "ollama": "Ollama",
    "pollinations": "Pollinations",
}

_PROVIDER_SETTING = {
    "OpenAI": "OPENAI_API_KEY",
    "Mistral": "MISTRAL_API_KEY",
    "Gemini": "GOOGLE_API_KEY",
    "Grok": "XAI_API_KEY",
    "Ollama": "OLLAMA_BASE_URL",
    "Pollinations": "POLLINATIONS_MODEL",
}


def _select_llms():
    """
    Pick the chat models to use.

    Returns (candidates, config_error) where candidates is an ordered list of
    (name, llm) and config_error is a friendly sentence when nothing usable
    is configured. The first candidate is the one LLM_PROVIDER asked for, or
    the first provider with a key; the rest stay as fallbacks.
    """

    providers = _provider_factories()
    available_names = [name for name, _, _ in providers]

    if llm_provider and llm_provider != "auto":

        requested = _PROVIDER_ALIASES.get(llm_provider, llm_provider.title())

        if requested not in available_names:

            setting = _PROVIDER_SETTING.get(requested, "its API key")

            return [], (
                f"LLM_PROVIDER is set to \"{requested}\" but {setting} is not "
                "configured. Add that key to the app secrets, or remove "
                "LLM_PROVIDER to use whichever provider key is available."
            )

        providers.sort(key=lambda item: 0 if item[0] == requested else 1)

    if not providers:

        return [], (
            "This chatbot has no AI provider configured, so it cannot answer "
            "yet. Add one of OPENAI_API_KEY, MISTRAL_API_KEY or "
            "GOOGLE_API_KEY to the app secrets and reboot the app."
        )

    candidates = []

    for name, _, factory in providers:

        try:
            candidates.append((name, factory()))

        except Exception as error:
            print(
                f"[llm] could not start {name}: {type(error).__name__}: {error}",
                flush=True,
            )

    if not candidates:

        return [], (
            "No AI provider could be started with the configured keys. "
            "Check the API keys in the app secrets."
        )

    return candidates, None


llm_candidates, LLM_CONFIG_ERROR = _select_llms()

LLM_NAMES = [name for name, _ in llm_candidates]


# Embeddings model: local and free, no API key needed, so PDF RAG keeps
# working whichever chat provider is configured.
embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")



def ingest_rag_document(file_path):
    DB_PATH = "faiss_db"
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(DB_PATH)
    


def get_retriever():
    DB_PATH = "faiss_db"
    vector_store = FAISS.load_local(
            folder_path=DB_PATH,
            embeddings=embeddings,
            allow_dangerous_deserialization=True
        )
    
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )

    return retriever




# rag tool

@tool
def rag_tool(query: str) -> str:
    """
    Retrieve relevant information from the PDF document.

    Use this tool when the user asks factual or conceptual questions
    that may be answered using the stored PDF documents.

    Args:
        query: The question or search query used to retrieve PDF content.
    """
    try:
        retriever = get_retriever()
        documents = retriever.invoke(query)
    except Exception:
        return "No PDF has been uploaded yet, or the document index is unavailable."

    if not documents:
        return "No relevant information was found in the PDF."

    formatted_documents = []

    for index, document in enumerate(documents, start=1):
        source = document.metadata.get("source", "Unknown source")
        page = document.metadata.get("page", "Unknown page")

        formatted_documents.append(
            f"Document {index}\n"
            f"Source: {source}\n"
            f"Page: {page}\n"
            f"Content: {document.page_content}"
        )

    return "\n\n".join(formatted_documents)




# Tools

try:
    search_tool = TavilySearch(
        max_results=5,
        topic="general",
        search_depth="advanced"
    )
except Exception:
    # Deployments without a Tavily key still start; the tool explains itself.
    @tool
    def search_tool(query: str) -> str:
        """Search the internet for recent information."""
        return "Web search is unavailable: TAVILY_API_KEY is not configured."


@tool
def calculator(expression: str) -> str:
    """
    Useful for simple math calculations.
    Input should be a valid math expression.
    Example: 2 + 2, math.sqrt(16), 10 * 5
    """

    try:
        allowed = {
            "math": math,
            "abs": abs,
            "round": round,
            "min": min,
            "max": max,
            "sum": sum
        }

        result = eval(expression, {"__builtins__": {}}, allowed)
        return str(result)

    except Exception as e:
        return f"Calculation error: {str(e)}"




@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA')
    using Alpha Vantage. The API key is read from ALPHA_VANTAGE_API_KEY.
    """
    api_key = os.getenv("ALPHA_VANTAGE_API_KEY")

    if not api_key:
        return {
            "status": "error",
            "message": (
                "Stock prices are not configured on this deployment. "
                "Set the ALPHA_VANTAGE_API_KEY secret to enable this tool."
            ),
        }

    try:
        response = requests.get(
            "https://www.alphavantage.co/query",
            params={
                "function": "GLOBAL_QUOTE",
                "symbol": symbol,
                "apikey": api_key,
            },
            timeout=10,
        )
        response.raise_for_status()
        return response.json()

    except requests.RequestException as error:
        return {
            "status": "error",
            "message": f"Could not fetch the stock price: {error}",
        }



@tool
def purchase_stock(symbol: str, quantity: int) -> dict:
    """
    Simulate purchasing a given quantity of a stock symbol.

    HUMAN-IN-THE-LOOP:
    Before confirming the purchase, this tool will interrupt
    and wait for a human decision ("yes" / anything else).
    """
    # This pauses the graph and returns control to the caller
    decision = interrupt(f"Approve buying {quantity} shares of {symbol}? (yes/no)")

    if isinstance(decision, str) and decision.lower() == "yes":
        return {
            "status": "success",
            "message": f"Purchase order placed for {quantity} shares of {symbol}.",
            "symbol": symbol,
            "quantity": quantity,
        }
    
    else:
        return {
            "status": "cancelled",
            "message": f"Purchase of {quantity} shares of {symbol} was declined by human.",
            "symbol": symbol,
            "quantity": quantity,
        }




@tool
def get_current_weather(location: str) -> str:
    """
    Get the current real-time weather for a given city or location.

    Args:
        location: City or location name, for example:
                  "Dhaka", "London, UK", or "New York, US".

    Returns:
        A formatted current weather report.
    """

    api_key = os.getenv("OPENWEATHER_API_KEY")

    if not api_key:
        return (
            "Weather API key is missing. "
            "Set the OPENWEATHER_API_KEY environment variable."
        )

    try:
        # Step 1: Convert the location name into latitude and longitude
        geocoding_url = "https://api.openweathermap.org/geo/1.0/direct"

        geocoding_params = {
            "q": location,
            "limit": 1,
            "appid": api_key,
        }

        geo_response = requests.get(
            geocoding_url,
            params=geocoding_params,
            timeout=10,
        )
        geo_response.raise_for_status()

        locations: list[dict[str, Any]] = geo_response.json()

        if not locations:
            return f"Could not find the location: {location}"

        latitude = locations[0]["lat"]
        longitude = locations[0]["lon"]
        resolved_name = locations[0].get("name", location)
        country = locations[0].get("country", "")
        state = locations[0].get("state", "")

        # Step 2: Get current weather using latitude and longitude
        weather_url = "https://api.openweathermap.org/data/2.5/weather"

        weather_params = {
            "lat": latitude,
            "lon": longitude,
            "appid": api_key,
            "units": "metric",
        }

        weather_response = requests.get(
            weather_url,
            params=weather_params,
            timeout=10,
        )
        weather_response.raise_for_status()

        weather_data = weather_response.json()

        temperature = weather_data["main"]["temp"]
        feels_like = weather_data["main"]["feels_like"]
        humidity = weather_data["main"]["humidity"]
        pressure = weather_data["main"]["pressure"]
        description = weather_data["weather"][0]["description"]
        wind_speed = weather_data.get("wind", {}).get("speed", "N/A")
        visibility_meters = weather_data.get("visibility")

        visibility_km = (
            round(visibility_meters / 1000, 1)
            if visibility_meters is not None
            else "N/A"
        )

        location_parts = [resolved_name]

        if state:
            location_parts.append(state)

        if country:
            location_parts.append(country)

        display_location = ", ".join(location_parts)

        return (
            f"Current weather in {display_location}:\n"
            f"- Condition: {description.title()}\n"
            f"- Temperature: {temperature}°C\n"
            f"- Feels like: {feels_like}°C\n"
            f"- Humidity: {humidity}%\n"
            f"- Pressure: {pressure} hPa\n"
            f"- Wind speed: {wind_speed} m/s\n"
            f"- Visibility: {visibility_km} km"
        )

    except requests.Timeout:
        return "The weather service request timed out. Please try again."

    except requests.HTTPError as error:
        status_code = error.response.status_code if error.response else "unknown"

        if status_code == 401:
            return "The OpenWeather API key is invalid or inactive."

        return f"Weather API returned an HTTP error: {status_code}"

    except requests.RequestException as error:
        return f"Could not connect to the weather service: {error}"

    except (KeyError, TypeError, ValueError) as error:
        return f"Unexpected weather API response: {error}"
    


# Make tool list
tools = [search_tool,calculator, get_stock_price,get_current_weather, rag_tool, purchase_stock]

# Make every candidate LLM tool-aware
llm_with_tools_candidates = [
    (name, candidate.bind_tools(tools))
    for name, candidate in llm_candidates
]




# State
class ChatState(TypedDict):

    messages: Annotated[list[BaseMessage], add_messages]



# Nodes 1
def chat_node(state: ChatState):
    """LLM node that can answer directly or call an appropriate tool."""

    system_message = SystemMessage(
        content=(
            "You are a helpful Agentic Chatbot with access to several tools.\n\n"

            "Tool usage instructions:\n"
            "- Use `rag_tool` for questions about the uploaded PDF or document. "
            "Always retrieve relevant document content before answering PDF-related questions.\n"
            "- Use `search_tool` for current events, recent information, or information "
            "that requires an internet search.\n"
            "- Use `calculator` for mathematical calculations. Do not calculate complex "
            "expressions manually when the calculator is available.\n"
            "- Use `get_stock_price` when the user asks for the current price of a stock.\n"
            "- Use `purchase_stock` when the user wants to purchase a stock.\n"
            "- Use `get_current_weather` when the user asks about current weather for a location.\n\n"

            "Answer general questions directly when no tool is required. "
            "Do not invent information from the uploaded document. "
            "If the user asks about a PDF but no document is available, ask them to upload a PDF. "
            "After receiving a tool result, provide a clear and helpful final answer."
        )
    )

    messages = [
        system_message,
        *state["messages"]
    ]

    if not llm_with_tools_candidates:

        return {
            "messages": [
                AIMessage(
                    content=(
                        LLM_CONFIG_ERROR
                        or "The chatbot is not configured with an AI provider yet."
                    )
                )
            ]
        }

    failures = []

    for provider_name, llm_with_tools in llm_with_tools_candidates:

        try:
            response = llm_with_tools.invoke(messages)
            return {"messages": [response]}

        except Exception as error:
            # Wrong model name, expired key, no credit, provider outage.
            # Log it for the app logs and try the next provider.
            print(
                f"[chat_node] {provider_name} failed: "
                f"{type(error).__name__}: {error}",
                flush=True,
            )
            failures.append(f"{provider_name}: {type(error).__name__}")

    return {
        "messages": [
            AIMessage(
                content=(
                    "Sorry, I could not get a reply from the AI provider just "
                    f"now ({'; '.join(failures)}). Please try again in a moment. "
                    "If this keeps happening, the API key needs to be checked."
                )
            )
        ]
    }




# Nodes 2 - tool node
tool_node = ToolNode(tools)



# Checkpointer
conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
checkpoint = SqliteSaver(conn)



# graph
graph = StateGraph(ChatState)

# add nodes
graph.add_node('chat_node', chat_node)
graph.add_node('tools', tool_node)

#add edges
graph.add_edge(START, 'chat_node')
graph.add_conditional_edges("chat_node",tools_condition)
graph.add_edge('tools', 'chat_node')

chatbot = graph.compile(checkpointer=checkpoint)



# Helper functions for Streamlit frontend
def get_all_threads():
    all_threads = set()
    for ckpt in checkpoint.list(None):
        all_threads.add(ckpt.config['configurable']['thread_id'])

    return list(all_threads)
