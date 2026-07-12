from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool, BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from dotenv import load_dotenv
import aiosqlite
import requests
import asyncio
import threading
import os

load_dotenv()

# Dedicated async loop for backend tasks
_ASYNC_LOOP = asyncio.new_event_loop()
_ASYNC_THREAD = threading.Thread(target=_ASYNC_LOOP.run_forever, daemon=True)
_ASYNC_THREAD.start()


def _submit_async(coro):
    return asyncio.run_coroutine_threadsafe(coro, _ASYNC_LOOP)


def run_async(coro):
    return _submit_async(coro).result()


def submit_async_task(coro):
    """Schedule a coroutine on the backend event loop."""
    return _submit_async(coro)


# -------------------
# 1. LLM
# -------------------
# "openrouter/free" IS a real, valid slug - OpenRouter's own auto-router that
# picks a free model per-request. It's more resilient against free-model
# rotation than pinning one slug, but it also means a different underlying
# model can answer each turn, which caused inconsistent tool-call behavior
# and occasional hallucinated "success" messages in earlier testing.
# For more reliable behavior (important now that a local manim server is
# involved too), consider pinning via .env:
#   OPENROUTER_MODEL=qwen/qwen3-235b-a22b:free
# Always verify on https://openrouter.ai/models that a pinned slug (a) exists,
# (b) supports tool/function calling, and (c) is still free/available.
MODEL_NAME = os.getenv("OPENROUTER_MODEL", "openrouter/free")

llm = ChatOpenAI(
    model=MODEL_NAME,
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

# -------------------
# 2. Tools
# -------------------
search_tool = DuckDuckGoSearchRun(region="us-en")


@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA')
    using Alpha Vantage with API key in the URL.
    """
    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey=C9PE94QUEW9VWGFM"
    r = requests.get(url)
    return r.json()


client = MultiServerMCPClient(
    {
        "expense": {
            "transport": "streamable_http",
            "url": "https://pukarorg.fastmcp.app/mcp",
            "headers": {
                "Authorization": f"Bearer {os.getenv('PUKAR_MCP_API_KEY')}"
            },
        },
        "manim-server": {
            # NOTE: "transport": "stdio" is required for local command-based
            # MCP servers - without it, MultiServerMCPClient may not know how
            # to launch/connect to this server correctly.
            "transport": "stdio",
            "command": "C:\\Users\\pukar\\AppData\\Local\\Programs\\Python\\Python311\\python.exe",
            "args": [
                "C:\\Users\\pukar\\Downloads\\manim-mcp-server\\src\\manim_server.py"
            ],
            "env": {
                "MANIM_EXECUTABLE": "C:\\Users\\pukar\\AppData\\Local\\Programs\\Python\\Python311\\Scripts\\manim.exe"
            },
        },
    }
)


def load_mcp_tools() -> list[BaseTool]:
    try:
        tools = run_async(client.get_tools())
        print(f"[MCP] Loaded {len(tools)} tools: {[t.name for t in tools]}")
        return tools
    except Exception as e:
        import traceback

        print(f"[MCP] Failed to load tools: {e}")
        traceback.print_exc()
        return []


mcp_tools = load_mcp_tools()

tools = [search_tool, get_stock_price, *mcp_tools]

print(f"[SETUP] Model in use: {MODEL_NAME}")
print(f"[SETUP] Total tools bound to LLM: {[t.name for t in tools]}")

llm_with_tools = llm.bind_tools(tools) if tools else llm

# -------------------
# 3. State
# -------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


SYSTEM_PROMPT = SystemMessage(
    content=(
        "You are a friendly, multi-tool AI assistant. For normal "
        "conversation, greetings, or general knowledge questions, just "
        "answer directly and naturally - do not ask for clarification "
        "unless the question is genuinely ambiguous.\n\n"
        "You have access to:\n"
        "- Expense-tracking tools (add_expense, list_expenses, "
        "update_expense, delete_expense, total_spent, monthly_summary, "
        "search_expenses, get_expense, list_categories)\n"
        "- Web search (DuckDuckGo)\n"
        "- Stock price lookup\n"
        "- Manim animation tools (for generating math/visual animations)\n\n"
        "Rules when using ANY tool:\n"
        "- Only report a result, total, or summary AFTER actually calling "
        "the relevant tool. Never invent numbers or outputs from memory.\n"
        "- Only say an action succeeded (expense added/updated/deleted, "
        "animation rendered, etc.) if the tool call actually returned "
        "success. Never fabricate an ID, filename, or confirmation.\n"
        "- If a tool call errors, tell the user plainly instead of making "
        "up a success message.\n"
        "- If the user gives a relative date like 'last Monday' and hasn't "
        "stated today's date, ask for the exact date."
    )
)


# -------------------
# 4. Nodes
# -------------------
async def chat_node(state: ChatState):
    """LLM node that may answer or request a tool call."""
    messages = [SYSTEM_PROMPT] + state["messages"]
    response = await llm_with_tools.ainvoke(messages)
    print(f"[DEBUG] Raw model response: {response!r}")
    return {"messages": [response]}


tool_node = ToolNode(tools) if tools else None

# -------------------
# 5. Checkpointer
# -------------------


async def _init_checkpointer():
    conn = await aiosqlite.connect(database="chatbot.db")
    return AsyncSqliteSaver(conn)


checkpointer = run_async(_init_checkpointer())

# -------------------
# 6. Graph
# -------------------
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")

if tool_node:
    graph.add_node("tools", tool_node)
    graph.add_conditional_edges("chat_node", tools_condition)
    graph.add_edge("tools", "chat_node")
else:
    graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpointer)

# -------------------
# 7. Helper
# -------------------
async def _alist_threads():
    all_threads = set()
    async for checkpoint in checkpointer.alist(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)


def retrieve_all_threads():
    return run_async(_alist_threads())