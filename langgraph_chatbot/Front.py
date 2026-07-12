import queue
import uuid
import re
from datetime import datetime

import streamlit as st
from Back import chatbot, retrieve_all_threads, submit_async_task
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

st.set_page_config(page_title="Multi-Tool MCP AI Agent", page_icon="🤖", layout="wide")


# =========================== Utilities ===========================
def generate_thread_id():
    return uuid.uuid4()


def reset_chat():
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []


def add_thread(thread_id):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def load_conversation(thread_id):
    state = chatbot.get_state(config={"configurable": {"thread_id": thread_id}})
    # Check if messages key exists in state values, return empty list if not
    return state.values.get("messages", [])


def thread_label(thread_id):
    """Show a short, readable label instead of a raw UUID, using the first
    user message of that thread when available."""
    try:
        messages = load_conversation(thread_id)
        for msg in messages:
            if isinstance(msg, HumanMessage) and msg.content.strip():
                text = msg.content.strip().replace("\n", " ")
                return text[:32] + ("…" if len(text) > 32 else "")
    except Exception:
        pass
    return f"Chat {str(thread_id)[:8]}"


def clean_content(text: str) -> str:
    """Strip reasoning-token / control-token leakage some free models emit
    (e.g. '<|end|>', '<think>...</think>') before showing to the user."""
    if not text:
        return text
    text = re.sub(r"<\|.*?\|>", "", text)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return text


# ======================= Session Initialization ===================
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

add_thread(st.session_state["thread_id"])

# ============================ Sidebar ============================
st.sidebar.title("🤖 Multi-Tool MCP AI Agent")

if st.sidebar.button("➕ New Chat", use_container_width=True):
    reset_chat()

st.sidebar.header("My Conversations")
for thread_id in st.session_state["chat_threads"][::-1]:
    is_active = thread_id == st.session_state["thread_id"]
    label = ("🟢 " if is_active else "") + thread_label(thread_id)
    if st.sidebar.button(label, key=str(thread_id), use_container_width=True):
        st.session_state["thread_id"] = thread_id
        messages = load_conversation(thread_id)

        temp_messages = []
        for msg in messages:
            role = "user" if isinstance(msg, HumanMessage) else "assistant"
            temp_messages.append({"role": role, "content": msg.content})
        st.session_state["message_history"] = temp_messages
        st.rerun()

with st.sidebar.expander("Available tools"):
    st.markdown(
        "- 🔍 Web search (DuckDuckGo)\n"
        "- 📈 Stock price lookup\n"
        "- 💸 Expense tracker (MCP)\n"
        "- 🎬 Manim animations (MCP)"
    )

# ============================ Main UI ============================

# Render history
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Type here")

if user_input:
    # Show user's message
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    CONFIG = {
        "configurable": {"thread_id": st.session_state["thread_id"]},
        "metadata": {"thread_id": st.session_state["thread_id"]},
        "run_name": "chat_turn",
    }

    # Assistant streaming block
    with st.chat_message("assistant"):
        # Use a mutable holder so the generator can set/modify it
        status_holder = {"box": None}
        stream_error = {"exc": None}

        def ai_only_stream():
            event_queue: queue.Queue = queue.Queue()

            async def run_stream():
                try:
                    async for message_chunk, metadata in chatbot.astream(
                        {"messages": [HumanMessage(content=user_input)]},
                        config=CONFIG,
                        stream_mode="messages",
                    ):
                        event_queue.put((message_chunk, metadata))
                except Exception as exc:
                    event_queue.put(("error", exc))
                finally:
                    event_queue.put(None)

            submit_async_task(run_stream())

            while True:
                item = event_queue.get()
                if item is None:
                    break
                message_chunk, metadata = item
                if message_chunk == "error":
                    # Surface the error in the chat instead of crashing the app
                    stream_error["exc"] = metadata
                    yield f"\n\n⚠️ Something went wrong: {metadata}"
                    break

                # Lazily create & update the SAME status container when any tool runs
                if isinstance(message_chunk, ToolMessage):
                    tool_name = getattr(message_chunk, "name", "tool")
                    if status_holder["box"] is None:
                        status_holder["box"] = st.status(
                            f"🔧 Using `{tool_name}` …", expanded=True
                        )
                    else:
                        status_holder["box"].update(
                            label=f"🔧 Using `{tool_name}` …",
                            state="running",
                            expanded=True,
                        )

                # Stream ONLY assistant tokens, cleaned of any reasoning/control tokens
                if isinstance(message_chunk, AIMessage):
                    yield clean_content(message_chunk.content)

        ai_message = st.write_stream(ai_only_stream())

        # Finalize the tool status box
        if status_holder["box"] is not None:
            final_state = "error" if stream_error["exc"] else "complete"
            final_label = "❌ Tool failed" if stream_error["exc"] else "✅ Tool finished"
            status_holder["box"].update(
                label=final_label, state=final_state, expanded=False
            )

    # Save assistant message (only if we actually got something back)
    if ai_message:
        st.session_state["message_history"].append(
            {"role": "assistant", "content": ai_message}
        )