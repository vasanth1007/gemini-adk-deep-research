# application/app.py

import logging
import sys

# IMPORTANT: must be done before importing ADK/MCP/anything that uses asyncio
if sys.platform.startswith("win"):
    import asyncio

    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import streamlit as st

import chat_adk as chat  # ADK-based chat backend

logging.basicConfig(
    level=logging.INFO,
    format="%(filename)s:%(lineno)d | %(message)s",
    handlers=[logging.StreamHandler(sys.stderr)],
)
logger = logging.getLogger("streamlit")

# ----- Streamlit page config -----
st.set_page_config(
    page_title="Drug Discovery Agent",
    page_icon="💊",
    layout="wide",  # wide layout for a bit more room
    initial_sidebar_state="auto",
    menu_items=None,
)

# ----- Sidebar -----
with st.sidebar:
    st.title("Menu")

    st.markdown(
        """
**Drug Discovery Agent**

Built with:

- Google Agent Development Kit (ADK)
- Gemini (Vertex AI)
- MCP servers for:
  - arXiv
  - PubMed
  - ChEMBL
  - ClinicalTrials.gov
  - Tavily web search

The agent plans multi-step workflows, calls specialized tools, synthesizes results,
and can generate downloadable PDF reports.
"""
    )

    modelName = st.selectbox(
        "🖊️ Choose your model (informational only – ADK uses GEMINI_MODEL_ID)",
        ("Gemini 2.5 Pro (Vertex AI)",),
        index=0,
    )

    reasoningMode = "Disable"  # kept for compatibility with chat.update
    chat.update(modelName, reasoningMode)

    clear_button = st.button("Reset Conversation", key="clear")

# ----- Main title -----
st.title("💊 Drug Discovery Agent")

# ----- Initialize chat state -----
if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.greetings = False

# ----- Handle reset button -----
if clear_button:
    chat.clear_chat_history()  # resets ADK session
    st.session_state.messages = []
    st.session_state.greetings = False
    st.rerun()


# ----- Helper: display history -----
def display_chat_messages():
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if "images" in message:
                for url in message["images"]:
                    logger.info(f"url: {url}")
                    file_name = url[url.rfind("/") + 1 :]
                    st.image(url, caption=file_name, use_container_width=True)
            st.markdown(message["content"])


display_chat_messages()

# ----- Initial greeting -----
if not st.session_state.greetings:
    with st.chat_message("assistant"):
        intro = (
            "Thank you for using the Drug Discovery Agent powered by Gemini, ADK, "
            "and MCP tools.\n\n"
            "I can:\n"
            "- Plan multi-step drug discovery research across PubMed, arXiv, ChEMBL, "
            "  ClinicalTrials.gov, and the web.\n"
            "- Synthesize the findings into a structured report.\n"
            "- Generate a downloadable PDF report for deep research tasks.\n\n"
            "What would you like to explore today?"
        )
        st.markdown(intro)
        st.session_state.messages.append({"role": "assistant", "content": intro})
        st.session_state.greetings = True

# ----- Chat input loop -----
if prompt := st.chat_input("Enter your message."):
    # Show user message
    with st.chat_message("user"):
        st.markdown(prompt)

    st.session_state.messages.append({"role": "user", "content": prompt})

    sanitized_prompt = prompt.replace('"', "").replace("'", "")
    logger.info(f"prompt: {sanitized_prompt}")

    # Get assistant response via ADK
    with st.chat_message("assistant"):
        # These globals are kept for backward compatibility with older code paths
        sessionState = ""  # noqa: F841  # unused but kept for compatibility
        chat.references = []
        chat.image_url = []

        # This call now:
        # - runs the multi-agent workflow
        # - shows a step-by-step status panel (planning, MCP calls, synthesis, PDF)
        # - streams the assistant's text into this chat bubble
        # - adds a PDF download button if generate_pdf_report is called
        response = chat.run_multi_agent_system(sanitized_prompt, "Enable", st)

    # Store only the final assistant text in history.
    # (The status panel and PDF button are ephemeral UI elements for this turn.)
    st.session_state.messages.append({"role": "assistant", "content": response})
