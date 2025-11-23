# application/chat_adk.py
import asyncio
import logging

import streamlit as st
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from adk_agents import root_agent

logging.basicConfig(
    level=logging.INFO,
    format="%(filename)s:%(lineno)d | %(message)s",
)
logger = logging.getLogger("chat_adk")

APP_NAME = "drug_discovery_agent"
USER_ID = "streamlit_user"

# ADK session service and runner
_session_service = InMemorySessionService()
_runner = Runner(agent=root_agent, app_name=APP_NAME, session_service=_session_service)

# These globals are referenced by app.py; keep them for compatibility
references = []
image_url = []


def update(modelName: str, reasoningMode: str) -> None:
    """Compatibility shim for the old Strands-based UI."""
    logger.info(
        "ADK chat.update called (modelName=%s, reasoningMode=%s) – "
        "ADK root_agent always uses GEMINI_MODEL_ID from env.",
        modelName,
        reasoningMode,
    )


def initiate() -> None:
    """Called when the user presses 'Reset Conversation'."""
    logger.info("ADK initiate() called – will start a fresh session on next message.")
    clear_chat_history()


def clear_chat_history() -> None:
    """Reset the Streamlit-side session id; ADK will create a new session automatically."""
    if "adk_session_id" in st.session_state:
        del st.session_state["adk_session_id"]
    logger.info("Cleared ADK session id in Streamlit session_state.")


async def _ensure_session_id() -> str:
    """Create or fetch an ADK session id tied to the current Streamlit session."""
    if "adk_session_id" in st.session_state:
        session_id = st.session_state["adk_session_id"]
        session = await _session_service.get_session(
            app_name=APP_NAME,
            user_id=USER_ID,
            session_id=session_id,
        )
        if session is not None:
            return session.id

    # Create new session
    session = await _session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
    )
    st.session_state["adk_session_id"] = session.id
    logger.info("Created new ADK session: %s", session.id)
    return session.id


def run_multi_agent_system(question: str, history_mode: str, st_module) -> str:
    """
    Main entry point used by application/app.py.

    Args:
        question: User's input string.
        history_mode: Kept for backward compatibility (unused here).
        st_module: Streamlit module instance passed by app.py.

    Returns:
        Full assistant response as a string.
    """
    # Where we stream the assistant's text
    message_placeholder = st_module.empty()
    # Where we place a PDF download button (if generated)
    pdf_placeholder = st_module.empty()

    async def _run_once() -> str:
        full_response = ""
        pdf_info = None

        try:
            session_id = await _ensure_session_id()

            user_content = types.Content(
                role="user",
                parts=[types.Part(text=question)],
            )

            # Status panel showing per-step progress
            # We create it inside the async function so we can update it as we go.
            with st_module.status(
                "Running multi-agent drug discovery workflow…", expanded=True
            ) as status:

                status.write("Step 1 – Sending query to orchestrator agent…")

                # Runner.run(...) is synchronous and yields google.adk.events.Event objects.
                events = _runner.run(
                    user_id=USER_ID,
                    session_id=session_id,
                    new_message=user_content,
                )

                for event in events:
                    # --- 1) Show tool calls as 'steps' in the status panel ---
                    try:
                        calls = event.get_function_calls() or []
                    except Exception:
                        calls = []

                    for call in calls:
                        tool_name = getattr(call, "name", "") or ""
                        name_lower = tool_name.lower()

                        if "planning_agent" in name_lower:
                            status.write("Step 2 – Planning research workflow (planning_agent)…")
                        elif "tavily" in name_lower or "web_search" in name_lower:
                            status.write("Step 3 – Running web search via Tavily MCP…")
                        elif "arxiv" in name_lower:
                            status.write("Step 3 – Querying arXiv via MCP…")
                        elif "pubmed" in name_lower:
                            status.write("Step 3 – Querying PubMed via MCP…")
                        elif "chembl" in name_lower:
                            status.write("Step 3 – Querying ChEMBL via MCP…")
                        elif "clinical" in name_lower:
                            status.write("Step 3 – Querying ClinicalTrials.gov via MCP…")
                        elif "generate_pdf_report" in name_lower:
                            status.write("Step 4 – Generating PDF report…")
                        else:
                            status.write(f"Calling tool: {tool_name}")

                    # --- 2) Capture tool responses (especially generate_pdf_report) ---
                    try:
                        responses = event.get_function_responses() or []
                    except Exception:
                        responses = []

                    for resp in responses:
                        resp_name = getattr(resp, "name", "") or ""
                        if resp_name == "generate_pdf_report":
                            pdf_info = getattr(resp, "response", None)
                            if isinstance(pdf_info, dict):
                                if pdf_info.get("status") == "success":
                                    status.write("✅ PDF report generated successfully.")
                                    file_path = pdf_info.get("file_path")
                                    file_name = pdf_info.get(
                                        "file_name", "drug_discovery_report.pdf"
                                    )
                                    if file_path:
                                        try:
                                            with open(file_path, "rb") as f:
                                                pdf_bytes = f.read()
                                            # Show a download button tied to this run
                                            pdf_placeholder.download_button(
                                                "⬇️ Download PDF report",
                                                data=pdf_bytes,
                                                file_name=file_name,
                                                mime="application/pdf",
                                            )
                                        except Exception as e:
                                            status.write(
                                                f"⚠️ Generated PDF, but could not open file for download: {e}"
                                            )
                                    else:
                                        status.write(
                                            "⚠️ PDF tool did not return a file_path."
                                        )
                                else:
                                    status.write(
                                        f"⚠️ PDF generation tool reported an error: "
                                        f"{pdf_info.get('message', pdf_info)}"
                                    )

                    # --- 3) Stream assistant text into the chat placeholder ---
                    if event.content and event.content.parts:
                        chunk = "".join(
                            (part.text or "")
                            for part in event.content.parts
                            if getattr(part, "text", None)
                        )
                        if chunk:
                            full_response += chunk
                            # Re-render the accumulated text so user sees streaming
                            message_placeholder.markdown(full_response)

                    # --- 4) Update status when a final response for this run is reached ---
                    if event.is_final_response():
                        status.update(
                            label="Workflow complete", state="complete", expanded=False
                        )

            # Outside the status context
            if not full_response.strip():
                full_response = "Sorry, I couldn't generate a response."
            return full_response

        except Exception as e:
            logger.exception("Error running ADK agent")
            error_msg = f"Error running agent: {e}"
            message_placeholder.markdown(error_msg)
            return error_msg

    # Run the async helper once
    full_response = asyncio.run(_run_once())

    return full_response
