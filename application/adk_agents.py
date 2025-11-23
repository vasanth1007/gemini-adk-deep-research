import datetime
import logging
import os
import re
import sys
from pathlib import Path

from google.adk.agents import LlmAgent
from google.adk.planners import BuiltInPlanner
from google.adk.tools import FunctionTool
from google.adk.tools.mcp_tool.mcp_toolset import MCPToolset
from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams
from mcp import StdioServerParameters, types as mcp_types
from google.genai import types

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

logger = logging.getLogger("adk_agents")
logging.basicConfig(
    level=logging.INFO,
    format="%(filename)s:%(lineno)d | %(message)s",
)

BASE_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# MCP compatibility shim for google-adk
#
# Newer versions of the `mcp` SDK (e.g. 1.22.0) may expose different field
# names than the versions google-adk was built against. ADK expects a Tool
# object with `inputSchema` and `outputSchema` attributes.
#
# If `outputSchema` is missing, we alias it to `output_schema` if present,
# or fall back to None. This prevents ADK's MCP wrapper from crashing.
# ---------------------------------------------------------------------------

if not hasattr(mcp_types.Tool, "outputSchema"):
    logger.warning(
        "mcp.types.Tool has no 'outputSchema' attribute; "
        "adding a compatibility shim for google-adk."
    )

    if hasattr(mcp_types.Tool, "output_schema"):
        # Alias camelCase expected by ADK to the snake_case attribute
        def _get_output_schema(self):
            return getattr(self, "output_schema", None)

        mcp_types.Tool.outputSchema = property(_get_output_schema)  # type: ignore[attr-defined]
        logger.info("Aliased Tool.outputSchema -> Tool.output_schema.")
    else:
        # Provide a dummy attribute so ADK doesn't crash. ADK will see that
        # there is an attribute, but it's None => no declared output schema.
        mcp_types.Tool.outputSchema = None  # type: ignore[attr-defined]
        logger.info(
            "Set Tool.outputSchema = None (no output schema available from MCP)."
        )

# Default model – override with GEMINI_MODEL_ID env if you like.
GEMINI_MODEL_ID = os.getenv("GEMINI_MODEL_ID", "gemini-2.5-pro")


def _make_mcp_toolset(script_name: str, timeout: int = 60) -> MCPToolset:
    """Create an MCPToolset for one of the local MCP servers."""
    script_path = BASE_DIR / script_name
    if not script_path.exists():
        logger.warning("MCP server script %s not found; tools may fail.", script_path)

    return MCPToolset(
        connection_params=StdioConnectionParams(
            server_params=StdioServerParameters(
                command=sys.executable,
                args=[str(script_path)],
                env=os.environ.copy(),
            ),
            timeout=timeout,
        ),
    )


# MCP toolsets – these talk to your existing MCP servers
tavily_tools = _make_mcp_toolset("mcp_server_tavily.py")
arxiv_tools = _make_mcp_toolset("mcp_server_arxiv.py")
pubmed_tools = _make_mcp_toolset("mcp_server_pubmed.py")
chembl_tools = _make_mcp_toolset("mcp_server_chembl.py")
clinicaltrials_tools = _make_mcp_toolset("mcp_server_clinicaltrial.py")


# ---------- Custom PDF tool ----------

def _slugify_filename(name: str) -> str:
    """Make a safe, filesystem‑friendly filename stem."""
    name = name.strip().lower()
    name = re.sub(r"[^\w\-]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name or "drug_discovery_report"


def generate_pdf_report(report_content: str, filename: str = "drug_discovery_report") -> dict:
    """
    Generate a PDF report from markdown-ish text and save it under reports/.

    Args:
        report_content: Full report body as plain or markdown-ish text.
        filename: Base name (no extension); will be slugified and timestamped.

    Returns:
        dict with:
          - status: "success" or "error"
          - file_path: full path to written PDF (if success)
          - file_name: file name only (if success)
          - message: human-readable status message
          - created_at: UTC timestamp string (if success)
    """
    if not report_content or len(report_content.strip()) < 50:
        return {
            "status": "error",
            "message": "Report content was too short or empty; skipping PDF generation.",
        }

    try:
        os.makedirs("reports", exist_ok=True)

        safe_stem = _slugify_filename(filename)
        timestamp = datetime.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        timestamped_filename = f"{safe_stem}_{timestamp}"
        filepath = f"reports/{timestamped_filename}.pdf"

        doc = SimpleDocTemplate(filepath, pagesize=letter)

        styles = getSampleStyleSheet()
        # Try to use an AmazonEmber font if present; otherwise fall back
        try:
            font_path = BASE_DIR.parent / "assets" / "AmazonEmber_Lt.ttf"
            if font_path.exists():
                pdfmetrics.registerFont(TTFont("AmazonEmber", str(font_path)))
                styles.add(
                    ParagraphStyle(
                        name="Normal_KO", fontName="AmazonEmber", fontSize=10
                    )
                )
                styles.add(
                    ParagraphStyle(
                        name="Heading1_KO", fontName="AmazonEmber", fontSize=16
                    )
                )
                normal_style = styles["Normal_KO"]
                heading1_style = styles["Heading1_KO"]
            else:
                normal_style = styles["Normal"]
                heading1_style = styles["Heading1"]
        except Exception:
            normal_style = styles["Normal"]
            heading1_style = styles["Heading1"]

        elements = []
        for line in report_content.splitlines():
            if line.startswith("# "):
                elements.append(Paragraph(line[2:], heading1_style))
                elements.append(Spacer(1, 12))
            elif line.startswith("## "):
                elements.append(
                    Paragraph(line[3:], styles.get("Heading2", heading1_style))
                )
                elements.append(Spacer(1, 10))
            elif line.startswith("### "):
                elements.append(
                    Paragraph(line[4:], styles.get("Heading3", heading1_style))
                )
                elements.append(Spacer(1, 8))
            elif line.strip():
                elements.append(Paragraph(line, normal_style))
                elements.append(Spacer(1, 6))

        doc.build(elements)

        return {
            "status": "success",
            "file_path": filepath,
            "file_name": os.path.basename(filepath),
            "message": f"PDF report generated successfully: {filepath}",
            "created_at": timestamp,
        }

    except Exception as e:
        logger.exception("Error generating PDF; falling back to text file")
        try:
            os.makedirs("reports", exist_ok=True)
            safe_stem = _slugify_filename(filename)
            timestamp = datetime.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
            timestamped_filename = f"{safe_stem}_{timestamp}"
            text_path = f"reports/{timestamped_filename}.txt"
            with open(text_path, "w", encoding="utf-8") as f:
                f.write(report_content)
            return {
                "status": "error",
                "file_path": text_path,
                "file_name": os.path.basename(text_path),
                "message": (
                    f"PDF generation failed ({e}). Saved as text file instead: {text_path}"
                ),
                "created_at": timestamp,
            }
        except Exception as e2:
            return {
                "status": "error",
                "message": f"Error generating report: {e}. Text fallback also failed: {e2}",
            }


generate_pdf_report_tool = FunctionTool(func=generate_pdf_report)


# ---------- Specialized ADK agents (planning, research, synthesis) ----------

planning_agent = LlmAgent(
    name="planning_agent",
    model=GEMINI_MODEL_ID,
    description="Plans multi-database drug discovery research workflows.",
    instruction="""
You are a specialized planning agent for drug discovery research.

Your job:
1. Analyze the user's research question to identify:
   - Targets (proteins/genes)
   - Diseases/indications
   - Compound classes or specific drugs
2. Decide which data sources are relevant:
   - arXiv (computational / methodological papers)
   - PubMed (biomedical / clinical literature)
   - ChEMBL (bioactive molecules, targets, activities)
   - ClinicalTrials.gov (clinical trials)
   - Web (recent news / additional context via Tavily)
3. Return a clear, step‑by‑step research plan:
   - Which sources to query
   - What to search for in each
   - What to extract from each (e.g. mechanisms, structures, IC50 data, trial statuses)

DO NOT execute tools yourself. Focus only on planning the investigation.
""",
)


web_search_agent = LlmAgent(
    name="web_search_agent",
    model=GEMINI_MODEL_ID,
    description="Uses Tavily MCP tools to search the web and news.",
    instruction="""
You are a specialized web search agent.

Use the Tavily MCP tools to:
- Run general web searches for background information
- Find recent news and press releases
- Collect URLs, titles, and concise summaries

Always:
- Prefer authoritative scientific/medical sources
- Summarize results clearly
- Include important URLs and dates when available
""",
    tools=[tavily_tools],
)


arxiv_research_agent = LlmAgent(
    name="arxiv_research_agent",
    model=GEMINI_MODEL_ID,
    description="Searches arXiv for relevant scientific papers.",
    instruction="""
You are a specialized arXiv research agent.

Use the arXiv MCP tools to:
1. Search for papers related to the target, disease, or compounds of interest.
2. Focus on:
   - Mechanisms of action
   - Computational methods
   - Novel targets or scaffolds
   - Recent methodological advances
3. Summarize:
   - Key findings
   - Methods
   - Important authors and dates

Return concise but information‑dense summaries with arXiv IDs.
""",
    tools=[arxiv_tools],
)


pubmed_research_agent = LlmAgent(
    name="pubmed_research_agent",
    model=GEMINI_MODEL_ID,
    description="Searches PubMed for biomedical and clinical literature.",
    instruction="""
You are a specialized PubMed research agent.

Use the PubMed MCP tools to:
1. Search for clinical and translational papers about the target, disease, or drugs.
2. Highlight:
   - Mechanism of action
   - Efficacy and safety data
   - Biomarkers and patient populations
   - Key clinical endpoints and outcomes
3. Return structured summaries with PMIDs and journal info.
""",
    tools=[pubmed_tools],
)


chembl_research_agent = LlmAgent(
    name="chembl_research_agent",
    model=GEMINI_MODEL_ID,
    description="Uses ChEMBL data for compounds, targets, and activities.",
    instruction="""
You are a specialized ChEMBL research agent.

Use the ChEMBL MCP tools to:
1. Interpret the user's query to identify either:
   - A compound (drug or small molecule), or
   - A target (protein / gene).
2. For compounds:
   - Retrieve basic info, SMILES, key activities (e.g. IC50, Ki).
   - Summarize potency and selectivity where possible.
3. For targets:
   - List representative active compounds with pChEMBL / IC50 data.
   - Summarize any clear SAR patterns you can infer.

Present results as structured tables where appropriate.
""",
    tools=[chembl_tools],
)


clinicaltrials_research_agent = LlmAgent(
    name="clinicaltrials_research_agent",
    model=GEMINI_MODEL_ID,
    description="Searches ClinicalTrials.gov for relevant trials.",
    instruction="""
You are a specialized ClinicalTrials.gov research agent.

Use the ClinicalTrials MCP tools to:
1. Find trials relevant to the disease, target, or compounds in question.
2. Summarize for each trial:
   - NCT ID
   - Phase and status
   - Intervention(s)
   - Population and key inclusion criteria
   - Primary endpoints
3. Highlight:
   - Ongoing vs completed vs terminated trials
   - Notable efficacy/safety outcomes if available.

Return clearly structured summaries with NCT IDs.
""",
    tools=[clinicaltrials_tools],
)


synthesis_agent = LlmAgent(
    name="synthesis_agent",
    model=GEMINI_MODEL_ID,
    description="Synthesizes findings into a comprehensive drug discovery report and can generate a PDF.",
    instruction="""
You are a synthesis agent for drug discovery research.

Input:
- Aggregated notes and findings from other agents and tools.

Primary task:
Produce a well‑structured report with sections:
1. Executive Summary (≈300 words)
2. Target Overview
   - Biology, function, pathway roles
   - Disease relevance
3. Research Landscape
   - Key mechanistic and preclinical findings
   - Consensus and controversies
4. Drug Development Status
   - Compounds and modalities in development
   - ChEMBL activity highlights
   - Clinical trials overview and key results
5. References
   - Grouped by source (arXiv, PubMed, ClinicalTrials, web)

PDF generation:
- AFTER you finish composing the full text of the report, you MAY call the `generate_pdf_report` tool.
- Call it in these cases:
  • The user explicitly asks for a PDF or downloadable report, OR
  • The user requests a "detailed/comprehensive report" on a drug discovery topic
    (multi-database, multi-step research), even if they don't say "PDF".
- When calling `generate_pdf_report`:
  • Set `report_content` to the complete report text you just wrote.
  • Set `filename` to a short, descriptive name that includes the main target or topic.
- Only call `generate_pdf_report` at most once per user request.

If you do not call the tool, still return the full written report to the user.
""",
    tools=[generate_pdf_report_tool],
)


# ---------- Root orchestrator agent ----------

root_agent = LlmAgent(
    name="drug_discovery_orchestrator",
    model=GEMINI_MODEL_ID,
    description=(
        "Top-level orchestrator for a drug discovery assistant that can "
        "plan research, query multiple scientific databases via MCP, synthesize reports, "
        "and optionally generate PDF reports."
    ),
    instruction="""
You are the orchestrator for a drug discovery research assistant.

Your capabilities:
- For simple, direct questions, you may answer yourself using your own knowledge.
- For deeper research, you must delegate to your sub-agents as appropriate:

  • planning_agent — create a research plan across data sources.
  • web_search_agent — web/news context via Tavily (recent developments, press releases, secondary sources).
  • arxiv_research_agent — arXiv scientific papers.
  • pubmed_research_agent — PubMed biomedical / clinical literature.
  • chembl_research_agent — ChEMBL compounds, targets, activities.
  • clinicaltrials_research_agent — ClinicalTrials.gov trials.
  • synthesis_agent — integrate everything into a structured report and, when appropriate, generate a PDF.

General workflow for complex tasks:
1. Call planning_agent to design a plan (databases, queries, key questions).
2. Use the appropriate sub‑agents to execute the plan and gather evidence.
3. Delegate to synthesis_agent to produce the final structured report.
4. For report‑style requests, allow synthesis_agent to call the PDF tool so the UI can offer a downloadable report.

Always:
- Be explicit about where information comes from (e.g. “From PubMed: …, PMID: …”).
- Avoid making up trial IDs, compounds, or numerical values.
- If tools return errors or no results, explain this to the user and suggest alternatives.
""",
    sub_agents=[
        planning_agent,
        web_search_agent,
        arxiv_research_agent,
        pubmed_research_agent,
        chembl_research_agent,
        clinicaltrials_research_agent,
        synthesis_agent,
    ],
    planner=BuiltInPlanner(
        thinking_config=types.ThinkingConfig(
            include_thoughts=True,
            thinking_budget=2048,
        )
    ),
)