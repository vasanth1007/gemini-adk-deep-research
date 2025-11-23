# application/pdf_utils.py
from datetime import datetime
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


def generate_pdf_bytes(
    report_text: str,
    title: str = "Drug Discovery Research Report",
) -> bytes:
    """
    Render a plain-text research report into a simple, single-column PDF.

    Args:
        report_text: Full report body (already synthesized text).
        title: Title shown at the top of the PDF.

    Returns:
        Raw PDF bytes.
    """
    # We render into an in‑memory buffer first
    from io import BytesIO

    buffer = BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4

    y = height - 80
    left_margin = 60

    # Title
    c.setFont("Helvetica-Bold", 16)
    c.drawString(left_margin, y, title)
    y -= 40

    # Body
    c.setFont("Helvetica", 11)
    line_height = 14

    for line in report_text.splitlines():
        if y < 60:
            c.showPage()
            y = height - 60
            c.setFont("Helvetica", 11)
        c.drawString(left_margin, y, line)
        y -= line_height

    c.showPage()
    c.save()
    buffer.seek(0)
    return buffer.read()


def write_pdf_to_disk(report_text: str, base_dir: str = "artifacts") -> dict:
    """
    Convenience wrapper used by the ADK tool.

    Creates a timestamped PDF file on disk and returns metadata.

    Returns:
        dict with keys: status, file_path, file_name, created_at
    """
    Path(base_dir).mkdir(parents=True, exist_ok=True)
    timestamp = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
    file_name = f"drug_discovery_report_{timestamp}.pdf"
    file_path = Path(base_dir) / file_name

    pdf_bytes = generate_pdf_bytes(report_text)
    file_path.write_bytes(pdf_bytes)

    return {
        "status": "success",
        "file_path": str(file_path),
        "file_name": file_name,
        "created_at": timestamp,
    }
