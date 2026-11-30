import io
from datetime import datetime
from typing import Any, Dict

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def generate_clinical_pdf_report(fusion_result: Dict[str, Any]) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("NeuroTitle", parent=styles["Heading1"], fontSize=18, textColor=colors.HexColor("#0F172A"), spaceAfter=4)
    sub_style = ParagraphStyle("NeuroSub", parent=styles["Normal"], fontSize=9.5, textColor=colors.HexColor("#475569"), spaceAfter=14)
    section_style = ParagraphStyle("NeuroSec", parent=styles["Heading2"], fontSize=12.5, textColor=colors.HexColor("#1E3A8A"), spaceBefore=12, spaceAfter=6)
    body_style = ParagraphStyle("NeuroBody", parent=styles["Normal"], fontSize=10, leading=14, textColor=colors.HexColor("#1E293B"))

    story = []
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    story.append(Paragraph("NeuroEarly AI — Multimodal Early Neurological Triage Report", title_style))
    story.append(Paragraph(f"Generated: {now_str} | Engine: Calibrated Gated Multimodal Fusion (v1.0)", sub_style))

    mods_str = ", ".join([m.upper() for m in fusion_result.get("modalities_used", [])])
    meta_data = [
        ["Patient ID:", fusion_result.get("patient_id", "PT-LIVE-01"), "Visit Label:", fusion_result.get("visit_label", "Baseline")],
        ["Patient Name:", fusion_result.get("patient_name", "Live Screening Patient"), "Active Modalities:", mods_str],
        ["Primary Finding:", fusion_result.get("primary_finding", "N/A"), "Confidence:", f"{fusion_result.get('confidence_score', 90)}% (+/-{fusion_result.get('uncertainty_pct', 10)}%)"],
        ["Triage Tier:", fusion_result.get("triage_tier", "Standard"), "", ""],
    ]
    meta_table = Table(meta_data, colWidths=[95, 175, 95, 155])
    meta_table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")), ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")), ("PADDING", (0, 0), (-1, -1), 6)]))
    story.append(meta_table)
    story.append(Spacer(1, 10))

    story.append(Paragraph("1. Calibrated Multimodal Differential Risk Profile", section_style))
    risks = fusion_result.get("disease_risks", {})
    cis = fusion_result.get("confidence_intervals", {})
    labels = fusion_result.get("disease_labels", {})

    risk_rows = [["Neurological Spectrum", "Posterior Probability", "95% Calibrated CI"]]
    for k in ["alzheimers_mci", "parkinsons", "ms", "healthy"]:
        p = risks.get(k, 0.0)
        ci = cis.get(k, {"ci_lower": max(0, p - 4), "ci_upper": min(100, p + 4)})
        risk_rows.append([labels.get(k, k), f"{p:.1f}%", f"[{ci['ci_lower']:.1f}% - {ci['ci_upper']:.1f}%]"])

    risk_table = Table(risk_rows, colWidths=[260, 120, 140])
    risk_table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")), ("PADDING", (0, 0), (-1, -1), 6)]))
    story.append(risk_table)
    story.append(Spacer(1, 10))

    story.append(Paragraph("2. Clinical Synthesis & Next Step", section_style))
    story.append(Paragraph(f"<b>Clinical Synthesis:</b> {fusion_result.get('clinical_action', '')}", body_style))
    doc.build(story)
    return buf.getvalue()
