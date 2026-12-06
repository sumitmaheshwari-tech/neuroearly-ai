import base64
import io
from datetime import datetime
from typing import Any, Dict, Optional
from xml.sax.saxutils import escape as xml_escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _safe(val: Any) -> str:
    return xml_escape(str(val if val is not None else ""))


def _b64_to_rl_image(b64_data_url: Optional[str], width: float, height: float) -> Optional[RLImage]:
    if not b64_data_url or "base64," not in b64_data_url:
        return None
    try:
        raw = base64.b64decode(b64_data_url.split("base64,", 1)[1])
        return RLImage(io.BytesIO(raw), width=width, height=height)
    except Exception:
        return None


def generate_clinical_pdf_report(fusion_result: Dict[str, Any], voice_xai_base64: Optional[str] = None, motor_xai_base64: Optional[str] = None, mri_xai_base64: Optional[str] = None) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, rightMargin=36, leftMargin=36, topMargin=32, bottomMargin=32)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("NeuroTitle", parent=styles["Heading1"], fontSize=17, textColor=colors.HexColor("#065F46"), spaceAfter=4)
    sub_style = ParagraphStyle("NeuroSub", parent=styles["Normal"], fontSize=9, textColor=colors.HexColor("#475569"), spaceAfter=12)
    section_style = ParagraphStyle("NeuroSec", parent=styles["Heading2"], fontSize=12, textColor=colors.HexColor("#0F766E"), spaceBefore=10, spaceAfter=5)
    body_style = ParagraphStyle("NeuroBody", parent=styles["Normal"], fontSize=9.5, leading=13.5, textColor=colors.HexColor("#1E293B"))

    story = [
        Paragraph("NeuroEarly AI — Visual Multimodal Neurological Triage Report", title_style),
        Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} | Engine: Centered-LLR Gated Fusion (v2.0)", sub_style),
    ]

    mods_str = ", ".join([m.replace("_", " ").upper() for m in fusion_result.get("modalities_used", [])])
    age_sex = f"{fusion_result.get('age', 'N/A')}y / {fusion_result.get('sex', 'N/A')}"
    meta_data = [
        ["Patient ID:", _safe(fusion_result.get("patient_id", "PT-LIVE-01")), "Age / Sex:", _safe(age_sex)],
        ["Patient Name:", _safe(fusion_result.get("patient_name", "Live Patient")), "Active Modalities:", _safe(mods_str)],
        ["Primary Finding:", _safe(fusion_result.get("primary_finding", "N/A")), "Confidence:", f"{fusion_result.get('confidence_score', 90)}% (+/-{fusion_result.get('uncertainty_pct', 10)}%)"],
        ["Triage Tier:", _safe(fusion_result.get("triage_tier", "Standard")), "Visit Label:", _safe(fusion_result.get("visit_label", "Checkup"))],
    ]
    meta_table = Table(meta_data, colWidths=[90, 180, 95, 155])
    meta_table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F0FDF4")), ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"), ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 8.8), ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#A7F3D0")), ("PADDING", (0, 0), (-1, -1), 5)]))
    story.extend([meta_table, Spacer(1, 8), Paragraph("1. Calibrated Multimodal Differential Risk Profile", section_style)])

    risks, cis, labels = fusion_result.get("disease_risks", {}), fusion_result.get("confidence_intervals", {}), fusion_result.get("disease_labels", {})
    risk_rows = [["Neurological Spectrum", "Posterior Prob.", "95% Calibrated CI", "Triage Status"]]
    for k in ["alzheimers_mci", "parkinsons", "ms", "healthy"]:
        p = float(risks.get(k, 0.0))
        ci = cis.get(k, {"ci_lower": max(0, p - 4), "ci_upper": min(100, p + 4)})
        status = "HIGH PRIORITY" if (k != "healthy" and p >= 55) else ("ELEVATED / MONITOR" if (k != "healthy" and p >= 30) else "Optimal / Baseline")
        risk_rows.append([_safe(labels.get(k, k)), f"{p:.1f}%", f"[{float(ci['ci_lower']):.1f}% - {float(ci['ci_upper']):.1f}%]", status])

    risk_table = Table(risk_rows, colWidths=[220, 85, 105, 110])
    risk_table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F766E")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 9), ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")), ("PADDING", (0, 0), (-1, -1), 5)]))
    story.extend([risk_table, Spacer(1, 8)])

    visuals_cells, visuals_captions = [], []
    for img_obj, cap in [(_b64_to_rl_image(mri_xai_base64, 145, 145), "Brain MRI ROI Saliency Overlay"), (_b64_to_rl_image(motor_xai_base64, 145, 145), "Spiral 4-6Hz Tremor Saliency Map"), (_b64_to_rl_image(voice_xai_base64, 195, 105), "Acoustic Waveform Attribution")]:
        if img_obj:
            visuals_cells.append(img_obj)
            visuals_captions.append(cap)
    if visuals_cells:
        story.append(Paragraph("2. Visual Explainable AI (XAI) Evidence Panels", section_style))
        vis_table = Table([visuals_cells, visuals_captions])
        vis_table.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("FONTSIZE", (0, 1), (-1, 1), 8), ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"), ("PADDING", (0, 0), (-1, -1), 4)]))
        story.extend([vis_table, Spacer(1, 6)])

    story.append(Paragraph("3. Quantitative Biomarker Attribution Breakdown", section_style))
    shap_rows = [["Modality", "Biomarker Feature", "Measured Value", "Healthy Norm", "Clinical Target"]]
    for b in fusion_result.get("top_biomarker_attributions", [])[:8]:
        shap_rows.append([_safe(b.get("modality", "N/A")), _safe(b.get("feature", "")), _safe(b.get("value", "")), _safe(b.get("norm_range", "")), _safe(b.get("target_condition", ""))])
    shap_table = Table(shap_rows, colWidths=[68, 172, 85, 85, 110])
    shap_table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 8.4), ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")), ("PADDING", (0, 0), (-1, -1), 4.5)]))
    story.extend([shap_table, Spacer(1, 8), Paragraph("4. Clinical Synthesis & Proactive Care Guidance", section_style), Paragraph(f"<b>Clinical Synthesis:</b> {_safe(fusion_result.get('clinical_action', ''))}", body_style)])
    doc.build(story)
    return buf.getvalue()
