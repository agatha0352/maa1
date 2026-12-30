from __future__ import annotations

from io import BytesIO
from datetime import datetime
from typing import Any

import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table


def generate_prediction_pdf(
    patient: dict[str, Any],
    predicted: str,
    probabilities: pd.DataFrame,
    limitations: list[str],
) -> bytes:
    buffer = BytesIO()
    document = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("PPD Screening Research Report", styles["Title"]),
        Paragraph(
            f"Assessment date: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            styles["Normal"],
        ),
        Spacer(1, 12),
        Paragraph(
            "EXPERIMENTAL RESEARCH ONLY. This report is not a diagnosis.",
            styles["Heading2"],
        ),
        Paragraph(
            f"Predicted screening category: {predicted}",
            styles["Heading2"],
        ),
        Paragraph("Category probabilities", styles["Heading2"]),
        Table(
            [["Category", "Probability"]]
            + [
                [str(row["Category"]), f"{float(row['Probability']):.4f}"]
                for _, row in probabilities.iterrows()
            ]
        ),
        Spacer(1, 12),
        Paragraph("Model information", styles["Heading2"]),
        Paragraph(
            "Selected baseline: Random Forest. XGBoost is preserved only as "
            "an experimental comparison.",
            styles["Normal"],
        ),
        Paragraph("Limitations", styles["Heading2"]),
    ]
    story.extend(Paragraph(f"- {item}", styles["Normal"]) for item in limitations)
    document.build(story)
    return buffer.getvalue()
