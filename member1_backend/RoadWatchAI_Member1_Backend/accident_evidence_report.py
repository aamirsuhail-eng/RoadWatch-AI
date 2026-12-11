
from pathlib import Path
from datetime import datetime
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer,
    Table, TableStyle
)
from reportlab.lib.units import mm
import re
import html

# ==========================================
# ROADWATCH AI - ACCIDENT EVIDENCE REPORT
# ==========================================

OUTPUT_DIR = Path("data/evidence_reports")


def get_input(prompt, required=True):
    while True:
        value = input(prompt).strip()

        if required and not value:
            print("This field cannot be empty.")
            continue

        return value


def get_positive_integer(prompt):
    while True:
        try:
            value = int(input(prompt))

            if value < 1:
                print("Enter a number greater than zero.")
                continue

            return value

        except ValueError:
            print("Please enter a valid whole number.")


def collect_accident_details():
    print("\n--- ACCIDENT EVIDENCE DETAILS ---")

    details = {}

    details["location"] = get_input("Accident location: ")
    details["date_time"] = get_input(
        "Accident date and time: "
    )
    details["detection_result"] = get_input(
        "Detection result (e.g. Accident Detected): "
    )
    details["description"] = get_input(
        "Incident description: "
    )
    details["vehicle_count"] = get_positive_integer(
        "Number of vehicles involved: "
    )
    details["vehicle_types"] = get_input(
        "Vehicle types involved: "
    )
    details["video_filename"] = get_input(
        "Evidence video filename (or press Enter if unavailable): ",
        required=False
    )
    details["additional_notes"] = get_input(
        "Additional observations (optional): ",
        required=False
    )

    details["report_id"] = (
        "RWA-" + datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    details["generated_at"] = (
        datetime.now().astimezone().strftime("%d-%m-%Y %H:%M:%S")
    )

    return details


def safe_text(value):
    return html.escape(str(value)).replace("\n", "<br/>")


def generate_pdf(details):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    filename = f"{details['report_id']}.pdf"
    output_path = OUTPUT_DIR / filename

    document = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=20 * mm,
        leftMargin=20 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=21,
        leading=26,
        textColor=colors.HexColor("#12345A"),
        alignment=TA_CENTER,
        spaceAfter=6
    )

    subtitle_style = ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        fontSize=10,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#64748B"),
        spaceAfter=18
    )

    section_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#12345A"),
        spaceBefore=13,
        spaceAfter=7
    )

    normal_style = ParagraphStyle(
        "ReportBody",
        parent=styles["BodyText"],
        fontSize=9,
        leading=13
    )

    story = []

    story.append(Paragraph("ROADWATCH AI", title_style))
    story.append(
        Paragraph("ACCIDENT EVIDENCE REPORT", subtitle_style)
    )

    story.append(Paragraph("REPORT INFORMATION", section_style))

    report_data = [
        ["Report ID", safe_text(details["report_id"])],
        ["Generated On", safe_text(details["generated_at"])],
        ["Accident Location", safe_text(details["location"])],
        ["Accident Date/Time", safe_text(details["date_time"])],
    ]

    report_table = Table(
        report_data,
        colWidths=[48 * mm, 112 * mm]
    )

    report_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E8EEF5")),
        ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#12345A")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))

    story.append(report_table)

    story.append(Paragraph("DETECTION DETAILS", section_style))

    detection_data = [
        ["Detection Result", safe_text(details["detection_result"])],
        ["Incident Description", Paragraph(
            safe_text(details["description"]), normal_style
        )],
        ["Vehicles Involved", str(details["vehicle_count"])],
        ["Vehicle Types", safe_text(details["vehicle_types"])],
    ]

    detection_table = Table(
        detection_data,
        colWidths=[48 * mm, 112 * mm]
    )

    detection_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E8EEF5")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))

    story.append(detection_table)

    story.append(Paragraph("EVIDENCE INFORMATION", section_style))

    video_name = details["video_filename"] or "Not provided"
    notes = details["additional_notes"] or "None provided"

    evidence_data = [
        ["Evidence Video", safe_text(video_name)],
        ["Additional Observations", Paragraph(
            safe_text(notes), normal_style
        )],
    ]

    evidence_table = Table(
        evidence_data,
        colWidths=[48 * mm, 112 * mm]
    )

    evidence_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E8EEF5")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))

    story.append(evidence_table)

    story.append(Spacer(1, 18))

    disclaimer = (
        "<b>IMPORTANT DISCLAIMER:</b><br/>"
        "This report contains information entered by the operator. "
        "It is not an independently verified accident investigation "
        "or proof of liability. Verify all details and preserve "
        "original evidence before sharing."
    )

    story.append(Paragraph(disclaimer, normal_style))

    def add_page_number(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.drawCentredString(
            A4[0] / 2,
            10 * mm,
            f"ROADWATCH AI | Page {doc.page}"
        )
        canvas.restoreState()

    document.build(
        story,
        onFirstPage=add_page_number,
        onLaterPages=add_page_number
    )

    return output_path


def display_menu():
    while True:
        print("\n" + "=" * 58)
        print("       ROADWATCH AI - EVIDENCE REPORT GENERATOR")
        print("=" * 58)
        print("1. Generate accident evidence PDF")
        print("2. Exit")

        choice = input("\nEnter your choice (1-2): ").strip()

        if choice == "1":
            try:
                details = collect_accident_details()
                output_path = generate_pdf(details)

                print("\nPDF REPORT GENERATED SUCCESSFULLY!")
                print(f"Report ID: {details['report_id']}")
                print(f"Saved to: {output_path.resolve()}")

            except (OSError, ValueError) as error:
                print(f"\nCould not generate report: {error}")

        elif choice == "2":
            print("\nThank you for using RoadWatch AI!")
            break

        else:
            print("\nInvalid choice. Please enter 1 or 2.")


if __name__ == "__main__":
    display_menu()
