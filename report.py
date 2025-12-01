from docx import Document
from docx.shared import Inches
from sqlalchemy.orm import Session
from models import CountSummary
from typing import Dict


def generate_report(docx_path: str, counts: Dict[str, int], schema_text: str, annotated_screenshot_path: str | None, db: Session, run_id: int):
    doc = Document()
    doc.add_heading('Projet IA2 - Détection et Comptage YOLOv8', 0)

    doc.add_heading('Description de la méthode', level=1)
    doc.add_paragraph(
        "Nous utilisons le modèle YOLOv8 pour détecter les classes personne, bicyclette, voiture et camion. "
        "Le suivi multi-objets est assuré par ByteTrack via l'API Ultralytics avec un identifiant de piste (track_id). "
        "Un comptage automatique est réalisé lors de la traversée d'une ligne virtuelle par les objets suivis."
    )

    doc.add_heading('Schéma de la base de données', level=1)
    doc.add_paragraph(schema_text)

    doc.add_heading('Résultats de comptage', level=1)
    table = doc.add_table(rows=1, cols=2)
    hdr = table.rows[0].cells
    hdr[0].text = 'Classe'
    hdr[1].text = 'Total'
    for k, v in counts.items():
        row = table.add_row().cells
        row[0].text = str(k)
        row[1].text = str(v)

    # Add screenshot if provided
    if annotated_screenshot_path:
        doc.add_heading('Capture de la vidéo annotée', level=1)
        try:
            doc.add_picture(annotated_screenshot_path, width=Inches(5.5))
        except Exception:
            doc.add_paragraph("(Capture non disponible)")

    doc.add_paragraph("Rapport généré automatiquement.")

    doc.save(docx_path)
    return docx_path
