"""Génère les manuels de démonstration et indexe texte et illustrations dans Chroma."""
import hashlib
import os
import sys
from pathlib import Path
import pymupdf
from dotenv import load_dotenv
from PIL import Image, ImageDraw
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, PageBreak
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from llm_factory import get_embeddings, get_vision_llm

DATA_DIR = Path(__file__).parent / "data"
PDF_DIR = DATA_DIR / "manuels"
IMAGE_DIR = DATA_DIR / "images"
EXTRACTED_IMAGE_DIR = DATA_DIR / "images_extraites"
DB_DIR = PROJECT_ROOT / "chroma_db"
load_dotenv(PROJECT_ROOT / ".env")

def create_demo_icon(image_path: Path) -> None:
    """Dessine le pictogramme de voyant orange clignotant du manuel PX-200."""
    image = Image.new("RGB", (420, 300), "white")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((24, 24, 396, 276), radius=28, fill="#f8fafc", outline="#cbd5e1", width=4)
    draw.ellipse((168, 50, 252, 134), fill="#f97316", outline="#c2410c", width=6)
    draw.line((210, 28, 210, 8), fill="#f97316", width=8)
    draw.line((148, 58, 132, 44), fill="#f97316", width=8)
    draw.line((272, 58, 288, 44), fill="#f97316", width=8)
    draw.rectangle((116, 154, 304, 258), fill="#ffffff", outline="#334155", width=5)
    draw.line((142, 185, 278, 185), fill="#94a3b8", width=6)
    draw.line((142, 208, 258, 208), fill="#94a3b8", width=6)
    draw.line((142, 231, 268, 231), fill="#94a3b8", width=6)
    draw.arc((265, 176, 340, 254), start=30, end=300, fill="#dc2626", width=8)
    image.save(image_path)

def create_demo_manuals() -> None:
    """Crée deux petits manuels si aucun PDF n'est présent dans le dossier."""
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    icon_path = IMAGE_DIR / "img_px200_01.png"
    if not icon_path.exists():
        create_demo_icon(icon_path)
    if list(PDF_DIR.glob("*.pdf")):
        return
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="CenteredTitle", parent=styles["Title"], alignment=TA_CENTER, textColor=colors.HexColor("#16324f")))
    styles.add(ParagraphStyle(name="SectionBlue", parent=styles["Heading2"], textColor=colors.HexColor("#0f766e")))
    body = styles["BodyText"]
    manual_one = SimpleDocTemplate(str(PDF_DIR / "PX200_guide_utilisation.pdf"), pagesize=A4, title="Guide d'utilisation PX-200")
    story = [Paragraph("Guide d'utilisation — Imprimante PX-200", styles["CenteredTitle"]), Spacer(1, 8 * mm), Paragraph("Le présent guide décrit les voyants du panneau avant et les contrôles de première intervention.", body), Spacer(1, 5 * mm), Paragraph("Voyants du panneau", styles["SectionBlue"])]
    rows = [["Voyant", "État", "Signification", "Action recommandée"], ["Vert", "Fixe", "Imprimante prête", "Aucune action."], ["Bleu", "Clignotant", "Réception de données", "Attendre la fin de l'impression."], ["Orange", "Clignotant", "Bourrage papier", "Ouvrir le capot arrière et retirer doucement la feuille."], ["Rouge", "Fixe", "Erreur matérielle", "Éteindre l'appareil et contacter le support."]]
    table = Table(rows, colWidths=[25 * mm, 30 * mm, 48 * mm, 78 * mm], repeatRows=1)
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#16324f")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#94a3b8")), ("BACKGROUND", (0, 3), (-1, 3), colors.HexColor("#ffedd5")), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("PADDING", (0, 0), (-1, -1), 7)]))
    story.extend([table, Spacer(1, 8 * mm), Paragraph("Pictogramme : voyant orange clignotant", styles["SectionBlue"]), RLImage(str(icon_path), width=88 * mm, height=63 * mm), Paragraph("Ce pictogramme signifie : bourrage papier. Retirez le papier coincé sans tirer sur les rouleaux.", body)])
    manual_one.build(story)

    manual_two = SimpleDocTemplate(str(PDF_DIR / "PX200_depannage.pdf"), pagesize=A4, title="Dépannage PX-200")
    second = [Paragraph("Dépannage rapide — PX-200", styles["CenteredTitle"]), Spacer(1, 8 * mm), Paragraph("Bourrage papier", styles["SectionBlue"]), Paragraph("Si le voyant orange clignote, le capteur indique qu'une feuille est coincée dans le chemin papier. Mettez l'imprimante hors tension, ouvrez le capot arrière et retirez la feuille dans le sens de déplacement. Vérifiez qu'aucun morceau n'est resté dans le bac.", body), Spacer(1, 5 * mm), Paragraph("Après le retrait", styles["SectionBlue"]), Paragraph("Refermez le capot, remettez l'appareil sous tension puis appuyez sur Reprise. Si le voyant continue de clignoter, vérifiez le bac d'alimentation et les rouleaux. Ne forcez pas le mécanisme.", body), Spacer(1, 5 * mm), Paragraph("Réinitialisation", styles["SectionBlue"]), Paragraph("Pour réinitialiser le compteur papier, maintenez le bouton Reprise pendant trois secondes après avoir retiré la feuille. Cette procédure ne corrige pas une panne mécanique persistante.", body)]
    manual_two.build(second)

def extract_manuals() -> tuple[list[Document], list[dict]]:
    """Extrait le texte page par page et les images incorporées aux PDF."""
    documents: list[Document] = []
    images: list[dict] = []
    EXTRACTED_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    for pdf_path in sorted(PDF_DIR.glob("*.pdf")):
        pdf_hash = hashlib.sha256(pdf_path.read_bytes()).hexdigest()[:24]
        seen_xrefs: set[int] = set()
        with pymupdf.open(pdf_path) as pdf:
            for page_index, page in enumerate(pdf):
                page_number = page_index + 1
                text = page.get_text("text").strip()
                if text:
                    documents.append(Document(page_content=text, metadata={"doc": pdf_path.name, "page": page_number, "document_id": pdf_hash, "source": str(pdf_path.resolve()), "type": "text"}))
                for image_info in page.get_images(full=True):
                    xref = image_info[0]
                    if xref in seen_xrefs:
                        continue
                    seen_xrefs.add(xref)
                    extracted = pdf.extract_image(xref)
                    image_path = EXTRACTED_IMAGE_DIR / f"{pdf_path.stem}_page_{page_number:03d}_image_{xref}.{extracted['ext']}"
                    image_path.write_bytes(extracted["image"])
                    images.append({"path": image_path, "page": page_number, "doc": pdf_path.name, "document_id": pdf_hash})
    return documents, images

def describe_image(image_path: Path) -> str:
    """Génère une légende visuelle détaillée avec le modèle configuré pour la vision."""
    import base64
    from langchain_core.messages import HumanMessage
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    suffix = image_path.suffix.lstrip(".").lower()
    mime = "jpeg" if suffix in {"jpg", "jpeg"} else suffix
    response = get_vision_llm().invoke([HumanMessage(content=[{"type": "text", "text": "Décris uniquement ce qui est visible dans cette illustration : couleurs, formes et texte lisible. N'interprète pas les éléments et n'en invente pas la signification. Réponds en français."}, {"type": "image_url", "image_url": {"url": f"data:image/{mime};base64,{encoded}"}}])])
    return str(response.content)

def index_with_chroma(texts: list[Document], image_records: list[dict]) -> None:
    """Met à jour les collections Chroma, en retirant chaque document avant réindexation."""
    # Les légendes et le texte partagent sentence-transformers ; CLIP reste une option multimodale.
    from chromadb import PersistentClient
    client = PersistentClient(path=str(DB_DIR))
    text_collection = client.get_or_create_collection("manuels_texte", metadata={"hnsw:space": "cosine"})
    image_collection = client.get_or_create_collection("manuels_images", metadata={"hnsw:space": "cosine"})
    embeddings = get_embeddings()
    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120)
    chunks: list[Document] = []
    for doc in texts:
        chunks.extend(splitter.split_documents([doc]))
    document_ids = {item.metadata["document_id"] for item in texts}
    for collection in (text_collection, image_collection):
        for document_id in document_ids:
            previous = collection.get(where={"document_id": document_id}, include=[])
            if previous["ids"]:
                collection.delete(ids=previous["ids"])
    if chunks:
        ids = [f"{chunk.metadata['document_id']}:texte:{chunk.metadata['page']}:{idx}" for idx, chunk in enumerate(chunks)]
        text_collection.upsert(ids=ids, documents=[chunk.page_content for chunk in chunks], metadatas=[chunk.metadata for chunk in chunks], embeddings=embeddings.embed_documents([chunk.page_content for chunk in chunks]))
    image_rows = []
    for item in image_records:
        caption = describe_image(item["path"])
        image_rows.append((item, caption))
    if image_rows:
        image_collection.upsert(ids=[f"{row['document_id']}:image:{row['path'].name}" for row, _ in image_rows], documents=[caption for _, caption in image_rows], metadatas=[{"doc": row["doc"], "page": row["page"], "document_id": row["document_id"], "path": str(row["path"].resolve()), "type": "image"} for row, _ in image_rows], embeddings=embeddings.embed_documents([caption for _, caption in image_rows]))
    print(f"Indexation terminée : {len(chunks)} fragments texte, {len(image_rows)} images.")

def main() -> None:
    """Prépare les ressources et crée l'index vectoriel quand la clé est disponible."""
    create_demo_manuals()
    texts, images = extract_manuals()
    print(f"Documents lus : {len(texts)} pages ; images extraites : {len(images)}.")
    if not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY absente : les PDF et images sont prêts, l'index vectoriel sera créé après configuration de la clé.")
        return
    index_with_chroma(texts, images)

if __name__ == "__main__":
    main()
