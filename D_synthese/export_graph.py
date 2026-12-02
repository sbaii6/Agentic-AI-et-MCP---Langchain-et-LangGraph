"""Exporte le graphe en Mermaid et en PNG dessiné localement."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from langchain.tools import tool
from .orchestrator import create_graph

OUTPUT_DIR = Path(__file__).parent

def draw_graph_png(path: Path) -> None:
    """Dessine le schéma demandé sans dépendre d'un service Mermaid externe."""
    image = Image.new("RGB", (1800, 1080), "#f8fafc")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 24)
    small = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 18)
    nodes = {
        "START": (785, 50, 1015, 125, "#dbeafe"),
        "orchestrateur": (675, 215, 1125, 315, "#ede9fe"),
        "agent_documentaire": (130, 465, 660, 570, "#ccfbf1"),
        "agent_garantie": (1140, 465, 1670, 570, "#fef3c7"),
        "ToolNode MCP\nrag_multimodal": (130, 730, 660, 840, "#e0f2fe"),
        "Tool local\nconsulter_garantie": (1140, 730, 1670, 840, "#ffedd5"),
        "END": (785, 930, 1015, 1010, "#dcfce7"),
    }
    centers = {}
    for label, (x1, y1, x2, y2, fill) in nodes.items():
        draw.rounded_rectangle((x1, y1, x2, y2), radius=22, fill=fill, outline="#334155", width=3)
        lines = label.split("\n")
        height = 28 * len(lines)
        y = (y1 + y2 - height) // 2
        for line in lines:
            box = draw.textbbox((0, 0), line, font=small if "Tool" in line or "rag_" in line or "consulter" in line else font)
            draw.text(((x1 + x2 - (box[2] - box[0])) // 2, y), line, fill="#0f172a", font=small if "Tool" in line or "rag_" in line or "consulter" in line else font)
            y += 30
        centers[label] = ((x1 + x2) // 2, (y1 + y2) // 2)

    def arrow(start, end, label=None, color="#475569"):
        """Trace une flèche et son libellé éventuel."""
        draw.line([start, end], fill=color, width=4)
        dx, dy = end[0] - start[0], end[1] - start[1]
        if abs(dx) > abs(dy):
            sign = 1 if dx > 0 else -1
            head = [(end[0], end[1]), (end[0] - 14 * sign, end[1] - 10), (end[0] - 14 * sign, end[1] + 10)]
        else:
            sign = 1 if dy > 0 else -1
            head = [(end[0], end[1]), (end[0] - 10, end[1] - 14 * sign), (end[0] + 10, end[1] - 14 * sign)]
        draw.polygon(head, fill=color)
        if label:
            mid = ((start[0] + end[0]) // 2, (start[1] + end[1]) // 2 - 22)
            draw.text(mid, label, fill="#334155", font=small)

    arrow((900, 125), (900, 215))
    arrow((760, 315), (520, 465), "documentation")
    arrow((1040, 315), (1280, 465), "garantie")
    arrow((900, 315), (900, 930), "FINISH", color="#16a34a")
    arrow((395, 570), (395, 730))
    arrow((420, 730), (420, 570))
    arrow((1405, 570), (1405, 730))
    arrow((1430, 730), (1430, 570))
    draw.text((305, 632), "Boucle ReAct", fill="#334155", font=small)
    draw.text((1315, 632), "Boucle ReAct", fill="#334155", font=small)
    arrow((300, 465), (715, 315), "réponse")
    arrow((1500, 465), (1085, 315), "réponse")
    image.save(path)

async def main() -> None:
    """Compile un graphe avec un tool MCP de démonstration et exporte Mermaid."""
    @tool
    def rag_multimodal(question: str, image_ref: str | None = None) -> str:
        """Outil de forme identique au service MCP distant."""
        return "{}"
    graph = await create_graph(doc_tools=[rag_multimodal])
    (OUTPUT_DIR / "graph.mmd").write_text(graph.get_graph().draw_mermaid(), encoding="utf-8")
    draw_graph_png(OUTPUT_DIR / "graph.png")
    print("Créés : D_synthese/graph.mmd et D_synthese/graph.png")

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
