"""Convierte documentos Markdown de docs/ a PDF con Microsoft Edge o Chrome sin interfaz.

Uso (desde la raíz del proyecto):

    python -m src.docs_a_pdf docs/caso_sector.md docs/informe_etico.md docs/defensa.md

Cada .md se convierte a HTML (mistune, incluido con Jupyter) junto al archivo
original, para que las rutas relativas de las figuras funcionen; después se
imprime a PDF y se borra el HTML temporal.
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import mistune

NAVEGADORES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "msedge",
    "google-chrome",
    "chromium",
]

ESTILO = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: "Segoe UI", Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #1b1b1b; }
h1 { font-size: 19pt; color: #123c35; border-bottom: 2px solid #123c35; padding-bottom: 4px; }
h2 { font-size: 14pt; color: #123c35; margin-top: 18px; }
h3 { font-size: 12pt; }
table { border-collapse: collapse; width: 100%; margin: 8px 0; font-size: 9.5pt; page-break-inside: avoid; }
th, td { border: 1px solid #b9c4c0; padding: 4px 6px; text-align: left; vertical-align: top; }
th { background: #e6efec; }
code { background: #f2f4f3; padding: 0 3px; font-size: 9pt; }
pre { background: #f2f4f3; padding: 8px; font-size: 8.5pt; white-space: pre-wrap; }
blockquote { border-left: 4px solid #d0742c; margin: 8px 0; padding: 4px 10px; background: #fbf3ec; }
img { max-width: 100%; page-break-inside: avoid; }
"""


def buscar_navegador():
    for candidato in NAVEGADORES:
        ruta = shutil.which(candidato) or (candidato if Path(candidato).is_file() else None)
        if ruta:
            return ruta
    raise FileNotFoundError("No se encontró Edge ni Chrome para imprimir a PDF.")


def convertir(markdown_path, navegador):
    markdown_path = markdown_path.resolve()
    texto = markdown_path.read_text(encoding="utf-8")
    cuerpo = mistune.create_markdown(plugins=["table", "strikethrough"])(texto)
    titulo = next((l.lstrip("# ") for l in texto.splitlines() if l.startswith("# ")), markdown_path.stem)
    html = (
        "<!doctype html><html lang='es'><head><meta charset='utf-8'><title>{}</title>"
        "<style>{}</style></head><body>{}</body></html>".format(titulo, ESTILO, cuerpo)
    )
    html_path = markdown_path.with_name("_tmp_" + markdown_path.stem + ".html")
    pdf_path = markdown_path.with_suffix(".pdf")
    html_path.write_text(html, encoding="utf-8")
    try:
        subprocess.run(
            [navegador, "--headless", "--disable-gpu", "--no-pdf-header-footer",
             "--print-to-pdf=" + str(pdf_path), html_path.as_uri()],
            check=True, capture_output=True, timeout=120,
        )
    finally:
        html_path.unlink(missing_ok=True)
    if not pdf_path.is_file() or pdf_path.stat().st_size == 0:
        raise RuntimeError("No se generó el PDF: " + str(pdf_path))
    print("PDF generado:", pdf_path, "({} KB)".format(pdf_path.stat().st_size // 1024))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("documentos", nargs="+", type=Path)
    args = parser.parse_args()
    navegador = buscar_navegador()
    for documento in args.documentos:
        convertir(documento, navegador)
    return 0


if __name__ == "__main__":
    sys.exit(main())
