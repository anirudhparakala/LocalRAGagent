import sys
sys.path.insert(0, ".")
from src.rag.ingest.pipeline import _extract_title_pdf

for path in [
    r'C:\Users\aniru\RAG\pdfs\scientific.pdf',
    r'C:\Users\aniru\RAG\pdfs\Informe-AI-Now.pdf',
]:
    raw = open(path, 'rb').read()
    title = _extract_title_pdf(raw)
    print(f"{path.split(chr(92))[-1]}: {repr(title)}")
