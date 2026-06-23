"""Compare PDF table extraction: pdfplumber vs pymupdf4llm vs PyMuPDF find_tables.

Run after: pip install pymupdf4llm
"""
import sys
from pathlib import Path

PDF_PATH = Path(r"C:\Users\aniru\RAG\pdfs\scientific.pdf")


def test_pdfplumber(pdf_path: Path):
    print("=" * 60)
    print("PDFPLUMBER (current)")
    print("=" * 60)
    import pdfplumber
    with pdfplumber.open(pdf_path) as pdf:
        found = 0
        for page_num, page in enumerate(pdf.pages, 1):
            for t in page.extract_tables():
                if not t or not any(any(c and c.strip() for c in row) for row in t):
                    continue
                found += 1
                print(f"--- page {page_num} ---")
                for row in t:
                    print(" | ".join(c or "" for c in row))
                print()
        print(f"Tables with content: {found}")


def test_pymupdf4llm(pdf_path: Path):
    print("=" * 60)
    print("PYMUPDF4LLM (markdown output)")
    print("=" * 60)
    try:
        import pymupdf4llm
        md = pymupdf4llm.to_markdown(str(pdf_path))
        # Extract only lines that are table rows (contain |)
        lines = md.splitlines()
        in_table = False
        table_count = 0
        for line in lines:
            if "|" in line:
                if not in_table:
                    table_count += 1
                    print(f"--- Table {table_count} ---")
                    in_table = True
                print(line)
            else:
                if in_table:
                    print()
                in_table = False
        print(f"Tables found: {table_count}")
    except ImportError:
        print("pymupdf4llm not installed. Run: pip install pymupdf4llm")
    except Exception as e:
        print(f"pymupdf4llm failed: {e}")


def test_pymupdf_native(pdf_path: Path):
    print("=" * 60)
    print("PYMUPDF NATIVE find_tables()")
    print("=" * 60)
    import fitz
    doc = fitz.open(str(pdf_path))
    table_count = 0
    for page_num, page in enumerate(doc, 1):
        tabs = page.find_tables()
        for tab in tabs:
            df = tab.to_pandas()
            if df.empty or df.map(lambda x: str(x).strip()).eq("").all().all():
                continue
            table_count += 1
            print(f"--- page {page_num}, table {table_count} ---")
            print(df.to_string())
            print()
    print(f"Non-empty tables: {table_count}")
    doc.close()


if __name__ == "__main__":
    if not PDF_PATH.exists():
        print(f"PDF not found: {PDF_PATH}")
        sys.exit(1)

    test_pdfplumber(PDF_PATH)
    print()
    test_pymupdf4llm(PDF_PATH)
    print()
    test_pymupdf_native(PDF_PATH)
