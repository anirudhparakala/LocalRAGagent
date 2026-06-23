import importlib.metadata, sys
checks = [
    ("numpy", "numpy"),
    ("numba", "numba"),
    ("torch", "torch"),
    ("qdrant-client", "qdrant_client"),
    ("pymupdf4llm", "pymupdf4llm"),
    ("huggingface-hub", "huggingface_hub"),
    ("PyMuPDF", "fitz"),
    ("pdfplumber", "pdfplumber"),
    ("unstructured", "unstructured"),
]
ok = True
for pkg, mod in checks:
    try:
        m = __import__(mod)
        ver = getattr(m, "__version__", None) or importlib.metadata.version(pkg)
        print(f"  OK  {pkg} {ver}")
    except Exception as e:
        print(f"  FAIL {pkg}: {e}")
        ok = False

print()
try:
    from unstructured.partition.pdf import partition_pdf
    print("  OK  partition_pdf import")
except Exception as e:
    print(f"  FAIL partition_pdf: {e}")
    ok = False

print()
if ok:
    print("ALL DEPS OK")
else:
    print("SOME DEPS FAILED — see above")
    sys.exit(1)
