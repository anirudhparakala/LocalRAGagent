"""Service availability checks for all optional RAG pipeline dependencies.

Run with:
    pytest tests/test_service_availability.py -v

Each test checks one external service. FAILED = not available (fix instructions
are in the failure message). PASSED = ready for use in ingest/query pipelines.

IMPORTANT — pip install safety (ADR-0002):
    Never run plain `pip install <package>` for packages that depend on torch
    (lexnlp, sentence-transformers, etc.). Doing so lets pip resolve and
    DOWNGRADE the existing PyTorch 2.5.1+cu121 to a CPU-only build, breaking
    GPU acceleration for embedding and generation.

    Safe install pattern:
        pip install --no-deps <package>   # skips torch resolution entirely
        # then manually add only the non-torch deps that are actually missing
"""

import shutil
import subprocess

import pytest

from rag.config import load_ckb_config
from rag.ingest.fetcher import check_playwright_available
from rag.ingest.parse_pdf import check_grobid_available


@pytest.fixture(scope="module")
def config():
    return load_ckb_config()


# ---------------------------------------------------------------------------
# GROBID
# ---------------------------------------------------------------------------

def test_grobid_available(config):
    """GROBID must be running at the endpoint configured in ckb_config.yaml.

    HOW TO FIX:
        docker run -d --name grobid --restart unless-stopped \\
            -p 8070:8070 lfoppiano/grobid:0.8.0
        # then verify:
        curl http://localhost:8070/api/isalive
    """
    grobid_cfg = config.runtime.get("optional_services", {}).get("grobid", {})
    endpoint = grobid_cfg.get("endpoint", "http://localhost:8070")

    if not grobid_cfg.get("enabled", True):
        pytest.fail(
            "GROBID is disabled in ckb_config.yaml "
            "(optional_services.grobid.enabled = false). "
            "Set it to true and start the server."
        )

    assert check_grobid_available(config), (
        f"GROBID server not reachable at {endpoint}/api/isalive.\n"
        "Start it with:\n"
        "  docker run -d --name grobid --restart unless-stopped "
        "-p 8070:8070 lfoppiano/grobid:0.8.0\n"
        "Then verify with: curl http://localhost:8070/api/isalive"
    )


# ---------------------------------------------------------------------------
# Playwright
# ---------------------------------------------------------------------------

def test_playwright_importable():
    """playwright Python package must be installed.

    HOW TO FIX:
        pip install playwright
    """
    try:
        from playwright.sync_api import sync_playwright  # noqa: F401
    except ImportError:
        pytest.fail(
            "Playwright package not installed.\n"
            "Fix: pip install playwright"
        )


def test_playwright_browser_installed():
    """Playwright Chromium browser binaries must be downloaded.

    HOW TO FIX:
        playwright install chromium
    """
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            browser.close()
    except ImportError:
        pytest.fail("Playwright package not installed. Fix: pip install playwright")
    except Exception as e:
        pytest.fail(
            f"Playwright browser launch failed: {e}\n"
            "Fix: playwright install chromium"
        )


def test_playwright_check_function():
    """check_playwright_available() must return True end-to-end."""
    assert check_playwright_available(), (
        "check_playwright_available() returned False.\n"
        "Fix:\n"
        "  pip install playwright\n"
        "  playwright install chromium"
    )


# ---------------------------------------------------------------------------
# spaCy
# ---------------------------------------------------------------------------

def test_spacy_importable():
    """spaCy must be installed.

    HOW TO FIX:
        pip install spacy
    """
    try:
        import spacy  # noqa: F401
    except ImportError:
        pytest.fail("spaCy not installed. Fix: pip install spacy")


def test_spacy_model_loaded():
    """spaCy en_core_web_sm model must be downloaded.

    HOW TO FIX:
        python -m spacy download en_core_web_sm
    """
    try:
        import spacy
        nlp = spacy.load("en_core_web_sm")
        # quick smoke: tokenize a sentence
        doc = nlp("Machine learning is a subset of artificial intelligence.")
        assert len(list(doc.sents)) >= 1
    except ImportError:
        pytest.fail("spaCy not installed. Fix: pip install spacy")
    except OSError as e:
        pytest.fail(
            f"spaCy model en_core_web_sm not found: {e}\n"
            "Fix: python -m spacy download en_core_web_sm"
        )


# ---------------------------------------------------------------------------
# Tesseract OCR
# ---------------------------------------------------------------------------

# Known Windows install paths to check when tesseract is not on PATH
_TESSERACT_WINDOWS_PATHS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
]


def _find_tesseract() -> str | None:
    """Return path to tesseract executable, checking PATH then known Windows locations."""
    found = shutil.which("tesseract")
    if found:
        return found
    for candidate in _TESSERACT_WINDOWS_PATHS:
        if shutil.os.path.isfile(candidate):
            return candidate
    return None


def test_tesseract_on_path():
    """tesseract must be installed and locatable (on PATH or at standard Windows path).

    HOW TO FIX (Windows):
        1. Download installer from https://github.com/UB-Mannheim/tesseract/wiki
        2. Run installer (default path: C:\\Program Files\\Tesseract-OCR)
        3. Tesseract will be found automatically at the default install path.
           Optionally add to PATH via System Properties > Environment Variables.
    """
    assert _find_tesseract() is not None, (
        "tesseract not found on PATH or at standard Windows install paths.\n"
        "Fix (Windows):\n"
        "  1. Install from https://github.com/UB-Mannheim/tesseract/wiki\n"
        "  2. Default install path C:\\Program Files\\Tesseract-OCR is checked automatically."
    )


def test_tesseract_version():
    """tesseract must be callable and return a version string."""
    exe = _find_tesseract()
    if exe is None:
        pytest.skip("tesseract not found — see test_tesseract_on_path")

    result = subprocess.run(
        [exe, "--version"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"tesseract --version failed (rc={result.returncode}):\n{result.stderr}"
    )
    assert "tesseract" in result.stdout.lower() or "tesseract" in result.stderr.lower(), (
        f"Unexpected tesseract output:\nstdout: {result.stdout}\nstderr: {result.stderr}"
    )


def test_pytesseract_importable():
    """pytesseract Python wrapper must be installed.

    HOW TO FIX:
        pip install pytesseract
    """
    try:
        import pytesseract  # noqa: F401
    except ImportError:
        pytest.fail("pytesseract not installed. Fix: pip install pytesseract")


# ---------------------------------------------------------------------------
# LexNLP
# ---------------------------------------------------------------------------

def test_lexnlp_importable():
    """LexNLP must be installed for legal citation extraction (CP-12).

    HOW TO FIX:
        pip install lexnlp
    Note: LexNLP has heavy dependencies. Skip if not needed for legal docs.
    """
    try:
        import lexnlp  # noqa: F401
    except ImportError:
        pytest.fail(
            "LexNLP not installed.\n"
            "Fix: pip install lexnlp\n"
            "Note: Only required for legal citation edge extraction (CP-12). "
            "Safe to skip if not ingesting legal documents."
        )


# ---------------------------------------------------------------------------
# Summary helper (not a test — run directly for a quick overview)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    cfg = load_ckb_config()
    results = {}

    # GROBID
    try:
        results["GROBID"] = check_grobid_available(cfg)
    except Exception as e:
        results["GROBID"] = f"ERROR: {e}"

    # Playwright
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            b = p.chromium.launch(headless=True)
            b.close()
        results["Playwright"] = True
    except Exception as e:
        results["Playwright"] = f"ERROR: {e}"

    # spaCy
    try:
        import spacy
        spacy.load("en_core_web_sm")
        results["spaCy (en_core_web_sm)"] = True
    except Exception as e:
        results["spaCy (en_core_web_sm)"] = f"ERROR: {e}"

    # Tesseract
    try:
        ok = shutil.which("tesseract") is not None
        results["Tesseract (on PATH)"] = ok
    except Exception as e:
        results["Tesseract (on PATH)"] = f"ERROR: {e}"

    # pytesseract
    try:
        import pytesseract  # noqa: F401
        results["pytesseract"] = True
    except ImportError:
        results["pytesseract"] = False

    # LexNLP
    try:
        import lexnlp  # noqa: F401
        results["LexNLP"] = True
    except ImportError:
        results["LexNLP"] = False

    print("\n=== Service Availability ===")
    for name, status in results.items():
        icon = "✓" if status is True else "✗"
        print(f"  {icon}  {name}: {status}")
    print()

    all_ok = all(v is True for v in results.values())
    sys.exit(0 if all_ok else 1)
