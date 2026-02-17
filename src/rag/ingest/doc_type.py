"""Document type detection heuristics.

Per PHASE1_CKB_BUILD_SPEC.md §6.3.
"""

from typing import List
import re

from ..models.elements import DocumentElement


def detect_doc_type(elements: List[DocumentElement], text_norm: str, parser_used: str = "") -> str:
    """Detect document type using heuristics.

    Heuristics:
    - Paper: contains "Abstract" + "References" sections + DOI pattern
    - Article: narrative structure with Title + paragraphs
    - Documentation: code blocks or API patterns
    - Legal: clause numbering patterns
    - Book/Report: long continuous sections without paper/legal markers
    - Other: default

    Args:
        elements: List of DocumentElement objects
        text_norm: Normalized text
        parser_used: Parser name (if "grobid", automatically return "paper")

    Returns:
        doc_type label (paper, article, documentation, legal, book_report, other)
    """
    # If parsed with GROBID, it's a paper (GROBID only runs on papers)
    if parser_used == "grobid":
        return "paper"

    # Check for paper signals
    if _is_paper(elements, text_norm):
        return "paper"

    # Check for documentation signals
    if _is_documentation(elements, text_norm):
        return "documentation"

    # Check for legal signals
    if _is_legal(elements, text_norm):
        return "legal"

    # Check for book/report signals
    if _is_book_report(elements, text_norm):
        return "book_report"

    # Check for article structure
    if _is_article(elements):
        return "article"

    return "other"


def _is_paper(elements: List[DocumentElement], text_norm: str) -> bool:
    """Check if document is a scientific paper.

    Signals:
    - Contains "Abstract" heading
    - Contains "References" heading
    - Contains DOI pattern
    """
    text_lower = text_norm.lower()

    # Check for Abstract section
    has_abstract = any(
        elem.element_type == "Title" and "abstract" in elem.text.lower()
        for elem in elements
    )

    # Check for References section
    has_references = any(
        elem.element_type == "Title" and "reference" in elem.text.lower()
        for elem in elements
    )

    # Check for DOI pattern
    doi_pattern = r'\b(doi|DOI):\s*10\.\d{4,}'
    has_doi = bool(re.search(doi_pattern, text_norm))

    # At least 2 of 3 signals
    signals = sum([has_abstract, has_references, has_doi])
    return signals >= 2


def _is_documentation(elements: List[DocumentElement], text_norm: str) -> bool:
    """Check if document is technical documentation.

    Signals:
    - Contains code blocks
    - Contains API endpoint patterns
    - Contains function/class patterns
    """
    # Check for code-related element types (if parser provides)
    has_code_blocks = any(
        elem.element_type in ("CodeSnippet", "Code", "FigureCaption")
        for elem in elements
    )

    # Check for API patterns
    api_pattern = r'(GET|POST|PUT|DELETE)\s+/\w+'
    has_api = bool(re.search(api_pattern, text_norm))

    # Check for function/method patterns
    func_pattern = r'\b(function|def|class|public|private)\s+\w+\s*\('
    has_func = bool(re.search(func_pattern, text_norm))

    # At least 1 signal
    return has_code_blocks or has_api or has_func


def _is_legal(elements: List[DocumentElement], text_norm: str) -> bool:
    """Check if document is legal/contract.

    Signals:
    - Clause numbering patterns (Section 1.2.3)
    - Legal terms frequency
    """
    # Check for clause numbering
    clause_pattern = r'\b(Section|Article|Clause)\s+\d+\.?\d*'
    has_clause_numbering = bool(re.search(clause_pattern, text_norm))

    # Check for legal terms
    legal_terms = ["shall", "hereby", "whereas", "pursuant"]
    text_lower = text_norm.lower()
    legal_term_count = sum(1 for term in legal_terms if term in text_lower)

    return has_clause_numbering or legal_term_count >= 2


def _is_article(elements: List[DocumentElement]) -> bool:
    """Check if document is an article.

    Signals:
    - Has Title element
    - Has multiple NarrativeText elements
    """
    has_title = any(elem.element_type == "Title" for elem in elements)
    narrative_count = sum(1 for elem in elements if elem.element_type == "NarrativeText")

    return has_title and narrative_count >= 3


def _is_book_report(elements: List[DocumentElement], text_norm: str) -> bool:
    """Check if document is a book or report.

    Signals:
    - Long continuous sections (>20 paragraphs without heading breaks)
    - No paper markers (Abstract, References, DOI)
    - No legal markers
    """
    # Count paragraphs without heading breaks
    consecutive_paragraphs = 0
    max_consecutive = 0

    for elem in elements:
        if elem.element_type in ("NarrativeText", "ListItem"):
            consecutive_paragraphs += 1
            max_consecutive = max(max_consecutive, consecutive_paragraphs)
        elif elem.element_type in ("Title", "Header"):
            consecutive_paragraphs = 0

    # If max consecutive paragraphs > 20, likely book/report
    if max_consecutive <= 20:
        return False

    # Check for absence of paper/legal markers
    text_lower = text_norm.lower()
    has_abstract = "abstract" in text_lower
    has_references = "references" in text_lower
    doi_pattern = r'\b(doi|DOI):\s*10\.\d{4,}'
    has_doi = bool(re.search(doi_pattern, text_norm))

    # Check for legal terms
    clause_pattern = r'\b(Section|Article|Clause)\s+\d+\.?\d*'
    has_clause_numbering = bool(re.search(clause_pattern, text_norm))

    # Book/report if long continuous text without paper/legal markers
    return not (has_abstract or has_references or has_doi or has_clause_numbering)
