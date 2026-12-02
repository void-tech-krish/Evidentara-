"""Unit tests for text normalization, cleaning, and stable ID generation."""

from app.ingestion.normalization.biomedical_normalizer import BiomedicalNormalizer
from app.ingestion.normalization.medical_normalizer import (
    MedicalNormalizer,
    clean_html_xml,
    generate_deterministic_id,
    normalize_whitespace,
)


def test_clean_html_xml() -> None:
    """Test HTML/XML unescaping and tag stripping."""
    raw = "<p>Patient presents with <b>fever</b> &amp; chills.</p><br/>"
    cleaned = clean_html_xml(raw)
    assert "<p>" not in cleaned
    assert "<b>" not in cleaned
    assert "&amp;" not in cleaned
    assert "Patient presents with fever & chills." in cleaned.strip()


def test_normalize_whitespace() -> None:
    """Test standardizing newlines, multi-spaces, and punctuation whitespace."""
    raw = "Line 1.\r\n\r\n\r\n\r\nLine 2 with    multiple   spaces , and extra space before period ."
    normalized = normalize_whitespace(raw)
    assert "\r" not in normalized
    assert "\n\n\n" not in normalized
    assert "Line 1.\n\nLine 2 with multiple spaces, and extra space before period." == normalized


def test_is_answer_removed_or_empty() -> None:
    """Test detection of copyright-restricted or absent answers."""
    assert MedicalNormalizer.is_answer_removed_or_empty("") is True
    assert MedicalNormalizer.is_answer_removed_or_empty(None) is True
    assert MedicalNormalizer.is_answer_removed_or_empty("   ") is True
    assert MedicalNormalizer.is_answer_removed_or_empty("Answer removed due to copyright restrictions.") is True
    assert MedicalNormalizer.is_answer_removed_or_empty("Content has been removed intentionally.") is True
    assert MedicalNormalizer.is_answer_removed_or_empty("This medication is prescribed for hypertension.") is False


def test_normalize_question_types() -> None:
    """Test normalization of medical and biomedical question categories."""
    assert MedicalNormalizer.normalize_question_type("Treatment") == "treatment"
    assert MedicalNormalizer.normalize_question_type("DIAGNOSIS_PROCEDURE") == "diagnosis_procedure"
    assert MedicalNormalizer.normalize_question_type(None) == "general"

    assert BiomedicalNormalizer.normalize_question_type("yesno") == "yesno"
    assert BiomedicalNormalizer.normalize_question_type("YES/NO") == "yesno"
    assert BiomedicalNormalizer.normalize_question_type("factoid") == "factoid"
    assert BiomedicalNormalizer.normalize_question_type("list") == "list"
    assert BiomedicalNormalizer.normalize_question_type("summary") == "summary"


def test_normalize_exact_answer() -> None:
    """Test BioASQ exact answer normalization."""
    assert BiomedicalNormalizer.normalize_exact_answer("YES") == "yes"
    assert BiomedicalNormalizer.normalize_exact_answer([["BRCA1"]]) == "BRCA1"
    assert BiomedicalNormalizer.normalize_exact_answer([["TP53"], ["MDM2"]]) == ["TP53", "MDM2"]
    assert BiomedicalNormalizer.normalize_exact_answer(None) is None


def test_clean_pmid() -> None:
    """Test extracting clean numeric PMIDs from various representations."""
    assert BiomedicalNormalizer.clean_pmid("https://pubmed.ncbi.nlm.nih.gov/29087512/") == "29087512"
    assert BiomedicalNormalizer.clean_pmid("http://www.ncbi.nlm.nih.gov/pubmed/12345678") == "12345678"
    assert BiomedicalNormalizer.clean_pmid("9876543") == "9876543"
    assert BiomedicalNormalizer.clean_pmid(None) is None


def test_generate_deterministic_id() -> None:
    """Test ID determinism and collision resistance."""
    id1 = generate_deterministic_id(
        domain="medical",
        entity_type="doc",
        dataset_name="MedQuAD",
        unique_key="D001:1:Q01",
    )
    id2 = generate_deterministic_id(
        domain="medical",
        entity_type="doc",
        dataset_name="MedQuAD",
        unique_key="D001:1:Q01",
    )
    id3 = generate_deterministic_id(
        domain="medical",
        entity_type="qa",
        dataset_name="MedQuAD",
        unique_key="D001:1:Q01",
    )

    assert id1 == id2  # Deterministic
    assert id1 != id3  # doc vs qa separation
    assert id1.startswith("doc_med_medquad_")
    assert id3.startswith("qa_med_medquad_")
