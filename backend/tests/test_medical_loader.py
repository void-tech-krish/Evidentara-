"""Unit tests for MedQuAD medical XML loader."""

from pathlib import Path

from app.ingestion.loaders.medical_medquad import MedQuADLoader

VALID_MEDQUAD_XML = """<?xml version="1.0" encoding="UTF-8"?>
<Document id="D001" url="https://medlineplus.gov/ency/article/000123.htm">
    <Focus>Asthma in Children</Focus>
    <FocusAnnotations>
        <UMLS>
            <CUIs>
                <CUI>C0004096</CUI>
            </CUIs>
            <SemanticTypes>
                <SemanticType>Disease or Syndrome</SemanticType>
            </SemanticTypes>
            <SemanticGroup>Disorders</SemanticGroup>
        </UMLS>
    </FocusAnnotations>
    <QAPairs>
        <QAPair pid="1">
            <Question qid="D001-1" qtype="treatment">What are the treatments for Asthma in Children?</Question>
            <Answer>Inhaled corticosteroids and bronchodilators are standard maintenance therapies.</Answer>
        </QAPair>
        <QAPair pid="2">
            <Question qid="D001-2" qtype="symptoms">What are the symptoms of Asthma in Children?</Question>
            <Answer>Symptoms include shortness of breath, wheezing, and persistent coughing.</Answer>
        </QAPair>
    </QAPairs>
</Document>
"""

REMOVED_ANSWER_MEDQUAD_XML = """<?xml version="1.0" encoding="UTF-8"?>
<Document id="D002" url="https://medlineplus.gov/ency/article/000999.htm">
    <Focus>Hypertension</Focus>
    <QAPairs>
        <QAPair pid="1">
            <Question qid="D002-1" qtype="information">What is Hypertension?</Question>
            <Answer>Answer removed due to copyright restrictions.</Answer>
        </QAPair>
        <QAPair pid="2">
            <Question qid="D002-2" qtype="causes">What causes Hypertension?</Question>
            <Answer></Answer>
        </QAPair>
    </QAPairs>
</Document>
"""

EMPTY_QUESTION_MEDQUAD_XML = """<?xml version="1.0" encoding="UTF-8"?>
<Document id="D003">
    <Focus>Diabetes</Focus>
    <QAPairs>
        <QAPair pid="1">
            <Question qid="D003-1" qtype="treatment"></Question>
            <Answer>Insulin therapy and lifestyle changes.</Answer>
        </QAPair>
    </QAPairs>
</Document>
"""


def test_parse_valid_medquad_xml(tmp_path: Path) -> None:
    """Test parsing a valid MedQuAD XML with 2 QA pairs."""
    subfolder = tmp_path / "1_nih_nci"
    subfolder.mkdir()
    xml_file = subfolder / "test_doc.xml"
    xml_file.write_text(VALID_MEDQUAD_XML, encoding="utf-8")

    loader = MedQuADLoader()
    qa_records, doc_records, skipped = loader.parse_xml_file(xml_file)

    assert len(skipped) == 0
    assert len(qa_records) == 2
    assert len(doc_records) == 2

    qa1 = qa_records[0]
    assert qa1.domain == "medical"
    assert qa1.question == "What are the treatments for Asthma in Children?"
    assert qa1.answer == "Inhaled corticosteroids and bronchodilators are standard maintenance therapies."
    assert qa1.question_type == "treatment"
    assert qa1.question_focus == "Asthma in Children"
    assert qa1.license == "CC BY 4.0"
    assert qa1.source_url == "https://medlineplus.gov/ency/article/000123.htm"
    assert "NIH - National Cancer Institute" in qa1.source_name
    assert qa1.metadata.get("umls_cuis") == ["C0004096"]

    doc1 = doc_records[0]
    assert doc1.domain == "medical"
    assert doc1.record_type == "encyclopedic"
    assert "Asthma in Children" in doc1.title
    assert "Inhaled corticosteroids" in doc1.text
    assert doc1.license == "CC BY 4.0"


def test_parse_removed_answers_skipped(tmp_path: Path) -> None:
    """Test that records with removed/copyrighted answers are skipped without scraping or hallucinating."""
    xml_file = tmp_path / "removed.xml"
    xml_file.write_text(REMOVED_ANSWER_MEDQUAD_XML, encoding="utf-8")

    loader = MedQuADLoader()
    qa_records, doc_records, skipped = loader.parse_xml_file(xml_file)

    assert len(qa_records) == 0
    assert len(doc_records) == 0
    assert len(skipped) == 2
    for s in skipped:
        assert s["reason"] == "copyright_removed_or_empty_answer"


def test_parse_empty_question_skipped(tmp_path: Path) -> None:
    """Test that records lacking question text are skipped."""
    xml_file = tmp_path / "empty_q.xml"
    xml_file.write_text(EMPTY_QUESTION_MEDQUAD_XML, encoding="utf-8")

    loader = MedQuADLoader()
    qa_records, doc_records, skipped = loader.parse_xml_file(xml_file)

    assert len(qa_records) == 0
    assert len(skipped) == 1
    assert skipped[0]["reason"] == "missing_question_text"


def test_load_directory_with_manifest(tmp_path: Path) -> None:
    """Test directory-level scanning, duplicate prevention, and manifest production."""
    subfolder = tmp_path / "10_mplus_health_topics_qa"
    subfolder.mkdir()
    (subfolder / "doc1.xml").write_text(VALID_MEDQUAD_XML, encoding="utf-8")
    (subfolder / "doc2.xml").write_text(REMOVED_ANSWER_MEDQUAD_XML, encoding="utf-8")

    loader = MedQuADLoader(raw_data_dir=tmp_path)
    qa_records, doc_records, manifest = loader.load_directory()

    assert len(qa_records) == 2
    assert len(doc_records) == 2
    assert manifest.dataset_name == "MedQuAD"
    assert manifest.license_declaration == "CC BY 4.0"
    assert manifest.successfully_processed_count == 2
    assert manifest.skipped_record_count == 2
    assert manifest.details["xml_files_scanned"] == 2
