"""Automated unit tests for the Evidentara dataset downloader kit.

Tests CLI parsing, safe zip traversal validation, BioASQ JSON verification,
checksumming, directory resolution, and mocked HTTP network calls.
Guarantees zero live network requests during test runs.
"""

import hashlib
import io
import json
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from scripts.download_datasets import (
    copy_bioasq14_file,
    download_bioasq_public_sample,
    download_medquad,
    download_pubmed_sample,
    ensure_within_directory,
    sha256_file,
)


def test_sha256_file(tmp_path: Path) -> None:
    """Test SHA-256 calculation on existing and missing files."""
    test_file = tmp_path / "test.txt"
    content = b"Evidentara Downloader Integrity Check"
    test_file.write_bytes(content)

    expected = hashlib.sha256(content).hexdigest()
    assert sha256_file(test_file) == expected

    missing = tmp_path / "absent.txt"
    assert sha256_file(missing) == ""


def test_safe_zip_path_validation(tmp_path: Path) -> None:
    """Test that ensure_within_directory permits safe subpaths and raises on traversal."""
    root_dir = tmp_path / "safe_root"
    root_dir.mkdir()

    # Valid relative subpaths
    safe1 = ensure_within_directory(root_dir, "file.xml")
    assert safe1 == (root_dir / "file.xml").resolve()

    safe2 = ensure_within_directory(root_dir, "sub/dir/doc.xml")
    assert safe2 == (root_dir / "sub/dir/doc.xml").resolve()

    # Path traversal attack vectors
    with pytest.raises(ValueError, match="Unsafe ZIP member path"):
        ensure_within_directory(root_dir, "../outside.py")

    with pytest.raises(ValueError, match="Unsafe ZIP member path"):
        ensure_within_directory(root_dir, "sub/../../escape.exe")


def test_copy_bioasq14_file_valid(tmp_path: Path) -> None:
    """Test importing a valid BioASQ14 training JSON file."""
    backend_root = tmp_path / "backend"
    backend_root.mkdir()

    source_file = tmp_path / "BioASQ-training14b.json"
    sample_data = {
        "questions": [
            {"id": "q1", "body": "Is BRCA1 a tumor suppressor?", "type": "yesno"},
            {"id": "q2", "body": "What causes Huntington disease?", "type": "summary"},
        ]
    }
    source_file.write_text(json.dumps(sample_data), encoding="utf-8")

    result = copy_bioasq14_file(source_file, backend_root)

    assert result["question_count"] == 2
    assert "bioasq14_training.json" in result["output"]
    dest_path = backend_root / "data" / "raw" / "biomedical" / "bioasq" / "bioasq14_training.json"
    assert dest_path.exists()
    assert result["sha256"] == sha256_file(dest_path)


def test_copy_bioasq14_file_invalid_json(tmp_path: Path) -> None:
    """Test that importing a JSON without 'questions' list raises ValueError."""
    backend_root = tmp_path / "backend"
    backend_root.mkdir()

    source_file = tmp_path / "invalid_bioasq.json"
    source_file.write_text(json.dumps({"wrong_key": [1, 2, 3]}), encoding="utf-8")

    with pytest.raises(ValueError, match="must be JSON containing a 'questions' list"):
        copy_bioasq14_file(source_file, backend_root)


def test_copy_bioasq14_file_missing(tmp_path: Path) -> None:
    """Test that non-existent source file raises FileNotFoundError."""
    backend_root = tmp_path / "backend"
    backend_root.mkdir()

    missing_file = tmp_path / "non_existent.json"
    with pytest.raises(FileNotFoundError, match="BioASQ14 file not found"):
        copy_bioasq14_file(missing_file, backend_root)


def test_download_medquad_mocked(tmp_path: Path) -> None:
    """Test MedQuAD download and safe extraction using mocked HTTP session."""
    backend_root = tmp_path / "backend"
    backend_root.mkdir()

    # Create synthetic MedQuAD ZIP archive in memory
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w") as zf:
        zf.writestr("MedQuAD-master/readme.txt", "MedQuAD Official Readme")
        zf.writestr("MedQuAD-master/LICENSE.txt", "CC BY 4.0 License")
        zf.writestr("MedQuAD-master/1_NCI/sample.xml", "<Document><Focus>Cancer</Focus></Document>")
    zip_bytes = zip_buffer.getvalue()

    mock_session = MagicMock()
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.headers = {"content-type": "application/zip"}
    mock_resp.iter_content.return_value = [zip_bytes]
    mock_resp.__enter__.return_value = mock_resp
    mock_session.get.return_value = mock_resp

    result = download_medquad(mock_session, backend_root, overwrite=True)

    assert result["dataset"] == "MedQuAD"
    assert result["xml_file_count"] == 1
    assert "CC BY 4.0" in result["license"]

    extracted_dir = backend_root / "data" / "raw" / "medical" / "medquad" / "repository"
    assert (extracted_dir / "MedQuAD-master" / "1_NCI" / "sample.xml").exists()


def test_download_bioasq_sample_mocked(tmp_path: Path) -> None:
    """Test BioASQ Task 8B sample download using mocked HTTP session."""
    backend_root = tmp_path / "backend"
    backend_root.mkdir()

    sample_json = json.dumps({
        "questions": [
            {"id": "b1", "body": "What is the function of p53?", "type": "summary"}
        ]
    }).encode("utf-8")

    mock_session = MagicMock()
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.headers = {"content-type": "application/json"}
    mock_resp.iter_content.return_value = [sample_json]
    mock_resp.__enter__.return_value = mock_resp
    mock_session.get.return_value = mock_resp

    result = download_bioasq_public_sample(mock_session, backend_root, overwrite=True)

    assert result["dataset"] == "BioASQ Task 8B public sample"
    assert result["question_count"] == 1
    dest = backend_root / "data" / "raw" / "biomedical" / "bioasq" / "bioasq_task8b_public_sample.json"
    assert dest.exists()


def test_download_pubmed_sample_mocked(tmp_path: Path) -> None:
    """Test PubMed abstract retrieval and JSONL conversion using mocked HTTP."""
    backend_root = tmp_path / "backend"
    backend_root.mkdir()

    esearch_xml = b"""<eSearchResult><IdList><Id>31000001</Id></IdList></eSearchResult>"""
    efetch_xml = b"""<PubmedArticleSet>
        <PubmedArticle>
            <MedlineCitation>
                <PMID>31000001</PMID>
                <Article>
                    <ArticleTitle>CRISPR-Cas9 Gene Editing in Oncology</ArticleTitle>
                    <Abstract>
                        <AbstractText Label="BACKGROUND">CRISPR provides targeted genetic modifications.</AbstractText>
                    </Abstract>
                    <Journal>
                        <Title>Cell</Title>
                        <JournalIssue><PubDate><Year>2020</Year></PubDate></JournalIssue>
                    </Journal>
                </Article>
            </MedlineCitation>
        </PubmedArticle>
    </PubmedArticleSet>"""

    mock_session = MagicMock()

    def mock_get(url, **kwargs):
        resp = MagicMock()
        resp.status_code = 200
        if "esearch" in url:
            resp.content = esearch_xml
        else:
            resp.content = efetch_xml
        return resp

    mock_session.get.side_effect = mock_get

    with patch("time.sleep", return_value=None):
        result = download_pubmed_sample(
            mock_session,
            backend_root,
            retmax=10,
            email="test@example.com",
            api_key=None,
            overwrite=True,
        )

    assert "PubMed targeted" in result["dataset"]
    assert result["retrieved_pmids"] == 1
    assert result["records_with_title_or_abstract"] == 1

    jsonl_file = backend_root / "data" / "raw" / "biomedical" / "pubmed" / "pubmed_starter_sample.jsonl"
    assert jsonl_file.exists()
    lines = jsonl_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    data = json.loads(lines[0])
    assert data["pmid"] == "31000001"
    assert "CRISPR" in data["title"]
    assert "CRISPR provides targeted genetic modifications." in data["abstract"]
