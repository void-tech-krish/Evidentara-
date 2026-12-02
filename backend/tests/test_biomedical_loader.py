"""Unit tests for BioASQ biomedical loader and PubMed E-utilities fetcher."""

import json
from pathlib import Path
from unittest.mock import MagicMock

from app.ingestion.loaders.biomedical_bioasq import BioASQLoader
from app.ingestion.loaders.pubmed_eutils import PubMedEUtilsFetcher

SAMPLE_BIOASQ_JSON = {
    "questions": [
        {
            "id": "55031181e9bde69634000014",
            "type": "yesno",
            "body": "Is the protein p53 involved in apoptosis?",
            "documents": [
                "http://www.ncbi.nlm.nih.gov/pubmed/29087512"
            ],
            "snippets": [
                {
                    "text": "p53 plays a pivotal role in the induction of apoptosis following DNA damage.",
                    "document": "http://www.ncbi.nlm.nih.gov/pubmed/29087512",
                    "offsetInBeginSection": 0,
                    "offsetInEndSection": 77
                }
            ],
            "ideal_answer": [
                "Yes, p53 is a well-established tumor suppressor that directly initiates apoptosis in damaged cells."
            ],
            "exact_answer": "yes"
        },
        {
            "id": "55031181e9bde69634000015",
            "type": "factoid",
            "body": "Which gene is primarily mutated in cystic fibrosis?",
            "documents": [
                "21098765"
            ],
            "snippets": [],
            "ideal_answer": "Cystic fibrosis is caused by mutations in the CFTR gene.",
            "exact_answer": [["CFTR"]]
        }
    ]
}

SAMPLE_PUBMED_XML = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE PubmedArticleSet PUBLIC "-//NLM//DTD PubMedArticle, 1st January 2024//EN" "https://dtd.nlm.nih.gov/ncbi/pubmed/out/pubmed_240101.dtd">
<PubmedArticleSet>
    <PubmedArticle>
        <MedlineCitation Status="MEDLINE" Owner="NLM">
            <PMID Version="1">29087512</PMID>
            <Article PubModel="Print-Electronic">
                <Journal>
                    <JournalIssue CitedMedium="Internet">
                        <PubDate>
                            <Year>2017</Year>
                        </PubDate>
                    </JournalIssue>
                    <Title>Nature Reviews Cancer</Title>
                </Journal>
                <ArticleTitle>The multifaceted roles of p53 in cell cycle arrest and apoptosis.</ArticleTitle>
                <Abstract>
                    <AbstractText Label="BACKGROUND">p53 is a major tumor suppressor protein that responds to diverse cellular stresses.</AbstractText>
                    <AbstractText Label="CONCLUSIONS">Therapeutic reactivation of p53 holds major promise in oncology.</AbstractText>
                </Abstract>
                <AuthorList CompleteYN="Y">
                    <Author ValidYN="Y">
                        <LastName>Kastenhuber</LastName>
                        <Initials>ER</Initials>
                    </Author>
                    <Author ValidYN="Y">
                        <LastName>Lowe</LastName>
                        <Initials>SW</Initials>
                    </Author>
                </AuthorList>
            </Article>
        </MedlineCitation>
    </PubmedArticle>
</PubmedArticleSet>
"""


def test_parse_valid_bioasq_json(tmp_path: Path) -> None:
    """Test parsing BioASQ JSON with yesno and factoid questions."""
    json_file = tmp_path / "bioasq_sample.json"
    json_file.write_text(json.dumps(SAMPLE_BIOASQ_JSON), encoding="utf-8")

    loader = BioASQLoader()
    qa_records, doc_records, manifest = loader.load_file(json_file)

    assert len(qa_records) == 2
    assert len(doc_records) == 1  # 1 snippet extracted as document

    # Test yesno record
    qa1 = qa_records[0]
    assert qa1.domain == "biomedical"
    assert qa1.question == "Is the protein p53 involved in apoptosis?"
    assert qa1.question_type == "yesno"
    assert qa1.exact_answer == "yes"
    assert qa1.pmid == "29087512"
    assert len(qa1.supporting_snippets) == 1
    assert "p53 plays a pivotal role" in qa1.supporting_snippets[0]

    # Test factoid record with nested list exact answer
    qa2 = qa_records[1]
    assert qa2.question_type == "factoid"
    assert qa2.exact_answer == "CFTR"
    assert qa2.pmid == "21098765"

    # Test snippet document record
    doc1 = doc_records[0]
    assert doc1.domain == "biomedical"
    assert doc1.record_type == "snippet"
    assert "p53 plays a pivotal role" in doc1.text
    assert doc1.source_url == "https://pubmed.ncbi.nlm.nih.gov/29087512/"


def test_parse_bioasq_missing_optional_fields(tmp_path: Path) -> None:
    """Test handling of BioASQ questions with missing ideal answers, exact answers, and snippets."""
    minimal_data = {
        "questions": [
            {
                "id": "minimal_001",
                "body": "What causes sickle cell anemia?",
                "type": "summary"
            }
        ]
    }
    json_file = tmp_path / "minimal.json"
    json_file.write_text(json.dumps(minimal_data), encoding="utf-8")

    loader = BioASQLoader()
    qa_records, doc_records, manifest = loader.load_file(json_file)

    assert len(qa_records) == 1
    assert len(doc_records) == 0
    assert qa_records[0].exact_answer is None
    assert qa_records[0].ideal_answer is None
    assert qa_records[0].supporting_snippets == []


def test_pubmed_eutils_fetcher_mocked() -> None:
    """Test PubMed search and abstract parsing using mocked HTTP sessions (no live network)."""
    mock_session = MagicMock()

    # Mock esearch response
    mock_search_resp = MagicMock()
    mock_search_resp.status_code = 200
    mock_search_resp.json.return_value = {
        "esearchresult": {
            "idlist": ["29087512"]
        }
    }

    # Mock efetch response
    mock_fetch_resp = MagicMock()
    mock_fetch_resp.status_code = 200
    mock_fetch_resp.content = SAMPLE_PUBMED_XML.encode("utf-8")

    def mock_get(url: str, **kwargs):
        if "esearch" in url:
            return mock_search_resp
        return mock_fetch_resp

    mock_session.get.side_effect = mock_get

    fetcher = PubMedEUtilsFetcher(session_factory=lambda: mock_session)
    docs, manifest = fetcher.search_and_fetch(query="p53 apoptosis", max_records=5)

    assert len(docs) == 1
    doc = docs[0]
    assert doc.domain == "biomedical"
    assert doc.record_type == "abstract"
    assert "The multifaceted roles of p53" in doc.title
    assert "Background: p53 is a major tumor suppressor protein" in doc.text
    assert "Conclusions: Therapeutic reactivation of p53" in doc.text
    assert doc.source_url == "https://pubmed.ncbi.nlm.nih.gov/29087512/"
    assert doc.publication_date == "2017"
    assert doc.metadata.get("pmid") == "29087512"
    assert "Kastenhuber ER" in doc.metadata.get("authors", [])
    assert manifest.successfully_processed_count == 1
