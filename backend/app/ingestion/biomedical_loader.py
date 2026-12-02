"""Biomedical literature loader.

Provides backward-compatible interface wrapping BioASQLoader and PubMedEUtilsFetcher.
"""

from pathlib import Path

from app.ingestion.loaders.biomedical_bioasq import BioASQLoader
from app.ingestion.loaders.pubmed_eutils import PubMedEUtilsFetcher
from app.ingestion.schemas.document import DocumentRecord
from app.ingestion.schemas.question_answer import QuestionAnswerRecord


class BiomedicalLoader:
    """Loader for molecular biology and biochemical literature."""

    def __init__(self, data_dir: str | Path | None = None) -> None:
        self.data_dir = Path(data_dir) if data_dir else None
        self.bioasq_loader = BioASQLoader(raw_data_dir=self.data_dir)
        self.pubmed_fetcher = PubMedEUtilsFetcher()

    def load_bioasq(self, file_path: Path) -> tuple[list[QuestionAnswerRecord], list[DocumentRecord]]:
        """Load BioASQ JSON dataset."""
        qa, docs, _ = self.bioasq_loader.load_file(file_path)
        return qa, docs

    def search_pubmed(self, query: str, limit: int = 100) -> list[DocumentRecord]:
        """Search and fetch PubMed abstracts."""
        docs, _ = self.pubmed_fetcher.search_and_fetch(query=query, max_records=limit)
        return docs
