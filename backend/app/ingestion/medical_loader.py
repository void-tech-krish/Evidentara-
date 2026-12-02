"""Medical knowledge corpus loader.

Provides backward-compatible interface wrapping MedQuADLoader.
"""

from pathlib import Path

from app.ingestion.loaders.medical_medquad import MedQuADLoader
from app.ingestion.schemas.document import DocumentRecord
from app.ingestion.schemas.question_answer import QuestionAnswerRecord


class MedicalLoader:
    """Loader for clinical and consumer medical text sources."""

    def __init__(self, data_dir: str | Path | None = None) -> None:
        self.data_dir = Path(data_dir) if data_dir else None
        self.loader = MedQuADLoader(raw_data_dir=self.data_dir)

    def load_documents(self) -> list[DocumentRecord]:
        """Load clinical and consumer health documents from MedQuAD."""
        _, docs, _ = self.loader.load_directory(directory_path=self.data_dir)
        return docs

    def load_qa_pairs(self) -> list[QuestionAnswerRecord]:
        """Load clinical QA pairs from MedQuAD."""
        qa_pairs, _, _ = self.loader.load_directory(directory_path=self.data_dir)
        return qa_pairs
