"""Biomedical dataset loader for BioASQ (Task 14b / biomedical semantic indexing and QA).

Parses official BioASQ JSON format, extracts scientific questions, exact answers,
ideal answer syntheses, and supporting literature snippets.
Separates benchmark QA records from snippet-based document retrieval passages.
"""

import json
from collections import Counter
from pathlib import Path
from typing import Any

from app.ingestion.manifest import DatasetManifest
from app.ingestion.normalization.biomedical_normalizer import (
    BiomedicalNormalizer,
)
from app.ingestion.normalization.medical_normalizer import (
    generate_deterministic_id,
)
from app.ingestion.schemas.document import DocumentRecord
from app.ingestion.schemas.question_answer import QuestionAnswerRecord


class BioASQLoader:
    """Ingests official BioASQ benchmark JSON datasets."""

    def __init__(self, raw_data_dir: Path | str | None = None) -> None:
        self.raw_data_dir = Path(raw_data_dir) if raw_data_dir else None

    def parse_json_file(
        self,
        file_path: Path,
    ) -> tuple[list[QuestionAnswerRecord], list[DocumentRecord], list[dict[str, Any]]]:
        """Parse a BioASQ JSON file.

        Supports standard structures:
        - `{"questions": [ ... ]}`
        - `[ ... ]` (direct list of questions)

        Returns:
            Tuple of (qa_records, doc_records, skipped_records_info)
        """
        qa_records: list[QuestionAnswerRecord] = []
        doc_records: list[DocumentRecord] = []
        skipped_records: list[dict[str, Any]] = []

        if not file_path.exists() or not file_path.is_file():
            skipped_records.append({
                "file": file_path.name,
                "reason": f"File does not exist: {file_path}",
            })
            return qa_records, doc_records, skipped_records

        try:
            with open(file_path, encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            skipped_records.append({
                "file": file_path.name,
                "reason": f"JSON parse error: {str(e)}",
            })
            return qa_records, doc_records, skipped_records

        questions_list: list[dict[str, Any]] = []
        if isinstance(data, dict):
            questions_list = data.get("questions", [])
        elif isinstance(data, list):
            questions_list = data
        else:
            skipped_records.append({
                "file": file_path.name,
                "reason": f"Unsupported JSON root type: {type(data).__name__}",
            })
            return qa_records, doc_records, skipped_records

        for idx, q_item in enumerate(questions_list):
            if not isinstance(q_item, dict):
                skipped_records.append({"index": idx, "reason": "item_not_a_dictionary"})
                continue

            q_id = str(q_item.get("id") or f"bioasq_{idx}")
            raw_body = q_item.get("body")
            if not raw_body or not str(raw_body).strip():
                skipped_records.append({"index": idx, "id": q_id, "reason": "empty_question_body"})
                continue

            clean_body = BiomedicalNormalizer.clean_text(str(raw_body))
            raw_type = q_item.get("type")
            clean_type = BiomedicalNormalizer.normalize_question_type(raw_type)

            # Extract ideal answer (can be list or string)
            ideal_ans_raw = q_item.get("ideal_answer")
            ideal_ans: str | None = None
            if isinstance(ideal_ans_raw, list) and ideal_ans_raw:
                ideal_ans = "\n\n".join(BiomedicalNormalizer.clean_text(str(a)) for a in ideal_ans_raw if str(a).strip())
            elif isinstance(ideal_ans_raw, str) and ideal_ans_raw.strip():
                ideal_ans = BiomedicalNormalizer.clean_text(ideal_ans_raw)

            # Extract exact answer
            raw_exact = q_item.get("exact_answer")
            clean_exact = BiomedicalNormalizer.normalize_exact_answer(raw_exact)

            # Documents and snippets
            doc_urls: list[str] = [str(d).strip() for d in q_item.get("documents", []) if str(d).strip()]
            snippets_list: list[dict[str, Any]] = q_item.get("snippets", [])
            clean_snippets: list[str] = []

            # Deterministic QA ID
            qa_id = generate_deterministic_id(
                domain="biomedical",
                entity_type="qa",
                dataset_name="BioASQ",
                unique_key=q_id,
            )

            # First PMID associated if any
            first_pmid: str | None = None
            if doc_urls:
                first_pmid = BiomedicalNormalizer.clean_pmid(doc_urls[0])

            # Process snippets as both QA evidence and retrievable document passages
            for s_idx, s in enumerate(snippets_list):
                if isinstance(s, dict):
                    s_text = s.get("text")
                    s_doc = s.get("document")
                elif isinstance(s, str):
                    s_text = s
                    s_doc = doc_urls[0] if doc_urls else None
                else:
                    continue

                if s_text and str(s_text).strip():
                    cleaned_snip = BiomedicalNormalizer.clean_text(str(s_text))
                    clean_snippets.append(cleaned_snip)

                    snippet_pmid = BiomedicalNormalizer.clean_pmid(s_doc) or first_pmid
                    snippet_url = (
                        f"https://pubmed.ncbi.nlm.nih.gov/{snippet_pmid}/"
                        if snippet_pmid
                        else (s_doc if s_doc and str(s_doc).startswith("http") else None)
                    )

                    doc_id = generate_deterministic_id(
                        domain="biomedical",
                        entity_type="doc",
                        dataset_name="BioASQ",
                        unique_key=f"{q_id}_snip_{s_idx}",
                    )

                    doc_rec = DocumentRecord(
                        record_id=doc_id,
                        domain="biomedical",
                        record_type="snippet",
                        title=f"BioASQ Evidence: {clean_body[:80]}",
                        text=cleaned_snip,
                        source_name="BioASQ Task 14b Literature Evidence",
                        source_url=snippet_url,
                        source_dataset="BioASQ-14b",
                        license="BioASQ Research License / Open Access Extracts",
                        metadata={
                            "bioasq_question_id": q_id,
                            "pmid": snippet_pmid,
                            "snippet_index": s_idx,
                        },
                    )
                    doc_records.append(doc_rec)

            qa_rec = QuestionAnswerRecord(
                record_id=qa_id,
                domain="biomedical",
                question=clean_body,
                question_type=clean_type,
                ideal_answer=ideal_ans,
                exact_answer=clean_exact,
                pmid=first_pmid,
                supporting_snippets=clean_snippets,
                source_name="BioASQ Biomedical Semantic QA",
                source_url=f"https://participants-area.bioasq.org/tasks/14b/question/{q_id}",
                source_dataset="BioASQ-14b",
                license="BioASQ Research License (Attribution Required)",
                metadata={
                    "bioasq_question_id": q_id,
                    "document_count": len(doc_urls),
                    "snippet_count": len(clean_snippets),
                },
            )
            qa_records.append(qa_rec)

        return qa_records, doc_records, skipped_records

    def load_file(
        self,
        file_path: Path,
    ) -> tuple[list[QuestionAnswerRecord], list[DocumentRecord], DatasetManifest]:
        """Load single BioASQ file and produce manifest."""
        qa_records, doc_records, skipped = self.parse_json_file(file_path)
        skipped_reasons = Counter(item.get("reason", "unknown") for item in skipped)

        manifest = DatasetManifest(
            dataset_name="BioASQ-14b",
            dataset_version="Task 14b",
            source_url="https://participants-area.bioasq.org/",
            license_declaration="BioASQ Challenge License / Attribution Required",
            input_record_count=len(qa_records) + len(skipped),
            successfully_processed_count=len(qa_records),
            skipped_record_count=len(skipped),
            details={
                "file_name": file_path.name,
                "skipped_reasons": dict(skipped_reasons),
                "generated_snippet_documents": len(doc_records),
            },
        )
        return qa_records, doc_records, manifest
