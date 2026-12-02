"""Medical dataset loader for MedQuAD (Medical Question Answering Dataset).

Parses official MedQuAD XML files from NIH subfolders (12 NIH Institutes),
extracts question-answer pairs and reference knowledge documents,
detects intentionally removed answers (e.g. MedlinePlus copyright restrictions),
and retains CC BY 4.0 licensing and source attribution.
"""

import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

from app.ingestion.manifest import DatasetManifest
from app.ingestion.normalization.medical_normalizer import (
    MedicalNormalizer,
    generate_deterministic_id,
)
from app.ingestion.schemas.document import DocumentRecord
from app.ingestion.schemas.question_answer import QuestionAnswerRecord

# NIH Institute names mapping for MedQuAD subfolders
NIH_SUBFOLDER_MAP = {
    "1_cancergov_qa": "NIH - National Cancer Institute (CancerGov)",
    "1_nih_nci": "NIH - National Cancer Institute (NCI)",
    "2_gard_qa": "NIH - Genetic and Rare Diseases Information Center (GARD)",
    "2_nih_nhlbi": "NIH - National Heart, Lung, and Blood Institute (NHLBI)",
    "3_ghr_qa": "NIH - Genetics Home Reference (GHR)",
    "3_nih_nih": "NIH - Office of Rare Diseases Research (GARD)",
    "4_mplus_health_topics_qa": "NIH - MedlinePlus Health Topics",
    "4_nih_niddk": "NIH - National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK)",
    "5_niddk_qa": "NIH - National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK)",
    "5_nih_ninds": "NIH - National Institute of Neurological Disorders and Stroke (NINDS)",
    "6_nih_niams": "NIH - National Institute of Arthritis and Musculoskeletal and Skin Diseases (NIAMS)",
    "6_ninds_qa": "NIH - National Institute of Neurological Disorders and Stroke (NINDS)",
    "7_nih_seniorhealth": "NIH - SeniorHealth",
    "7_seniorhealth_qa": "NIH - SeniorHealth",
    "8_cdc": "Centers for Disease Control and Prevention (CDC)",
    "8_nhlbi_qa_xml": "NIH - National Heart, Lung, and Blood Institute (NHLBI)",
    "9_cdc_qa": "Centers for Disease Control and Prevention (CDC)",
    "9_medlineplus_genetics": "NIH - MedlinePlus Genetics",
    "10_mplus_adam_qa": "NIH - MedlinePlus ADAM Medical Encyclopedia",
    "10_mplus_health_topics_qa": "NIH - MedlinePlus Health Topics",
    "11_mplusdrugs_qa": "NIH - MedlinePlus Drugs and Supplements",
    "12_mplusherbssupplements_qa": "NIH - MedlinePlus Herbs and Supplements",
    "12_mplusherbs_qa": "NIH - MedlinePlus Herbs and Supplements",
}


class MedQuADLoader:
    """Ingests and parses official MedQuAD XML records."""

    def __init__(self, raw_data_dir: Path | str | None = None) -> None:
        self.raw_data_dir = Path(raw_data_dir) if raw_data_dir else None

    def parse_xml_file(
        self,
        file_path: Path,
    ) -> tuple[list[QuestionAnswerRecord], list[DocumentRecord], list[dict[str, Any]]]:
        """Parse a single MedQuAD XML document.

        Args:
            file_path: Path to the .xml file.

        Returns:
            Tuple of (qa_records, doc_records, skipped_records_info)
        """
        qa_records: list[QuestionAnswerRecord] = []
        doc_records: list[DocumentRecord] = []
        skipped_records: list[dict[str, Any]] = []

        try:
            tree = ET.parse(file_path)
            root = tree.getroot()
        except Exception as e:
            skipped_records.append({
                "file": file_path.name,
                "reason": f"XML parse error: {str(e)}",
            })
            return qa_records, doc_records, skipped_records

        # Extract root-level document metadata
        doc_id = root.attrib.get("id") or file_path.stem
        parent_dir_name = file_path.parent.name.lower()
        source_name = NIH_SUBFOLDER_MAP.get(parent_dir_name, "NIH - MedlinePlus / National Institutes of Health")

        url_elem = root.find("URL")
        if url_elem is not None and url_elem.text and url_elem.text.strip():
            source_url = url_elem.text.strip()
        else:
            source_url = root.attrib.get("url") or root.attrib.get("URL")

        focus_elem = root.find("Focus")
        focus = focus_elem.text.strip() if focus_elem is not None and focus_elem.text else file_path.stem.replace("_", " ")

        # UMLS annotations if available
        umls_cuis: list[str] = []
        cui_elems = root.findall(".//UMLS/CUIs/CUI")
        for c in cui_elems:
            if c.text and c.text.strip():
                umls_cuis.append(c.text.strip())

        # Iterate QAPairs
        qa_pairs = root.findall(".//QAPair")
        if not qa_pairs:
            # Fallback for alternative MedQuAD XML structures
            qa_pairs = root.findall("QAPairs/QAPair")

        for qa_elem in qa_pairs:
            pid = qa_elem.attrib.get("pid", "1")
            q_elem = qa_elem.find("Question")
            a_elem = qa_elem.find("Answer")

            if q_elem is None or not q_elem.text or not q_elem.text.strip():
                skipped_records.append({
                    "file": file_path.name,
                    "pid": pid,
                    "reason": "missing_question_text",
                })
                continue

            raw_question = q_elem.text.strip()
            qid = q_elem.attrib.get("qid") or f"{doc_id}_{pid}"
            qtype = q_elem.attrib.get("qtype")

            # Check answer content
            raw_answer = a_elem.text if a_elem is not None else None

            # Detect removed answers (e.g. MedlinePlus copyright restrictions)
            if MedicalNormalizer.is_answer_removed_or_empty(raw_answer):
                skipped_records.append({
                    "file": file_path.name,
                    "pid": pid,
                    "qid": qid,
                    "reason": "copyright_removed_or_empty_answer",
                })
                continue

            # Clean question and answer
            clean_q = MedicalNormalizer.clean_text(raw_question)
            clean_a = MedicalNormalizer.clean_text(raw_answer)
            clean_qtype = MedicalNormalizer.normalize_question_type(qtype)

            unique_key = f"{doc_id}:{pid}:{qid}"
            qa_id = generate_deterministic_id(
                domain="medical",
                entity_type="qa",
                dataset_name="MedQuAD",
                unique_key=unique_key,
            )
            doc_record_id = generate_deterministic_id(
                domain="medical",
                entity_type="doc",
                dataset_name="MedQuAD",
                unique_key=unique_key,
            )

            metadata: dict[str, Any] = {
                "medquad_doc_id": doc_id,
                "medquad_pid": pid,
                "medquad_qid": qid,
                "subfolder": parent_dir_name,
            }
            if umls_cuis:
                metadata["umls_cuis"] = umls_cuis

            # QA benchmark record
            qa_rec = QuestionAnswerRecord(
                record_id=qa_id,
                domain="medical",
                question=clean_q,
                answer=clean_a,
                question_type=clean_qtype,
                question_focus=focus,
                source_name=source_name,
                source_url=source_url,
                source_dataset="MedQuAD",
                license="CC BY 4.0",
                metadata=metadata,
            )
            qa_records.append(qa_rec)

            # Document record for retrieval corpus (answer text indexed under focus topic)
            doc_rec = DocumentRecord(
                record_id=doc_record_id,
                domain="medical",
                record_type="encyclopedic",
                title=f"{focus}: {clean_q}",
                text=clean_a,
                source_name=source_name,
                source_url=source_url,
                source_dataset="MedQuAD",
                license="CC BY 4.0",
                metadata=metadata,
            )
            doc_records.append(doc_rec)

        return qa_records, doc_records, skipped_records

    def load_directory(
        self,
        directory_path: Path | None = None,
        max_files: int | None = None,
    ) -> tuple[list[QuestionAnswerRecord], list[DocumentRecord], DatasetManifest]:
        """Load and parse all MedQuAD XML files in a directory tree.

        Args:
            directory_path: Directory containing MedQuAD subfolders or XML files.
            max_files: Optional cap on files to process (useful for development/tests).

        Returns:
            Tuple of (qa_records, doc_records, dataset_manifest)
        """
        target_dir = Path(directory_path) if directory_path else self.raw_data_dir
        if not target_dir or not target_dir.exists():
            manifest = DatasetManifest(
                dataset_name="MedQuAD",
                dataset_version="47k",
                source_url="https://github.com/abachaa/MedQuAD",
                license_declaration="CC BY 4.0",
                skipped_record_count=0,
                details={"error": f"Directory not found: {target_dir}"},
            )
            return [], [], manifest

        xml_files = sorted(target_dir.rglob("*.xml"))
        if max_files:
            xml_files = xml_files[:max_files]

        all_qa: list[QuestionAnswerRecord] = []
        all_docs: list[DocumentRecord] = []
        skipped_reasons = Counter()
        total_input_pairs = 0
        seen_qa_ids: set[str] = set()
        duplicates = 0

        for f in xml_files:
            qa_recs, doc_recs, skipped = self.parse_xml_file(f)
            total_input_pairs += len(qa_recs) + len(skipped)

            for item in skipped:
                skipped_reasons[item.get("reason", "unknown")] += 1

            for qa in qa_recs:
                if qa.record_id in seen_qa_ids:
                    duplicates += 1
                else:
                    seen_qa_ids.add(qa.record_id)
                    all_qa.append(qa)

            for doc in doc_recs:
                all_docs.append(doc)

        manifest = DatasetManifest(
            dataset_name="MedQuAD",
            dataset_version="47k",
            source_url="https://github.com/abachaa/MedQuAD",
            license_declaration="CC BY 4.0",
            input_record_count=total_input_pairs,
            successfully_processed_count=len(all_qa),
            duplicate_count=duplicates,
            skipped_record_count=sum(skipped_reasons.values()),
            details={
                "xml_files_scanned": len(xml_files),
                "skipped_reasons": dict(skipped_reasons),
                "generated_documents": len(all_docs),
            },
        )

        return all_qa, all_docs, manifest
