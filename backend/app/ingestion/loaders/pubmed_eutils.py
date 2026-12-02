"""PubMed literature fetcher integrating with official NCBI Entrez E-utilities.

Complies strictly with NCBI usage policies:
- Maximum 3 requests/second rate limit without API key.
- Batch requests for article retrieval.
- Configurable tool identification and contact email.
- Bounded exponential backoff on transient errors.
- Structured XML parsing for titles, multi-part abstracts, authors, and citation metadata.
"""

import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from datetime import UTC
from pathlib import Path
from typing import Any

import requests
from loguru import logger

from app.ingestion.manifest import DatasetManifest
from app.ingestion.normalization.biomedical_normalizer import (
    BiomedicalNormalizer,
)
from app.ingestion.normalization.medical_normalizer import (
    generate_deterministic_id,
)
from app.ingestion.schemas.document import DocumentRecord

NCBI_EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


class PubMedEUtilsFetcher:
    """Fetcher for biomedical abstracts via NCBI E-utilities."""

    def __init__(
        self,
        tool_name: str = "Evidentara",
        email: str = "research@evidentara.internal",
        api_key: str | None = None,
        timeout: int = 25,
        max_retries: int = 3,
        session_factory: Callable[[], requests.Session] | None = None,
    ) -> None:
        """Initialize PubMed E-utilities fetcher.

        Args:
            tool_name: Identification parameter sent to NCBI.
            email: Contact email sent to NCBI.
            api_key: Optional NCBI API key (raises limit to 10 req/s).
            timeout: HTTP request timeout in seconds.
            max_retries: Max attempts for transient errors.
            session_factory: Optional factory to inject mock sessions for testing.
        """
        self.tool_name = tool_name
        self.email = email
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = session_factory() if session_factory else requests.Session()

        # Enforce minimum delay between requests (NCBI policy: max 3 req/sec without API key)
        self.min_interval = 0.12 if api_key else 0.36
        self._last_request_time: float = 0.0

    def _wait_for_rate_limit(self) -> None:
        """Throttle requests to strictly adhere to NCBI rate limiting guidelines."""
        elapsed = time.time() - self._last_request_time
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_request_time = time.time()

    def _get_with_retry(self, endpoint: str, params: dict[str, Any]) -> requests.Response:
        """Execute GET request with rate limiting and exponential backoff on transient errors."""
        url = f"{NCBI_EUTILS_BASE}/{endpoint}.fcgi"
        full_params = {
            "tool": self.tool_name,
            "email": self.email,
            **params,
        }
        if self.api_key:
            full_params["api_key"] = self.api_key

        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            self._wait_for_rate_limit()
            try:
                response = self.session.get(url, params=full_params, timeout=self.timeout)
                if response.status_code == 429:
                    backoff = attempt * 2.0
                    logger.warning(f"NCBI 429 Rate Limit encountered. Backing off for {backoff:.1f}s...")
                    time.sleep(backoff)
                    continue

                response.raise_for_status()
                return response
            except (requests.Timeout, requests.ConnectionError) as exc:
                last_exc = exc
                backoff = attempt * 1.5
                logger.warning(f"NCBI request transient error (attempt {attempt}/{self.max_retries}): {exc}. Retrying in {backoff:.1f}s...")
                time.sleep(backoff)
            except requests.HTTPError as exc:
                logger.error(f"NCBI HTTP error {response.status_code}: {response.text[:200]}")
                raise exc

        if last_exc:
            raise last_exc
        raise RuntimeError("Failed to complete NCBI E-utilities request after retries.")

    def search_pubmed(self, query: str, max_results: int = 100) -> list[str]:
        """Search PubMed using esearch.fcgi and return matching PMIDs.

        Args:
            query: Medical/biomedical search expression.
            max_results: Max PMIDs to retrieve.

        Returns:
            List of numeric PMID strings.
        """
        params = {
            "db": "pubmed",
            "term": query,
            "retmode": "json",
            "retmax": min(max_results, 500),
            "sort": "pub_date",
        }
        resp = self._get_with_retry("esearch", params)
        data = resp.json()
        id_list = data.get("esearchresult", {}).get("idlist", [])
        return [str(pmid).strip() for pmid in id_list if str(pmid).strip()]

    def parse_pubmed_xml(self, xml_content: str | bytes) -> list[DocumentRecord]:
        """Parse NCBI efetch XML payload into normalized DocumentRecord instances."""
        documents: list[DocumentRecord] = []
        try:
            root = ET.fromstring(xml_content)
        except Exception as e:
            logger.error(f"Failed to parse PubMed XML: {e}")
            return documents

        for article_elem in root.findall(".//PubmedArticle"):
            # Extract PMID
            pmid_elem = article_elem.find(".//MedlineCitation/PMID")
            if pmid_elem is None or not pmid_elem.text:
                continue
            pmid = pmid_elem.text.strip()

            # Extract Title
            title_elem = article_elem.find(".//Article/ArticleTitle")
            title = title_elem.text.strip() if title_elem is not None and title_elem.text else f"PubMed Article {pmid}"
            title = BiomedicalNormalizer.clean_text(title)

            # Extract Abstract (support multi-section structured abstracts)
            abstract_parts: list[str] = []
            for abs_elem in article_elem.findall(".//Article/Abstract/AbstractText"):
                label = abs_elem.attrib.get("Label")
                text = abs_elem.text or ""
                # Also include tail/child texts if present
                for child in abs_elem:
                    if child.text:
                        text += " " + child.text
                    if child.tail:
                        text += " " + child.tail

                text_clean = BiomedicalNormalizer.clean_text(text)
                if text_clean:
                    if label:
                        abstract_parts.append(f"{label.capitalize()}: {text_clean}")
                    else:
                        abstract_parts.append(text_clean)

            if not abstract_parts:
                # Skip articles without an abstract
                continue

            full_abstract = "\n\n".join(abstract_parts)

            # Extract Journal & Publication Date
            journal_elem = article_elem.find(".//Article/Journal/Title")
            journal = journal_elem.text.strip() if journal_elem is not None and journal_elem.text else "PubMed Indexed Journal"

            pub_year: str | None = None
            year_elem = article_elem.find(".//Article/Journal/JournalIssue/PubDate/Year")
            if year_elem is not None and year_elem.text:
                pub_year = year_elem.text.strip()
            else:
                medline_date = article_elem.find(".//Article/Journal/JournalIssue/PubDate/MedlineDate")
                if medline_date is not None and medline_date.text:
                    pub_year = medline_date.text.strip()[:4]

            # Extract Authors
            authors: list[str] = []
            for author_elem in article_elem.findall(".//Article/AuthorList/Author"):
                last_name = author_elem.find("LastName")
                initials = author_elem.find("Initials")
                if last_name is not None and last_name.text:
                    author_str = last_name.text.strip()
                    if initials is not None and initials.text:
                        author_str += f" {initials.text.strip()}"
                    authors.append(author_str)

            doc_id = generate_deterministic_id(
                domain="biomedical",
                entity_type="doc",
                dataset_name="PubMed",
                unique_key=pmid,
            )

            metadata: dict[str, Any] = {
                "pmid": pmid,
                "journal": journal,
                "authors": authors[:5],
            }

            doc = DocumentRecord(
                record_id=doc_id,
                domain="biomedical",
                record_type="abstract",
                title=title,
                text=full_abstract,
                source_name=f"PubMed: {journal}",
                source_url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                source_dataset="PubMed-NCBI",
                license="NLM Terms and Conditions / Open Literature Abstract",
                publication_date=pub_year,
                metadata=metadata,
            )
            documents.append(doc)

        return documents

    def fetch_abstracts(self, pmids: list[str], batch_size: int = 100) -> list[DocumentRecord]:
        """Fetch and parse PubMed abstracts in batches.

        Args:
            pmids: List of numeric PubMed IDs.
            batch_size: Number of PMIDs per efetch HTTP request.

        Returns:
            List of parsed DocumentRecord instances.
        """
        all_documents: list[DocumentRecord] = []
        if not pmids:
            return all_documents

        for i in range(0, len(pmids), batch_size):
            chunk = pmids[i : i + batch_size]
            params = {
                "db": "pubmed",
                "id": ",".join(chunk),
                "retmode": "xml",
            }
            try:
                resp = self._get_with_retry("efetch", params)
                batch_docs = self.parse_pubmed_xml(resp.content)
                all_documents.extend(batch_docs)
            except Exception as e:
                logger.error(f"Error fetching batch of {len(chunk)} PMIDs from NCBI: {e}")

        return all_documents

    def search_and_fetch(
        self,
        query: str,
        max_records: int = 100,
    ) -> tuple[list[DocumentRecord], DatasetManifest]:
        """Search PubMed and fetch matching article abstracts, returning records and manifest."""
        logger.info(f"Initiating NCBI PubMed search for '{query}' (limit: {max_records})...")
        pmids = self.search_pubmed(query=query, max_results=max_records)
        logger.info(f"NCBI returned {len(pmids)} PMIDs. Fetching article XML in batches...")

        docs = self.fetch_abstracts(pmids=pmids)

        manifest = DatasetManifest(
            dataset_name="PubMed-NCBI",
            dataset_version="E-utilities-2026",
            source_url="https://eutils.ncbi.nlm.nih.gov/entrez/eutils/",
            license_declaration="NLM Terms and Conditions / Subject to individual publisher copyrights",
            input_record_count=len(pmids),
            successfully_processed_count=len(docs),
            skipped_record_count=len(pmids) - len(docs),
            details={
                "search_query": query,
                "pmids_retrieved": pmids[:20],
                "abstracts_parsed": len(docs),
            },
        )
        return docs, manifest

    def load_local_file(self, file_path: Path) -> list[DocumentRecord]:
        """Parse local PubMed XML or JSONL file into DocumentRecord instances.

        Allows utilizing pre-downloaded PubMed abstract samples to eliminate
        redundant network overhead while strictly preserving data integrity.
        """
        if not file_path.exists():
            logger.warning(f"Local PubMed file not found: {file_path}")
            return []

        suffix = file_path.suffix.lower()
        if suffix == ".xml":
            return self.parse_pubmed_xml(file_path.read_bytes())

        if suffix == ".jsonl":
            import json
            from datetime import datetime
            documents: list[DocumentRecord] = []
            with open(file_path, encoding="utf-8") as f:
                for line in f:
                    clean = line.strip()
                    if not clean:
                        continue
                    try:
                        raw = json.loads(clean)
                        abstract_text = raw.get("abstract") or raw.get("text")
                        if not abstract_text or not str(abstract_text).strip():
                            continue

                        pmid = str(raw.get("pmid") or "").strip()
                        title = BiomedicalNormalizer.clean_text(str(raw.get("title") or f"PubMed Article {pmid}"))
                        clean_text = BiomedicalNormalizer.clean_text(str(abstract_text))
                        journal = raw.get("journal") or "PubMed Indexed Journal"

                        doc_id = generate_deterministic_id(
                            domain="biomedical",
                            entity_type="doc",
                            dataset_name="PubMed",
                            unique_key=pmid or title,
                        )

                        metadata: dict[str, Any] = {
                            "pmid": pmid,
                            "journal": journal,
                            "authors": raw.get("authors", [])[:5],
                        }
                        if raw.get("doi"):
                            metadata["doi"] = raw.get("doi")

                        doc = DocumentRecord(
                            record_id=doc_id,
                            domain="biomedical",
                            record_type="abstract",
                            title=title,
                            text=clean_text,
                            source_name=raw.get("source_name") or f"PubMed: {journal}",
                            source_url=raw.get("source_url") or (f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else None),
                            source_dataset="PubMed-NCBI",
                            license=raw.get("rights_note") or "NLM Terms and Conditions / Open Literature Abstract",
                            publication_date=str(raw.get("publication_year")) if raw.get("publication_year") else None,
                            retrieved_at=raw.get("retrieved_at") or datetime.now(UTC).isoformat(),
                            metadata=metadata,
                        )
                        documents.append(doc)
                    except Exception as err:
                        logger.warning(f"Error parsing local PubMed JSONL record: {err}")
            return documents

        logger.warning(f"Unsupported PubMed file format: {suffix}")
        return []
