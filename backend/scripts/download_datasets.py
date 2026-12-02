#!/usr/bin/env python3
"""Download public starter datasets for Evidentara.

Place this file at backend/scripts/download_datasets.py and run it from
E:\\MedBioRAG\\backend with the project's Python environment activated.

The script downloads:
- MedQuAD public GitHub repository (CC BY 4.0; retain attribution and exclusions)
- Public BioASQ Task 8B sample (legacy sample for loader development only)
- A small PubMed abstract sample via NCBI E-utilities

The full BioASQ 14b (2026) development/training set is registration-gated.
Use --bioasq14-file after downloading it through your own BioASQ account.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

MEDQUAD_ZIP_URLS = [
    "https://github.com/abachaa/MedQuAD/archive/refs/heads/master.zip",
    "https://codeload.github.com/abachaa/MedQuAD/zip/refs/heads/master",
]
BIOASQ_SAMPLE_URL = "https://participants-area.bioasq.org/download/sampleData/task1b/"
EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
PUBMED_QUERY = (
    '(("molecular biology"[Title/Abstract]) OR '
    '("protein structure and function"[Title/Abstract]) OR '
    '("insulin receptor signaling"[Title/Abstract]) OR '
    '("genetic mutations"[Title/Abstract]) OR '
    '("gene expression"[Title/Abstract]) OR '
    '("cellular signaling"[Title/Abstract]) OR '
    '("molecular mechanisms of disease"[Title/Abstract]) OR '
    '("biomedical artificial intelligence"[Title/Abstract])) '
    'AND ("2020/01/01"[Date - Publication] : "3000"[Date - Publication])'
)
USER_AGENT = "Evidentara-ResearchPrototype/0.1 (dataset-ingestion; contact: update-with-your-email)"


def utc_now() -> str:
    """Return current UTC timestamp in ISO 8601 format."""
    return datetime.now(UTC).isoformat()


def sha256_file(path: Path) -> str:
    """Compute SHA-256 checksum of a file."""
    if not path.is_file():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_within_directory(root: Path, member_name: str) -> Path:
    """Validate ZIP member path to prevent zip-slip directory traversal vulnerabilities."""
    target = (root / member_name).resolve()
    root_resolved = root.resolve()
    if target != root_resolved and root_resolved not in target.parents:
        raise ValueError(f"Unsafe ZIP member path: {member_name}")
    return target


def download_file(
    session: requests.Session,
    urls: list[str],
    destination: Path,
    overwrite: bool = False,
) -> str:
    """Download a file with partial download protection, timeout, and overwrite guard."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        print(f"File already exists: {destination} ({destination.stat().st_size:,} bytes). Skipping download (use --overwrite to force).")
        return urls[0] if urls else ""

    last_error: Exception | None = None
    for url in urls:
        temp_path = destination.with_suffix(destination.suffix + ".part")
        try:
            print(f"Downloading: {url}")
            with session.get(url, stream=True, timeout=(20, 180)) as response:
                response.raise_for_status()
                content_type = response.headers.get("content-type", "").lower()
                if "text/html" in content_type:
                    raise RuntimeError(f"Expected a data file, received HTML from {url}")
                with temp_path.open("wb") as output:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            output.write(chunk)
            temp_path.replace(destination)
            print(f"Saved: {destination} ({destination.stat().st_size:,} bytes)")
            return url
        except Exception as exc:  # noqa: BLE001 - try the alternate official URL
            last_error = exc
            temp_path.unlink(missing_ok=True)
            print(f"Download attempt failed: {exc}")
    raise RuntimeError(f"Could not download {destination.name}: {last_error}")


def download_medquad(
    session: requests.Session,
    backend_root: Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Download official MedQuAD GitHub repository archive and safely extract XML files."""
    target_dir = backend_root / "data" / "raw" / "medical" / "medquad"
    target_dir.mkdir(parents=True, exist_ok=True)
    archive = target_dir / "MedQuAD-master.zip"
    extracted_dir = target_dir / "repository"

    already_extracted = extracted_dir.exists() and any(extracted_dir.rglob("*.xml"))
    if already_extracted and not overwrite:
        print(f"MedQuAD repository already extracted at {extracted_dir}. Skipping download (use --overwrite to force).")
        source = "local_cache"
    else:
        source = download_file(session, MEDQUAD_ZIP_URLS, archive, overwrite=overwrite)
        extracted_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as zf:
            for member in zf.infolist():
                ensure_within_directory(extracted_dir, member.filename)
            zf.extractall(extracted_dir)

    readme_candidates = list(extracted_dir.rglob("readme.txt")) + list(extracted_dir.rglob("README*"))
    license_candidates = list(extracted_dir.rglob("LICENSE*"))
    xml_files = list(extracted_dir.rglob("*.xml"))
    result = {
        "dataset": "MedQuAD",
        "source_url": "https://github.com/abachaa/MedQuAD",
        "download_url_used": source,
        "license": "CC BY 4.0 (dataset repository); preserve source attribution and inspect source-specific terms",
        "archive": str(archive.relative_to(backend_root)) if archive.exists() else None,
        "extracted_to": str(extracted_dir.relative_to(backend_root)),
        "xml_file_count": len(xml_files),
        "readme_files": [str(p.relative_to(backend_root)) for p in readme_candidates[:5]],
        "license_files": [str(p.relative_to(backend_root)) for p in license_candidates[:5]],
        "sha256": sha256_file(archive) if archive.exists() else None,
        "notes": [
            "Repository describes 47,457 medical question-answer pairs from 12 NIH websites.",
            "Answers were removed from three subsets to respect MedlinePlus copyright: A.D.A.M. Medical Encyclopedia, MedlinePlus Drug Information, and MedlinePlus Herbal Medicine/Supplements.",
            "Do not reconstruct removed answers; retain attribution and inspect the repository README/LICENSE before reuse.",
        ],
    }
    print(f"MedQuAD extracted. XML files found: {len(xml_files)}")
    return result


def download_bioasq_public_sample(
    session: requests.Session,
    backend_root: Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Download official public BioASQ Task 8B sample for parser testing."""
    target_dir = backend_root / "data" / "raw" / "biomedical" / "bioasq"
    target_dir.mkdir(parents=True, exist_ok=True)
    destination = target_dir / "bioasq_task8b_public_sample.json"

    source = download_file(session, [BIOASQ_SAMPLE_URL], destination, overwrite=overwrite)
    with destination.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    questions = payload.get("questions") if isinstance(payload, dict) else None
    if not isinstance(questions, list):
        raise ValueError("Downloaded BioASQ sample does not contain a 'questions' list")
    return {
        "dataset": "BioASQ Task 8B public sample",
        "source_url": source,
        "license_note": "BioASQ states its data resources are distributed under CC BY 2.5; preserve attribution and cite BioASQ papers.",
        "output": str(destination.relative_to(backend_root)),
        "question_count": len(questions),
        "sha256": sha256_file(destination),
        "warning": "This is an older Task 8B public sample for parser/prototype testing, NOT the BioASQ14 Task 14b 2026 training dataset.",
    }


def xml_text(element: ET.Element | None) -> str | None:
    """Extract clean text content from XML element."""
    if element is None:
        return None
    text = "".join(element.itertext()).strip()
    return text or None


def pubmed_record(article: ET.Element) -> dict[str, Any] | None:
    """Parse single PubmedArticle XML node into structured biomedical abstract record."""
    citation = article.find("MedlineCitation")
    if citation is None:
        return None
    pmid = xml_text(citation.find("PMID"))
    article_node = citation.find("Article")
    if not pmid or article_node is None:
        return None
    title = xml_text(article_node.find("ArticleTitle"))
    abstract_node = article_node.find("Abstract")
    if abstract_node is None:
        abstract = None
    else:
        parts: list[str] = []
        for item in abstract_node.findall("AbstractText"):
            label = item.attrib.get("Label") or item.attrib.get("NlmCategory")
            text = xml_text(item)
            if text:
                parts.append(f"{label}: {text}" if label else text)
        abstract = "\n".join(parts) or None
    journal = xml_text(article_node.find("Journal/Title"))
    pub_date = article_node.find("Journal/JournalIssue/PubDate")
    year = None
    if pub_date is not None:
        year = xml_text(pub_date.find("Year")) or xml_text(pub_date.find("MedlineDate"))
    authors: list[str] = []
    for author in article_node.findall("AuthorList/Author"):
        collective = xml_text(author.find("CollectiveName"))
        last = xml_text(author.find("LastName"))
        fore = xml_text(author.find("ForeName"))
        name = collective or " ".join(part for part in [fore, last] if part)
        if name:
            authors.append(name)
    dois = []
    for eid in article_node.findall("ELocationID"):
        if eid.attrib.get("EIdType", "").lower() == "doi":
            value = xml_text(eid)
            if value:
                dois.append(value)
    if not title and not abstract:
        return None
    return {
        "record_id": f"pubmed:{pmid}",
        "domain": "biomedical",
        "record_type": "article_abstract",
        "pmid": pmid,
        "title": title,
        "abstract": abstract,
        "journal": journal,
        "publication_year": year,
        "authors": authors,
        "doi": dois[0] if dois else None,
        "source_name": "PubMed / NCBI",
        "source_url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        "retrieved_at": utc_now(),
        "rights_note": "PubMed citations/abstracts may carry publisher-specific rights. Check article-level rights before redistribution or public hosting.",
    }


def download_pubmed_sample(
    session: requests.Session,
    backend_root: Path,
    retmax: int,
    email: str | None,
    api_key: str | None,
    overwrite: bool = False,
    output_name: str = "pubmed_starter_sample",
    custom_query: str | None = None,
) -> dict[str, Any]:
    """Retrieve PubMed abstract sample via NCBI Entrez E-utilities with batching & rate limiting."""
    if retmax < 1 or retmax > 1000:
        raise ValueError("--pubmed-retmax must be between 1 and 1000 for this script")
    target_dir = backend_root / "data" / "raw" / "biomedical" / "pubmed"
    target_dir.mkdir(parents=True, exist_ok=True)
    output = target_dir / f"{output_name}.jsonl"
    raw_xml = target_dir / f"{output_name}.xml"

    if output.exists() and not overwrite:
        print(f"PubMed sample already exists at {output}. Skipping download (use --overwrite to force).")
        return {
            "dataset": f"PubMed targeted sample ({output_name}) (cached)",
            "source_url": "https://pubmed.ncbi.nlm.nih.gov/ and NCBI E-utilities",
            "jsonl_output": str(output.relative_to(backend_root)),
            "raw_xml_output": str(raw_xml.relative_to(backend_root)) if raw_xml.exists() else None,
            "sha256_jsonl": sha256_file(output),
            "status": "skipped_existing",
        }

    common = {"db": "pubmed", "tool": "Evidentara", "retmode": "xml"}
    if email:
        common["email"] = email
    if api_key:
        common["api_key"] = api_key

    query = custom_query or PUBMED_QUERY
    params = dict(common)
    params.update({"term": query, "retmax": str(retmax), "retstart": "0", "usehistory": "n"})
    esearch_url = f"{EUTILS_BASE}/esearch.fcgi"
    print(f"Searching PubMed for up to {retmax} abstracts...")
    search_response = session.get(esearch_url, params=params, timeout=(20, 60))
    search_response.raise_for_status()
    search_root = ET.fromstring(search_response.content)
    pmids = [node.text for node in search_root.findall(".//IdList/Id") if node.text]
    time.sleep(0.4)
    if not pmids:
        raise RuntimeError("PubMed search returned no PMIDs. Check network or query.")

    print(f"NCBI returned {len(pmids)} PMIDs. Fetching in batches of 25...")
    records = []
    xml_chunks: list[bytes] = []
    batch_size = 25
    for i in range(0, len(pmids), batch_size):
        chunk = pmids[i : i + batch_size]
        fetch_params = dict(common)
        fetch_params.update({"id": ",".join(chunk), "rettype": "abstract"})
        max_retries = 4
        fetch_response = None
        for attempt in range(1, max_retries + 1):
            try:
                fetch_response = session.get(f"{EUTILS_BASE}/efetch.fcgi", params=fetch_params, timeout=(20, 120))
                if fetch_response.status_code in (500, 502, 503, 504):
                    print(f"Transient HTTP {fetch_response.status_code} from NCBI on batch {i // batch_size + 1}. Attempt {attempt}/{max_retries}...")
                    if attempt == max_retries:
                        fetch_response.raise_for_status()
                    time.sleep(1.5 * attempt)
                    continue
                fetch_response.raise_for_status()
                break
            except (requests.RequestException, requests.Timeout) as exc:
                if attempt == max_retries:
                    raise
                print(f"Network error ({exc}) on batch {i // batch_size + 1}. Retrying (attempt {attempt}/{max_retries})...")
                time.sleep(1.5 * attempt)

        if fetch_response is not None:
            xml_chunks.append(fetch_response.content)
            fetch_root = ET.fromstring(fetch_response.content)
            for article in fetch_root.findall("PubmedArticle"):
                record = pubmed_record(article)
                if record:
                    records.append(record)
        time.sleep(0.4)

    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    raw_xml.write_bytes(b"\n".join(xml_chunks))

    return {
        "dataset": f"PubMed targeted sample ({output_name})",
        "source_url": "https://pubmed.ncbi.nlm.nih.gov/ and NCBI E-utilities",
        "query": query,
        "requested_records": retmax,
        "retrieved_pmids": len(pmids),
        "records_with_title_or_abstract": len(records),
        "jsonl_output": str(output.relative_to(backend_root)),
        "raw_xml_output": str(raw_xml.relative_to(backend_root)),
        "sha256_jsonl": sha256_file(output),
        "rights_note": "For local research ingestion only at first. PubMed abstracts may be copyrighted; verify each record's rights before redistribution or public deployment.",
    }


def copy_bioasq14_file(
    source_file: Path,
    backend_root: Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Validate and import a manually downloaded BioASQ14 training JSON file."""
    source_file = source_file.expanduser().resolve()
    if not source_file.is_file():
        raise FileNotFoundError(f"BioASQ14 file not found: {source_file}")
    with source_file.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    questions = payload.get("questions") if isinstance(payload, dict) else None
    if not isinstance(questions, list):
        raise ValueError("BioASQ14 file must be JSON containing a 'questions' list")
    target_dir = backend_root / "data" / "raw" / "biomedical" / "bioasq"
    target_dir.mkdir(parents=True, exist_ok=True)
    destination = target_dir / "bioasq14_training.json"
    if destination.exists() and not overwrite and source_file != destination.resolve():
        print(f"BioASQ14 destination already exists at {destination}. Skipping copy (use --overwrite to force).")
    elif source_file != destination.resolve():
        shutil.copy2(source_file, destination)
    return {
        "dataset": "BioASQ14 Task 14b training/development dataset (user-supplied file)",
        "source_file": str(source_file),
        "output": str(destination.relative_to(backend_root)),
        "question_count": len(questions),
        "sha256": sha256_file(destination),
        "note": "Question count is read from the supplied file. Check its included README/version; official page currently describes the registered-user development set separately from the dataset table.",
    }


def main() -> int:
    """CLI entrypoint for dataset downloader."""
    parser = argparse.ArgumentParser(description="Download Evidentara public medical/biomedical starter datasets.")
    parser.add_argument("--medquad", action="store_true", help="Download public MedQuAD repository")
    parser.add_argument("--bioasq-sample", action="store_true", help="Download public legacy BioASQ Task 8B sample")
    parser.add_argument("--pubmed", action="store_true", help="Fetch a small PubMed abstract sample via E-utilities")
    parser.add_argument("--pubmed-retmax", type=int, default=100, help="Number of PubMed records to request (1-1000; default 100)")
    parser.add_argument("--pubmed-output-name", type=str, default="pubmed_starter_sample", help="Output file base name (default: pubmed_starter_sample)")
    parser.add_argument("--pubmed-query", type=str, default=None, help="Custom PubMed search expression")
    parser.add_argument("--email", default=os.getenv("NCBI_EMAIL"), help="Contact email for NCBI E-utilities (or set NCBI_EMAIL)")
    parser.add_argument("--api-key", default=os.getenv("NCBI_API_KEY"), help="Optional NCBI API key (or set NCBI_API_KEY)")
    parser.add_argument("--bioasq14-file", type=Path, help="Optional path to BioASQ14 training JSON downloaded after logging into BioASQ")
    parser.add_argument("--overwrite", action="store_true", help="Explicitly overwrite existing raw dataset files if already downloaded")
    args = parser.parse_args()

    if not any([args.medquad, args.bioasq_sample, args.pubmed, args.bioasq14_file]):
        parser.error("Select at least one: --medquad, --bioasq-sample, --pubmed, or --bioasq14-file")

    # Script is intended to live at backend/scripts/download_datasets.py.
    backend_root = Path(__file__).resolve().parents[1]
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "*/*"})
    report: dict[str, Any] = {
        "project": "Evidentara",
        "generated_at": utc_now(),
        "backend_root": str(backend_root),
        "datasets": [],
        "warnings": [
            "BioASQ public Task 8B sample is an older parser-development sample, not the 2026 Task 14b benchmark.",
            "BioASQ14 Task 14b development/training data requires BioASQ registration/login.",
            "PubMed abstracts can carry publisher-specific rights; do not redistribute without checking article-level terms.",
        ],
    }

    try:
        if args.medquad:
            report["datasets"].append(download_medquad(session, backend_root, overwrite=args.overwrite))
        if args.bioasq_sample:
            report["datasets"].append(download_bioasq_public_sample(session, backend_root, overwrite=args.overwrite))
        if args.pubmed:
            report["datasets"].append(
                download_pubmed_sample(
                    session,
                    backend_root,
                    args.pubmed_retmax,
                    args.email,
                    args.api_key,
                    overwrite=args.overwrite,
                    output_name=args.pubmed_output_name,
                    custom_query=args.pubmed_query,
                )
            )
        if args.bioasq14_file:
            report["datasets"].append(copy_bioasq14_file(args.bioasq14_file, backend_root, overwrite=args.overwrite))
    except Exception as exc:  # noqa: BLE001 - report failure and exit nonzero
        report["error"] = f"{type(exc).__name__}: {exc}"
        print(f"ERROR: {report['error']}", file=sys.stderr)
        return 1

    manifest_dir = backend_root / "research" / "dataset_reports"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / f"dataset_download_manifest_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    manifest_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nDownload summary:")
    for dataset in report["datasets"]:
        print(f"- {dataset['dataset']}")
        for key in ("output", "extracted_to", "xml_file_count", "question_count", "records_with_title_or_abstract"):
            if key in dataset:
                print(f"    {key}: {dataset[key]}")
    print(f"\nManifest: {manifest_path}")
    print("Keep the original datasets and attribution/licensing notes unchanged.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
