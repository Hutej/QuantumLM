"""
GrobidExtractor: Metadata-only parser using GROBID TEI XML API.

Implements retry with exponential backoff for transient failures.
Classifies failures into FailureCategory for pipeline recovery.
Reads config from extraction.yaml to avoid hardcoded values.
"""
import time
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path

from .base_extractor import BaseExtractor
from models.extraction_result import ExtractionResult, FailureCategory

try:
    import requests
except ImportError:
    requests = None


class GrobidExtractor(BaseExtractor):
    """Extracts strictly metadata (authors, affiliations, DOI, abstract) via GROBID TEI XML."""

    def extract(self, pdf_path: Path, context: dict) -> ExtractionResult:
        self.logger.info(f"GROBID: Starting extraction for {pdf_path.name}")

        if requests is None:
            return ExtractionResult(
                extractor_name="grobid", success=False, data=None, confidence=0.0,
                failure_category=FailureCategory.PARSER_FAILURE,
                errors=["requests library not installed."]
            )

        grobid_config = self.config.get('extractors', {}).get('grobid', {})
        api_url = grobid_config.get('api_url', "http://localhost:8070/api/processHeaderDocument")
        max_retries = grobid_config.get('max_retries', 3)
        retry_backoff = grobid_config.get('retry_backoff', 2.0)

        start_time = time.time()
        last_error = None

        for attempt in range(1, max_retries + 1):
            try:
                with open(pdf_path, 'rb') as f:
                    response = requests.post(api_url, files={'input': f}, timeout=60)

                if response.status_code == 200:
                    xml_data = response.text
                    metadata = self._parse_tei_xml(xml_data)
                    duration = time.time() - start_time

                    metadata["_raw_xml"] = xml_data

                    self.logger.info(f"GROBID: Metadata extracted in {duration:.1f}s for {pdf_path.name}")
                    return ExtractionResult(
                        extractor_name="grobid", success=True, data=metadata, confidence=0.9,
                        metadata={"api_url": api_url, "attempt": attempt},
                        duration_seconds=duration,
                    )
                else:
                    last_error = f"GROBID API returned {response.status_code}: {response.text[:200]}"
                    self.logger.warning(f"GROBID attempt {attempt}/{max_retries}: {last_error}")

            except requests.exceptions.ConnectionError as e:
                last_error = f"GROBID server unreachable at {api_url}: {e}"
                self.logger.warning(f"GROBID attempt {attempt}/{max_retries}: {last_error}")
            except requests.exceptions.Timeout as e:
                last_error = f"GROBID request timed out: {e}"
                self.logger.warning(f"GROBID attempt {attempt}/{max_retries}: {last_error}")
            except Exception as e:
                last_error = f"GROBID unexpected error: {e}"
                self.logger.warning(f"GROBID attempt {attempt}/{max_retries}: {last_error}")
                self.logger.debug(traceback.format_exc())

            if attempt < max_retries:
                backoff = retry_backoff * (2 ** (attempt - 1))
                self.logger.info(f"GROBID: Retrying in {backoff:.1f}s...")
                time.sleep(backoff)

        # Retries exhausted
        self.logger.warning(f"GROBID: Exhausted all {max_retries} retries. Gracefully skipping metadata extraction.")
        duration = time.time() - start_time
        return ExtractionResult(
            extractor_name="grobid", success=False, data=None, confidence=0.0,
            failure_category=FailureCategory.SERVICE_UNAVAILABLE,
            errors=[last_error or "GROBID extraction failed after all retries."],
            duration_seconds=duration,
        )

    def _parse_tei_xml(self, xml_content: str) -> dict:
        try:
            root = ET.fromstring(xml_content)
            ns = {'tei': 'http://www.tei-c.org/ns/1.0'}

            title_elem = root.find('.//tei:titleStmt/tei:title', ns)
            title = title_elem.text.strip() if title_elem is not None and title_elem.text else ""

            authors = []
            for author_elem in root.findall('.//tei:sourceDesc/tei:biblStruct/tei:analytic/tei:author', ns):
                first_name = author_elem.find('.//tei:forename', ns)
                last_name = author_elem.find('.//tei:surname', ns)
                name = ""
                if first_name is not None and first_name.text:
                    name += first_name.text + " "
                if last_name is not None and last_name.text:
                    name += last_name.text
                if name:
                    authors.append(name.strip())

            doi_elem = root.find('.//tei:idno[@type="DOI"]', ns)
            doi = doi_elem.text.strip() if doi_elem is not None and doi_elem.text else ""

            abstract_elem = root.find('.//tei:profileDesc/tei:abstract', ns)
            abstract = ""
            if abstract_elem is not None:
                abstract_parts = abstract_elem.itertext()
                abstract = " ".join(t.strip() for t in abstract_parts if t.strip())

            return {
                "grobid_title": title,
                "grobid_authors": authors,
                "grobid_doi": doi,
                "grobid_abstract": abstract,
            }
        except Exception as e:
            self.logger.warning(f"GROBID XML parsing failed: {e}")
            return {}
