import logging
import uuid
from typing import Dict
from models.ir import IntermediateRepresentation, IRSection, IRParagraph, IREquation, IRTable
from models.extraction_result import ExtractionResult

class IRBuilder:
    """Fuses outputs from isolated extractors into the unified QuantumLM IR."""
    
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)

    def _generate_id(self, prefix: str) -> str:
        return f"{prefix}_{uuid.uuid4().hex[:8]}"

    def build(self, document_id: str, source_path: str, results: Dict[str, ExtractionResult]) -> IntermediateRepresentation:
        self.logger.info(f"Constructing unified IR for {document_id}")
        
        ir = IntermediateRepresentation(document_id=document_id, source_path=source_path)
        
        # Merge Docling structure
        if "docling" in results and results["docling"].success:
            docling_data = results["docling"].data
            ir.parser_metadata["docling_confidence"] = results["docling"].confidence
            
            # Map Docling dict schema to IR datamodels
            # Docling export_to_dict() generally contains 'texts' and 'tables' arrays
            texts = docling_data.get("texts", [])
            current_section_id = None
            
            for item in texts:
                label = item.get("label", "")
                text_content = item.get("text", "")
                
                # Try to extract page number from provenance
                page_no = 1
                prov = item.get("prov", [])
                if prov and isinstance(prov, list):
                    page_no = prov[0].get("page_no", 1)
                
                if label in ["SectionHeader", "Title"]:
                    current_section_id = self._generate_id("sec")
                    ir.sections.append(IRSection(
                        id=current_section_id,
                        title=text_content,
                        level=1, 
                        page_start=page_no,
                        page_end=page_no
                    ))
                elif label == "Equation":
                    ir.equations.append(IREquation(
                        id=self._generate_id("eq"),
                        latex=text_content,
                        page_number=page_no,
                        confidence=1.0
                    ))
                else:
                    ir.paragraphs.append(IRParagraph(
                        id=self._generate_id("par"),
                        section_id=current_section_id,
                        text=text_content,
                        page_number=page_no
                    ))
            
            for table in docling_data.get("tables", []):
                # We extract the markdown string or fallback to raw text
                table_md = table.get("text", "")
                ir.tables.append(IRTable(
                    id=self._generate_id("tab"),
                    markdown=table_md,
                    page_number=1,
                    confidence=1.0
                ))
                
            if results["docling"].errors:
                ir.quality_metrics["docling_errors"] = results["docling"].errors

        # Merge GROBID metadata
        if "grobid" in results and results["grobid"].success:
            ir.metadata.update(results["grobid"].data)
            if results["grobid"].errors:
                ir.quality_metrics["grobid_errors"] = results["grobid"].errors
            
        return ir
