import os
import sys
import time
import json
from pathlib import Path

def main():
    report_lines = []
    report_lines.append("# Docling Playground Minimal Prototype Report\n")
    
    # 1. Imports
    try:
        from docling.document_converter import DocumentConverter
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.datamodel.base_models import InputFormat
    except ImportError as e:
        print(f"Failed to import Docling: {e}")
        return

    # Prepare inputs and outputs
    pdf_path = Path("quantum_corpus/papers/raw/error_correction/A Game of Surface Codes Large-Scale Quantum Computing with Lattice Surgery/paper.pdf")
    if not pdf_path.exists():
        # Fallback to any available PDF
        corpus_dir = Path("quantum_corpus/papers/raw")
        if corpus_dir.exists():
            pdfs = list(corpus_dir.rglob("*.pdf"))
            if pdfs:
                pdf_path = pdfs[0]
                
    if not pdf_path.exists():
        print("No PDF found to test. Place a PDF in quantum_corpus/papers/raw")
        return
        
    out_dir = Path("quantum_corpus/processed/debug")
    out_dir.mkdir(parents=True, exist_ok=True)
    dict_out = out_dir / "raw_docling_export.json"
    report_out = out_dir / "docling_playground_report.md"
    
    # 2. Construct PdfPipelineOptions dynamically
    pipeline_opts = PdfPipelineOptions()
    
    desired_options = {
        "do_ocr": False,
        "do_table_structure": True,
        "generate_pictures": False,
        "images_scale": 2.0
    }
    
    applied_options = {}
    unsupported_options = []
    
    for key, val in desired_options.items():
        if hasattr(pipeline_opts, key):
            setattr(pipeline_opts, key, val)
            applied_options[key] = val
        else:
            unsupported_options.append(key)
            
    # 3. Print every configured option
    report_lines.append("## Pipeline Configuration\n")
    report_lines.append("### Applied Options")
    for k, v in applied_options.items():
        report_lines.append(f"- `{k}`: {v}")
        print(f"Applied option: {k} = {v}")
        
    report_lines.append("\n### Unsupported/Missing Attributes")
    for k in unsupported_options:
        report_lines.append(f"- `{k}`")
        print(f"Unsupported option skipped: {k}")

    # Inspect the actual pipeline options object
    report_lines.append("\n### Full Configured Options Map")
    if hasattr(pipeline_opts, "model_dump"):
        dumped = pipeline_opts.model_dump()
        for k, v in dumped.items():
            report_lines.append(f"- `{k}`: {v}")
    elif hasattr(pipeline_opts, "dict"):
        dumped = pipeline_opts.dict()
        for k, v in dumped.items():
            report_lines.append(f"- `{k}`: {v}")
    
    # 4. Create DocumentConverter
    try:
        converter = DocumentConverter(format_options={InputFormat.PDF: pipeline_opts})
        report_lines.append("\n## Initialization\n- DocumentConverter created successfully.")
    except Exception as e:
        report_lines.append(f"\n## Initialization Error\n- Failed to create DocumentConverter: {e}")
        write_report(report_out, report_lines)
        return
        
    # 5. Convert one PDF & 6. Measure execution time
    report_lines.append(f"\n## Conversion Phase\n- Processing File: `{pdf_path.name}`")
    print(f"\nConverting: {pdf_path}")
    start_time = time.time()
    try:
        result = converter.convert(str(pdf_path))
        doc = result.document
        duration = time.time() - start_time
        report_lines.append(f"- Conversion Time: {duration:.2f} seconds")
        print(f"Conversion completed in {duration:.2f}s")
    except Exception as e:
        duration = time.time() - start_time
        report_lines.append(f"- Conversion failed after {duration:.2f} seconds: {e}")
        write_report(report_out, report_lines)
        return

    # 7. Print structural counts
    report_lines.append("\n## Detected Structure")
    
    # Extract counts safely based on what is available
    pages = getattr(doc, "pages", {})
    body_items = getattr(doc, "body", None)
    furniture_items = getattr(doc, "furniture", None)
    tables = getattr(doc, "tables", [])
    pictures = getattr(doc, "pictures", [])
    texts = getattr(doc, "texts", [])
    
    page_count = len(pages) if isinstance(pages, dict) else 0
    
    def count_children(group):
        if hasattr(group, "children"):
            return len(group.children)
        elif isinstance(group, list):
            return len(group)
        return 0
        
    body_count = count_children(body_items) if body_items else 0
    furn_count = count_children(furniture_items) if furniture_items else 0
    table_count = len(tables) if isinstance(tables, list) else 0
    picture_count = len(pictures) if isinstance(pictures, list) else 0
    text_count = len(texts) if isinstance(texts, list) else 0

    stats = {
        "Page Count": page_count,
        "Body Items (Direct Children)": body_count,
        "Furniture Items (Direct Children)": furn_count,
        "Tables": table_count,
        "Pictures": picture_count,
        "Text Items": text_count
    }
    
    print("\n--- Structural Counts ---")
    for k, v in stats.items():
        report_lines.append(f"- **{k}**: {v}")
        print(f"{k}: {v}")

    # 8. Iterate through the first 20 nodes
    report_lines.append("\n## First 20 Nodes (iterate_items)")
    report_lines.append("```text")
    print("\n--- First 20 Nodes ---")
    if hasattr(doc, "iterate_items"):
        count = 0
        try:
            for item, level in doc.iterate_items():
                if count >= 20:
                    break
                    
                cls_name = item.__class__.__name__
                label = getattr(item, "label", "N/A")
                
                prov = getattr(item, "prov", [])
                page_no = "N/A"
                has_bbox = False
                if prov and len(prov) > 0:
                    first_prov = prov[0]
                    page_no = getattr(first_prov, "page_no", "N/A")
                    has_bbox = getattr(first_prov, "bbox", None) is not None
                    
                line = f"[{count+1:02d}] Lvl:{level} | Class: {cls_name:<18} | Label: {str(label):<15} | Page: {page_no:<3} | BBox: {has_bbox}"
                report_lines.append(line)
                print(line)
                count += 1
        except Exception as e:
            err_msg = f"Error during iterate_items(): {e}"
            report_lines.append(err_msg)
            print(err_msg)
    else:
        err_msg = "DoclingDocument has no iterate_items() method."
        report_lines.append(err_msg)
        print(err_msg)
    report_lines.append("```")
    
    # 9. Save raw DoclingDocument
    if hasattr(doc, "export_to_dict"):
        try:
            raw_dict = doc.export_to_dict()
            with open(dict_out, "w", encoding="utf-8") as f:
                json.dump(raw_dict, f, indent=2)
            msg = f"\nRaw document exported to `{dict_out}` via `export_to_dict()`"
            report_lines.append(f"\n## Export\n- {msg}")
            print(msg)
        except Exception as e:
            err_msg = f"export_to_dict() failed: {e}"
            report_lines.append(f"\n## Export Error\n- {err_msg}")
            print(err_msg)
    else:
        err_msg = "export_to_dict not found on document object."
        report_lines.append(f"\n## Export Error\n- {err_msg}")
        print(err_msg)
        
    write_report(report_out, report_lines)

def write_report(path, lines):
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\nPlayground report written to: {path}")

if __name__ == "__main__":
    main()
