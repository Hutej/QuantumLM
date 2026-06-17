#!/usr/bin/env python3
"""
QuantumLM Debug Utility: Visualize Intermediate Representation (IR)
Produces a clean HTML report from an IR JSON file to manually inspect
extraction quality, structural integrity, and mathematical rendering.
"""

import os
import json
import argparse
from pathlib import Path

try:
    import markdown
    HAS_MARKDOWN = True
except ImportError:
    HAS_MARKDOWN = False

def render_html(ir_data: dict) -> str:
    doc_id = ir_data.get('document_id', 'Unknown')
    source = ir_data.get('source_path', 'Unknown')
    
    metadata = ir_data.get('metadata', {})
    parser_meta = ir_data.get('parser_metadata', {})
    quality = ir_data.get('quality_metrics', {})
    
    sections = ir_data.get('sections', [])
    paragraphs = ir_data.get('paragraphs', [])
    equations = ir_data.get('equations', [])
    tables = ir_data.get('tables', [])
    figures = ir_data.get('figures', [])

    # Start HTML
    html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>IR Debug: {doc_id}</title>
    <!-- MathJax for rendering equations -->
    <script src="https://polyfill.io/v3/polyfill.min.js?features=es6"></script>
    <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; padding: 2rem; max-width: 1200px; margin: 0 auto; color: #333; line-height: 1.6; }}
        h1, h2, h3 {{ color: #2c3e50; }}
        .header {{ border-bottom: 2px solid #2c3e50; padding-bottom: 1rem; margin-bottom: 2rem; }}
        
        .alert-warning {{ background-color: #fff3cd; color: #856404; padding: 15px; border-left: 5px solid #ffeeba; margin-bottom: 1rem; }}
        .alert-success {{ background-color: #d4edda; color: #155724; padding: 15px; border-left: 5px solid #c3e6cb; margin-bottom: 1rem; }}
        
        details {{ background: #fdfdfd; border: 1px solid #ddd; border-radius: 8px; padding: 15px; margin-bottom: 15px; box-shadow: 0 2px 4px rgba(0,0,0,0.02); }}
        summary {{ font-size: 1.2rem; font-weight: bold; cursor: pointer; outline: none; margin:-15px; padding: 15px; background: #f8f9fa; border-radius: 8px; }}
        details[open] summary {{ border-bottom-left-radius: 0; border-bottom-right-radius: 0; border-bottom: 1px solid #ddd; margin-bottom: 15px; }}
        
        .item-card {{ background: #fff; border: 1px solid #eee; padding: 15px; margin-bottom: 10px; border-radius: 5px; }}
        .tag {{ display: inline-block; background: #e9ecef; color: #495057; font-size: 0.8rem; padding: 2px 8px; border-radius: 12px; margin-right: 5px; }}
        
        table {{ border-collapse: collapse; width: 100%; margin-bottom: 1rem; }}
        th, td {{ border: 1px solid #dee2e6; padding: 8px; text-align: left; }}
        th {{ background-color: #f8f9fa; }}
        pre {{ background: #f4f4f4; padding: 10px; overflow-x: auto; border-radius: 4px; }}
        
        .math-block {{ font-size: 1.1em; background: #fff; padding: 10px; border-left: 3px solid #007bff; margin: 10px 0; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>IR Inspection Report</h1>
        <p><strong>Document ID:</strong> {doc_id}</p>
        <p><strong>Source File:</strong> {source}</p>
    </div>
"""

    # Quality & Warnings
    warnings = quality.get('warnings', [])
    if not quality.get('is_valid', True) or warnings:
        html += f"<div class='alert-warning'><strong>Extraction Warnings:</strong><ul>"
        for w in warnings:
            html += f"<li>{w}</li>"
        html += "</ul></div>"
    else:
        html += f"<div class='alert-success'><strong>Status:</strong> Extraction Validated. Quality Score: {quality.get('quality_score', 1.0)}</div>"

    # Metadata & Parser Meta
    html += "<details open><summary>Document & Parser Metadata</summary>"
    html += f"<div class='item-card'><h3>GROBID Metadata</h3><pre>{json.dumps(metadata, indent=2)}</pre></div>"
    html += f"<div class='item-card'><h3>Parser Metrics</h3><pre>{json.dumps(parser_meta, indent=2)}</pre></div>"
    html += "</details>"

    # Sections
    html += f"<details><summary>Sections ({len(sections)})</summary>"
    for sec in sections:
        html += f"<div class='item-card'><span class='tag'>Page {sec.get('page_start')}</span> <span class='tag'>Lvl {sec.get('level')}</span> <strong>{sec.get('title')}</strong></div>"
    html += "</details>"

    # Paragraphs (Limit display if too many to prevent lag, or just show all)
    html += f"<details><summary>Paragraphs ({len(paragraphs)})</summary>"
    for p in paragraphs:
        html += f"<div class='item-card'><span class='tag'>Page {p.get('page_number')}</span><p>{p.get('text')}</p></div>"
    html += "</details>"

    # Equations
    html += f"<details><summary>Equations ({len(equations)})</summary>"
    for eq in equations:
        latex = eq.get('latex', '')
        # Wrap in MathJax display math delimiters
        math_content = f"\\[ {latex} \\]"
        html += f"<div class='item-card math-block'><span class='tag'>Page {eq.get('page_number')}</span><span class='tag'>Conf: {eq.get('confidence', 'N/A')}</span><div>{math_content}</div></div>"
    html += "</details>"

    # Tables
    html += f"<details><summary>Tables ({len(tables)})</summary>"
    for tab in tables:
        md = tab.get('markdown', '')
        if HAS_MARKDOWN:
            rendered_table = markdown.markdown(md, extensions=['tables'])
        else:
            rendered_table = f"<pre>{md}</pre>"
        html += f"<div class='item-card'><span class='tag'>Page {tab.get('page_number')}</span><div style='margin-top:10px;'>{rendered_table}</div></div>"
    html += "</details>"

    # Figures
    html += f"<details><summary>Figures ({len(figures)})</summary>"
    for fig in figures:
        html += f"<div class='item-card'><span class='tag'>Page {fig.get('page_number')}</span> <p>Caption: {fig.get('caption', 'None')}</p></div>"
    html += "</details>"

    html += """
</body>
</html>
"""
    return html

def main():
    parser = argparse.ArgumentParser(description="Generate HTML Visualization of an IR JSON file.")
    parser.add_argument("ir_file", type=str, help="Path to the Intermediate Representation JSON file.")
    parser.add_argument("--out", type=str, default=None, help="Output HTML file path. Default: next to the IR file.")
    
    args = parser.parse_args()
    
    ir_path = Path(args.ir_file)
    if not ir_path.exists():
        print(f"Error: File not found at {ir_path}")
        return
        
    out_path = Path(args.out) if args.out else ir_path.with_suffix('.html')
    
    with open(ir_path, 'r', encoding='utf-8') as f:
        try:
            ir_data = json.load(f)
        except json.JSONDecodeError as e:
            print(f"Error parsing JSON: {e}")
            return
            
    print(f"Generating HTML report...")
    html_content = render_html(ir_data)
    
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
        
    print(f"Successfully generated visualization: {out_path}")
    if not HAS_MARKDOWN:
        print("Note: Install 'markdown' package for automatic table rendering: pip install markdown")

if __name__ == "__main__":
    main()
