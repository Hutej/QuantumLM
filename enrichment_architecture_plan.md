# QuantumLM Stage 3: Corpus Enrichment Architecture

## 1. Current IR Schema Analysis

The Stage 2 extraction output (`processed/ir/*.json`) is serialized based on the `IRDocument` and `IRNode` schema.

### What Already Exists:
- **Hierarchical Tree Structure**: The document is a tree of `IRNode` objects (`root` -> `sections` -> `paragraphs`/`formulas`/`pictures`/`tables`/`captions`).
- **Basic Node Metadata**: Each node contains:
  - `id` (e.g., `node_1_95d132`)
  - `node_type` (`section_header`, `text`, `formula`, `picture`, `table`, `caption`, `list_item`, etc.)
  - `bbox` (bounding box coordinates)
  - `page_number`
  - `text` / `orig_text` (for text nodes)
  - `latex` (for formulas)
  - `markdown` (for tables)

### What is Missing (To be Enriched):
- **Image Context**: Links between `picture` nodes and their respective `caption` nodes. Surrounding text paragraphs are not explicitly associated with the images.
- **Structured Tables**: Tables currently only have raw markdown. Missing parsed representation (row count, col count, cell-level data).
- **Structured Equations**: Missing equation numbers (e.g., "(1)"), mathematical variables referenced, and explicit links to surrounding text.
- **Reference Resolution**: In-text mentions like "Figure 1", "Table II", or "Equation (4)" are just raw text. They need to be resolved to the exact node IDs of the targets.

## 2. Enrichment Strategy (Non-Destructive)

**Constraint**: The original IR must **never** be modified. 
**Strategy**: We will define an `EnrichedIRDocument` which encapsulates the original `IRDocument` and adds an `enrichments` registry. Each node in the original tree will remain untouched, but new metadata, associations, and parsed structures will be stored alongside it or linked by `node_id`.

## 3. Proposed Schema for Enriched IR

```python
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional

@dataclass
class ImageEnrichment:
    image_node_id: str
    caption_node_id: Optional[str]
    nearby_text_node_ids: List[str]
    references_in_text: List[str]  # Node IDs of paragraphs that mention this figure

@dataclass
class TableEnrichment:
    table_node_id: str
    caption_node_id: Optional[str]
    row_count: int
    col_count: int
    headers: List[str]
    cells: List[List[str]]  # 2D array of cell contents extracted from markdown

@dataclass
class EquationEnrichment:
    equation_node_id: str
    equation_number: Optional[str]
    surrounding_paragraph_ids: List[str]
    variables: List[str]

@dataclass
class ReferenceLink:
    source_node_id: str
    target_node_id: str
    mention_text: str       # e.g., "Figure 1"
    reference_type: str     # "figure", "table", "equation", "section", "citation"

@dataclass
class EnrichedIRDocument:
    document_id: str
    source_path: str
    original_ir_path: str   # Pointer to the immutable IR file
    
    # Enrichments are stored in registries, keyed by the original node ID
    images: Dict[str, ImageEnrichment] = field(default_factory=dict)
    tables: Dict[str, TableEnrichment] = field(default_factory=dict)
    equations: Dict[str, EquationEnrichment] = field(default_factory=dict)
    references: List[ReferenceLink] = field(default_factory=list)
    
    # Original IR document can be embedded or loaded dynamically
    # For standalone output, it might be embedded:
    ir: Dict[str, Any] = field(default_factory=dict)
```

## 4. Processing Pipeline

The pipeline will use a **Chain of Responsibility** or **Sequential Pipe** pattern.

```text
Input: quantum_corpus/processed/ir/*.json
       ↓
[ Load IR Document ]
       ↓
[ Image Enricher ]     -> Scans for `picture` & `caption` proximity, links them.
       ↓                  Identifies nearby text by bbox/tree-order.
[ Table Enricher ]     -> Parses table `markdown` into structured grids.
       ↓                  Links `table` to nearby `caption`.
[ Equation Enricher ]  -> Extracts equation numbers from `latex` or nearby text.
       ↓                  Identifies variables (future hook).
[ Reference Enricher ] -> Regex/NLP pass over `text` nodes to find "Fig X", "Eq Y".
       ↓                  Resolves string mentions to actual Node IDs.
[ Save Enriched IR ]
       ↓
Output: quantum_corpus/processed/enriched_ir/*.json
```

## 5. File Layout

A new independent package under `scripts/enrichment/`:

```text
scripts/
└── enrichment/
    ├── __init__.py
    ├── pipeline.py            # Main orchestrator (loads IR, runs pipes, saves output)
    ├── models.py              # EnrichedIRDocument and Enrichment Data Classes
    ├── enrichers/
    │   ├── __init__.py
    │   ├── base.py            # Abstract BaseEnricher class
    │   ├── image.py           # ImageEnricher
    │   ├── table.py           # TableEnricher
    │   ├── equation.py        # EquationEnricher
    │   └── reference.py       # ReferenceEnricher
    └── utils/
        ├── document_graph.py  # Helpers to query IR (e.g., get_next_sibling)
        └── markdown_parser.py # Logic for parsing Docling tables
```

## 6. Dependency Graph

- **Input Layer**: Depends on standard JSON module to load `processed/ir/*.json`.
- **Enrichment Modules**:
  - All modules depend on `models.py` (Enriched IR schema).
  - Modules do *not* depend on `scripts/extraction/*`. They treat the loaded JSON dict as a generic graph.
- **Output Layer**: Saves serialized `EnrichedIRDocument` to `processed/enriched_ir/*.json`.
- **External Dependencies**: 
  - `re` (Regex) for reference parsing and equation number extraction.
  - Potential future dependencies: `pandas` or markdown table parsers for robust table parsing.

## 7. Next Steps
Please review this architectural analysis. If approved, I will proceed to implement the `scripts/enrichment/` package exactly as designed, ensuring zero modifications to the existing extraction pipeline and IR cache.
