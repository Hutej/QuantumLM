# QuantumLM Stage 3: Corpus Enrichment Architecture (Version 2)
## Software Architecture Document

---

## 1. Executive Summary
This document outlines the Stage 3 (Corpus Enrichment) architecture for QuantumLM, transitioning from an initial type-specific pipeline to a highly scalable, generic enrichment framework. The objective is to design a resilient engine capable of supporting dozens of future enrichers (e.g., Vision, LLM, Knowledge Unit, Entity) without requiring foundational structural changes. The architecture emphasizes immutability of the Intermediate Representation (IR), Directed Acyclic Graph (DAG)-based dependency execution, shared indexing contexts, and decoupled storage.

## 2. Current Architecture Review (V1)
The V1 architecture proposed a linear, sequential pipeline of type-specific modules (Image, Table, Equation, Reference). It mandated the immutability of the underlying IR and suggested a decoupled storage approach using a standalone `scripts/enrichment/` package. While successfully establishing the boundary between Extraction (Stage 2) and Enrichment (Stage 3), it remained highly procedural and tightly coupled to the initial batch of enrichments.

## 3. Identified Weaknesses in V1
- **Procedural Scaling Limit:** Organizing the pipeline around specific enrichment types (e.g., "Image Enricher") leads to an infinitely growing, monolithic linear pipeline. 
- **Redundant Traversal:** Each module independently traversed the IR tree, causing $O(N \times E)$ time complexity (where $N$ is nodes, $E$ is enrichers).
- **Hardcoded Dependencies:** Ordering was implicit and manual. Adding a module that depends on both Equation and Image data would require manual pipeline restructuring.
- **Lack of Shared State:** No centralized indexing or spatial search mechanisms existed, forcing each module to reinvent node lookup and bounding box queries.
- **Brittle Failure Modes:** A linear pipeline typically fails sequentially; a failure in the Table enricher could block the independent Reference enricher.

## 4. Design Principles
1. **Immutability:** The Stage 2 IR is sacred. It is read-only.
2. **Decoupling:** Enrichers must be entirely ignorant of one another, communicating solely through explicit dependency contracts and registries.
3. **Memoized Context:** Traversal and spatial indexing are performed exactly once per document.
4. **DAG Execution:** Execution order is determined dynamically by a dependency graph.
5. **Idempotency:** Re-running an enricher on the same IR must produce the exact same registry output.
6. **Graceful Degradation:** The failure of an optional enricher should not halt the entire pipeline.

## 5. Overall Stage 3 Architecture V2
Stage 3 is re-architected as a **Generic Enrichment Engine**. It behaves similarly to a compiler optimization pipeline. 
The pipeline dynamically constructs a DAG of `BaseEnricher` modules based on their declared inputs and outputs. Before any enricher runs, an `EnrichmentContext` is built, providing $O(1)$ node lookups, spatial R-tree/KD-tree indices, and tree-traversal graphs. Enrichers output their findings into isolated, namespaced `Registries`. Finally, the `EnrichedIR` artifact is emitted, containing only pointers to the original IR and the populated registries.

## 6. Major Components
1. **Pipeline Orchestrator:** The DAG engine that parses configuration, resolves dependencies, and schedules enricher execution (parallel or sequential).
2. **Document Indexing Layer (DIL):** Pre-computes structural, semantic, and spatial indices over the IR.
3. **Enrichment Context:** A shared, read-only memory space passed to all enrichers, containing the IR and the DIL.
4. **BaseEnricher Abstract Interface:** The strict contract all current and future enrichers must implement.
5. **Registry Manager:** The centralized store where enrichers write their isolated outputs.
6. **Observability Agent:** Collects metrics, traces, and logs from the execution of the pipeline.

## 7. Component Responsibilities

### BaseEnricher Abstraction
- **Responsibilities:** Execute a single, distinct unit of logic (e.g., Reference Resolution) over the IR.
- **Inputs:** `EnrichmentContext` (Read-only IR + Indices), Configuration dict.
- **Outputs:** State updates committed to the `RegistryManager` via strict, namespaced data classes.
- **Lifecycle:** `validate_dependencies()` -> `initialize()` -> `execute(context, registry_writer)` -> `finalize()` -> `report_metrics()`.
- **Dependencies:** Explicitly declared static properties (e.g., `requires = ["spatial_index", "equation_enrichment"]`).
- **Error Handling:** Must catch internal exceptions, return a `Result` object (Success, Partial, Failure), and yield control back to the Orchestrator.
- **Versioning:** Enforces strict `__version__` variables bound to the logic schema.

### Enrichment Context
- Provides a shared, unified API for querying the document.
- **Capabilities:** $O(1)$ node lookup by ID, Page lookup, Spatial queries (`find_nodes_in_bbox()`), Tree traversal (`get_ancestors()`, `get_siblings()`).
- **Benefit:** Drastically improves performance by eliminating redundant tree walks and centralizing memory allocation.

### Document Indexing Layer
- Runs *before* any enrichers. Builds fast data structures over the IR.
- **Indices:**
  - `NodeIndex`: Hash map of ID to Node.
  - `SpatialIndex`: R-Tree for rapid 2D bounding box intersections.
  - `TopologyIndex`: Adjacency lists for parent/child/sibling relationships.
  - `TypeIndex`: Sets of node IDs grouped by `node_type`.

### Registry System
- Enrichments live entirely in namespaced registries (e.g., `registry.vision.images`, `registry.nlp.concepts`), never inside the original IR nodes.
- **Ownership:** A namespace is owned by the Enricher that creates it.
- **Multiple Contributions:** If multiple enrichers augment a single node (e.g., LLM and Regex both find concepts), they append to arrays within their respective namespaces, or a downstream "Resolver Enricher" merges them. Conflicts are structurally impossible because namespaces are isolated.

## 8. Dependency Graph
```text
[ Config ] ---> ( Pipeline Orchestrator )
                        |
[ Raw IR ] ---> ( Document Indexing Layer ) ---> [ Enrichment Context ]
                                                        |
                                       +----------------+----------------+
                                       |                |                |
                                [ Enricher A ]   [ Enricher B ]   [ Enricher C ]
                                       |                |                |
                                       +----------------+----------------+
                                                        |
                                              [ Registry Manager ]
                                                        |
                                                [ Enriched IR ]
```

## 9. Data Flow
1. **Load:** IR JSON is loaded into memory as immutable objects.
2. **Index:** DIL constructs spatial and topological indices.
3. **Schedule:** Orchestrator builds DAG. Nodes with 0 in-degree are queued.
4. **Execute:** Enrichers receive the Context, perform read-only queries, and write out detached Registry objects.
5. **Commit:** The Registry Manager serializes the namespaces into the final `EnrichedIR` schema.

## 10. Pipeline Lifecycle
The Orchestrator supports:
- **Dependency Ordering:** Topological sort of enrichers based on declared `requires` and `provides`.
- **Parallel Execution:** Branches of the DAG with no mutual dependencies execute asynchronously on worker threads/processes.
- **Incremental Execution:** If an `EnrichedIR` already exists, the Orchestrator computes a diff of module versions. It only executes modules whose versions bumped or whose upstream dependencies changed, pulling cached outputs for the rest.

## 11. Storage Architecture
The `EnrichedIR` will **only contain references** to the immutable IR. 
- **Storage Cost:** Storing copies would double the disk footprint. By only storing a `source_ir_hash` and `source_ir_uri`, storage scales linearly with the enrichments themselves.
- **Schema:** 
  ```json
  {
    "document_id": "uuid",
    "source_ir_hash": "sha256",
    "enrichment_metadata": { "pipeline_version": "2.0", "timestamp": "..." },
    "registries": {
      "equations": { ... },
      "references": { ... }
    }
  }
  ```

## 12. Registry Architecture
To avoid node-level schema bloat, the Registry uses an inverted index model.
Instead of: `Node -> { enrichments: { eq: {}, ref: {} } }`
We use: `Registry -> Namespace -> { NodeID: EnrichmentData }`.
This allows loading specific enrichment types into memory without loading the entire document's enrichment graph.

## 13. Versioning Strategy
Reproducibility is guaranteed via a multi-tiered versioning system:
- **Pipeline Version:** The overarching DAG configuration version.
- **Module Version:** Each `BaseEnricher` has a semver (e.g., `1.2.0`). Logic changes bump minor; schema changes bump major.
- **Cache Hash:** The cache key for an enrichment is `hash(IR_Document_Hash + Module_Version + Config_Hash)`. If any of these change, the specific DAG node is invalidated and rebuilt.

## 14. Caching Strategy
Caching is performed at the *Namespace/Enricher* level, not the document level. If the `ImageEnricher` takes 10 minutes (using a VLM) and the `ReferenceEnricher` takes 1 second, a change to the Reference Regex will only invalidate the Reference cache. The VLM outputs are seamlessly re-injected from the persistent Registry cache during DAG execution.

## 15. Extension Strategy
To add `ScientificConceptEnricher` two years from now:
1. Create `class ScientificConceptEnricher(BaseEnricher)`.
2. Declare `requires = ["nlp_tokenizer"]`, `provides = ["concepts"]`.
3. Implement `execute()`.
4. Register in `pipeline.yaml`.
**Zero** existing code requires modification. The Orchestrator automatically slots it into the DAG, the Context provides the data, and the Registry saves the output.

## 16. Failure Recovery
Configurable via the Orchestrator:
- `FailureMode.STRICT`: Any exception halts the pipeline. Used for critical passes (e.g., Base Tokenization).
- `FailureMode.TOLERANT`: Exceptions are caught, the stack trace is written to the Observability Agent, the specific namespace is marked "FAILED", and downstream dependents are skipped. Independent branches continue executing.
- `FailureMode.RETRY`: Supports transient failures (e.g., LLM network timeouts) with exponential backoff.

## 17. Performance Considerations
- **Memory:** Context sharing ensures the IR is loaded once per document.
- **Speed:** $O(\log N)$ spatial lookups via R-trees instead of $O(N)$ bounding box comparisons.
- **Throughput:** Independent enrichers run in parallel.

## 18. Testing Strategy
- **Unit Testing:** `BaseEnricher` subclasses are tested by injecting mocked `EnrichmentContexts` and asserting the exact contents of the resulting Registry dict. No file I/O required.
- **Integration Testing:** Running the DAG Orchestrator on a subset of 10 highly-complex benchmark IRs.
- **Regression Testing:** Automated diffs of the serialized Registry JSONs against a known "Golden Master" output.

## 19. Migration Plan from V1
1. Freeze V1 architectural definitions.
2. Implement the `EnrichmentContext` and `DocumentIndexingLayer`.
3. Implement the `PipelineOrchestrator` and `RegistryManager`.
4. Port existing V1 logic (Image, Table, Eq) into implementations of `BaseEnricher`.
5. Run the new V2 pipeline side-by-side with V1 logic, asserting functional parity.

## 20. Final Recommended Architecture
The transition from a monolithic linear pipe to a **DAG-driven, Context-sharing, Registry-based Engine** represents the most scalable approach for a decade-long research initiative. It establishes firm boundaries between the *data* (IR/Context), the *execution* (DAG Orchestrator), the *logic* (BaseEnrichers), and the *state* (Registry). This architecture directly supports seamless integration with future LLM/Multimodal stages, as those agents will simply query the unified Context and append to isolated Registries without fear of corrupting the canonical document representation.
