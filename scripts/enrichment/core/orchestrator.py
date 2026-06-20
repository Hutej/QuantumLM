import json
import os
import hashlib
import inspect
from typing import List, Dict, Any, Type
from datetime import datetime, timezone

from models.ir import IRDocument, IRNode

from .config import EnrichmentConfig, FailureMode
from .logging import ObservabilityAgent
from .cache import CacheInterface
from .indexer import DocumentIndexBuilder
from .context import EnrichmentContext
from .registry import RegistryManager
from .enricher import BaseEnricher

class PipelineOrchestrator:
    """
    The DAG Engine for the Generic Enrichment Framework.
    Parses config, resolves dependencies, and schedules enricher execution.
    Currently implements sequential execution, but designed for DAG/batching future expansion.
    """
    def __init__(self, config: EnrichmentConfig):
        self.config = config
        self.observability = ObservabilityAgent()
        self.cache = CacheInterface()
        self.index_builder = DocumentIndexBuilder()
        self._enricher_classes: Dict[str, Type[BaseEnricher]] = {}
        
    def register_enricher(self, enricher_cls: Type[BaseEnricher]):
        """Registers an enricher class."""
        self._enricher_classes[enricher_cls.name] = enricher_cls
        
    def _compute_ir_hash(self, ir_doc: Dict[str, Any]) -> str:
        # A simple hash based on the raw string for demonstration
        # In production, this should be a stable schema-aware hash
        return hashlib.sha256(json.dumps(ir_doc, sort_keys=True).encode('utf-8')).hexdigest()

    def _parse_ir_node(self, data: Dict[str, Any]) -> IRNode:
        children_data = data.pop('children', [])
        children = [self._parse_ir_node(c) for c in children_data]
        
        valid_keys = {f for f in inspect.signature(IRNode).parameters}
        filtered_data = {k: v for k, v in data.items() if k in valid_keys}
        
        return IRNode(children=children, **filtered_data)

    def _parse_ir_document(self, data: Dict[str, Any]) -> IRDocument:
        data_copy = data.copy()
        root_data = data_copy.pop('root_node', None)
        furniture_data = data_copy.pop('furniture', [])
        
        valid_keys = {f for f in inspect.signature(IRDocument).parameters}
        filtered_data = {k: v for k, v in data_copy.items() if k in valid_keys}
        
        ir_doc = IRDocument(**filtered_data)
        if root_data:
            ir_doc.root_node = self._parse_ir_node(root_data)
        if furniture_data:
            ir_doc.furniture = [self._parse_ir_node(f) for f in furniture_data]
            
        return ir_doc

    def _sort_enrichers(self, enrichers: List[BaseEnricher]) -> List[BaseEnricher]:
        """Topological sort based on provides/requires contracts."""
        sorted_enrichers = []
        visited = set()
        visiting = set()
        
        providers = {}
        for e in enrichers:
            for p in e.provides:
                providers[p] = e

        def visit(e):
            if e.name in visiting:
                raise ValueError(f"Circular dependency detected involving {e.name}")
            if e.name not in visited:
                visiting.add(e.name)
                for req in e.requires:
                    if req in providers:
                        visit(providers[req])
                visiting.remove(e.name)
                visited.add(e.name)
                sorted_enrichers.append(e)

        for e in enrichers:
            if e.name not in visited:
                visit(e)
                
        return sorted_enrichers

    def process_document(self, ir_path: str, output_dir: str, dry_run: bool = False) -> Dict[str, Any]:
        """
        Loads an IR document, runs the pipeline, and saves the EnrichedIR.
        Returns execution statistics and failure logs.
        """
        # Re-initialize observability to prevent quadratic cross-document metric bleeding (Bug 2)
        self.observability = ObservabilityAgent()
        
        doc_failures = []
        enricher_statuses = {}
        
        # 1. Load Document
        with open(ir_path, 'r', encoding='utf-8') as f:
            ir_doc_raw = json.load(f)
            
        try:
            ir_doc = self._parse_ir_document(ir_doc_raw)
        except Exception as e:
            import traceback
            doc_failures.append({
                "document_id": ir_doc_raw.get("document_id", "unknown_id"),
                "source_file": os.path.abspath(ir_path),
                "failing_enricher": "SchemaValidation",
                "exception_type": type(e).__name__,
                "exception_message": str(e),
                "traceback": traceback.format_exc(),
                "timestamp": datetime.now(timezone.utc).isoformat()
            })
            return {
                "document_id": ir_doc_raw.get("document_id", "unknown_id"),
                "success": False,
                "enricher_statuses": {"SchemaValidation": "✘"},
                "metrics": {},
                "failures": doc_failures
            }
            
        doc_id = ir_doc.document_id
        source_ir_uri = os.path.abspath(ir_path)
        source_ir_hash = self._compute_ir_hash(ir_doc_raw)
        
        # 2. Build Document Index and Context
        self.observability.start_timer("Indexer")
        doc_index = self.index_builder.build(ir_doc)
        context = EnrichmentContext(ir_doc, doc_index)
        self.observability.stop_timer("Indexer")
        
        # 3. Initialize Registry
        registry_manager = RegistryManager(doc_id, source_ir_hash, source_ir_uri)
        
        # Inject registry manager into context for dependency access
        context.registry_manager = registry_manager
        
        # 4. Execute Pipeline (DAG resolved)
        # We instantiate registered enrichers
        enrichers: List[BaseEnricher] = []
        for name, cls in self._enricher_classes.items():
            conf = self.config.enricher_configs.get(name, {})
            enrichers.append(cls(conf))
            
        enrichers = self._sort_enrichers(enrichers)
            
        config_hash_overall = "dummy_config_hash" # In prod, hash self.config
        
        if dry_run:
            return {
                "document_id": doc_id,
                "success": True,
                "enricher_statuses": {e.name: "Dry Run ✔" for e in enrichers},
                "metrics": {},
                "failures": []
            }
        
        for enricher in enrichers:
            self.observability.start_timer(enricher.name)
            try:
                # Cache Check
                cached_data = self.cache.get_cache(doc_id, enricher.name, enricher.version, config_hash_overall)
                namespace = registry_manager.get_namespace(enricher.name)
                
                if cached_data:
                    namespace.load_dict(cached_data)
                    self.observability.record_metric(enricher.name, cache_hits=1)
                else:
                    enricher.initialize()
                    enricher.execute(context, namespace)
                    enricher.finalize()
                    
                    # Save to Cache
                    self.cache.set_cache(doc_id, enricher.name, enricher.version, config_hash_overall, namespace.to_dict())
                
                # Record basic metrics automatically, regardless of cache
                items_enriched = sum(len(items) for items in namespace.to_dict().values())
                self.observability.record_metric(enricher.name, items_enriched=items_enriched, nodes_processed=len(context.index.node_by_id))
                
                enricher_statuses[enricher.name] = "✔"
                self.observability.stop_timer(enricher.name)
            except Exception as e:
                import traceback
                self.observability.log_error(enricher.name, e)
                enricher_statuses[enricher.name] = f"✘ ({type(e).__name__})"
                doc_failures.append({
                    "document_id": doc_id,
                    "source_file": source_ir_uri,
                    "failing_enricher": enricher.name,
                    "exception_type": type(e).__name__,
                    "exception_message": str(e),
                    "traceback": traceback.format_exc(),
                    "timestamp": datetime.now(timezone.utc).isoformat()
                })
                if self.config.failure_mode == FailureMode.STRICT:
                    raise e
                    
        # 5. Save Output
        pipeline_metadata = {
            "pipeline_version": str(self.config.pipeline_version),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "metrics": self.observability.get_summary()
        }
        
        output_path = os.path.join(output_dir, f"{doc_id}_enriched.json")
        registry_manager.save(output_path, pipeline_metadata)
        
        return {
            "document_id": doc_id,
            "success": len(doc_failures) == 0,
            "enricher_statuses": enricher_statuses,
            "metrics": pipeline_metadata["metrics"],
            "failures": doc_failures
        }
        
    def process_batch(self, ir_paths: List[str], output_dir: str):
        """
        Placeholder for future cross-document batching.
        Currently iterates sequentially.
        """
        for path in ir_paths:
            self.process_document(path, output_dir)
