import logging
import time
from typing import Dict, Any
from dataclasses import dataclass, field

@dataclass
class EnricherMetrics:
    enricher_name: str
    execution_time_ms: float = 0.0
    nodes_processed: int = 0
    items_enriched: int = 0
    errors: int = 0
    warnings: int = 0
    cache_hits: int = 0
    status: str = "PENDING"  # SUCCESS, FAILED, SKIPPED

class ObservabilityAgent:
    """Collects metrics, traces, and logs from the execution of the pipeline."""
    def __init__(self):
        self.logger = logging.getLogger("QuantumLM.Enrichment")
        self.metrics: Dict[str, EnricherMetrics] = {}
        
    def start_timer(self, enricher_name: str):
        if enricher_name not in self.metrics:
            self.metrics[enricher_name] = EnricherMetrics(enricher_name=enricher_name)
        self.metrics[enricher_name]._start_time = time.time()
        
    def stop_timer(self, enricher_name: str, status: str = "SUCCESS"):
        if enricher_name in self.metrics and hasattr(self.metrics[enricher_name], '_start_time'):
            elapsed = (time.time() - self.metrics[enricher_name]._start_time) * 1000
            self.metrics[enricher_name].execution_time_ms = elapsed
            self.metrics[enricher_name].status = status
            
    def record_metric(self, enricher_name: str, **kwargs):
        if enricher_name not in self.metrics:
            self.metrics[enricher_name] = EnricherMetrics(enricher_name=enricher_name)
        
        metrics_obj = self.metrics[enricher_name]
        for key, value in kwargs.items():
            if hasattr(metrics_obj, key):
                current = getattr(metrics_obj, key)
                setattr(metrics_obj, key, current + value if isinstance(value, int) else value)
                
    def log_error(self, enricher_name: str, error: Exception):
        self.logger.error(f"[{enricher_name}] Error: {str(error)}", exc_info=error)
        self.record_metric(enricher_name, errors=1, status="FAILED")
        
    def log_warning(self, enricher_name: str, message: str):
        self.logger.warning(f"[{enricher_name}] {message}")
        self.record_metric(enricher_name, warnings=1)
        
    def get_summary(self) -> Dict[str, Any]:
        return {name: m.__dict__ for name, m in self.metrics.items()}
