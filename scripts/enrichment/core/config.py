import json
from dataclasses import dataclass, field
from typing import Dict, Any, List
from enum import Enum

class FailureMode(Enum):
    STRICT = "strict"      # Stop pipeline on any error
    TOLERANT = "tolerant"  # Log error, skip module, continue pipeline
    RETRY = "retry"        # Retry on transient failures

@dataclass
class PipelineVersion:
    major: int = 1
    minor: int = 0
    patch: int = 0
    
    def __str__(self):
        return f"{self.major}.{self.minor}.{self.patch}"

@dataclass
class EnrichmentConfig:
    pipeline_version: PipelineVersion = field(default_factory=PipelineVersion)
    failure_mode: FailureMode = FailureMode.TOLERANT
    max_retries: int = 3
    
    # Enricher specific config: dict of enricher_name -> config_dict
    enricher_configs: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    
    @classmethod
    def from_file(cls, filepath: str) -> 'EnrichmentConfig':
        """Load configuration from a JSON file."""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        # Simplified parser for demonstration
        return cls(
            failure_mode=FailureMode(data.get("failure_mode", "tolerant")),
            enricher_configs=data.get("enricher_configs", {})
        )
