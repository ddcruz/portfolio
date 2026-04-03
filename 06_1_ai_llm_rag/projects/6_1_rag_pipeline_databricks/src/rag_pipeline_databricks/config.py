from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class PipelineConfig:
    project_name: str
    embedding_model: str
    chat_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    source_data_path: str
    faiss_index_path: str
    mlflow_experiment: str

    @classmethod
    def from_yaml(cls, config_path: str | Path) -> "PipelineConfig":
        with open(config_path, "r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
        return cls(**raw)
