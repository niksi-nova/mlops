"""Loads the Delhi bus delay model once at process startup and exposes it
to the API layer.

Configuration (environment variables):
  MODEL_ALIAS   Registry alias to load when MODEL_PATH is not set.
                Defaults to "production". Passed straight to
                src.models.registry.load_model().
  MODEL_PATH    Optional path to a local .joblib file. When set, the model
                is loaded directly from disk and the W&B registry is never
                contacted - useful for Docker images that bake the model in.
  WANDB_API_KEY / WANDB_BASE_URL
                Read directly by the wandb client when MODEL_PATH is not
                set and a registry alias must be resolved remotely; no
                extra handling is needed here.
  WANDB_ENTITY / WANDB_PROJECT
                Override the registry workspace/project to look the alias
                up in. Default to src.models.registry's own defaults
                (anikaub20-rv-college / delhi-bus-delay) when unset.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any

import pandas as pd

from src.models.registry import (
    DEFAULT_COLLECTION,
    DEFAULT_PROJECT,
    DEFAULT_WORKSPACE,
    ProductionModel,
    load_model,
    redact_secrets,
)

logger = logging.getLogger("model_service")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REGISTRY_REPORT_PATH = PROJECT_ROOT / "reports" / "model_registry.json"


class ModelService:
    """Holds the single loaded model instance for the lifetime of the app."""

    def __init__(self) -> None:
        self._model: ProductionModel | None = None
        self._load_error: str | None = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def load_error(self) -> str | None:
        """A short, redacted description of why the last load attempt
        failed, or None if the model is loaded (or load() was never called)."""
        return self._load_error

    def load(self, model: ProductionModel | None = None) -> None:
        """Load the configured model. Pass `model` directly in tests to
        inject a fake model without touching W&B or the filesystem."""
        with self._lock:
            if model is not None:
                self._model = model
                self._load_error = None
                return

            model_path = os.environ.get("MODEL_PATH")
            alias = os.environ.get("MODEL_ALIAS", "production")
            entity = os.environ.get("WANDB_ENTITY", DEFAULT_WORKSPACE)
            project = os.environ.get("WANDB_PROJECT", DEFAULT_PROJECT)
            source = model_path if model_path else alias

            logger.info(
                '{"event": "model_load_config", "model_path_set": %s, "alias": "%s", '
                '"wandb_api_key_set": %s, "wandb_base_url": %s, "entity": "%s", '
                '"project": "%s", "collection": "%s"}'
                % (
                    json.dumps(bool(model_path)),
                    alias,
                    json.dumps(bool(os.environ.get("WANDB_API_KEY"))),
                    json.dumps(os.environ.get("WANDB_BASE_URL")),
                    entity,
                    project,
                    DEFAULT_COLLECTION,
                )
            )

            try:
                self._model = load_model(source, project=project, workspace=entity)
                self._load_error = None
            except Exception as exc:
                self._load_error = redact_secrets(str(exc))
                raise

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._load_error = None

    def raw_model(self) -> Any:
        """The underlying predictive model object (e.g. the LGBMRegressor
        inside a ProductionModel wrapper), for callers - like
        src.api.explain_service - that need the actual model rather than
        the wrapper. Falls back to the loaded object itself if it has no
        `.model` attribute (e.g. a bare fake model injected in tests)."""
        if self._model is None:
            raise RuntimeError("Model is not loaded")
        return getattr(self._model, "model", self._model)

    def predict(self, df: pd.DataFrame) -> Any:
        if self._model is None:
            raise RuntimeError("Model is not loaded")
        ordered = df[self._model.expected_feature_columns]
        return self._model.predict(ordered)

    def _registry_git_commit(self) -> str | None:
        if not REGISTRY_REPORT_PATH.exists():
            return None
        try:
            record = json.loads(REGISTRY_REPORT_PATH.read_text())
            return record.get("metadata", {}).get("git_commit")
        except Exception:
            return None

    def info(self) -> dict[str, Any]:
        if self._model is None:
            raise RuntimeError("Model is not loaded")
        return {
            "alias": self._model.alias,
            "version": self._model.version,
            "model_name": self._model.model_name,
            "source": getattr(self._model, "source", "local"),
            "git_commit": self._registry_git_commit(),
            "feature_columns": self._model.expected_feature_columns,
            "categorical_features": self._model.categorical_features,
            "numeric_features": self._model.numeric_features,
        }


model_service = ModelService()
