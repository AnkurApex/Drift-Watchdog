"""Idempotent MLflow registry bootstrap and baseline version lookup by tag."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.config import (
    API_URL,
    ARTIFACTS_DIR,
    BASELINE_TAG_KEY,
    BASELINE_TAG_VALUE,
    CHAMPION_ALIAS,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    RAW_DATASET_PATH,
    REGISTERED_MODEL_NAME,
    SPLITS_DIR,
    TRAIN_SPLIT_PATH,
    VAL_SPLIT_PATH,
)

logger = logging.getLogger("drift_watchdog.bootstrap")


def find_baseline_version(
    client: Any,
    model_name: str = REGISTERED_MODEL_NAME,
) -> Optional[str]:
    """Return the version tagged `baseline=true` in MLflow, or None if absent."""
    from mlflow.exceptions import MlflowException

    try:
        versions = client.search_model_versions(f"name='{model_name}'")
    except MlflowException:
        return None

    tagged = [
        mv
        for mv in versions
        if (mv.tags or {}).get(BASELINE_TAG_KEY) == BASELINE_TAG_VALUE
    ]
    if not tagged:
        return None

    tagged.sort(key=lambda mv: int(mv.version))
    return str(tagged[-1].version)


def resolve_baseline_version(
    client: Any,
    model_name: str = REGISTERED_MODEL_NAME,
    fallback_version: Optional[str] = None,
) -> str:
    """Resolve the baseline model version by `baseline=true` tag (optional fallback)."""
    found = find_baseline_version(client, model_name=model_name)
    if found is not None:
        return found
    if fallback_version is not None:
        return str(fallback_version)
    raise RuntimeError(
        f"No model version tagged {BASELINE_TAG_KEY}={BASELINE_TAG_VALUE} found for '{model_name}'."
    )


def _is_writable_dir(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def bootstrap_registry(
    tracking_uri: Optional[str] = None,
    model_name: str = REGISTERED_MODEL_NAME,
    champion_alias: str = CHAMPION_ALIAS,
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
    train_path: Path = TRAIN_SPLIT_PATH,
    val_path: Path = VAL_SPLIT_PATH,
    raw_path: Path = RAW_DATASET_PATH,
    splits_dir: Path = SPLITS_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    reload_api: bool = False,
    api_url: Optional[str] = None,
) -> dict[str, Any]:
    """Train and register baseline models only if the registry has no baseline/@champion yet."""
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", MLFLOW_TRACKING_URI)
    client = MlflowClient(tracking_uri=uri)

    baseline_ver = find_baseline_version(client, model_name=model_name)
    champion_ver: Optional[str] = None
    try:
        champ_mv = client.get_model_version_by_alias(model_name, champion_alias)
        champion_ver = str(champ_mv.version)
    except MlflowException:
        champion_ver = None

    if baseline_ver is not None:
        if champion_ver is None:
            client.set_registered_model_alias(
                name=model_name,
                alias=champion_alias,
                version=baseline_ver,
            )
            return {
                "status": "champion_alias_restored",
                "trained": False,
                "baseline_version": baseline_ver,
                "champion_version": baseline_ver,
                "tracking_uri": uri,
            }
        return {
            "status": "already_bootstrapped",
            "trained": False,
            "baseline_version": baseline_ver,
            "champion_version": champion_ver,
            "tracking_uri": uri,
        }

    # If models already exist (e.g. legacy registry before baseline=true tagging), do not retrain.
    try:
        existing_versions = client.search_model_versions(f"name='{model_name}'")
    except MlflowException:
        existing_versions = []

    if existing_versions and champion_ver is not None:
        client.set_model_version_tag(
            name=model_name,
            version=champion_ver,
            key=BASELINE_TAG_KEY,
            value=BASELINE_TAG_VALUE,
        )
        return {
            "status": "tagged_existing_champion",
            "trained": False,
            "baseline_version": champion_ver,
            "champion_version": champion_ver,
            "tracking_uri": uri,
        }

    if not train_path.exists() or not val_path.exists():
        from training.split_data import split_dataset

        split_dataset(raw_path=raw_path, output_dir=splits_dir)

    from training.train_baseline import train_and_log_baselines

    if _is_writable_dir(artifacts_dir):
        summary = train_and_log_baselines(
            train_path=train_path,
            val_path=val_path,
            tracking_uri=uri,
            experiment_name=experiment_name,
            artifacts_dir=artifacts_dir,
        )
    else:
        with tempfile.TemporaryDirectory() as tmp_dir:
            summary = train_and_log_baselines(
                train_path=train_path,
                val_path=val_path,
                tracking_uri=uri,
                experiment_name=experiment_name,
                artifacts_dir=Path(tmp_dir),
            )

    new_baseline_ver = str(summary["champion_version"])
    reload_result: Optional[dict[str, Any]] = None
    if reload_api:
        from training.rollback import reload_and_verify_api

        target_api = api_url or os.getenv("API_URL", API_URL)
        ok, detail = reload_and_verify_api(expected_version=new_baseline_ver, api_url=target_api)
        reload_result = {"ok": ok, "detail": detail}

    return {
        "status": "bootstrapped",
        "trained": True,
        "baseline_version": new_baseline_ver,
        "champion_version": new_baseline_ver,
        "champion_model": summary["champion_model"],
        "tracking_uri": uri,
        "reload": reload_result,
    }


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Idempotently bootstrap MLflow baseline models.")
    parser.add_argument("--tracking-uri", default=None, help="Override MLflow tracking URI.")
    parser.add_argument("--reload-api", action="store_true", help="Reload FastAPI after bootstrapping.")
    parser.add_argument("--api-url", default=None, help="FastAPI base URL for --reload-api.")
    args = parser.parse_args()

    res = bootstrap_registry(
        tracking_uri=args.tracking_uri,
        reload_api=args.reload_api,
        api_url=args.api_url,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
