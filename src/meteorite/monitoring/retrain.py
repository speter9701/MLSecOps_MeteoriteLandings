"""HTTP call used by the daily retraining DAG."""
import json
import logging
from typing import Final
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)

# The synchronous endpoint returns after model evaluation and registry updates.
RETRAIN_TIMEOUT_SECONDS: Final[int] = 300


def call_retrain(api_url: str) -> None:
    """Request a single training run and log its registry outcome."""
    request = Request(f"{api_url.rstrip('/')}/train", method="POST")
    with urlopen(request, timeout=RETRAIN_TIMEOUT_SECONDS) as response:
        result = json.load(response)
    logger.info(
        "Training completed: run_id=%s model_version=%s promoted=%s",
        result["run_id"], result["model_version"], result["promoted"],
    )
