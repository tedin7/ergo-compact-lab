"""QA calibration and evaluation suite for Ergo Compact Lab."""

from qa.calibration_data import (
    build_token_batches,
    get_calibration_texts,
    get_holdout_texts,
)
from qa.eval_suite import (
    detect_collapse,
    evaluate_layer_outputs,
    run_level2_eval,
)

__all__ = [
    "build_token_batches",
    "detect_collapse",
    "evaluate_layer_outputs",
    "get_calibration_texts",
    "get_holdout_texts",
    "run_level2_eval",
]
