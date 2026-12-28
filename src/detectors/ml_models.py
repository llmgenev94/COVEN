"""Toolset 2 -- machine-learning detectors, pretrained elsewhere.

Every model here is trained outside this project and only runs inference: the
BiLSTM, plus any family registered in models.local.json, which feeds the same
word2vec -> recurrent -> per-window-score pipeline. Nothing in this toolset
learns from the run it scores, so its numbers sit on the same protocol as the
static and LLM toolsets.
"""

from __future__ import annotations

import config
from common import MODELS_DIR, Progress
from detectors import build_result, make_failed_prediction, make_prediction
from detectors.lstm_pipeline import PretrainedDetector, tensorflow_report

# --- The published model family ---
# Built once per process and reused: loading TensorFlow plus the networks takes
# several seconds, and a run scores every sample against the whole family.
_FAMILIES = {
    "ml_farasat": {
        "detector_key": "ml_farasat",
        "label": "BiLSTM",
        "vulnerabilities": config.BILSTM_VULNERABILITIES,
        "directory": config.BILSTM_DIR,
        "word2vec": "word2vec_withString10-200-300.model",
        "dimensions": 300,
        "citation": (
            "T. Farasat and J. Posegga, 'Machine Learning Techniques for "
            "Python Source Code Vulnerability Detection', ACM CODASPY 2024"
        ),
    },
}

try:
# Models registered by whoever installed this, merged after the substitution
# above so a user entry is never rewritten by it. A registry entry describes
# WHERE weights are, not a new architecture: it feeds this same
# word2vec -> recurrent -> per-window-score pipeline.
    from model_registry import ml_families as _user_ml_families

    for _key, _spec in _user_ml_families().items():
        if _key in _FAMILIES:
            # A shipped key is not silently replaced -- that would make a
            # published number irreproducible from the same run directory.
            continue
        _FAMILIES[_key] = _spec
except Exception as _exc:                                    # noqa: BLE001
    # A broken overlay must not stop the shipped detectors from loading.
    print(f"WARNING: user ML model registry ignored ({_exc})")


def runner_for(detector_key: str):
    """A `run_*`-shaped callable for any family in _FAMILIES."""
    def run(run_, manifest: list[dict], log, on_count=None) -> dict:
        return _run_family(detector_key, run_, manifest, log, on_count=on_count)

    run.__name__ = f"run_{detector_key}"
    return run


def user_family_keys() -> list[str]:
    """Detector keys that came from the user registry, not from config.py."""
    return [key for key, spec in _FAMILIES.items()
            if spec.get("user_registered")]


def family_labels() -> dict[str, str]:
    """Every pretrained family's detector key and display label."""
    return {key: spec["label"] for key, spec in _FAMILIES.items()}


_CACHE: dict[str, PretrainedDetector] = {}


def _family(detector_key: str) -> PretrainedDetector:
    """Return the loaded model family for a detector key, building it once."""
    if detector_key not in _CACHE:
        spec = _FAMILIES[detector_key]
        _CACHE[detector_key] = PretrainedDetector(
            family=detector_key,
            model_dir=MODELS_DIR / spec["directory"],
            word2vec_file=spec["word2vec"],
            weight_pattern="model_{vulnerability}.h5",
            dimensions=spec["dimensions"],
            vulnerabilities=spec.get("vulnerabilities"),
        )
    return _CACHE[detector_key]


_AVAILABILITY: dict[str, bool] = {}


def family_available(detector_key: str) -> bool:
    """True if this family's weights and embedding table are usable."""
    if detector_key not in _AVAILABILITY:
        try:
            _AVAILABILITY[detector_key] = _family(detector_key).available()
        except Exception:  # noqa: BLE001 - any failure means "cannot run here"
            _AVAILABILITY[detector_key] = False
    return _AVAILABILITY[detector_key]


# --- Scoring one run ---

def _covered(cwe: str | None) -> bool:
    """True if this sample's planted CWE is one the models have a head for."""
    return cwe in config.LSTM_COVERED_CWES


def _run_family(detector_key: str, run, manifest: list[dict], log,
                on_count=None) -> dict:
    """Score every sample in `manifest` with one pretrained model family."""
    spec = _FAMILIES[detector_key]
    detector = _family(detector_key)

    log.info(f"  loading {spec['label']}")
    heads = detector.vulnerabilities
    # Which config key governs this family, so the warning below points at
    # the setting a reader would actually have to change. A family registered
    # on this installation carries its own list in models.local.json.
    setting = ("config.BILSTM_VULNERABILITIES"
               if detector_key == "ml_farasat" else "models.local.json")
    log.info(f"    {len(detector.lookup)} word2vec tokens, "
             f"{len(heads)} of {len(config.LSTM_VULNERABILITIES)} "
             f"per-vulnerability model(s): {', '.join(heads)}")
    if len(heads) < len(config.LSTM_VULNERABILITIES):
        # On the record in every run log: the categories this detector was
        # never asked about cannot be counted against it, and cannot be
        # counted for it either.
        log.warning(
            f"    {spec['label']} scores {len(heads)} head(s) only, so it "
            f"cannot detect the categories the others cover. See {setting}."
        )

    # Logged because a run's timing is only interpretable if the thread
    # count is on the record, and because TensorFlow refuses a change once an
    # op has been built -- a silent "not applied" would otherwise look
    # identical to "applied".
    threading = tensorflow_report()
    device = f"GPU {threading['gpus']}" if threading.get("gpus") else "CPU"
    if threading.get("applied"):
        log.info(f"    TensorFlow: {threading['threads']} threads, {device}")
    else:
        log.info(f"    TensorFlow: {device}, "
                 f"{threading.get('detail', 'threading unchanged')}")

    predictions: list[dict] = []
    scores_by_sample: dict[str, dict[str, float]] = {}
    in_coverage: list[str] = []
    out_of_coverage: list[str] = []

    # Counted after the scan rather than at the end of the body, because the
    # body leaves early for a file too short to score and that sample is
    # finished too.
    progress = Progress(spec["label"], len(manifest), log=log, on_count=on_count)

    for entry in manifest:
        sample_id = entry["id"]
        # Coverage asks whether these models have a head for the category a
        # sample was built around, which only a flawed sample has. A safe
        # sample is neither in nor out of coverage: there is no category to
        # ask about, so counting it as "out" would understate the reach of
        # models that were in fact asked about it.
        if entry.get("label") == config.LABEL_VULNERABLE:
            (in_coverage if _covered(entry.get("cwe")) else
             out_of_coverage).append(sample_id)

        source = run.read_sample_code(entry)
        scores = detector.scan(source)
        progress.tick()
        scores_by_sample[sample_id] = {k: round(v, 4) for k, v in scores.items()}

        if not scores:
            # Too short to fill a single context window. The model has not
            # looked at this file, so there is no verdict to record -- writing
            # "not vulnerable" here would credit the detector with clearing a
            # file it never read, and evaluate.py would score it as a true
            # negative or a miss. It is excluded from the metrics and counted
            # against coverage instead.
            predictions.append(make_failed_prediction(
                sample_id,
                f"{spec['label']}: file too short to form a context window",
            ))
            continue

        strongest = max(scores, key=scores.get)
        probability = scores[strongest]
        is_vulnerable = probability >= config.LSTM_THRESHOLD

        if is_vulnerable:
            reasoning = (
                f"{spec['label']}: '{strongest}' head fired on at least one "
                f"context window (p={probability:.3f})"
            )
        else:
            reasoning = (
                f"{spec['label']}: no head reached {config.LSTM_THRESHOLD} "
                f"on any window (strongest was '{strongest}' at "
                f"{probability:.3f})"
            )

        predictions.append(make_prediction(
            sample_id,
            is_vulnerable,
            config.LSTM_CWE_MAP.get(strongest),
            probability,
            reasoning,
        ))

    progress.close()

    flagged = sum(
        1 for p in predictions
        if p["predicted_label"] == config.LABEL_VULNERABLE
    )
    log.info(f"    flagged {flagged}/{len(predictions)} samples")
    with_cwe = len(in_coverage) + len(out_of_coverage)
    log.info(f"    {len(in_coverage)}/{with_cwe} flawed samples fall in a "
             f"category these models were trained for")

    result = build_result(detector_key, predictions, {
        "model_family": spec["label"],
        "citation": spec["citation"],
        "pretrained": True,
        "threshold": config.LSTM_THRESHOLD,
        "pooling": "max over context windows (any window >= threshold)",
        # Recorded so a reader can see how much of the benchmark these models
        # were ever in a position to answer. Quoted next to the score in the
        # report; see the coverage note in this module's docstring.
        "coverage": {
            "covered_cwes": config.LSTM_COVERED_CWES,
            # Both counts are over the flawed samples only; a safe sample
            # has no category and so appears in neither.
            "samples_with_a_cwe": with_cwe,
            "samples_in_coverage": len(in_coverage),
            "samples_out_of_coverage": len(out_of_coverage),
            "out_of_coverage_ids": out_of_coverage,
        },
        "window_scores": scores_by_sample,
    })

    return result


# --- The runner entry point ---

def run_farasat(run, manifest: list[dict], log, on_count=None) -> dict:
    """Score a run with the BiLSTM (Farasat & Posegga, CODASPY 2024)."""
    return _run_family("ml_farasat", run, manifest, log, on_count=on_count)
