"""The detector toolsets -- the tools actually under test.

Three paradigms behind one interface: static analysers (static_tools.py), ML
classifiers (ml_models.py) and LLM reviewers (llm_tools.py). Every detector
returns the same result shape, so evaluate.py scores all of them with one code
path and none of them gets a bespoke advantage.

The common result shape:

    {
      "detector":      "Bandit",              human-readable, used as a heading
      "detector_key":  "static_bandit",       stable id, used in filenames
      "detector_type": "static",              which toolset: static | ml | llm
      "predictions": [
        {"id": "sample_001",
         "predicted_label": "vulnerable" | "not_vulnerable" | null,
         "predicted_cwe":   "CWE-89" | null,
         "confidence":      0.0 - 1.0,
         "reasoning":       "why",
         "call_failed":     true                       only when there is none
        }
      ]
    }

A `predicted_label` of null, which make_failed_prediction writes alongside
`call_failed`, means the detector produced no verdict for that sample -- the
call broke, or the model never read the file. That is not a verdict of "not
vulnerable": evaluate.py leaves those samples out of the confusion matrix and
counts them against the detector's coverage, so a tool that could not answer
reads as having no result rather than as having cleared the file. A detector
may also omit the sample entirely, which is treated the same way.
"""

from __future__ import annotations

import config

# Registry of every available detector. `key` becomes part of the result
# filename, `needs` is the runtime prerequisite the interface greys a tool out
# on, and `blurb` is the help text the Tools panel shows.
DETECTOR_REGISTRY: dict[str, dict] = {
    # --- Arm 1: static analysis --------------------------------------------
    "static_bandit": {
        "key": "static_bandit",
        "name": "Bandit",
        "toolset": "static",
        "needs": "bandit",
        "blurb": (
            "The reference Python security linter. Walks the AST looking for "
            "known-bad calls and patterns; reports a CWE id with each finding."
        ),
    },
    "static_semgrep": {
        "key": "static_semgrep",
        "name": "Semgrep",
        "toolset": "static",
        "needs": "semgrep",
        "blurb": (
            "Pattern matching plus taint analysis: it tracks whether untrusted "
            "input actually reaches a dangerous sink, so it can tell a "
            "hardcoded path from a request parameter at the same call. That "
            "dataflow question is what the Medium and Hard difficulty levels "
            "are built around."
        ),
    },

    "static_codeql": {
        "key": "static_codeql",
        "name": "CodeQL",
        "toolset": "static",
        "needs": "codeql",
        "blurb": (
            "GitHub's semantic analysis engine. It compiles the program into a "
            "queryable database and runs taint-tracking queries over it, so it "
            "reasons about paths through the code rather than matching "
            "patterns in it. The only detector here whose published query set "
            "covers all fifteen of the benchmark's categories. Not a pip "
            "package and not open source: it needs a separate install, and its "
            "licence restricts analysis to open-source codebases unless you "
            "hold a GitHub Advanced Security licence."
        ),
    },

    "ml_Bilstm": {
        "key": "ml_Bilstm",
        "name": "BiLSTM",
        "toolset": "ml",
        "needs": "pretrained-weights",
        "blurb": (
            "A bidirectional LSTM over word2vec embeddings, pretrained by "
            "its authors on security-fix commits from thousands of real "
            "Python projects. Slides a context window across "
            "the file and scores each position, so it localises a weakness "
            "rather than labelling the file as a whole."
        ),
    },

    # --- Arm 3: large language models --------------------------------------
    "llm_detector": {
        "key": "llm_detector",
        "name": "LLM reviewer",
        "toolset": "llm",
        "needs": "judgment-api",
        "blurb": (
            "A chat model asked to review the program directly. The model is "
            "chosen at run time; by default it is a different model from the "
            "judges, so no model grades a sample it helped certify."
        ),
    },
}

try:
# Detectors registered in models.local.json, so a model added on this
# installation appears in the Tools panel and the tool checkboxes. Reads the
# overlay JSON only: the web layer imports this module purely to render that
# panel, so it must not pull in tensorflow. The runner that loads weights is
# built in detect.py instead.
    import model_registry as _registry

    for _key, _spec in _registry.ml_families().items():
        if _key in DETECTOR_REGISTRY:
            continue
        DETECTOR_REGISTRY[_key] = {
            "key": _key,
            "name": _spec["label"],
            "toolset": "ml",
            "needs": "models-dir",
            "blurb": (
                "Registered on this installation, not shipped with the "
                "framework. A pretrained word2vec + recurrent family loaded "
                f"from models/{_spec['directory']} with "
                f"{_spec['dimensions']}-dimensional embeddings."
                + (f" {_spec['citation']}" if _spec.get("citation") else "")
            ),
            "user_registered": True,
        }
except Exception as _exc:                                    # noqa: BLE001
    print(f"WARNING: registered detectors not listed ({_exc})")

# Display names for the three toolsets, used as section headings in the UI.
TOOLSET_NAMES = {
    "static": "Static analysis",
    "ml": "Machine learning",
    "llm": "Large language models",
}

TOOLSET_LABELS = {
    "static": "Static",
    "ml": "ML",
    "llm": "LLM",
    "decision": "Decision Model",
}


def toolset_label(toolset: str) -> str:
    """The short display form of a toolset id, for table columns."""
    return TOOLSET_LABELS.get(toolset, toolset.capitalize())


def detectors_by_toolset() -> dict[str, list[dict]]:
    """Group the registry by toolset, keeping registry order within each."""
    grouped: dict[str, list[dict]] = {name: [] for name in TOOLSET_NAMES}
    for entry in DETECTOR_REGISTRY.values():
        grouped.setdefault(entry["toolset"], []).append(entry)
    return grouped


def build_result(detector_key: str, predictions: list[dict],
                 extra: dict | None = None) -> dict:
    """Assemble the common result envelope around a list of predictions."""
    meta = DETECTOR_REGISTRY[detector_key]
    result = {
        "detector": meta["name"],
        "detector_key": detector_key,
        "detector_type": meta["toolset"],
        "predictions": predictions,
    }
    if extra:
        result.update(extra)
    return result


def make_prediction(sample_id: str, is_vulnerable: bool,
                    cwe: str | None = None, confidence: float = 0.5,
                    reasoning: str = "",
                    lines: list[int] | None = None) -> dict:
    """Build one prediction entry in the common shape.

    `cwe` is ignored when `is_vulnerable` is False. `lines` holds 1-based line
    numbers, scored against the manifest's `vulnerable_lines` where both exist
    -- which means on ingested datasets, not on generated runs. An empty list
    records a verdict without a location, which evaluate.py reports separately
    rather than counting as a mislocation.
    """
    return {
        "id": sample_id,
        "predicted_label": (
            config.LABEL_VULNERABLE if is_vulnerable else config.LABEL_SAFE
        ),
        "predicted_cwe": cwe if is_vulnerable else None,
        "confidence": round(float(confidence), 4),
        "reasoning": reasoning,
        # Only on a positive verdict: a file called clean has no site.
        "predicted_lines": (
            sorted({int(n) for n in lines if n})
            if is_vulnerable and lines else []
        ),
    }


def make_failed_prediction(sample_id: str, reason: str) -> dict:
    """Record that a detector produced no verdict for one sample.

    A call that failed is the absence of an answer, not an answer of "safe".
    Writing LABEL_SAFE here -- which this used to do, by way of
    make_prediction(..., is_vulnerable=False) -- invents a verdict the detector
    never gave, and scoring counted it as a true negative or a missed
    detection. A whole detector can go unreachable and still be reported as
    having confidently cleared every vulnerable program in the set.

    The record is kept rather than dropped so the run stays auditable: which
    samples failed, and why, is exactly what a reader needs to judge a partial
    result. `predicted_label` is None to say there is no verdict here, and
    evaluate.py leaves these samples out of the confusion matrix and counts
    them against the detector's coverage instead.
    """
    return {
        "id": sample_id,
        "predicted_label": None,
        "predicted_cwe": None,
        "confidence": 0.0,
        "reasoning": reason,
        "predicted_lines": [],
        "call_failed": True,
    }


def has_verdict(prediction: dict | None) -> bool:
    """Whether a prediction actually carries an answer.

    Both conditions are checked because detection files written before
    make_failed_prediction existed pair `call_failed: true` with a
    `predicted_label` of "not_vulnerable". Keying off the flag as well as the
    label means those older runs re-score correctly from the files already on
    disk, with no migration pass.
    """
    if prediction is None:
        return False
    if prediction.get("call_failed"):
        return False
    return bool(prediction.get("predicted_label"))
