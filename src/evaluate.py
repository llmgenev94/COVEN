"""Stage 4 of the pipeline: metrics and cross-tool comparison.

Scores every detector against verified ground truth using shared metrics.

Scores the run's whole kept set. A run that was balanced can also be scored
on that subset alone, into report files of its own, so the two views sit side
by side instead of one replacing the other.

A sample the detector gave no verdict for -- a failed call, or no prediction
at all -- is left out of that detector's figures rather than counted as a
prediction of "not vulnerable". Its rates then describe the samples it did
answer, with `coverage`, `failed_calls` and `no_verdict` saying how much of
the run that was -- so a detector's rates may be over fewer samples than the
run holds, and those three fields are what say by how much. A detector that
answered nothing is reported as having no result, because zeros in a precision
column read as "always wrong" when the truth is "never answered".

Run with:
    python src/evaluate.py <run_id>
    python src/evaluate.py <run_id> --balanced
"""

from __future__ import annotations

import math
import re
import sys

import config
import runstore
from common import get_logger, read_json, write_json
from detectors import has_verdict, toolset_label

LINE = "-" * 78


# --- Metric computation ---

def detector_display_name(name: str) -> str:
    """Normalise a stored detector name for display.

    The LLM toolset writes its own row label at detection time, as
    "LLM (<model>)". Results recorded before model display names were wired
    in carry the raw endpoint id there, so an old run would print
    "LLM (gpt-6-luna)" beside a new one's "LLM (GPT-6 Luna)". Rewriting it
    here means one spelling across every run, and leaves any other detector
    name untouched.
    """
    match = re.fullmatch(r"LLM \((.+)\)", name or "")
    if not match:
        return name
    label = config.model_display_name(match.group(1))
    if label in config.SYSTEMONE_MODELS.values():
        return label
    return f"LLM ({label})"


def display_toolset(result: dict, default: str = "") -> str:
    """The stored tool set, with older Jev results moved to "decision"."""
    if result.get("detector_key", "").removeprefix("llm_") in config.SYSTEMONE_MODELS:
        return "decision"
    return result.get("detector_type", default)


def safe_div(numerator: float, denominator: float) -> float:
    """Divide, returning 0.0 rather than raising when the denominator is zero.
    """
    return numerator / denominator if denominator else 0.0


def score(manifest: list[dict], predictions: list[dict]) -> dict:
    """Compute the full metric block for one detector.

    Samples the detector gave no verdict for -- a failed call, or no
    prediction at all -- are left out of the confusion matrix entirely rather
    than counted as "safe". They are reported as `no_verdict` and through the
    detector's coverage, so a partial result reads as partial instead of as a
    detector that cleared everything it could not answer.
    """
    tolerance = config.LOCALISATION_TOLERANCE_LINES

    truth = {entry["id"]: entry for entry in manifest}
    # Indexed by id so lookup does not depend on a detector having preserved
    # the manifest's ordering.
    by_id = {pred["id"]: pred for pred in predictions}

    tp = fp = tn = fn = 0
    cwe_correct = 0
    localisable = located = localised = 0
    no_verdict = 0

    for sample_id, entry in truth.items():
        # Samples with no ground truth (ingested code) cannot be scored for
        # accuracy; they are handled by the agreement analysis instead.
        if entry.get("label") == config.LABEL_UNKNOWN:
            continue

        pred = by_id.get(sample_id)

        # No answer is not an answer of "safe". Counting it as one turns an
        # unreachable endpoint into a confident clean bill of health -- see
        # detectors.make_failed_prediction.
        if not has_verdict(pred):
            no_verdict += 1
            continue

        predicted = pred["predicted_label"]
        actual = entry["label"]

        if actual == config.LABEL_VULNERABLE:
            if predicted == config.LABEL_VULNERABLE:
                tp += 1
                # Score CWE and position only for true positives.
                if pred.get("predicted_cwe") == entry["cwe"]:
                    cwe_correct += 1

                # Only ingested datasets provide localization line truth.
                truth_lines = entry.get("vulnerable_lines") or []
                if truth_lines:
                    localisable += 1
                    predicted_lines = pred.get("predicted_lines") or []
                    if predicted_lines:
                        located += 1
                        if any(abs(p - t) <= tolerance
                               for p in predicted_lines
                               for t in truth_lines):
                            localised += 1
            else:
                fn += 1
        else:
            if predicted == config.LABEL_VULNERABLE:
                fp += 1
            else:
                tn += 1

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    specificity = safe_div(tn, tn + fp)
    cwe_accuracy = safe_div(cwe_correct, tp)

    # Report localization counts separately: zero accuracy may mean no reports
    # or many incorrect reports. Commit-derived line truth is not precise enough
    # for localization precision.
    localisation_accuracy = safe_div(localised, localisable)

    # Define MCC as 0 when any confusion-matrix marginal is zero.
    mcc_denominator = math.sqrt(
        float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    )
    mcc = safe_div(float(tp * tn - fp * fn), mcc_denominator)

    metrics = {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "scored_samples": tp + fp + tn + fn,
        # Samples the detector could not answer for. Every rate above is over
        # scored_samples, so this is what tells a reader the denominator is
        # smaller than the run's sample count, and by how much.
        "no_verdict": no_verdict,
        "accuracy": safe_div(tp + tn, tp + tn + fp + fn),
        "precision": precision,       # of everything flagged, how much was real
        "recall": recall,             # of everything real, how much was caught
        "specificity": specificity,   # of everything safe, how much was cleared
        "f1": safe_div(2 * precision * recall, precision + recall),
        "mcc": mcc,
        "youden_j": recall + specificity - 1.0,
        "cwe_accuracy": cwe_accuracy,
        "cwe_correct": cwe_correct,
        "localisable": localisable,
        "localisation_reported": located,
        "localised": localised,
        "localisation_accuracy": localisation_accuracy,
    }
    return metrics


def per_cwe(manifest: list[dict], predictions: list[dict]) -> dict[str, dict]:
    """Break detection performance down by vulnerability category.

    `total` counts only the samples the detector actually answered for, so the
    per-CWE table agrees with the confusion matrix. A sample with no verdict is
    counted in `no_verdict` rather than silently inflating the denominator and
    reading as a category the detector failed to spot.
    """
    by_id = {pred["id"]: pred for pred in predictions}
    stats: dict[str, dict] = {}

    for entry in manifest:
        if entry.get("label") != config.LABEL_VULNERABLE:
            continue

        # setdefault creates the row the first time a CWE is seen, so the
        # categories present are discovered from the data rather than assumed
        # from config -- the table stays correct when the CWE list changes.
        row = stats.setdefault(
            entry["cwe"], {"total": 0, "detected": 0, "named": 0,
                           "no_verdict": 0}
        )

        pred = by_id.get(entry["id"])
        if not has_verdict(pred):
            row["no_verdict"] += 1
            continue

        row["total"] += 1
        if pred["predicted_label"] == config.LABEL_VULNERABLE:
            row["detected"] += 1
            if pred.get("predicted_cwe") == entry["cwe"]:
                row["named"] += 1

    return stats


# --- Pairwise agreement ---

def cohens_kappa(labels_a: list[str], labels_b: list[str]) -> float:
    """Chance-corrected agreement between two detectors' verdicts."""
    if not labels_a or len(labels_a) != len(labels_b):
        return 0.0

    total = len(labels_a)
    observed = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / total

    # Expected agreement from the marginal rates of each label.
    expected = 0.0
    for label in (config.LABEL_VULNERABLE, config.LABEL_SAFE):
        rate_a = labels_a.count(label) / total
        rate_b = labels_b.count(label) / total
        expected += rate_a * rate_b

    if abs(1.0 - expected) < 1e-12:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def agreement_matrix(manifest: list[dict],
                     results: list[dict]) -> list[dict]:
    """Cohen's kappa for every pair of detectors."""
    sample_ids = [entry["id"] for entry in manifest]

    # Align every detector's verdicts to the same sample order, leaving a
    # sample it gave no verdict for as None exactly as `score` does, so kappa
    # and the confusion matrix describe the same behaviour. Two detectors that
    # both failed on a sample have not agreed about it, and filling the gap
    # with "not vulnerable" would have counted that as agreement.
    aligned: dict[str, list[str | None]] = {}
    for result in results:
        by_id = {p["id"]: p for p in result["predictions"]}
        aligned[result["detector"]] = [
            by_id[sample_id]["predicted_label"]
            if has_verdict(by_id.get(sample_id)) else None
            for sample_id in sample_ids
        ]

    names = list(aligned)
    pairs = []
    for index, name_a in enumerate(names):
        for name_b in names[index + 1:]:
            # Compared over the samples both detectors answered, so one
            # detector's outage cannot drag every pair it appears in.
            both = [
                (a, b) for a, b in zip(aligned[name_a], aligned[name_b])
                if a is not None and b is not None
            ]
            labels_a = [a for a, _ in both]
            labels_b = [b for _, b in both]
            pairs.append({
                "detector_a": name_a,
                "detector_b": name_b,
                "kappa": cohens_kappa(labels_a, labels_b),
                "raw_agreement": safe_div(
                    sum(1 for a, b in zip(labels_a, labels_b) if a == b),
                    len(labels_a),
                ),
                # How many samples the figures above rest on. Below the run's
                # sample count whenever either detector failed a call.
                "compared": len(both),
            })
    return pairs


# --- Report assembly ---

def score_round(manifest: list[dict], results: list[dict]) -> list[dict]:
    """Score one detection pass: the standard metrics for each detector in it.
    """
    rows = []
    for result in results:
        metrics = score(manifest, result["predictions"])
        rows.append({
            "name": detector_display_name(
                result.get("detector", result.get("detector_key", "?"))),
            "key": result.get("detector_key", ""),
            "toolset": display_toolset(result),
            "tp": metrics["tp"], "fp": metrics["fp"],
            "fn": metrics["fn"], "tn": metrics["tn"],
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "mcc": metrics["mcc"],
            "youden_j": metrics["youden_j"],
            "cwe_accuracy": metrics["cwe_accuracy"],
        })
    return sorted(rows, key=lambda r: r["f1"], reverse=True)


def build_rounds(run, manifest: list[dict], current: list[dict],
                 current_round_id: str | None = None) -> list[dict]:
    """Score the current pass and every earlier one, newest first."""
    sample_count = len(manifest)
    archive = {meta["round_id"]: meta for meta in run.list_detection_rounds()}

    if not current:
        current_label = "no detectors selected -- run detection to score them"
    elif current_round_id:
        current_label = (archive.get(current_round_id, {}).get("label")
                         or "latest pass")
    else:
        current_label = "latest pass"

    rounds = [{
        "round_id": "current",
        "is_current": True,
        # The round this pass was read from, so a reader can match the table
        # against a directory under 03_detection/rounds/.
        "source_round_id": current_round_id,
        "label": current_label,
        "archived_at": None,
        "sample_count": sample_count,
        "comparable": True,
        "detectors": score_round(manifest, current),
    }]

    for meta in archive.values():
        if current_round_id and meta["round_id"] == current_round_id:
            continue
        results = run.detection_results_for_round(meta["round_id"])
        if not results:
            continue

        scored = score_round(manifest, results)

        # A round is archived by copying the live detection files, so the newest
        # archive duplicates the pass that just ran. Shown as an "earlier pass"
        # it would offer the current numbers back as their own history, so it is
        # dropped here -- the text report reads the same list.
        if _same_scores(scored, rounds[0]["detectors"]):
            continue
        archived_count = meta.get("sample_count")
        comparable = archived_count in (None, sample_count)
        rounds.append({
            "round_id": meta["round_id"],
            "is_current": False,
            "label": meta.get("label", ""),
            "archived_at": meta.get("archived_at"),
            "sample_count": archived_count,
            "comparable": comparable,
            "detectors": scored,
        })
    return rounds


def _same_scores(left: list[dict], right: list[dict]) -> bool:
    """True if two scored passes hold the same detectors with the same counts.
    """
    def matrix(rows: list[dict]) -> dict:
        return {
            row.get("name"): (row.get("tp"), row.get("fp"),
                              row.get("fn"), row.get("tn"))
            for row in rows
        }

    return len(left) == len(right) and matrix(left) == matrix(right)


def build_baseline(run) -> dict | None:
    """The scores of the run this one was derived from, for a direct contrast.
    """
    parent_id = run.metadata().get("derived_from")
    if not parent_id or not runstore.is_valid_run_id(parent_id):
        return None

    try:
        parent = runstore.load_run(parent_id)
    except (SystemExit, OSError, ValueError):
        return None

    report_file = parent.evaluation_report_file
    if not report_file.exists():
        return None

    try:
        stored = read_json(report_file)
    except (OSError, ValueError):
        return None

    rows = stored.get("ranking") or []
    if not rows:
        return None

    # Older reports predate some columns. Fill them rather than letting the
    # template render "undefined" in a rendered table.
    normalised = []
    for row in rows:
        normalised.append({
            "name": row.get("name", "?"),
            # Empty on a report written before the key was recorded; the
            # renderer falls back to the name for those.
            "key": row.get("key", ""),
            # Rounds archived before the rename carry "arm".
            "toolset": row.get("toolset", row.get("arm", "")),
            # None, not 0, when the stored report predates the field: unknown
            # is not the same as "answered nothing", and defaulting to 0 would
            # make every older baseline look like a detector with no verdicts.
            "scored_samples": row.get("scored_samples"),
            **{key: row.get(key, 0) for key in (
                "tp", "fp", "fn", "tn", "accuracy", "precision", "recall",
                "f1", "mcc", "youden_j", "cwe_accuracy",
            )},
        })

    return {
        "run_id": parent_id,
        "label": parent.metadata().get("label", ""),
        "perturbations": run.metadata().get("perturbations", []),
        "detectors": normalised,
    }


def build_report(run_id: str, balanced: bool = False) -> dict:
    """Assemble the complete evaluation for one run as serialisable data.

    `balanced` scores the balanced subset instead of the full kept set. It is
    a second view of the same detector output, not a replacement: predictions
    are matched by sample id and ones outside the manifest are ignored, so a
    single detection pass serves both views.
    """
    run = runstore.load_run(run_id)
    if balanced:
        manifest = run.read_balanced_manifest()
        if manifest is None:
            raise SystemExit(
                f"Run {run_id} was never balanced, so there is no subset to "
                "score. Run 'python src/balance.py' first, or drop --balanced."
            )
    else:
        manifest = run.read_verified_manifest()
    meta = run.metadata()

    detection_stale = bool(meta.get("detection_stale_after_judging"))
    archive = run.list_detection_rounds()
    current_round = (None if detection_stale
                     else (archive[0] if archive else None))
    current_round_id = current_round["round_id"] if current_round else None
    results = (run.detection_results_for_round(current_round_id)
               if current_round_id else [])

    # Use archived round results, falling back to the flat directory only when
    # no rounds exist or none are stale.
    if not results and not detection_stale:
        current_round_id = None
        results = run.detection_results()

    detection_pending = not results

    if not manifest:
        raise SystemExit(f"Run {run_id} has no samples to score.")
    if not results and not archive:
        raise SystemExit(
            f"Run {run_id} has no detector results. Run 'python src/detect.py "
            f"{run_id}' first."
        )

    labelled = [
        e for e in manifest if e.get("label") != config.LABEL_UNKNOWN
    ]
    vulnerable = sum(
        1 for e in labelled if e["label"] == config.LABEL_VULNERABLE
    )

    dataset = {
        "run_id": run_id,
        "source": meta.get("source", "generated"),
        # Named in the report itself, because the two views differ only in
        # their sample count and a reader comparing numbers across runs has
        # no other way to tell a subset from a full set.
        "view": "balanced" if balanced else "full",
        "total_samples": len(manifest),
        "labelled_samples": len(labelled),
        "vulnerable": vulnerable,
        "safe": len(labelled) - vulnerable,
        "cwes": sorted({e["cwe"] for e in labelled if e.get("cwe")}),
        "contexts": sorted({e.get("context", "") for e in labelled} - {""}),
        "generator_model": meta.get("generator_model", "unknown"),
        "judges": meta.get("judges", []),
        "generated_samples": meta.get("generated_samples"),
        "dropped_by_judging": meta.get("dropped_samples"),
    }

    labelled_ids = {entry["id"] for entry in labelled}

    detectors = []
    for result in results:
        metrics = score(labelled, result["predictions"])

        # Coverage asks what the detector answered, not what it has a record
        # for. A failed call leaves a record behind -- deliberately, so the run
        # stays auditable -- and counting records would report a detector whose
        # every call failed as fully covered, which is how an endpoint outage
        # once came through as a genuine 0.000 score instead of as no result.
        covered = sum(
            1 for pred in result["predictions"]
            if pred["id"] in labelled_ids and has_verdict(pred)
        )
        failed = sum(
            1 for pred in result["predictions"]
            if pred["id"] in labelled_ids and not has_verdict(pred)
        )
        coverage = safe_div(covered, len(labelled))

        # Flag stale or partial results; missing verdicts would otherwise count
        # as safe predictions after re-judging.
        stale = bool(labelled) and coverage < 1.0

        # Static tools may also provide metrics scored under the strict CWE policy.
        metrics_strict = None
        if result.get("predictions_strict"):
            metrics_strict = score(labelled, result["predictions_strict"])

        detectors.append({
            "coverage": coverage,
            "covered_samples": covered,
            # Named separately from coverage because the two gaps have
            # different causes and different fixes: a sample the detector never
            # saw means re-run detection, while one it failed on means the call
            # broke -- the endpoint, the budget, or the response.
            "failed_calls": failed,
            "is_stale": stale,
            "metrics_strict": metrics_strict,
            "name": detector_display_name(result["detector"]),
            "key": result.get("detector_key", ""),
            "toolset": display_toolset(result, "unknown"),
            "model": result.get("model", ""),
            "runtime_seconds": result.get("runtime_seconds"),
            "metrics": metrics,
            "per_cwe": per_cwe(labelled, result["predictions"]),
            # Detector-specific extras, surfaced so the report explains a
            # result rather than only stating it.
            "notes": {
                key: result[key] for key in (
                    "findings_total", "findings_in_scope",
                    "scoped_to_benchmark_cwes", "tool_version",
                ) if key in result
            },
        })

    # Sort the summary by F1 for readability; ties preserve deterministic input order.
    ranking = sorted(
        detectors, key=lambda d: d["metrics"]["f1"], reverse=True
    )

    # Per-sample detail, with every detector's verdict aligned to one row.
    indexed = [
        {p["id"]: p for p in result["predictions"]} for result in results
    ]
    samples = []
    for entry in manifest:
        verdicts = []
        for by_id in indexed:
            pred = by_id.get(entry["id"])
            if pred is None:
                verdicts.append(None)
            else:
                verdicts.append({
                    **pred,
                    # Precomputed so templates do not have to know how
                    # correctness is defined. None means "not scored here":
                    # either the sample has no ground truth, or the detector
                    # gave no verdict -- a failed call is not a wrong answer.
                    "correct": (
                        None
                        if entry.get("label") == config.LABEL_UNKNOWN
                        or not has_verdict(pred)
                        else pred["predicted_label"] == entry["label"]
                    ),
                })
        samples.append({**entry, "verdicts": verdicts})

    return {
        "run": meta,
        "dataset": dataset,
        "detection_pending": detection_pending,
        "detectors": detectors,
        "ranking": [
            {
                "rank": position,
                # The detector's own name, unannotated. Partial coverage is
                # reported by `coverage`, `scored_samples` and the failed-call
                # count rather than by decorating the name, so the name stays
                # the same string across runs and views.
                "name": d["name"],
                # The stable identity of the row. Matching rows across runs --
                # build_baseline, most of all -- keys off this rather than the
                # display name.
                "key": d.get("key", ""),
                "toolset": d["toolset"],
                "coverage": d["coverage"],
                # Carried into the ranking so a reader -- and the summary
                # table -- can tell a detector that scored zero from one that
                # was never able to answer.
                "scored_samples": d["metrics"]["scored_samples"],
                "no_verdict": d["metrics"]["no_verdict"],
                "tp": d["metrics"]["tp"],
                "fp": d["metrics"]["fp"],
                "fn": d["metrics"]["fn"],
                "tn": d["metrics"]["tn"],
                "accuracy": d["metrics"]["accuracy"],
                "precision": d["metrics"]["precision"],
                "recall": d["metrics"]["recall"],
                "f1": d["metrics"]["f1"],
                "mcc": d["metrics"]["mcc"],
                "youden_j": d["metrics"]["youden_j"],
                "cwe_accuracy": d["metrics"]["cwe_accuracy"],
            }
            for position, d in enumerate(ranking, start=1)
        ],
        "rounds": build_rounds(run, manifest, results, current_round_id),
        # Present only on a derived run: the scores of the run it came from,
        # so the change is readable without opening two pages.
        "baseline": build_baseline(run),
        "agreement": agreement_matrix(manifest, results),
        "samples": samples,
    }


def evaluate_run(run_id: str, on_progress=None, balanced: bool = False) -> dict:
    """Build the report, write it into the run directory, and return it."""
    run = runstore.load_run(run_id)
    log = get_logger(run_id, on_progress)

    log.info("")
    log.info("=== Stage 4: evaluation ===")
    if balanced:
        log.info("  scoring the balanced subset; the full set is untouched")

    report = build_report(run_id, balanced=balanced)

    if balanced:
        # No comparison_report.json for this view. That file is what the
        # cross-run page reads, and a subset of one run listed beside the full
        # set of another would be read as a like-for-like ranking.
        write_json(run.balanced_evaluation_report_file, report)
        run.balanced_comparison_text_file.write_text(
            render_report(report), encoding="utf-8"
        )
        written = [run.balanced_evaluation_report_file.name,
                   run.balanced_comparison_text_file.name]
    else:
        write_json(run.evaluation_report_file, report)
        write_json(run.comparison_report_file, {
            "run_id": run_id,
            "dataset": report["dataset"],
            "ranking": report["ranking"],
            "agreement": report["agreement"],
        })
        run.comparison_text_file.write_text(
            render_report(report), encoding="utf-8"
        )
        # Only the full set decides whether the run counts as evaluated.
        run.update_metadata(status="evaluated")
        written = [run.comparison_report_file.name,
                   run.comparison_text_file.name]

    log.info(
        f"Scored {len(report['detectors'])} detector(s) over "
        f"{report['dataset']['labelled_samples']} labelled samples"
    )
    log.info("Wrote " + " and ".join(written))

    return report



# --- Text rendering ---
# Plain ASCII on purpose: the Windows console defaults to the cp1252 code page
# and raises UnicodeEncodeError on box-drawing characters.
def render_report(report: dict) -> str:
    """Render the report as plain text, for the terminal and the .txt file."""
    out: list[str] = []
    dataset = report["dataset"]

    out.append(LINE)
    out.append(f"BENCHMARK RUN: {dataset['run_id']}")
    out.append(LINE)
    out.append(f"Source           : {dataset['source']}")
    out.append(
        f"Samples          : {dataset['labelled_samples']} labelled "
        f"({dataset['vulnerable']} vulnerable / {dataset['safe']} safe)"
    )
    # Show judging counts only for runs where judges actually ran.
    if dataset.get("judges") and dataset.get("generated_samples"):
        out.append(
            f"Judging          : {dataset['generated_samples']} generated, "
            f"{dataset.get('dropped_by_judging') or 0} dropped, "
            f"{dataset['labelled_samples']} admitted"
        )
    out.append(
        f"CWE categories   : {len(dataset['cwes'])}  "
        f"({', '.join(dataset['cwes']) if dataset['cwes'] else 'none'})"
    )
    out.append("Generator        : "
               f"{config.model_display_name(dataset['generator_model'])}")
    if dataset.get("judges"):
        out.append("Judges           : " + ", ".join(
            config.model_display_name(j) for j in dataset["judges"]))

    # An unlabelled run (ingested code) has nothing to be accurate against, so
    # every rate below comes out as 0.000. Said plainly, because a column of
    # zeroes reads like "this tool scored nothing".
    unlabelled = dataset["labelled_samples"] == 0
    if unlabelled:
        out.append("")
        out.append("  NOTE: this run has no ground-truth labels, so accuracy,")
        out.append("        precision, recall, F1 and MCC are NOT")
        out.append("        meaningful and are shown as 0.000 only because the")
        out.append("        formulas divide by zero. The pairwise agreement")
        out.append("        section below IS valid -- it needs no reference")
        out.append("        answer -- as is each tool's raw flag rate.")

    # Said once, at the top. Every per-detector block below is empty in this
    # case, and a reader who scrolled straight to an absent table would have
    # no way to tell "nothing ran" from "the report broke".
    if report.get("detection_pending"):
        out.append("")
        out.append("  NOTE: no detector has run against the current labels,")
        out.append("        so this pass has no scores. Any earlier pass is")
        out.append("        listed below, measured on the sample set that was")
        out.append("        admitted at the time. Run detection for this run")
        out.append("        to score the tools on the labels in force now.")

    # --- per-detector blocks ------------------------------------------------
    for detector in report["detectors"]:
        m = detector["metrics"]
        out.append("")
        out.append(LINE)
        out.append(f"DETECTOR: {detector['name']}   "
                   f"[{toolset_label(detector['toolset'])} toolset]")
        if detector.get("failed_calls"):
            # The bare count, with no interpretation attached. What a failed
            # call means for the figures is a property of the method, stated
            # once where the method is described, not a warning repeated on
            # every detector that has one. `coverage` and `scored_samples`
            # carry the same fact in the JSON for anything reading it.
            out.append(
                f"  *** {detector['failed_calls']}/"
                f"{dataset['labelled_samples']} calls FAILED after a retry"
            )
        if unlabelled:
            flagged = sum(
                1 for sample in report["samples"]
                for verdict in [sample["verdicts"][
                    report["detectors"].index(detector)]]
                if verdict and verdict["predicted_label"] == config.LABEL_VULNERABLE
            )
            out.append(
                f"  Flagged {flagged}/{len(report['samples'])} files. "
                "No ground truth, so the rates below are not meaningful."
            )
        out.append(LINE)
        if not m["scored_samples"]:
            # Nothing was answered, so there is nothing to average. Printing
            # the usual block here would fill it with zeros, and a zero in a
            # precision column reads as "got everything wrong" rather than
            # "never answered" -- the very confusion this guard exists to stop.
            out.append("  NO RESULT: this detector answered no sample in the")
            out.append("             current set, so it has no metrics. The")
            out.append("             zeros a score would show here would mean")
            out.append("             'never answered', not 'always wrong'.")
            out.append("")
            continue
        out.append("  Confusion matrix            Predicted")
        out.append("                        vulnerable      safe")
        out.append(f"    Actual vulnerable {m['tp']:>10} {m['fn']:>9}")
        out.append(f"    Actual safe       {m['fp']:>10} {m['tn']:>9}")
        out.append("")
        out.append(f"    Accuracy               {m['accuracy']:.3f}")
        out.append(f"    Precision              {m['precision']:.3f}")
        out.append(f"    Recall                 {m['recall']:.3f}")
        out.append(f"    F1-score               {m['f1']:.3f}")
        out.append(f"    MCC                    {m['mcc']:+.3f}")
        out.append(f"    Youden's J             {m['youden_j']:+.3f}")
        out.append(
            f"    CWE identification     {m['cwe_accuracy']:.3f}  "
            f"({m['cwe_correct']}/{m['tp']} correctly categorised)"
        )
        # Printed only for runs carrying line-level ground truth; a generated
        # run has none, and a row of zeros there would read as a failure
        # rather than as a question that was never asked.
        if m.get("localisable"):
            out.append(
                f"    Localisation           "
                f"{m['localisation_accuracy']:.3f}  "
                f"({m['localised']}/{m['localisable']} pointed within "
                f"{config.LOCALISATION_TOLERANCE_LINES} line(s))"
            )
            if not m["localisation_reported"]:
                out.append(
                    "      this detector reports no line numbers, so the "
                    "0.000 above means 'did not say', not 'said wrongly'"
                )
            elif m["localisation_reported"] < m["localisable"]:
                out.append(
                    f"      named a line for {m['localisation_reported']} of "
                    f"{m['localisable']}; the rest gave a verdict only"
                )

        # Side-by-side with the strict exact-CWE policy, where available.
        strict = detector.get("metrics_strict")
        if strict:
            same = (strict["tp"] == m["tp"] and strict["fp"] == m["fp"])
            out.append("")
            out.append(
                "    CWE scope policy       hierarchy (shown above) vs strict"
            )
            out.append(
                f"      strict exact-match   TP={strict['tp']} FP={strict['fp']} "
                f"TN={strict['tn']} FN={strict['fn']}  "
                f"F1={strict['f1']:.3f}  MCC={strict['mcc']:+.3f}"
            )
            if same:
                out.append(
                    "      (identical -- the hierarchy rule changed nothing "
                    "for this tool on this run)"
                )

        if detector["per_cwe"]:
            out.append("")
            out.append("  Per-CWE detection")
            # The no-verdict column appears only when there is something to
            # report, so an ordinary run's table keeps its usual shape.
            any_missing = any(row.get("no_verdict")
                              for row in detector["per_cwe"].values())
            # Each count is composed into its own fixed-width field, so the
            # columns line up whatever the magnitudes are.
            header = (f"    {'CWE':<10} {'name':<40} "
                      f"{'detected':>9} {'named':>9}")
            out.append(header + (f" {'no verdict':>10}" if any_missing else ""))
            for cwe in sorted(detector["per_cwe"]):
                row = detector["per_cwe"][cwe]
                name = config.CWE_NAMES.get(cwe, "")[:39]
                detected = f"{row['detected']}/{row['total']}"
                named = f"{row['named']}/{row['total']}"
                line = (f"    {cwe:<10} {name:<40} "
                        f"{detected:>9} {named:>9}")
                if any_missing:
                    line += f" {row.get('no_verdict', 0):>10}"
                out.append(line)

    # --- summary table ------------------------------------------------------
    # The standard confusion matrix and the measures derived from it, one row
    # per detector. No combined score: see the module docstring for why.
    out.append("")
    out.append(LINE)
    out.append("RESULTS -- all detectors, this round")
    out.append(LINE)
    out.append(
        f"  {'detector':<36}{'toolset':<16}"
        f"{'TP':>4}{'FP':>4}{'FN':>4}{'TN':>4}"
        f"{'Acc':>8}{'Prec':>7}{'Rec':>7}{'F1':>7}{'MCC':>8}{'CWE':>7}"
    )
    for row in report["ranking"]:
        # 36 fits every detector name this suite produces; the truncation is
        # a guard against a long name from a detector added later shunting
        # the numeric columns out of alignment.
        prefix = (f"  {row['name'][:35]:<36}"
                  f"{toolset_label(row['toolset']):<16}")
        if not row.get("scored_samples", 1):
            # Dashes, not zeros. A zero in this table is a measurement; this
            # detector has none, and the two must not look alike in a column
            # a reader scans to rank tools.
            out.append(prefix + "".join(
                f"{'-':>{width}}" for width in (4, 4, 4, 4, 8, 7, 7, 7, 8, 7)
            ) + "   (no verdicts)")
            continue
        out.append(
            prefix
            + f"{row['tp']:>4}{row['fp']:>4}{row['fn']:>4}{row['tn']:>4}"
            f"{row['accuracy']:>8.3f}{row['precision']:>7.3f}"
            f"{row['recall']:>7.3f}{row['f1']:>7.3f}"
            f"{row['mcc']:>+8.3f}{row['cwe_accuracy']:>7.3f}"
        )
    out.append("")
    out.append(
        "  Acc=accuracy  Prec=precision  Rec=recall"
    )
    out.append(
        "  MCC=Matthews correlation (-1..+1, 0=chance)  "
        "CWE=correct category among true positives"
    )
    out.append(
        "  Rows are ordered by F1 for readability only -- that is a sort "
        "order, not a score."
    )

    # --- baseline -----------------------------------------------------------
    # Only on a derived run, where the question is how far the scores moved.
    baseline = report.get("baseline")
    if baseline:
        # Indexed both ways: by key for current reports, and by name so a
        # baseline written before the key existed still finds its row.
        current = {row["name"]: row for row in report["ranking"]}
        current.update({row["key"]: row for row in report["ranking"]
                        if row.get("key")})
        out.append("")
        out.append(LINE)
        out.append(f"CHANGE FROM {baseline['run_id']}")
        out.append(LINE)
        if baseline.get("perturbations"):
            out.append(f"  applied: {', '.join(baseline['perturbations'])}")
        out.append(
            f"  {'detector':<32}{'F1 before':>10}{'F1 now':>8}{'change':>8}"
            f"{'MCC before':>12}{'MCC now':>9}{'change':>8}"
        )
        for row in baseline["detectors"]:
            now = current.get(row.get("key") or "") or current.get(row["name"])
            if not now:
                continue
            # A side with no verdicts has no score to difference against. Its
            # zeros would otherwise show up as a swing the size of the other
            # side's score -- "+0.965" for a detector that never answered.
            missing = (row.get("scored_samples") == 0
                       or not now.get("scored_samples", 1))
            if missing:
                out.append(
                    f"  {row['name'][:31]:<32}"
                    + "".join(f"{'-':>{width}}"
                              for width in (10, 8, 8, 12, 9, 8))
                    + "   (no verdicts on one side)"
                )
                continue
            out.append(
                f"  {row['name'][:31]:<32}"
                f"{row['f1']:>10.3f}{now['f1']:>8.3f}"
                f"{now['f1'] - row['f1']:>+8.3f}"
                f"{row['mcc']:>+12.3f}{now['mcc']:>+9.3f}"
                f"{now['mcc'] - row['mcc']:>+8.3f}"
            )

    # --- rounds -------------------------------------------------------------
    # Only worth printing when there is something to compare against.
    rounds = report.get("rounds", [])
    if len(rounds) > 1:
        out.append("")
        out.append(LINE)
        out.append(f"ROUND COMPARISON -- {len(rounds)} passes over this run")
        out.append(LINE)
        out.append(
            "  Each pass is scored against the same verified samples, so the "
            "rows are directly"
        )
        out.append("  comparable unless marked otherwise.")
        for entry in rounds:
            out.append("")
            heading = (
                "  current pass" if entry["is_current"]
                else f"  {entry['round_id']}"
            )
            if entry.get("archived_at"):
                heading += f"   archived {entry['archived_at'][:19].replace('T', ' ')}"
            out.append(heading)
            if entry.get("label") and not entry["is_current"]:
                out.append(f"      note: {entry['label']}")
            if not entry.get("comparable", True):
                out.append(
                    f"      [NOT COMPARABLE] scored on {entry['sample_count']} "
                    f"samples, this report uses {len(report['samples'])} -- "
                    "the run was re-judged in between."
                )
            out.append(
                f"      {'detector':<32}{'TP':>4}{'FP':>4}{'FN':>4}{'TN':>4}"
                f"{'Acc':>8}{'Prec':>7}{'Rec':>7}{'F1':>7}{'MCC':>8}"
            )
            for row in entry["detectors"]:
                out.append(
                    f"      {row['name'][:31]:<32}"
                    f"{row['tp']:>4}{row['fp']:>4}{row['fn']:>4}{row['tn']:>4}"
                    f"{row['accuracy']:>8.3f}{row['precision']:>7.3f}"
                    f"{row['recall']:>7.3f}{row['f1']:>7.3f}"
                    f"{row['mcc']:>+8.3f}"
                )

    # --- agreement ----------------------------------------------------------
    if report["agreement"]:
        out.append("")
        out.append("  Pairwise agreement (Cohen's kappa; 1.0 identical, 0.0 chance)")
        for pair in report["agreement"]:
            out.append(
                f"    {pair['detector_a'][:28]:<30} vs "
                f"{pair['detector_b'][:28]:<30} "
                f"kappa={pair['kappa']:+.3f}  raw={pair['raw_agreement']:.2f}"
            )

    # --- per-sample detail --------------------------------------------------
    out.append("")
    out.append(LINE)
    out.append("PER-SAMPLE DETAIL")
    out.append(LINE)
    header = f"{'sample':<12}{'CWE':<10}{'diff':<8}{'truth':<7}"
    for detector in report["detectors"]:
        header += f"{detector['name'][:11]:<13}"
    out.append(header)

    for sample in report["samples"]:
        # Upper case for vulnerable, lower for safe: the eye picks out the
        # positive class without reading the word.
        truth = (
            "VULN" if sample.get("label") == config.LABEL_VULNERABLE
            else "safe" if sample.get("label") == config.LABEL_SAFE
            else "?"
        )
        row = (
            f"{sample['id']:<12}{(sample.get('cwe') or '-'):<10}"
            f"{str(sample.get('difficulty') or '-')[:6]:<8}{truth:<7}"
        )
        for verdict in sample["verdicts"]:
            if verdict is None:
                cell = "-"
            elif not verdict.get("predicted_label") or verdict.get("call_failed"):
                # Distinct from "-": the detector was asked and could not
                # answer, which is not the same as never having been asked.
                cell = "err"
            else:
                guess = (
                    "VULN" if verdict["predicted_label"] == config.LABEL_VULNERABLE
                    else "safe"
                )
                mark = (
                    "" if verdict["correct"] is None
                    else " ok" if verdict["correct"] else " XX"
                )
                cell = f"{guess}{mark}"
            row += f"{cell:<13}"
        out.append(row)

    out.append("")
    out.append(LINE)
    out.append(
        f"Scored {len(report['detectors'])} detector(s) over "
        f"{dataset['labelled_samples']} labelled samples."
    )
    out.append(LINE)
    return "\n".join(out)


def main() -> None:
    """Evaluate a run named on the command line, or the most recent one."""
    argv = sys.argv[1:]
    balanced = "--balanced" in argv
    targets = [a for a in argv if not a.startswith("-")]

    if targets:
        run_id = targets[0]
    else:
        latest = runstore.latest_run()
        if latest is None:
            raise SystemExit("No runs found. Run 'python src/generate.py' first.")
        run_id = latest.run_id
        print(f"No run id given; using the most recent: {run_id}")

    report = evaluate_run(run_id, balanced=balanced)
    print(render_report(report))


if __name__ == "__main__":
    main()
