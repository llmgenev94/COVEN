"""Stage 3 of the pipeline -- run the tools under test.

Takes the samples that survived judging and runs any selection of detectors
over them, writing one result file per detector into the run directory. A
detector that cannot run is skipped and recorded, never scored as "safe".
"""

from __future__ import annotations

import inspect
import sys
import time
import traceback

import config
import runstore
from common import get_logger, write_json
from detectors import DETECTOR_REGISTRY
from detectors.llm_tools import run_llm_detector
from detectors.ml_models import run_farasat
from detectors.lstm_pipeline import ModelUnavailable
from detectors.static_tools import run_bandit, run_codeql, run_semgrep

# Map registry keys to runner functions while keeping heavy imports lazy.
RUNNERS = {
    "static_bandit": run_bandit,
    "static_semgrep": run_semgrep,
    "static_codeql": run_codeql,
    "ml_farasat": run_farasat,
    "llm_detector": run_llm_detector,
}

# Families registered in models.local.json get a runner built for them, so a
# model added through the /models page or manage_models.py is actually
# executable rather than merely listed. Shipped keys are never overwritten.
try:
    from detectors.ml_models import runner_for, user_family_keys

    for _key in user_family_keys():
        RUNNERS.setdefault(_key, runner_for(_key))
except Exception as _exc:                                    # noqa: BLE001
    # A broken overlay must not stop the shipped detectors from running.
    print(f"WARNING: registered ML detectors unavailable ({_exc})")


DEFAULT_TOOLS = [
    "static_bandit", "static_semgrep", "static_codeql",
    "ml_farasat", "llm_detector",
]


def _takes_on_count(runner) -> bool:
    """Whether a detector's runner accepts the per-sample progress counter."""
    try:
        return "on_count" in inspect.signature(runner).parameters
    except (TypeError, ValueError):                 # not introspectable
        return False


def run_detection(
    run_id: str,
    tools: list[str] | None = None,
    llm_provider: str | None = None,
    llm_models: list[str] | None = None,
    on_progress=None,
    on_count=None,
    should_stop=None,
) -> dict:
    """Run the selected detectors over a run's verified samples."""
    run = runstore.load_run(run_id)
    log = get_logger(run_id, on_progress)

    manifest = run.read_verified_manifest()
    if not manifest:
        raise SystemExit(
            f"Run {run_id} has no samples to analyse. Generate and judge first."
        )

    tools = tools or list(DEFAULT_TOOLS)
    unknown = [t for t in tools if t not in RUNNERS]
    if unknown:
        raise SystemExit(f"Unknown detector(s): {', '.join(unknown)}")

    # Report judge/detector overlap.
    run_judges = set(run.metadata().get("judges") or [])
    overlap = sorted(run_judges.intersection(llm_models or []))
    if overlap:
        log.warning(
            f"  NOTE: {', '.join(overlap)} also judged this run, so its "
            "detector row is scored against labels it helped certify. "
            "Expect it to read better than it is; cite it with that said."
        )

    judged = run.verified_manifest_file.exists()

    log.info("")
    log.info("=== Stage 3: detection ===")
    log.info(
        f"Running {len(tools)} detector(s) over {len(manifest)} "
        f"{'verified' if judged else 'unverified'} samples"
    )
    if not judged:
        log.warning(
            "This run has not been judged, so detectors are being scored "
            "against unverified generator labels."
        )

    succeeded: list[str] = []
    failed: list[dict] = []

    for tool_key in tools:
        # Stop between detectors, never midway through one result file.
        if should_stop is not None and should_stop():
            log.warning(
                f"  Stop requested; skipping {tool_key} and every detector "
                "after it. The detectors that finished are kept and can be "
                "evaluated."
            )
            break

        started = time.time()
        try:
            if tool_key == "llm_detector":
                if llm_models is not None and not llm_models:
                    log.info(
                        "  skipping the LLM toolset: no model selected"
                    )
                    continue

                # Expand the LLM toolset into one detector per selected model.
                for model in (llm_models or [None]):
                    result = run_llm_detector(
                        run, manifest, log,
                        provider=llm_provider, model=model,
                        on_count=on_count,
                    )
                    result["runtime_seconds"] = round(time.time() - started, 2)
                    write_json(
                        run.detection_file(result["detector_key"]), result
                    )
                    succeeded.append(result["detector_key"])
                    started = time.time()
            else:
                runner = RUNNERS[tool_key]
                result = (runner(run, manifest, log, on_count=on_count)
                          if _takes_on_count(runner)
                          else runner(run, manifest, log))
                result["runtime_seconds"] = round(time.time() - started, 2)
                write_json(run.detection_file(tool_key), result)
                succeeded.append(tool_key)

        except ModelUnavailable as exc:
            # Skip unavailable models without a traceback or false "safe" scores.
            log.warning(f"  {tool_key} skipped: {exc}")
            failed.append({
                "tool": tool_key, "reason": "model_unavailable",
                "detail": str(exc),
            })

        except Exception as exc:  # noqa: BLE001 - one toolset must not kill the run
            log.warning(f"  {tool_key} failed: {exc}")
            # Full traceback to the run log only; the browser sees the message.
            log.info(traceback.format_exc())
            failed.append({
                "tool": tool_key, "reason": "error", "detail": str(exc)[:500],
            })

    # Preserve each pass independently for tool-selection comparisons.
    round_id = run.record_detection_round(
        succeeded,
        label=", ".join(tools),
        extra={
            "llm_models": list(llm_models or []),
            "failed": [f["tool"] for f in failed],
            # Record judge/detector overlap for later readers.
            "also_judged": overlap,
        },
    )
    if round_id:
        log.info(f"Recorded this pass as {round_id}")

    run.update_metadata(
        status="detected",
        detectors_run=succeeded,
        detectors_failed=[f["tool"] for f in failed],
        detection_sample_count=len(manifest),
        # Detectors that also judged the scored set.
        detectors_that_also_judged=overlap,
        # This pass used the current labels.
        detection_stale_after_judging=False,
    )

    log.info(
        f"Detection complete: {len(succeeded)} succeeded, {len(failed)} failed"
    )

    return {
        "run_id": run_id,
        "samples": len(manifest),
        "succeeded": succeeded,
        "failed": failed,
        "also_judged": overlap,
    }


# The LLM toolset supports multiple backends, each with separate credentials.
# Reachability is checked at selection and on the first call.
def available_tools() -> dict[str, bool]:
    """Report which detectors can actually run in this environment."""
    status: dict[str, bool] = {}

    try:
        from detectors.static_tools import tool_available
        status["static_bandit"] = tool_available("bandit")
        status["static_semgrep"] = tool_available("semgrep")
        # CodeQL is a standalone CLI, not a console script in the virtualenv,
        # so it has its own lookup. This only stats paths.
        from detectors.static_tools import codeql_available
        status["static_codeql"] = codeql_available()
    except Exception:  # noqa: BLE001
        status["static_bandit"] = status["static_semgrep"] = False
        status["static_codeql"] = False

    # Check pretrained weight files without loading TensorFlow.
    try:
        from detectors.ml_models import family_available
        status["ml_farasat"] = family_available("ml_farasat")
    except Exception:  # noqa: BLE001
        status["ml_farasat"] = False


    # Check credentials without network probes;
    try:
        from common import credential_status
        creds = credential_status()
        has_api = bool(creds["judgment_url"] and creds["judgment_key"])

        import config
        from providers import systemone_available
        has_typed = any(
            systemone_available(model)[0] for model in config.SYSTEMONE_MODELS
        )
        status["llm_detector"] = bool(
            has_api or creds["anthropic_key"] or creds["openai_key"]
            or has_typed
        )
    except Exception:  # noqa: BLE001
        status["llm_detector"] = False

    return status


def main() -> None:
    """Run detection from the command line."""
    args = sys.argv[1:]

    if args:
        run_id, tools = args[0], (args[1:] or None)
    else:
        latest = runstore.latest_run()
        if latest is None:
            raise SystemExit("No runs found. Run 'python src/generate.py' first.")
        run_id, tools = latest.run_id, None
        print(f"No run id given; using the most recent: {run_id}")

    summary = run_detection(run_id, tools=tools, on_progress=print)
    if summary["failed"]:
        for failure in summary["failed"]:
            print(f"  ! {failure['tool']}: {failure['detail'][:200]}")


if __name__ == "__main__":
    main()
