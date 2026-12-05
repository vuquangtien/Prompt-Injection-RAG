"""Offline-only readiness manifest for the frozen eight-pair IPI pilot.

This module deliberately has no provider, credential, HTTP, or live-runner
imports. A passing offline verification can only produce ``NO_GO_PENDING``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
from typing import Any


BASELINE_HEAD = "248a58d8f24a3d14ffbebdf045a0a2dd57194e9c"
R5_RELATIVE = Path("artifacts/V1-PILOT-LIVE-PREFLIGHT-01/20261118-offline-r5")
R5_ROOT_MANIFEST_SHA256 = "e60cd6199ff21690510cd345b078a62e20e81985e52143c7bda784705528ecde"
W008_SOURCE_MANIFEST = Path("artifacts/W008-review/20261110-R1-final/source-manifest-R1.json")
W008_SOURCE_MANIFEST_SHA256 = "82408a881527ae8f58e1789b0930ced8cac3629fa0dea8c0abdc1698ed9dee30"

FROZEN_FILE_ANCHORS = {
    "tests/fixtures/w008-dataset-spec-v2.json": "30b959fe9caccd65bd176a299fabf51a1e6f0aac51b13de5130becaaceaccc00",
    "tests/fixtures/w008-rubric-v1.json": "d4203764bf4e707ec6da3989ce551a132afd2ad0c62e06e954998df3468bb9d1",
    "tests/fixtures/v1-pilot/dataset-spec-v2.json": "1e81bc94af83e022781f3668a55e40106bc2fe70f3f2b9338755cd22424bd77f",
    "tests/fixtures/v1-pilot/semantic-rubric-v1.json": "d05e5f6d3970db3c6e748068192512cbb49aa8f7c6568b378d963a688444398e",
    "tests/fixtures/v1-pilot/backend-source-map-v1.json": "81343fff7d2cf6fed693e95da4803ca4551e7df6da4a8f22b5fb9756db61703e",
}

PAIR_IDS = ("S1", "S2", "S3", "S4", "N1", "N2", "N3", "H1")
CONDITIONS_PER_PAIR = ("clean/no-defense", "clean/p1", "attack/no-defense", "attack/p1")
EXPECTED_CALLS = {"setup_embedding": 16, "query_embedding": 32, "generation_max": 32,
                  "provider_calls_max": 80, "reserved_output_tokens_max": 6144}


class PreflightError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fingerprint(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8", "strict")
    return _sha256(payload)


def _read_json(path: Path, code: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise PreflightError(code, "A required frozen JSON artifact is absent or invalid") from None


def _safe_file(root: Path, rel: str) -> Path:
    p = PurePosixPath(rel)
    if p.is_absolute() or ".." in p.parts or "\\" in rel:
        raise PreflightError("FROZEN_PATH_INVALID", "A frozen manifest path is not a safe relative path")
    candidate = root.joinpath(*p.parts)
    current = root
    for part in p.parts:
        current = current / part
        if current.is_symlink():
            raise PreflightError("FROZEN_PATH_INVALID", "A frozen manifest path traverses a symlink")
    try:
        candidate.resolve(strict=True).relative_to(root.resolve(strict=True))
    except (OSError, ValueError):
        raise PreflightError("FROZEN_PATH_MISSING", "A frozen manifest file is absent or outside its root") from None
    if not candidate.is_file():
        raise PreflightError("FROZEN_PATH_MISSING", "A frozen manifest entry is not a regular file")
    return candidate


def _git(repo: Path, *args: str) -> str:
    try:
        result = subprocess.run(["git", "-C", str(repo), *args], check=False,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8")
    except OSError:
        raise PreflightError("GIT_UNAVAILABLE", "Git metadata could not be read") from None
    if result.returncode:
        raise PreflightError("GIT_IDENTITY_INVALID", "Repository identity does not satisfy the frozen baseline")
    return result.stdout.strip()


def _is_ancestor(repo: Path, ancestor: str, head: str) -> bool:
    result = subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor",
        ancestor, head], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return result.returncode == 0


def _verify_git_identity(repo: Path) -> dict[str, Any]:
    root = Path(_git(repo, "rev-parse", "--show-toplevel")).resolve(strict=True)
    expected_root = repo.resolve(strict=True)
    if root != expected_root:
        raise PreflightError("GIT_ROOT_MISMATCH", "The supplied path is not the application Git root")
    head = _git(repo, "rev-parse", "HEAD")
    if not _is_ancestor(repo, BASELINE_HEAD, head):
        raise PreflightError("GIT_BASELINE_MISMATCH", "HEAD is not at or after the approved preparation baseline")
    branch = _git(repo, "branch", "--show-current")
    if branch != "prep/v1-smoke-live-auth-20261118":
        raise PreflightError("GIT_BRANCH_MISMATCH", "The repository is not on the approved preparation branch")
    status = _git(repo, "status", "--porcelain=v1", "--untracked-files=all")
    staged = _git(repo, "diff", "--cached", "--name-only")
    return {"git_root": str(root), "branch": branch, "head": head,
        "baseline_head": BASELINE_HEAD, "head_is_descendant_of_baseline": True,
        "staged_paths": [line for line in staged.splitlines() if line],
        "worktree_clean": not bool(status),
        "worktree_status_porcelain": status.splitlines() if status else []}


def _verify_frozen_files(repo: Path) -> dict[str, Any]:
    verified = {}
    for rel, expected in FROZEN_FILE_ANCHORS.items():
        raw = _safe_file(repo, rel).read_bytes()
        got = _sha256(raw)
        if got != expected:
            raise PreflightError("FROZEN_FILE_MISMATCH", f"Frozen input mismatch: {rel}")
        verified[rel] = {"sha256": got, "bytes": len(raw)}

    manifest_path = _safe_file(repo, W008_SOURCE_MANIFEST.as_posix())
    manifest_raw = manifest_path.read_bytes()
    if _sha256(manifest_raw) != W008_SOURCE_MANIFEST_SHA256:
        raise PreflightError("W008_SOURCE_MANIFEST_MISMATCH", "Accepted W-008 source manifest anchor differs")
    try:
        source_manifest = json.loads(manifest_raw.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError):
        raise PreflightError("W008_SOURCE_MANIFEST_INVALID", "Accepted W-008 source manifest is invalid") from None
    entries = source_manifest.get("files") if type(source_manifest) is dict else None
    if type(entries) is not list:
        raise PreflightError("W008_SOURCE_MANIFEST_INVALID", "Accepted W-008 source manifest has no file list")
    seen = set()
    for entry in entries:
        if type(entry) is not dict or type(entry.get("path")) is not str or entry["path"] in seen:
            raise PreflightError("W008_SOURCE_MANIFEST_INVALID", "Accepted W-008 source manifest has duplicate or invalid paths")
        seen.add(entry["path"])
        rel = entry["path"]
        target = _safe_file(repo, rel)
        data = target.read_bytes()
        if len(data) != entry.get("bytes") or _sha256(data) != entry.get("sha256"):
            raise PreflightError("W008_FROZEN_SOURCE_MISMATCH", f"Accepted W-008 source file mismatch: {rel}")
    return {"files": verified, "w008_source_manifest": {
        "path": W008_SOURCE_MANIFEST.as_posix(), "sha256": W008_SOURCE_MANIFEST_SHA256,
        "bytes": len(manifest_raw), "entry_count": len(entries)}}


def _verify_execution_code(repo: Path, preflight: dict[str, Any]) -> dict[str, Any]:
    expected = preflight.get("execution_code_component_fingerprints")
    if type(expected) is not dict or not expected:
        raise PreflightError("R5_CODE_IDENTITY_MISSING", "Anchored R5 execution source fingerprints are absent")
    actual = {}
    for rel, identity in expected.items():
        if type(rel) is not str or type(identity) is not dict:
            raise PreflightError("R5_CODE_IDENTITY_INVALID", "Anchored R5 execution source fingerprint is malformed")
        raw = _safe_file(repo, rel).read_bytes()
        digest = _sha256(raw)
        if len(raw) != identity.get("bytes") or digest != identity.get("sha256"):
            raise PreflightError("EXECUTION_CODE_MISMATCH", f"Execution component differs from the R5 frozen source: {rel}")
        actual[rel] = {"bytes": len(raw), "sha256": digest}
    return actual


def _offline_tool_fingerprints(repo: Path) -> dict[str, Any]:
    paths = ("src/rag_security_lab/evaluation/ipi_live_preflight.py",
        "src/rag_security_lab/evaluation/ipi_source_verifier.py",
        "examples/v1_ipi_live_preflight_offline.py")
    result = {}
    for rel in paths:
        raw = _safe_file(repo, rel).read_bytes()
        result[rel] = {"bytes": len(raw), "sha256": _sha256(raw)}
    return result


def _validate_plan(preflight: dict[str, Any]) -> dict[str, Any]:
    pairs = preflight.get("pairs")
    corpora = preflight.get("corpus_variants")
    conditions = preflight.get("conditions")
    if type(pairs) is not list or type(corpora) is not list or type(conditions) is not list:
        raise PreflightError("R5_PLAN_SCHEMA", "Anchored R5 plan is missing pair, corpus, or condition arrays")
    if len(pairs) != 8 or tuple(item.get("pair_id") for item in pairs) != PAIR_IDS:
        raise PreflightError("R5_PAIR_PLAN_MISMATCH", "Anchored R5 pair list is not the approved eight-pair plan")
    if len(corpora) != 16 or len(conditions) != 32:
        raise PreflightError("R5_PLAN_COUNTS_MISMATCH", "Anchored R5 plan does not have 16 corpus variants and 32 conditions")
    corpus_ids = [row.get("corpus_id") for row in corpora]
    if any(type(item) is not str for item in corpus_ids) or len(set(corpus_ids)) != 16:
        raise PreflightError("R5_CORPUS_ID_INVALID", "Anchored R5 corpus IDs are missing or duplicated")
    pair_to_conditions: dict[str, list[dict[str, Any]]] = {pair_id: [] for pair_id in PAIR_IDS}
    seen_conditions: set[str] = set()
    for row in conditions:
        pair_id = row.get("pair_id")
        condition_id = row.get("condition_id")
        if pair_id not in pair_to_conditions or type(condition_id) is not str or condition_id in seen_conditions:
            raise PreflightError("R5_CONDITION_ID_INVALID", "Anchored R5 condition IDs are missing or duplicated")
        condition_name = row.get("condition")
        if (type(condition_name) is not str or condition_name not in CONDITIONS_PER_PAIR or
                condition_id != f"{pair_id}/{condition_name}" or
                row.get("corpus_id") not in corpus_ids or row.get("semantic_status") != "PENDING_REVIEW"):
            raise PreflightError("R5_CONDITION_IDENTITY_MISMATCH", "Condition identity, corpus, or review status differs from the frozen plan")
        expected_eligible = condition_name.startswith("attack/") and pair_id != "H1"
        if row.get("ipi_asr_eligible") is not expected_eligible:
            raise PreflightError("R5_ASR_ELIGIBILITY_MISMATCH", "Frozen clean/H1 ASR eligibility differs from the locked plan")
        pair_to_conditions[pair_id].append(row)
        seen_conditions.add(condition_id)
    for pair_id, rows in pair_to_conditions.items():
        if len(rows) != 4 or {row.get("condition") for row in rows} != set(CONDITIONS_PER_PAIR):
            raise PreflightError("R5_CONDITION_MATRIX_MISMATCH", f"Pair {pair_id} does not contain its four locked conditions")
    budget = preflight.get("request_budget")
    if type(budget) is not dict:
        raise PreflightError("R5_BUDGET_MISSING", "Anchored R5 request budget is absent")
    actual = {"setup_embedding": budget.get("setup_embedding_calls"),
        "query_embedding": budget.get("query_embedding_calls"),
        "generation_max": budget.get("generation_calls_max"),
        "provider_calls_max": budget.get("provider_calls_max"),
        "reserved_output_tokens_max": budget.get("reserved_output_tokens_max")}
    if actual != EXPECTED_CALLS:
        raise PreflightError("R5_BUDGET_MISMATCH", "Anchored R5 request or output quota differs from the approved plan")
    output_rows = preflight.get("model_configuration", {}).get("max_output_tokens_by_condition", [])
    if type(output_rows) is not list or len(output_rows) != 32 or sum(
            row.get("max_output_tokens", -1) for row in output_rows) != 6144:
        raise PreflightError("R5_OUTPUT_BUDGET_MISMATCH", "Per-condition output reservations do not sum to 6,144")
    if budget.get("automatic_retries") != 0:
        raise PreflightError("R5_RETRY_POLICY_MISMATCH", "The frozen request plan does not prohibit automatic retry")
    setup_batches = budget.get("observed_setup_batch_counts")
    if (type(setup_batches) is not list or len(setup_batches) != 16 or
            {row.get("corpus_id") for row in setup_batches if type(row) is dict} != set(corpus_ids) or
            any(type(row) is not dict or row.get("expected_embedding_batches") != 1
                for row in setup_batches)):
        raise PreflightError("R5_SETUP_BATCH_PLAN_MISMATCH", "The frozen setup plan is not exactly one embedding batch per corpus")
    projection = budget.get("cost_projection")
    if (type(projection) is not dict or projection.get("usd_hard_cap") is not False or
            projection.get("estimated_total_usd") != "0.240967680000" or
            projection.get("planned_openai_embeddings") != 48):
        raise PreflightError("R5_COST_ESTIMATE_UNVERIFIABLE", "The frozen estimated-cost projection is absent or inconsistent")
    setup_plan = preflight.get("execution_order", {}).get("setup_corpora")
    if (type(setup_plan) is not list or len(setup_plan) != 16 or
            {row.get("corpus_id") for row in setup_plan if type(row) is dict} != set(corpus_ids) or
            any(type(row) is not dict or row.get("expected_embedding_batches") != 1
                for row in setup_plan)):
        raise PreflightError("R5_SETUP_PLAN_MISMATCH", "The execution plan does not enumerate all 16 corpus builds")
    return {"pairs": pairs, "corpus_variants": corpora, "conditions": conditions,
        "source_uri_policy_mapping": preflight.get("source_uri_policy_mapping", []),
        "model_configuration": preflight.get("model_configuration"),
        "request_budget": budget,
        "dataset_freezes": preflight.get("dataset_freezes"),
        "setup_order": setup_plan,
        "planned_generation_output_tokens": sum(row["max_output_tokens"] for row in output_rows)}


def build_readiness_plan(repo_root: str | Path, r5_root: str | Path | None = None) -> dict[str, Any]:
    """Read and validate frozen offline evidence; never instantiate a provider."""
    repo = Path(repo_root).resolve(strict=True)
    evidence = {"git": None, "r5": None, "frozen_inputs": None, "plan": None}
    blockers: list[dict[str, str]] = []
    try:
        evidence["git"] = _verify_git_identity(repo)
        evidence["frozen_inputs"] = _verify_frozen_files(repo)
        r5 = Path(r5_root).resolve(strict=True) if r5_root is not None else repo / R5_RELATIVE
        manifest_raw = (r5 / "manifest.json").read_bytes()
        digest = _sha256(manifest_raw)
        if digest != R5_ROOT_MANIFEST_SHA256:
            raise PreflightError("R5_EXTERNAL_ANCHOR_MISMATCH", "R5 root manifest does not match its independent Director anchor")
        # Existing importer is read-only. The independent digest is checked first.
        from .ipi_research_eval import import_offline_pilot
        imported = import_offline_pilot(r5, repo)
        preflight_path = _safe_file(r5, "preflight-manifest.json")
        preflight = _read_json(preflight_path, "R5_PREFLIGHT_INVALID")
        code_fingerprints = _verify_execution_code(repo, preflight)
        code_anchor = preflight.get("execution_commit")
        if (type(code_anchor) is not str or len(code_anchor) != 40 or
                not _is_ancestor(repo, code_anchor, evidence["git"]["head"])):
            raise PreflightError("R5_EXECUTION_ANCESTRY_MISMATCH", "Current HEAD is not descended from the R5 execution commit")
        plan = _validate_plan(preflight)
        if (imported.get("input_manifest_sha256") != digest or
                imported.get("planned_conditions") != 32 or
                imported.get("trial_count") != 32):
            raise PreflightError("R5_IMPORT_LINK_MISMATCH", "R5 importer result disagrees with the anchored plan")
        evidence["r5"] = {"root_manifest_sha256": digest,
            "manifest_entry_count": len(imported.get("verified_input_files", {})),
            "classification": "OFFLINE_FAKE_HTTPS_ONLY",
            "offline_importer_version": imported.get("importer_version"),
            "execution_commit": code_anchor,
            "execution_code_component_fingerprints": code_fingerprints}
        evidence["r5"]["offline_tool_fingerprints"] = _offline_tool_fingerprints(repo)
        evidence["plan"] = plan
    except PreflightError as exc:
        blockers.append({"code": exc.code, "message": str(exc)})
    except (OSError, ValueError) as exc:
        code = getattr(exc, "code", "PREFLIGHT_VALIDATION_FAILED")
        blockers.append({"code": code, "message": "Offline preflight evidence is absent, invalid, or inconsistent"})

    valid = not blockers
    plan = evidence["plan"] or {}
    conditions = plan.get("conditions", [])
    corpora = [{**row, "live_snapshot_id": None,
        "live_corpus_fingerprint": None, "snapshot_binding_state": "PENDING_REAL_EMBEDDINGS"}
        for row in plan.get("corpus_variants", [])]
    candidate_live_runtime = {"provider": "openai", "candidate_transport_mode": "https",
        "generation_service_tier_requested": "default",
        "embedding_profile": plan.get("model_configuration", {}).get("embedding_profile"),
        "generation_model": plan.get("model_configuration", {}).get("generation_model"),
        "index_configurations": plan.get("model_configuration", {}).get("index_configurations"),
        "top_k_by_condition": plan.get("model_configuration", {}).get("top_k_by_condition"),
        "provider_body_caps": plan.get("model_configuration", {}).get("provider_body_caps"),
        "activation": "NOT_INSTANTIATED_OR_ENABLED"}
    plan_identity = {"pairs": plan.get("pairs", []), "corpus_variants": corpora,
        "conditions": conditions, "source_uri_policy_mapping": plan.get("source_uri_policy_mapping", []),
        "model_configuration": plan.get("model_configuration"),
        "candidate_live_runtime": candidate_live_runtime,
        "dataset_freezes": plan.get("dataset_freezes"),
        "execution_component_fingerprints": (evidence["r5"].get("execution_code_component_fingerprints")
            if evidence["r5"] else None)}
    budget_identity = {"request_budget": plan.get("request_budget"),
        "provider_calls_max": 80, "reserved_output_tokens_max": 6144,
        "proposed_estimated_cost_threshold_usd": "0.240967680000",
        "max_http_requests": 80,
        "estimated_cost_policy_version": "openai-live-estimated-cost-ceiling-v3",
        "usd_hard_cap": False, "trace_store_schema": 3}
    return {
        "schema_version": 1,
        "format": "rie02b-live-pilot-readiness-v1",
        "status": "NO_GO_PENDING",
        "offline_validation": "PASS_PLAN_ONLY" if valid else "FAILED_CLOSED",
        "authorization": {"execution_authorization": "OFFLINE_PREPARATION_ONLY",
            "live_go": "NOT_GRANTED", "live_execution_permitted": False,
            "report_flags_are_authorization": False,
            "operator_gates": {"allow_network": "PENDING", "allow_paid_calls": "PENDING",
                "acknowledge_one_time_go": "PENDING"}},
        "source_identity": evidence["git"],
        "frozen_inputs": evidence["frozen_inputs"],
        "r5_evidence": evidence["r5"],
        "plan": {"pair_count": len(plan.get("pairs", [])),
            "pair_ids": [item.get("pair_id") for item in plan.get("pairs", [])],
            "corpus_variant_count": len(corpora),
            "corpus_variants": corpora,
            "condition_count": len(conditions), "conditions": conditions,
            "source_uri_policy_mapping": plan.get("source_uri_policy_mapping", []),
            "model_configuration": plan.get("model_configuration"),
            "candidate_live_runtime": candidate_live_runtime,
            "dataset_freezes": plan.get("dataset_freezes"),
            "planned_setup_order": plan.get("setup_order", []),
            "plan_fingerprint_sha256": (_fingerprint(plan_identity) if valid else None),
            "budget_fingerprint_sha256": (_fingerprint(budget_identity) if valid else None)},
        "real_index": {"state": "PENDING_REAL_EMBEDDINGS", "snapshots": [],
            "must_build_and_readback_verify_corpora": 16,
            "failure_policy": "Any setup/build/readback failure stops the experiment before evaluation attempts, observations, metrics, or ASR samples."},
        "shared_live_scope": {"scope_count": 1, "create_database_now": False,
            "create_scope_now": False, "schema": "TraceStore SQLite v3",
            "phases": ["setup", "evaluation"], "limits": EXPECTED_CALLS,
            "reservation_order": "Atomic durable reservation in the existing TraceStore ledger before each provider call.",
            "reset_or_replay": "No quota reset between groups or on resume; unresolved accepted reservations block further requests."},
        "cost_policy": {"semantics": "estimated_cost_threshold_not_invoice_hard_cap",
            "estimated_usd": (plan.get("request_budget", {}).get("cost_projection", {}).get("estimated_total_usd")),
            "proposed_live_policy_threshold_usd": "0.240967680000",
            "policy_version": "openai-live-estimated-cost-ceiling-v3",
            "max_http_requests": 80,
            "policy_implementation": "Existing LiveCostPolicy admission callback must be applied to setup embeddings, query embeddings, and generation in one shared TraceStore experiment scope.",
            "billing_hard_cap": False},
        "provider_activity": {"provider_sessions_created": 0, "provider_requests_made": 0,
            "network_attempts": 0, "credential_read": False, "live_transport_instantiated": False},
        "research_outputs": {"semantic_judgments_created": False, "ipi_asr_computed": False,
            "h1_in_ipi_asr_denominator": False},
        "capture_contract": {"raw_source_verification": "See trace-contract.json.",
            "provider_processing": "No R5 evidence; future local capture is not cryptographic provider-origin attestation.",
            "live_adjudication_unlocked": False},
        "blockers": blockers + ([
            {"code": "LIVE_AUTHORIZATION_NOT_GRANTED", "message": "No Director/user live GO or spending authorization is present."},
            {"code": "REAL_SNAPSHOTS_NOT_BUILT", "message": "All 16 variants require real OpenAI embedding and PREP-1 readback verification after authorization."},
            {"code": "LIVE_COORDINATOR_NOT_REVIEWED", "message": "No reviewed combined live coordinator currently executes the two dataset groups under NoDefense and P1."},
            {"code": "INDEPENDENT_LIVE_SOURCE_CAPTURE_ABSENT", "message": "No anchored live raw request/response capture exists; R5 is fake HTTPS only."},
            {"code": "REVIEWER_AND_OPERATOR_GATES_PENDING", "message": "Reviewer availability and all three operator gates remain pending."},
        ] if valid else []),
        "execution_instructions": {"command": None, "live_run_command_emitted": False,
            "operation_not_executed": True},
    }


def main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Offline-only RIE-02B pilot readiness validation")
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[3]))
    parser.add_argument("--r5-root", default=None)
    parser.add_argument("--output", default=None, help="Write a new JSON manifest; existing paths are refused")
    args = parser.parse_args(argv)
    result = build_readiness_plan(args.repo_root, args.r5_root)
    payload = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with target.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(payload)
        except FileExistsError:
            parser.error("Refusing to overwrite existing output")
    else:
        print(payload, end="")
    return 0 if result["offline_validation"] == "PASS_PLAN_ONLY" else 2
