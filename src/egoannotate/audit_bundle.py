"""One-command tamper-evident audit bundle (`AUDIT_CERTIFICATE.json` + `AUDIT_SUMMARY.md`) for automated/human auditors."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.egoannotate.groot_bridge import validate_groot_modality_json
from src.egoannotate.policy_gate import validate_lerobot_v3_dataset

_STRICT_IP_BLOCKED_MARKERS = ("rtmw_133_apache", "cocktail14", "unik3d", "mano", "moge2", "moge-2")


def _sha256_or_none(p: Path) -> str | None:
    if not p.exists() or not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_gate_script(script_rel: str, args: list[str], repo_root: Path) -> dict[str, Any]:
    sp = repo_root / script_rel
    if not sp.exists():
        return {"gate": script_rel, "executed": False, "passed": False, "returncode": -1, "tail": "script_missing"}
    r = subprocess.run([sys.executable, str(sp), *args], capture_output=True, text=True, check=False, cwd=str(repo_root))
    lines = [ln for ln in (r.stdout + "\n" + r.stderr).splitlines() if ln.strip()]
    return {
        "gate": sp.name,
        "executed": True,
        "passed": r.returncode == 0,
        "returncode": int(r.returncode),
        "tail": " | ".join(lines[-3:])[:300],
    }


def generate_audit_bundle(
    target_dir: Path,
    *,
    gold_json: Path | None = None,
    labels_csv: Path | None = None,
    commercial_strict: bool = False,
    run_smoke_train: bool = False,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Run independent policy/modality/episode gates and write AUDIT_CERTIFICATE.json + AUDIT_SUMMARY.md with explicit claim tier."""
    tdir = Path(target_dir).resolve()
    root = Path(repo_root).resolve() if repo_root else Path(__file__).resolve().parents[2]
    is_episode = (tdir / "run_report.json").exists()
    lr_dir = (tdir / "lerobot_v3") if (tdir / "lerobot_v3" / "meta" / "info.json").exists() else tdir

    checks: dict[str, Any] = {}
    hard_failures: list[str] = []

    # 1. Layer 7 Policy Gate (real ffprobe MP4 packet PTS, visual integrity, finite-diff, GR00T modality)
    pg = validate_lerobot_v3_dataset(lr_dir, run_smoke_train=run_smoke_train, smoke_epochs=4)
    checks["policy_gate"] = pg
    if not pg.get("passed"):
        hard_failures.append(f"policy_gate:{pg.get('errors')}")

    # 2. Strict GR00T N1.7 modality + relative_stats.json check
    gm = validate_groot_modality_json(lr_dir)
    checks["groot_modality"] = gm
    if not gm.get("passed"):
        hard_failures.append(f"groot_modality:{gm.get('errors')}")

    # 3. Repository & Live Episode Gates (G01, G06, G14-G17, G19-G20)
    gate_results: list[dict[str, Any]] = [_run_gate_script("gates/g01_no_hardcoded_verdicts.py", [], root)]
    if is_episode or (tdir / "meta" / "info.json").exists():
        for g_rel in (
            "gates/g06_lerobot_v3.py",
            "gates/g14_cross_report_parity.py",
            "gates/g15_semantic_video_distinctness.py",
            "gates/g16_privacy_dual_detector.py",
            "gates/g17_metadata_flag_parity.py",
            "gates/g19_stale_artifact_chain.py",
            "gates/g20_four_robot_independent.py",
        ):
            if (not is_episode) and g_rel != "gates/g06_lerobot_v3.py":
                continue
            if (tdir / "annotations.json").exists() or g_rel in ("gates/g06_lerobot_v3.py", "gates/g16_privacy_dual_detector.py"):
                gate_results.append(_run_gate_script(g_rel, [str(tdir)], root))
    checks["gates"] = gate_results
    for gr in gate_results:
        if not gr["passed"]:
            hard_failures.append(f"{gr['gate']}:rc={gr['returncode']}")

    # 4. Honest Human Gold-Set Calibration Status (G05 & G18) — NEVER fabricated
    gold_status: dict[str, Any] = {"g05_chirality": "UNVERIFIED_REQUIRES_HUMAN_GOLD", "g18_gold_set": "UNVERIFIED_REQUIRES_HUMAN_GOLD"}
    gold_target: Path | None = tdir if is_episode else None
    if gold_target is None and (tdir.parent / "episodes").is_dir():
        qa_eps = sorted(p.parent for p in (tdir.parent / "episodes").glob("*/pipeline_eval_view.json"))
        if qa_eps:
            gold_target = qa_eps[0]
    if gold_target is not None and labels_csv is not None and Path(labels_csv).exists():
        g05 = _run_gate_script("gates/g05_chirality.py", [str(gold_target), "--labels-csv", str(labels_csv)], root)
        gold_status["g05_chirality"] = "VERIFIED" if g05["passed"] else "FAILED"
        if not g05["passed"]:
            hard_failures.append("g05_chirality:failed")
    if gold_target is not None and gold_json is not None and Path(gold_json).exists():
        g18 = _run_gate_script("gates/g18_gold_set_thresholds.py", [str(gold_target), "--gold", str(gold_json)], root)
        gold_status["g18_gold_set"] = "VERIFIED" if g18["passed"] else "FAILED"
        if not g18["passed"]:
            hard_failures.append("g18_gold_set:failed")
    checks["human_gold_calibration"] = gold_status

    # 5. Degradations & Deep Commercial IP Provenance Gate
    degradations: list[dict[str, Any]] = []
    ip_violations: list[str] = []
    if is_episode:
        rep = json.loads((tdir / "run_report.json").read_text(encoding="utf-8"))
        degradations = list(rep.get("degradations") or [])
        exec_map = (rep.get("backends_executed") or (rep.get("provenance") or {}).get("backends_executed") or {})
        blob = json.dumps(exec_map).lower()
        if commercial_strict:
            for mk in _STRICT_IP_BLOCKED_MARKERS:
                if mk in blob:
                    ip_violations.append(mk)
    checks["degradations"] = degradations
    checks["commercial_strict_ip"] = {"enabled": commercial_strict, "violations": ip_violations, "passed": len(ip_violations) == 0}
    if ip_violations:
        hard_failures.append(f"commercial_strict_ip:{ip_violations}")
    if commercial_strict:
        bad_degs = [d for d in degradations if str(d.get("severity", "warn")).lower() in ("warn", "error")]
        if bad_degs:
            hard_failures.append(f"commercial_strict_degradations:{len(bad_degs)}")

    # 6. Artifact SHA-256 Digest Chain
    digests = {
        fn: _sha256_or_none(tdir / fn)
        for fn in ("run_report.json", "dataset_card.json", "annotations.json", "lerobot_v3/meta/info.json", "lerobot_v3/meta/stats.json", "lerobot_v3/meta/relative_stats.json", "meta/info.json", "meta/stats.json", "meta/relative_stats.json")
        if _sha256_or_none(tdir / fn) is not None
    }
    git_sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False, cwd=str(root)).stdout.strip() or "unknown"

    smoke = (checks.get("policy_gate") or {}).get("policy_smoke")
    if isinstance(smoke, dict) and isinstance(smoke.get("parquet"), str):
        try:
            smoke["parquet"] = str(Path(smoke["parquet"]).resolve().relative_to(tdir))
        except Exception:  # noqa: BLE001
            smoke["parquet"] = Path(smoke["parquet"]).name
    try:
        target_label = str(tdir.relative_to(root))
    except ValueError:
        target_label = tdir.name

    overall_ok = len(hard_failures) == 0
    g05_v = gold_status["g05_chirality"] == "VERIFIED"
    g18_v = gold_status["g18_gold_set"] == "VERIFIED"
    claim_tier = "FAILED" if not overall_ok else ("GOLD_CALIBRATED" if (g05_v and g18_v) else ("SILVER_PARTIAL_GOLD" if (g05_v or g18_v) else "BRONZE_AUTOMATED_ONLY"))
    cert = {
        "schema": "egoannotate_audit_certificate_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha,
        "target_dir": target_label,
        "claim_tier": claim_tier,
        "gates_executed": [gr["gate"] for gr in gate_results],
        "automated_audit_passed": overall_ok,
        "hard_failures": hard_failures,
        "degradation_count": len(degradations),
        "human_gold_calibration": gold_status,
        "artifact_sha256": digests,
        "checks": checks,
    }
    (tdir / "AUDIT_CERTIFICATE.json").write_text(json.dumps(cert, indent=2), encoding="utf-8")

    md_lines = [
        f"# EgoAnnotate Independent Audit Summary (`{tdir.name}`)",
        "",
        f"- **Generated (UTC):** `{cert['generated_utc']}` | **Git SHA:** `{git_sha}`",
        f"- **Claim Tier:** `{claim_tier}` | **Automated Gates Executed:** `{len(gate_results)}` (`{'ALL_AUTOMATED_CHECKS_OK' if overall_ok else 'FAILED'}`; hard failures: `{len(hard_failures)}`)",
        f"- **Human Gold Calibration (G05/G18):** `G05={gold_status['g05_chirality']}`, `G18={gold_status['g18_gold_set']}`",
        f"- **Recorded Backend Degradations:** `{len(degradations)}`",
        f"- **MP4 Packet PTS Max Jitter:** `{pg.get('max_mp4_packet_pts_jitter_s', 0.0)}s` (monotonic=`{pg.get('mp4_packet_monotonic')}`, black frames=`{pg.get('visual_black_frames_sampled', 0)}`)",
        f"- **GR00T Modality & Relative Stats (H=16):** `modality_ok={gm.get('passed')}`, `relative_stats={gm.get('has_relative_stats')}`",
        "",
        "## Gate Execution Table",
        "| Gate | Exit Code | Result |",
        "|---|---|---|",
    ]
    for gr in gate_results:
        md_lines.append(f"| `{gr['gate']}` | `{gr['returncode']}` | `{'OK' if gr['passed'] else 'FAIL'}` |")
    if hard_failures:
        md_lines.extend(["", "## Hard Failures"] + [f"- `{hf}`" for hf in hard_failures])
    (tdir / "AUDIT_SUMMARY.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return cert
