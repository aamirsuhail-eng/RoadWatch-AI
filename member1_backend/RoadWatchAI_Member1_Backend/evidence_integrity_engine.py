
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime, timezone


# --------------------------------------------------
# ROADWATCH AI - EVIDENCE INTEGRITY ENGINE
# Member 1: Backend Module
# --------------------------------------------------

DATA_DIR = Path("data") / "evidence_integrity"
REGISTRY_FILE = DATA_DIR / "evidence_registry.json"
AUDIT_FILE = DATA_DIR / "verification_audit.json"

CHUNK_SIZE = 1024 * 1024


def current_timestamp():
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


def load_json(file_path, default):
    """Load JSON data safely."""
    if not file_path.exists():
        return default

    try:
        with open(file_path, "r", encoding="utf-8") as file:
            return json.load(file)
    except (json.JSONDecodeError, OSError):
        raise RuntimeError(
            f"Unable to read data file: {file_path}"
        )


def save_json(file_path, data):
    """Save JSON safely using a temporary file."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    temp_file = file_path.with_suffix(".tmp")

    with open(temp_file, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)

    os.replace(temp_file, file_path)


def calculate_sha256(file_path):
    """Calculate SHA-256 fingerprint without loading the whole file."""

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        while True:
            chunk = file.read(CHUNK_SIZE)

            if not chunk:
                break

            sha256.update(chunk)

    return sha256.hexdigest()


def record_audit(evidence_id, action, status, message):
    """Record every registration or verification operation."""

    audit = load_json(AUDIT_FILE, [])

    audit.append({
        "evidence_id": evidence_id,
        "action": action,
        "status": status,
        "message": message,
        "timestamp": current_timestamp()
    })

    save_json(AUDIT_FILE, audit)


def register_evidence(video_path):
    """
    Register an accident video and save its SHA-256 fingerprint.

    Returns a structured dictionary for future dashboard use.
    """

    try:
        path = Path(video_path).expanduser().resolve()

        if not path.exists() or not path.is_file():
            return {
                "success": False,
                "status": "file_not_found",
                "message": "Evidence video does not exist."
            }

        fingerprint = calculate_sha256(path)

        evidence_id = (
            "RWA-EVD-" +
            datetime.now().strftime("%Y%m%d%H%M%S%f")
        )

        record = {
            "evidence_id": evidence_id,
            "filename": path.name,
            "file_path": str(path),
            "file_size_bytes": path.stat().st_size,
            "sha256": fingerprint,
            "registered_at": current_timestamp()
        }

        registry = load_json(REGISTRY_FILE, {})
        registry[evidence_id] = record

        save_json(REGISTRY_FILE, registry)

        record_audit(
            evidence_id,
            "REGISTRATION",
            "SUCCESS",
            "Evidence fingerprint registered."
        )

        return {
            "success": True,
            "status": "registered",
            "message": "Evidence registered successfully.",
            "evidence": record
        }

    except (OSError, RuntimeError) as error:
        return {
            "success": False,
            "status": "error",
            "message": str(error)
        }


def verify_evidence(evidence_id):
    """
    Verify a registered video against its original fingerprint.

    Possible statuses:
    verified, integrity_mismatch, file_missing, not_found
    """

    try:
        registry = load_json(REGISTRY_FILE, {})
        record = registry.get(evidence_id)

        if record is None:
            return {
                "success": False,
                "status": "not_found",
                "message": "Evidence ID was not found."
            }

        path = Path(record["file_path"])

        if not path.exists() or not path.is_file():
            status = "file_missing"
            message = "Registered evidence file is missing."

        else:
            current_hash = calculate_sha256(path)

            if current_hash == record["sha256"]:
                status = "verified"
                message = "Evidence integrity verified successfully."
            else:
                status = "integrity_mismatch"
                message = (
                    "Evidence content differs from the registered "
                    "fingerprint."
                )

        record_audit(
            evidence_id,
            "VERIFICATION",
            status.upper(),
            message
        )

        return {
            "success": True,
            "evidence_id": evidence_id,
            "status": status,
            "message": message,
            "original_sha256": record["sha256"],
            "current_sha256": (
                current_hash if path.exists() and path.is_file()
                else None
            ),
            "verified_at": current_timestamp()
        }

    except (OSError, RuntimeError, KeyError) as error:
        return {
            "success": False,
            "status": "error",
            "message": str(error)
        }


def get_evidence_history():
    """Return all registered evidence records."""

    return list(load_json(REGISTRY_FILE, {}).values())


def get_verification_history():
    """Return all registration and verification audit records."""

    return load_json(AUDIT_FILE, [])



def get_dashboard_summary():
    """Return latest integrity status for each registered video."""

    registry = load_json(REGISTRY_FILE, {})
    audit = load_json(AUDIT_FILE, [])

    # Store the latest verification status for each registered video.
    latest_status = {}

    verification_attempts = 0

    for item in audit:
        if item.get("action") != "VERIFICATION":
            continue

        verification_attempts += 1

        evidence_id = item.get("evidence_id")

        if evidence_id in registry:
            latest_status[evidence_id] = item.get("status")

    # Count the latest status of each registered video.
    verified = sum(
        status == "VERIFIED"
        for status in latest_status.values()
    )

    mismatches = sum(
        status == "INTEGRITY_MISMATCH"
        for status in latest_status.values()
    )

    missing = sum(
        status == "FILE_MISSING"
        for status in latest_status.values()
    )

    pending = sum(
        evidence_id not in latest_status
        for evidence_id in registry
    )

    return {
        "total_registered": len(registry),
        "verified": verified,
        "integrity_mismatches": mismatches,
        "missing_files": missing,
        "pending_verification": pending,
        "total_verification_attempts": verification_attempts
    }
