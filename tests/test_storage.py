from io import BytesIO
import hashlib
import json

from PIL import Image

from toxishield.storage import ReportStore


def evidence_png() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (4, 4), color="white").save(buffer, format="PNG")
    return buffer.getvalue()


def test_report_and_original_evidence_are_stored_and_verifiable(tmp_path):
    store = ReportStore(str(tmp_path / "reports.sqlite3"))
    image = evidence_png()
    report = {
        "incident": {"id": "pending", "created_at": "pending"},
        "triage": {"level": "Insufficient information"},
        "reported_context": {},
        "evidence": [{
            "role": "Product / label",
            "filename": "label.png",
            "mime_type": "image/png",
            "sha256": hashlib.sha256(image).hexdigest(),
        }],
        "image_analysis": {"status": "not_configured"},
        "label_text_reading": {"status": "not_configured"},
        "suspected_chemicals": [],
        "historical_incidents": {"results": []},
        "similarity": {},
        "first_aid": [],
        "poison_information": {},
        "medical_facilities": {"results": []},
        "recommended_professional_assessment": [],
        "evidence_limitations": [],
        "sources": [],
    }
    record = store.save(report, [{
        "role": "Product / label",
        "filename": "label.png",
        "mime_type": "image/png",
        "sha256": hashlib.sha256(image).hexdigest(),
        "data": image,
    }])

    result = store.verify(record["id"])
    assert result["valid"]
    assert store.get(record["id"])["evidence"][0]["data"] == image

    stored = store.get(record["id"])
    corrupted = dict(stored["report"])
    corrupted["triage"] = {"level": "changed"}
    with store._connect() as connection:
        connection.execute(
            "UPDATE reports SET report_json = ? WHERE id = ?",
            (json.dumps(corrupted).encode("utf-8"), record["id"]),
        )
    assert not store.verify(record["id"])["report_hash_valid"]

    with store._connect() as connection:
        connection.execute(
            "UPDATE evidence SET data = ?, sha256 = ? WHERE report_id = ?",
            (b"changed evidence", hashlib.sha256(b"changed evidence").hexdigest(), record["id"]),
        )
    assert not store.verify(record["id"])["evidence_hashes_valid"]

    assert store.delete(record["id"])
    assert store.get(record["id"]) is None
    assert not store.verify(record["id"])["exists"]
    with store._connect() as connection:
        action = connection.execute(
            "SELECT action FROM audit_log WHERE report_id = ? ORDER BY id DESC LIMIT 1",
            (record["id"],),
        ).fetchone()
    assert action["action"] == "deleted"
