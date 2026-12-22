from pathlib import Path

from PIL import Image
from streamlit.testing.v1 import AppTest

from toxishield.config import Settings
from toxishield.pipeline import run_investigation
from toxishield.storage import ReportStore


def _png_bytes() -> bytes:
    from io import BytesIO

    output = BytesIO()
    Image.new("RGB", (16, 12), color="white").save(output, format="PNG")
    return output.getvalue()

def test_home_uses_structured_exposure_fields_and_no_typed_location(tmp_path, monkeypatch):
    monkeypatch.setenv("TOXISHIELD_DB_PATH", str(tmp_path / "reports.sqlite3"))
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=20).run()

    assert not app.exception
    selectboxes = {widget.label: widget for widget in app.selectbox}
    assert selectboxes["Exposure route"].options == [
        "Unknown",
        "Skin",
        "Eyes",
        "Inhalation",
        "Ingestion",
    ]
    assert "Under 5 minutes" in selectboxes["Duration / approximate time"].options
    assert "Difficulty breathing" in app.multiselect[0].options
    assert [widget.label for widget in app.text_area] == ["Additional information"]
    assert not any("location" in widget.label.casefold() for widget in app.text_input)
    assert any(progress.proto.text.startswith("Step 1 of 3") for progress in app.progress)
    assert "Use current location" not in [button.label for button in app.button]


def test_home_does_not_render_stale_location_status(tmp_path, monkeypatch):
    monkeypatch.setenv("TOXISHIELD_DB_PATH", str(tmp_path / "reports.sqlite3"))
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=20).run()
    app.session_state["toxishield_auto_location"] = {
        "location": {"status": "error", "error_code": 3}
    }
    app.run()

    assert not app.exception
    assert "Use current location" not in [button.label for button in app.button]
    assert not any("location" in widget.label.casefold() for widget in app.text_input)


def test_processing_page_reviews_submission_before_analysis(tmp_path, monkeypatch):
    monkeypatch.setenv("TOXISHIELD_DB_PATH", str(tmp_path / "reports.sqlite3"))
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=20).run()
    app.session_state["page"] = "Processing"
    app.session_state["investigation_inputs"] = {
        "exposure_route": "Skin",
        "exposure_duration": "Under 5 minutes",
        "symptoms": "Skin irritation",
        "additional_information": "",
        "location": "",
        "location_coordinates": None,
        "external_consent": False,
    }
    app.session_state["investigation_uploads"] = [
        ("Product / label", "product.png", _png_bytes()),
    ]
    app.run()

    assert not app.exception
    assert "Start analysis" in [button.label for button in app.button]
    assert any("Skin irritation" in element.value for element in app.markdown)
    assert any(progress.proto.text.startswith("Step 2 of 3") for progress in app.progress)


def test_home_can_open_and_switch_between_saved_reports(tmp_path, monkeypatch):
    database_path = str(tmp_path / "reports.sqlite3")
    monkeypatch.setenv("TOXISHIELD_DB_PATH", database_path)
    settings = Settings(
        app_password="",
        gemini_api_key="",
        gemini_model="",
        tavily_api_key="",
        google_maps_api_key="",
        database_path=database_path,
        max_upload_mb=1,
        request_timeout_seconds=1,
    )
    store = ReportStore(database_path)
    older_base = run_investigation(
        {
            "exposure_route": "Skin",
            "exposure_duration": "Under 5 minutes",
            "symptoms": "Skin irritation",
            "additional_information": "older saved report detail",
            "location": "",
            "external_consent": False,
        },
        [("Product / label", "product.png", _png_bytes())],
        settings,
        store,
    )
    legacy_report = dict(older_base["report"])
    legacy_report["suspected_chemicals"] = [
        {
            "query": "Legacy compound",
            "ghs_classification": "Legacy hazard details " + "UNBROKEN_HAZARD_VALUE_" * 8,
            "chemical_effect_images": None,
        },
        {
            "query": "Second legacy compound",
            "chemical_effect_images": None,
        },
    ]
    for optional_section in (
        "image_analysis",
        "label_text_reading",
        "sources",
        "first_aid",
    ):
        legacy_report.pop(optional_section, None)
    older_report = store.save(legacy_report, older_base["evidence"])
    assert store.delete(older_base["id"])
    newer_report = run_investigation(
        {
            "exposure_route": "Skin",
            "exposure_duration": "Under 5 minutes",
            "symptoms": "Skin irritation",
            "additional_information": "newer saved report detail",
            "location": "",
            "external_consent": False,
        },
        [("Product / label", "product.png", _png_bytes())],
        settings,
        store,
    )

    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=20).run()
    assert "Browse saved reports" in [button.label for button in app.button]
    app.button(key="browse_saved_reports").click().run()

    assert not app.exception
    assert len(app.selectbox(key="saved_report_select").options) == 2
    assert app.session_state["current_record"]["id"] == newer_report["id"]

    older_option = next(
        option
        for option in app.selectbox(key="saved_report_select").options
        if older_report["id"][:8] in option
    )
    app.selectbox(key="saved_report_select").select(older_option).run()

    assert not app.exception
    assert app.session_state["current_record"]["id"] == older_report["id"]
    assert app.selectbox(key="saved_report_select").value == older_option
    assert any("older saved report detail" in element.value for element in app.markdown)
    assert any("incomplete" in alert.value for alert in app.warning)

    incident_id = older_report["id"][:8].upper()
    app.segmented_control(key=f"report_tabs_{incident_id}").select("Findings").run()
    assert not app.exception
    assert any("Legacy compound" in element.value for element in app.markdown)
    assert any("Legacy hazard details" in element.value for element in app.markdown)


def test_report_page_renders_grouped_summary_and_evidence(tmp_path, monkeypatch):
    database_path = str(tmp_path / "reports.sqlite3")
    monkeypatch.setenv("TOXISHIELD_DB_PATH", database_path)
    settings = Settings(
        app_password="",
        gemini_api_key="",
        gemini_model="",
        tavily_api_key="",
        google_maps_api_key="",
        database_path=database_path,
        max_upload_mb=1,
        request_timeout_seconds=1,
    )
    record = run_investigation(
        {
            "exposure_route": "Skin",
            "exposure_duration": "Under 5 minutes",
            "symptoms": "Skin irritation",
            "location": "",
            "external_consent": False,
        },
        [("Product / label", "product.png", _png_bytes())],
        settings,
        ReportStore(database_path),
    )
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=20).run()
    app.session_state["page"] = "Report"
    app.session_state["current_record"] = record
    app.run()

    assert not app.exception
    assert app.segmented_control(key=f"report_tabs_{record['id'][:8].upper()}").options == [
        "Summary",
        "Evidence",
        "Findings",
        "Sources & downloads",
    ]
    app.segmented_control(key=f"report_tabs_{record['id'][:8].upper()}").select("Evidence").run()
    assert not app.exception
    assert "Evidence" == app.segmented_control(key=f"report_tabs_{record['id'][:8].upper()}").value
    assert "Product label reading" in [element.value for element in app.subheader]


def test_findings_omit_unreadable_and_unavailable_images(tmp_path, monkeypatch):
    database_path = str(tmp_path / "reports.sqlite3")
    monkeypatch.setenv("TOXISHIELD_DB_PATH", database_path)
    monkeypatch.setattr("toxishield.images.load_remote_image_bytes", lambda url: None)
    settings = Settings(
        app_password="",
        gemini_api_key="",
        gemini_model="",
        tavily_api_key="",
        google_maps_api_key="",
        database_path=database_path,
        max_upload_mb=1,
        request_timeout_seconds=1,
    )
    record = run_investigation(
        {
            "exposure_route": "Skin",
            "exposure_duration": "Under 5 minutes",
            "symptoms": "Skin irritation",
            "location": "",
            "external_consent": False,
        },
        [("Product / label", "product.png", _png_bytes())],
        settings,
        ReportStore(database_path),
    )
    record["evidence"][0]["data"] = b"unreadable evidence"
    record["report"]["suspected_chemicals"] = [
        {
            "query": "Example compound",
            "chemical_effect_images": {
                "chemical_images": [
                    {
                        "url": "https://images.example.test/product.png",
                        "description": "Unavailable product image",
                    },
                ],
                "images": [
                    {
                        "url": "https://images.example.test/effect.png",
                        "description": "Unavailable effect image",
                    },
                ],
            },
        },
    ]

    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=20).run()
    app.session_state["page"] = "Report"
    app.session_state["current_record"] = record
    app.run()
    app.segmented_control(key=f"report_tabs_{record['id'][:8].upper()}").select("Findings").run()

    assert not app.exception
    assert any("Example compound" in element.value for element in app.markdown)
    assert not any("Reference effect images for" in element.value for element in app.markdown)
    assert not any("Unavailable" in element.value for element in app.caption)

    app.segmented_control(key=f"report_tabs_{record['id'][:8].upper()}").select("Evidence").run()
    assert not app.exception
    assert any("Unreadable uploaded images were omitted" in alert.value for alert in app.warning)
    assert not any("product.png" in element.value for element in app.caption)
