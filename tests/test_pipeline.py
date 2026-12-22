from io import BytesIO

from PIL import Image

from toxishield.config import Settings
from toxishield.pipeline import _label_text, _ocr_brand_candidates, run_investigation
from toxishield.storage import ReportStore


def png_bytes() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (8, 8), color="white").save(buffer, format="PNG")
    return buffer.getvalue()


def test_only_explicitly_read_label_text_is_sent_to_chemical_lookup():
    assert _label_text({
        "observations": [{
            "visible_details": "The image appears to show ingredients: unknown powder.",
            "legible_text": "",
        }],
    }) == ""


def test_ocr_brand_candidate_can_be_found_amid_single_line_product_text():
    assert _ocr_brand_candidates(
        "KILLS 99.9% of VIRUSES & BACTERIA CLOROX DISINFECTING BLEACH 121 FL OZ"
    ) == ["Clorox"]


def test_local_investigation_saves_report_without_external_calls(tmp_path, monkeypatch):
    def unexpected_call(*args, **kwargs):
        raise AssertionError("External provider called without consent.")

    monkeypatch.setattr("toxishield.pipeline.analyze_images_with_gemini", unexpected_call)
    monkeypatch.setattr("toxishield.pipeline.lookup_pubchem", unexpected_call)
    monkeypatch.setattr("toxishield.pipeline.search_tavily", unexpected_call)
    monkeypatch.setattr("toxishield.pipeline.search_nearby_facilities", unexpected_call)
    settings = Settings(
        app_password="",
        gemini_api_key="test",
        gemini_model="test-model",
        tavily_api_key="test",
        google_maps_api_key="test",
        database_path=str(tmp_path / "reports.sqlite3"),
        max_upload_mb=1,
        request_timeout_seconds=1,
    )
    store = ReportStore(settings.database_path)

    record = run_investigation(
        {
            "exposure_route": "Skin",
            "exposure_duration": "Not provided",
            "symptoms": "",
            "location": "",
            "external_consent": False,
        },
        [("Product / label", "product.png", png_bytes())],
        settings,
        store,
    )

    assert record["report"]["image_analysis"]["status"] == "consent_required"
    assert record["report"]["triage"]["level"] == "Insufficient information"
    assert record["pdf"].startswith(b"%PDF")
    assert store.verify(record["id"])["valid"]


def test_consented_pipeline_saves_provider_results(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "toxishield.pipeline.analyze_images_with_gemini",
        lambda *args: {
            "status": "complete",
            "observations": [{
                "image_role": "Product / label",
                "image_type": "label",
                "visible_details": "",
                "legible_text": "Ingredients: ethanol.",
            }],
            "uncertainties": [],
        },
    )
    monkeypatch.setattr(
        "toxishield.pipeline.lookup_pubchem",
        lambda name, timeout: {"status": "complete", "query": name, "name": "ethanol"},
    )
    monkeypatch.setattr(
        "toxishield.pipeline.search_tavily",
        lambda query, settings: {"status": "complete", "results": [{"title": "Source", "url": "https://example.org"}]},
    )
    monkeypatch.setattr(
        "toxishield.pipeline.search_google_vision_web",
        lambda images, settings: {"status": "complete", "results": []},
    )
    monkeypatch.setattr(
        "toxishield.pipeline.search_chemical_effect_images",
        lambda chemical, settings, **kwargs: {"status": "complete", "images": []},
    )
    monkeypatch.setattr(
        "toxishield.pipeline.search_nearby_facilities",
        lambda location, settings: {
            "status": "complete",
            "source": "Google Places",
            "results": [{
                "name": "Example Hospital",
                "address": "Example address",
                "phone": "Not provided",
                "google_maps_uri": "https://maps.google.com/example",
                "lat": 40.7,
                "lng": -74.0,
                "attributions": [],
            }],
        },
    )
    settings = Settings(
        app_password="",
        gemini_api_key="test",
        gemini_model="test-model",
        tavily_api_key="test",
        google_maps_api_key="test",
        database_path=str(tmp_path / "reports.sqlite3"),
        max_upload_mb=1,
        request_timeout_seconds=1,
    )
    record = run_investigation(
        {
            "exposure_route": "Skin",
            "exposure_duration": "Not provided",
            "symptoms": "",
            "location": "",
            "external_consent": True,
        },
        [("Product / label", "product.png", png_bytes())],
        settings,
        ReportStore(settings.database_path),
    )

    assert record["report"]["suspected_chemicals"][0]["query"] == "ethanol"
    assert record["report"]["suspected_chemicals"][0]["evidence_source"]
    assert record["report"]["reverse_image_search"]["status"] == "complete"
    assert record["report"]["historical_incidents"]["results"][0]["title"] == "Source"
    assert record["live_places"]["results"][0]["name"] == "Example Hospital"
    saved_report = ReportStore(settings.database_path).get(record["id"])["report"]
    assert saved_report["medical_facilities"]["results"] == []
    assert "Example Hospital" not in record["pdf"].decode("latin-1")


def test_product_ocr_and_damage_tags_drive_search_with_cited_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "toxishield.pipeline.analyze_images_with_gemini",
        lambda *args: {
            "status": "complete",
            "observations": [{
                "image_role": "Product / label",
                "detected_role": "product_label",
                "image_type": "product label",
                "visible_details": [
                    "White plastic jug with a blue cap and handle",
                    "Blue and red branding elements",
                    "Red and blue shield logo with white text",
                ],
                "legible_text": [
                    "KILLS 99.9% of VIRUSES & BACTERIA",
                    "CLOROX",
                    "DISINFECTING BLEACH",
                    "121 FL OZ",
                ],
            }],
            "uncertainties": [],
        },
    )
    monkeypatch.setattr(
        "toxishield.pipeline.search_google_vision_web",
        lambda *args: {
            "status": "complete",
            "results": [
                {
                    "role": "Product / label",
                    "status": "complete",
                    "ocr_text": (
                        "KILLS 99.9% of VIRUSES & BACTERIA CLOROX "
                        "DISINFECTING BLEACH 121 FL OZ"
                    ),
                    "ocr_status": "complete",
                    "logo_candidates": ["Clorox"],
                    "best_guess_labels": ["Clorox disinfecting bleach"],
                    "entities": [],
                },
                {
                    "role": "Affected material / surface",
                    "status": "complete",
                    "best_guess_labels": ["skin redness"],
                    "entities": [{"description": "skin irritation"}],
                },
            ],
        },
    )
    monkeypatch.setattr(
        "toxishield.pipeline.lookup_pubchem",
        lambda name, timeout: {"status": "complete", "query": name, "name": name},
    )
    product_searches = []

    def search_product(brand_candidates, product_candidates, label_text, settings):
        product_searches.append((brand_candidates, product_candidates, label_text))
        return {
            "status": "complete",
            "query": '"Clorox Disinfecting Bleach" ingredients',
            "results": [{
                "title": "Product safety information",
                "url": "https://example.org/product-sds",
                "excerpt": "Active ingredient: Sodium hypochlorite 7.5%.",
            }],
            "ingredient_candidates": [{
                "name": "Sodium hypochlorite",
                "source_title": "Product safety information",
                "source_url": "https://example.org/product-sds",
                "evidence_excerpt": "Active ingredient: Sodium hypochlorite 7.5%.",
            }],
        }

    monkeypatch.setattr("toxishield.pipeline.search_product_ingredients", search_product)
    searches = []

    def search_effect(chemical, settings, **context):
        searches.append((chemical, context))
        return {
            "status": "complete",
            "images": [{"url": "https://images.example/effect.jpg", "description": "Effect"}],
            "sources": [{"title": "Effect source", "url": "https://example.org/effects"}],
        }

    monkeypatch.setattr("toxishield.pipeline.search_chemical_effect_images", search_effect)
    monkeypatch.setattr(
        "toxishield.pipeline.search_tavily",
        lambda query, settings: {"status": "complete", "results": []},
    )
    monkeypatch.setattr(
        "toxishield.pipeline.search_nearby_facilities",
        lambda location, settings: {"status": "location_required", "results": []},
    )
    settings = Settings(
        app_password="",
        gemini_api_key="test",
        gemini_model="test-model",
        tavily_api_key="test",
        google_maps_api_key="",
        database_path=str(tmp_path / "reports.sqlite3"),
        max_upload_mb=1,
        request_timeout_seconds=1,
    )
    record = run_investigation(
        {
            "exposure_route": "Skin",
            "exposure_duration": "Under 5 minutes",
            "symptoms": "Skin irritation",
            "location": "",
            "external_consent": True,
        },
        [
            ("Product / label", "product.png", png_bytes()),
            ("Affected material / surface", "damage.png", png_bytes()),
        ],
        settings,
        ReportStore(settings.database_path),
    )
    report = record["report"]
    assert [item["query"] for item in report["suspected_chemicals"]] == [
        "Sodium hypochlorite",
    ]
    assert report["label_text_reading"]["brand_candidates"] == ["Clorox"]
    assert report["label_text_reading"]["product_name_candidates"] == []
    assert report["reverse_image_search"]["results"][0]["logo_candidates"] == ["Clorox"]
    assert product_searches and product_searches[0][0] == ["Clorox"]
    assert "CLOROX" in product_searches[0][2]
    assert report["label_text_reading"]["product_information_search"]["ingredient_candidates"][0][
        "name"
    ] == "Sodium hypochlorite"
    assert len(searches) == 1
    assert searches[0][1] == {
        "exposure_route": "Skin",
        "symptoms": "Skin irritation",
        "effect_tags": ["skin redness", "skin irritation"],
    }
    assert any(source["url"] == "https://example.org/effects" for source in report["sources"])
    assert any(source["url"] == "https://example.org/product-sds" for source in report["sources"])


def test_location_coordinates_stay_ephemeral_and_notes_affect_triage(tmp_path, monkeypatch):
    settings = Settings(
        app_password="",
        gemini_api_key="",
        gemini_model="",
        tavily_api_key="",
        google_maps_api_key="",
        database_path=str(tmp_path / "reports.sqlite3"),
        max_upload_mb=1,
        request_timeout_seconds=1,
    )
    store = ReportStore(settings.database_path)

    record = run_investigation(
        {
            "exposure_route": "Skin",
            "exposure_duration": "Under 5 minutes",
            "symptoms": "",
            "additional_information": "The person reports trouble breathing.",
            "location": "Current device location",
            "location_coordinates": (40.7, -74.0),
            "external_consent": False,
        },
        [("Product / label", "product.png", png_bytes())],
        settings,
        store,
    )

    saved = store.get(record["id"])["report"]
    assert saved["triage"]["level"] == "Emergency"
    assert saved["reported_context"]["additional_information"] == "The person reports trouble breathing."
    assert "location_coordinates" not in saved["reported_context"]
    assert "40.7" not in str(saved["reported_context"])


def test_misfiled_damage_image_is_flagged_and_not_used_as_chemical_label(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "toxishield.pipeline.analyze_images_with_gemini",
        lambda images, settings: {
            "status": "complete",
            "observations": [{
                "image_role": "Product / label",
                "detected_role": "affected_area",
                "image_type": "affected material",
                "visible_details": "Visible redness.",
                "legible_text": "Ingredients: invented chemical.",
            }],
            "uncertainties": [],
        },
    )
    monkeypatch.setattr(
        "toxishield.pipeline.search_google_vision_web",
        lambda images, settings: {"status": "complete", "results": []},
    )
    monkeypatch.setattr(
        "toxishield.pipeline.search_tavily",
        lambda query, settings: {"status": "complete", "results": []},
    )
    monkeypatch.setattr(
        "toxishield.pipeline.search_nearby_facilities",
        lambda location, settings: {"status": "location_required", "results": []},
    )
    settings = Settings(
        app_password="",
        gemini_api_key="test",
        gemini_model="test-model",
        tavily_api_key="test",
        google_maps_api_key="",
        database_path=str(tmp_path / "reports.sqlite3"),
        max_upload_mb=1,
        request_timeout_seconds=1,
    )

    record = run_investigation(
        {
            "exposure_route": "Skin",
            "exposure_duration": "Not provided",
            "symptoms": "",
            "location": "",
            "external_consent": True,
        },
        [("Product / label", "wrong-field.png", png_bytes())],
        settings,
        ReportStore(settings.database_path),
    )

    observation = record["report"]["image_analysis"]["observations"][0]
    assert observation["role_mismatch"]
    assert "uploaded as product or label" in observation["role_warning"]
    assert record["report"]["suspected_chemicals"] == []
