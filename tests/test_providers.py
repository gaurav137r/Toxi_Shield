from io import BytesIO

from PIL import Image
import requests
import pytest

from toxishield.pipeline import _ingredient_candidates
from toxishield.config import Settings
from toxishield.providers import (
    _pugview_entries,
    _safe_http_url,
    fetch_structure_image,
    lookup_pubchem,
    search_chemical_effect_images,
    search_google_places,
    search_nearby_facilities,
    search_osm_hospitals,
    search_google_vision_web,
    search_product_ingredients,
    search_tavily,
    validate_image,
)


def png_bytes() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (3, 3), color="white").save(buffer, format="PNG")
    return buffer.getvalue()


def test_image_validation_checks_content_not_filename():
    details = validate_image(png_bytes(), "label.png", 1)
    assert details["format"] == "PNG"
    assert details["mime_type"] == "image/png"
    with pytest.raises(ValueError, match="not a valid image"):
        validate_image(b"not an image", "label.png", 1)


def test_image_validation_enforces_size_limit():
    with pytest.raises(ValueError, match="upload limit"):
        validate_image(png_bytes(), "label.png", 0)


def test_unavailable_pubchem_structure_has_no_generated_placeholder(monkeypatch):
    settings = Settings(
        app_password="",
        gemini_api_key="",
        gemini_model="",
        tavily_api_key="",
        google_maps_api_key="",
        database_path=":memory:",
        max_upload_mb=1,
        request_timeout_seconds=1,
    )

    class InvalidImageResponse:
        headers = {"Content-Type": "image/png"}
        content = b"\x89PNG invalid image"

        def raise_for_status(self):
            return None

    monkeypatch.setattr(
        "toxishield.providers.requests.get",
        lambda *args, **kwargs: InvalidImageResponse(),
    )

    result = fetch_structure_image(123, settings)

    assert result["status"] == "unavailable"
    assert result["png_base64"] == ""
    assert result["url"] == ""


def test_candidates_come_only_from_explicit_ingredient_label_text():
    text = "Bottle says: bleach. Ingredients: sodium hypochlorite, water."
    assert _ingredient_candidates(text) == ["sodium hypochlorite", "water"]
    assert _ingredient_candidates("A bottle of bleach is visible.") == []


def test_external_result_links_must_use_http_schemes():
    assert _safe_http_url("https://example.org/report") == "https://example.org/report"
    assert _safe_http_url("javascript:alert(1)") == ""


def test_pubchem_view_extracts_ghs_and_toxicity_text():
    sections = [{
        "TOCHeading": "Safety and Hazards",
        "Section": [{
            "TOCHeading": "GHS Classification",
            "Information": [{
                "Name": "GHS Hazard Statements",
                "Value": {
                    "StringWithMarkup": [{
                        "String": "H225: Highly flammable liquid and vapor",
                    }]
                },
            }],
        }],
    }]

    assert _pugview_entries(sections, "ghs classification") == [
        "GHS Hazard Statements: H225: Highly flammable liquid and vapor"
    ]


def test_pubchem_lookup_includes_properties_ghs_and_toxicity(monkeypatch):
    class Response:
        status_code = 200

        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self.payload

    def mock_get(url, timeout, params=None):
        if "/cids/" in url:
            return Response({"IdentifierList": {"CID": [702]}})
        if "/property/" in url:
            return Response({
                "PropertyTable": {
                    "Properties": [{
                        "IUPACName": "ethanol",
                        "MolecularFormula": "C2H6O",
                        "MolecularWeight": "46.07",
                        "InChIKey": "LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
                        "XLogP": -0.1,
                        "ExactMass": "46.041864810",
                    }]
                }
            })
        if "/synonyms/" in url:
            return Response({"InformationList": {"Information": [{"Synonym": ["64-17-5"]}]}})
        entry_name = "GHS Hazard Statements" if params["heading"] == "GHS Classification" else "Toxicity Summary"
        return Response({
            "Record": {
                "Section": [{
                    "TOCHeading": params["heading"],
                    "Information": [{
                        "Name": entry_name,
                        "Value": {"StringWithMarkup": [{"String": "Reference result"}]},
                    }],
                }]
            }
        })

    monkeypatch.setattr("toxishield.providers.requests.get", mock_get)
    result = lookup_pubchem("ethanol", timeout=1)

    assert result["status"] == "complete"
    assert result["cas_number"] == "64-17-5"
    assert result["inchi_key"] == "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"
    assert "Computed XLogP: -0.1" in result["physical_properties"]
    assert result["ghs_classification"] == ["GHS Hazard Statements: Reference result"]
    assert result["toxicology"] == "Toxicity Summary: Reference result"


def test_google_vision_web_search_normalizes_similar_images_and_source_pages(monkeypatch):
    settings = Settings(
        app_password="",
        gemini_api_key="",
        gemini_model="",
        tavily_api_key="",
        google_maps_api_key="",
        database_path=":memory:",
        max_upload_mb=10,
        request_timeout_seconds=1,
        google_cloud_vision_api_key="vision-test-key",
    )
    monkeypatch.setattr("toxishield.providers._gemini_image_bytes", lambda image: image)

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "responses": [{
                    "webDetection": {
                        "visuallySimilarImages": [
                            {"url": "https://images.example/similar.jpg"},
                            {"url": "javascript:alert(1)"},
                        ],
                        "pagesWithMatchingImages": [{
                            "url": "https://example.org/page",
                            "pageTitle": "Matching page",
                        }],
                        "webEntities": [{"description": "chemical container", "score": 0.6}],
                        "bestGuessLabels": [{"label": "product bottle"}],
                    },
                    "fullTextAnnotation": {"text": "Ingredients: ethanol"},
                    "logoAnnotations": [{"description": "Clorox"}],
                }]
            }

    sent = {}

    def mock_post(url, params, json, timeout):
        sent.update(json)
        assert url == "https://vision.googleapis.com/v1/images:annotate"
        assert params == {"key": "vision-test-key"}
        return Response()

    monkeypatch.setattr("toxishield.providers.requests.post", mock_post)
    result = search_google_vision_web([("Product / label", png_bytes())], settings)

    assert result["status"] == "complete"
    assert result["results"][0]["images"] == [{
        "url": "https://images.example/similar.jpg",
        "match_type": "visuallySimilarImages",
    }]
    assert result["results"][0]["pages"][0]["title"] == "Matching page"
    assert result["results"][0]["ocr_text"] == "Ingredients: ethanol"
    assert result["results"][0]["ocr_status"] == "complete"
    assert result["results"][0]["image_match_status"] == "matches_found"
    assert result["results"][0]["logo_candidates"] == ["Clorox"]
    assert sent["requests"][0]["features"] == [
        {"type": "WEB_DETECTION", "maxResults": 4},
        {"type": "DOCUMENT_TEXT_DETECTION"},
        {"type": "LOGO_DETECTION"},
    ]


def test_google_vision_errors_do_not_expose_api_key(monkeypatch):
    settings = Settings(
        app_password="",
        gemini_api_key="",
        gemini_model="",
        tavily_api_key="",
        google_maps_api_key="",
        database_path=":memory:",
        max_upload_mb=10,
        request_timeout_seconds=1,
        google_cloud_vision_api_key="vision-test-key",
    )
    monkeypatch.setattr("toxishield.providers._gemini_image_bytes", lambda image: image)

    class Response:
        def raise_for_status(self):
            raise requests.HTTPError(
                "request failed: https://vision.googleapis.com/?key=vision-test-key"
            )

    monkeypatch.setattr("toxishield.providers.requests.post", lambda *args, **kwargs: Response())
    result = search_google_vision_web([("Affected material / surface", png_bytes())], settings)

    assert result["status"] == "error"
    assert "vision-test-key" not in result["message"]


def test_google_vision_surfaces_per_image_errors_and_no_matches(monkeypatch):
    settings = Settings(
        app_password="",
        gemini_api_key="",
        gemini_model="",
        tavily_api_key="",
        google_maps_api_key="",
        database_path=":memory:",
        max_upload_mb=10,
        request_timeout_seconds=1,
        google_cloud_vision_api_key="vision-test-key",
    )
    monkeypatch.setattr("toxishield.providers._gemini_image_bytes", lambda image: image)

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"responses": [
                {"error": {"message": "Vision API disabled"}},
                {"webDetection": {}},
            ]}

    monkeypatch.setattr("toxishield.providers.requests.post", lambda *args, **kwargs: Response())
    result = search_google_vision_web([
        ("Product / label", png_bytes()),
        ("Affected material / surface", png_bytes()),
    ], settings)

    assert result["status"] == "partial"
    assert result["results"][0]["status"] == "error"
    assert result["results"][1]["image_match_status"] == "no_matches"
    assert result["results"][1]["message"]


def test_tavily_image_search_requests_and_filters_external_images(monkeypatch):
    settings = Settings(
        app_password="",
        gemini_api_key="",
        gemini_model="",
        tavily_api_key="test-key",
        google_maps_api_key="",
        database_path=":memory:",
        max_upload_mb=10,
        request_timeout_seconds=1,
    )

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "results": [],
                "images": [
                    {
                        "url": "https://images.example/effect.jpg",
                        "description": "Example effect",
                        "source_url": "https://example.org/source",
                    },
                    {"url": "javascript:alert(1)", "description": "Invalid image"},
                ],
            }

    sent = {}

    def mock_post(url, json, timeout):
        sent.update(json)
        return Response()

    monkeypatch.setattr("toxishield.providers.requests.post", mock_post)
    result = search_tavily("chemical effect", settings, include_images=True)

    assert sent["include_images"] is True
    assert sent["include_image_descriptions"] is True
    assert result["images"] == [{
        "url": "https://images.example/effect.jpg",
        "description": "Example effect",
        "source_url": "https://example.org/source",
    }]


def test_product_search_parses_only_cited_ingredient_statements(monkeypatch):
    captured = {}

    def mock_search(query, settings, include_images=False):
        captured["query"] = query
        return {
            "status": "complete",
            "results": [{
                "title": "Product safety information",
                "url": "https://example.org/sds",
                "excerpt": "Active ingredient: Sodium hypochlorite 7.5%. Other ingredients: water.",
            }],
        }

    monkeypatch.setattr("toxishield.providers.search_tavily", mock_search)
    settings = Settings(
        app_password="",
        gemini_api_key="",
        gemini_model="",
        tavily_api_key="test-key",
        google_maps_api_key="",
        database_path=":memory:",
        max_upload_mb=10,
        request_timeout_seconds=1,
    )

    result = search_product_ingredients(
        ["Clorox"],
        ["Disinfecting Bleach"],
        "CLOROX DISINFECTING BLEACH",
        settings,
    )

    assert '"Clorox Disinfecting Bleach"' in captured["query"]
    assert result["ingredient_candidates"] == [{
        "name": "Sodium hypochlorite",
        "source_title": "Product safety information",
        "source_url": "https://example.org/sds",
        "evidence_excerpt": "Active ingredient: Sodium hypochlorite 7.5%. Other ingredients: water.",
    }]


def test_chemical_effect_search_is_limited_to_four_images(monkeypatch):
    settings = Settings(
        app_password="",
        gemini_api_key="",
        gemini_model="",
        tavily_api_key="configured",
        google_maps_api_key="",
        database_path=":memory:",
        max_upload_mb=10,
        request_timeout_seconds=1,
    )
    captured = {}
    monkeypatch.setattr(
        "toxishield.providers.search_tavily",
        lambda query, settings, include_images=False: (
            captured.update(query=query, include_images=include_images)
            or {
                "status": "complete",
                "images": [{"url": f"https://images.example/{index}.jpg"} for index in range(5)],
            }
        ),
    )

    result = search_chemical_effect_images(
        "ethanol",
        settings,
        exposure_route="Skin",
        symptoms="Skin irritation",
        effect_tags=["redness", "chemical burn"],
    )

    assert "ethanol" in captured["query"]
    assert "Skin" in captured["query"]
    assert "Skin irritation" in captured["query"]
    assert "redness" in captured["query"]
    assert "chemical burn" in captured["query"]
    assert captured["include_images"]
    assert len(result["images"]) == 4


def test_openstreetmap_hospital_search_returns_labeled_coordinates(monkeypatch):
    settings = Settings(
        app_password="",
        gemini_api_key="",
        gemini_model="",
        tavily_api_key="",
        google_maps_api_key="",
        database_path=":memory:",
        max_upload_mb=10,
        request_timeout_seconds=1,
    )
    monkeypatch.setattr(
        "toxishield.providers._nominatim_geocode",
        lambda *args: (_ for _ in ()).throw(AssertionError("Coordinates should not be geocoded.")),
    )

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "elements": [
                    {
                        "type": "node",
                        "lat": 40.71,
                        "lon": -74.01,
                        "tags": {"amenity": "hospital", "name": "Nearby Hospital"},
                    },
                    {
                        "type": "way",
                        "center": {"lat": 40.72, "lon": -74.02},
                        "tags": {"amenity": "hospital", "name": "Other Hospital"},
                    },
                ]
            }

    def mock_post(query, timeout, email):
        assert "(around:5000,40.7,-74.0)" in query
        return Response()

    monkeypatch.setattr("toxishield.providers._overpass_post", mock_post)
    result = search_osm_hospitals((40.7, -74.0), settings)

    assert result["status"] == "complete"
    assert result["source"] == "OpenStreetMap / Overpass"
    assert result["results"][0]["name"] == "Nearby Hospital"
    assert "not verified" in result["results"][0]["verification"]


def test_google_places_uses_geolocation_as_search_bias(monkeypatch):
    settings = Settings(
        app_password="",
        gemini_api_key="",
        gemini_model="",
        tavily_api_key="",
        google_maps_api_key="configured",
        database_path=":memory:",
        max_upload_mb=10,
        request_timeout_seconds=1,
    )

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"places": []}

    sent = {}

    def mock_post(url, headers, json, timeout):
        sent.update(json)
        return Response()

    monkeypatch.setattr("toxishield.providers.requests.post", mock_post)
    result = search_google_places((40.7, -74.0), settings)

    assert result["status"] == "complete"
    assert sent["locationBias"]["circle"] == {
        "center": {"latitude": 40.7, "longitude": -74.0},
        "radius": 5000,
    }


def test_nearby_facility_search_uses_osm_when_google_is_not_configured(monkeypatch):
    settings = Settings(
        app_password="",
        gemini_api_key="",
        gemini_model="",
        tavily_api_key="",
        google_maps_api_key="",
        database_path=":memory:",
        max_upload_mb=10,
        request_timeout_seconds=1,
    )
    searched_locations = []

    def mock_search(location, settings):
        searched_locations.append(location)
        return {"status": "complete", "results": [], "source": "OpenStreetMap / Overpass"}

    monkeypatch.setattr("toxishield.providers.search_osm_hospitals", mock_search)

    result = search_nearby_facilities((40.7, -74.0), settings)

    assert result["source"] == "OpenStreetMap / Overpass"
    assert result["status"] == "complete"
    assert searched_locations == [(40.7, -74.0)]


def test_nearby_facility_search_falls_back_when_google_has_no_results(monkeypatch):
    settings = Settings(
        app_password="",
        gemini_api_key="",
        gemini_model="",
        tavily_api_key="",
        google_maps_api_key="configured",
        database_path=":memory:",
        max_upload_mb=10,
        request_timeout_seconds=1,
    )
    monkeypatch.setattr(
        "toxishield.providers.search_google_places",
        lambda location, settings: {"status": "complete", "results": [], "source": "Google Places"},
    )
    monkeypatch.setattr(
        "toxishield.providers.search_osm_hospitals",
        lambda location, settings: {
            "status": "complete",
            "results": [{"name": "OSM Hospital"}],
            "source": "OpenStreetMap / Overpass",
        },
    )

    result = search_nearby_facilities("New York", settings)

    assert result["source"] == "OpenStreetMap / Overpass"
    assert result["results"][0]["name"] == "OSM Hospital"
    assert result["fallback_reason"] == "Google Places returned complete or no results."
