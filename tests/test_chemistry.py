from toxishield.chemistry import (
    clean_candidate_name,
    clean_chemical_list,
    formula_matches_composition,
    is_placeholder_profile_value,
    is_valid_chemical_formula,
)
from toxishield.config import Settings
from toxishield.providers import (
    _extract_search_ingredients,
    call_llm_json,
    llm_clean_candidate_names,
    llm_enrich_chemical,
    lookup_pubchem,
)
from toxishield.pipeline import (
    _enrich_chemical_from_web,
    _resolve_chemical_candidate,
    _verify_report_with_llm,
)


def _settings(**overrides):
    values = dict(
        app_password="",
        gemini_api_key="",
        gemini_model="",
        tavily_api_key="",
        google_maps_api_key="",
        database_path=":memory:",
        max_upload_mb=1,
        request_timeout_seconds=2,
    )
    values.update(overrides)
    return Settings(**values)


def test_candidate_names_reject_page_headings_and_clipped_fragments():
    assert clean_candidate_name("What's in Them") == ""
    assert clean_candidate_name("What Each One Does") == ""
    assert clean_candidate_name('quat") at around') == ""
    assert clean_candidate_name("Sodium hypochlorite") == "Sodium hypochlorite"
    assert clean_chemical_list(["Ethanol", "ethanol", "water"]) == ["Ethanol", "water"]


def test_search_ingredient_extraction_ignores_headings():
    sources = [{
        "title": "What's in Them",
        "url": "https://example.org/a",
        "excerpt": 'Ingredients: What Each One Does, quat") at around, Sodium hypochlorite 7.5%, water.',
    }]
    names = [item["name"] for item in _extract_search_ingredients(sources)]
    assert names == ["Sodium hypochlorite"]


def test_groq_enrichment_uses_short_json_call_and_filters_invalid_cas(monkeypatch):
    captured = {}

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            import json
            return {
                "choices": [{
                    "message": {
                        "content": json.dumps({
                            "name": "ethanol",
                            "cas_number": "64-17-5",
                            "molecular_formula": "C2H6O",
                            "toxicology": "CNS depressant",
                        })
                    }
                }]
            }

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured["json"] = kwargs["json"]
        return Response()

    monkeypatch.setattr("toxishield.providers.requests.post", fake_post)
    settings = _settings(groq_api_key="gsk_test_key_123456", groq_model="llama-3.1-8b-instant")
    result = llm_enrich_chemical("ethanol", {"cas_number": "Not provided"}, settings)

    assert result["status"] == "complete"
    assert result["provider"] == "Groq"
    assert result["cas_number"] == "64-17-5"
    assert result["molecular_formula"] == "C2H6O"
    assert captured["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert len(str(captured["json"])) < 2500


def test_llm_name_cleanup_can_extract_real_ingredient_from_context(monkeypatch):
    monkeypatch.setattr(
        "toxishield.providers.call_llm_json",
        lambda prompt, settings, max_tokens=650: {
            "status": "complete",
            "provider": "Groq",
            "data": {"candidates": ["Sodium hypochlorite", "What's in Them"]},
        },
    )
    result = llm_clean_candidate_names([], "Active ingredient: sodium hypochlorite", _settings(groq_api_key="x" * 20))
    assert result == ["Sodium hypochlorite"]


def test_report_verification_fills_missing_fields_only(monkeypatch):
    monkeypatch.setattr(
        "toxishield.pipeline.llm_verify_report",
        lambda compact_report, settings: {
            "status": "needs_review",
            "provider": "Groq",
            "model": "llama-3.1-8b-instant",
            "notes": ["Checked formula."],
            "candidates": [{
                "query": "ethanol",
                "cas_number": "64-17-5",
                "molecular_formula": "C2H6O",
                "toxicology": "Should not overwrite existing PubChem text.",
            }],
        },
    )
    report = {
        "reported_context": {"exposure_route": "Skin", "symptoms": "Rash"},
        "label_text_reading": {"ingredients_text": "ethanol"},
        "suspected_chemicals": [{
            "query": "ethanol",
            "status": "complete",
            "cas_number": "Not provided",
            "molecular_formula": "C2H6O",
            "toxicology": "PubChem toxicity summary.",
        }],
    }
    settings = _settings(groq_api_key="gsk_test_key_123456")
    verified = _verify_report_with_llm(report, settings)
    chemical = verified["suspected_chemicals"][0]
    assert verified["ai_verification"]["status"] == "needs_review"
    assert chemical["cas_number"] == "64-17-5"
    assert chemical["toxicology"] == "PubChem toxicity summary."


def test_candidate_normalization_and_formula_validation_reject_garbage():
    assert clean_candidate_name("Sodium Hypochlorite 7.5%") == "Sodium Hypochlorite"
    assert clean_candidate_name("Sodium Hypochlorite ...... 7.5%") == "Sodium Hypochlorite"
    assert clean_candidate_name("small amounts of sodium carbonate") == "sodium carbonate"
    assert clean_candidate_name("which bleaches") == ""
    assert is_valid_chemical_formula("NaClO") is True
    assert is_valid_chemical_formula("ClNaO") is True
    assert is_valid_chemical_formula("CH3CH2OH") is True
    assert is_valid_chemical_formula("FE39") is False
    assert is_valid_chemical_formula("Fe39") is False
    assert formula_matches_composition("ClNaO", "NaClO") is True
    assert is_placeholder_profile_value(
        "Hazard(s) not otherwise classified (HNOC) \u2013 None known."
    ) is True
    assert is_placeholder_profile_value("None") is True
    assert is_placeholder_profile_value("Not classified") is False


def test_pubchem_query_uses_normalized_chemical_name(monkeypatch):
    requested = []

    class Response:
        status_code = 404

        def raise_for_status(self):
            return None

        def json(self):
            return {}

    def mock_get(url, timeout):
        requested.append(url)
        return Response()

    monkeypatch.setattr("toxishield.providers.requests.get", mock_get)
    result = lookup_pubchem("Sodium Hypochlorite 7.5%", timeout=1)

    assert result["status"] == "not_found"
    assert "/Sodium%20Hypochlorite/cids/JSON" in requested[0]
    assert "7.5" not in requested[0]


def test_llm_enrichment_covers_detailed_toxicology_and_drops_placeholders(monkeypatch):
    class Response:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            import json
            return {
                "choices": [{
                    "message": {
                        "content": json.dumps({
                            "name": "Sodium hypochlorite",
                            "cas_number": "7681-52-9",
                            "molecular_formula": "NaClO",
                            "acute_effects_by_route": (
                                "Inhalation: respiratory irritation | "
                                "Ingestion: corrosive burns | "
                                "Skin: chemical burns | Eyes: corneal damage"
                            ),
                            "chronic_effects": "Chronic dermatitis | airway irritation",
                            "key_toxicological_data": "Oral LD50: >5 g/kg",
                            "carcinogenicity": "Hazard(s) not otherwise classified (HNOC) - None known.",
                            "reproductive_toxicity": "None",
                            "exposure_limits": "OSHA PEL: 5 ppm TWA",
                        })
                    }
                }]
            }

    monkeypatch.setattr(
        "toxishield.providers.requests.post",
        lambda url, **kwargs: Response(),
    )
    result = llm_enrich_chemical(
        "Sodium hypochlorite",
        {"cas_number": "7681-52-9"},
        _settings(groq_api_key="gsk_test_key_123456"),
    )

    assert result["status"] == "complete"
    assert result["molecular_formula"] == "NaClO"
    assert "Inhalation:" in result["acute_effects_by_route"]
    assert result["exposure_limits"] == "OSHA PEL: 5 ppm TWA"
    assert "carcinogenicity" not in result
    assert "reproductive_toxicity" not in result


def test_resolution_normalizes_candidate_before_pubchem_lookup(monkeypatch):
    captured = {}

    def fake_lookup(name, timeout):
        captured["name"] = name
        return {"status": "not_found", "query": name, "source": "PubChem"}

    monkeypatch.setattr("toxishield.pipeline.lookup_pubchem", fake_lookup)
    result = _resolve_chemical_candidate(
        "Sodium Hypochlorite 7.5%",
        {"evidence_source": "Label"},
        _settings(),
    )

    assert captured["name"] == "Sodium Hypochlorite"
    assert result["query"] == "Sodium Hypochlorite"
    assert result["query_normalized_from"] == "Sodium Hypochlorite 7.5%"


def test_web_fallback_never_pastes_raw_excerpts_into_structured_fields(monkeypatch):
    monkeypatch.setattr(
        "toxishield.pipeline.search_tavily",
        lambda query, settings: {
            "status": "complete",
            "results": [{
                "title": "Random page",
                "url": "https://example.org/random",
                "excerpt": "FE39 Hazard(s) not otherwise classified (HNOC) - None known.",
            }],
        },
    )
    chemical = {
        "query": "Sodium hypochlorite",
        "status": "complete",
        "molecular_formula": "Not retrieved",
        "toxicology": "Not retrieved",
    }
    result = _enrich_chemical_from_web(
        chemical,
        _settings(tavily_api_key="test-key"),
        allow_llm=False,
    )

    assert result["molecular_formula"] == "Not retrieved"
    assert result["toxicology"] == "Not retrieved"
    assert result["web_fallback_used"] is True
    assert result["web_fallback_sources"][0]["url"] == "https://example.org/random"
    assert "no LLM was available" in result["web_fallback_note"]
