import hashlib
import re
from typing import Any

from .config import Settings
from .chemistry import (
    clean_candidate_name,
    clean_chemical_list,
    concise_text,
    formula_matches_composition,
    is_placeholder_profile_value,
    is_valid_chemical_formula,
    normalize_chemical_name,
    profile_field_limit,
)
from .providers import (
    analyze_images_with_gemini,
    fetch_structure_image,
    llm_clean_candidate_names,
    llm_enrich_chemical,
    llm_verify_report,
    lookup_pubchem,
    search_chemical_effect_images,
    search_google_vision_web,
    search_nearby_facilities,
    search_product_ingredients,
    search_tavily,
    validate_image,
)
from .safety import assess_severity, report_sections
from .storage import ReportStore


def run_investigation(
    inputs: dict[str, Any],
    uploads: list[tuple[str, str, bytes]],
    settings: Settings,
    store: ReportStore,
    progress: callable | None = None,
) -> dict[str, Any]:
    if not uploads:
        raise ValueError("Upload at least one product or affected-area image.")

    def _emit(key: str, status: str, message: str = "") -> None:
        if progress:
            progress(key, status, message)

    _emit("validate", "running", "Validating uploads and computing evidence hashes…")
    evidence_items: list[dict[str, Any]] = []
    for role, filename, data in uploads:
        image_info = validate_image(data, filename, settings.max_upload_mb)
        evidence_items.append({
            **image_info,
            "role": role,
            "sha256": hashlib.sha256(data).hexdigest(),
            "data": data,
        })
    _emit("validate", "done", f"{len(evidence_items)} upload(s) validated and hashed.")

    if inputs.get("external_consent"):
        _emit("vision", "running", "Analyzing images with Gemini and Google Cloud Vision…")
        submitted_images = [
            (item["role"], item["data"])
            for item in evidence_items
        ]
        vision = analyze_images_with_gemini(submitted_images, settings)
        vision = _review_image_roles(vision)
        reverse_image_search = search_google_vision_web(submitted_images, settings)
    else:
        _emit("vision", "done", "External image analysis skipped (consent not given).")
        vision = {
            "status": "consent_required",
            "observations": [],
            "uncertainties": [],
            "message": "External image analysis was skipped because consent was not provided.",
        }
        reverse_image_search = {
            "status": "consent_required",
            "results": [],
            "message": "Reverse image search was skipped because consent was not provided.",
        }
    _emit("vision", "done", "Image analysis complete.")

    extracted_text = _label_text(vision, reverse_image_search)
    ingredients_text = _observation_values(vision, "ingredients_text")
    brand_candidates = _unique_values(
        _observation_values(vision, "brand"),
        _logo_candidates(reverse_image_search),
        _ocr_brand_candidates(extracted_text),
    )
    product_name_candidates = _observation_values(vision, "product_name")
    candidate_text = extracted_text
    if ingredients_text:
        candidate_text = f"{candidate_text}\nIngredients: {', '.join(ingredients_text)}"
    if inputs.get("external_consent") and extracted_text:
        _emit("label", "running", "Reading label text and researching product ingredients…")
        product_information_search = search_product_ingredients(
            brand_candidates,
            product_name_candidates,
            extracted_text,
            settings,
        )
    elif not inputs.get("external_consent"):
        product_information_search = {
            "status": "consent_required",
            "query": "",
            "results": [],
            "ingredient_candidates": [],
        }
    else:
        product_information_search = {
            "status": "skipped",
            "query": "",
            "results": [],
            "ingredient_candidates": [],
            "message": "No readable product text was available for product research.",
        }
    _emit("label", "done", "Label text and ingredient candidates extracted.")
    label_reading = {
        "status": (
            "complete" if extracted_text
            else "no_text_detected" if vision.get("status") == "complete"
            else vision.get("status", "unavailable")
        ),
        "text": extracted_text,
        "brand_candidates": brand_candidates,
        "product_name_candidates": product_name_candidates,
        "ingredients_text": ", ".join(ingredients_text),
        "product_information_search": product_information_search,
        "method": "Google Cloud Vision OCR and Gemini image reading, when configured",
        "message": "Brand and ingredient readings are candidates; verify them against the original product label.",
    }

    label_candidates = clean_chemical_list(_ingredient_candidates(candidate_text), 5)
    source_candidates = product_information_search.get("ingredient_candidates", [])
    candidate_names = clean_chemical_list(_unique_values(
        label_candidates,
        [candidate.get("name", "") for candidate in source_candidates if isinstance(candidate, dict)],
    ), 5)
    llm_context = " ".join(
        part for part in (
            ", ".join(brand_candidates[:3]),
            ", ".join(product_name_candidates[:3]),
            concise_text(candidate_text, 140),
            *(concise_text(result.get("excerpt", ""), 100)
              for result in product_information_search.get("results", [])[:2]
              if isinstance(result, dict)),
        ) if part
    )
    llm_available = (
        len(settings.groq_api_key.strip()) >= 8
        or len(settings.gemini_api_key.strip()) >= 8
    )
    if llm_available and (candidate_names or llm_context.strip()):
        llm_candidates = llm_clean_candidate_names(candidate_names, llm_context, settings)
        if llm_candidates:
            candidate_names = clean_chemical_list(llm_candidates, 5)
    candidate_sources = {
        candidate.casefold(): {
            "evidence_source": "Ingredient name read from the uploaded product label; verify against the original.",
            "source_url": "",
            "source_excerpt": "",
        }
        for candidate in label_candidates
    }
    for candidate in source_candidates:
        if not isinstance(candidate, dict) or not candidate.get("name"):
            continue
        cleaned_source_name = clean_candidate_name(candidate.get("name"))
        if not cleaned_source_name:
            continue
        candidate_sources.setdefault(cleaned_source_name.casefold(), {
            "evidence_source": (
                f"Ingredient stated in a product web-search result: "
                f"{concise_text(candidate.get('source_title'), 80) or 'Source'}; verify the exact formulation."
            ),
            "source_url": candidate.get("source_url", ""),
            "source_excerpt": concise_text(candidate.get("evidence_excerpt"), 300),
        })
    first_product_source = next(
        (
            result for result in product_information_search.get("results", [])
            if isinstance(result, dict) and result.get("url")
        ),
        {},
    )
    for candidate in candidate_names:
        candidate_sources.setdefault(candidate.casefold(), {
            "evidence_source": (
                "Chemical/ingredient candidate derived from the product label or cited product-search text; "
                "verify against the original formulation."
            ),
            "source_url": first_product_source.get("url", ""),
            "source_excerpt": concise_text(first_product_source.get("excerpt", ""), 300),
        })
    if not inputs.get("external_consent"):
        chemicals = [
            {"query": candidate, "status": "consent_required", "source": "PubChem"}
            for candidate in candidate_names[:3]
        ]
        other_chemicals = label_candidates[3:]
        incidents = {"status": "consent_required", "results": []}
        live_places = {"status": "consent_required", "results": []}
    else:
        _emit("chemicals", "running", "Looking up chemicals in PubChem and effect images…")
        effect_tags = _effect_search_tags(reverse_image_search)
        chemicals = [
            _resolve_chemical_candidate(
                candidate,
                candidate_sources.get(candidate.casefold(), {
                    "evidence_source": "Ingredient candidate; verify against the original product source.",
                    "source_url": "",
                    "source_excerpt": "",
                }),
                settings,
            )
            for candidate in candidate_names[:3]
        ]
        for chemical in chemicals:
            chemical["chemical_effect_images"] = search_chemical_effect_images(
                chemical.get("query", ""),
                settings,
                exposure_route=inputs.get("exposure_route", ""),
                symptoms=inputs.get("symptoms", ""),
                effect_tags=effect_tags,
            )
        other_chemicals = label_candidates[3:]
        _emit("chemicals", "done", f"{len(chemicals)} chemical candidate(s) resolved.")
        query_terms = [
            "documented chemical exposure case",
            inputs.get("exposure_route", ""),
            inputs.get("symptoms", "")[:180],
            ", ".join(candidate_names[:3]),
        ]
        _emit("incidents", "running", "Searching incident history and nearby medical facilities…")
        incidents = search_tavily(" ".join(term for term in query_terms if term).strip(), settings)
        location = inputs.get("location_coordinates") or inputs.get("location", "")
        live_places = search_nearby_facilities(location, settings)
        _emit("incidents", "done", "Incident history and facility lookup complete.")

    triage_text = "; ".join(
        value
        for value in (
            inputs.get("symptoms", ""),
            inputs.get("additional_information", ""),
        )
        if value
    )
    triage = assess_severity(triage_text, inputs.get("exposure_route", "Unknown"))
    saved_places = {
        "status": live_places.get("status", "not available"),
        "results": [],
        "message": (
            "Facility listings are shown only during this session and are not saved in reports. "
            "Refresh the search when retrieving a saved report."
        ),
    }
    evidence_metadata = [
        {key: item[key] for key in ("role", "filename", "mime_type", "size_bytes", "sha256")}
        for item in evidence_items
    ]
    _emit("save", "running", "Assessing severity and saving report to database…")
    report = report_sections(
        incident_id="pending",
        created_at="pending",
        inputs={
            key: value
            for key, value in inputs.items()
            if key not in {"external_consent", "location_coordinates"}
        },
        evidence=evidence_metadata,
        label_reading=label_reading,
        vision=vision,
        reverse_image_search=reverse_image_search,
        chemicals=chemicals,
        other_chemicals=other_chemicals,
        incidents=incidents,
        places=saved_places,
        triage=triage,
    )
    if inputs.get("external_consent"):
        report = _verify_report_with_llm(report, settings)
    _emit("save", "running", "Assessing severity and saving report to database…")
    record = store.save(report, evidence_items)
    record["live_places"] = live_places
    _emit("save", "done", "Report saved.")
    return record


def _merge_chemical_candidate(
    name: str,
    lookup: dict[str, Any],
    source: dict[str, Any],
) -> dict[str, Any]:
    merged = {"query": name, **lookup}
    if source.get("evidence_source"):
        merged["evidence_source"] = source["evidence_source"]
    if source.get("source_url"):
        merged["source_url"] = source["source_url"]
    if source.get("source_excerpt"):
        merged["source_excerpt"] = source["source_excerpt"]
    merged.setdefault("evidence_source", "Ingredient candidate; verify against the original product source.")
    merged.setdefault("source_url", "")
    merged.setdefault("source_excerpt", "")
    return merged


_MISSING_MARKERS = (
    "not provided", "not retrieved", "not classified", "not available",
    "not established", "not confirmed", "not found", "not_found",
    "not configured", "unknown", "none known", "none identified", "—", "-",
)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (list, tuple)):
        return not value
    text = str(value).strip().casefold()
    if not text or any(text.startswith(marker) for marker in _MISSING_MARKERS if marker):
        return True
    return is_placeholder_profile_value(text)


def _plausible_profile_value(field: str, text: str) -> bool:
    """Reject raw SDS/web-page prose or boilerplate returned for a profile field."""
    if not text or is_placeholder_profile_value(text):
        return False
    lowered = text.casefold()
    if re.search(r"(?i)\bsafety\s+data\s+sheet\b|\bsection\s+\d+\b|composition/information", text):
        return False
    if re.search(r"(?i)\bHNOC\b|hazard\(s\)\s+not\s+otherwise\s+classified", text):
        return False
    if lowered.startswith(("#", "http://", "https://")) or "<" in text:
        return False
    if field == "cas_number":
        return bool(re.fullmatch(r"\d{2,7}-\d{2}-\d", text))
    if field == "molecular_formula":
        return is_valid_chemical_formula(text)
    if field == "molecular_weight":
        return bool(re.search(r"\d", text))
    return len(text) <= profile_field_limit(field)


def _looks_verbose_chemical_text(value: Any) -> bool:
    if isinstance(value, (list, tuple)):
        return True
    text = str(value or "")
    return (
        len(text) > 220
        or "…" in text
        or "Precautionary Statement" in text
        or "Hazard(s) not otherwise" in text
        or "SAFETY DATA SHEET" in text
        or "\n" in text
    )


def _apply_llm_profile(chemical: dict[str, Any], profile: dict[str, Any]) -> None:
    """Apply conservative LLM-filled values, preserving authoritative identity fields."""
    provider = profile.get("provider", "LLM")
    raw_name = profile.get("name") or profile.get("query")
    if raw_name:
        cleaned_name = clean_candidate_name(raw_name)
        if cleaned_name and (
            _is_missing(chemical.get("query"))
            or chemical.get("status") != "complete"
        ):
            chemical["query"] = cleaned_name
    replaceable_when_verbose = {
        "ghs_classification", "toxicology", "acute_chronic_effects",
    }
    for field in (
        "cas_number", "molecular_formula", "molecular_weight", "chemical_family",
        "ghs_classification", "toxicology", "mechanism", "exposure_routes",
        "target_organs", "acute_chronic_effects", "acute_effects_by_route",
        "chronic_effects", "key_toxicological_data", "carcinogenicity",
        "reproductive_toxicity", "exposure_limits", "incompatibilities",
    ):
        value = profile.get(field)
        if _is_missing(value):
            continue
        if isinstance(value, (list, tuple)):
            value = " | ".join(str(item).strip() for item in value if str(item).strip())
        elif isinstance(value, dict):
            value = " | ".join(f"{key}: {item}" for key, item in value.items() if str(item).strip())
        text = concise_text(value, profile_field_limit(field))
        if not _plausible_profile_value(field, text):
            continue
        existing = chemical.get(field)
        if field == "molecular_formula":
            if _is_missing(existing):
                chemical[field] = text
            elif formula_matches_composition(existing, text) and str(existing) != text:
                # Keep the LLM's conventional formatting when composition matches
                # (e.g. ClNaO -> NaClO for sodium hypochlorite).
                chemical[field] = text
            continue
        if _is_missing(existing) or (
            field in replaceable_when_verbose and _looks_verbose_chemical_text(existing)
        ):
            chemical[field] = text
    if not _is_missing(chemical.get("ghs_classification")) and _is_missing(chemical.get("ghs_status")):
        chemical["ghs_status"] = "GHS data available (verify source)"
    chemical["llm_enrichment_provider"] = provider
    if profile.get("model"):
        chemical["llm_enrichment_model"] = profile["model"]


def _resolve_chemical_candidate(
    candidate: str,
    source: dict[str, Any],
    settings: Settings,
) -> dict[str, Any]:
    original_candidate = str(candidate or "")
    candidate = clean_candidate_name(normalize_chemical_name(candidate)) or original_candidate.strip()
    lookup = lookup_pubchem(candidate, settings.request_timeout_seconds)
    chemical = _merge_chemical_candidate(candidate, lookup, source)
    if original_candidate.strip() and candidate.casefold() != original_candidate.strip().casefold():
        chemical["query_normalized_from"] = original_candidate.strip()

    missing_fields = (
        "cas_number", "molecular_formula", "molecular_weight", "chemical_family",
        "ghs_classification", "toxicology", "mechanism", "exposure_routes",
        "target_organs", "acute_chronic_effects", "acute_effects_by_route",
        "chronic_effects", "key_toxicological_data", "carcinogenicity",
        "reproductive_toxicity", "exposure_limits", "incompatibilities",
    )
    needs_enrichment = (
        chemical.get("status") != "complete"
        or any(_is_missing(chemical.get(field)) for field in missing_fields)
    )
    llm_available = len(settings.groq_api_key.strip()) >= 8 or (
        len(settings.gemini_api_key.strip()) >= 8
    )
    llm_failed = False
    if needs_enrichment and llm_available:
        known = {
            key: chemical.get(key)
            for key in (
                "cas_number", "molecular_formula", "molecular_weight",
                "chemical_family", "ghs_classification", "toxicology",
                "mechanism", "exposure_routes", "target_organs",
            )
            if not _is_missing(chemical.get(key))
        }
        profile = llm_enrich_chemical(candidate, known, settings)
        if profile.get("status") == "complete":
            new_name = clean_candidate_name(profile.get("name"))
            if (
                new_name
                and profile.get("provider")
                and chemical.get("status") != "complete"
                and new_name.casefold() != candidate.casefold()
            ):
                retry_lookup = lookup_pubchem(new_name, settings.request_timeout_seconds)
                if retry_lookup.get("status") == "complete":
                    chemical = _merge_chemical_candidate(new_name, retry_lookup, source)
                    chemical["query_normalized_from"] = candidate
                    candidate = new_name
            _apply_llm_profile(chemical, profile)
        else:
            llm_failed = True
            chemical["llm_enrichment_error"] = concise_text(profile.get("message"), 300)
    if any(_is_missing(chemical.get(field)) for field in missing_fields):
        chemical = _enrich_chemical_from_web(chemical, settings, allow_llm=not llm_failed)
    if chemical.get("query"):
        structure = fetch_structure_image(
            chemical.get("cid"),
            settings,
        )
        chemical["structure_image_url"] = structure.get("url", "")
        chemical["structure_image_base64"] = structure.get("png_base64", "")
        chemical["structure_image_source"] = structure.get("source", "")
    return chemical


def _verify_report_with_llm(report: dict[str, Any], settings: Settings) -> dict[str, Any]:
    """Run one compact LLM verification pass over candidate fields before saving."""
    llm_available = len(settings.groq_api_key.strip()) >= 8 or (
        len(settings.gemini_api_key.strip()) >= 8
    )
    if not llm_available:
        report["ai_verification"] = {
            "status": "not_configured",
            "provider": "none",
            "notes": ["Add GROQ_API_KEY (or GEMINI_API_KEY) to enable LLM report verification."],
        }
        return report
    chemicals = report.get("suspected_chemicals", [])
    if not chemicals:
        report["ai_verification"] = {
            "status": "not_applicable",
            "provider": "none",
            "notes": ["No chemical candidates were available to verify."],
        }
        return report
    compact_candidates = []
    for chemical in chemicals[:3]:
        compact_candidates.append({
            key: concise_text(chemical.get(key), 150)
            for key in (
                "query", "cas_number", "molecular_formula", "molecular_weight",
                "chemical_family", "ghs_classification", "toxicology",
                "exposure_routes", "target_organs", "mechanism",
                "acute_chronic_effects", "acute_effects_by_route",
                "chronic_effects", "key_toxicological_data", "carcinogenicity",
                "reproductive_toxicity", "exposure_limits", "incompatibilities",
            )
            if chemical.get(key)
        })
    context = report.get("reported_context", {})
    compact_report = {
        "product": concise_text(
            ", ".join(report.get("label_text_reading", {}).get("product_name_candidates", []))
            or report.get("label_text_reading", {}).get("ingredients_text", ""),
            160,
        ),
        "route": concise_text(context.get("exposure_route"), 40),
        "symptoms": concise_text(context.get("symptoms"), 120),
        "candidates": compact_candidates,
    }
    verification = llm_verify_report(compact_report, settings)
    if verification.get("status") in {"verified", "needs_review"}:
        for chem, verified in zip(chemicals, verification.get("candidates", [])):
            if not isinstance(verified, dict):
                continue
            _apply_llm_profile(chem, {**verified, "provider": verification.get("provider", "LLM")})
        report["ai_verification"] = {
            "status": verification.get("status"),
            "provider": verification.get("provider", "LLM"),
            "model": verification.get("model", ""),
            "notes": verification.get("notes", []),
        }
    else:
        report["ai_verification"] = verification
    return report


def _enrich_chemical_from_web(
    chemical: dict[str, Any],
    settings: Settings,
    allow_llm: bool = True,
) -> dict[str, Any]:
    """Search the web for missing fields and let the LLM extract clean values.

    Raw search-result excerpts are never pasted into structured fields (they are
    often SDS prose or unrelated snippets). They are only supplied as short
    context for the LLM, and retained as cited reference links.
    """
    fields = (
        "cas_number",
        "molecular_formula",
        "molecular_weight",
        "chemical_family",
        "ghs_classification",
        "toxicology",
        "mechanism",
        "exposure_routes",
        "target_organs",
        "acute_chronic_effects",
        "acute_effects_by_route",
        "chronic_effects",
        "key_toxicological_data",
        "carcinogenicity",
        "reproductive_toxicity",
        "exposure_limits",
        "incompatibilities",
    )
    missing = [field for field in fields if _is_missing(chemical.get(field))]
    if not missing:
        return chemical
    if not settings.tavily_api_key:
        chemical["web_fallback_note"] = (
            "Primary chemical lookup was incomplete and TAVILY_API_KEY is not configured "
            "for the general web-search fallback."
        )
        return chemical
    name = str(chemical.get("query") or "").strip()
    if not name:
        return chemical
    query = (
        f"{name} CAS number molecular formula GHS classification toxicity "
        "exposure routes target organs mechanism of toxicity"
    )
    try:
        search_result = search_tavily(query, settings)
    except Exception as error:  # noqa: BLE001 - fallback must never break the report
        chemical["web_fallback_note"] = f"Web fallback failed: {str(error)[:160]}"
        return chemical
    sources = [
        item for item in search_result.get("results", [])[:7]
        if isinstance(item, dict)
    ]
    if not sources:
        chemical["web_fallback_note"] = "General web search returned no results for the missing fields."
        return chemical
    chemical["web_fallback_sources"] = sources[:7]
    chemical["web_fallback_used"] = True

    llm_available = allow_llm and (
        len(settings.groq_api_key.strip()) >= 8
        or len(settings.gemini_api_key.strip()) >= 8
    )
    if llm_available:
        context = " | ".join(
            concise_text(
                f"{item.get('title', '')} {item.get('excerpt', '')}",
                180,
            )
            for item in sources[:3]
        )[:500]
        known = {
            key: chemical.get(key)
            for key in (
                "cas_number", "molecular_formula", "molecular_weight",
                "chemical_family", "ghs_classification", "toxicology",
                "mechanism", "exposure_routes", "target_organs",
            )
            if not _is_missing(chemical.get(key))
        }
        profile = llm_enrich_chemical(name, known, settings, context=context)
        if profile.get("status") == "complete":
            _apply_llm_profile(chemical, profile)
        else:
            chemical["web_fallback_note"] = concise_text(
                profile.get("message") or "LLM extraction of web context failed.",
                280,
            )
    else:
        chemical["web_fallback_note"] = (
            "Web sources were collected for the missing fields, but no LLM was available to "
            "extract verified values; fields left as not established."
        )
    remaining = [field for field in fields if _is_missing(chemical.get(field))]
    if remaining and not chemical.get("web_fallback_note"):
        chemical["web_fallback_note"] = (
            "Some fields remain not established after web-assisted extraction; verify against "
            "the product label or a primary chemical database."
        )
    return chemical

def _label_text(
    vision: dict[str, Any],
    reverse_image_search: dict[str, Any] | None = None,
) -> str:
    observations = vision.get("observations", [])
    reverse_results = (reverse_image_search or {}).get("results", [])
    reverse_by_role = {
        result.get("role"): result
        for result in reverse_results
        if isinstance(result, dict) and isinstance(result.get("role"), str) and result.get("role")
    }
    text = []
    seen = set()
    observed_roles = set()
    for observation in observations:
        if not isinstance(observation, dict):
            continue
        role = str(observation.get("image_role") or "")
        observed_roles.add(role)
        detected_role = _image_role_category(
            observation.get("detected_role") or observation.get("image_type", "")
        )
        submitted_role = _image_role_category(role)
        if detected_role == "affected_area" or (
            detected_role is None and submitted_role == "affected_area"
        ):
            continue
        image_result = reverse_by_role.get(role, {})
        for value in (
            observation.get("legible_text"),
            observation.get("ingredients_text"),
            image_result.get("ocr_text"),
        ):
            _append_unique_text(text, seen, value)

    for role, image_result in reverse_by_role.items():
        if role not in observed_roles and _image_role_category(role) == "product_label":
            _append_unique_text(text, seen, image_result.get("ocr_text"))
    return "\n".join(text)


def _observation_values(vision: dict[str, Any], field: str) -> list[str]:
    values = []
    seen = set()
    for observation in vision.get("observations", []):
        if not isinstance(observation, dict):
            continue
        role = observation.get("image_role", "")
        detected_role = _image_role_category(
            observation.get("detected_role") or observation.get("image_type", "")
        )
        if detected_role == "affected_area" or (
            detected_role is None and _image_role_category(role) == "affected_area"
        ):
            continue
        _append_unique_text(values, seen, observation.get(field))
    return values


def _unique_values(*groups: list[str]) -> list[str]:
    values = []
    seen = set()
    for group in groups:
        _append_unique_text(values, seen, group)
    return values


def _logo_candidates(reverse_image_search: dict[str, Any]) -> list[str]:
    candidates = []
    seen = set()
    for result in reverse_image_search.get("results", []):
        if (
            isinstance(result, dict)
            and _image_role_category(result.get("role", "")) == "product_label"
        ):
            _append_unique_text(candidates, seen, result.get("logo_candidates", []))
    return candidates


def _ocr_brand_candidates(text: str) -> list[str]:
    excluded_terms = {
        "bacteria", "bleach", "cleaner", "disinfecting", "fl", "gallon",
        "ingredients", "kills", "net", "oz", "viruses", "warning",
    }
    candidates = []
    seen = set()
    for line in text.splitlines():
        words = re.findall(r"\b[A-Z][A-Z'-]*\b", line)
        for index, word in enumerate(words):
            phrases = [word]
            if index + 1 < len(words):
                phrases.append(f"{word} {words[index + 1]}")
            for phrase in phrases:
                if any(term in excluded_terms for term in phrase.casefold().split()):
                    continue
                _append_unique_text(
                    candidates,
                    seen,
                    " ".join(part.capitalize() for part in phrase.split()),
                )
    return candidates


def _append_unique_text(target: list[str], seen: set[str], value: Any) -> None:
    parts = value if isinstance(value, list) else [value]
    for part in parts:
        if not isinstance(part, str):
            continue
        text = re.sub(r"\s+", " ", part).strip()
        normalized = text.casefold()
        if text and normalized not in seen:
            seen.add(normalized)
            target.append(text)


def _effect_search_tags(reverse_image_search: dict[str, Any]) -> list[str]:
    tags = []
    seen = set()
    for result in reverse_image_search.get("results", []):
        if (
            not isinstance(result, dict)
            or _image_role_category(result.get("role", "")) != "affected_area"
        ):
            continue
        for value in result.get("best_guess_labels", []):
            _append_unique_text(tags, seen, value)
        for entity in result.get("entities", []):
            if isinstance(entity, dict):
                _append_unique_text(tags, seen, entity.get("description"))
    return tags[:5]


def _review_image_roles(vision: dict[str, Any]) -> dict[str, Any]:
    observations = vision.get("observations", [])
    if not isinstance(observations, list):
        return vision
    for observation in observations:
        if not isinstance(observation, dict):
            continue
        submitted_role = _image_role_category(observation.get("image_role", ""))
        detected_role = _image_role_category(
            observation.get("detected_role") or observation.get("image_type", "")
        )
        observation["role_mismatch"] = bool(
            submitted_role and detected_role and submitted_role != detected_role
        )
        if observation["role_mismatch"]:
            expected = "product or label" if submitted_role == "product_label" else "affected material"
            observed = "product or label" if detected_role == "product_label" else "affected material"
            observation["role_warning"] = (
                f"This image looks like {observed}, but it was uploaded as {expected}."
            )
        elif detected_role:
            observation["role_warning"] = ""
        else:
            observation["role_warning"] = (
                "Image type could not be confirmed; check that it was uploaded in the right field."
            )
    return vision


def _image_role_category(value: Any) -> str | None:
    normalized = str(value).casefold().replace("-", "_")
    if any(term in normalized for term in ("product", "label", "packaging", "container")):
        return "product_label"
    if any(term in normalized for term in ("affected", "surface", "skin", "injury", "damage")):
        return "affected_area"
    return None


def _ingredient_candidates(text: str) -> list[str]:
    candidates: list[str] = []
    seen: set[str] = set()
    for match in re.finditer(
        r"\b(?:active\s+ingredients?|ingredients?|contains)\s*[:\-]\s*([^\n]{2,180})",
        text,
        flags=re.IGNORECASE,
    ):
        active_part = re.split(
            r"\b(?:other|inactive|inert)\s+ingredients?\b",
            match.group(1),
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0]
        for value in re.split(r"[,;|\n]", active_part):
            candidate = clean_candidate_name(value)
            if candidate and candidate.casefold() not in seen:
                seen.add(candidate.casefold())
                candidates.append(candidate)
    # Also catch label/SDS lines without a leading "Ingredients:" heading, such as
    # "Sodium Hypochlorite ...... 7.5%".
    for match in re.finditer(
        r"(?:^|[\n;,])\s*([A-Za-z][A-Za-z0-9 \-]{1,60}?)\s*(?:[.\u2026]{2,})\s*\d+(?:\.\d+)?\s*%",
        text,
    ):
        candidate = clean_candidate_name(match.group(1))
        if candidate and candidate.casefold() not in seen:
            seen.add(candidate.casefold())
            candidates.append(candidate)
    return candidates[:5]
