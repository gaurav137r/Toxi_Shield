from typing import Any


EMERGENCY_TERMS = (
    "difficulty breathing",
    "difficulty in breathing",
    "breathing difficulty",
    "trouble breathing",
    "shortness of breath",
    "can't breathe",
    "cannot breathe",
    "not breathing",
    "unconscious",
    "unconsciousness",
    "unresponsive",
    "seizure",
    "convulsion",
    "severe chest pain",
    "collapse",
)


def assess_severity(symptoms: str, exposure_route: str) -> dict[str, str]:
    normalized = symptoms.casefold()
    if any(term in normalized for term in EMERGENCY_TERMS):
        level = "Emergency"
        rationale = "A reported emergency warning symptom requires immediate professional help."
        action = "Call your local emergency number now. Do not wait for this application to finish."
    elif exposure_route in {"Ingestion", "Eyes", "Inhalation"}:
        level = "Urgent assessment"
        rationale = f"The reported {exposure_route.lower()} exposure warrants prompt professional advice."
        action = "Contact local emergency services or a poison information centre promptly."
    elif symptoms.strip():
        level = "Medical assessment"
        rationale = "Symptoms were reported; this tool cannot determine their cause or severity."
        action = "Contact a qualified medical professional or poison information centre for advice."
    else:
        level = "Insufficient information"
        rationale = "No symptoms were entered. Lack of symptoms does not establish that exposure is safe."
        action = "Seek poison-centre or medical advice if exposure may have occurred or symptoms develop."

    return {
        "level": level,
        "rationale": rationale,
        "action": action,
        "disclaimer": (
            "Decision-support only, not a diagnosis or medical clearance. Emergency symptoms "
            "always take precedence over AI output or a missing chemical identification."
        ),
    }


def interim_guidance() -> list[str]:
    return [
        "If exposure is ongoing, move away from the source if it is safe to do so and avoid contacting residue.",
        "Do not induce vomiting, mix products, or try to neutralize a chemical.",
        "Keep the original container or label available for responders; do not handle a leaking or hazardous container.",
        "Ask a poison information centre or clinician for chemical-specific decontamination instructions.",
        "If severe symptoms occur, contact local emergency services immediately.",
    ]


def report_sections(
    incident_id: str,
    created_at: str,
    inputs: dict[str, Any],
    evidence: list[dict[str, Any]],
    label_reading: dict[str, Any],
    vision: dict[str, Any],
    reverse_image_search: dict[str, Any],
    chemicals: list[dict[str, Any]],
    other_chemicals: list[str],
    incidents: dict[str, Any],
    places: dict[str, Any],
    triage: dict[str, str],
) -> dict[str, Any]:
    return {
        "incident": {"id": incident_id, "created_at": created_at},
        "reported_context": inputs,
        "evidence": evidence,
        "image_analysis": vision,
        "label_text_reading": label_reading,
        "reverse_image_search": reverse_image_search,
        "suspected_chemicals": chemicals,
        "other_label_chemicals": other_chemicals,
        "historical_incidents": incidents,
        "similarity": {
            "image_similarity": "Not computed: no validated image-reference corpus is configured.",
            "symptom_similarity": "Not computed: no validated incident corpus is configured.",
            "chemical_identity_confidence": "Not a probability; see evidence and PubChem lookup status.",
            "overall_evidence_support": "Not computed as a causal probability.",
        },
        "triage": triage,
        "first_aid": interim_guidance(),
        "poison_information": {
            "status": "Not configured",
            "message": (
                "Contact your local poison information centre or emergency service. "
                "Verify current contact details through an official health authority."
            ),
        },
        "medical_facilities": places,
        "recommended_professional_assessment": [
            "A clinician or poison information specialist should assess the exposure using the product label, route, timing, and symptoms.",
            "Any laboratory investigations must be selected by a qualified clinician; this application does not prescribe tests.",
        ],
        "evidence_limitations": [
            "Image analysis and OCR can be incomplete or incorrect; obscured or illegible label text is not evidence of an ingredient.",
            "Chemical properties come from PubChem and short, verifiable LLM extraction of cited sources; missing fields are left as not established and should be verified against a primary chemical database or product SDS.",
            "Historical results are real provider-returned links when Tavily is configured; search results are not verified clinical case reports.",
            "Reverse-image matches and web images are illustrative search results, not evidence that a chemical caused an effect.",
            "No calibrated probability of chemical identity or causation is available; visual similarity scores must not be interpreted as accuracy.",
            "Google Places listings are transient and are not stored in reports; refresh facility results when reopening a saved report.",
            "No similarity value is a probability of causation. No validated comparison corpus is configured.",
            "First-aid guidance is intentionally conservative and is not a substitute for poison-centre or clinical advice.",
            "The PDF checksum is stored alongside the PDF in the local database and cannot be embedded in the same PDF without changing that checksum.",
        ],
        "sources": _sources(
            chemicals,
            incidents,
            places,
            reverse_image_search,
            label_reading,
        ),
    }


def _sources(
    chemicals: list[dict[str, Any]],
    incidents: dict[str, Any],
    places: dict[str, Any],
    reverse_image_search: dict[str, Any],
    label_reading: dict[str, Any],
) -> list[dict[str, str]]:
    sources: list[dict[str, str]] = []
    product_search = label_reading.get("product_information_search", {})
    for result in product_search.get("results", []):
        if result.get("url"):
            sources.append({
                "title": result.get("title", "Product information search result"),
                "url": result["url"],
            })
    for candidate in product_search.get("ingredient_candidates", []):
        if candidate.get("source_url"):
            sources.append({
                "title": candidate.get("source_title", "Product ingredient source"),
                "url": candidate["source_url"],
            })
    for chemical in chemicals:
        source_url = chemical.get("source_url")
        if source_url:
            sources.append({"title": "PubChem", "url": source_url})
    for result in incidents.get("results", []):
        if result.get("url"):
            sources.append({"title": result.get("title", "Tavily search result"), "url": result["url"]})
    for result in chemicals:
        for source in result.get("web_fallback_sources", []):
            if isinstance(source, dict) and source.get("url"):
                sources.append({
                    "title": source.get("title", "Chemical data web source"),
                    "url": source["url"],
                })
        image_search = result.get("chemical_effect_images", {})
        for source in image_search.get("sources", []):
            if source.get("url"):
                sources.append({
                    "title": source.get("title", "Chemical effect search source"),
                    "url": source["url"],
                })
        for image in [
            *image_search.get("images", []),
            *image_search.get("chemical_images", []),
        ]:
            if image.get("source_url"):
                sources.append({
                    "title": image.get("description", "Chemical image source"),
                    "url": image["source_url"],
                })
            elif image.get("url"):
                sources.append({
                    "title": image.get("description", "Chemical image"),
                    "url": image["url"],
                })
    for image_result in reverse_image_search.get("results", []):
        for page in image_result.get("pages", []):
            if page.get("url"):
                sources.append({"title": page.get("title", "Reverse image match"), "url": page["url"]})
        for image in image_result.get("images", []):
            if image.get("url"):
                sources.append({"title": "Reverse image search result", "url": image["url"]})
    for place in places.get("results", []):
        if place.get("google_maps_uri"):
            sources.append({"title": place.get("name", "Google Maps place"), "url": place["google_maps_uri"]})
    unique_sources = []
    seen_urls = set()
    for source in sources:
        if source["url"] not in seen_urls:
            seen_urls.add(source["url"])
            unique_sources.append(source)
    return unique_sources
