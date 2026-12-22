import base64
from functools import lru_cache
import json
import logging
import math
import re
from io import BytesIO
import threading
import time
from typing import Any
from urllib.parse import quote, urlencode, urlsplit

import requests

from .config import Settings
from .images import is_valid_image_bytes
from .chemistry import (
    clean_candidate_name,
    concise_text,
    is_placeholder_hazard_text,
    is_placeholder_profile_value,
    normalize_chemical_name,
    profile_field_limit,
)


_NOMINATIM_LOCK = threading.Lock()
_OVERPASS_LOCK = threading.Lock()
_LAST_NOMINATIM_REQUEST = 0.0
_LAST_OVERPASS_REQUEST = 0.0
_LOGGER = logging.getLogger(__name__)


def validate_image(data: bytes, filename: str, max_upload_mb: int) -> dict[str, Any]:
    from io import BytesIO
    from PIL import Image, UnidentifiedImageError

    if not data:
        raise ValueError(f"{filename}: the uploaded file is empty.")
    if len(data) > max_upload_mb * 1024 * 1024:
        raise ValueError(f"{filename}: exceeds the {max_upload_mb} MB upload limit.")
    try:
        image = Image.open(BytesIO(data))
        if image.width * image.height > 25_000_000:
            raise ValueError(f"{filename}: image dimensions exceed the 25 megapixel safety limit.")
        image.verify()
        image_format = image.format
    except ValueError:
        raise
    except Image.DecompressionBombError as error:
        raise ValueError(f"{filename}: image dimensions exceed the safe processing limit.") from error
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError(f"{filename}: file contents are not a valid image.") from error
    if image_format not in {"JPEG", "PNG", "WEBP"}:
        raise ValueError(f"{filename}: only JPEG, PNG, and WEBP images are accepted.")
    return {
        "filename": filename,
        "mime_type": Image.MIME[image_format],
        "size_bytes": len(data),
        "format": image_format,
    }


def analyze_images_with_gemini(
    images: list[tuple[str, bytes]],
    settings: Settings,
) -> dict[str, Any]:
    if not settings.gemini_api_key:
        return {"status": "not_configured", "observations": [], "uncertainties": []}

    parts: list[dict[str, Any]] = [{
        "text": (
            "You are supporting a toxicological investigation. For each attached image, return one "
            "observation with image_role (the submitted role), detected_role (exactly product_label, "
            "affected_area, other, or uncertain), image_type, visible_details, legible_text, brand, "
            "product_name, and ingredients_text. For product or label photos, transcribe the brand, "
            "product name, and ingredient panel only when legible; preserve ingredient wording and "
            "do not guess missing text. Detect if a photo was uploaded into the wrong field. Report "
            "only visible facts and non-diagnostic visual observations. Do not diagnose injuries or "
            "infer chemical causation from appearance. Return JSON only with observations (an array) "
            "and uncertainties (an array of strings)."
        )
    }]
    for role, image_bytes in images:
        parts.append({"text": f"The next image was submitted as: {role}."})
        image_bytes = _gemini_image_bytes(image_bytes)
        parts.append({
            "inline_data": {
                "mime_type": "image/jpeg",
                "data": base64.b64encode(image_bytes).decode("ascii"),
            }
        })
    endpoint = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{quote(settings.gemini_model, safe='')}:generateContent"
    )
    try:
        response = requests.post(
            endpoint,
            headers={"x-goog-api-key": settings.gemini_api_key},
            json={"contents": [{"parts": parts}], "generationConfig": {"responseMimeType": "application/json"}},
            timeout=settings.request_timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        text = payload["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("Gemini returned an unexpected JSON shape.")
        parsed["status"] = "complete"
        return parsed
    except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as error:
        return {"status": "error", "observations": [], "uncertainties": [], "message": str(error)}


def search_google_vision_web(
    images: list[tuple[str, bytes]],
    settings: Settings,
) -> dict[str, Any]:
    if not settings.google_cloud_vision_api_key:
        return {
            "status": "not_configured",
            "results": [],
            "message": "Set GOOGLE_CLOUD_VISION_API_KEY to enable reverse image search.",
        }
    if not images:
        return {"status": "skipped", "results": []}

    requests_payload = []
    try:
        for role, image_bytes in images:
            normalized = _gemini_image_bytes(image_bytes)
            features = [{"type": "WEB_DETECTION", "maxResults": 4}]
            if _is_product_image_role(role):
                features.extend([
                    {"type": "DOCUMENT_TEXT_DETECTION"},
                    {"type": "LOGO_DETECTION"},
                ])
            requests_payload.append({
                "image": {"content": base64.b64encode(normalized).decode("ascii")},
                "features": features,
            })
        response = requests.post(
            "https://vision.googleapis.com/v1/images:annotate",
            params={"key": settings.google_cloud_vision_api_key},
            json={"requests": requests_payload},
            timeout=settings.request_timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        responses = payload.get("responses")
        if not isinstance(responses, list):
            raise ValueError("Google Cloud Vision returned an unexpected response shape.")

        results = []
        failed_count = 0
        for index, (role, _) in enumerate(images):
            item = responses[index] if index < len(responses) else None
            if not isinstance(item, dict):
                failed_count += 1
                results.append({
                    "role": role,
                    "status": "error",
                    "message": "Google Cloud Vision returned no result for this image.",
                    "images": [],
                    "pages": [],
                    "entities": [],
                    "best_guess_labels": [],
                    "logo_candidates": [],
                    "ocr_text": "",
                    "ocr_status": "error",
                })
                continue
            if item.get("error"):
                error = item["error"]
                failed_count += 1
                results.append({
                    "role": role,
                    "status": "error",
                    "message": str(error.get("message", "Image search failed.")).replace(
                        settings.google_cloud_vision_api_key, "[redacted]"
                    ),
                    "images": [],
                    "pages": [],
                    "entities": [],
                    "best_guess_labels": [],
                    "logo_candidates": [],
                    "ocr_text": "",
                    "ocr_status": "error",
                })
                continue
            detection = item.get("webDetection", {})
            if not isinstance(detection, dict):
                detection = {}
            matches = []
            seen_urls = set()
            for match_type in (
                "visuallySimilarImages",
                "partialMatchingImages",
                "fullMatchingImages",
            ):
                for match in detection.get(match_type, []):
                    if not isinstance(match, dict):
                        continue
                    image_url = _safe_http_url(match.get("url", ""))
                    if image_url and image_url not in seen_urls:
                        seen_urls.add(image_url)
                        matches.append({"url": image_url, "match_type": match_type})
                    if len(matches) == 4:
                        break
                if len(matches) == 4:
                    break
            pages = []
            for page in detection.get("pagesWithMatchingImages", []):
                if not isinstance(page, dict):
                    continue
                page_url = _safe_http_url(page.get("url", ""))
                if page_url:
                    pages.append({
                        "url": page_url,
                        "title": str(page.get("pageTitle") or "Matching page"),
                    })
                if len(pages) == 5:
                    break
            full_text = item.get("fullTextAnnotation", {})
            ocr_text = str(full_text.get("text", "")).strip() if isinstance(full_text, dict) else ""
            if not ocr_text:
                text_annotations = item.get("textAnnotations", [])
                if isinstance(text_annotations, list) and text_annotations:
                    first_annotation = text_annotations[0]
                    if isinstance(first_annotation, dict):
                        ocr_text = str(first_annotation.get("description", "")).strip()
            results.append({
                "role": role,
                "status": "complete",
                "images": matches,
                "pages": pages,
                "image_match_status": (
                    "matches_found" if matches or pages else "no_matches"
                ),
                "entities": [
                    {
                        "description": str(entity.get("description", "")),
                        "score": entity.get("score"),
                    }
                    for entity in detection.get("webEntities", [])
                    if isinstance(entity, dict) and entity.get("description")
                ][:5],
                "best_guess_labels": [
                    str(label.get("label"))
                    for label in detection.get("bestGuessLabels", [])
                    if isinstance(label, dict) and label.get("label")
                ][:5],
                "logo_candidates": [
                    str(logo.get("description"))
                    for logo in item.get("logoAnnotations", [])
                    if isinstance(logo, dict) and logo.get("description")
                ][:5],
                "ocr_text": ocr_text if _is_product_image_role(role) else "",
                "ocr_status": (
                    "complete" if ocr_text else "no_text"
                ) if _is_product_image_role(role) else "not_requested",
                **({
                    "message": "No visually matching images or matching pages were returned."
                } if not matches and not pages else {}),
            })
        if failed_count == len(images):
            status = "error"
        elif failed_count:
            status = "partial"
        else:
            status = "complete"
        return {
            "status": status,
            "source": "Google Cloud Vision Web Detection",
            "results": results,
            **({
                "message": (
                    f"Google Cloud Vision could not process {failed_count} of "
                    f"{len(images)} uploaded image(s)."
                )
            } if failed_count else {}),
        }
    except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as error:
        message = str(error).replace(settings.google_cloud_vision_api_key, "[redacted]")
        return {
            "status": "error",
            "source": "Google Cloud Vision Web Detection",
            "results": [],
            "message": message,
        }


def _is_product_image_role(role: str) -> bool:
    normalized = role.casefold()
    return any(term in normalized for term in ("product", "label", "packaging"))


def lookup_pubchem(name: str, timeout: int) -> dict[str, Any]:
    normalized_name = normalize_chemical_name(name)
    if not normalized_name:
        return {"status": "skipped", "query": name}
    # Keep the original readable name for display, but query PubChem with the
    # cleaned chemical name (e.g. drop percentages like "7.5%").
    query_name = clean_candidate_name(normalized_name) or normalized_name
    query = quote(query_name.strip(), safe="")
    if not query:
        return {"status": "skipped", "query": name}
    try:
        cid_response = requests.get(
            f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{query}/cids/JSON",
            timeout=timeout,
        )
        if cid_response.status_code == 404:
            return {"status": "not_found", "query": name, "source": "PubChem"}
        cid_response.raise_for_status()
        cids = cid_response.json().get("IdentifierList", {}).get("CID", [])
        if not cids:
            return {"status": "not_found", "query": name, "source": "PubChem"}
        cid = cids[0]
        props_response = requests.get(
            f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/property/"
            "MolecularFormula,MolecularWeight,IUPACName,SMILES,ConnectivitySMILES,InChI,InChIKey,"
            "XLogP,ExactMass,MonoisotopicMass,TPSA,Complexity,Charge,HBondDonorCount,"
            "HBondAcceptorCount,RotatableBondCount,HeavyAtomCount/JSON",
            timeout=timeout,
        )
        props_response.raise_for_status()
        properties = props_response.json()["PropertyTable"]["Properties"][0]
        synonyms_response = requests.get(
            f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/synonyms/JSON",
            timeout=timeout,
        )
        synonyms_response.raise_for_status()
        synonyms = synonyms_response.json().get("InformationList", {}).get("Information", [{}])[0].get("Synonym", [])
        cas_match = next((item for item in synonyms if re.fullmatch(r"\d{2,7}-\d{2}-\d", item)), None)
        ghs = _lookup_pubchem_view(cid, "GHS Classification", timeout)
        toxicity = _lookup_pubchem_view(cid, "Toxicity", timeout)
        physical_descriptors = [
            f"{label}: {properties[key]}"
            for key, label in (
                ("XLogP", "Computed XLogP"),
                ("ExactMass", "Exact mass"),
                ("TPSA", "Topological polar surface area"),
                ("HBondDonorCount", "Hydrogen-bond donors"),
                ("HBondAcceptorCount", "Hydrogen-bond acceptors"),
                ("RotatableBondCount", "Rotatable bonds"),
                ("HeavyAtomCount", "Heavy atoms"),
            )
            if properties.get(key) is not None
        ]
        return {
            "status": "complete",
            "query": name,
            "cid": cid,
            "name": properties.get("IUPACName", name),
            "cas_number": cas_match or "Not provided by PubChem lookup",
            "molecular_formula": properties.get("MolecularFormula", "Not provided"),
            "molecular_weight": properties.get("MolecularWeight", "Not provided"),
            "smiles": properties.get("SMILES", "Not retrieved"),
            "connectivity_smiles": properties.get("ConnectivitySMILES", "Not retrieved"),
            "inchi": properties.get("InChI", "Not retrieved"),
            "inchi_key": properties.get("InChIKey", "Not retrieved"),
            "exact_mass": properties.get("ExactMass", "Not retrieved"),
            "monoisotopic_mass": properties.get("MonoisotopicMass", "Not retrieved"),
            "xlogp": properties.get("XLogP", "Not retrieved"),
            "tpsa": properties.get("TPSA", "Not retrieved"),
            "chemical_family": "Not classified by this lookup",
            "family_classification_code": "Not retrieved",
            "physical_properties": (
                "; ".join(physical_descriptors)
                or "No computed descriptors returned by PubChem."
            ),
            "ghs_classification": ghs["entries"],
            "ghs_status": ghs["status"],
            "toxicology": "; ".join(toxicity["entries"]) or "Not retrieved from PubChem.",
            "toxicology_status": toxicity["status"],
            "mechanism": "Not retrieved",
            "exposure_routes": "Not retrieved",
            "target_organs": "Not retrieved",
            "acute_chronic_effects": "Not retrieved",
            "acute_effects_by_route": "Not retrieved",
            "chronic_effects": "Not retrieved",
            "key_toxicological_data": "Not retrieved",
            "carcinogenicity": "Not retrieved",
            "reproductive_toxicity": "Not retrieved",
            "exposure_limits": "Not retrieved",
            "incompatibilities": "Not retrieved",
            "source": "PubChem",
            "source_url": f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}",
            "message": "; ".join(
                result["message"]
                for result in (ghs, toxicity)
                if result.get("message")
            ),
        }
    except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as error:
        return {"status": "error", "query": name, "source": "PubChem", "message": str(error)}


def _lookup_pubchem_view(cid: int, heading: str, timeout: int) -> dict[str, Any]:
    try:
        response = requests.get(
            f"https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/{cid}/JSON",
            params={"heading": heading},
            timeout=timeout,
        )
        response.raise_for_status()
        record = response.json().get("Record", {})
        entries = _pugview_entries(record.get("Section", []), heading.casefold())
        return {"status": "complete" if entries else "not_found", "entries": entries[:6]}
    except (requests.RequestException, ValueError, TypeError) as error:
        return {"status": "error", "entries": [], "message": f"{heading} section: {error}"}


def _pugview_entries(sections: list[Any], heading: str) -> list[str]:
    entries = []
    for section in sections:
        if not isinstance(section, dict):
            continue
        section_heading = str(section.get("TOCHeading", "")).casefold()
        if heading in section_heading or section_heading in heading:
            _collect_pugview_information(section, entries)
            if entries:
                return entries
        nested = section.get("Section", [])
        if isinstance(nested, list):
            entries.extend(_pugview_entries(nested, heading))
        if entries:
            return entries[:6]
    return entries


def _collect_pugview_information(section: dict[str, Any], entries: list[str]) -> None:
    for information in section.get("Information", []):
        if not isinstance(information, dict):
            continue
        value = information.get("Value", {})
        texts = []
        if isinstance(value, dict):
            for item in value.get("StringWithMarkup", []):
                if isinstance(item, dict) and item.get("String"):
                    texts.append(str(item["String"]).strip())
        elif isinstance(value, str):
            texts.append(value.strip())
        text = " ".join(part for part in texts if part)
        if text and not is_placeholder_hazard_text(text):
            name = str(information.get("Name") or "PubChem information")
            entries.append(f"{name}: {text[:600]}")
        if len(entries) >= 6:
            return
    for nested in section.get("Section", []):
        if isinstance(nested, dict):
            _collect_pugview_information(nested, entries)
        if len(entries) >= 6:
            return


def search_tavily(
    query: str,
    settings: Settings,
    include_images: bool = False,
) -> dict[str, Any]:
    if not settings.tavily_api_key:
        return {"status": "not_configured", "results": []}
    try:
        response = requests.post(
            "https://api.tavily.com/search",
            json={
                "api_key": settings.tavily_api_key,
                "query": query,
                "search_depth": "basic",
                "max_results": 5,
                "include_answer": False,
                "include_published_date": True,
                "include_images": include_images,
                "include_image_descriptions": include_images,
            },
            timeout=settings.request_timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        results = payload.get("results", [])
        return {
            "status": "complete",
            "images": _tavily_images(payload) if include_images else [],
            "results": [
                {
                    "title": item.get("title", ""),
                    "url": _safe_http_url(item.get("url", "")),
                    "published_date": item.get("published_date", "Not provided"),
                    "excerpt": item.get("content", ""),
                }
                for item in results
            ],
        }
    except (requests.RequestException, ValueError, TypeError) as error:
        return {"status": "error", "results": [], "message": str(error)}


def search_product_ingredients(
    brand_candidates: list[str],
    product_name_candidates: list[str],
    label_text: str,
    settings: Settings,
) -> dict[str, Any]:
    if not settings.tavily_api_key:
        return {
            "status": "not_configured",
            "query": "",
            "results": [],
            "ingredient_candidates": [],
            "message": "Set TAVILY_API_KEY to search web sources for this product's ingredients.",
        }
    identity = " ".join(
        value.strip()
        for value in [*brand_candidates, *product_name_candidates]
        if isinstance(value, str) and value.strip()
    )
    query_seed = identity or re.sub(r"\s+", " ", label_text).strip()[:220]
    if not query_seed:
        return {
            "status": "skipped",
            "query": "",
            "results": [],
            "ingredient_candidates": [],
            "message": "No readable product or brand text was available for product research.",
        }
    query = f'"{query_seed[:220]}" ingredients active ingredients formulation safety data sheet'
    result = search_tavily(query, settings)
    sources = result.get("results", [])
    return {
        "status": result.get("status", "error"),
        "query": query,
        "results": sources,
        "ingredient_candidates": _extract_search_ingredients(sources),
        **({"message": result["message"]} if result.get("message") else {}),
    }


def _extract_search_ingredients(sources: list[dict[str, Any]]) -> list[dict[str, str]]:
    marker = re.compile(
        r"\b(?:active\s+ingredients?|ingredients?|contains)\b\s*"
        r"(?:[:\-]\s*|(?:are|is|include(?:s)?)\s+)([^\n]{2,240})",
        re.IGNORECASE,
    )
    candidates: dict[str, dict[str, str]] = {}
    for source in sources:
        if not isinstance(source, dict):
            continue
        source_url = _safe_http_url(source.get("url", ""))
        excerpt = str(source.get("excerpt") or "")
        if not source_url or not excerpt:
            continue
        for match in marker.finditer(excerpt):
            evidence = match.group(0).strip()[:300]
            ingredient_list = re.split(
                r"\b(?:inactive ingredients|inert ingredients|other ingredients|directions)\b",
                match.group(1),
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            for value in re.split(r"[,;|]|\s+\band\b|\s+\bor\b", ingredient_list, flags=re.IGNORECASE):
                name = re.sub(
                    r"\s+\d+(?:\.\d+)?\s*(?:%|percent).*$",
                    "",
                    value,
                    flags=re.IGNORECASE,
                )
                name = re.sub(r"\s+", " ", name).strip(" .,:;-()[]\"'")
                name = clean_candidate_name(name)
                if (
                    not 2 <= len(name) <= 70
                    or not re.search(r"[A-Za-z]", name)
                    or name.casefold() in {"ingredients", "active ingredient", "water"}
                ):
                    continue
                if name.casefold() in {key for key in candidates}:
                    continue
                candidates[name.casefold()] = {
                    "name": name,
                    "source_title": concise_text(source.get("title"), 100) or "Product ingredient source",
                    "source_url": source_url,
                    "evidence_excerpt": concise_text(evidence, 300),
                }
                if len(candidates) == 5:
                    return list(candidates.values())
    return list(candidates.values())


def search_chemical_effect_images(
    chemical: str,
    settings: Settings,
    exposure_route: str = "",
    symptoms: str = "",
    effect_tags: list[str] | None = None,
) -> dict[str, Any]:
    if not settings.tavily_api_key:
        return {
            "status": "not_configured",
            "images": [],
            "chemical_images": [],
            "sources": [],
            "source": "Tavily",
        }
    chemical_name = concise_text(chemical, 120)
    # 1) A general image of the chemical itself (structure, compound photo, label).
    general_query = f'"{chemical_name}" chemical compound structure'
    general_result = search_tavily(general_query, settings, include_images=True)
    general_images = general_result.get("images", [])[:2]
    general_sources = general_result.get("results", [])[:3]

    # 2) Illustrative damage/effect images matched to the user's route and symptoms.
    context = [
        exposure_route.strip()[:40],
        symptoms.strip()[:180],
        *(tag.strip()[:80] for tag in (effect_tags or [])[:5] if tag.strip()),
    ]
    query = " ".join([
        f'"{chemical_name}"',
        "chemical exposure damage effects",
        *context,
        "clinical burn rash reference images",
    ])
    result = search_tavily(query, settings, include_images=True)
    effect_sources = result.get("results", [])[:3]
    ranked_images = _rank_effect_images(
        list(result.get("images", [])),
        [exposure_route, symptoms, *(effect_tags or [])],
    )
    combined_sources: list[dict[str, Any]] = []
    seen_source_urls: set[str] = set()
    for source in [*effect_sources, *general_sources]:
        if not isinstance(source, dict):
            continue
        url = str(source.get("url") or "")
        if not url or url in seen_source_urls:
            continue
        seen_source_urls.add(url)
        combined_sources.append(source)
    status = result.get("status", "error")
    if status != "complete" and general_result.get("status") == "complete":
        status = "complete"
    return {
        "status": status,
        "source": "Tavily",
        "images": ranked_images[:4],
        "chemical_images": general_images,
        "sources": combined_sources,
        **({"message": result["message"]} if result.get("message") else {}),
        **({"general_message": general_result["message"]} if general_result.get("message") else {}),
    }


_BLOCKED_IMAGE_FRAGMENTS = (
    "lookaside.instagram.com",
    "lookaside.fbsbx.com",
    "google_widget/crawler",
    "seo/google_widget",
    "pinterest.",
    "tiktok.com",
    "scontent.",
    "instagram.com/seo",
)


def _is_usable_image(image: dict[str, Any]) -> bool:
    url = str(image.get("url") or "")
    if not url.startswith(("http://", "https://")):
        return False
    lowered = url.casefold()
    return not any(fragment in lowered for fragment in _BLOCKED_IMAGE_FRAGMENTS)


def _rank_effect_images(
    images: list[dict[str, Any]],
    context_terms: list[str],
) -> list[dict[str, Any]]:
    usable = [image for image in images if isinstance(image, dict) and _is_usable_image(image)]
    terms = [term.casefold() for term in context_terms if term and len(term.strip()) >= 3]
    general_terms = (
        "burn", "rash", "irritation", "damage", "injury", "skin", "eye",
        "corrosive", "chemical", "exposure", "blister", "lesion",
    )

    def score(image: dict[str, Any]) -> int:
        haystack = f"{image.get('description', '')} {image.get('url', '')}".casefold()
        specific = sum(3 for term in terms if term in haystack)
        general = sum(1 for term in general_terms if term in haystack)
        return specific * 10 + general

    return sorted(usable, key=score, reverse=True)


def _tavily_images(payload: dict[str, Any]) -> list[dict[str, str]]:
    images = []
    seen_urls = set()
    for image in payload.get("images", []):
        if not isinstance(image, dict):
            continue
        url = _safe_http_url(image.get("url", ""))
        if url and url not in seen_urls:
            seen_urls.add(url)
            images.append({
                "url": url,
                "description": str(image.get("description") or "Web image result"),
                **({
                    "source_url": source_url,
                } if (source_url := _safe_http_url(
                    image.get("source_url")
                    or image.get("source")
                    or image.get("page_url")
                    or ""
                )) else {}),
            })
        if len(images) == 8:
            break
    return images


def search_google_places(location: str | tuple[float, float], settings: Settings) -> dict[str, Any]:
    if not settings.google_maps_api_key:
        return {"status": "not_configured", "results": []}
    payload: dict[str, Any]
    center = None
    if isinstance(location, tuple):
        center = _validated_coordinates(*location)
        if center is None:
            return {"status": "invalid_coordinates", "results": [], "source": "Google Places"}
        latitude, longitude = center
        payload = {
            "textQuery": "hospital emergency department",
            "locationBias": {
                "circle": {
                    "center": {"latitude": latitude, "longitude": longitude},
                    "radius": 5000,
                }
            },
        }
    else:
        if not location.strip():
            return {"status": "location_required", "results": []}
        payload = {"textQuery": f"emergency department hospital near {location}"}
    try:
        response = requests.post(
            "https://places.googleapis.com/v1/places:searchText",
            headers={
                "Content-Type": "application/json",
                "X-Goog-Api-Key": settings.google_maps_api_key,
                "X-Goog-FieldMask": (
                    "places.id,places.displayName,places.formattedAddress,places.attributions,"
                    "places.googleMapsUri,places.nationalPhoneNumber,places.location"
                ),
            },
            json=payload,
            timeout=settings.request_timeout_seconds,
        )
        response.raise_for_status()
        result = {
            "status": "complete",
            "results": [
                {
                    "name": item.get("displayName", {}).get("text", "Unnamed facility"),
                    "address": item.get("formattedAddress", "Address not provided"),
                    "phone": item.get("nationalPhoneNumber", "Not provided"),
                    "google_maps_uri": _safe_http_url(item.get("googleMapsUri", "")),
                    "lat": item.get("location", {}).get("latitude"),
                    "lng": item.get("location", {}).get("longitude"),
                    "attributions": [
                        {
                            "provider": attribution.get("provider", ""),
                            "provider_uri": _safe_http_url(attribution.get("providerUri", "")),
                        }
                        for attribution in item.get("attributions", [])
                        if isinstance(attribution, dict)
                    ],
                    "verification": "Google Places search result; service capability not verified.",
                }
                for item in response.json().get("places", [])
            ],
            "source": "Google Places",
        }
        if center:
            result["center"] = {"lat": center[0], "lng": center[1]}
        return result
    except (requests.RequestException, ValueError, TypeError) as error:
        return {"status": "error", "results": [], "message": str(error)}


def search_osm_hospitals(
    location: str | tuple[float, float],
    settings: Settings,
) -> dict[str, Any]:
    try:
        if isinstance(location, tuple):
            geocoded = _validated_coordinates(*location)
            if not geocoded:
                return {"status": "invalid_coordinates", "results": [], "source": "OpenStreetMap"}
        else:
            if not location.strip():
                return {"status": "location_required", "results": [], "source": "OpenStreetMap"}
            geocoded = _nominatim_geocode(
                location.strip(),
                settings.request_timeout_seconds,
                settings.osm_contact_email,
            )
            if not geocoded:
                return {"status": "location_not_found", "results": [], "source": "OpenStreetMap"}
        lat, lng = geocoded
        query = (
            '[out:json][timeout:20];('
            f'node(around:5000,{lat},{lng})["amenity"="hospital"];'
            f'way(around:5000,{lat},{lng})["amenity"="hospital"];'
            f'relation(around:5000,{lat},{lng})["amenity"="hospital"];'
            f'node(around:5000,{lat},{lng})["healthcare"="hospital"];'
            f'way(around:5000,{lat},{lng})["healthcare"="hospital"];'
            f'relation(around:5000,{lat},{lng})["healthcare"="hospital"];'
            ');out center tags;'
        )
        response = _overpass_post(query, settings.request_timeout_seconds, settings.osm_contact_email)
        response.raise_for_status()
        elements = response.json().get("elements", [])
        results = []
        seen: set[tuple[float, float]] = set()
        for element in elements:
            if not isinstance(element, dict):
                continue
            tags = element.get("tags", {})
            if not isinstance(tags, dict):
                continue
            point = element.get("center", element)
            if not isinstance(point, dict):
                continue
            try:
                place_lat = float(point["lat"])
                place_lng = float(point["lon"])
            except (KeyError, TypeError, ValueError):
                continue
            if not math.isfinite(place_lat) or not math.isfinite(place_lng):
                continue
            coordinate_key = (place_lat, place_lng)
            if coordinate_key in seen:
                continue
            seen.add(coordinate_key)
            address = ", ".join(
                str(tags[key])
                for key in ("addr:street", "addr:housenumber", "addr:city")
                if tags.get(key)
            )
            results.append({
                "name": str(tags.get("name") or "Unnamed hospital"),
                "address": address or "Address not provided by OpenStreetMap",
                "phone": tags.get("phone", "Not provided"),
                "lat": place_lat,
                "lng": place_lng,
                "distance_km": round(_distance_km(lat, lng, place_lat, place_lng), 1),
                "map_uri": (
                    "https://www.openstreetmap.org/?"
                    + urlencode({"mlat": place_lat, "mlon": place_lng})
                    + f"#map=16/{place_lat}/{place_lng}"
                ),
                "verification": (
                    "OpenStreetMap community record; emergency-department status, "
                    "phone, and service availability are not verified."
                ),
                "attribution": "© OpenStreetMap contributors",
            })
        results.sort(key=lambda result: result["distance_km"])
        return {
            "status": "complete",
            "source": "OpenStreetMap / Overpass",
            "center": {"lat": lat, "lng": lng},
            "search_radius_km": 5,
            "results": results[:10],
        }
    except (requests.RequestException, ValueError, TypeError, KeyError) as error:
        return {
            "status": "error",
            "results": [],
            "source": "OpenStreetMap / Overpass",
            "message": str(error),
        }


@lru_cache(maxsize=128)
def _nominatim_geocode(location: str, timeout: int, contact_email: str) -> tuple[float, float] | None:
    params: dict[str, Any] = {"q": location, "format": "jsonv2", "limit": 1}
    if contact_email:
        params["email"] = contact_email
    response = _nominatim_get(params, timeout, contact_email)
    response.raise_for_status()
    results = response.json()
    if not isinstance(results, list) or not results:
        return None
    try:
        lat, lng = float(results[0]["lat"]), float(results[0]["lon"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("OpenStreetMap geocoder returned invalid coordinates.") from error
    if not math.isfinite(lat) or not math.isfinite(lng) or not (-90 <= lat <= 90 and -180 <= lng <= 180):
        raise ValueError("OpenStreetMap geocoder returned out-of-range coordinates.")
    return lat, lng


def _nominatim_get(params: dict[str, Any], timeout: int, contact_email: str) -> requests.Response:
    global _LAST_NOMINATIM_REQUEST
    with _NOMINATIM_LOCK:
        delay = 1.0 - (time.monotonic() - _LAST_NOMINATIM_REQUEST)
        if delay > 0:
            time.sleep(delay)
        try:
            response = requests.get(
                "https://nominatim.openstreetmap.org/search",
                params=params,
                headers={"User-Agent": _osm_user_agent(contact_email)},
                timeout=timeout,
            )
        finally:
            _LAST_NOMINATIM_REQUEST = time.monotonic()
        return response


def _overpass_post(query: str, timeout: int, contact_email: str) -> requests.Response:
    global _LAST_OVERPASS_REQUEST
    with _OVERPASS_LOCK:
        delay = 1.0 - (time.monotonic() - _LAST_OVERPASS_REQUEST)
        if delay > 0:
            time.sleep(delay)
        try:
            response = requests.post(
                "https://overpass-api.de/api/interpreter",
                data={"data": query},
                headers={"User-Agent": _osm_user_agent(contact_email)},
                timeout=timeout,
            )
        finally:
            _LAST_OVERPASS_REQUEST = time.monotonic()
        return response


def _osm_user_agent(contact_email: str) -> str:
    contact = f" (mailto:{contact_email})" if contact_email else ""
    return f"ToxiShield/1.0{contact}"


def _distance_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    radius_km = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lng = math.radians(lng2 - lng1)
    value = (
        math.sin(delta_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lng / 2) ** 2
    )
    value = min(1.0, max(0.0, value))
    return radius_km * 2 * math.atan2(math.sqrt(value), math.sqrt(1 - value))


def _validated_coordinates(latitude: Any, longitude: Any) -> tuple[float, float] | None:
    try:
        latitude = float(latitude)
        longitude = float(longitude)
    except (TypeError, ValueError):
        return None
    if (
        not math.isfinite(latitude)
        or not math.isfinite(longitude)
        or not -90 <= latitude <= 90
        or not -180 <= longitude <= 180
    ):
        return None
    return latitude, longitude


def _safe_http_url(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return ""
    return value


def search_nearby_facilities(
    location: str | tuple[float, float],
    settings: Settings,
) -> dict[str, Any]:
    google_result = None
    if settings.google_maps_api_key:
        google_result = search_google_places(location, settings)
        if google_result.get("status") == "complete" and google_result.get("results"):
            return google_result

    osm_result = search_osm_hospitals(location, settings)
    if osm_result.get("status") == "complete" and osm_result.get("results"):
        osm_result["fallback_reason"] = (
            "Google Places key not configured."
            if google_result is None
            else f"Google Places returned {google_result.get('status')} or no results."
        )
        return osm_result

    if osm_result.get("status") == "complete":
        osm_result["message"] = "No OpenStreetMap hospital records were found within 5 km."
        return osm_result
    if google_result is None:
        return osm_result

    return {
        "status": "fallback_unavailable",
        "source": "Google Places / OpenStreetMap",
        "results": [],
        "message": (
            f"Google Places: {google_result.get('message', google_result.get('status'))}. "
            f"OpenStreetMap: {osm_result.get('message', osm_result.get('status'))}."
        ),
    }


def _gemini_image_bytes(data: bytes) -> bytes:
    from PIL import Image, ImageOps

    with Image.open(BytesIO(data)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((2400, 2400))
        output = BytesIO()
        image.save(output, format="JPEG", quality=88, optimize=True)
        return output.getvalue()


def _parse_json_object(text: str) -> dict[str, Any]:
    cleaned = str(text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        cleaned = cleaned[start:end + 1]
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("LLM response was not a JSON object.")
    return parsed


_GROQ_FALLBACK_MODELS = (
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile",
    "allam-2-7b",
)
_GEMINI_FALLBACK_MODELS = ("gemini-2.5-flash", "gemini-2.5-flash-lite")


def _llm_http_error(response: Any, secret: str) -> str:
    status = getattr(response, "status_code", "")
    detail = ""
    try:
        payload = response.json()
        if isinstance(payload, dict):
            error = payload.get("error")
            if isinstance(error, dict):
                detail = str(error.get("message") or error.get("code") or "")
            elif error:
                detail = str(error)
    except Exception:  # noqa: BLE001 - error formatting must not mask failure
        detail = ""
    if not detail:
        try:
            detail = str(response.text)[:200]
        except Exception:  # noqa: BLE001
            detail = ""
    detail = detail.replace(secret, "[redacted]") if secret else detail
    prefix = f"HTTP {status}" if status != "" else "request failed"
    return f"{prefix}: {detail.strip()[:220]}" if detail.strip() else prefix


def _parse_groq_content(payload: dict[str, Any]) -> str:
    message = payload["choices"][0]["message"]
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Groq returned an empty JSON message.")
    return content


def call_llm_json(
    prompt: str,
    settings: Settings,
    max_tokens: int = 650,
) -> dict[str, Any]:
    """Call Groq first (OpenAI-compatible) and fall back to Gemini text.

    Tries the configured model first, then a few known models when the account
    does not expose the configured model (e.g. a decommissioned Groq model).
    """
    errors: list[str] = []
    groq_key = (settings.groq_api_key or "").strip()
    if len(groq_key) >= 8 and len(prompt.strip()) > 0:
        configured = (settings.groq_model or "qwen/qwen3.8-27b").strip()
        models = [configured, *(model for model in _GROQ_FALLBACK_MODELS if model != configured)]
        for model in models:
            response = None
            try:
                response = requests.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {groq_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": model,
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "You are a careful chemistry and toxicology data assistant. "
                                    "Return valid JSON only, no markdown, no commentary."
                                ),
                            },
                            {"role": "user", "content": prompt[:3500]},
                        ],
                        "temperature": 0.1,
                        "max_tokens": max(400, max_tokens),
                        "response_format": {"type": "json_object"},
                    },
                    timeout=min(settings.request_timeout_seconds, 25),
                )
                response.raise_for_status()
                payload = response.json()
                text = _parse_groq_content(payload)
                return {
                    "status": "complete",
                    "provider": "Groq",
                    "model": model,
                    "requested_model": configured,
                    "data": _parse_json_object(text),
                }
            except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as error:
                if response is not None:
                    detail = _llm_http_error(response, groq_key)
                else:
                    detail = str(error).replace(groq_key, "[redacted]")
                errors.append(f"Groq {model}: {detail}")
                status = getattr(response, "status_code", None)
                if status in (401, 403):
                    break
    else:
        errors.append("Groq: GROQ_API_KEY not configured")

    gemini_key = (settings.gemini_api_key or "").strip()
    if len(gemini_key) >= 8 and settings.gemini_model:
        configured_gemini = settings.gemini_model.strip()
        models = [
            configured_gemini,
            *(model for model in _GEMINI_FALLBACK_MODELS if model != configured_gemini),
        ]
        auth_failed = False
        for model in models:
            attempts = 2 if model == configured_gemini else 1
            for attempt in range(attempts):
                response = None
                try:
                    endpoint = (
                        "https://generativelanguage.googleapis.com/v1beta/models/"
                        f"{quote(model, safe='')}:generateContent"
                    )
                    response = requests.post(
                        endpoint,
                        headers={"x-goog-api-key": gemini_key, "Content-Type": "application/json"},
                        json={
                            "contents": [{"parts": [{"text": prompt[:3500]}]}],
                            "generationConfig": {
                                "responseMimeType": "application/json",
                                "temperature": 0.1,
                                "maxOutputTokens": max_tokens,
                            },
                        },
                        timeout=min(settings.request_timeout_seconds, 25),
                    )
                    response.raise_for_status()
                    text = response.json()["candidates"][0]["content"]["parts"][0]["text"]
                    return {
                        "status": "complete",
                        "provider": "Gemini",
                        "model": model,
                        "requested_model": configured_gemini,
                        "data": _parse_json_object(text),
                    }
                except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as error:
                    if response is not None:
                        detail = _llm_http_error(response, gemini_key)
                    else:
                        detail = str(error).replace(gemini_key, "[redacted]")
                    status = getattr(response, "status_code", None)
                    if status in (503, 429) and attempt + 1 < attempts:
                        time.sleep(0.5)
                        continue
                    errors.append(f"Gemini {model}: {detail}")
                    if status in (401, 403):
                        auth_failed = True
                    break
            if auth_failed:
                break
    else:
        errors.append("Gemini: GEMINI_API_KEY or GEMINI_MODEL not configured")

    message = "; ".join(errors)[:400] if errors else "No LLM provider configured."
    return {"status": "error", "message": message}


def llm_clean_candidate_names(
    candidates: list[str],
    context: str,
    settings: Settings,
) -> list[str]:
    """Ask the configured LLM to remove web-page headings and keep/extract real ingredients."""
    if not candidates and not concise_text(context, 40):
        return []
    prompt = (
        "From the CANDIDATES list and CONTEXT text, return only real chemical or ingredient names. "
        "Fix clipped fragments such as names ending in quotes, strip concentration percentages "
        "(return 'Sodium hypochlorite', not 'Sodium hypochlorite 7.5%'), and remove menu/article "
        "headings. If CANDIDATES contains no valid chemical names, extract real ingredients "
        "mentioned in CONTEXT. Do not invent substances not supported by the text; maximum 5. "
        "Return JSON: {\"candidates\": [\"...\"]}. "
        f"CONTEXT: {concise_text(context, 300)} "
        f"CANDIDATES: {json.dumps(candidates[:5], ensure_ascii=False)}"
    )
    result = call_llm_json(prompt, settings, max_tokens=300)
    if result.get("status") != "complete":
        return []
    raw = result["data"].get("candidates", [])
    if not isinstance(raw, list):
        return []
    return [cleaned for value in raw[:5] if (cleaned := clean_candidate_name(value))]


_PROFILE_KEYS = (
    "name", "cas_number", "molecular_formula", "molecular_weight",
    "chemical_family", "ghs_classification", "toxicology", "mechanism",
    "exposure_routes", "target_organs", "acute_chronic_effects",
    "acute_effects_by_route", "chronic_effects", "key_toxicological_data",
    "carcinogenicity", "reproductive_toxicity", "exposure_limits",
    "incompatibilities",
)


def _profile_text(value: Any, field: str) -> str:
    if isinstance(value, (list, tuple)):
        value = " | ".join(str(item).strip() for item in value if str(item).strip())
    elif isinstance(value, dict):
        value = " | ".join(
            f"{key}: {item}" for key, item in value.items() if str(item).strip()
        )
    return concise_text(value, profile_field_limit(field))


def llm_enrich_chemical(
    name: str,
    known: dict[str, Any],
    settings: Settings,
    context: str = "",
) -> dict[str, Any]:
    """Fill/verify chemical identity and toxicology fields with a compact LLM prompt."""
    compact_known = {
        key: concise_text(value, profile_field_limit(key))
        for key, value in known.items()
        if value and not str(value).casefold().startswith(("not ", "unknown", "none known"))
    }
    prompt = (
        "Fill or correct the chemical/toxicology profile for the named substance using reliable "
        "chemistry, SDS and toxicology knowledge. Return JSON keys: name, cas_number, "
        "molecular_formula, molecular_weight, chemical_family, ghs_classification, toxicology, "
        "mechanism, exposure_routes, target_organs, acute_chronic_effects, "
        "acute_effects_by_route, chronic_effects, key_toxicological_data, carcinogenicity, "
        "reproductive_toxicity, exposure_limits, incompatibilities. "
        "Rules: name = plain chemical name; molecular_formula = standard formula "
        "(e.g. 'NaClO' for sodium hypochlorite, 'C2H6O' for ethanol; condensed structural "
        "formula for larger organics; never a token like 'FE39'); cas_number must be a valid CAS; "
        "ghs_classification = concise hazard codes/statements. "
        "mechanism = key toxic steps (e.g. oxidative inactivation of thiol enzymes, chloramine "
        "formation, lipid saponification, pH/corrosive action; for hypochlorite include HOCl "
        "oxidation, acid->Cl2 and ammonia->chloramines; where relevant). "
        "acute_effects_by_route = explicit Inhalation, Ingestion, Skin and Eyes effects, each "
        "label followed by colon. chronic_effects = affected systems and outcomes. "
        "key_toxicological_data = LD50/LC50/NOEL/EC50/NOEC values when reliably known "
        "(otherwise 'Not established'; never fabricate numbers). "
        "carcinogenicity = IARC/regulatory classification or summary; reproductive_toxicity = "
        "classification or summary. exposure_limits = established agency limits "
        "(AIHA WEEL/OSHA PEL/NIOSH REL/ACGIH TLV/IDLH) with values, or 'Not established'. "
        "incompatibilities = reactive substances and products formed. "
        "Separate multi-item entries with ' | ' and keep each value concise plain text, "
        "no HTML, no copied SDS page prose, <=180 chars per item. "
        "Never use 'Hazard(s) not otherwise classified (HNOC) - None known' or similar "
        "boilerplate. For negative findings write 'Not classified' (not 'None'); use "
        "'Not established' if data are unavailable. "
        f"CHEMICAL: {concise_text(name, 80)} "
        f"KNOWN: {json.dumps(compact_known, ensure_ascii=False)}"
        + (f" WEB_CONTEXT: {concise_text(context, 400)}" if context else "")
    )
    result = call_llm_json(prompt, settings, max_tokens=1100)
    if result.get("status") != "complete":
        return {"status": "error", "message": result.get("message", "LLM enrichment unavailable")}
    data = result["data"]
    cleaned: dict[str, Any] = {
        "status": "complete",
        "provider": result.get("provider", "LLM"),
        "model": result.get("model", ""),
    }
    for key in _PROFILE_KEYS:
        value = data.get(key)
        if isinstance(value, (list, tuple, dict)):
            text = _profile_text(value, key)
        else:
            text = concise_text(value, profile_field_limit(key))
        if (
            text
            and not text.casefold().startswith("not established")
            and not is_placeholder_profile_value(text)
        ):
            cleaned[key] = text
    cas = cleaned.get("cas_number")
    if cas and not re.fullmatch(r"\d{2,7}-\d{2}-\d", str(cas)):
        cleaned.pop("cas_number", None)
    formula = cleaned.get("molecular_formula")
    if formula:
        from .chemistry import is_valid_chemical_formula
        if not is_valid_chemical_formula(formula):
            cleaned.pop("molecular_formula", None)
    return cleaned


def llm_verify_report(
    compact_report: dict[str, Any],
    settings: Settings,
) -> dict[str, Any]:
    """Short LLM verification pass over the compact report content."""
    prompt = (
        "Verify and clean this toxicology report summary. Check that each candidate name is a real "
        "chemical/ingredient (not a web heading), CAS number format is valid, formula matches the "
        "chemical, and concise toxicology fields are present. Return JSON with keys: "
        "candidates (array of objects with query, cas_number, molecular_formula, molecular_weight, "
        "ghs_classification, toxicology, exposure_routes, target_organs, mechanism, "
        "acute_chronic_effects, acute_effects_by_route, chronic_effects, key_toxicological_data, "
        "carcinogenicity, reproductive_toxicity, exposure_limits, incompatibilities), "
        "notes (array of <=3 short strings), overall_status ('verified' or 'needs_review'). "
        "Never use 'Hazard(s) not otherwise classified (HNOC) - None known' or similar boilerplate. "
        "Write 'Not classified' for negative findings and 'Not established' when unsure. "
        "Separate multi-item entries with ' | '. "
        "Do not include HTML or long explanations. "
        f"REPORT: {json.dumps(compact_report, ensure_ascii=False)[:3000]}"
    )
    result = call_llm_json(prompt, settings, max_tokens=950)
    if result.get("status") != "complete":
        return {
            "status": "unavailable",
            "provider": "none",
            "notes": [result.get("message", "No LLM key configured for report verification.")],
        }
    data = result["data"]
    overall = str(data.get("overall_status") or "needs_review").strip().casefold()
    if overall not in {"verified", "needs_review"}:
        overall = "needs_review"
    return {
        "status": overall,
        "provider": result.get("provider", "LLM"),
        "model": result.get("model", ""),
        "notes": [concise_text(note, 180) for note in (data.get("notes") or []) if note][:3],
        "candidates": data.get("candidates") if isinstance(data.get("candidates"), list) else [],
    }


def fetch_structure_image(
    cid: Any,
    settings: Settings,
) -> dict[str, Any]:
    """Return a validated 2D structure PNG from PubChem when available."""
    if cid not in (None, ""):
        url = (
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/"
            f"{quote(str(cid), safe='')}/PNG?record_type=2d&image_size=300x300"
        )
        try:
            response = requests.get(
                url,
                timeout=min(settings.request_timeout_seconds, 8),
            )
            response.raise_for_status()
            content = response.content
            if (
                content.startswith(b"\x89PNG")
                and 200 < len(content) <= 2_000_000
                and "image" in str(response.headers.get("Content-Type", "image/png")).casefold()
                and is_valid_image_bytes(content)
            ):
                return {
                    "status": "complete",
                    "source": "PubChem 2D structure",
                    "url": url,
                    "png_base64": base64.b64encode(content).decode("ascii"),
                }
        except (requests.RequestException, TypeError, ValueError) as error:
            _LOGGER.warning(
                "PubChem 2D structure image request failed (%s).",
                type(error).__name__,
            )
        else:
            _LOGGER.warning("PubChem returned no readable 2D structure image.")
    return {
        "status": "unavailable",
        "source": "PubChem 2D structure",
        "url": "",
        "png_base64": "",
    }
