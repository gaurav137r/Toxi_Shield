"""Utilities for keeping chemical candidate names and formulas clean and usable."""

from __future__ import annotations

import html
import re


_HEADING_WORDS = {
    "what", "whats", "how", "why", "where", "when", "which", "who",
    "each", "one", "does", "them", "this", "that", "these", "those",
    "possible", "formulation", "ingredient", "ingredients", "around",
    "learn", "more", "view", "click", "read", "overview", "information",
    "safety", "data", "sheet", "sds", "msds", "product", "products",
    "home", "menu", "page", "pages", "pdf", "html", "source", "sources",
    "search", "result", "results", "about", "contact", "privacy", "terms",
    "content", "detail", "details", "find", "uses", "use", "side", "effects",
    "candidate", "assessment", "confidence", "description", "summary",
    "warning", "warnings", "precaution", "precautions", "handling", "storage",
}

# Words that usually indicate a sentence/description rather than a chemical name.
_SENTENCE_WORDS = {
    "bleaches", "bleach", "removes", "stains", "dissolve", "dissolves",
    "prevents", "thickens", "include", "includes", "including", "amounts",
    "small", "other", "others", "also", "with", "without", "from", "into",
    "when", "that", "than", "then", "there", "their", "have", "has", "had",
    "been", "were", "will", "would", "could", "should", "may", "might",
    "help", "helps", "used", "using", "contain", "contains", "containing",
    "according", "based", "available", "caution", "danger", "exposure",
    "first", "aid", "response", "emergency", "contact", "medical",
    "which", "where", "while", "whose", "there", "their", "these", "those",
    "about", "following", "further", "information", "consult", "seek",
    "immediately", "rinse", "wash", "avoid", "wear", "gloves", "goggles",
}

_GENERIC_WORDS = {
    "acid", "salt", "base", "solution", "liquid", "mixture", "chemical",
    "compound", "cleaner", "cleaners", "agent", "agents", "material",
}

_SUSPICIOUS_PUNCTUATION = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
})

# All currently accepted IUPAC element symbols.
_ELEMENTS = {
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
}


def normalize_chemical_name(value: object) -> str:
    """Normalize a label/search candidate into a bare chemical name.

    Removes concentration percentages, label headings, and trailing
    punctuation so ``5% Sodium Hypochlorite`` becomes ``Sodium Hypochlorite``.
    """
    if value is None:
        return ""
    text = html.unescape(str(value)).translate(_SUSPICIOUS_PUNCTUATION)
    text = re.sub(r"<[^>]{1,120}>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    # Strip common label/SDS prefixes.
    text = re.sub(
        r"^(?:active\s+ingredients?|other\s+ingredients?|inert\s+ingredients?|"
        r"ingredients?|contains?)\s*[:\-]\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    # Strip leading/trailing concentration values and percentage fragments.
    text = re.sub(
        r"^(?:small amounts? of|amounts? of|mixture of|combination of|"
        r"trace amounts? of|residual|contains?)\s+",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"^\s*\d+(?:\.\d+)?\s*%\s*", "", text)
    text = re.sub(
        r"(?:\s*[.\u2026]+\s*|\s+)\d+(?:\.\d+)?\s*%(?:\s*[.\u2026]*)?\s*$",
        "",
        text,
    )
    text = re.sub(r"\s*\(\s*\d+(?:\.\d+)?\s*%\s*$", "", text)
    text = re.sub(r"\s*\(\s*salt\s*\)\s*$", "", text, flags=re.IGNORECASE)
    text = text.strip(" \t\r\n.,:;-|/\"'")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_candidate_name(value: object) -> str:
    """Return a clean, plausible chemical/ingredient candidate name or ''."""
    text = normalize_chemical_name(value)
    if not (2 <= len(text) <= 70):
        return ""
    # Reject URLs, markup leftovers, quotes and clipped fragments.
    if any(char in text for char in ('"', "'", "<", ">", "{", "}", "[", "]", "|", "\\", "=", "_", "@")):
        return ""
    if "http" in text.casefold() or "www." in text.casefold():
        return ""
    if re.search(r"&[a-z]+;|&#\d+;", text, flags=re.IGNORECASE):
        return ""
    # Reject clipped fragments with unbalanced brackets.
    if text.count(")") != text.count("(") or text.count("]") != text.count("["):
        return ""
    if "ss" in text.casefold() and len(text) < 4:
        return ""

    words = re.findall(r"[A-Za-z][A-Za-z0-9'\-]*", text)
    if not words or len(words) > 8:
        return ""
    if any(word.casefold() in _HEADING_WORDS for word in words):
        return ""
    if any(word.casefold() in _SENTENCE_WORDS for word in words):
        return ""
    if not any(len(word) >= 3 for word in words):
        return ""
    if re.search(r"\bat\s+around\b|\baround\s+the\b", text, flags=re.IGNORECASE):
        return ""
    if all(word.casefold() in _GENERIC_WORDS for word in words):
        return ""
    return text


def clean_chemical_list(values: list[object], limit: int = 5) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for value in values:
        name = clean_candidate_name(value)
        if name and name.casefold() not in seen:
            seen.add(name.casefold())
            cleaned.append(name)
        if len(cleaned) >= limit:
            break
    return cleaned


def _formula_counts(formula: str) -> dict[str, int] | None:
    """Parse a chemical formula into element counts, or return None if invalid."""
    text = str(formula or "").strip()
    text = text.replace(" ", "").replace("·", ".").replace("*", ".")
    if not text or len(text) > 120:
        return None
    text = text.replace("[", "(").replace("]", ")")
    # Drop trailing charge notation such as +, -, 2+.
    text = re.sub(r"(?:\d*[+-])+$", "", text)
    if text.startswith("(") and text.endswith(")") and text.count("(") == 1:
        text = text[1:-1]

    def parse_group(index: int, closing: str | None) -> tuple[dict[str, int], int] | None:
        counts: dict[str, int] = {}
        while index < len(text):
            char = text[index]
            if char == closing:
                return counts, index + 1
            if char in ".)":
                if char == ".":
                    index += 1
                    continue
                if closing is None:
                    return None
                return counts, index + 1
            if char == "(":
                nested = parse_group(index + 1, ")")
                if nested is None:
                    return None
                sub_counts, index = nested
                match = re.match(r"\d+", text[index:])
                multiplier = int(match.group(0)) if match else 1
                if match:
                    index += len(match.group(0))
                for element, count in sub_counts.items():
                    counts[element] = counts.get(element, 0) + count * multiplier
                continue
            match = re.match(r"[A-Z][a-z]?", text[index:])
            if not match:
                return None
            element = match.group(0)
            if element not in _ELEMENTS:
                return None
            index += len(element)
            number = re.match(r"\d+", text[index:])
            count = int(number.group(0)) if number else 1
            if number:
                index += len(number.group(0))
            if count <= 0 or count > 999:
                return None
            counts[element] = counts.get(element, 0) + count
        if closing is not None:
            return None
        return counts, index

    parsed = parse_group(0, None)
    if parsed is None:
        return None
    counts, end = parsed
    if end != len(text) or not counts:
        return None
    return counts


def is_valid_chemical_formula(formula: object) -> bool:
    """Return True when ``formula`` is a syntactically valid chemical formula."""
    counts = _formula_counts(str(formula or ""))
    if counts is None:
        return False
    if len(counts) == 1:
        count = next(iter(counts.values()))
        if count > 8:
            return False
    return True


def formula_matches_composition(left: object, right: object) -> bool:
    """Return True when two formulas represent the same element counts."""
    left_counts = _formula_counts(str(left or ""))
    right_counts = _formula_counts(str(right or ""))
    return bool(left_counts and right_counts and left_counts == right_counts)


PROFILE_FIELD_LIMITS: dict[str, int] = {
    "name": 90,
    "cas_number": 24,
    "molecular_formula": 60,
    "molecular_weight": 40,
    "chemical_family": 140,
    "ghs_classification": 320,
    "toxicology": 460,
    "mechanism": 560,
    "exposure_routes": 220,
    "target_organs": 220,
    "acute_chronic_effects": 380,
    "acute_effects_by_route": 760,
    "chronic_effects": 560,
    "key_toxicological_data": 460,
    "carcinogenicity": 220,
    "reproductive_toxicity": 220,
    "exposure_limits": 460,
    "incompatibilities": 320,
}


def profile_field_limit(field: str) -> int:
    return PROFILE_FIELD_LIMITS.get(field, 260)


def is_placeholder_hazard_text(value: object) -> bool:
    """Detect boilerplate like ``Hazard(s) not otherwise classified (HNOC) - None known``."""
    text = concise_text(value, 500).casefold()
    if not text:
        return False
    if "hazard(s) not otherwise classified" in text and "none known" in text:
        return True
    if "hnoc" in text and "none known" in text:
        return True
    if text.startswith(("hazard(s) not otherwise classified", "not otherwise classified")):
        return True
    return text.strip(" .;:-–—") in {"hnoc", "none known", "none identified"}


def is_placeholder_profile_value(value: object) -> bool:
    """Return True for empty fields or generic filler such as 'None' / 'N/A'."""
    if value is None:
        return True
    text = concise_text(value, 500).casefold().strip(" .;:-–—")
    if not text:
        return True
    if is_placeholder_hazard_text(text):
        return True
    return text in {
        "none", "none known", "none identified", "nothing",
        "n/a", "na", "null", "not applicable", "unknown",
    }


def concise_text(value: object, limit: int = 220) -> str:
    """Collapse whitespace and strip HTML for short display/snippets."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        text = "; ".join(str(item) for item in value if item)
    else:
        text = str(value)
    text = html.unescape(text)
    text = re.sub(r"<[^>]{1,120}>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > limit:
        return text[: limit - 1].rstrip() + "…"
    return text
