import base64
import binascii
import logging
import re
from html import escape, unescape
from io import BytesIO
from typing import Any

from PIL import Image as PILImage, ImageOps
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .chemistry import is_placeholder_profile_value
from .images import is_valid_image_bytes, load_remote_image_bytes


INK = colors.HexColor("#18212f")
TEAL = colors.HexColor("#0e8b83")
MUTED = colors.HexColor("#687386")
PALE = colors.HexColor("#eef5f4")
LINE = colors.HexColor("#d8e0e6")
_LOGGER = logging.getLogger(__name__)


def _plain(value: Any, limit: int | None = None) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        text = "; ".join(str(item) for item in value if item)
    else:
        text = str(value)
    text = unescape(text)
    text = re.sub(r"<[^>]{1,120}>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if limit and len(text) > limit:
        return text[: limit - 1].rstrip() + "…"
    return text


def _esc(value: Any, limit: int | None = None) -> str:
    return escape(_plain(value, limit))


def _short_hash(value: str) -> str:
    return (value[:12] + "…") if value else "unavailable"


def _is_affected_role(value: Any) -> bool:
    role = str(value or "").casefold()
    return any(term in role for term in ("affected", "surface", "injury", "damage"))


def _image_role_category_local(value: Any) -> str | None:
    normalized = str(value).casefold().replace("-", "_")
    if any(term in normalized for term in ("product", "label", "packaging", "container")):
        return "product_label"
    if any(term in normalized for term in ("affected", "surface", "skin", "injury", "damage")):
        return "affected_area"
    return None


def create_pdf(report: dict[str, Any], evidence_items: list[dict[str, Any]]) -> bytes:
    output = BytesIO()
    document = SimpleDocTemplate(
        output,
        pagesize=A4,
        rightMargin=15 * mm,
        leftMargin=15 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
        title=f"ToxiShield investigation {report.get('incident', {}).get('id', '')}",
        author="ToxiShield",
    )
    base_styles = getSampleStyleSheet()
    title = ParagraphStyle(
        "ToxiTitle", parent=base_styles["Title"], textColor=INK, alignment=TA_LEFT,
        fontSize=18, leading=22, spaceAfter=3,
    )
    eyebrow = ParagraphStyle(
        "ToxiEyebrow", parent=base_styles["BodyText"], textColor=TEAL,
        fontSize=8, leading=11, spaceAfter=2,
    )
    section = ParagraphStyle(
        "ToxiSection", parent=base_styles["Heading2"], textColor=TEAL,
        fontSize=11, leading=14, spaceBefore=9, spaceAfter=4,
    )
    body = ParagraphStyle(
        "ToxiBody", parent=base_styles["BodyText"], textColor=INK,
        fontSize=8.3, leading=11, spaceAfter=2,
    )
    small = ParagraphStyle(
        "ToxiSmall", parent=body, textColor=MUTED, fontSize=7.2, leading=9.4,
    )
    cell_label = ParagraphStyle(
        "ToxiCellLabel", parent=body, fontSize=7.6, leading=9.6, textColor=INK,
    )
    cell_value = ParagraphStyle(
        "ToxiCellValue", parent=body, fontSize=7.6, leading=9.6, textColor=INK,
    )
    card_title = ParagraphStyle(
        "ToxiCardTitle", parent=body, fontSize=9.4, leading=12, textColor=INK,
        spaceBefore=3, spaceAfter=1,
    )
    table_head = ParagraphStyle(
        "ToxiTableHead", parent=cell_label, fontSize=7.4, leading=9.2, textColor=TEAL,
    )

    story: list[Any] = [
        Paragraph("TOXISHIELD <font color='#0e8b83'>/</font> Chemical Exposure Investigation", title),
        Paragraph("Exposure investigation report · Decision-support only · Not a medical diagnosis", eyebrow),
        Spacer(1, 3 * mm),
    ]

    incident = report.get("incident", {})
    incident_id = str(incident.get("id", "Not available"))
    short_id = incident_id[:8].upper()
    triage = report.get("triage", {})
    context = report.get("reported_context", {})
    evidence = report.get("evidence", [])
    chemicals = report.get("suspected_chemicals", [])
    vision = report.get("image_analysis", {})
    label_reading = report.get("label_text_reading", {})
    first_aid = report.get("first_aid", [])
    ai_verification = report.get("ai_verification", {})

    emergency_action = _plain(triage.get("action", ""))
    if triage.get("level") == "Emergency":
        story.append(Paragraph(
            f"<b>EMERGENCY:</b> {escape(emergency_action)} Do not wait for this report to finish before seeking help.",
            body,
        ))
    elif emergency_action:
        story.append(Paragraph(f"<b>Action:</b> {escape(emergency_action)}", body))
    story.append(Paragraph(
        "<b>Reminder:</b> If anyone has trouble breathing, is unconscious, or is having a seizure, "
        "call your local emergency number now.", small,
    ))
    story.append(Spacer(1, 2 * mm))

    # --- 01. Incident and exposure ---
    _section(story, section, "01. Incident and exposure summary")
    _kv_table(story, [
        ("Report number", short_id),
        ("Case status", triage.get("level", "Not assessed")),
        ("Timestamp (UTC)", str(incident.get("created_at", "Not available"))[:19].replace("T", " ")),
        ("Exposure route", context.get("exposure_route") or "Not provided"),
        ("Exposure duration", context.get("exposure_duration") or "Not provided"),
        ("Symptoms", context.get("symptoms") or "Not provided"),
        ("Additional information", context.get("additional_information") or "Not provided"),
        ("Reported location", context.get("location") or "Not provided"),
        ("Evidence files", f"{len(evidence)} file(s)"),
    ], body, small)

    # --- 02. Uploaded evidence ---
    _section(story, section, "02. Uploaded evidence")
    if evidence_items:
        evidence_cards = []
        for item in evidence_items[:4]:
            try:
                image = _flowable_from_bytes(
                    item.get("data", b""), width=78 * mm, height=55 * mm,
                )
            except Exception:
                image = Paragraph("Image could not be embedded.", small)
            evidence_cards.append([
                Paragraph(f"<b>{_esc(item.get('role', 'Evidence'), 70)}</b>", body),
                Paragraph(_esc(item.get("filename", ""), 80), small),
                image,
                Paragraph(f"{_esc(item.get('mime_type', ''))} · {_esc(item.get('sha256', ''), 24)}…", small),
            ])
        rows = []
        for index in range(0, len(evidence_cards), 2):
            rows.append([
                evidence_cards[index],
                evidence_cards[index + 1] if index + 1 < len(evidence_cards) else "",
            ])
        gallery = Table(rows, colWidths=[88 * mm, 88 * mm], hAlign="LEFT")
        gallery.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), PALE),
            ("GRID", (0, 0), (-1, -1), 0.3, LINE),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(gallery)
        if len(evidence_items) > 4:
            story.append(Paragraph(
                f"{len(evidence_items) - 4} additional uploaded file(s) are stored in the report JSON.",
                small,
            ))
    else:
        story.append(Paragraph("No uploaded evidence files are attached.", small))
    story.append(Spacer(1, 2 * mm))

    # --- 03. Extracted label / injury information ---
    _section(story, section, "03. Extracted information")
    brand = ", ".join(label_reading.get("brand_candidates", [])) or ""
    product_name = ", ".join(label_reading.get("product_name_candidates", [])) or ""
    container = ""
    ocr_text = ""
    ingredients = label_reading.get("ingredients_text") or ""
    skin_findings = ""
    for obs in vision.get("observations", []):
        if not isinstance(obs, dict):
            continue
        role = obs.get("image_role", "")
        detected = obs.get("detected_role") or obs.get("image_type", "")
        category = _image_role_category_local(role) or _image_role_category_local(detected)
        if category == "product_label":
            brand = brand or obs.get("brand") or ""
            product_name = product_name or obs.get("product_name") or ""
            container = obs.get("visible_details") or ""
            ocr_text = obs.get("legible_text") or ""
            ingredients = ingredients or obs.get("ingredients_text") or ""
        elif category == "affected_area":
            skin_findings = obs.get("visible_details") or ""
    _kv_table(story, [
        ("Brand / product", " · ".join(part for part in (brand, product_name) if part) or "Not identified"),
        ("Container / visible details", container or "Not identified"),
        ("Ingredient panel", ingredients or "Not successfully extracted"),
        ("Affected-area observation", skin_findings or "No affected-area findings returned"),
        ("Legible label text", ocr_text or "No legible text returned"),
        ("Reading status", label_reading.get("status", "not available")),
    ], body, small, value_limit=320)

    # --- 04. Chemical candidates (compact table) ---
    _section(story, section, "04. Chemical candidates")
    if not chemicals:
        story.append(Paragraph(
            "No chemical identity could be supported from legible product-label or source text.", body,
        ))
    else:
        story.append(Paragraph(
            "Candidate identities come from legible label text or cited product sources; they are "
            "not inferred from injury appearance. Verify against the original product label.", small,
        ))
        story.append(Spacer(1, 1 * mm))
        affected_items = [
            item for item in evidence_items
            if isinstance(item, dict) and _is_affected_role(item.get("role"))
        ]
        if affected_items:
            try:
                affected_image = _flowable_from_bytes(
                    affected_items[0].get("data", b""), width=52 * mm, height=40 * mm,
                )
                story.append(Paragraph("<b>Uploaded affected-area photo (compare with reference images below)</b>", small))
                story.append(Spacer(1, 1 * mm))
                story.append(affected_image)
                story.append(Paragraph(
                    _esc(affected_items[0].get("filename", "uploaded image"), 80), small,
                ))
                story.append(Spacer(1, 2 * mm))
            except Exception:
                pass
        header = ["Candidate", "CAS", "Formula", "GHS / hazard", "Evidence match"]
        rows = [header]
        for index, chemical in enumerate(chemicals[:5], start=1):
            rows.append([
                _candidate_label(chemical, index),
                _clean_field(chemical.get("cas_number"), 24),
                _clean_field(chemical.get("molecular_formula"), 28),
                _clean_field(chemical.get("ghs_classification") or chemical.get("ghs_status"), 46),
                "Stronger product match" if index == 1 else "Possible ingredient",
            ])
        rendered = [
            [
                Paragraph(f"<b>{_esc(cell, 70 if col == 0 else 46)}</b>", table_head if row_index == 0 else cell_value)
                for col, cell in enumerate(row)
            ]
            for row_index, row in enumerate(rows)
        ]
        table = Table(
            rendered,
            colWidths=[40 * mm, 24 * mm, 26 * mm, 46 * mm, 44 * mm],
            repeatRows=1,
            hAlign="LEFT",
        )
        table.setStyle(_table_style())
        story.append(table)
        story.append(Spacer(1, 3 * mm))

        # Candidate profiles: structure + general web image + concise facts
        seen_reference_urls: set[str] = set()
        for index, chemical in enumerate(chemicals[:5], start=1):
            story.append(Paragraph(
                f"Candidate {index}: {_esc(chemical.get('query', 'Unidentified candidate'), 90)}", card_title,
            ))
            source_label = "Stronger product-related candidate" if index == 1 else "Secondary candidate"
            story.append(Paragraph(_esc(source_label), small))
            story.append(Spacer(1, 1 * mm))

            visual_cells = []
            structure = _structure_flowable(chemical, width=27 * mm, height=27 * mm)
            if structure is not None:
                visual_cells.append([Paragraph("<b>Structure</b>", small), structure])
            effect_payload = chemical.get("chemical_effect_images")
            if not isinstance(effect_payload, dict):
                effect_payload = {}
            raw_general_images = effect_payload.get("chemical_images", [])
            general_images = (
                [
                    image for image in raw_general_images
                    if isinstance(image, dict) and image.get("url")
                ]
                if isinstance(raw_general_images, list)
                else []
            )
            for general_image in general_images:
                general_flowable = _remote_image_flowable(
                    str(general_image["url"]), width=27 * mm, height=27 * mm,
                )
                if general_flowable is not None:
                    visual_cells.append([
                        Paragraph("<b>Web image</b>", small),
                        general_flowable,
                    ])
                    break
            if visual_cells:
                visuals = Table(
                    [visual_cells],
                    colWidths=[31 * mm] * len(visual_cells),
                    hAlign="LEFT",
                )
                visuals.setStyle(TableStyle([
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 2),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                    ("TOPPADDING", (0, 0), (-1, -1), 1),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
                ]))
                story.append(visuals)
                story.append(Spacer(1, 1 * mm))

            facts = [
                ("Name", chemical.get("query") or "Unidentified candidate"),
                ("CAS", _clean_field(chemical.get("cas_number"), 30)),
                ("Formula", _clean_field(chemical.get("molecular_formula"), 40)),
                ("Molecular weight", _clean_field(chemical.get("molecular_weight"), 24)),
                ("Family", _clean_field(chemical.get("chemical_family"), 60)),
                ("GHS", _clean_field(chemical.get("ghs_classification") or chemical.get("ghs_status"), 150)),
                ("Exposure routes", _clean_field(chemical.get("exposure_routes"), 110)),
                ("Target organs", _clean_field(chemical.get("target_organs"), 110)),
                ("Evidence source", _clean_field(chemical.get("evidence_source"), 140)),
            ]
            story.append(_compact_facts_table(facts, cell_label, cell_value))
            detailed_present = any(
                _clean_field(chemical.get(field), 1000) != "Not established"
                for field in (
                    "acute_effects_by_route", "chronic_effects",
                    "key_toxicological_data", "exposure_limits",
                )
            )
            key_notes = [
                ("Mechanism of toxicity", _clean_field(chemical.get("mechanism"), 560)),
            ]
            if detailed_present:
                key_notes.extend([
                    ("Acute effects by route", _clean_field(chemical.get("acute_effects_by_route"), 760)),
                    ("Chronic effects", _clean_field(chemical.get("chronic_effects"), 560)),
                    ("Carcinogenicity", _clean_field(chemical.get("carcinogenicity"), 220)),
                    ("Reproductive toxicity", _clean_field(chemical.get("reproductive_toxicity"), 220)),
                    ("Key toxicological data", _clean_field(chemical.get("key_toxicological_data"), 460)),
                    ("Exposure limits", _clean_field(chemical.get("exposure_limits"), 460)),
                    ("Incompatibilities", _clean_field(chemical.get("incompatibilities"), 320)),
                ])
            else:
                key_notes.extend([
                    ("Toxicology", _clean_field(chemical.get("toxicology"), 460)),
                    ("Acute / chronic effects", _clean_field(chemical.get("acute_chronic_effects"), 380)),
                    ("Exposure limits", _clean_field(chemical.get("exposure_limits"), 460)),
                    ("Incompatibilities", _clean_field(chemical.get("incompatibilities"), 320)),
                ])
            notes = [
                (label, value) for label, value in key_notes
                if value and value not in {"Not provided", "Not established"}
            ]
            if notes:
                story.append(Spacer(1, 1 * mm))
                for label, value in notes:
                    parts = [part.strip() for part in value.split(" | ") if part.strip()]
                    if len(parts) == 1:
                        story.append(Paragraph(
                            f"<b>{escape(label)}:</b> {escape(parts[0])}", small,
                        ))
                    else:
                        story.append(Paragraph(f"<b>{escape(label)}:</b>", small))
                        for part in parts[:14]:
                            story.append(Paragraph(f"• {escape(part)}", small))

            raw_effect_images = effect_payload.get("images", [])
            effect_images = (
                [image for image in raw_effect_images if isinstance(image, dict)]
                if isinstance(raw_effect_images, list)
                else []
            )
            shown = 0
            for image in effect_images:
                url = str(image.get("url") or "")
                if not url or url in seen_reference_urls:
                    continue
                flowable = _remote_image_flowable(url, width=52 * mm, height=38 * mm)
                if flowable is None:
                    continue
                seen_reference_urls.add(url)
                description = _esc(image.get("description"), 100)
                story.append(Spacer(1, 1 * mm))
                story.append(flowable)
                if description:
                    story.append(Paragraph(f"Reference effect image (illustrative): {description}", small))
                shown += 1
                if shown >= 2:
                    break
            story.append(Spacer(1, 2 * mm))

    # --- 05. Immediate actions and verification ---
    _section(story, section, "05. Immediate actions and verification")
    if first_aid:
        for line in first_aid[:5]:
            story.append(Paragraph(f"• {_esc(line, 220)}", body))
        story.append(Spacer(1, 1 * mm))
    if ai_verification:
        status = _plain(ai_verification.get("status", "not available"))
        provider = _plain(ai_verification.get("provider", "none"))
        story.append(Paragraph(
            f"<b>AI verification:</b> {escape(status)} (provider: {escape(provider)})", small,
        ))
        for note in (ai_verification.get("notes") or [])[:3]:
            story.append(Paragraph(f"• {_esc(note, 180)}", small))
    limitations = report.get("evidence_limitations", [])[:5]
    if limitations:
        story.append(Paragraph("<b>Important limitations</b>", small))
        for line in limitations:
            story.append(Paragraph(f"• {_esc(line, 190)}", small))
    story.append(Spacer(1, 2 * mm))

    # --- 06. Sources and integrity ---
    _section(story, section, "06. Sources and integrity")
    seen_urls: set[str] = set()
    source_items = []
    for source in report.get("sources", []):
        url = str(source.get("url") or "")
        if not url.startswith(("http://", "https://")) or url in seen_urls:
            continue
        seen_urls.add(url)
        source_items.append(source)
        if len(source_items) >= 7:
            break
    if source_items:
        for index, source in enumerate(source_items, start=1):
            url = str(source.get("url"))
            title = _esc(source.get("title") or url, 85)
            story.append(Paragraph(
                f"{index}. {title} · <link href='{escape(url, quote=True)}' color='#0e8b83'>{_esc(url, 70)}</link>",
                small,
            ))
    else:
        story.append(Paragraph("No external sources were recorded.", small))
    story.append(Spacer(1, 1.5 * mm))
    story.append(Paragraph(
        f"<b>Report JSON SHA-256:</b> {escape(_short_hash(report.get('report_sha256', '')))} · "
        f"<b>Evidence files:</b> {len(evidence)} · Full hashes are in the report JSON.",
        small,
    ))
    story.append(Paragraph(
        "PDF SHA-256 is stored beside this file in the ToxiShield database; embedding it inside the "
        "PDF would change the PDF checksum.", small,
    ))

    document.build(story)
    return output.getvalue()


def _section(story: list[Any], style: ParagraphStyle, text: str) -> None:
    story.append(Paragraph(escape(text), style))


def _clean_field(value: Any, limit: int = 120) -> str:
    text = _plain(value, limit)
    if not text or is_placeholder_profile_value(text) or text.casefold().startswith((
        "not provided", "not retrieved", "not classified", "not available",
        "not established", "unknown", "none known",
    )):
        return "Not established"
    return text


def _candidate_label(chemical: dict[str, Any], index: int) -> str:
    name = _plain(chemical.get("query"), 60)
    return name or f"Unidentified candidate {index}"


def _kv_table(
    story: list[Any],
    rows: list[tuple[str, Any]],
    body: ParagraphStyle,
    small: ParagraphStyle,
    value_limit: int = 220,
) -> None:
    rendered = [
        [
            Paragraph(f"<b>{escape(str(label))}</b>", body),
            Paragraph(_esc(value, value_limit), body),
        ]
        for label, value in rows
    ]
    table = Table(rendered, colWidths=[42 * mm, 134 * mm], hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), PALE),
        ("GRID", (0, 0), (-1, -1), 0.3, LINE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    story.append(table)
    story.append(Spacer(1, 2 * mm))


def _compact_facts_table(
    rows: list[tuple[str, str]],
    label_style: ParagraphStyle,
    value_style: ParagraphStyle,
) -> Table:
    rendered = [
        [
            Paragraph(f"<b>{escape(label)}</b>", label_style),
            Paragraph(_esc(value, 160), value_style),
        ]
        for label, value in rows
    ]
    table = Table(rendered, colWidths=[31 * mm, 114 * mm], hAlign="LEFT")
    table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEBELOW", (0, 0), (-1, -2), 0.25, LINE),
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2),
        ("TOPPADDING", (0, 0), (-1, -1), 1.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
    ]))
    return table


def _table_style() -> TableStyle:
    return TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PALE),
        ("GRID", (0, 0), (-1, -1), 0.3, LINE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ])


def _as_jpeg(data: bytes) -> bytes:
    with PILImage.open(BytesIO(data)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((1400, 1400))
        output = BytesIO()
        image.save(output, format="JPEG", quality=82, optimize=True)
        return output.getvalue()


def _flowable_from_bytes(data: bytes, width: float, height: float) -> Image:
    jpeg = _as_jpeg(data)
    with PILImage.open(BytesIO(jpeg)) as source:
        ratio = min(width / source.width, height / source.height)
        final_width = max(1, source.width * ratio)
        final_height = max(1, source.height * ratio)
    image = Image(BytesIO(jpeg), width=final_width, height=final_height)
    image.hAlign = "LEFT"
    return image


def _structure_flowable(chemical: dict[str, Any], width: float, height: float) -> Any | None:
    encoded = str(chemical.get("structure_image_base64") or "")
    if encoded:
        try:
            raw = base64.b64decode(encoded, validate=True)
            if raw.startswith(b"\x89PNG") and is_valid_image_bytes(raw):
                return _flowable_from_bytes(raw, width=width, height=height)
        except (binascii.Error, OSError, ValueError):
            _LOGGER.warning("Omitting invalid stored chemical structure image.")
    url = str(chemical.get("structure_image_url") or "")
    if url:
        flowable = _remote_image_flowable(url, width=width, height=height)
        if flowable is not None:
            return flowable
    return None


def _remote_image_flowable(url: str, width: float, height: float) -> Any | None:
    content = load_remote_image_bytes(url)
    if content is None:
        return None
    try:
        return _flowable_from_bytes(content, width=width, height=height)
    except (OSError, ValueError, TypeError) as error:
        _LOGGER.warning("Omitting unreadable report image: %s", error)
        return None
