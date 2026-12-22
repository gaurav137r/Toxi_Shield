import hmac
import json
import logging
import math
import sqlite3
from io import BytesIO
from html import escape
from typing import Any

import requests
import streamlit as st
from PIL import Image as PILImage, ImageOps

from toxishield.chemistry import is_placeholder_profile_value
from toxishield.config import Settings
from toxishield.images import is_valid_image_bytes, load_remote_image_bytes
from toxishield.pipeline import run_investigation
from toxishield.storage import ReportStore


_LOGGER = logging.getLogger(__name__)


st.set_page_config(
    page_title="ToxiShield",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

_CURRENT_LOCATION_COMPONENT = st.components.v2.component(
    "toxishield_auto_location",
    html="<div></div>",
    js='''
const requestedComponents = new WeakSet()

export default function (component) {
  const { data, parentElement, setStateValue } = component
  const location = data?.location ?? { status: "idle" }
  if (!data?.request) {
    requestedComponents.delete(parentElement)
    return
  }
  if (requestedComponents.has(parentElement)) return
  requestedComponents.add(parentElement)
  if (location.status !== "loading") {
    if (!navigator.geolocation) {
      setStateValue("location", {
        status: "error",
        message: "This browser does not support location access."
      })
      return
    }
    setStateValue("location", { status: "loading", message: "Fetching current location…" })
    navigator.geolocation.getCurrentPosition(
      (position) => setStateValue("location", {
        status: "success",
        latitude: position.coords.latitude,
        longitude: position.coords.longitude,
        accuracy: position.coords.accuracy
      }),
      (error) => {
        const messages = {
          1: "Location permission was denied. Allow location access in browser site settings.",
          2: "Your device could not determine a location. Check device location services and try again.",
          3: "The location request timed out. Try again."
        }
        setStateValue("location", {
          status: "error",
          error_code: error.code,
          message: messages[error.code] ?? "The browser could not provide your location."
        })
      },
      { enableHighAccuracy: false, timeout: 10000, maximumAge: 60000 }
    )
  }
}
''',
)


@st.cache_resource
def get_store(database_path: str) -> ReportStore:
    return ReportStore(database_path)


_FLOW_STEPS = ("Exposure details", "Review & analysis", "Report")


def _render_flow_step(active_step: int) -> None:
    st.progress(
        active_step / len(_FLOW_STEPS),
        text=f"Step {active_step} of {len(_FLOW_STEPS)} · {_FLOW_STEPS[active_step - 1]}",
    )
    st.caption("Exposure details  →  Review and analysis  →  Final report")


def _inject_styles() -> None:
    st.html("""
        <style>
        .st-key-report-content {
            max-width: 100%;
        }
        .st-key-report-content p,
        .st-key-report-content li,
        .st-key-report-content a,
        .st-key-report-content code,
        .st-key-report-content h1,
        .st-key-report-content h2,
        .st-key-report-content h3,
        .st-key-report-content h4 {
            overflow-wrap: anywhere;
            word-break: normal;
        }
        .st-key-report-content pre {
            max-width: 100%;
            white-space: pre-wrap;
            overflow-wrap: anywhere;
        }
        .st-key-report-content img {
            max-width: 100%;
            height: auto;
        }
        .toxishield-chemical-table {
            width: 100%;
            max-width: 100%;
            table-layout: fixed;
        }
        .toxishield-chemical-table td {
            box-sizing: border-box;
            min-width: 0;
            padding: 0.55rem 0.6rem;
            vertical-align: top;
            white-space: normal;
            overflow-wrap: anywhere;
            word-break: normal;
        }
        </style>
    """)


_TASK_ORDER = [
    ("validate", "Validate uploads and compute evidence hashes"),
    ("vision", "Analyze images and reverse image search"),
    ("label", "Extract label text and research ingredients"),
    ("chemicals", "Look up chemical candidates in PubChem"),
    ("incidents", "Search incident history and nearby facilities"),
    ("save", "Assess severity and save report"),
]


def _render_tasks(container: Any, statuses: dict[str, dict[str, str]]) -> None:
    lines = []
    icons = {"done": "✅", "running": "⏳", "error": "❌", "pending": "•"}
    for key, label in _TASK_ORDER:
        state = statuses.get(key, {"status": "pending", "message": ""})
        status = state.get("status", "pending")
        message = state.get("message", "")
        icon = icons.get(status, "•")
        lines.append(f"- {icon} **{label}**" + (f" — {message}" if message else ""))
    container.markdown("\n".join(lines))


def _normalize_api_error(error_str: Any) -> str:
    """Normalize provider error messages into user-friendly text."""
    if not error_str:
        return ""
    text = str(error_str)
    lowered = text.lower()
    if "cannot read" in lowered and "clipboard" in lowered:
        return (
            "The configured image model rejected the image input. Check that the uploaded "
            "file is a valid JPEG/PNG/WEBP image, or configure an image-capable Gemini model "
            "and a working API key."
        )
    if "403" in text or "forbidden" in lowered:
        return (
            "An external provider rejected the request (403 Forbidden). Check that the API key "
            "is valid, the API is enabled for the project, and billing/quota is available. "
            "Free-stack fallbacks (OpenStreetMap/Overpass and browser geolocation) remain available."
        )
    if "401" in text or "unauthorized" in lowered:
        return (
            "An external provider rejected the API key (401 Unauthorized). Verify the key in "
            "your .env file. Free-stack fallbacks remain available."
        )
    if "503" in text or "service unavailable" in lowered:
        return (
            "An external provider was temporarily unavailable (503 Service Unavailable). "
            "ToxiShield retries and falls back to other configured providers; try again if it persists."
        )
    if "model_not_found" in lowered or "does not exist" in lowered or "404" in text:
        return (
            "A configured model is not available on this API account. Update the model name "
            "in your settings, or ToxiShield will try fallback models."
        )
    if "not configured" in lowered or "set " in lowered and "api_key" in lowered:
        return text
    return text


def _image_thumbnail(data: bytes) -> PILImage.Image:
    with PILImage.open(BytesIO(data)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((960, 720))
        canvas = PILImage.new("RGB", (960, 720), "#e9efed")
        canvas.paste(image, ((960 - image.width) // 2, (720 - image.height) // 2))
        return canvas


def _location_coordinates(location: Any) -> tuple[float, float] | None:
    if not isinstance(location, dict):
        return None
    try:
        latitude = float(location["latitude"])
        longitude = float(location["longitude"])
    except (KeyError, TypeError, ValueError):
        return None
    if (
        not math.isfinite(latitude)
        or not math.isfinite(longitude)
        or not -90 <= latitude <= 90
        or not -180 <= longitude <= 180
    ):
        return None
    return latitude, longitude


def _request_current_location() -> None:
    """Trigger a fresh browser geolocation request on the next run."""
    st.session_state["_request_current_location"] = True
    st.session_state["toxishield_auto_location"] = {"location": {"status": "idle"}}


@st.cache_data(ttl=3600, show_spinner=False)
def _reverse_geocode(latitude: float, longitude: float, contact_email: str) -> str:
    """Resolve coordinates to a human-readable address using free OpenStreetMap Nominatim."""
    headers = {"User-Agent": "ToxiShield local investigation app"}
    if contact_email:
        headers["User-Agent"] = f"ToxiShield/1.0 ({contact_email})"
    try:
        response = requests.get(
            "https://nominatim.openstreetmap.org/reverse",
            params={"lat": latitude, "lon": longitude, "format": "jsonv2", "zoom": 18, "addressdetails": 1},
            headers=headers,
            timeout=6,
        )
        response.raise_for_status()
        data = response.json()
        return str(data.get("display_name") or "").strip()
    except Exception:
        return ""


def _format_location_summary(location_result: dict[str, Any]) -> str:
    coordinates = _location_coordinates(location_result)
    if not coordinates:
        return ""
    latitude, longitude = coordinates
    address = location_result.get("address") or ""
    lines = [f"Location Geo: {latitude:.6f}, {longitude:.6f}"]
    if address:
        lines.append(f"Address: {address}")
    return "\n".join(lines)


def _current_location() -> dict[str, Any]:
    key = "toxishield_auto_location"
    request_location = st.session_state.pop("_request_current_location", False)
    component_state = st.session_state.get(key, {})
    location = (
        component_state.get("location", {"status": "idle"})
        if isinstance(component_state, dict)
        else {"status": "idle"}
    )
    if not isinstance(location, dict):
        location = {"status": "idle"}
    request = bool(request_location) or location.get("status") in ("idle", "loading")
    _CURRENT_LOCATION_COMPONENT(
        key=key,
        data={"location": location, "request": request},
        on_location_change=lambda: None,
    )
    if location.get("status") == "success":
        coordinates = _location_coordinates(location)
        if coordinates and not location.get("address"):
            address = _reverse_geocode(
                coordinates[0],
                coordinates[1],
                str(st.session_state.get("_osm_contact_email", "")),
            )
            location = {**location, "address": address}
    return location


def _location_source_info(location_result: dict[str, Any] | None = None) -> str:
    """Return text describing which location/geocoding source is active."""
    status = (location_result or {}).get("status", "idle")
    lines = [
        "📍 **Location stack (free, no API key):** Browser `navigator.geolocation` for device "
        "location + OpenStreetMap Nominatim for the street address (reverse geocoding).",
    ]
    if status == "success":
        lines.append(
            "**Active source:** Browser geolocation ✅ · OpenStreetMap Nominatim address lookup "
            "(if an address is shown above). Nearby facilities use the free OSM/Overpass stack "
            "when no Google Maps key is configured."
        )
    else:
        lines.append(
            "If location fails, allow permission in your browser's site settings (the lock icon in "
            "the address bar). Localhost is supported; deployed sites require HTTPS."
        )
    return "\n\n".join(lines)





def _location_troubleshooting(location_result: dict[str, Any]) -> str:
    """Return troubleshooting text based on the current location status."""
    status = location_result.get("status", "idle")
    if status == "success":
        accuracy = location_result.get("accuracy")
        coordinates = _location_coordinates(location_result)
        parts = ["✅ Location fetched"]
        if isinstance(accuracy, (int, float)) and math.isfinite(accuracy) and accuracy >= 0:
            parts[0] += f" (accuracy about ±{float(accuracy):.0f} m)"
        if coordinates:
            parts.append(f"Location Geo: {coordinates[0]:.6f}, {coordinates[1]:.6f}")
        address = str(location_result.get("address") or "").strip()
        if address:
            parts.append(f"Address: {address}")
        elif coordinates:
            parts.append("Address: not available (OpenStreetMap Nominatim lookup failed or offline)")
        return "\n\n".join(parts)
    elif status == "error":
        error_code = location_result.get("error_code", 0)
        messages = {
            1: "🔒 Location permission was denied. Allow location access in your browser's site settings, then select Use current location.",
            2: "📱 Your device could not determine a location. Enable device location services and check for a GPS or network signal.",
            3: "⏰ The location request timed out. Select Use current location to try again.",
        }
        return messages.get(error_code, "🌎 The browser could not provide your location.")
    elif status == "loading":
        return "🔍 Fetching current location… (browser permission prompt may appear)"
    else:
        return "📡 Select Use current location to request your device location."


def _home_page(settings: Settings, store: ReportStore) -> None:
    st.session_state["_osm_contact_email"] = settings.osm_contact_email
    _render_flow_step(1)
    with st.container(border=True):
        st.caption("Evidence-led exposure investigation")
        st.title("Start an exposure report", icon=":material/shield:")
        st.write(
            "Add product or affected-area photos and record what happened. "
            "ToxiShield organizes evidence and references; it does not diagnose."
        )

    saved_reports = store.list_reports()
    if saved_reports:
        with st.container(horizontal=True, wrap=True, vertical_alignment="center"):
            st.caption(f"{len(saved_reports)} report(s) saved on this device.")
            if st.button(
                "Browse saved reports",
                icon=":material/folder_open:",
                key="browse_saved_reports",
            ):
                st.session_state["page"] = "Report"
                st.rerun()

    st.error(
        "If anyone has trouble breathing, is unconscious, or is having a seizure, call your local "
        "emergency number now. Do not wait for this tool."
    )

    location_coordinates = None

    with st.container(border=True):
        st.subheader("1. Add evidence")
        st.caption("Upload from your gallery or take a live picture. Camera access is only requested when you choose to take a photo.")
        product_column, affected_column = st.columns(2)
        product_images = []
        affected_images = []
        with product_column:
            products = st.file_uploader(
                "Product or label photo",
                type=["jpg", "jpeg", "png", "webp"],
                help=f"Max {settings.max_upload_mb} MB. Check any extracted text against the original label.",
                key="product_upload",
                accept_multiple_files=True,
            )
            use_camera_product = st.checkbox(
                "Take live product photo",
                key="use_camera_product",
                help="Check this to request camera access and capture a live picture of the product label.",
            )
            if use_camera_product:
                camera_product = st.camera_input(
                    "Take product photo",
                    key="camera_product_upload",
                    help="Allow camera access to capture a live picture of the product label.",
                )
            else:
                camera_product = None
            product_images = list(products) if products else []
            if camera_product is not None:
                product_images.append(camera_product)
            if product_images:
                preview_html = '<div style="display: flex; flex-wrap: wrap; gap: 1rem; align-items: flex-start;">'
                for product in product_images:
                    import base64
                    thumb = _image_thumbnail(product.getvalue())
                    buf = BytesIO()
                    thumb.save(buf, format="PNG")
                    b64 = base64.b64encode(buf.getvalue()).decode()
                    preview_html += f'''
                    <div style="flex: 0 0 auto; text-align: center;">
                        <img src="data:image/png;base64,{b64}" style="width: 316px; height: auto; border-radius: 8px;" alt="Preview of the uploaded product or label photo"/>
                        <div style="font-size: 0.8rem; color: #9aaab6; margin-top: 0.25rem;">{getattr(product, 'name', 'camera_photo.png')}</div>
                    </div>'''
                preview_html += '</div>'
                st.markdown(preview_html, unsafe_allow_html=True)
        with affected_column:
            affecteds = st.file_uploader(
                "Affected material or surface photo",
                type=["jpg", "jpeg", "png", "webp"],
                help=f"Max {settings.max_upload_mb} MB. Avoid faces and identifying details.",
                key="affected_upload",
                accept_multiple_files=True,
            )
            use_camera_affected = st.checkbox(
                "Take live affected-area photo",
                key="use_camera_affected",
                help="Check this to request camera access and capture a live picture of the affected area.",
            )
            if use_camera_affected:
                camera_affected = st.camera_input(
                    "Take affected-area photo",
                    key="camera_affected_upload",
                    help="Allow camera access to capture a live picture of the affected area.",
                )
            else:
                camera_affected = None
            affected_images = list(affecteds) if affecteds else []
            if camera_affected is not None:
                affected_images.append(camera_affected)
            if affected_images:
                preview_html = '<div style="display: flex; flex-wrap: wrap; gap: 1rem; align-items: flex-start;">'
                for affected in affected_images:
                    import base64
                    thumb = _image_thumbnail(affected.getvalue())
                    buf = BytesIO()
                    thumb.save(buf, format="PNG")
                    b64 = base64.b64encode(buf.getvalue()).decode()
                    preview_html += f'''
                    <div style="flex: 0 0 auto; text-align: center;">
                        <img src="data:image/png;base64,{b64}" style="width: 316px; height: auto; border-radius: 8px;" alt="Preview of the uploaded affected-area photo"/>
                        <div style="font-size: 0.8rem; color: #9aaab6; margin-top: 0.25rem;">{getattr(affected, 'name', 'camera_photo.png')}</div>
                    </div>'''
                preview_html += '</div>'
                st.markdown(preview_html, unsafe_allow_html=True)

    with st.form("investigation_form", clear_on_submit=False):
        st.subheader("Exposure context")
        route_column, duration_column = st.columns(2)
        with route_column:
            route = st.selectbox(
                "Exposure route",
                ["Unknown", "Skin", "Eyes", "Inhalation", "Ingestion"],
            )
        with duration_column:
            duration = st.selectbox(
                "Duration / approximate time",
                [
                    "Unknown / not sure",
                    "Under 5 minutes",
                    "5–15 minutes",
                    "15–60 minutes",
                    "1–4 hours",
                    "More than 4 hours",
                    "Ongoing / repeated exposure",
                    "Approximate / other (describe below)",
                ],
            )
        symptoms = st.multiselect(
            "Symptoms observed",
            [
                "Difficulty breathing",
                "Shortness of breath",
                "Unconscious or unresponsive",
                "Seizure or convulsion",
                "Severe chest pain",
                "Collapse",
                "Cough",
                "Eye irritation",
                "Skin irritation or rash",
                "Nausea",
                "Vomiting",
                "Dizziness",
                "Confusion",
                "Headache",
                "Other / not listed",
            ],
            help="Choose all that apply. Leave blank if no symptoms have been observed.",
        )
        additional_information = st.text_area(
            "Additional information",
            placeholder="Optional details about the exposure, product, timing, or symptoms.",
            height=120,
            max_chars=1000,
        )

        st.markdown("**External research and privacy**")
        st.caption(
            "Without consent, the app saves a **local-only report** with no external lookups. "
            "With consent, images are sent to Gemini and Google Cloud Vision for OCR/label reading, "
            "chemical candidates go to PubChem, ingredient sources are researched via Tavily, "
            "and nearby medical facilities are located via Google Maps/OpenStreetMap. "
            "External providers process data under their own privacy and retention policies; "
            "review those policies before consenting."
        )
        consent = st.checkbox(
            "I consent to sending the relevant data to the configured external providers.",
            value=False,
        )
        # Highlight which services will activate
        with st.expander("🔍 Which services require consent:"):
            st.markdown(
                "- **Gemini image analysis**: Visual label reading and product identification\n"
                "- **Google Cloud Vision OCR**: Document text extraction and reverse image search\n"
                "- **PubChem chemical lookup**: Compound properties and toxicity records\n"
                "- **Tavily search**: Product ingredient sources and effect images\n"
                "- **Google Maps/Places**: Nearby hospital/facility search using your location\n"
                "- **OpenStreetMap fallback**: Community hospital records (no key required)"
            )

        submitted = st.form_submit_button(
            "Continue to review",
            type="primary",
            width="stretch",
        )

    if submitted:
        uploads = []
        if product_images:
            for product in product_images:
                uploads.append(("Product / label", product.name, product.getvalue()))
        if affected_images:
            for affected in affected_images:
                uploads.append(("Affected material / surface", affected.name, affected.getvalue()))
        if not uploads:
            st.error("Upload at least one image to start an investigation.")
            return
        st.session_state["investigation_inputs"] = {
            "exposure_route": route,
            "exposure_duration": duration,
            "symptoms": "; ".join(symptoms),
            "additional_information": additional_information.strip(),
            "location": "Current device location" if location_coordinates else "",
            "location_coordinates": location_coordinates,
            "external_consent": consent,
        }
        st.session_state["investigation_uploads"] = uploads
        st.session_state["page"] = "Processing"
        st.session_state.pop("processing_started", None)
        st.session_state.pop("processing_status", None)
        st.rerun()


def _processing_page(settings: Settings, store: ReportStore) -> None:
    _render_flow_step(2)
    st.title("Review your submission")
    inputs = st.session_state.get("investigation_inputs")
    uploads = st.session_state.get("investigation_uploads")
    if not inputs or not uploads:
        st.info("Start an investigation from Home to begin processing.")
        if st.button("← Back to home"):
            st.session_state["page"] = "Home"
            st.rerun()
        return

    if not st.session_state.get("processing_started", False):
        st.write("Check the images and exposure details. Analysis starts only when you confirm below.")
        preview_html = '<div style="display: flex; flex-wrap: wrap; gap: 1rem; align-items: flex-start;">'
        for index, (role, filename, data) in enumerate(uploads):
            import base64
            thumb = _image_thumbnail(data)
            buf = BytesIO()
            thumb.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode()
            preview_html += f'''
            <div style="flex: 0 0 auto; text-align: center; border: 1px solid #21323d; border-radius: 8px; padding: 0.5rem;">
                <div style="font-weight: bold; font-size: 0.85rem;">{role}</div>
                <div style="font-size: 0.75rem; color: #9aaab6;">{filename}</div>
                <img src="data:image/png;base64,{b64}" style="width: 316px; height: auto; border-radius: 8px; margin-top: 0.5rem;" alt="Preview of {role.lower()} uploaded as {filename}"/>
            </div>'''
        preview_html += '</div>'
        st.markdown(preview_html, unsafe_allow_html=True)

        with st.container(border=True):
            st.subheader("Exposure details")
            st.write(f"**Route:** {inputs.get('exposure_route') or 'Not provided'}")
            st.write(f"**Duration:** {inputs.get('exposure_duration') or 'Not provided'}")
            st.write(f"**Symptoms:** {inputs.get('symptoms') or 'Not provided'}")
            if inputs.get("additional_information"):
                st.write(f"**Additional information:** {inputs['additional_information']}")
            if inputs.get("location"):
                st.write("**Location:** Current device location")
        if inputs.get("external_consent"):
            st.info("External research is enabled for this investigation.")
        else:
            st.info("External research is off. The report will use local processing only.")

        back_column, start_column = st.columns([1, 2], vertical_alignment="bottom")
        with back_column:
            if st.button("Edit details", width="stretch"):
                st.session_state["page"] = "Home"
                st.rerun()
        with start_column:
            if st.button("Start analysis", type="primary", width="stretch"):
                st.session_state["processing_started"] = True
                st.rerun()
        return



    # Display service health check before starting
    with st.expander("🔧 Service status at start", expanded=False):
        keys_ok = {
            "Gemini": bool(settings.gemini_api_key),
            "Google Cloud Vision": bool(settings.google_cloud_vision_api_key),
            "Google Maps/Places": bool(settings.google_maps_api_key),
            "Tavily": bool(settings.tavily_api_key),
        }
        missing = [k for k, v in keys_ok.items() if not v]
        all_ok = not missing
        if all_ok:
            st.success("All external services are configured.")
        else:
            labels = {
                "Gemini": "Google Gemini API",
                "Google Cloud Vision": "Google Cloud Vision API",
                "Google Maps/Places": "Google Maps / Places API",
                "Tavily": "Tavily Search API",
            }
            for key, ok in keys_ok.items():
                if ok:
                    st.success(f"{key}: ✅")
                else:
                    st.error(f"{key}: ❌ not configured")
            if missing:
                st.warning(f"Missing: {', '.join(missing)}")

    statuses = st.session_state.setdefault(
        "processing_status", {key: {"status": "pending", "message": ""} for key, _ in _TASK_ORDER}
    )

    task_container = st.empty()
    _render_tasks(task_container, statuses)

    def on_progress(key: str, status: str, message: str = "") -> None:
        statuses[key] = {"status": status, "message": message}
        _render_tasks(task_container, statuses)

    try:
        record = run_investigation(inputs, uploads, settings, store, progress=on_progress)
        st.session_state["current_record"] = record
        st.session_state.pop("investigation_inputs", None)
        st.session_state.pop("investigation_uploads", None)
        st.session_state.pop("processing_started", None)
        st.session_state.pop("processing_status", None)
        st.session_state["page"] = "Report"
        st.rerun()
    except (ValueError, sqlite3.Error) as error:
        _render_tasks(task_container, statuses)
        st.error(f"Investigation could not be saved: {error}")
        if st.button("Return to edit", width="stretch"):
            st.session_state["page"] = "Home"
            st.rerun()


def _short_hash(value: str) -> str:
    return (value[:12] + "…") if value else "unavailable"


def _display_value(value: Any) -> str:
    if isinstance(value, list):
        return "; ".join(str(item) for item in value if item)
    if value is None or value == "":
        return "Not provided"
    return str(value)


def _is_missing_display(value: Any) -> bool:
    if value is None:
        return True
    text = str(value).strip().casefold()
    return not text or text.startswith((
        "not provided",
        "not retrieved",
        "not classified",
        "not available",
        "—",
        "-",
    ))


def _render_report_evidence(
    record: dict[str, Any],
    label_reading: dict[str, Any],
    vision: dict[str, Any],
) -> None:
    st.subheader("Uploaded images")
    evidence = record.get("evidence", [])
    if not evidence:
        st.info("No uploaded images are stored with this report.")
    else:
        preview_html = '<div style="display: flex; flex-wrap: wrap; gap: 1rem; align-items: flex-start;">'
        for item in evidence:
            data = item.get("data")
            if data:
                import base64
                thumb = _image_thumbnail(data)
                buf = BytesIO()
                thumb.save(buf, format="PNG")
                b64 = base64.b64encode(buf.getvalue()).decode()
                preview_html += f'''
                <div style="flex: 0 0 auto; text-align: center; border: 1px solid #21323d; border-radius: 8px; padding: 0.5rem;">
                    <div style="font-weight: bold; font-size: 0.85rem;">{item.get('role', 'Evidence')}</div>
                    <div style="font-size: 0.75rem; color: #9aaab6;">{item.get('filename', '')}</div>
                    <img src="data:image/png;base64,{b64}" style="width: 316px; height: auto; border-radius: 8px; margin-top: 0.5rem;" alt="Preview of {item.get('role', 'uploaded evidence')}"/>
                </div>'''
        preview_html += '</div>'
        st.markdown(preview_html, unsafe_allow_html=True)

    st.subheader("Product label reading")
    with st.container(border=True):
        st.write(f"**Brand candidates:** {_display_value(label_reading.get('brand_candidates'))}")
        st.write(f"**Product candidates:** {_display_value(label_reading.get('product_name_candidates'))}")
        st.write(f"**Ingredient panel:** {label_reading.get('ingredients_text') or 'Not successfully extracted'}")
        st.caption(
            f"Reading status: {label_reading.get('status', 'not available')} · "
            f"{label_reading.get('method', 'image analysis')}"
        )
        if label_reading.get("text"):
            with st.expander("View extracted text", expanded=True):
                st.text(label_reading["text"])

    st.subheader("Image analysis")
    raw_observations = vision.get("observations", [])
    observations = (
        [item for item in raw_observations if isinstance(item, dict)]
        if isinstance(raw_observations, list)
        else []
    )
    if observations:
        for observation in observations:
            role = observation.get("image_role") or observation.get("detected_role") or "Image"
            with st.container(border=True):
                st.markdown(f"**{role}**")
                if observation.get("role_warning"):
                    st.warning(observation["role_warning"])
                for label, key in (
                    ("Visible details", "visible_details"),
                    ("Brand candidates", "brand"),
                    ("Product candidates", "product_name"),
                    ("Ingredient panel", "ingredients_text"),
                    ("Legible text", "legible_text"),
                ):
                    value = observation.get(key)
                    if value:
                        st.write(f"**{label}:** {_display_value(value)}")
    else:
        st.info(_normalize_api_error(vision.get("message")) or "External image analysis was not run.")

    st.subheader("Product search")
    product_search = label_reading.get("product_information_search", {})
    if not isinstance(product_search, dict):
        product_search = {}
    st.write(f"**Status:** {_display_value(product_search.get('status'))}")
    if product_search.get("message"):
        st.caption(product_search["message"])
    if product_search.get("query"):
        st.caption(f"Search: {product_search['query']}")

    raw_ingredient_candidates = product_search.get("ingredient_candidates", [])
    ingredient_candidates = (
        [item for item in raw_ingredient_candidates if isinstance(item, dict)]
        if isinstance(raw_ingredient_candidates, list)
        else []
    )
    if ingredient_candidates:
        for candidate in ingredient_candidates:
            with st.container(border=True):
                st.markdown(f"**Source-listed ingredient:** {candidate.get('name', 'Unknown')}")
                st.caption(candidate.get("evidence_excerpt", ""))
                if candidate.get("source_url"):
                    st.link_button(
                        candidate.get("source_title") or "Open ingredient source",
                        candidate["source_url"],
                    )
    else:
        raw_results = product_search.get("results", [])
        product_results = (
            [item for item in raw_results if isinstance(item, dict)]
            if isinstance(raw_results, list)
            else []
        )
        seen_urls = set()
        for source in product_results:
            url = source.get("url")
            if url and url not in seen_urls:
                seen_urls.add(url)
                with st.expander(source.get("title") or "Product search source", expanded=True):
                    st.write(source.get("excerpt", ""))
                    st.link_button("Open source", url)

    st.caption(
        "OCR, visual findings, and product matches are candidates. Verify them against the original "
        "images and product label."
    )




def _safe_dash(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, (list, tuple)):
        text = "; ".join(str(item) for item in value if item).strip()
    else:
        text = str(value).strip()
    if not text or text.casefold().startswith((
        "not provided", "not retrieved", "not classified", "not available",
        "not established", "not found", "not_found", "not configured", "unknown",
        "none known", "none identified",
    )):
        return "—"
    if is_placeholder_profile_value(text):
        return "—"
    return text


def _short_field(value: Any, limit: int = 90) -> str:
    text = _safe_dash(value).replace("\n", " ").replace("|", "/")
    if len(text) > limit:
        return text[: limit - 1].rstrip() + "…"
    return text


@st.cache_data(ttl=600, show_spinner=False)
def _load_report_image(url: str) -> bytes | None:
    return load_remote_image_bytes(url)


def _render_report_evidence_enhanced(
    record: dict[str, Any],
    label_reading: dict[str, Any],
    vision: dict[str, Any],
) -> None:
    st.subheader("Uploaded evidence")
    raw_evidence = record.get("evidence", [])
    evidence = (
        [item for item in raw_evidence if isinstance(item, dict)]
        if isinstance(raw_evidence, list)
        else []
    )
    displayable_evidence = []
    for item in evidence:
        data = item.get("data")
        if is_valid_image_bytes(data):
            displayable_evidence.append(item)
        elif data:
            _LOGGER.warning("Omitting unreadable uploaded evidence image from report.")
    if not displayable_evidence:
        if evidence:
            st.warning("Unreadable uploaded images were omitted from this report.")
        else:
            st.info("No uploaded images are stored with this report.")
    else:
        total_kb = sum(len(item["data"]) for item in displayable_evidence) / 1024
        st.caption(f"{len(displayable_evidence)} file(s) · {total_kb:.1f} KB total")
        image_grid = st.grid("auto", min_column_width=220, gap="small")
        for item in displayable_evidence:
            data = item.get("data")
            with image_grid.cell():
                with st.container(border=True):
                    role = _short_field(item.get("role"), 40)
                    filename = _short_field(item.get("filename"), 50)
                    st.image(
                        data,
                        width="stretch",
                        alt=f"{role} image attached to this exposure report",
                    )
                    st.caption(f"{role} · {filename}")
                    st.caption(
                        f"{_short_field(item.get('mime_type'), 30)} · "
                        f"{len(data) / 1024:.0f} KB"
                    )

    st.subheader("Product label reading")
    with st.container(border=True):
        st.markdown(f"**Brand:** {_short_field(label_reading.get('brand_candidates'))}")
        st.markdown(f"**Product:** {_short_field(label_reading.get('product_name_candidates'))}")
        st.markdown(f"**Ingredient panel:** {_short_field(label_reading.get('ingredients_text'), 300)}")
        st.caption(
            f"Reading status: {label_reading.get('status', 'not available')} · "
            f"{label_reading.get('method', 'image analysis')}"
        )
        if label_reading.get("text"):
            with st.expander("View extracted text", expanded=True):
                st.text(_short_field(label_reading["text"], 4000))

    st.subheader("Image analysis")
    observations = vision.get("observations", [])
    if observations:
        for observation in observations:
            if not isinstance(observation, dict):
                continue
            role = observation.get("image_role") or observation.get("detected_role") or "Image"
            with st.expander(f"{role}", expanded=True):
                if observation.get("role_warning"):
                    st.warning(observation["role_warning"])
                for label, key in (
                    ("Visible details", "visible_details"),
                    ("Brand", "brand"),
                    ("Product name", "product_name"),
                    ("Ingredients", "ingredients_text"),
                    ("Legible text", "legible_text"),
                ):
                    value = observation.get(key)
                    if value:
                        st.markdown(f"**{label}:** {_short_field(value, 500)}")
    else:
        st.info("External image analysis was not run.")


def _is_affected_role(value: Any) -> bool:
    role = str(value or "").casefold()
    return any(term in role for term in ("affected", "surface", "injury", "damage"))


def _render_candidate_findings_enhanced(
    report: dict[str, Any],
    chemicals: list[dict[str, Any]],
    incident_id: str,
    settings: Any,
    evidence_items: list[dict[str, Any]] | None = None,
) -> None:
    st.subheader("Chemical candidates")
    st.caption(
        "Candidates come from legible product-label text or cited sources. "
        "Identity and causation are not confirmed by image appearance."
    )
    if not chemicals:
        st.info("No chemical candidates could be supported from the available evidence.")
        return

    overview_grid = st.grid("auto", min_column_width=240, gap="small", border=True)
    for index, chemical in enumerate(chemicals[:5], start=1):
        ghs_value = chemical.get("ghs_classification")
        if _safe_dash(ghs_value) == "—":
            ghs_value = chemical.get("ghs_status")
        with overview_grid.cell():
            st.markdown(f"**Candidate {index}: {_short_field(chemical.get('query'), 55)}**")
            facts = [
                f"CAS: {_short_field(chemical.get('cas_number'), 24)}",
                f"Formula: {_short_field(chemical.get('molecular_formula'), 24)}",
                f"Hazard: {_short_field(ghs_value, 46)}",
            ]
            st.caption(" · ".join(facts))
            st.caption(
                "Stronger product match" if index == 1 else "Possible ingredient"
            )

    # Show the user's own affected-area image once as the comparison reference.
    affected_items = [
        item for item in (evidence_items or [])
        if (
            isinstance(item, dict)
            and is_valid_image_bytes(item.get("data"))
            and _is_affected_role(item.get("role"))
        )
    ]
    if not affected_items:
        affected_items = [
            item for item in (evidence_items or [])
            if isinstance(item, dict) and is_valid_image_bytes(item.get("data"))
        ][:1]
    if affected_items:
        st.markdown("**Your uploaded affected-area photo**")
        user_grid = st.grid("auto", min_column_width=200, gap="small")
        for item in affected_items[:2]:
            with user_grid.cell():
                with st.container(border=True):
                    st.image(
                        item["data"],
                        width="stretch",
                        alt="Uploaded photo of the affected material or surface",
                    )
                    st.caption(_short_field(item.get("role"), 40))
        st.caption(
            "Reference images below are illustrative web-search results; similar-looking effects "
            "are not proof that these chemicals caused the uploaded injury."
        )

    seen_images: set[str] = set()
    for index, chemical in enumerate(chemicals[:5], start=1):
        effect_payload = chemical.get("chemical_effect_images")
        if not isinstance(effect_payload, dict):
            effect_payload = {}
        raw_chemical_images = effect_payload.get("chemical_images", [])
        chemical_images = (
            [image for image in raw_chemical_images if isinstance(image, dict)]
            if isinstance(raw_chemical_images, list)
            else []
        )
        raw_effect_images = effect_payload.get("images", [])
        effect_images = (
            [image for image in raw_effect_images if isinstance(image, dict)]
            if isinstance(raw_effect_images, list)
            else []
        )
        general_images = [
            image for image in chemical_images if image.get("url")
        ]
        chemical_name = _safe_dash(chemical.get("query"))

        # Build a bordered HTML table for the chemical profile
        table_rows: list[str] = []
        def _add_row(label: str, value: Any) -> None:
            v = _safe_dash(value)
            if v == "—":
                return
            table_rows.append(
                f'<tr><td style="font-weight:600;width:38%;color:#afc1c8;">{escape(label)}</td>'
                f'<td style="color:#e9f0f4;">{escape(v)}</td></tr>'
            )

        _add_row("Name", chemical.get("query"))
        _add_row("CAS number", chemical.get("cas_number"))
        _add_row("Formula", chemical.get("molecular_formula"))
        _add_row("Family", chemical.get("chemical_family"))
        ghs_value = chemical.get("ghs_classification")
        if _safe_dash(ghs_value) == "—":
            ghs_value = chemical.get("ghs_status")
        _add_row("GHS / hazard classification", ghs_value)
        _add_row("Molecular weight", chemical.get("molecular_weight"))
        _add_row("Exposure routes", chemical.get("exposure_routes"))
        _add_row("Target organs", chemical.get("target_organs"))
        _add_row("Evidence source", chemical.get("evidence_source"))
        _add_row("Key hazard", chemical.get("ghs_status"))
        _add_row("Incompatibilities", chemical.get("incompatibilities"))

        toxicology_entries = [
            ("Mechanism of toxicity", chemical.get("mechanism")),
            ("Acute / chronic effects", chemical.get("acute_chronic_effects")),
            ("Exposure limits", chemical.get("exposure_limits")),
        ]
        for label, raw in toxicology_entries:
            v = _safe_dash(raw)
            if v == "—":
                continue
            parts = [part.strip() for part in v.split(" | ") if part.strip()]
            if len(parts) == 1:
                _add_row(label, parts[0])
            else:
                _add_row(label, "; ".join(parts[:6]))

        physical_image_data = None
        for image in [*chemical_images, *effect_images]:
            url = str(image.get("url") or "")
            if url and url not in seen_images:
                image_data = _load_report_image(url)
                if image_data is not None:
                    seen_images.add(url)
                    physical_image_data = image_data
                    break

        st.markdown(f"### Candidate {index}: {escape(chemical_name)}")
        st.caption(
            "Stronger product-related candidate" if index == 1 else "Possible ingredient"
        )

        with st.container(border=True):
            if physical_image_data is not None and table_rows:
                profile_grid = st.grid(2, min_column_width=320, gap="medium")
                with profile_grid.cell():
                    st.image(
                        physical_image_data,
                        caption=f"{chemical_name} — physical appearance (web reference)",
                        width=316,
                        alt=f"Web reference showing the physical appearance of {chemical_name}",
                    )
                with profile_grid.cell():
                    _render_chemical_table(table_rows)
            elif physical_image_data is not None:
                st.image(
                    physical_image_data,
                    caption=f"{chemical_name} — physical appearance (web reference)",
                    width=316,
                    alt=f"Web reference showing the physical appearance of {chemical_name}",
                )
            elif table_rows:
                _render_chemical_table(table_rows)
            if chemical.get("source_url"):
                st.link_button(
                    "Open primary source",
                    chemical["source_url"],
                    key=f"source_{incident_id}_{index}",
                )

        # Reference effect images in a responsive gallery.
        displayable_effect_images = []
        for image in [
            *effect_images,
            *general_images[1:2],
        ]:
            url = str(image.get("url") or "")
            if not url or url in seen_images:
                continue
            image_data = _load_report_image(url)
            if image_data is None:
                continue
            seen_images.add(url)
            displayable_effect_images.append((image, image_data))
            if len(displayable_effect_images) == 3:
                break
        if displayable_effect_images:
            st.markdown(f"**Reference effect images for {chemical_name}**")
            image_grid = st.grid("auto", min_column_width=170, gap="small")
            for displayed, (image, image_data) in enumerate(displayable_effect_images):
                description = _short_field(image.get("description"), 100)
                source_url = str(image.get("source_url") or "")
                with image_grid.cell():
                    with st.container(border=True):
                        st.image(
                            image_data,
                            width="stretch",
                            alt=(
                                f"Illustrative web reference: {description}"
                                if description
                                else f"Illustrative web reference related to {chemical_name}"
                            ),
                        )
                        if description:
                            st.caption(description)
                        if source_url.startswith(("https://", "http://")):
                            st.link_button(
                                "Open image source",
                                source_url,
                                key=f"effect_source_{incident_id}_{index}_{displayed}",
                                width="stretch",
                            )


def _render_chemical_table(table_rows: list[str]) -> None:
    table_html = (
        '<table class="toxishield-chemical-table" style="border-collapse:collapse;font-size:0.82rem;'
        'line-height:1.45;margin-top:0.25rem;">'
        + "".join(table_rows)
        + "</table>"
    )
    st.markdown(
        '<div style="border:1px solid #21323d;border-radius:8px;padding:0.6rem;">'
        + table_html
        + "</div>",
        unsafe_allow_html=True,
    )


def _render_report_sources_and_downloads(
    report: dict[str, Any],
    record: dict[str, Any],
    store: ReportStore,
) -> None:
    raw_sources = report.get("sources", [])
    sources = (
        [source for source in raw_sources if isinstance(source, dict)]
        if isinstance(raw_sources, list)
        else []
    )
    unique_sources: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    for source in sources:
        url = str(source.get("url") or "")
        if not url.startswith(("http://", "https://")) or url in seen_urls:
            continue
        seen_urls.add(url)
        unique_sources.append(source)

    st.subheader("Sources")
    if unique_sources:
        for index, source in enumerate(unique_sources[:7], start=1):
            url = str(source.get("url"))
            title = _short_field(source.get("title"), 85) or url
            st.markdown(f"{index}. [{title}]({url})")
        if len(unique_sources) > 7:
            st.caption(f"Showing top 7 of {len(unique_sources)} unique sources.")
    else:
        st.info("No external sources were recorded for this investigation.")

    report_hash = report.get("report_sha256", "")
    pdf_hash = record.get("pdf_sha256", "")
    with st.container(border=True):
        st.subheader("Integrity and downloads")
        report_column, pdf_column = st.columns(2)
        with report_column:
            st.markdown("**Report JSON SHA-256**")
            st.code(_short_hash(report_hash), language=None)
        with pdf_column:
            st.markdown("**PDF SHA-256**")
            st.code(_short_hash(pdf_hash), language=None)

        json_export = {
            "report": report,
            "integrity": {
                "report_sha256": report_hash,
                "pdf_sha256": pdf_hash,
                "note": "The PDF digest is external to the PDF to avoid a self-referential checksum.",
            },
        }
        download_columns = st.columns(2)
        with download_columns[0]:
            st.download_button(
                "Download PDF",
                data=record["pdf"],
                file_name=f"toxishield-{record['id']}.pdf",
                mime="application/pdf",
                type="primary",
                width="stretch",
            )
        with download_columns[1]:
            st.download_button(
                "Download report JSON",
                data=json.dumps(json_export, indent=2, ensure_ascii=False),
                file_name=f"toxishield-{record['id']}.json",
                mime="application/json",
                width="stretch",
            )
        st.caption("The PDF mirrors this report: evidence, candidate profiles, structure/reference images, verification notes, and top 7 unique sources.")
        with st.expander("Full checksums", expanded=True):
            st.write("Report JSON")
            st.code(report_hash or "Unavailable", language=None)
            st.write("PDF")
            st.code(pdf_hash or "Unavailable", language=None)

        if st.button("Verify report and evidence", icon=":material/verified:"):
            result = store.verify(record["id"])
            if result["valid"]:
                st.success("The report, saved PDF, and uploaded evidence hashes match.")
            else:
                st.error(f"Integrity verification failed: {result}")

    with st.expander("Delete this investigation", expanded=True):
        st.warning("This permanently removes the report, PDF, and image bytes from the database.")
        confirm_delete = st.checkbox(
            "I understand this cannot be undone.",
            key=f"confirm_delete_{record['id']}",
        )
        if st.button("Delete report and evidence", disabled=not confirm_delete):
            if store.delete(record["id"]):
                st.session_state.pop("current_record", None)
                st.session_state.pop(f"confirm_delete_{record['id']}", None)
                st.session_state["page"] = "Home"
                st.success("Report and evidence deleted.")
                st.rerun()
            st.error("Report not found.")


def _report_page(settings: Settings, store: ReportStore) -> None:
    with st.container(key="report-content"):
        record = _load_saved_report(store)
        if record is None:
            _render_flow_step(3)
            st.title("Your report")
            st.info("Choose a saved report or start a new investigation.")
            if st.button("Start an investigation", type="primary"):
                st.session_state["page"] = "Home"
                st.rerun()
            return

        report = record.get("report")
        if not isinstance(report, dict):
            st.error("This saved report has an unreadable data structure and cannot be displayed.")
            return

        incomplete_sections: list[str] = []

        def _mapping(section: str) -> dict[str, Any]:
            value = report.get(section)
            if isinstance(value, dict):
                return value
            incomplete_sections.append(section.replace("_", " "))
            return {}

        triage = _mapping("triage")
        context = _mapping("reported_context")
        label_reading = _mapping("label_text_reading")
        vision = _mapping("image_analysis")
        raw_evidence = record.get("evidence", [])
        evidence = (
            [item for item in raw_evidence if isinstance(item, dict)]
            if isinstance(raw_evidence, list)
            else []
        )
        if not isinstance(raw_evidence, list):
            incomplete_sections.append("uploaded evidence")
        raw_chemicals = report.get("suspected_chemicals", [])
        chemicals = (
            [item for item in raw_chemicals if isinstance(item, dict)]
            if isinstance(raw_chemicals, list)
            else []
        )
        if not isinstance(raw_chemicals, list):
            incomplete_sections.append("chemical findings")
        incident_id = str(record.get("id") or "unknown")[:8].upper()

        _render_flow_step(3)
        st.title("Investigation report")
        with st.container(horizontal=True, wrap=True, vertical_alignment="center"):
            st.caption(f"#{incident_id}")
            if triage.get("level") == "Emergency":
                st.error("Emergency")
            elif triage.get("level"):
                st.warning(str(triage.get("level")))

        if incomplete_sections:
            missing = ", ".join(dict.fromkeys(incomplete_sections))
            st.warning(
                f"Some sections in this saved report are incomplete ({missing}). "
                "Available information is shown in the current report layout."
            )

        if triage.get("action"):
            st.info(f"**Action:** {triage.get('action')}")

        tab_key = f"report_tabs_{incident_id}"
        selected_tab = st.segmented_control(
            "Report sections",
            ["Summary", "Evidence", "Findings", "Sources & downloads"],
            default="Summary",
            key=tab_key,
            label_visibility="collapsed",
        ) or "Summary"

        if selected_tab == "Summary":
            metric_grid = st.grid("auto", min_column_width=155, gap="small")
            metric_grid.metric("Triage level", triage.get("level", "Not assessed"))
            metric_grid.metric("Exposure route", context.get("exposure_route") or "Not provided")
            metric_grid.metric("Evidence files", len(evidence))
            metric_grid.metric("Chemical candidates", len(chemicals))

            st.subheader("Exposure summary")
            with st.container(border=True):
                st.markdown(f"**Duration:** {context.get('exposure_duration') or 'Not provided'}")
                st.markdown(f"**Symptoms:** {context.get('symptoms') or 'Not provided'}")
                st.markdown(f"**Additional information:** {context.get('additional_information') or 'Not provided'}")
                st.markdown(f"**Reported location:** {context.get('location') or 'Not provided'}")

            first_aid = report.get("first_aid", [])
            if isinstance(first_aid, list) and first_aid:
                with st.expander("Immediate conservative actions", expanded=True):
                    for line in first_aid[:5]:
                        st.markdown(f"- {line}")
        elif selected_tab == "Evidence":
            _render_report_evidence_enhanced(record, label_reading, vision)
        elif selected_tab == "Findings":
            _render_candidate_findings_enhanced(
                report,
                chemicals,
                incident_id,
                settings,
                evidence,
            )
        else:
            _render_report_sources_and_downloads(report, record, store)


def _load_saved_report(store: ReportStore) -> dict[str, Any] | None:
    saved = store.list_reports()
    if not saved:
        return None
    options: dict[str, str] = {}
    for item in saved:
        report_id = item.get("id")
        if not report_id:
            continue
        created_at = str(item.get("created_at") or "Date unavailable")
        label = f"{created_at[:19]} · {report_id[:8]}"
        if label in options:
            label = f"{created_at[:19]} · {report_id}"
        options[label] = report_id
    if not options:
        st.error("Saved reports were found, but none had a valid report identifier.")
        return None

    keys = list(options)
    current_record = st.session_state.get("current_record")
    current_id = current_record.get("id") if isinstance(current_record, dict) else None
    default_index = next(
        (index for index, label in enumerate(keys) if options[label] == current_id),
        0,
    )
    current_label = keys[default_index] if current_id in options.values() else None
    pending_selection = st.session_state.get("_pending_saved_report_id")
    if current_label and pending_selection is None:
        st.session_state["saved_report_select"] = current_label
    elif st.session_state.get("saved_report_select") not in options:
        st.session_state["saved_report_select"] = keys[0]

    def _on_report_select():
        st.session_state["_pending_saved_report_id"] = options.get(
            st.session_state.get("saved_report_select")
        )

    with st.expander("Saved reports", expanded=True):
        selected = st.selectbox(
            "Select a saved report",
            keys,
            index=default_index,
            key="saved_report_select",
            on_change=_on_report_select,
        )
        st.caption("Newest reports appear first. Choose a different report to load it.")

    selected_id = options[selected]
    pending_id = st.session_state.pop("_pending_saved_report_id", None)
    if pending_id:
        selected_id = pending_id
    if (
        isinstance(current_record, dict)
        and current_record.get("id") == selected_id
        and pending_id is None
    ):
        return current_record

    try:
        record = store.get(selected_id)
    except (sqlite3.Error, TypeError, ValueError) as error:
        st.error(f"Unable to load saved report {selected_id[:8]}: {error}")
        return None
    if record is None:
        st.warning("This saved report no longer exists. Refresh the page to update the list.")
        return None
    st.session_state["current_record"] = record
    return record


def _service_status_banner(settings) -> None:
    providers = {
        "Google Gemini": settings.gemini_api_key,
        "Google Cloud Vision": settings.google_cloud_vision_api_key,
        "Google Maps": settings.google_maps_api_key,
        "Tavily": settings.tavily_api_key,
    }
    configured = [name for name, key in providers.items() if key]
    missing = [name for name, key in providers.items() if not key]
    if missing:
        st.info(
            f"Configured provider keys: {', '.join(configured) if configured else 'none'}. "
            "Local-only reports remain available."
        )
        st.caption(f"Optional provider keys not set: {', '.join(missing)}.")
    else:
        st.caption(
            "Provider keys are present. Connectivity, permissions, and quota are checked only "
            "when an investigation runs."
        )


def _authenticate(settings: Settings) -> bool:
    if not settings.app_password:
        if settings.deployment_mode == "render":
            st.error("Set APP_PASSWORD in the Render service environment before opening this app.")
            return False
        return True
    if st.session_state.get("authenticated"):
        return True
    st.markdown('<div class="eyebrow">Private workspace</div>', unsafe_allow_html=True)
    st.title("Sign in to ToxiShield")
    password = st.text_input("App password", type="password")
    if st.button("Continue", type="primary"):
        if hmac.compare_digest(password, settings.app_password):
            st.session_state["authenticated"] = True
            st.rerun()
        st.error("Incorrect password.")
    return False


def main() -> None:
    _inject_styles()
    settings = Settings.from_env()
    if not _authenticate(settings):
        return
    store = get_store(settings.database_path)

    # Sync page state with URL query params for direct navigation
    query_page = st.query_params.get("page", "")
    if query_page:
        page_map = {"home": "Home", "processing": "Processing", "report": "Report"}
        mapped = page_map.get(query_page.lower())
        if mapped:
            st.session_state["page"] = mapped

    # Load a specific report from URL
    report_id = st.query_params.get("report_id", "")
    if report_id and st.session_state.get("page") == "Report":
        if st.session_state.get("current_record", {}).get("id") != report_id:
            record = store.get(report_id)
            if record is not None:
                st.session_state["current_record"] = record

    # --- Service status banner ---
    _service_status_banner(settings)

    current = st.session_state.get("page", "Home")
    if current not in ("Home", "Processing", "Report"):
        current = "Home"
    st.session_state["page"] = current

    if current == "Home":
        _home_page(settings, store)
    elif current == "Processing":
        _processing_page(settings, store)
    else:
        _report_page(settings, store)

    st.caption(
        "ToxiShield is an investigation aid, not a medical device or a substitute for emergency care. "
        "Local database files contain sensitive information; use this app on a trusted machine."
    )


if __name__ == "__main__":
    main()
