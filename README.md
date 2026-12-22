# ToxiShield

A small web application and toxicology investigation prototype. Its guided flow is **Exposure details** (photo previews and intake), **Review & analysis** (confirm the submission before processing), then a tabbed **Report** with summary, evidence, findings, sources, verification, and downloads. Saved reports can be opened from the home page; older records use the current report view, while their original saved PDFs remain unchanged.

This is decision-support software, not a medical device or a substitute for emergency care. If a person has severe symptoms, contact emergency services. Do not wait for an analysis to finish. Exposure route and duration use structured choices; symptoms can be multi-selected, with a separate additional-information field.

Location is not requested or collected on Home in this version. With external research consent, location-based facility lookup returns `location_required` unless another caller supplies a location; this app does not obtain or send browser coordinates. Do not rely on this app to find emergency services.

## Run locally

Requirements: Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
streamlit run app.py --server.address 127.0.0.1
```

The app runs without provider keys. With keys unset, it still validates uploads, computes SHA-256 hashes, applies deterministic escalation rules, and saves a clearly marked report locally. Do not bind to a public interface: this first version is a single-user local app. Set `APP_PASSWORD` to require a shared app password. The SQLite database is not encrypted; keep it on a trusted machine.

## Deploy to Render

The project includes [`render.yaml`](./render.yaml). To deploy:

1. Put **only the ToxiShield project files** in a dedicated Git repository. The current workspace is nested inside a broader `Documents` Git repository; do not connect/push that entire repository because it contains unrelated files.
2. Connect that repository to Render as a Blueprint and set the Blueprint path to `TOXISHIELD/render.yaml` if ToxiShield remains in a subdirectory.
3. Set a strong `APP_PASSWORD` when Render prompts for the required secret. Keep API keys in the Render environment settings, not in the repository.
4. Review and deploy the Blueprint. It uses a paid Starter web service and a 1 GB persistent disk so SQLite reports survive restarts/deploys. The disk mounts at `/var/data`.
5. Add Gemini, Tavily, and Google Places keys in the Render dashboard as needed; PubChem requires no key.

This is still a single-shared-password prototype: authenticated visitors can access the same saved-report list. Do not put real patient/health records on a public deployment until per-user authorization, audit controls, and a production data-protection review are in place. The password is mandatory in Render mode; the service refuses to open if it is missing.

## Optional live integrations

Add keys to `.env`, restart Streamlit, then explicitly check the consent box before starting an investigation. Keys are read by the Python backend and are not sent to the browser.

| Variable | Service | Use |
| --- | --- | --- |
| `GROQ_API_KEY` | Groq API | Optional preferred text LLM for short, token-limited report tasks: cleaning candidate names, filling missing chemical profile fields, and verifying the finished report. |
| `GROQ_MODEL` | Groq API | Model identifier; defaults to `qwen/qwen3.8-27b` (falls back to other available Groq models if the configured model is unavailable). |
| `GEMINI_API_KEY` | Google Gemini API | Reads visible image details and label text; also acts as an optional text-LLM fallback when Groq is not configured. Image content is sent only when consent is given. |
| `GEMINI_MODEL` | Google Gemini API | Model identifier; defaults to `gemini-3.5-flash-lite`, configurable for your account/access. |
| `GOOGLE_CLOUD_VISION_API_KEY` | Google Cloud Vision Web Detection / OCR | Reverse-searches product and affected-area images; runs document OCR on product/label photos. Enable the Vision API and billing in your Google Cloud project; requests are billable. |
| `TAVILY_API_KEY` | Tavily Search API | Searches product/brand ingredient sources, documented exposure material, and illustrative effect images. Results are cited links, not verified clinical cases or proof of a product formulation. |
| `GOOGLE_MAPS_API_KEY` | Google Places API (New) | Searches for nearby hospitals when a location is supplied. The current Home form does not collect one; listings do not verify emergency service capabilities. |
| `OSM_CONTACT_EMAIL` | OpenStreetMap public services | Optional contact included in the request user-agent for the no-key hospital-search fallback when a location is supplied. |
| _(none)_ | PubChem PUG REST / PUG View | Looks up exact ingredient candidates read from a product label, including computed descriptors and available GHS/toxicity record entries. This sends candidate names to PubChem after consent; reference entries may vary by source and formulation. |

**Map fallback:** If Google Places is not configured or returns no facilities, the app can search OpenStreetMap hospitals through Overpass near supplied coordinates. The current Home form does not collect coordinates, so this lookup is not available from the Home flow. The interactive map and optional driving route use the pinned [`@navigatr/web` 1.3.0](https://github.com/capeku/navigatr) browser SDK, loaded from a version-pinned ESM CDN to avoid adding a separate Node build to this Streamlit app. The SDK uses public Nominatim, Valhalla, and OpenFreeMap services. Search coverage and uptime are not guaranteed; OSM listings are community data and do not verify emergency-department services. Route requests send coordinates to public routing infrastructure only after the user clicks for a route. Do not rely on this fallback for emergencies.

**Image search and candidate limits:** When configured and consented, Google Cloud Vision Web Detection reverse-searches each uploaded image, runs document OCR on product/label photos, and detects logos. Gemini and readable OCR/logo results provide brand/product search candidates; confirm all readings against the original image. Tavily searches cited product sources for explicit ingredient statements, and only ingredients found in those excerpts are promoted as web-derived candidates. Each candidate keeps its source URL and evidence excerpt in the saved report/PDF. Product search results do not verify that a source matches the exact product formulation. Tavily also searches illustrative effect images using candidate chemicals, reported route, symptoms, and web tags from the affected-area photo. Matching-page links and related Tavily sources are shown in the report; those sources may not be the source of every thumbnail. Web matches and query tags are not causal evidence. Search images and PubChem 2D structure images are fetched only to render the report preview and PDF; unavailable or unreadable images are omitted rather than replaced with placeholders. Candidate names are cleaned to reject web-page headings and fragments; missing chemical fields can be filled by a short LLM prompt (Groq first, Gemini fallback) and verified by a compact final LLM pass. The app does not invent three candidates when the label/product sources do not support them. It does not show a clinical “accuracy percentage”: there is no validated model or dataset that can calculate a probability that a chemical caused an observed injury.

The service endpoints are implemented in `toxishield/providers.py`. Provider failures are reported as unavailable/error statuses rather than being replaced with made-up data. Tesseract or OpenCV is not required; Gemini handles visual label review and Google Cloud Vision provides product-label OCR when configured. Check provider model availability, pricing, and quota before use; Google Cloud Vision, Tavily, Groq, and Google Gemini may incur charges. Google Places listings are shown in the current app session only and are not placed in the saved report/PDF, consistent with [Google's Places storage policy](https://developers.google.com/maps/documentation/places/web-service/policies); refresh the search when reopening a saved report. OSM listings are also session-only.

Official API references: [Groq chat completions](https://console.groq.com/docs/api-reference), [Gemini models](https://ai.google.dev/gemini-api/docs/latest-model), [Gemini generateContent](https://ai.google.dev/api/generate-content), [Google Cloud Vision Web Detection](https://cloud.google.com/vision/docs/detecting-web), [Tavily Search](https://docs.tavily.com/documentation/api-reference/endpoint/search), and [Google Places Text Search](https://developers.google.com/maps/documentation/places/web-service/text-search).

### Other settings

| Variable | Default | Purpose |
| --- | --- | --- |
| `APP_PASSWORD` | empty | Optional shared password for the local single-user interface. |
| `TOXISHIELD_DB_PATH` | `.data/toxishield.sqlite3` | SQLite report/evidence database path. |
| `MAX_UPLOAD_MB` | `10` | Per-image upload limit. |
| `REQUEST_TIMEOUT_SECONDS` | `20` | Provider request timeout. |
| `TOXISHIELD_DEPLOYMENT` | `local` | Set to `render` on Render to require an app password. |

Uploaded image bytes, report JSON, and generated PDFs are stored in SQLite until a report is explicitly deleted. Delete controls appear in each report; deletion events remain in the audit table. Protect and back up the database as sensitive information. This version does not provide multi-user authorization, encryption-at-rest, or automatic retention expiry.
The Streamlit server upload limit is 10 MB per file in `.streamlit/config.toml`; keep it aligned with `MAX_UPLOAD_MB` if changing the limit.

## What's real, and what's not

- **Real when enabled:** Gemini image reading, Google Cloud Vision OCR and web detection, PubChem compound/property/GHS/toxicity record lookup, Tavily search, and Google Places search. PubChem hazard and toxicity entries are source-specific reference data, not an assessment of the submitted product.
- **Always local:** image format/size checks, SHA-256 evidence/report checks, SQLite persistence, PDF creation, and deterministic symptom/route escalation.
- **Not implemented:** a clinical case/image comparison corpus, validated similarity scoring, autonomous diagnosis, complete source-verified toxicology mechanisms/exposure limits/first aid, poison-centre directory, laboratory recommendations, and provider-managed authentication.
- Chemical identity is never inferred solely from an image. Ingredient candidates come from readable label text or explicit ingredient statements in cited product-search excerpts and must be checked against the actual product label.
- Missing toxicology fields say “Not retrieved”; search results are not represented as verified incidents.
- The PDF's own SHA-256 is stored next to it in SQLite and shown in the UI. Embedding the PDF's final hash inside the PDF would change that hash, so it cannot self-contain the digest.

## Tests

```bash
python -m pytest -q
```

Tests exercise the deterministic safety rules, upload validation, label-candidate extraction, and report/evidence integrity without making network requests.
