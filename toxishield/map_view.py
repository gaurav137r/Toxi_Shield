import json
import math
from typing import Any

import streamlit.components.v1 as components


def render_facility_map(
    facilities: list[dict[str, Any]],
    center: dict[str, Any] | None = None,
) -> bool:
    points = []
    for item in facilities:
        try:
            lat, lng = float(item["lat"]), float(item["lng"])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(lat) and math.isfinite(lng) and -90 <= lat <= 90 and -180 <= lng <= 180:
            points.append({"lat": lat, "lng": lng})
    if not points:
        return False

    try:
        map_center = {
            "lat": float(center["lat"]),
            "lng": float(center["lng"]),
        } if center else points[0]
    except (KeyError, TypeError, ValueError):
        map_center = points[0]
    if (
        not math.isfinite(map_center["lat"])
        or not math.isfinite(map_center["lng"])
        or not -90 <= map_center["lat"] <= 90
        or not -180 <= map_center["lng"] <= 180
    ):
        map_center = points[0]

    data = json.dumps(
        {"center": map_center, "facilities": points},
        separators=(",", ":"),
    ).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    html = f"""
    <!doctype html>
    <html>
      <head>
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <style>
          * {{ box-sizing: border-box; }}
          body {{ margin: 0; background: #101d25; color: #e9f0f4; font: 14px sans-serif; }}
          #map {{ width: 100%; height: 380px; border-radius: 12px; overflow: hidden; }}
          .controls {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: center; padding: 10px 0; }}
          button, select {{ border: 1px solid #35515c; border-radius: 8px; background: #14242d; color: #e9f0f4; padding: 9px 12px; }}
          button {{ cursor: pointer; }}
          button:hover {{ border-color: #47d6c2; }}
          #status, #attribution {{ color: #aab9c1; font-size: 12px; }}
          #steps {{ margin: 0; padding-left: 20px; color: #c7d3d8; }}
        </style>
      </head>
      <body>
        <div id="map" aria-label="Map of nearby hospitals"></div>
        <div class="controls">
          <select id="destination" aria-label="Hospital destination"></select>
          <button id="locate" type="button">Use my location</button>
          <button id="route" type="button">Show driving route</button>
        </div>
        <div id="status" role="status">Loading map and public routing services…</div>
        <ol id="steps"></ol>
        <div id="attribution">Map data © OpenStreetMap contributors. Map tiles © OpenFreeMap.
          Route coordinates are sent to public OpenStreetMap routing infrastructure only after you request a route.</div>
        <script>
          window.TOXISHIELD_MAP_DATA = {data};
        </script>
        <script type="module">
          const status = document.getElementById("status");
          const steps = document.getElementById("steps");
          const points = window.TOXISHIELD_MAP_DATA.facilities;
          const center = window.TOXISHIELD_MAP_DATA.center;
          let currentOrigin = center;
          let map;
          let nav;

          try {{
            const sdk = await import("https://esm.sh/@navigatr/web@1.3.0?bundle");
            nav = new sdk.Navigatr();
            map = nav.map({{ container: "map", center, zoom: 12 }});
            const destination = document.getElementById("destination");
            points.forEach((point, index) => {{
              map.addMarker({{ ...point, label: `Hospital ${{index + 1}}` }});
              const option = document.createElement("option");
              option.value = String(index);
              option.textContent = `Hospital ${{index + 1}}`;
              destination.appendChild(option);
            }});
            status.textContent = "Map ready. Locations and service availability are not independently verified.";
          }} catch (error) {{
            status.textContent = "Map unavailable: " + String(error);
          }}

          document.getElementById("locate").addEventListener("click", () => {{
            if (!navigator.geolocation) {{
              status.textContent = "This browser does not support location access.";
              return;
            }}
            status.textContent = "Waiting for your browser's location permission…";
            navigator.geolocation.getCurrentPosition(
              (position) => {{
                currentOrigin = {{
                  lat: position.coords.latitude,
                  lng: position.coords.longitude,
                }};
                map?.addMarker({{ ...currentOrigin, label: "Your location" }});
                map?.panTo(currentOrigin);
                status.textContent = "Location set in this browser session; it is not saved by ToxiShield.";
              }},
              (error) => {{
                status.textContent = "Location unavailable: " + error.message;
              }},
              {{ enableHighAccuracy: false, timeout: 10000, maximumAge: 60000 }}
            );
          }});

          document.getElementById("route").addEventListener("click", async () => {{
            if (!nav || !map) {{
              status.textContent = "Map services are unavailable.";
              return;
            }}
            const target = points[Number(document.getElementById("destination").value)];
            if (!target) {{
              status.textContent = "Choose a hospital first.";
              return;
            }}
            status.textContent = currentOrigin === center
              ? "Calculating approximate route from the searched-area center…"
              : "Calculating route from your selected location…";
            steps.replaceChildren();
            try {{
              const route = await nav.route({{
                origin: currentOrigin,
                destination: target,
                mode: "drive",
                maneuvers: true
              }});
              map.clearRoute();
              map.drawRoute(route.polyline);
              map.fitRoute(route.polyline);
              status.textContent = `${{route.distanceText}} · about ${{route.durationText}} (estimate)`;
              for (const maneuver of (route.maneuvers || []).slice(0, 8)) {{
                const item = document.createElement("li");
                item.textContent = maneuver.instruction;
                steps.appendChild(item);
              }}
            }} catch (error) {{
              status.textContent = "Route unavailable: " + String(error);
            }}
          }});
        </script>
      </body>
    </html>
    """
    components.html(html, height=520, scrolling=False)
    return True
