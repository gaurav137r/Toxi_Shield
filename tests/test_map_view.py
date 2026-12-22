import json

from toxishield.map_view import render_facility_map


def test_map_renders_only_valid_coordinates_with_navigatr(monkeypatch):
    rendered = {}
    monkeypatch.setattr(
        "toxishield.map_view.components.html",
        lambda html, **kwargs: rendered.update(html=html, kwargs=kwargs),
    )

    assert render_facility_map(
        [
            {"lat": 40.7, "lng": -74.0},
            {"lat": float("nan"), "lng": 4},
            {"lat": 95, "lng": 4},
        ],
        {"lat": 40.6, "lng": -73.9},
    )

    start = rendered["html"].index("window.TOXISHIELD_MAP_DATA = ") + len(
        "window.TOXISHIELD_MAP_DATA = "
    )
    end = rendered["html"].index(";", start)
    map_data = json.loads(rendered["html"][start:end])
    assert map_data == {
        "center": {"lat": 40.6, "lng": -73.9},
        "facilities": [{"lat": 40.7, "lng": -74.0}],
    }
    assert "https://esm.sh/@navigatr/web@1.3.0?bundle" in rendered["html"]


def test_map_skips_facilities_without_valid_coordinates(monkeypatch):
    monkeypatch.setattr(
        "toxishield.map_view.components.html",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("map should not render")),
    )

    assert not render_facility_map([{"lat": 90.1, "lng": 0}])
