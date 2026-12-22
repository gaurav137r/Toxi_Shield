from io import BytesIO
import socket

from PIL import Image
from reportlab.lib.units import mm

from toxishield.images import is_valid_image_bytes, load_remote_image_bytes
from toxishield.report import _structure_flowable


def _png_bytes() -> bytes:
    output = BytesIO()
    Image.new("RGB", (4, 3), color="white").save(output, format="PNG")
    return output.getvalue()


class _ImageResponse:
    def __init__(self, content: bytes) -> None:
        self.content = content
        self.headers = {"Content-Length": str(len(content))}
        self.status_code = 200
        self.is_redirect = False

    def iter_content(self, chunk_size: int):
        yield self.content

    def raise_for_status(self) -> None:
        return None

    def close(self) -> None:
        return None


def test_is_valid_image_bytes_rejects_non_image_data():
    assert is_valid_image_bytes(_png_bytes())
    assert not is_valid_image_bytes(b"not an image")


def test_load_remote_image_bytes_returns_only_verified_images(monkeypatch):
    monkeypatch.setattr(
        "toxishield.images.socket.getaddrinfo",
        lambda *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))
        ],
    )
    monkeypatch.setattr(
        "toxishield.images.requests.get",
        lambda *args, **kwargs: _ImageResponse(b"not an image"),
    )

    assert load_remote_image_bytes("https://images.example.test/photo") is None


def test_load_remote_image_bytes_returns_verified_image(monkeypatch):
    monkeypatch.setattr(
        "toxishield.images.socket.getaddrinfo",
        lambda *args, **kwargs: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))
        ],
    )
    image_data = _png_bytes()
    monkeypatch.setattr(
        "toxishield.images.requests.get",
        lambda *args, **kwargs: _ImageResponse(image_data),
    )

    assert load_remote_image_bytes("https://images.example.test/photo") == image_data


def test_load_remote_image_bytes_rejects_private_destinations(monkeypatch):
    def fail_if_requested(*args, **kwargs):
        raise AssertionError("Private addresses must not be fetched.")

    monkeypatch.setattr("toxishield.images.requests.get", fail_if_requested)

    assert load_remote_image_bytes("http://127.0.0.1/image.png") is None


def test_missing_structure_image_is_omitted_instead_of_replaced():
    assert _structure_flowable({"query": "Example compound"}, width=27 * mm, height=27 * mm) is None
