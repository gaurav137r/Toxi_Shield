import ipaddress
import logging
import socket
from io import BytesIO
from urllib.parse import urljoin, urlsplit

import requests
from PIL import Image as PILImage


_LOGGER = logging.getLogger(__name__)
_MAX_IMAGE_BYTES = 3_000_000
_IMAGE_HEADERS = {
    "User-Agent": "ToxiShield report image loader",
    "Accept": "image/avif,image/webp,image/png,image/jpeg,image/*",
}


def is_valid_image_bytes(data: object) -> bool:
    if not isinstance(data, (bytes, bytearray)) or not data:
        return False
    try:
        with PILImage.open(BytesIO(data)) as image:
            image.verify()
    except (OSError, SyntaxError, ValueError, PILImage.DecompressionBombError):
        return False
    return True


def _is_public_image_url(url: str) -> bool:
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError:
        return False
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or port not in {None, 80, 443}
    ):
        return False

    hostname = parsed.hostname.rstrip(".").casefold()
    if hostname == "localhost" or hostname.endswith((".localhost", ".local", ".internal")):
        return False
    try:
        addresses = {ipaddress.ip_address(hostname)}
    except ValueError:
        if "." not in hostname:
            return False
        try:
            results = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
            addresses = {
                ipaddress.ip_address(result[4][0].split("%", maxsplit=1)[0])
                for result in results
            }
        except (OSError, ValueError):
            return False
    return bool(addresses) and all(address.is_global for address in addresses)


def _image_host(url: str) -> str:
    try:
        return urlsplit(url).hostname or "invalid URL"
    except ValueError:
        return "invalid URL"


def load_remote_image_bytes(url: str, timeout_seconds: int = 6) -> bytes | None:
    current_url = url
    for _ in range(4):
        if not _is_public_image_url(current_url):
            _LOGGER.warning("Skipping report image from %s: URL is not a public HTTP image URL.", _image_host(current_url))
            return None
        try:
            response = requests.get(
                current_url,
                timeout=(3, timeout_seconds),
                headers=_IMAGE_HEADERS,
                stream=True,
                allow_redirects=False,
            )
        except requests.RequestException as error:
            _LOGGER.warning(
                "Skipping report image from %s: request failed (%s).",
                _image_host(current_url),
                type(error).__name__,
            )
            return None

        if response.is_redirect:
            location = response.headers.get("Location")
            response.close()
            if not location:
                _LOGGER.warning("Skipping report image from %s: redirect has no destination.", _image_host(current_url))
                return None
            current_url = urljoin(current_url, location)
            continue

        try:
            response.raise_for_status()
            content_length = response.headers.get("Content-Length")
            if content_length and int(content_length) > _MAX_IMAGE_BYTES:
                _LOGGER.warning("Skipping report image from %s: image exceeds the size limit.", _image_host(current_url))
                return None
            content = bytearray()
            for chunk in response.iter_content(chunk_size=64 * 1024):
                if not chunk:
                    continue
                content.extend(chunk)
                if len(content) > _MAX_IMAGE_BYTES:
                    _LOGGER.warning("Skipping report image from %s: image exceeds the size limit.", _image_host(current_url))
                    return None
            image_bytes = bytes(content)
            if not is_valid_image_bytes(image_bytes):
                _LOGGER.warning("Skipping report image from %s: response is not a readable image.", _image_host(current_url))
                return None
            return image_bytes
        except (
            requests.RequestException,
            OSError,
            SyntaxError,
            ValueError,
            PILImage.DecompressionBombError,
        ) as error:
            _LOGGER.warning(
                "Skipping report image from %s: loading failed (%s).",
                _image_host(current_url),
                type(error).__name__,
            )
            return None
        finally:
            response.close()

    _LOGGER.warning("Skipping report image from %s: too many redirects.", _image_host(current_url))
    return None
