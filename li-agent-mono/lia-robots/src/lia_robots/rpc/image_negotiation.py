"""Discover and confirm registered image transports before control is acquired."""

from copy import deepcopy
import logging
import threading

from .image_codecs import (
    CODECS,
    TRANSPORTS,
    get_codec,
    transport_options,
    validate_backend,
    validate_options,
)

DISCOVER = {"negotiate": 1}


def allowed_transports(single="raw", multiple=None):
    transport_options(single)
    if multiple is None:
        multiple = [single]
    elif single != "raw" or not isinstance(multiple, (list, tuple)):
        raise ValueError("use image_transports or image_transport, not both")
    for codec in multiple:
        transport_options(codec)
    return tuple(codec for codec in TRANSPORTS if codec == "raw" or codec in multiple)


def capability(codec, encoder):
    return get_codec(codec).capability(encoder)


def validate_capabilities(value):
    if not isinstance(value, list) or not 1 <= len(value) <= 32:
        raise ValueError("invalid image capability negotiation")
    names = set()
    for item in value:
        if not isinstance(item, dict) or not isinstance(item.get("codec"), str):
            raise ValueError("invalid image capability negotiation")
        name = item["codec"]
        if name in names:
            raise ValueError("duplicate image capability")
        names.add(name)
        if name in CODECS:
            get_codec(name).validate_capability(item)
    if "raw" not in names:
        raise ValueError("image capabilities must retain raw")
    return deepcopy(value)


def select_options(options, capabilities):
    options = validate_options(options)
    selected = next((c for c in capabilities if c["codec"] == options["codec"]), None)
    if selected is None:
        raise ValueError(
            f"requested image transport is not available: {options['codec']}"
        )
    get_codec(options["codec"]).select(options, selected)
    return options


def confirmation(options, capabilities):
    selected = next(c for c in capabilities if c["codec"] == options["codec"])
    return {"image_encoder": selected["encoder"]} if "encoder" in selected else {}


def confirmed_encoder(options, description, capabilities):
    fields = confirmation(options, capabilities)
    if any(description.get(key) != value for key, value in fields.items()):
        raise ValueError("image encoder negotiation mismatch")
    return fields.get("image_encoder")


class ImageNegotiation:
    def __init__(self, transports, encoder, cameras=()):
        self._cameras = tuple(cameras)
        self._transports = transports
        self._encoder = validate_backend(encoder)
        self._lock = threading.Lock()
        self._capabilities = None

    def capabilities(self):
        with self._lock:
            if self._capabilities is None:
                available = []
                for name in self._transports:
                    codec = get_codec(name)
                    try:
                        item = codec.capability(self._encoder)
                        item.update(codec.probe(self._cameras, item.get("encoder")))
                    except Exception as error:
                        logging.getLogger(__name__).warning(
                            "%s unavailable: %s", name, error
                        )
                        continue
                    available.append(item)
                self._capabilities = available
            return deepcopy(self._capabilities)

    def select(self, options):
        return select_options(options, self.capabilities())

    def confirmation(self, options):
        return confirmation(options, self.capabilities())
