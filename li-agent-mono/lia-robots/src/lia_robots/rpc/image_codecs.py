"""The explicit codec catalog used by streams, negotiation, and CLI choices."""

from .h264_codec import H264Codec
from .image_format import ImageCodec
from .xor_codec import XorZlibCodec


class RawCodec(ImageCodec):
    name = "raw"
    parameters = {"level": (1, 0, 9), "keyframe_interval": (60, 1, 10000)}
    legacy_options = ("level", "keyframe_interval")

    def capability(self, backend):
        return {"codec": self.name}

    def validate_capability(self, item):
        pass

    def select(self, options, capability):
        pass


CODECS = {codec.name: codec for codec in (RawCodec(), XorZlibCodec(), H264Codec())}
CODEC = XorZlibCodec.name
H264 = H264Codec.name
TRANSPORTS = CODECS.keys()


def get_codec(name):
    try:
        return CODECS[name]
    except (KeyError, TypeError):
        raise ValueError("unsupported image transport") from None


def encoder_backends():
    return tuple(
        dict.fromkeys(
            backend for codec in CODECS.values() for backend in codec.backends
        )
    )


def validate_backend(backend):
    if backend not in encoder_backends():
        raise ValueError("unsupported image encoder backend")
    return backend


def transport_options(
    codec="raw", level=1, keyframe_interval=60, quality=23, *, options=None
):
    RawCodec().options(dict(level=level, keyframe_interval=keyframe_interval))
    definition = get_codec(codec)
    aliases = dict(level=level, keyframe_interval=keyframe_interval, quality=quality)
    values = {
        key: aliases[key] if key in definition.legacy_options else spec[0]
        for key, spec in definition.parameters.items()
    }
    if options is not None:
        if not isinstance(options, dict):
            raise ValueError("image_options must be a dictionary")
        values.update(options)
    return definition.options(values)


def validate_options(options):
    if not isinstance(options, dict) or "codec" not in options:
        raise ValueError("invalid image transport options")
    return get_codec(options["codec"]).options(
        {key: value for key, value in options.items() if key != "codec"}
    )
