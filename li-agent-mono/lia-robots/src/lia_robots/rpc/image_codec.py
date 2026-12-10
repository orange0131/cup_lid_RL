"""Connection-owned image streams; codecs own all pixel and reference state."""

from dataclasses import replace

import numpy as np
from inspect_robots.types import Observation, StepResult

from . import image_format
from .image_format import EncodedImage, EncodedPayload, rgb_size as _size
from .image_codecs import (
    CODEC,
    H264,
    TRANSPORTS,
    get_codec,
    transport_options,
    validate_options,
)


class _ImageStreams:
    def __init__(self, cameras, codec):
        image_format.validate_cameras(cameras)
        if codec == "raw":
            raise ValueError("image streams require a compressed transport")
        self._definition = get_codec(codec)
        self._definition.load()
        self._codec = codec
        self._cameras = {c.name: c.channels for c in cameras}
        self._shapes = {}
        self._identities = {}
        self._contexts = {}
        self._closed = False

    def _map(self, value, transform):
        if self._closed:
            raise ValueError("image stream is closed")
        if isinstance(value, StepResult):
            return replace(value, observation=self._map(value.observation, transform))
        if not isinstance(value, Observation):
            return value
        if set(value.images) - self._cameras.keys():
            raise ValueError("observation contains an undeclared camera")
        size = 0
        for name, image in value.images.items():
            if self._cameras[name] == 3:
                if not isinstance(image, (np.ndarray, EncodedImage)):
                    raise ValueError("invalid RGB image value")
                size += _size(image.shape)
        if size > image_format.MAX_REFERENCE_BYTES:
            raise ValueError("observation RGB exceeds reference budget")
        self._discard(set(self._contexts) - set(value.images))
        images = {}
        for name, image in value.images.items():
            if self._cameras[name] == 3:
                images[name] = transform(name, image)
            elif isinstance(image, EncodedImage):
                raise ValueError("encoded image for a non-RGB camera")
            else:
                images[name] = image
        return replace(value, images=images)

    def _validate(self, frame):
        if (
            frame.codec != self._codec
            or not isinstance(frame.kind, str)
            or type(frame.generation) is not int
            or not 0 <= frame.generation < 2**63
            or type(frame.sequence) is not int
            or not 0 <= frame.sequence < 2**63
            or type(frame.checksum) is not int
            or not 0 <= frame.checksum < 2**32
            or not isinstance(frame.payload, bytes)
            or not 0
            < len(frame.payload)
            <= _size(frame.shape) + self._definition.payload_overhead
        ):
            raise ValueError("invalid encoded frame")

    def _discard(self, names):
        for name in names:
            self._shapes.pop(name, None)
            context = self._contexts.pop(name, None)
            if context is not None:
                context.close()

    def close(self):
        self._discard(set(self._contexts))
        self._identities.clear()
        self._closed = True


class ImageEncoder(_ImageStreams):
    def __init__(
        self,
        cameras,
        *,
        codec=CODEC,
        level=1,
        keyframe_interval=60,
        quality=23,
        encoder="x264",
        options=None,
    ):
        self._options = (
            transport_options(codec, level, keyframe_interval, quality)
            if options is None
            else validate_options(options)
        )
        if self._options["codec"] != codec:
            raise ValueError("image codec options mismatch")
        super().__init__(cameras, codec)
        if self._definition.backends and encoder not in self._definition.backends:
            raise ValueError("unsupported image encoder backend")
        self._encoder = encoder

    def reset(self):
        self._discard(set(self._contexts))

    def encode(self, value):
        return self._map(value, self._encode)

    def _encode(self, name, image):
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
            raise ValueError("RGB images must be uint8 arrays")
        generation, sequence = self._identities.get(name, (-1, -1))
        if self._shapes.get(name) != image.shape:
            generation, sequence = generation + 1, 0
            self._discard([name])
            self._contexts[name] = self._definition.encoder(
                image.shape, self._options, self._encoder
            )
        else:
            sequence += 1
        coded = self._contexts[name].encode(image, sequence)
        if not isinstance(coded, EncodedPayload):
            raise ValueError("image encoder did not emit the current frame")
        frame = EncodedImage(
            self._codec,
            generation,
            sequence,
            coded.kind,
            image.shape,
            coded.checksum,
            coded.payload,
        )
        self._validate(frame)
        self._shapes[name] = image.shape
        self._identities[name] = (generation, sequence)
        return frame


class ImageDecoder(_ImageStreams):
    def __init__(self, cameras, *, codec=CODEC, options=None):
        self._options = (
            transport_options(codec) if options is None else validate_options(options)
        )
        if self._options["codec"] != codec:
            raise ValueError("image codec options mismatch")
        super().__init__(cameras, codec)

    def decode(self, value):
        return self._map(value, self._decode)

    def _decode(self, name, frame):
        if not isinstance(frame, EncodedImage):
            raise ValueError("negotiated RGB frame must be encoded")
        self._validate(frame)
        identity = self._identities.get(name)
        if identity is None or frame.generation != identity[0]:
            if frame.sequence != 0 or (
                identity is not None and frame.generation <= identity[0]
            ):
                raise ValueError("invalid image generation or missing reference")
            self._discard([name])
            self._contexts[name] = self._definition.decoder(frame.shape, self._options)
        elif (
            frame.sequence != identity[1] + 1
            or frame.shape != self._shapes.get(name)
            or name not in self._contexts
        ):
            raise ValueError("non-contiguous image sequence or missing reference")
        image = self._contexts[name].decode(frame)
        if (
            not isinstance(image, np.ndarray)
            or image.dtype != np.uint8
            or image.shape != frame.shape
        ):
            raise ValueError("image decoder did not emit the declared RGB frame")
        self._shapes[name] = frame.shape
        self._identities[name] = (frame.generation, frame.sequence)
        return image
