"""One current H.264 access unit per input image, with no future-frame buffering."""

from fractions import Fraction
import zlib

import numpy as np

from .image_format import EncodedPayload, ImageCodec, camera_shapes


def require_av():
    try:
        import av
    except ImportError as error:
        raise ImportError("H.264 transport requires lia-robots[remote,h264]") from error
    return av


def validate_shape(shape):
    if shape[0] % 2 or shape[1] % 2:
        raise ValueError(
            "H.264 YUV420 requires even image dimensions; no resizing is performed"
        )


class H264Codec(ImageCodec):
    name = "h264-v1"
    parameters = {"quality": (23, 0, 51), "keyframe_interval": (60, 1, 10000)}
    legacy_options = ("quality", "keyframe_interval")
    backends = ("x264", "nvenc")
    constraints = dict(pixel_format="yuv420p", width_multiple=2, height_multiple=2)
    payload_overhead = 65536

    def load(self):
        require_av()

    def probe(self, cameras, backend):
        shapes = camera_shapes(cameras) or [(144, 192, 3)]
        options = self.options(
            {key: value[0] for key, value in self.parameters.items()}
        )
        for shape in shapes:
            probe = self.encoder(shape, options, backend)
            try:
                probe.encode(np.zeros(shape, np.uint8), 0)
            finally:
                probe.close()
        return {"probed_shapes": [list(shape) for shape in shapes]}

    def encoder(self, shape, options, backend):
        return H264Encoder(
            shape,
            encoder=backend,
            quality=options["quality"],
            keyframe_interval=options["keyframe_interval"],
        )

    def decoder(self, shape, options):
        return H264Decoder(shape)


class H264Encoder:
    def __init__(self, shape, *, encoder, quality, keyframe_interval):
        validate_shape(shape)
        if encoder not in H264Codec.backends:
            raise ValueError("unsupported H.264 encoder backend")
        self._av = require_av()
        self._interval = keyframe_interval
        context = self._av.CodecContext.create(
            "libx264" if encoder == "x264" else "h264_nvenc", "w"
        )
        context.height, context.width = shape[:2]
        context.pix_fmt = "yuv420p"
        context.time_base = Fraction(1, 30)
        context.framerate = Fraction(30)
        context.thread_count = 1
        context.max_b_frames = 0
        context.gop_size = keyframe_interval
        if encoder == "x264":
            context.options = {
                "preset": "ultrafast",
                "tune": "zerolatency",
                "crf": str(quality),
                "x264-params": "bframes=0:rc-lookahead=0:sync-lookahead=0:ref=1:scenecut=0:repeat-headers=1",
            }
        else:
            context.options = {
                "preset": "p1",
                "tune": "ull",
                "rc": "constqp",
                "qp": str(quality),
                "delay": "0",
                "rc-lookahead": "0",
                "zerolatency": "1",
                "forced-idr": "1",
                "surfaces": "4",
                "refs": "1",
            }
        context.open()
        if context.options:
            raise ValueError(
                f"unsupported H.264 encoder options: {sorted(context.options)}"
            )
        self._context = context

    def encode(self, image, sequence):
        frame = self._av.VideoFrame.from_ndarray(image, format="rgb24")
        frame.pts = sequence
        if sequence % self._interval == 0:
            frame.pict_type = self._av.video.frame.PictureType.I
        packets = self._context.encode(frame)
        if len(packets) != 1 or packets[0].pts != sequence:
            raise ValueError("H.264 encoder did not emit exactly the current frame")
        packet = packets[0]
        if sequence % self._interval == 0 and not packet.is_keyframe:
            raise ValueError("H.264 encoder did not emit the requested keyframe")
        payload = bytes(packet)
        return EncodedPayload(
            "key" if packet.is_keyframe else "inter", zlib.crc32(payload), payload
        )

    def close(self):
        self._context = None


class H264Decoder:
    def __init__(self, shape):
        validate_shape(shape)
        self._shape = shape
        self._av = require_av()
        context = self._av.CodecContext.create("h264", "r")
        context.thread_count = 1
        context.options = {
            "max_pixels": str(
                ((shape[0] + 15) // 16 * 16) * ((shape[1] + 63) // 64 * 64)
            ),
            "err_detect": "explode",
        }
        context.open()
        if context.options:
            raise ValueError("H.264 decoder does not support bounded decoding")
        self._context = context

    def decode(self, encoded):
        if encoded.kind not in {"key", "inter"} or (
            encoded.sequence == 0 and encoded.kind != "key"
        ):
            raise ValueError("invalid H.264 frame or missing reference")
        if zlib.crc32(encoded.payload) != encoded.checksum:
            raise ValueError("H.264 payload checksum mismatch")
        sequence, kind = encoded.sequence, encoded.kind
        packet = self._av.Packet(encoded.payload)
        packet.pts = packet.dts = sequence
        try:
            frames = self._context.decode(packet)
        except self._av.FFmpegError as error:
            raise ValueError("invalid H.264 image bitstream") from error
        if len(frames) != 1:
            raise ValueError("H.264 decoder did not emit exactly the current frame")
        frame = frames[0]
        if (
            frame.pts != sequence
            or frame.is_corrupt
            or frame.pict_type == self._av.video.frame.PictureType.B
            or bool(frame.key_frame) != (kind == "key")
            or (frame.height, frame.width, 3) != self._shape
            or frame.format.name != "yuv420p"
        ):
            raise ValueError("H.264 decoded frame does not match its wire declaration")
        return frame.to_ndarray(format="rgb24")

    def close(self):
        self._context = None
