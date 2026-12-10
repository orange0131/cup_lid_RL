"""Wire values, RGB limits, and the contract implemented by each image codec."""

from dataclasses import dataclass
import math

MAX_CAMERAS = 32
MAX_DIMENSION = 4096
MAX_IMAGE_BYTES = 16 * 1024 * 1024
MAX_REFERENCE_BYTES = 32 * 1024 * 1024


@dataclass(frozen=True)
class EncodedImage:
    codec: str
    generation: int
    sequence: int
    kind: str
    shape: tuple[int, int, int]
    checksum: int
    payload: bytes


@dataclass(frozen=True)
class EncodedPayload:
    kind: str
    checksum: int
    payload: bytes


def rgb_size(shape):
    if (
        not isinstance(shape, tuple)
        or len(shape) != 3
        or any(type(n) is not int or not 1 <= n <= MAX_DIMENSION for n in shape)
        or shape[2] != 3
        or math.prod(shape) > MAX_IMAGE_BYTES
    ):
        raise ValueError("invalid or oversized RGB frame")
    return math.prod(shape)


def validate_cameras(cameras):
    if len(cameras) > MAX_CAMERAS or len({c.name for c in cameras}) != len(cameras):
        raise ValueError("too many or duplicate cameras")


def camera_shapes(cameras):
    validate_cameras(cameras)
    shapes = [(c.height, c.width, c.channels) for c in cameras if c.channels == 3]
    if sum(rgb_size(shape) for shape in shapes) > MAX_REFERENCE_BYTES:
        raise ValueError("observation RGB exceeds reference budget")
    return sorted(set(shapes))


class ImageCodec:
    """Factories own per-camera state; every call emits the current frame or fails."""

    name = ""
    parameters = {}
    legacy_options = ()
    backends = ()
    constraints = {}
    payload_overhead = 0

    def options(self, values):
        if set(values) != set(self.parameters):
            raise ValueError("invalid image transport options")
        for field, (_, low, high) in self.parameters.items():
            if type(values[field]) is not int or not low <= values[field] <= high:
                raise ValueError(f"image {field} must be an integer in [{low}, {high}]")
        return {"codec": self.name, **values}

    def capability(self, backend):
        result = {
            "codec": self.name,
            **{
                key: {"min": low, "max": high}
                for key, (_, low, high) in self.parameters.items()
            },
            **self.constraints,
        }
        if self.backends:
            result["encoder"] = (
                backend if backend in self.backends else self.backends[0]
            )
        return result

    def validate_capability(self, item):
        for field in self.parameters:
            bounds = item.get(field)
            if (
                not isinstance(bounds, dict)
                or set(bounds) != {"min", "max"}
                or any(type(n) is not int for n in bounds.values())
                or bounds["min"] > bounds["max"]
            ):
                raise ValueError("invalid image capability bounds")
        if self.backends and item.get("encoder") not in self.backends:
            raise ValueError("unsupported image encoder capability")
        if any(item.get(key) != value for key, value in self.constraints.items()):
            raise ValueError("unsupported image capability")

    def select(self, options, capability):
        for field in self.parameters:
            if (
                not capability[field]["min"]
                <= options[field]
                <= capability[field]["max"]
            ):
                raise ValueError(f"image {field} is outside advertised bounds")

    def load(self):
        pass

    def probe(self, cameras, backend):
        self.load()
        return {}

    def encoder(self, shape, options, backend):
        raise NotImplementedError

    def decoder(self, shape, options):
        raise NotImplementedError
