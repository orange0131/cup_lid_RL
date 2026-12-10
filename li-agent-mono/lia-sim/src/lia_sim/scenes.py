"""Robot-independent scene descriptions: fixtures, objects and world cameras."""

from dataclasses import dataclass, field
from importlib.resources import files
import math
from pathlib import Path
import re

from omegaconf import OmegaConf


@dataclass
class EntityConfig:
    name: str = ""
    kind: str = "box"
    asset: str = ""
    position: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    orientation_wxyz: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])
    size: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    color: list[float] = field(default_factory=lambda: [0.6, 0.6, 0.6])
    dynamic: bool = False
    collision: bool = True
    mass_kg: float = 1.0
    friction: float = 0.6
    semantic_label: str = ""
    position_range: list[list[float]] = field(
        default_factory=lambda: [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
    )
    mesh_up_axis: str = "Z"


@dataclass
class CameraConfig:
    name: str = ""
    position: list[float] = field(default_factory=lambda: [1.5, -1.7, 1.5])
    target: list[float] = field(default_factory=lambda: [0.25, 0.0, 0.35])
    width: int = 640
    height: int = 480
    focal_length_mm: float = 20.0


@dataclass
class SceneConfig:
    name: str = "empty"
    entities: list[EntityConfig] = field(default_factory=list)
    cameras: list[CameraConfig] = field(default_factory=list)
    light_intensity: float = 1000.0

    def validate(self):
        names = [entity.name for entity in self.entities] + [
            camera.name for camera in self.cameras
        ]
        if len(names) != len(set(names)) or any(
            not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) for name in names
        ):
            raise ValueError(
                "Scene entity and camera names must be unique USD identifiers"
            )
        if (
            not self.name.strip()
            or not math.isfinite(self.light_intensity)
            or self.light_intensity < 0
        ):
            raise ValueError(
                "Scene requires a name and finite nonnegative light intensity"
            )
        for entity in self.entities:
            if entity.kind not in {"box", "obj", "usd", "urdf"}:
                raise ValueError(f"Unsupported entity kind: {entity.kind}")
            if entity.kind != "box" and not Path(entity.asset).is_file():
                raise ValueError(f"Missing scene asset: {entity.asset}")
            for values, count in (
                (entity.position, 3),
                (entity.orientation_wxyz, 4),
                (entity.size, 3),
                (entity.color, 3),
            ):
                if len(values) != count or not all(
                    math.isfinite(value) for value in values
                ):
                    raise ValueError(f"Invalid pose/geometry: {entity.name}")
            if any(value <= 0 for value in entity.size) or not math.isclose(
                sum(v * v for v in entity.orientation_wxyz), 1.0, abs_tol=1e-6
            ):
                raise ValueError(
                    "Entity sizes must be positive and orientations normalized wxyz"
                )
            if (
                not math.isfinite(entity.mass_kg)
                or entity.mass_kg <= 0
                or not math.isfinite(entity.friction)
                or entity.friction < 0
            ):
                raise ValueError("Entity mass and friction are invalid")
            if entity.mesh_up_axis not in {"Y", "Z"}:
                raise ValueError("mesh_up_axis must be Y or Z")
            if len(entity.position_range) != 3 or any(
                len(pair) != 2
                or not all(math.isfinite(v) for v in pair)
                or pair[0] > pair[1]
                for pair in entity.position_range
            ):
                raise ValueError(
                    "position_range requires three finite [lower, upper] pairs"
                )
        for camera in self.cameras:
            if (
                camera.width < 1
                or camera.height < 1
                or not math.isfinite(camera.focal_length_mm)
                or camera.focal_length_mm <= 0
            ):
                raise ValueError("Camera geometry is invalid")
            if any(
                len(vector) != 3 or not all(math.isfinite(v) for v in vector)
                for vector in (camera.position, camera.target)
            ):
                raise ValueError("Camera position/target must be finite xyz")
            if camera.position == camera.target:
                raise ValueError("Camera must point away from its own position")


def available_scenes():
    return tuple(
        sorted(
            path.name.removesuffix(".yaml")
            for path in files("lia_sim").joinpath("conf/scenes").iterdir()
            if path.name.endswith(".yaml")
        )
    )


def load_scene_config(source="lemon_tabletop") -> SceneConfig:
    path = Path(source)
    if str(source) in available_scenes():
        path = Path(str(files("lia_sim").joinpath(f"conf/scenes/{source}.yaml")))
    try:
        config = OmegaConf.to_object(
            OmegaConf.merge(OmegaConf.structured(SceneConfig), OmegaConf.load(path))
        )
        for entity in config.entities:
            if entity.asset.startswith("package://lia_sim/"):
                relative = entity.asset.removeprefix("package://lia_sim/")
                entity.asset = str(files("lia_sim").joinpath(relative))
            elif entity.asset:
                entity.asset = str((path.parent / entity.asset).resolve())
        config.validate()
        return config
    except Exception as error:
        raise ValueError(f"Invalid scene {source}: {error}") from error
