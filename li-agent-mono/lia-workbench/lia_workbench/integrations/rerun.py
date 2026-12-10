"""Experiment records rendered identically for live preview and offline review."""

from collections.abc import Mapping
import json
import tempfile
from urllib.parse import quote

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from ..review import event_value, image_stamp
from ..record.recorder import RecordingError
from .model import materialize_model


def _name(value):
    return rr.escape_entity_path_part(quote(str(value), safe="-_.") or "%_")


def _mapping(value):
    return value if isinstance(value, Mapping) else {}


def _array(value):
    try:
        array = np.asarray(value)
        return array if array.dtype.kind in "biuf" else None
    except (TypeError, ValueError):
        return None


def _state_time(observation):
    value = observation.get("state_time")
    return (
        value
        if isinstance(value, (int, float, np.number)) and np.isfinite(value)
        else None
    )


def _stamp(observation, name):
    try:
        stamp, clock = image_stamp(observation, name)
        return (
            int(stamp)
            if isinstance(stamp, (int, float, np.number)) and np.isfinite(stamp)
            else None,
            clock if isinstance(clock, str) else "unspecified",
        )
    except (AttributeError, TypeError, ValueError):
        return None, "unspecified"


def _clock(observation):
    extra = _mapping(observation.get("extra"))
    clock = extra.get("clock_id") or extra.get("clock")
    return clock if isinstance(clock, str) else "unspecified"


class RecordMapper:
    def __init__(self, recording, *, preview=False, live=True):
        self.recording = recording
        self.preview = preview
        self.live = live
        self._series = {}
        self.joint_names = []
        self.epoch = 0
        self._stamps = {}
        self._model = {}
        self._tree = None
        self._model_epoch = None
        self._epochs = {}
        self._last_samples = {}
        self.recording.log(
            "model",
            rr.TextDocument("No robot model was recorded."),
            static=True,
            strict=True,
        )
        self._layout()

    def _layout(self):
        epochs = []
        for epoch, samples in (self._epochs or {self.epoch: set()}).items():
            root = f"/epochs/{epoch}"
            views = [
                rrb.Spatial2DView(
                    name=f"{name} · epoch {epoch}",
                    origin=root
                    + ("/cameras/" if section == "images" else "/state/")
                    + _name(name),
                )
                for section, name in sorted(samples)
            ]
            cameras = (
                rrb.Grid(*views)
                if views
                else rrb.TextDocumentView(name="Run", origin="/run")
            )
            epochs.append(
                rrb.Vertical(
                    rrb.Horizontal(
                        cameras,
                        rrb.Tabs(
                            rrb.Spatial3DView(
                                name=f"Robot · epoch {epoch}",
                                contents=root + "/robot/**",
                            ),
                            rrb.TextDocumentView(
                                name="Model", contents=["/model", "/model/status"]
                            ),
                        ),
                    ),
                    rrb.TimeSeriesView(
                        name=f"Targets and feedback · epoch {epoch}",
                        contents=root + "/joints/**",
                    ),
                    rrb.TimeSeriesView(
                        name=f"Metrics · epoch {epoch}",
                        contents=[root + "/state/**", root + "/metrics/**"],
                    ),
                    row_shares=[3, 2, 1],
                    name=f"Epoch {epoch}",
                )
            )
        layout = rrb.Grid(*epochs)
        if self.preview:
            layout = rrb.Vertical(
                layout,
                rrb.TextLogView(name="Events", origin="/events"),
                row_shares=[5, 1],
            )
        self.blueprint = rrb.Blueprint(
            layout, rrb.TimePanel(timeline="sequence"), auto_views=False
        )
        if self.live:
            self.recording.send_blueprint(self.blueprint)

    def _image(self, entity, array):
        native = array.astype(
            np.uint8 if array.dtype.kind == "b" else array.dtype.newbyteorder("="),
            copy=False,
        )
        if (
            self.preview
            and native.dtype == np.uint8
            and native.ndim == 3
            and native.shape[-1] in (3, 4)
        ):
            from PIL import Image

            image = Image.fromarray(native)
            image.thumbnail((640, 640))
            native = np.asarray(image)
        self.recording.log(entity, rr.Image(native), strict=True)

    def _sample(self, record, observation, key, array):
        section, name = key
        sensor = _mapping(
            _mapping(_mapping(observation.get("extra")).get("sensors")).get(name)
        )
        depth = sensor.get("kind") == "depth" or section == "state"
        unit = sensor.get("unit", _mapping(observation.get("units")).get(name))
        stamp, clock = _stamp(observation, name)
        self._time(record)
        self._source(clock, stamp)
        entity = f"/epochs/{self.epoch}/{'cameras' if section == 'images' else 'state'}/{_name(name)}"
        sample_id = sensor.get("sample_id")
        signature = (
            array.dtype.str,
            array.shape,
            stamp,
            clock,
            sensor.get("encoding"),
            sensor.get("frame_id"),
            sensor.get("timestamp_source"),
            depth,
            unit,
        )
        previous = self._last_samples.get(key)
        if (
            not self.preview
            and isinstance(sample_id, str)
            and sample_id
            and previous
            and previous[0] == sample_id
        ):
            if previous[2] != signature:
                raise RecordingError(
                    f"sensor {name} sample identity has conflicting metadata"
                )
            sequence = previous[1]
        else:
            if depth:
                native = array.astype(array.dtype.newbyteorder("="), copy=False)
                self.recording.log(
                    entity,
                    rr.DepthImage(
                        native.squeeze(-1) if native.ndim == 3 else native,
                        meter={"mm": 1000.0, "m": 1.0}.get(unit),
                    ),
                    strict=True,
                )
            else:
                self._image(entity, array)
            sequence = record.sequence
            self._last_samples[key] = (sample_id, sequence, signature)
        return entity, sequence

    def _state(self, observation):
        rendered = False
        for name, value in _mapping(observation.get("state")).items():
            if name == "joint_pos":
                continue
            array = _array(value)
            if array is None:
                continue
            entity = f"epochs/{self.epoch}/state/{_name(name)}"
            if (
                name == "depth"
                and not isinstance(value, np.ndarray)
                and array.ndim in (2, 3)
            ):
                unit = _mapping(observation.get("units")).get(name)
                meter = {"mm": 1000.0, "m": 1.0}.get(unit)
                array = array.astype(array.dtype.newbyteorder("="), copy=False)
                self.recording.log(
                    entity,
                    rr.DepthImage(
                        array.squeeze(-1) if array.ndim == 3 else array, meter=meter
                    ),
                    strict=True,
                )
                rendered = True
            elif array.dtype.kind in "biuf" and array.ndim <= 1:
                for i, scalar in enumerate(array.reshape(-1)):
                    self.recording.log(
                        entity + "/" + str(i), rr.Scalars(float(scalar)), strict=True
                    )
                    rendered = True
        return rendered

    def _load_model(self):
        from rerun.urdf import UrdfTree

        self._model_epoch = self.epoch
        self._tree = None
        urdf = self._model.get("urdf")
        if not urdf:
            return
        prefix = f"epochs/{self.epoch}/robot"
        with tempfile.TemporaryDirectory(prefix="lia-rerun-model-") as directory:
            try:
                path, missing = materialize_model(self._model, directory)
                tree = UrdfTree.from_file_path(
                    path,
                    frame_prefix=f"epoch/{self.epoch}/",
                    static_transform_entity_path=prefix + "/fixed",
                )
                self.recording.send_chunks(
                    chunk.with_entity_path(prefix + chunk.entity_path)
                    for chunk in tree.stream(include_joint_transforms=False)
                )
                self._tree = tree
                message = (
                    "Mesh resources unavailable; available geometry and joint axes are shown:\n"
                    + "\n".join(missing)
                    if missing
                    else "Recorded model geometry and joint axes are available."
                )
                self.recording.log(
                    "model/status", rr.TextDocument(message), static=True, strict=True
                )
            except (RuntimeError, ValueError, OSError) as error:
                self.recording.log(
                    "model/status",
                    rr.TextDocument(f"Model unavailable: {error}"),
                    static=True,
                    strict=True,
                )
                return
        self._transforms(
            prefix + "/joints/fixed",
            [
                joint.compute_transform(0, clamp=False)
                for joint in tree.joints()
                if joint.joint_type == "fixed"
            ],
            static=True,
        )

    def _transforms(self, entity, transforms, *, static=False):
        for transform in transforms:
            frame = transform.child_frame.as_arrow_array()[0].as_py()
            self.recording.log(
                entity + "/" + _name(frame),
                transform,
                rr.TransformAxes3D(0.03),
                static=static,
                strict=True,
            )

    def _pose(self, positions):
        if positions is None or not self._model:
            return
        if self._model_epoch != self.epoch:
            self._load_model()
        if self._tree is None:
            return
        observed = dict(zip(self.joint_names, positions))
        configuration = {
            c["model_joint"]: observed[c["joint"]] * c.get("scale", 1.0)
            + c.get("offset", 0.0)
            for c in self._model.get("coordinates", [])
            if c["joint"] in observed
        }
        pending = [j for j in self._tree.joints() if j.joint_type != "fixed"]
        transforms = []
        while pending:
            available = []
            for joint in pending:
                if joint.mimic and joint.mimic.joint in configuration:
                    configuration[joint.name] = (
                        configuration[joint.mimic.joint] * joint.mimic.multiplier
                        + joint.mimic.offset
                    )
                if joint.name in configuration:
                    transforms.append(
                        joint.compute_transform(
                            float(configuration[joint.name]), clamp=False
                        )
                    )
                    available.append(joint)
            if not available:
                break
            pending = [j for j in pending if j not in available]
        self._transforms(f"epochs/{self.epoch}/robot/joints/moving", transforms)

    def _epoch(self, record, observation, samples):
        stamps = {}
        if record.timestamp_ns is not None:
            stamps[("record", record.clock_id)] = record.timestamp_ns
        state_time = _state_time(observation)
        if state_time is not None:
            stamps[("state", _clock(observation))] = round(state_time * 1e9)
        for section, name in samples:
            stamp, clock = _stamp(observation, name)
            if stamp is not None:
                stamps[(section + "/" + name, clock)] = stamp
        if record.data.get("event") == "reset" or any(
            key in self._stamps and value < self._stamps[key]
            for key, value in stamps.items()
        ):
            self.epoch += 1
            self._stamps.clear()
            self._last_samples.clear()
        self._stamps.update(stamps)

    def _source(self, clock, stamp):
        if stamp is not None:
            self.recording.set_time(
                f"source/{_name(clock)}/epoch/{self.epoch}",
                duration=np.timedelta64(stamp, "ns"),
            )

    def _time(self, record):
        self.recording.reset_time()
        self.recording.set_time("sequence", sequence=record.sequence)
        self.recording.set_time(
            "recorded", timestamp=np.datetime64(record.recorded_at_ns, "ns")
        )
        if record.step is not None:
            self.recording.set_time("step", sequence=record.step)
        if record.timestamp_ns is not None:
            self.recording.set_time(
                f"record_source/{_name(record.clock_id)}/epoch/{self.epoch}",
                duration=np.timedelta64(record.timestamp_ns, "ns"),
            )

    def _joints(self, values, kind):
        values = _array(values)
        if values is None or values.ndim > 1:
            return False
        values = values.reshape(-1)
        entity = f"epochs/{self.epoch}/joints/{kind}"
        names = [
            (self.joint_names[i] if i < len(self.joint_names) else str(i)) + "/" + kind
            for i in range(len(values))
        ]
        if self._series.get(entity) != names:
            self.recording.log(
                entity, rr.SeriesLines(names=names), static=True, strict=True
            )
            self._series[entity] = names
        self.recording.log(entity, rr.Scalars(values), strict=True)
        return True

    def log(self, record):
        try:
            return self._log(record)
        except (AttributeError, TypeError, ValueError, KeyError, IndexError) as error:
            self._last_samples.clear()
            self._time(record)
            self.recording.log(
                "events",
                rr.TextLog(f"Robot view unavailable: {error}", level="WARN"),
                strict=True,
            )
            return {}

    def _log(self, record):
        data = record.data
        observation = (
            data.get("observation")
            if isinstance(data.get("observation"), Mapping)
            else data
        )
        samples = {
            ("images", name): array
            for name, array in _mapping(observation.get("images")).items()
            if isinstance(array, np.ndarray)
            and array.dtype.kind in "biuf"
            and (array.ndim == 2 or array.ndim == 3 and array.shape[-1] in (1, 3, 4))
        }
        sensors = _mapping(_mapping(observation.get("extra")).get("sensors"))
        samples.update(
            {
                ("state", name): array
                for name, array in _mapping(observation.get("state")).items()
                if (
                    name == "depth"
                    or _mapping(sensors.get(name)).get("kind") == "depth"
                )
                and isinstance(array, np.ndarray)
                and array.dtype.kind in "biuf"
                and (array.ndim == 2 or array.ndim == 3 and array.shape[-1] == 1)
            }
        )
        self._epoch(record, observation, samples)
        self._time(record)
        if data.get("event") in ("experiment_setup", "robot.prepared"):
            self.joint_names = list(data.get("joint_names", []))
            self._model = _mapping(data.get("model"))
            self._model_epoch = None
            self.recording.log(
                "model",
                rr.TextDocument(
                    json.dumps(
                        {
                            "digest": data.get("model_digest"),
                            "joint_names": self.joint_names,
                            "coordinates": self._model.get("coordinates", []),
                            "geometry": "Only resources resolvable from the recorded model are shown.",
                        }
                    )
                ),
                static=True,
                strict=True,
            )
        if data.get("event") != "step":
            self.recording.log(
                "events",
                rr.TextLog(
                    json.dumps(event_value(record), ensure_ascii=False),
                    level="ERROR" if data.get("error") else "INFO",
                ),
                strict=True,
            )
        rendered = self._joints(data.get("action"), "target")
        for name, value in data.items():
            if isinstance(value, (int, float, np.number)) and not isinstance(
                value, (bool, np.bool_)
            ):
                self.recording.log(
                    f"epochs/{self.epoch}/metrics/{_name(name)}",
                    rr.Scalars(float(value)),
                    strict=True,
                )
                rendered = True
        state_time = _state_time(observation)
        self._source(
            _clock(observation),
            round(state_time * 1e9) if state_time is not None else None,
        )
        positions = _mapping(observation.get("state")).get("joint_pos")
        if self._joints(positions, "actual"):
            self._pose(positions)
            rendered = True
        rendered = self._state(observation) or rendered
        entities = {
            key: self._sample(record, observation, key, array)
            for key, array in samples.items()
        }
        known = self._epochs.get(self.epoch)
        if (rendered or samples) and (known is None or set(samples) - known):
            self._epochs.setdefault(self.epoch, set()).update(samples)
            self._layout()
        return entities

    def finish(self):
        if not self.live:
            self.recording.send_blueprint(self.blueprint)
