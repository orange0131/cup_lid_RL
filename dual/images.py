"""Align camera receipt timestamps to control targets on the recorder's ROS clock."""

import numpy as np


def align(stamps, events):
    iterator = iter(events)
    following = next(iterator, None)
    last = {}
    prev = 0
    for i, stamp in enumerate(stamps):
        while following is not None and following[0] <= stamp:
            t, cam, frame = following
            if t < prev:
                raise ValueError("Nonmonotonic ROS clock")
            prev = t
            last[cam] = (t, frame)
            following = next(iterator, None)
        if len(last) < 3:
            if stamp - stamps[0] > 200_000_000:
                raise ValueError("Incomplete RGB startup")
            continue
        times, frames = zip(*(last[j] for j in range(3)), strict=True)
        if stamp - min(times) > 200_000_000:
            raise ValueError(f"Stale camera at frame {i}")
        yield i, times, frames


def events(path):
    import rosbag2_py
    import cv2
    from sensor_msgs.msg import Image
    from rclpy.serialization import deserialize_message
    from deploy.fr3_sharpa_control.export_video import decode_image
    from single_franka.schema import letterbox

    topics = [f"/cam{i}/color/image_raw" for i in range(3)]
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(path / "rosbag"), storage_id="sqlite3"),
        rosbag2_py.ConverterOptions("", ""),
    )
    reader.set_filter(rosbag2_py.StorageFilter(topics=topics))
    while reader.has_next():
        topic, raw, t = reader.read_next()
        bgr = decode_image(deserialize_message(raw, Image))
        rgb = letterbox(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        ok, compressed = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise ValueError("RGB encode failed")
        yield t, topics.index(topic), compressed.tobytes()


def pack(path, stamps):
    ids, times, values = [], [], bytearray()
    offsets = [0]
    for i, t, frames in align(stamps, events(path)):
        ids.append(i)
        times.append(t)
        for frame in frames:
            values.extend(frame)
            offsets.append(len(values))
    if not ids:
        raise ValueError("No aligned RGB")
    return dict(
        rgb_indices=np.array(ids),
        rgb_ns=np.array(times),
        offsets=np.array(offsets),
        jpeg=np.frombuffer(values, dtype=np.uint8),
    )
