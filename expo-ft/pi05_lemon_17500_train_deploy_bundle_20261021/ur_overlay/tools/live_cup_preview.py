#!/usr/bin/env python3
"""实时显示 cam0 图像并叠加杯口分割结果；只读，不控制机械臂。"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from calibrate_cup_ur import CameraRobotNode, ros_init


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "grasp/models/rim_finetuned_20261006/cup.pt"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--confidence", type=float, default=.30)
    parser.add_argument("--depth-scale", type=float, default=.001)
    parser.add_argument("--timeout", type=float, default=10.)
    parser.add_argument("--color-topic", default="/cam0/color/image_raw")
    parser.add_argument("--depth-topic", default="/cam0/depth/image_raw")
    parser.add_argument("--info-topic", default="/cam0/color/camera_info")
    parser.add_argument("--depth-info-topic", default="/cam0/depth/camera_info")
    args = parser.parse_args(argv)

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("请先在 UR .venv 安装 ultralytics 和 torch") from exc

    model = YOLO(str(Path(args.model).expanduser()))
    rclpy, owns = ros_init()
    node = CameraRobotNode(args.color_topic, args.depth_topic, args.info_topic,
                           args.depth_info_topic, "left_base", "left_tool0")
    last_generation = -1
    fps_ema = 0.0
    try:
        node.wait(lambda: node.latest_color is not None and node.latest_info is not None,
                  args.timeout)
        while True:
            t0 = time.monotonic()
            node.spin(.01)
            if node.latest_color is None or node.color_generation == last_generation:
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                continue
            last_generation = node.color_generation
            image = node.bridge.imgmsg_to_cv2(node.latest_color, desired_encoding="bgr8")
            vis = image.copy()
            prediction = model.predict(image, conf=args.confidence, iou=.45,
                                       max_det=1, verbose=False)[0]
            detected = False
            if prediction.boxes is not None and len(prediction.boxes) == 1:
                score = float(prediction.boxes.conf[0].cpu().item())
                if prediction.masks is not None and len(prediction.masks.xy) == 1:
                    polygon = np.asarray(prediction.masks.xy[0], dtype=np.float32)
                    if len(polygon) >= 5:
                        contour = np.round(polygon).astype(np.int32).reshape(-1, 1, 2)
                        cv2.polylines(vis, [contour], True, (0, 255, 0), 2)
                        ellipse = cv2.fitEllipse(polygon)
                        cv2.ellipse(vis, ellipse, (0, 255, 255), 3)
                        center = tuple(int(round(v)) for v in ellipse[0])
                        cv2.drawMarker(vis, center, (0, 0, 255), cv2.MARKER_CROSS, 24, 3)
                        depth_m = None
                        if node.latest_depth is not None:
                            depth = np.asarray(node.bridge.imgmsg_to_cv2(
                                node.latest_depth, desired_encoding="passthrough"))
                            if depth.shape[:2] == image.shape[:2]:
                                u, v = center
                                radius = max(2, int(round(min(ellipse[1]) * .08)))
                                patch = depth[max(0, v-radius):v+radius+1,
                                              max(0, u-radius):u+radius+1]
                                scale = args.depth_scale if depth.dtype == np.uint16 else 1.0
                                valid = patch[np.isfinite(patch) & (patch > 0)] * scale
                                if valid.size >= 10:
                                    depth_m = float(np.median(valid))
                        label = f"cup rim  conf={score:.2f}"
                        if depth_m is not None:
                            label += f"  depth={depth_m:.3f}m"
                        cv2.putText(vis, label, (24, 42), cv2.FONT_HERSHEY_SIMPLEX,
                                    1.0, (0, 255, 0), 2, cv2.LINE_AA)
                        detected = True
            if not detected:
                cv2.putText(vis, "cup rim: not detected", (24, 42),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
            dt = max(time.monotonic() - t0, 1e-6)
            fps = 1.0 / dt
            fps_ema = fps if not fps_ema else .1 * fps + .9 * fps_ema
            cv2.putText(vis, f"{fps_ema:.1f} FPS   q/Esc quit",
                        (24, vis.shape[0] - 22), cv2.FONT_HERSHEY_SIMPLEX,
                        .75, (220, 220, 220), 2, cv2.LINE_AA)
            cv2.imshow("cam0 cup rim preview", vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        node.close()
        cv2.destroyAllWindows()
        if owns:
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
