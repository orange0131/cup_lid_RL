"""Post-episode JEV review on the robot workstation. No control-loop calls."""

import base64
import hashlib
import json
import math
import os
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

import numpy as np

from .replay import REWARDS, require_lid
from .setup import LOCAL

MODEL = "typesafe/jev-1.14"
ENDPOINT = "https://openrouter.ai/api/alpha/decisions"
THRESHOLD = 0.80
QUESTIONS = {
    "progress": {
        "type": "choice",
        "instructions": "Classify the FINAL assembly of the transparent tea cup. Use the final left wrist close-up first. A complete shaker has a wide shiny domed lid AND a tall silver cylindrical cap rising above it with a solid flat reflective top. The cap looks like an upside-down small metal shot glass. A bare dome has only a short neck with an exposed dark perforated strainer. Ignore reflections. The robot may still hold or press the cup. Judge visible seating, not an airtight seal. Only the last state counts.",
        "criteria": {
            "success": "Both parts installed: wide silver dome seated on the cup AND tall cylindrical metal cap covering the strainer on top.",
            "large_only": "Dome seated, but the strainer or hole on top remains exposed, or its small cap is visibly loose.",
            "failure": "Open cup rim with no seated dome, or dome clearly misaligned.",
            "unknown": "Occlusion prevents deciding which pieces are fitted.",
        },
    }
}


def sample_rows(data):
    require_lid(data)
    n = len(data["rgb_indices"])
    if n < 3:
        raise ValueError("Missing lid frames")
    # Include the approach, with denser wrist evidence near the end of capping.
    return np.unique(
        np.r_[
            np.linspace(0, n - 1, min(n, 12), dtype=int),
            np.linspace(int((n - 1) * 0.8), n - 1, min(n, 12), dtype=int),
        ]
    ).tolist()


def encode_view(jpg):
    import cv2

    image = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
    if image is None or image.shape != (224, 224, 3):
        raise ValueError("Invalid replay image")
    resized = cv2.resize(image, (280, 280), interpolation=cv2.INTER_LINEAR)
    ok, encoded = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("JEV image encoding failed")
    return dict(type="image", format="jpg", data_base64=base64.b64encode(encoded).decode())


def payload(data):
    rows = sample_rows(data)
    assets = {}
    for row, prefix, cams in [
        (rows[-3], "before", [(1, "left")]),
        (rows[-1], "final", [(0, "front"), (2, "right"), (1, "left")]),
    ]:
        for j, cam in cams:
            n = row * 3 + j
            lo, hi = data["offsets"][n : n + 2]
            assets[prefix + "_" + cam] = encode_view(data["jpeg"][lo:hi])
    state = {
        "earlier_left_wrist_for_context": "before_left",
        "last_front": "final_front",
        "last_right_wrist": "final_right",
        "last_left_wrist_primary": "final_left",
    }
    return dict(model=MODEL, state=state, assets=assets, questions=QUESTIONS)


def parse(response):
    answers = response.get("answers") if isinstance(response, dict) else None
    if not isinstance(answers, dict):
        raise ValueError("Invalid JEV response")
    result = {}
    for name, question in QUESTIONS.items():
        a = answers.get(name)
        if not isinstance(a, dict) or a.get("type") != "choice":
            raise ValueError(f"Missing JEV answer: {name}")
        choice, probs = a.get("choice"), a.get("probabilities")
        if (
            not isinstance(choice, str)
            or not isinstance(probs, dict)
            or choice not in probs
            or any(
                k not in question["criteria"]
                or type(v) not in (int, float)
                or not math.isfinite(v)
                or not 0 <= v <= 1
                for k, v in probs.items()
            )
            or sum(probs.values()) > 1.000001
            or probs[choice] < max(probs.values())
        ):
            raise ValueError(f"Invalid JEV probabilities: {name}")
        result[name] = dict(choice=choice, probability=probs[choice])
    progress = result["progress"]
    suggestion = (
        progress["choice"]
        if (progress["choice"] in REWARDS and progress["probability"] >= THRESHOLD)
        else None
    )
    return dict(**result, suggestion=suggestion, model=MODEL, threshold=THRESHOLD)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def post(body, key):
    request = Request(
        ENDPOINT,
        data=body,
        headers={
            "Authorization": "Bearer " + key,
            "Content-Type": "application/json",
            "TypeSafe-Danger-Zone-Images": "true",
            "TypeSafe-Danger-Zone-Long-Context": "true",
        },
    )
    try:
        with build_opener(NoRedirect).open(request, timeout=90) as response:
            raw = response.read(2 * 1024 * 1024 + 1)
    except HTTPError as exc:
        raise RuntimeError(f"JEV HTTP {exc.code}") from None
    except (URLError, OSError):
        raise RuntimeError("JEV 请求失败") from None
    if len(raw) > 2 * 1024 * 1024:
        raise ValueError("Oversized JEV response")
    return json.loads(raw)


def assess(data):
    path = LOCAL / "jev.key"
    key = os.environ.get("OPENROUTER_API_KEY") or (
        path.read_text().strip() if path.is_file() else ""
    )
    if not key or not key.isascii() or not key.isprintable() or any(c.isspace() for c in key):
        raise ValueError("未配置有效的 JEV 密钥")
    request = payload(data)
    body = json.dumps(request, ensure_ascii=False, allow_nan=False).encode()
    if len(body) > 30 * 1024 * 1024:
        raise ValueError("Oversized JEV request")
    decision = parse(post(body, key))
    decision.update(
        request_sha256=hashlib.sha256(body).hexdigest(),
        frame_count=2,
        image_count=len(request["assets"]),
    )
    return decision


LABELS = {
    "success": "大盖和小帽均已盖紧",
    "large_only": "大盖已盖好，小帽未盖好",
    "failure": "大盖未盖好",
    "drop": "盖杯时掉盖或松脱",
    "spill": "盖杯时洒漏、倒杯或掉杯",
    "unknown": "无法判断",
}


def choose(prompt, options):
    while True:
        response = input(prompt).strip()
        if response in options:
            return response
        print("请输入菜单中的数字。")


def confirm(decision):
    suggestion = decision.get("suggestion")
    if suggestion is not None:
        verdict = "成功" if suggestion == "success" else "未完整成功"
        print(f"JEV 判定【{verdict}】{LABELS[suggestion]}  {REWARDS[suggestion]:+.2f}")
    if "progress" in decision:
        item = decision["progress"]
        print(f"盖杯状态  {LABELS[item['choice']]}  {item['probability']:.1%}")
    print("仅核验盖杯阶段。若本阶段发生掉盖或洒漏，请手动选择事故项。")
    if suggestion is not None:
        action = choose("1 确认建议   2 修改评分   0 跳过 > ", {"1", "2", "0"})
        if action != "2":
            return suggestion if action == "1" else None
    else:
        print("JEV 暂无可靠结论，请按现场结果选择。")
    options = {str(i): name for i, name in enumerate(REWARDS, 1)}
    for number, name in options.items():
        print(f"{number}  {LABELS[name]}  {REWARDS[name]:+.2f}")
    options["0"] = None
    return options[choose("0  跳过     请输入评分编号 > ", options)]


def human_review(data):
    try:
        decision = assess(data)
    except (ValueError, RuntimeError, OSError, EOFError) as error:
        print(f"JEV 未能给出评分（{type(error).__name__}），可直接人工核验。")
        decision = {"error": type(error).__name__, "model": MODEL, "suggestion": None}
    try:
        result = confirm(decision)
    except EOFError:
        result = None
    return result, decision
