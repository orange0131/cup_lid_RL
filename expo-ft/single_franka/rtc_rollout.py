"""Pull inference requests and complete local-control episodes over the existing RPC."""

import logging
import time

import numpy as np

from single_franka.episode_transport import ENCODING, decode_page


def collect_episode(client, env_id, sample, *, max_steps=400, task_reward=None, check_error=None, control_contract=None):
    physical_dim = 7 if control_contract is None else control_contract["physical_action_dim"]
    state_dim = physical_dim if control_contract is None else control_contract.get("raw_state_dim", physical_dim)
    episode_id, answered = None, set()
    while True:
        if check_error is not None:
            check_error()
        response = client._call_operation("rtc_poll", {"env_id": env_id})
        if check_error is not None:
            check_error()
        if episode_id is None:
            episode_id = response["episode_id"]
        if not episode_id or response["episode_id"] != episode_id:
            raise ValueError("RTC episode changed while collecting")
        if response["state"] == "error":
            if response.get("episode_recovery_protocol") == 1:
                return dict(
                    episode_id=episode_id,
                    discarded=True,
                    aborted=True,
                    reason=response.get("error"),
                )
            raise RuntimeError("local RTC aborted: " + str(response.get("error")))
        if response["state"] == "discarded":
            return dict(episode_id=episode_id, discarded=True, reason=response.get("discard_reason"))
        if response["state"] == "done":
            break
        if response["state"] != "running":
            raise ValueError("unexpected RTC episode state")
        pending = response.get("inference")
        if pending is not None and pending["request_id"] not in answered:
            context = pending.get("rtc_context")
            if getattr(sample, "rtc_guidance_enabled", False) and context is None:
                raise RuntimeError("negotiated RTC guidance context missing")
            kwargs = {} if context is None else dict(rtc_context=context)
            actions = np.asarray(sample(pending["observation"], **kwargs), dtype=np.float32)
            if actions.shape != (50, physical_dim) or not np.isfinite(actions).all():
                raise ValueError("invalid EXPO action chunk")
            client._call_operation(
                "rtc_result",
                dict(
                    env_id=env_id,
                    episode_id=episode_id,
                    request_id=pending["request_id"],
                    actions=actions,
                    **({"rtc_guidance": sample.last_rtc_info} if context is not None else {}),
                ),
            )
            answered.add(pending["request_id"])
        else:
            time.sleep(0.01)
    rows, result = [], None
    total = response["count"]
    if type(total) is not int or not 1 <= total <= max_steps:
        raise ValueError("invalid bounded episode length")
    encoding = ENCODING if ENCODING in response.get("episode_encodings", []) else None
    started = time.monotonic()
    rpc_s = decode_s = encode_s = image_bytes = pages = 0
    while len(rows) < total:
        if check_error is not None:
            check_error()
        fields = dict(env_id=env_id, episode_id=episode_id, offset=len(rows))
        if encoding:
            fields["encoding"] = encoding
        rpc_started = time.monotonic()
        result = client._call_operation(
            "rtc_episode", fields
        )
        rpc_s += time.monotonic() - rpc_started
        decode_started = time.monotonic()
        if result.get("encoding") != encoding:
            raise ValueError("RTC episode encoding changed during upload")
        page = decode_page(result) if encoding else result["transitions"]
        decode_s += time.monotonic() - decode_started
        encode_s += result.get("encode_s", 0)
        image_bytes += len(result.get("image_blob", b""))
        pages += 1
        if (
            result["episode_id"] != episode_id
            or result["offset"] != len(rows)
            or result["total"] != total
            or not page
            or len(rows) + len(page) > total
        ):
            raise ValueError("inconsistent RTC episode page")
        rows.extend(page)
    validation_started = time.monotonic()
    validate_episode(rows, result["success"], task_reward=task_reward, action_dim=physical_dim, state_dim=state_dim)
    if task_reward is not None and "terminal_rewards" in task_reward:
        if not task_reward.get("milestone_rewards_enabled", True) and result["reward_events"]:
            raise ValueError("uncalibrated milestone rewards must not enter replay")
        validate_event_order(result["reward_events"], task_reward=task_reward)
    if any(row.get("is_hil", False) for row in rows) and result.get("human_assisted") is False:
        raise ValueError("human actions cannot be reported as autonomous success")
    assisted = bool(result.get("human_assisted", False) or any(row.get("is_hil", False) for row in rows))
    for row in rows:
        # Task outcome/reward remains factual even if a human rescued the task.
        # VLA supervision requires a separate, server-derived eligibility label.
        row["episode_success"] = bool(result["success"])
        row["episode_human_assisted"] = assisted
        row["vla_eligible"] = bool(result["success"] and not assisted and
                                   row.get("action_metadata", {}).get("control_source") == "policy")
    transfer_timing = dict(
        upload_total_s=time.monotonic() - started,
        upload_rpc_s=rpc_s, upload_encode_s=encode_s, upload_decode_s=decode_s,
        upload_validate_s=time.monotonic() - validation_started,
        upload_pages=pages, upload_image_bytes=image_bytes,
    )
    logging.info("RTC upload: encoding=%s steps=%d timing=%s", encoding or "legacy", total, transfer_timing)
    return dict(
        episode_id=episode_id,
        transitions=rows,
        success=result["success"],
        human_assisted=assisted,
        reward_events=result["reward_events"],
        control_timing=result.get("control_timing", {}),
        transfer_timing=transfer_timing,
    )


def validate_event_order(events, *, task_reward=None):
    positions = {}
    for event in events:
        name = event["event_id"]
        stamp, index = event.get("episode_seconds"), event.get("transition_index")
        if (name in positions or isinstance(stamp, bool) or not isinstance(stamp, (int, float))
                or not np.isfinite(stamp) or stamp <= 0
                or isinstance(index, bool) or not isinstance(index, int) or index < 0):
            raise ValueError("invalid task reward event time or duplicate event")
        positions[name] = stamp, index
    for name in ("at_cup", "drop"):
        if name in positions and (
            "lift" not in positions
            or positions["lift"][0] >= positions[name][0]
            or positions["lift"][1] > positions[name][1]
        ):
            raise ValueError("reward event requires an earlier lift")
    dependencies = {} if task_reward is None else task_reward.get("milestone_dependencies", {})
    for name, required in dependencies.items():
        if name in positions and any(
            parent not in positions
            or positions[parent][0] >= positions[name][0]
            or positions[parent][1] > positions[name][1]
            for parent in required
        ):
            raise ValueError("reward event violates configured milestone order")


def validate_episode(rows, success, *, task_reward=None, action_dim=7, state_dim=7):
    terminal_reward = float(success)
    if task_reward is not None:
        provenance = rows[-1].get("action_metadata", {}).get("reward_provenance", {})
        if task_reward.get("review_all_outcomes", False) and provenance.get("source") != "human_review":
            raise ValueError("uncalibrated task requires human reward review")
        value = provenance.get("terminal_reward")
        if (provenance.get("reward_version") != task_reward["version"]
                or provenance.get("label") != ("success" if success else "failure")
                or isinstance(value, bool) or not isinstance(value, (int, float))
                or not np.isfinite(value)):
            raise ValueError("invalid terminal reward provenance")
        terminal_rewards = task_reward.get("terminal_rewards")
        if terminal_rewards is not None:
            outcome = provenance.get("terminal_outcome")
            valid = (
                outcome in terminal_rewards
                and outcome in (("success",) if success else ("failure", "cup_toppled"))
                and value == terminal_rewards[outcome]
            )
            if provenance.get("source") == "jev":
                p = provenance.get("reward_probability")
                valid = valid and (
                    isinstance(p, (int, float)) and not isinstance(p, bool)
                    and np.isfinite(p) and task_reward["minimum_probability"] <= p <= 1
                )
            elif provenance.get("source") != "human_review":
                valid = False
        elif provenance.get("source") == "human_review":
            valid = value == float(success)
        elif provenance.get("source") == "jev":
            p = provenance.get("reward_probability")
            valid = value == 0 if not success else (
                isinstance(p, (int, float)) and not isinstance(p, bool)
                and task_reward["minimum_probability"] < p <= 1 and value == p
            )
        else:
            valid = False
        if not valid:
            raise ValueError("invalid weighted terminal reward")
        terminal_reward = value
    last_time = -float("inf")
    for index, row in enumerate(rows):
        action = np.asarray(row["actions"])
        source = row.get("action_metadata", {}).get("control_source")
        if source is not None and (source not in ("policy", "human", "acquiring", "hold", "ending") or bool(row.get("is_hil")) != (source == "human")):
            raise ValueError("inconsistent intervention control source")
        stamp = row["source_time"]
        terminal = index == len(rows) - 1
        if (
            action.shape != (action_dim,)
            or not np.isfinite(action).all()
            or not np.isfinite(stamp)
            or stamp <= last_time
        ):
            raise ValueError("invalid actual action or source time")
        last_time = stamp
        if (
            row["dones"] != terminal
            or row["masks"] != float(not terminal)
            or row["rewards"] != (terminal_reward if terminal else 0.0)
        ):
            raise ValueError("inconsistent terminal reward/continuation")
        for obs in (row["observations"], row["next_observations"]):
            state = np.asarray(obs["observation/state"])
            if state.shape != (state_dim,) or not np.isfinite(state).all():
                raise ValueError("invalid measured state")
            for key in ("observation/image", "observation/wrist_image"):
                image = np.asarray(obs[key])
                if image.shape != (224, 224, 3) or image.dtype != np.uint8:
                    raise ValueError("invalid recorded image")
