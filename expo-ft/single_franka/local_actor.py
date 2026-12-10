"""Local EXPO actor bridge: real-time inference stays off the learner connection."""

import argparse
import inspect
import json
import logging
import os
from pathlib import Path
import threading
import time

import jax
from openpi_client import msgpack_numpy
from websockets.sync.client import connect
from websockets.exceptions import InvalidHandshake

from expo_ft.env.env_client import EnvClient
from single_franka.policy_transfer import PolicyReceiver


def connect_learner(uri):
    options = dict(compression=None, max_size=None, open_timeout=10)
    if "ping_interval" in inspect.signature(connect).parameters:
        options["ping_interval"] = None
    return connect(uri, **options)


class ActorBridge:
    def __init__(self, policy, task, downstream, output, *, stream_port=None):
        self.policy, self.task, self.downstream = policy, task, downstream
        self.receiver = PolicyReceiver(task.control_contract.to_dict(), self.install)
        self.thread = None
        self.cancel = threading.Event()
        self.lock = threading.Lock()
        self.status = dict(state="idle")
        self.env_id = None
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.inference_calls = 0
        self.stream_episode = None
        self.stream = None
        if stream_port is not None:
            if not getattr(policy, "clean_prefix", False):
                raise ValueError("duplex inference requires the Sharpa profile")
            from single_franka.actor_stream import ActorStream

            self.stream = ActorStream(
                policy,
                task.control_contract.to_dict(),
                self.stream_epoch,
                port=stream_port,
                on_timing=self.stream_timing,
            )
        if getattr(policy, "clean_prefix", False):
            policy.latest_observation = (
                self.stream.latest_observation
                if self.stream
                else self.latest_observation
            )

    def stream_epoch(self):
        return dict(
            episode_id=self.stream_episode,
            policy_version=self.receiver.version,
            policy_run_id=self.receiver.run_id,
        )

    def stream_timing(self, timing):
        with (self.output / "inference_timing.jsonl").open("a") as stream:
            stream.write(
                json.dumps(dict(version=self.receiver.version, **timing)) + "\n"
            )

    def latest_observation(self):
        response = self.rpc("rtc_latest_observation", dict(env_id=self.env_id))
        return response["observation"], response["source_state_time_s"]

    def install(self, params, manifest):
        if self.thread is not None and self.thread.is_alive():
            raise RuntimeError("policy installation is only allowed between episodes")
        install = lambda: self.policy.install(params, manifest)
        timing = self.stream.execute(install) if self.stream else install()
        logging.info(
            "LOCAL_ACTOR_POLICY_READY: version=%d timing=%s",
            manifest["version"],
            timing,
        )
        with (self.output / "policy_versions.jsonl").open("a") as stream:
            stream.write(
                json.dumps(
                    dict(
                        version=manifest["version"], run_id=manifest["run_id"], **timing
                    )
                )
                + "\n"
            )
        return timing

    def rpc(self, operation, fields):
        return self.downstream._call_operation(operation, fields)

    def work(self):
        answered = set()
        try:
            while not self.cancel.is_set():
                response = self.rpc("rtc_poll", dict(env_id=self.env_id))
                pending = response.pop("inference", None)
                with self.lock:
                    self.status = response
                if response["state"] != "running":
                    self.stream_episode = None
                    return
                if self.stream is not None:
                    if pending is not None:
                        raise ValueError("stream inference leaked into control polling")
                    self.cancel.wait(0.1)
                    continue
                if pending is not None and pending["request_id"] not in answered:
                    started = time.monotonic()
                    context = pending.get("rtc_context")
                    if context is None:
                        raise ValueError(
                            "local deployment omitted negotiated RTC context"
                        )
                    actions = self.policy(pending["observation"], rtc_context=context)
                    seconds = time.monotonic() - started
                    self.rpc(
                        "rtc_result",
                        dict(
                            env_id=self.env_id,
                            episode_id=response["episode_id"],
                            request_id=pending["request_id"],
                            actions=actions,
                            rtc_guidance=self.policy.last_rtc_info,
                        ),
                    )
                    answered.add(pending["request_id"])
                    self.inference_calls += 1
                    with (self.output / "inference_timing.jsonl").open("a") as stream:
                        info = self.policy.last_rtc_info
                        stream.write(
                            json.dumps(
                                dict(
                                    call=self.inference_calls,
                                    seconds=seconds,
                                    version=self.receiver.version,
                                    run_id=self.receiver.run_id,
                                    guided=info["guided"],
                                    delay_steps=info["delay_steps"],
                                    overlap_steps=info["overlap_steps"],
                                    selected_candidate=info["selected_candidate"],
                                )
                            )
                            + "\n"
                        )
                else:
                    self.cancel.wait(0.005)
        except BaseException as error:
            self.stream_episode = None
            logging.exception("Local actor failed; closing deployment connection")
            with self.lock:
                self.status = {**self.status, "state": "error", "error": str(error)}
            self.downstream.close()

    def handle(self, request):
        op = request["operation"]
        if op == "policy_begin":
            if self.thread is not None and self.thread.is_alive():
                raise RuntimeError("policy transfer requested during motion")
            logging.info(
                "POLICY_RECEIVE_BEGIN: version=%s", request["manifest"]["version"]
            )
            return self.receiver.begin(request["manifest"])
        if op == "policy_chunk":
            return self.receiver.chunk(
                **{k: request[k] for k in ("path", "offset", "data", "sha256")}
            )
        if op == "policy_reuse":
            return self.receiver.reuse(request["path"], request["sha256"])
        if op == "policy_commit":
            return self.receiver.commit(request["run_id"], request["version"])
        if op == "create_env":
            if self.env_id is not None:
                raise ValueError("duplicate external actor environment")
            if request.get("external_actor_protocol") != 1:
                raise ValueError("learner must support external actor protocol 1")
            if request.get("contract") != self.task.control_contract.to_dict():
                raise ValueError(
                    "local/learner action, reward, checkpoint contract mismatch"
                )
            # Defer deployment connection until the first complete policy has warmed up.
            self.env_id = "single_franka_cap"
            return dict(
                env_id=self.env_id,
                task_description=self.task.language_instruction,
                deferred_reward_protocol=1,
                external_actor_protocol=1,
            )
        if op == "actor_validate":

            def validate():
                if "seed" in request:
                    self.policy.rng = jax.random.key(request["seed"])
                context = dict(protocol=1, has_previous=False)
                actions = self.policy(
                    self.policy.observation, rtc_context=context, warmup=True
                )
                return dict(
                    actions=actions,
                    version=self.receiver.version,
                    inference=self.policy.last_rtc_info,
                    device=str(jax.devices()[0]),
                )

            return self.stream.execute(validate) if self.stream else validate()
        if self.receiver.version < 0 or request.get("env_id") != self.env_id:
            raise RuntimeError(
                "install a complete policy and create the environment first"
            )
        if op == "reset":
            if self.thread is not None:
                self.thread.join(timeout=2)
                if self.thread.is_alive():
                    raise RuntimeError("previous actor episode is still running")
            if self.status["state"] == "idle":
                _, prompt = self.downstream.create_env(
                    dict(
                        example_action=[
                            [0.0]
                            * self.task.control_contract.to_dict().get(
                                "physical_action_dim", 7
                            )
                        ],
                        env_usage="train",
                        contract=self.task.control_contract.to_dict(),
                        deferred_reward_protocol=1,
                        rtc_guidance_protocol=1,
                        **(
                            dict(rtc_prefix_protocol=1)
                            if getattr(self.policy, "clean_prefix", False)
                            else {}
                        ),
                        rtc_inference_budget_s=self.policy.rtc_inference_budget_s,
                        **(
                            dict(rtc_stream_protocol=1, rtc_fixed_prefix_steps=10)
                            if self.stream
                            else {}
                        ),
                    )
                )
                if prompt != self.task.language_instruction:
                    raise ValueError("local deployment prompt mismatch")
            stream_fields = {}
            if self.stream is not None:
                import uuid

                self.stream_episode = uuid.uuid4().hex
                stream_fields = dict(rtc_stream_epoch=self.stream_epoch())
            response = self.rpc(
                "reset",
                dict(
                    env_id=self.env_id,
                    rtc_inference_budget_s=self.policy.rtc_inference_budget_s,
                    **stream_fields,
                ),
            )
            self.status = dict(
                state="running", episode_id=response["episode_id"], count=0, error=None
            )
            self.thread = threading.Thread(
                target=self.work, name="local-expo-inference", daemon=True
            )
            self.thread.start()
            return response
        if op == "rtc_poll":
            with self.lock:
                return {
                    **self.status,
                    "inference": None,
                    "local_actor_version": self.receiver.version,
                }
        if op in ("rtc_episode", "rtc_ack", "rtc_discard_ack", "rtc_abort_ack"):
            if self.thread is not None:
                self.thread.join(timeout=2)
                if self.thread.is_alive():
                    raise RuntimeError(
                        "episode upload requires confirmed local completion"
                    )
            return self.rpc(op, {k: v for k, v in request.items() if k != "operation"})
        raise ValueError("unsupported external actor operation: " + str(op))

    def close(self):
        self.cancel.set()
        self.stream_episode = None
        if self.stream is not None:
            self.stream.close()
        self.downstream.close()
        if self.thread is not None:
            self.thread.join(timeout=2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learner_uri", default="ws://127.0.0.1:18102")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--profile", choices=("cap", "sharpa"), default="cap")
    parser.add_argument("--deployment_port", type=int, default=8102)
    parser.add_argument("--inference_stream_port", type=int)
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path(".deploy/local-actor") / time.strftime("%Y%m%d_%H%M%S"),
    )
    parser.add_argument("--rtc_guidance_beta", type=float, default=5)
    args = parser.parse_args(argv)
    os.environ["EXPO_SFT_CHECKPOINT"] = str(args.checkpoint.resolve())
    if args.profile == "sharpa":
        from configs.task.single_franka_sharpa import get_config
        from single_franka.sharpa_rl import load
    else:
        from configs.task.single_franka_rtc import get_config
        from single_franka.data import load
    from single_franka.distributed_policy import DistributedPolicy

    if len(jax.devices()) != 1 or jax.devices()[0].platform != "gpu":
        raise ValueError("local actor requires one visible GPU")
    logging.basicConfig(level=logging.INFO, force=True)
    task = get_config()
    if task.synthetic_validation:
        raise ValueError("local actor requires recorded initialization data")
    observation = load(args.dataset, task)[0]["observations"]
    policy = DistributedPolicy(
        args.checkpoint.resolve(),
        observation,
        beta=args.rtc_guidance_beta,
        sharpa=args.profile == "sharpa",
    )
    bridge = ActorBridge(
        policy,
        task,
        EnvClient("127.0.0.1", args.deployment_port, strict_rpc=True),
        args.output_dir,
        stream_port=args.inference_stream_port,
    )
    packer = msgpack_numpy.Packer()
    try:
        deadline = time.monotonic() + 600
        logging.info("Waiting for learner at %s (startup only)", args.learner_uri)
        while True:
            try:
                connection = connect_learner(args.learner_uri)
                break
            except (OSError, InvalidHandshake):
                if time.monotonic() >= deadline:
                    raise
                time.sleep(1)
        with connection as socket:
            logging.info(
                "LOCAL_ACTOR_CONNECTED: %s; waiting for learner policy",
                args.learner_uri,
            )
            for raw in socket:
                request = msgpack_numpy.unpackb(raw)
                try:
                    response = bridge.handle(request)
                except BaseException as error:
                    socket.send(packer.pack(dict(status="error", message=str(error))))
                    raise
                socket.send(packer.pack(response))
    finally:
        bridge.close()


if __name__ == "__main__":
    main()
