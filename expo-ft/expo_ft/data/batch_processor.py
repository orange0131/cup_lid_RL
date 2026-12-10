"""BatchProcessor: fetches and mixes training batches from replay buffers."""
import jax

from expo_ft.agents import restore_replay_buffer
from expo_ft.agents.alg.batch_utils import vla_supervision_fields
from expo_ft.data.replay_buffer import PiReplayBuffer
from expo_ft.utils.train_utils import clear_batch, combine_batches


class BatchProcessor:
    """Builds critic and optional actor batches for one gradient update.

    Modes:
    - online only (offline_ratio=0): all samples from the online replay buffer
    - mixed (0 < offline_ratio < 1): shuffled online + offline critic batches
    - RTCLearner (use_dagger_hil_sampling): critic batch from replay; actor from HIL chunks
    """
    def __init__(
        self,
        replay_buffer: PiReplayBuffer,
        offline_replay_buffer: PiReplayBuffer,
        data_sharding,
        batch_size: int,
        utd_ratio: int,
        offline_ratio: float,
        actor_success_only: bool,
        use_dagger_hil_sampling: bool,  # True for RTCLearner: actor batch from HIL chunks only
        dataset=None,
        prefetch_batches=3,
        vla_expert_pool=None,
        vla_expert_batch_size=0,
        vla_autonomous_only=False,
        vla_allow_missing=False,
    ):
        if vla_expert_pool is not None:
            if (offline_ratio != 0 or not actor_success_only or use_dagger_hil_sampling
                    or not 0 < vla_expert_batch_size < batch_size
                    or (dataset is not None and len(dataset) > 0)):
                raise ValueError("separate VLA experts require success-only actor and online-only RL batches")
        elif vla_expert_batch_size:
            raise ValueError("VLA expert batch size requires an expert pool")
        self.vla_expert_pool = vla_expert_pool
        self.vla_expert_batch_size = vla_expert_batch_size
        self.vla_autonomous_only = vla_autonomous_only
        self.vla_allow_missing = vla_allow_missing
        self.actor_batch_info = {}
        if dataset is not None:
            # offline_ratio=0: seed demos into the online replay buffer only.
            if offline_ratio == 0 or use_dagger_hil_sampling:
                replay_buffer.insert_dataset(dataset)
            if offline_ratio != 0:
                offline_replay_buffer.insert_dataset(dataset)

        self.replay_buffer = replay_buffer
        self.offline_replay_buffer = offline_replay_buffer
        self.data_sharding = data_sharding
        self.batch_size = batch_size
        self.utd_ratio = utd_ratio
        self.offline_ratio = offline_ratio
        self.actor_success_only = actor_success_only
        self.use_dagger_hil_sampling = use_dagger_hil_sampling

        replay_batch_multiplier = 1.0 if use_dagger_hil_sampling else (1 - offline_ratio)
        self.replay_iterator = replay_buffer.get_iterator(
            queue_size=prefetch_batches,
            sample_args={
                "batch_size": int(batch_size * utd_ratio * replay_batch_multiplier),
            },
            data_sharding=data_sharding,
        )

        self.offline_iterator = None
        if offline_ratio > 0 and not use_dagger_hil_sampling:
            self.offline_iterator = offline_replay_buffer.get_iterator(
                queue_size=prefetch_batches,
                sample_args={
                    "batch_size": int(batch_size * utd_ratio * offline_ratio),
                },
                data_sharding=data_sharding,
            )

        self.hil_iterator = None
        if use_dagger_hil_sampling:
            self.hil_iterator = replay_buffer.get_iterator(
                queue_size=prefetch_batches,
                sample_args={"batch_size": batch_size, "hil_only": True},
                data_sharding=data_sharding,
            )

        if actor_success_only and not use_dagger_hil_sampling:
            self._offline_actor_bs = int(batch_size * offline_ratio)
            self._online_actor_bs = batch_size - self._offline_actor_bs

        self._ep_buffer_start = replay_buffer._insert_index

    def insert_transition(self, transition_dict):
        self.replay_buffer.insert(transition_dict)

    def on_episode_start(self):
        self._ep_buffer_start = self.replay_buffer._insert_index

    def on_episode_done(self, success):
        if success:
            self.replay_buffer.mark_episode_success(
                self._ep_buffer_start, self.replay_buffer._insert_index
            )
        self._ep_buffer_start = self.replay_buffer._insert_index

    def restore(self, checkpoint_dir, up_to_step=None):
        """Restore replay buffer from disk and rebuild success marks."""
        restore_replay_buffer(checkpoint_dir, self.replay_buffer, up_to_step=up_to_step)
        self.replay_buffer.restore_success_marks()

    def next_batch(self, combine_rng):
        """Return (critic_batch, actor_batch, new_rng) for one update step."""
        if self.use_dagger_hil_sampling or self.offline_ratio == 0:
            batch = next(self.replay_iterator)
            new_rng = combine_rng
        else:
            online_batch = next(self.replay_iterator)
            offline_batch = next(self.offline_iterator)
            shuffle_key, new_rng = jax.random.split(combine_rng)
            batch = combine_batches(online_batch, offline_batch, rng=shuffle_key)
            clear_batch(online_batch)
            clear_batch(offline_batch)

        batch = self.replay_buffer.apply_data_sharding(batch, self.data_sharding)

        actor_batch = None
        if self.use_dagger_hil_sampling:
            actor_batch = next(self.hil_iterator)
            actor_batch = self.replay_buffer.apply_data_sharding(actor_batch, self.data_sharding)
        elif self.actor_success_only:
            actor_batch = self._sample_success_actor_batch(new_rng)
            if actor_batch is not None:
                new_rng_parts = jax.random.split(new_rng)
                new_rng = new_rng_parts[0]
                actor_batch = self.replay_buffer.apply_data_sharding(
                    actor_batch, self.data_sharding
                )

        return batch, actor_batch, new_rng

    def update_blocked_reason(self):
        """Check eligibility under the caller's replay lock before constructing batches."""
        if self.offline_ratio != 0 or self.use_dagger_hil_sampling:
            return None
        if not len(self.replay_buffer.sampleable_indices()):
            return "replay_window"
        if (self.actor_success_only and not self.vla_allow_missing
                and not len(self.replay_buffer.sampleable_indices(**self._actor_sample_kwargs()))):
            return "success_episode"
        return None

    def _actor_sample_kwargs(self):
        return dict(success_only=True, **({"vla_only": True} if self.vla_autonomous_only else {}))

    def _actor_result(self, batch, expert=0, online=0, mode="no_success_data"):
        self.actor_batch_info = dict(vla_expert_samples=expert, vla_online_success_samples=online,
                                    vla_update=int(batch is not None), vla_batch_mode=mode)
        return batch

    def _sample_buffer(self, buffer, batch_size, **sample_kwargs):
        raw = buffer.sample_jax(batch_size, **sample_kwargs)
        if raw is None:
            return None
        return buffer._convert_to_openpi_format(raw)

    def _sample_success_actor_batch(self, rng):
        sample_kwargs = self._actor_sample_kwargs()
        if self.vla_expert_pool is not None:
            online = self._sample_buffer(
                self.replay_buffer, self.batch_size - self.vla_expert_batch_size,
                **sample_kwargs,
            )
            if online is None:
                if self.vla_allow_missing:
                    # Old demonstrations alone do not justify another VLA
                    # update. Keep learning the critic/editor until eligible
                    # online successes can contribute to distillation.
                    return self._actor_result(None, mode="no_online_success")
                raise RuntimeError("VLA 16/48 mix requires online successful samples; no expert-only fallback")
            expert = vla_supervision_fields(self.vla_expert_pool.sample(self.vla_expert_batch_size))
            online = vla_supervision_fields(online)
            return self._actor_result(combine_batches(online, expert, rng=rng),
                                      expert=self.vla_expert_batch_size,
                                      online=self.batch_size - self.vla_expert_batch_size, mode="mixed")
        if self.offline_ratio == 0:
            batch = self._sample_buffer(self.replay_buffer, self.batch_size, **sample_kwargs)
            return self._actor_result(batch, online=self.batch_size if batch is not None else 0,
                                      mode="online_only" if batch is not None else "no_success_data")

        online_part = self._sample_buffer(
            self.replay_buffer, self._online_actor_bs, success_only=True
        )
        if online_part is not None:
            offline_part = self._sample_buffer(
                self.offline_replay_buffer, self._offline_actor_bs, success_only=True
            )
            if offline_part is not None:
                shuffle_key, _ = jax.random.split(rng)
                return combine_batches(online_part, offline_part, rng=shuffle_key)

        return self._sample_buffer(
            self.offline_replay_buffer, self.batch_size, success_only=True
        )
