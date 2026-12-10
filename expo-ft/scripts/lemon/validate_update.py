"""Bounded validation of the actual EXPO update path; no robot or RPC."""
import ctypes
import json
import os
import logging
import time
from pathlib import Path
import jax
import numpy as np


def runtime_info():
    """Record loaded libraries rather than the possibly different installed wheels."""
    nccl_version = ctypes.c_int()
    nccl = ctypes.CDLL('libnccl.so.2')
    if nccl.ncclGetVersion(ctypes.byref(nccl_version)) != 0:
        raise RuntimeError('Cannot query loaded NCCL version')
    cudnn = ctypes.CDLL('libcudnn.so.9')
    cudnn.cudnnGetVersion.restype = ctypes.c_size_t
    return {'jax': jax.__version__, 'nccl': nccl_version.value,
            'cudnn': int(cudnn.cudnnGetVersion()),
            'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
            'nccl_socket_ifname': os.environ.get('NCCL_SOCKET_IFNAME'),
            'devices': [str(device) for device in jax.devices()]}


def counters(agent):
    return {name: int(np.asarray(jax.device_get(getattr(agent, attr).step)))
            for name, attr in [('pi05','actor_train_state'), ('critic','critic'),
                               ('encoder','batch_encoder'), ('editor','edit_actor'), ('temperature','temp')]}


def global_prefix_probe(leaf, limit=32):
    """Read fixed global coordinates through local buffers, without an all-gather."""
    shape = leaf.shape
    if not hasattr(leaf, 'addressable_shards'):
        index = (0,) * (len(shape)-1) + (slice(0, limit),) if shape else ()
        return np.asarray(leaf[index], dtype=np.float64).reshape(-1)
    if not shape:
        return np.asarray(jax.device_get(leaf.addressable_shards[0].data), dtype=np.float64).reshape(-1)
    count = min(limit, shape[-1])
    result, filled = np.empty(count, dtype=np.float64), np.zeros(count, dtype=bool)
    for shard in leaf.addressable_shards:
        # JAX shard indices describe contiguous slices in the GLOBAL array.
        ranges = [part.indices(size) for part, size in zip(shard.index, shape)]
        if any(start != 0 or stop <= 0 for start, stop, stride in ranges[:-1]):
            continue
        start, stop, stride = ranges[-1]
        if stride != 1:
            raise ValueError('Non-contiguous parameter sharding is not supported by this probe')
        stop = min(stop, count)
        if start >= stop or filled[start:stop].all():
            continue
        local_index = (0,) * (len(shape)-1) + (slice(0, stop-start),)
        # This is a single-device shard. Never index the distributed leaf itself:
        # JAX 0.5.3 can all-gather the full tensor before performing that slice.
        result[start:stop] = np.asarray(jax.device_get(shard.data[local_index]), dtype=np.float64).reshape(-1)
        filled[start:stop] = True
        if filled.all():
            break
    if not filled.all():
        raise ValueError('Required global probe coordinates are not locally addressable')
    return result


def parameter_probes(agent):
    probes = {}
    for name, attr in [('pi05', 'actor_train_state'), ('critic', 'critic'),
                       ('encoder', 'batch_encoder'), ('editor', 'edit_actor'), ('temperature', 'temp')]:
        probes[name] = np.concatenate([global_prefix_probe(leaf) for leaf in
            jax.tree_util.tree_leaves(getattr(agent, attr).params)])
    return probes


def _run(agent, processor, observation, *, steps, utd_ratio, replicated_sharding, output, expected_action_shape=(50, 12)):
    if steps < 2:
        raise ValueError('Use at least two updates to exercise the pi05 warmup schedule')
    output = Path(output)
    before_probes = parameter_probes(agent)
    report = {'status':'running','robot_connected':False,'runtime':runtime_info(),
              'steps_requested':steps,'utd_ratio':utd_ratio,'before':counters(agent),'updates':[]}
    output.write_text(json.dumps(report,indent=2)+'\n')
    rng = jax.device_put(jax.random.PRNGKey(100),replicated_sharding)
    for i in range(steps):
        logging.info('OFFLINE_SMOKE: sampling batch %d',i+1)
        batch, actor_batch, rng = processor.next_batch(rng)
        if actor_batch is None:
            raise ValueError('No valid successful actor batch; check episode lengths/outcomes')
        started=time.monotonic()
        logging.info('OFFLINE_SMOKE: compiling/executing complete EXPO update %d',i+1)
        agent=agent.replace(rng=jax.device_put(agent.rng,replicated_sharding))
        agent, metrics = agent.update(agent,batch,utd_ratio,actor_batch)
        metrics=jax.device_get(metrics)
        values={k:float(np.asarray(v)) for k,v in metrics.items() if np.asarray(v).size==1}
        assert all(np.isfinite(v) for v in values.values()),values
        for key in ('actor_loss','actor_grad_norm','critic_loss','critic_grad_norm','edit_actor_loss'):
            assert key in values,('missing_metric',key,values.keys())
        assert values['actor_grad_norm']>0 and values['critic_grad_norm']>0,values
        assert values.get('next_q_nan_ratio', 0)==0,values
        report['updates'].append({'iteration':i+1,'seconds':time.monotonic()-started,'metrics':values,'steps':counters(agent)})
        output.write_text(json.dumps(report,indent=2)+'\n')
        logging.info('OFFLINE_SMOKE: update %d completed: %s',i+1,values)
    after=counters(agent)
    for key in after:
        expected=steps*utd_ratio if key in ('critic','encoder') else steps
        assert after[key]-report['before'][key]==expected,(key,after,report['before'])
    after_probes = parameter_probes(agent)
    deltas = {key: float(np.max(np.abs(after_probes[key]-before_probes[key]))) for key in before_probes}
    assert all(np.isfinite(value) and value > 0 for value in deltas.values()), deltas
    report['parameter_probe_max_abs_change'] = deltas
    report['after'] = after
    output.write_text(json.dumps(report, indent=2)+'\n')
    logging.info('PARAMETER_PROBES_PASSED: %s', deltas)
    actions,agent,_=agent.sample_actions(dict(observation))
    actions=np.asarray(jax.device_get(actions))
    assert actions.shape==tuple(expected_action_shape) and np.isfinite(actions).all(),actions.shape
    logging.info('MODEL_SMOKE_PASSED: post-update actions shape=%s, finite=True', actions.shape)
    report.update(status='passed',after=after,post_update_actions_shape=list(actions.shape),post_update_actions_finite=True)
    output.write_text(json.dumps(report,indent=2)+'\n')
    logging.info('OFFLINE_SMOKE_PASSED: %s',output)
    return agent


def run(agent, processor, observation, *, steps, utd_ratio, replicated_sharding, output, expected_action_shape=(50, 12)):
    """Persist Python/JAX failures before propagating them to the launcher."""
    try:
        return _run(agent, processor, observation, steps=steps, utd_ratio=utd_ratio,
                    replicated_sharding=replicated_sharding, output=output, expected_action_shape=expected_action_shape)
    except Exception as error:
        path = Path(output)
        report = json.loads(path.read_text()) if path.exists() else {'robot_connected': False, 'updates': []}
        report.update(status='failed', error_type=type(error).__name__, error=str(error))
        path.write_text(json.dumps(report, indent=2)+'\n')
        raise
