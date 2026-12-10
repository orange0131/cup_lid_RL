import ast
from pathlib import Path
from scripts.lemon.prepare_demos import select_episodes


def test_success_manifest_does_not_relabel_split_or_short_segments():
    rows = [dict(episode_index=0,length=279,segment_id='full'),
            dict(episode_index=1,length=369,segment_id='full_part_1'),
            dict(episode_index=2,length=137,segment_id='full_part_2'),
            dict(episode_index=3,length=8,segment_id='full'),
            dict(episode_index=4,length=279,segment_id='full')]
    selected, pending = select_episodes(rows, {0,1,2,3})
    assert [e['episode_index'] for e in selected] == [0]
    assert selected[0]['outcome_source'] == 'user_confirmed_successful_dataset'
    assert {e['episode_index'] for e in pending} == {1,2,3,4}


def test_offline_update_branch_returns_before_robot_connection():
    path = Path(__file__).resolve().parents[1]/'train_pi_robo_async.py'
    tree = ast.parse(path.read_text())
    main = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    smoke = next(n for n in main.body if isinstance(n,ast.If) and ast.unparse(n.test)=='FLAGS.offline_smoke_steps')
    env = next(n for n in main.body if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call)
               and isinstance(n.value.func,ast.Name) and n.value.func.id=='EnvClientWrapper')
    assert main.body.index(smoke) < main.body.index(env)
    conditional_return = smoke.body[-1]
    assert isinstance(conditional_return, ast.If)
    assert ast.unparse(conditional_return.test) == 'not FLAGS.shadow_rpc'
    assert isinstance(conditional_return.body[-1], ast.Return)
    shadow = next(n for n in main.body if isinstance(n,ast.If) and ast.unparse(n.test)=='FLAGS.shadow_rpc')
    assert main.body.index(smoke) < main.body.index(shadow) < main.body.index(env)
    assert isinstance(shadow.body[-1], ast.Return)


def test_fresh_run_leaves_checkpoint_directory_creation_to_manager(tmp_path):
    from types import SimpleNamespace
    import os
    path = Path(__file__).resolve().parents[1]/'train_pi_robo_async.py'
    main = next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='main')
    begin = next(i for i,n in enumerate(main.body) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='log_dir')
    end = next(i for i,n in enumerate(main.body) if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call)
               and isinstance(n.value.func,ast.Name) and n.value.func.id=='initialize_checkpoint_dir')
    def initialize(path,**kwargs):
        assert not path.exists(), 'A fresh run must not look like an existing checkpoint'
        path.mkdir(parents=True)
        return object(),False
    flags=SimpleNamespace(output_dir=str(tmp_path),run_name='fresh',keep_period=None,overwrite=False,resume=False)
    ns=dict(os=os,FLAGS=flags,epath=SimpleNamespace(Path=Path),initialize_checkpoint_dir=initialize)
    code=ast.fix_missing_locations(ast.Module(body=main.body[begin:end+1],type_ignores=[]))
    exec(compile(code,'checkpoint_setup','exec'),ns)
    assert (tmp_path/'fresh/checkpoints').is_dir()


def test_inference_copy_preserves_policy_params_without_optimizer_or_ema():
    import dataclasses
    import runpy
    @dataclasses.dataclass
    class State:
        params: object
        opt_state: object
        ema_params: object
        step: int
    params,optimizer,ema=object(),object(),object()
    original=State(params,optimizer,ema,7)
    helper=Path(__file__).resolve().parents[1]/'expo_ft/agents/vla/inference_state.py'
    result=runpy.run_path(str(helper))['inference_state'](original)
    assert result.params is params and result.step==7
    assert result.opt_state==() and result.ema_params is None
    assert original.opt_state is optimizer and original.ema_params is ema


def test_failed_update_report_preserves_completed_iterations(tmp_path):
    import json
    import pytest
    source = Path(__file__).resolve().parents[1]/'scripts/lemon/validate_update.py'
    tree = ast.parse(source.read_text())
    wrapper = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'run')
    output = tmp_path/'report.json'
    output.write_text(json.dumps({'status': 'running', 'updates': [{'iteration': 1}]}))
    def fail(*args, **kwargs):
        raise RuntimeError('test GPU failure')
    namespace = dict(Path=Path, json=json, _run=fail)
    exec(compile(ast.Module(body=[wrapper], type_ignores=[]), str(source), 'exec'), namespace)
    with pytest.raises(RuntimeError, match='test GPU failure'):
        namespace['run'](None, None, None, steps=2, utd_ratio=1, replicated_sharding=None, output=output)
    report = json.loads(output.read_text())
    assert report['status'] == 'failed'
    assert report['updates'] == [{'iteration': 1}]
    assert report['error_type'] == 'RuntimeError'


def test_runtime_specific_compilation_cache_root(tmp_path, monkeypatch):
    import logging
    import os
    from types import SimpleNamespace
    source = Path(__file__).resolve().parents[1]/'expo_ft/utils/train_utils.py'
    tree = ast.parse(source.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'set_compilation_cache_dir')
    settings = {}
    namespace = dict(os=os, logging=logging, epath=SimpleNamespace(Path=Path),
                     jax=SimpleNamespace(device_count=lambda: 5, config=SimpleNamespace(update=lambda k,v: settings.update({k:v}))))
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
    monkeypatch.setenv('JAX_COMPILATION_CACHE_DIR', str(tmp_path/'new-runtime'))
    result = namespace['set_compilation_cache_dir']('async-EXPOLearner')
    assert result == str(tmp_path/'new-runtime/async-EXPOLearner-n5')
    assert settings['jax_compilation_cache_dir'] == result


def test_parameter_probes_are_stable_across_resharding():
    import numpy as np
    from types import SimpleNamespace
    source = Path(__file__).resolve().parents[1]/'scripts/lemon/validate_update.py'
    tree = ast.parse(source.read_text())
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('global_prefix_probe','parameter_probes')]
    namespace = dict(np=np, jax=SimpleNamespace(device_get=lambda x:x,
                    tree_util=SimpleNamespace(tree_leaves=lambda x:x)))
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'), namespace)
    class Array:
        def __init__(self, values, shard_axis):
            self.shape = values.shape
            self.addressable_shards = []
            for i in range(4):
                index = [slice(None)]*2
                size = values.shape[shard_axis]//4
                index[shard_axis] = slice(i*size, (i+1)*size)
                index = tuple(index)
                self.addressable_shards.append(SimpleNamespace(data=values[index], index=index))
        def __getitem__(self, index):
            raise AssertionError('Never gather a distributed parameter for a small probe')
    values = np.arange(64*64, dtype=np.float32).reshape(64,64)
    def agent(global_values, shard_axis):
        state = SimpleNamespace(params=[Array(global_values, shard_axis)])
        return SimpleNamespace(**{name: state for name in
            ('actor_train_state','critic','batch_encoder','edit_actor','temp')})
    probe = namespace['parameter_probes']
    before = probe(agent(values, 0))
    reshaped = probe(agent(values, 1))
    updated = probe(agent(values+1, 1))
    for key in before:
        np.testing.assert_array_equal(before[key], values[0,:32])
        np.testing.assert_array_equal(before[key], reshaped[key])
        np.testing.assert_array_equal(updated[key]-before[key], np.ones(32))
