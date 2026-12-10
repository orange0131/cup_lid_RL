import ast
import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from dual_ur.schema import ARM_NAMES, policy_observation
from dual_ur.data import process_dual_ur_dataset
from client.envs.dual_ur_env import DualUREnv
from test_lemon_reward import scene

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def bridge(scene, tmp_path):
    reward = scene[0]
    cfg = dict(schema_version=1, factory='dual_ur.mock_driver:MockDriver',
        kwargs={'reward_config':str(reward)}, color_order='BGR', control_hz=50,
        joint_lower=[-2.]*12, joint_upper=[2.]*12, max_joint_delta=[.07]*12,
        clip_joint_delta=True, reward_config=str(reward), max_observation_age_s=.5,
        empty_confirm_timeout_s=2)
    p=tmp_path/'bridge.json';p.write_text(json.dumps(cfg))
    return p


def test_policy_mapping_and_finite_state(scene):
    _,empty,*_=scene
    state=np.arange(52)
    obs=policy_observation(state,dict.fromkeys(('cam0','cam1','cam2'),empty),'task',color_order='BGR')
    assert np.array_equal(obs['observation/state'],np.r_[state[:6],state[26:32]])
    assert obs['observation/image'].shape==(224,224,3)
    with pytest.raises(ValueError):policy_observation(np.full(12,np.nan),{},'task')


def test_environment_uses_executed_clipped_actions_and_one_shot_reward(bridge):
    env=DualUREnv(driver_config_path=bridge,language_instruction='test',control_hz=50)
    try:
        env.reset()
        action=np.full(12,.5)
        out=env.step(action)['executed_action']
        assert np.allclose(out,.07)  # request is NOT what enters replay
        for _ in range(90):
            env.get_observation()
            done,success,reward,mask=env.get_info_for_step()
            if done:break
            env.step(np.zeros(12));time.sleep(.02)
        assert (done,success,reward,mask)==(True,True,1,0)
        assert env.get_info_for_step()==(True,True,0,0)
        with pytest.raises(RuntimeError):env.step(np.zeros(12))
        env.reset()
        assert not env.done and env.steps==0
        with pytest.raises(ValueError):env.step(np.full(12,np.nan))
        with pytest.raises(ValueError):env.step(np.zeros(7))
        assert env.backend.commands==0
    finally:env.close()


def test_dataset_loader_rejects_unverified_actions_and_aligns_terminal(scene,tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    _,empty,*_=scene
    root=tmp_path/'dataset';(root/'meta').mkdir(parents=True);(root/'data').mkdir()
    n=5
    info=dict(fps=10,chunks_size=1000,data_path='data/{episode_index}.parquet',
        video_path='videos/{video_key}/{episode_index}.avi',features={
            'action':dict(shape=[12],names=list(ARM_NAMES)),
            'observation.state':dict(shape=[12],names=list(ARM_NAMES)),
            **{f'observation.images.{k}':dict(dtype='video') for k in ('cam0','cam1','cam2')}})
    (root/'meta/info.json').write_text(json.dumps(info))
    pq.write_table(pa.table({'action':[[i*.01]*12 for i in range(n)],
        'observation.state':[[i*.02]*12 for i in range(n)],
        'timestamp':[i*.1 for i in range(n)],'frame_index':list(range(n))}),root/'data/0.parquet')
    for key in ('cam0','cam1','cam2'):
        d=root/f'videos/observation.images.{key}';d.mkdir(parents=True)
        w=cv2.VideoWriter(str(d/'0.avi'),cv2.VideoWriter_fourcc(*'MJPG'),10,(200,160))
        for _ in range(n):w.write(empty)
        w.release()
    manifest=tmp_path/'manifest.json'
    cfg=SimpleNamespace(demo_manifest=str(manifest),control_hz=10,language_instruction='test',image_size=224)
    m=dict(schema_version=1,action_semantics='absolute_joint_target_rad',action_source='next_state',
           continuous_frames=True,episodes=[dict(episode_index=0,success=True)])
    manifest.write_text(json.dumps(m))
    with pytest.raises(ValueError,match='executed'):process_dual_ur_dataset(root,cfg)
    m['action_source']='executed_joint_command';manifest.write_text(json.dumps(m))
    rows=process_dual_ur_dataset(root,cfg)
    assert len(rows)==n-1 and sum(r['rewards'] for r in rows)==1
    assert rows[-1]['dones'] and rows[-1]['masks']==0
    assert np.allclose(rows[-1]['actions'],.03)
    assert all(not r['is_hil'] for r in rows)
    m['episodes'][0]['success']=False;manifest.write_text(json.dumps(m))
    assert sum(r['rewards'] for r in process_dual_ur_dataset(root,cfg))==0


def test_actual_rpc_client_with_mock_env(bridge,monkeypatch):
    from client import run_client
    from openpi_client import msgpack_numpy
    import websockets
    monkeypatch.setenv('EXPO_UR_DRIVER_CONFIG',str(bridge))
    monkeypatch.setenv('EXPO_CONTROL_HZ','50')
    monkeypatch.setattr(run_client,'_config_task_path',str(ROOT/'configs/task/lemon_dual_ur.py'))
    monkeypatch.setattr(run_client,'_env_storage',{})
    monkeypatch.setattr(run_client,'_get_human_override_action',lambda _: (_ for _ in ()).throw(AssertionError('DROID takeover called')))
    class Wire:
        transport=SimpleNamespace(get_extra_info=lambda _:None)
        remote_address='test'
        def __init__(self):self.last=None;self.phase='create';self.rewards=[];self.n=0
        async def recv(self):
            if self.phase=='create':request={'operation':'create_env','env_usage':'train'};self.phase='reset'
            elif self.phase=='reset':self.env_id=self.last['env_id'];request={'operation':'reset','env_id':self.env_id};self.phase='obs'
            elif self.phase=='obs':
                await asyncio.sleep(.02)
                request={'operation':'get_observation','env_id':self.env_id};self.phase='step'
            else:
                if self.last['done']:
                    self.rewards.append(self.last['reward'])
                    raise websockets.exceptions.ConnectionClosedOK(None,None)
                self.rewards.append(self.last['reward'])
                self.n+=1
                if self.n>100:raise AssertionError('Mock did not terminate')
                request={'operation':'step','env_id':self.env_id,'action':[0.]*12};self.phase='obs'
            return msgpack_numpy.packb(request)
        async def send(self,payload):
            self.last=msgpack_numpy.unpackb(payload)
            assert self.last['status']=='success',self.last
    wire=Wire();asyncio.run(run_client._handle_environment_request(wire))
    assert sum(wire.rewards)==1
    assert not run_client._env_storage  # closed connection releases owned environment


def test_async_terminal_branch_does_not_infer_or_act():
    tree=ast.parse((ROOT/'train_pi_robo_async.py').read_text())
    main=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='main')
    loop=next(x for x in ast.walk(main) if isinstance(x,ast.For) and isinstance(x.target,ast.Name) and x.target.id=="i")
    branch=next(x for x in loop.body if isinstance(x,ast.If) and isinstance(x.test,ast.Name) and x.test.id=='done')
    # Execute the actual branch with effects recorded, using only terminal path stubs.
    events=[]
    class Sink:
        def flush_transitions(self):events.append('flush')
        def flush_episode(self,*a):events.append('save')
    class Lock:
        def __enter__(self):return self
        def __exit__(self,*args):pass
    ns=dict(done=True,reward=1,success=True,i=3,_actor_agent=None,
        episode_log=SimpleNamespace(ep_return=0,reset=lambda:None),
        timer=SimpleNamespace(tock=lambda _:None,tick=lambda _:None),
        reset_executor=SimpleNamespace(submit=lambda f:(f(),SimpleNamespace(result=lambda:None))[1]),
        env=SimpleNamespace(reset=lambda:events.append('reset'),pop_network_ms=lambda:0),
        sink=Sink(),buffer_lock=Lock(),
        batch_processor=SimpleNamespace(on_episode_done=lambda _:None,on_episode_start=lambda:None),
        _episode_done=SimpleNamespace(set=lambda:None),
        sampler=SimpleNamespace(on_episode_end=lambda:events.append('end')),
        training_log=SimpleNamespace(on_episode_done=lambda *args:None),step_metrics={},
        _can_update=SimpleNamespace(is_set=lambda:True), action_plan=[])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[branch],type_ignores=[])),'terminal','exec'),ns)
    assert events==['reset','flush','end','save']
    assert ns['episode_log'].ep_return==1


def test_expired_observation_stops_before_dispatch(bridge):
    env=DualUREnv(driver_config_path=bridge,language_instruction='test',control_hz=50)
    try:
        env.reset()
        env.prev_obs['state_timestamp_s']=time.monotonic()-1
        with pytest.raises(ValueError,match='expired'):env.step(np.zeros(12))
        assert env.backend.commands==0 and env.backend.holds>0
    finally:env.close()


def test_strict_rpc_never_replays_uncertain_command(monkeypatch):
    from expo_ft.env.env_client import EnvClient
    sent=[]
    class Connection:
        def send(self,data):sent.append(data)
        def recv(self):raise OSError('connection dropped after dispatch')
        def close(self):pass
    client=EnvClient(strict_rpc=True)
    monkeypatch.setattr(client,'_get_connection',lambda:Connection())
    with pytest.raises(RuntimeError,match='not retrying'):
        client.step('env',[0.]*12)
    assert len(sent)==1


def test_bundle_bridge_uses_original_degree_limit_and_reports_sent_targets():
    import threading
    from dual_ur.bundle_driver import BundleDriver,load_bundle
    bundle=ROOT/'pi05_lemon_17500_train_deploy_bundle_20261021/ur_overlay'
    if not bundle.exists():pytest.skip('Optional user deployment bundle is absent')
    module=load_bundle(bundle)
    driver=object.__new__(BundleDriver)
    driver.module=module;driver.lock=threading.RLock()
    driver.settings={'max_arm_step_deg':4.,'trajectory_duration_s':.15}
    snapshots={s:{'joint_positions':[0.]*6} for s in ('left','right')}
    driver._ready=lambda:snapshots
    driver.camera=SimpleNamespace(assert_fresh=lambda:None)
    sent=[]
    driver.arms={s:SimpleNamespace(config=SimpleNamespace(joint_limit_deg=360.),
        publish_joint_stream_target=lambda values,duration:sent.append((np.asarray(values),duration)))
        for s in ('left','right')}
    actual=driver.send_joint_positions(np.full(12,.5))
    assert np.allclose(actual,np.deg2rad(4))
    assert len(sent)==2 and all(np.allclose(v,4) and dt==.15 for v,dt in sent)
    assert driver.last_command <= time.monotonic()
