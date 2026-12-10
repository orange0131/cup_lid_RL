import ast
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from client.real_utils.lemon_reward import LemonInCupDetector, LemonRewardEvaluator, features, load_config
from client.real_utils.lemon_reward_tool import train, evaluate, load_samples


@pytest.fixture
def scene(tmp_path):
    empty=np.full((160,200,3),60,np.uint8)
    # Golden cup rim is already in the empty baseline.
    cv2.rectangle(empty,(55,35),(145,125),(20,130,180),5)
    inside=empty.copy(); cv2.circle(inside,(100,80),20,(0,220,240),-1)
    occluded=inside.copy(); cv2.rectangle(occluded,(40,65),(100,95),(160,160,160),-1)
    outside=empty.copy(); cv2.circle(outside,(15,15),10,(0,220,240),-1)
    cv2.imwrite(str(tmp_path/'empty.png'),empty)
    cfg=dict(schema_version=1,camera_key='main',image_size=[200,160],
        cup_polygon=[[.3,.25],[.7,.25],[.7,.75],[.3,.75]],context_margin=.35,
        empty_reference='empty.png',confirm_seconds=.5,empty_seconds=.2,min_frames=3,
        max_frame_gap=.25)
    path=tmp_path/'config.json'; path.write_text(json.dumps(cfg))
    return path,empty,inside,occluded,outside


def feed(detector,frame,start,n=10):
    return [detector.process(frame,timestamp_s=round(start+i*.1,6),frame_id=round((start+i*.1)*10)) for i in range(n)]


def test_empty_then_success_one_reward_and_reset(scene):
    path,empty,inside,*_=scene
    d=LemonInCupDetector(path)
    assert not any(r.success for r in feed(d,empty,0))
    assert d.armed
    result=feed(d,inside,1,20)
    assert sum(r.reward for r in result)==1
    assert result[-1].success
    d.reset_sequence()
    assert not any(r.success for r in feed(d,inside,0,20))
    assert not d.armed


def test_existing_slice_at_reset_cannot_reward(scene):
    path,_,inside,*_=scene
    d=LemonInCupDetector(path)
    assert not any(r.success for r in feed(d,inside,0,30))


def test_outside_occlusion_and_transient_pass_do_not_reward(scene):
    path,empty,inside,occluded,outside=scene
    d=LemonInCupDetector(path); feed(d,empty,0)
    for r in feed(d,outside,1): assert not r.success
    for r in feed(d,occluded,2): assert not r.success
    for r in feed(d,inside,3,3): assert not r.success
    for r in feed(d,empty,3.3): assert not r.success
    assert d.last_result.state=='ready'


def test_duplicates_gap_missing_and_out_of_order_break_confirmation(scene):
    path,empty,inside,*_=scene
    d=LemonInCupDetector(path); feed(d,empty,0)
    feed(d,inside,1,4)
    for _ in range(20):
        r=d.process(inside,timestamp_s=1.3,frame_id=13)
        assert not r.success and r.state=='stale'
    assert not d.process(inside,timestamp_s=5,frame_id=50).success
    assert not d.process(inside,timestamp_s=4,frame_id=40).success
    assert d.last_result.reason=='out_of_order_timestamp'
    assert not d.process(None,timestamp_s=5.1,frame_id=51).success
    assert d.last_result.reason=='missing_or_invalid_frame'
    assert not d.process(inside).success
    assert not d.process(inside,timestamp_s=float('nan')).success


def test_new_timestamps_same_frame_id_cannot_complete(scene):
    path,empty,inside,*_=scene
    d=LemonInCupDetector(path); feed(d,empty,0)
    d.process(inside,timestamp_s=1,frame_id='frozen')
    for i in range(30):
        assert not d.process(inside,timestamp_s=1.1+i*.1,frame_id='frozen').success


def test_wrong_resolution_and_dtype_are_unknown(scene):
    path,empty,*_=scene
    d=LemonInCupDetector(path)
    assert d.process(empty[:40],timestamp_s=0).state=='uncertain'
    assert d.process(empty.astype(float),timestamp_s=.1).state=='uncertain'


def test_rgb_and_nested_timestamp_input(scene):
    path,empty,inside,*_=scene
    cfg=json.loads(path.read_text()); cfg['color_order']='RGB'; path.write_text(json.dumps(cfg))
    d=LemonInCupDetector(path)
    results=[]
    for i in range(30):
        frame=empty if i<10 else inside
        results.append(d.evaluate({'image':{'main':cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)},
                                   'camera_timestamp_s':{'main':i*.1},'camera_frame_id':{'main':i}}))
    assert sum(r.reward for r in results)==1


def test_reward_adapter_latches_timeout_and_manual_override(scene):
    path,empty,*_=scene
    e=LemonRewardEvaluator(path)
    obs={'image':{'main':empty},'camera_timestamp_s':0}
    assert e.get_info_for_step(obs,timeout=True)==(True,False,0,0)
    assert e.get_info_for_step(obs,manual_success=True)==(True,False,0,0)
    e.reset()
    assert e.get_info_for_step(obs,manual_success=True)==(True,True,1,0)
    assert e.get_info_for_step(obs)==(True,True,0,0)
    e.reset()
    assert e.get_info_for_step(obs,failure=True,manual_success=True)==(True,False,0,0)


def test_environment_opt_in_hook_and_legacy_behavior(scene):
    # Execute the actual environment reward method without importing the robot SDK.
    source=Path(__file__).resolve().parents[1]/'client/envs/droid_env.py'
    cls=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='DroidEnv')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='get_info_for_step')
    ns={'success_detector_manual':lambda:'keep_going'}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),str(source),'exec'),ns)
    path,empty,inside,*_=scene
    env=SimpleNamespace(lemon_reward=LemonRewardEvaluator(path),auto_reset_due=lambda:False,
        reached_boundary=lambda obs:False,video_dir=None,prev_obs=None)
    rewards=[]
    for i in range(30):
        obs={'image':{'main':empty if i<10 else inside},'camera_timestamp_s':i*.1,'camera_frame_id':i}
        rewards.append(ns['get_info_for_step'](env,obs)[2])
    assert sum(rewards)==1
    env.lemon_reward=None; env.detect=lambda obs:(True,False)
    assert ns['get_info_for_step'](env,{})==(True,True,1,0)


def make_manifest(tmp_path,scene):
    _,empty,inside,occluded,_=scene
    rows=[]
    for split in ('train','val'):
        for label,frame in zip(('empty','inside','uncertain'),(empty,inside,occluded)):
            for i in range(6):
                name=f'{split}-{label}-{i}.png'
                cv2.imwrite(str(tmp_path/name),frame)
                rows.append(dict(image=name,label=label,split=split,episode_id=split,
                                 source_sha256=split,frame_index=len(rows)))
    p=tmp_path/'samples.jsonl'; p.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    return p,rows


def test_classifier_train_save_load_and_protocol(scene,tmp_path):
    path,empty,inside,*_=scene
    manifest,rows=make_manifest(tmp_path,scene)
    output=tmp_path/'model'
    train(SimpleNamespace(config=path,manifest=manifest,seed=42,output=output))
    d=LemonInCupDetector(output/'config.json')
    feed(d,empty,0)
    assert sum(r.reward for r in feed(d,inside,1,20))==1
    (output/'model.xml').write_text('corrupt')
    with pytest.raises(ValueError,match='checksum'):
        LemonInCupDetector(output/'config.json')


def test_split_leakage_rejected(scene,tmp_path):
    path,*_=scene
    manifest,rows=make_manifest(tmp_path,scene)
    rows[-1]['episode_id']='train'
    manifest.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(ValueError,match='leakage'):
        load_samples(manifest,load_config(path))


def test_video_replay_success_and_failure(scene,tmp_path):
    path,empty,inside,_,outside=scene
    for label,frame in [('success',inside),('failure',outside)]:
        video=tmp_path/f'{label}.avi'
        w=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),10,(200,160))
        assert w.isOpened()
        for i in range(30): w.write(empty if i<10 else frame)
        w.release()
        out=tmp_path/f'eval-{label}'
        evaluate(SimpleNamespace(config=path,video=video,output=out,annotated=False,expected=label))
        summary=json.loads((out/'summary.json').read_text())
        assert summary['success']==(label=='success')
        rows=[json.loads(s) for s in (out/'frames.jsonl').read_text().splitlines()]
        assert sum(row['reward'] for row in rows)==(label=='success')


def test_headless_calibration_and_sampling(scene,tmp_path):
    from client.real_utils.lemon_reward_tool import calibrate,sample
    _,empty,inside,*_=scene
    points=tmp_path/'polygon.json'; points.write_text(json.dumps([[.3,.25],[.7,.25],[.7,.75],[.3,.75]]))
    calibration=tmp_path/'calibrated'
    calibrate(SimpleNamespace(image=tmp_path/'empty.png',video=None,time=0,polygon=points,
        camera_key='main',color_order='BGR',output=calibration))
    assert (calibration/'roi_preview.jpg').is_file()
    assert load_config(calibration/'config.json')['image_size']==[200,160]
    video=tmp_path/'sample.avi'
    w=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),10,(200,160))
    for _ in range(20): w.write(empty)
    w.release()
    args=SimpleNamespace(video=video,start=0,end=1,every=.3,label='empty',episode_id='ep01',split='train',output=tmp_path/'labels')
    sample(args)
    lines=(args.output/'samples.jsonl').read_text().splitlines()
    assert len(lines)==4
    args.split='val'; args.start=1; args.end=1.5
    with pytest.raises(ValueError,match='one split'): sample(args)


def test_opt_in_export_does_not_remove_existing_detectors(scene):
    from client.real_utils.detector import LemonRewardEvaluator as Exported, PickBlocksDetector,LightPlugDetector
    assert Exported is LemonRewardEvaluator
    assert not PickBlocksDetector().detect()
    assert LightPlugDetector('absent').detect({})==(False,False)


def test_displaced_cup_does_not_reward(scene):
    path,empty,inside,*_=scene
    d=LemonInCupDetector(path); feed(d,empty,0)
    moved=cv2.warpAffine(inside,np.float32([[1,0,12],[0,1,8]]),(200,160),borderValue=(60,60,60))
    assert not any(r.success for r in feed(d,moved,1,30))
