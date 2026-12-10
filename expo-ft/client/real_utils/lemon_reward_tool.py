"""Calibrate, label samples, train and evaluate a fixed-view lemon reward detector."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from client.real_utils.lemon_reward import (
    FEATURE_VERSION, LABELS, LemonRewardEvaluator, features, fingerprint, load_config, read_bgr,
)


def save_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def video_source(path):
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f'Cannot open video: {path}')
    fps=cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps<=0:
        cap.release()
        raise ValueError('Video has no valid FPS')
    return cap,fps


def polygon_ui(image):
    points=[]
    scale=min(1.0,1100/image.shape[1],750/image.shape[0])
    preview=cv2.resize(image,None,fx=scale,fy=scale)
    window='Cup INTERIOR: left click; right undo; ENTER save; ESC cancel'
    def click(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN: points.append((x,y))
        elif event==cv2.EVENT_RBUTTONDOWN and points: points.pop()
    cv2.namedWindow(window)
    cv2.setMouseCallback(window,click)
    try:
        while True:
            shown=preview.copy()
            if points:
                cv2.polylines(shown,[np.asarray(points,np.int32)],True,(0,255,0),2)
            cv2.imshow(window,shown)
            key=cv2.waitKey(20)&255
            if key==27: raise RuntimeError('Calibration cancelled')
            if key in (10,13) and len(points)>=3:
                return [[x/(preview.shape[1]-1),y/(preview.shape[0]-1)] for x,y in points]
    finally:
        cv2.destroyWindow(window)


def calibrate(args):
    if args.image:
        image=read_bgr(args.image)
    else:
        cap,fps=video_source(args.video)
        cap.set(cv2.CAP_PROP_POS_FRAMES,round(args.time*fps))
        ok,image=cap.read(); cap.release()
        if not ok: raise ValueError('Cannot read the requested empty-cup frame')
    polygon=json.loads(args.polygon.read_text()) if args.polygon else polygon_ui(image)
    args.output.mkdir(parents=True,exist_ok=False)
    if not cv2.imwrite(str(args.output/'empty.png'),image):
        raise OSError('Cannot save empty reference')
    config=dict(schema_version=1,camera_key=args.camera_key,color_order=args.color_order,
        timestamp_key='camera_timestamp_s',frame_id_key='camera_frame_id',
        image_size=list(image.shape[:2][::-1]),cup_polygon=polygon,context_margin=0.35,
        empty_reference='empty.png',backend='reference',
        confirm_seconds=0.8,empty_seconds=0.4,min_frames=4,max_frame_gap=0.35,
        difference_threshold=30,max_guard_change=0.12,max_motion_fraction=0.03,
        min_lemon_fraction=0.04,max_lemon_fraction=0.85,empty_change_fraction=0.03,
        hsv_lower=[12,65,45],hsv_upper=[45,255,255],classifier_threshold=0.9)
    path=args.output/'config.json'; save_json(path,config)
    evaluator=LemonRewardEvaluator(path)
    # annotate expects the configured camera channel order, while image files are BGR.
    preview=image if config['color_order']=='BGR' else cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    if not cv2.imwrite(str(args.output/'roi_preview.jpg'),evaluator.detector.annotate(preview)):
        raise OSError('Cannot save ROI preview')
    print(path.resolve())


def sample(args):
    if not 0 <= args.start < args.end or args.every<=0:
        raise ValueError('Require 0 <= start < end and every > 0')
    if not args.episode_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in args.episode_id):
        raise ValueError('episode-id must contain letters, numbers, - or _')
    args.output.mkdir(parents=True,exist_ok=True)
    manifest=args.output/'samples.jsonl'
    existing=[json.loads(s) for s in manifest.read_text().splitlines() if s.strip()] if manifest.exists() else []
    sha=hashlib.sha256()
    with args.video.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''): sha.update(block)
    source_hash=sha.hexdigest()
    for item in existing:
        if (item['episode_id']==args.episode_id or item['source_sha256']==source_hash) and item['split']!=args.split:
            raise ValueError('A whole episode/video must belong to only one split')
    used={(item['source_sha256'],item['frame_index']) for item in existing}
    cap,fps=video_source(args.video)
    selected=[]
    try:
        for timestamp in np.arange(args.start,args.end,args.every):
            index=round(float(timestamp)*fps)
            if (source_hash,index) in used:
                raise ValueError(f'Frame {index} already labeled; avoid overlapping sample intervals')
            cap.set(cv2.CAP_PROP_POS_FRAMES,index)
            ok,image=cap.read()
            if not ok: raise ValueError(f'Cannot read frame {index}; check interval')
            relative=Path('frames')/f'{args.episode_id}-{source_hash[:12]}-{index:08d}.png'
            target=args.output/relative
            target.parent.mkdir(exist_ok=True)
            if target.exists(): raise FileExistsError(target)
            if not cv2.imwrite(str(target),image): raise OSError(target)
            selected.append(dict(image=str(relative),label=args.label,split=args.split,
                episode_id=args.episode_id,source_sha256=source_hash,frame_index=index))
            used.add((source_hash,index))
    finally:
        cap.release()
    with manifest.open('a') as stream:
        for item in selected: stream.write(json.dumps(item)+'\n')
    print(f'Added {len(selected)} labeled frames to {manifest}')


def load_samples(manifest, config):
    rows=[json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    seen={}; episodes={}; videos={}; data=[]
    for row in rows:
        if row['label'] not in LABELS or row['split'] not in ('train','val','test'):
            raise ValueError('Unknown label/split')
        key=(row['source_sha256'],row['frame_index'])
        if key in seen: raise ValueError('Duplicate source frame in manifest')
        seen[key]=True
        for group,group_id in ((episodes,row['episode_id']),(videos,row['source_sha256'])):
            if group_id in group and group[group_id]!=row['split']:
                raise ValueError('Episode/video leakage across train/val/test')
            group[group_id]=row['split']
        image=read_bgr(manifest.parent/row['image'])
        if image.shape[:2][::-1]!=tuple(config['image_size']):
            raise ValueError(f"Sample resolution mismatch: {row['image']}")
        data.append(features(image,config))
    if not rows: raise ValueError('Empty sample manifest')
    return rows,np.asarray(data,np.float32)


def train(args):
    config=load_config(args.config)
    rows,x=load_samples(args.manifest,config)
    splits=np.array([r['split'] for r in rows]); labels=np.array([LABELS.index(r['label']) for r in rows],np.int32)
    for split in ('train','val'):
        if set(labels[splits==split])!=set(range(3)):
            raise ValueError(f'{split} must contain empty/inside/uncertain samples from independent episodes')
    cv2.setRNGSeed(args.seed)
    model=cv2.ml.RTrees_create()
    model.setMaxDepth(12); model.setMinSampleCount(2)
    model.setMaxCategories(3); model.setCalculateVarImportance(True)
    model.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER,200,0))
    if not model.train(x[splits=='train'],cv2.ml.ROW_SAMPLE,labels[splits=='train']):
        raise RuntimeError('OpenCV classifier training failed')
    reports={}
    for split in ('train','val','test'):
        if not np.any(splits==split): continue
        votes=model.getVotes(x[splits==split],0)
        counts=votes[1:].astype(float); winner=counts.argmax(axis=1)
        predictions=votes[0,winner].astype(int)
        scores=counts.max(axis=1)/counts.sum(axis=1)
        predictions[scores<config['classifier_threshold']]=2
        truth=labels[splits==split]; confusion=np.zeros((3,3),int)
        for y,p in zip(truth,predictions): confusion[y,p]+=1
        negative=truth!=1
        reports[split]=dict(frames=int(len(truth)),episodes=len({r['episode_id'] for r in rows if r['split']==split}),
            confusion_true_rows_pred_columns=confusion.tolist(),
            false_positive_inside=int(((predictions==1)&negative).sum()),
            non_inside_frames=int(negative.sum()),
            inside_recall=float((predictions[truth==1]==1).mean()) if (truth==1).any() else None)
    args.output.mkdir(parents=True,exist_ok=False)
    target=args.output/'model.xml'; model.save(str(target))
    save_json(target.with_suffix('.json'),dict(feature_version=FEATURE_VERSION,labels=list(LABELS),
        geometry_sha256=fingerprint(config),model_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        seed=args.seed,report=reports))
    # Keep raw BGR reference; only camera observations follow color_order.
    if not cv2.imwrite(str(args.output/'empty.png'),read_bgr(config['empty_reference'])):
        raise OSError('Cannot copy reference')
    config.update(backend='classifier',classifier_model='model.xml',empty_reference='empty.png')
    save_json(args.output/'config.json',config)
    save_json(args.output/'training_report.json',reports)
    print(json.dumps(reports,indent=2)); print(args.output/'config.json')


def evaluate(args):
    config=load_config(args.config)
    evaluator=LemonRewardEvaluator(args.config)
    cap,fps=video_source(args.video)
    args.output.mkdir(parents=True,exist_ok=False)
    writer=None
    triggered=None; count=0
    try:
        with (args.output/'frames.jsonl').open('w') as stream:
            while True:
                ok,bgr=cap.read()
                if not ok: break
                if bgr.shape[:2][::-1]!=tuple(config['image_size']):
                    raise ValueError('Video resolution does not match calibration; do not use player screenshots')
                frame=bgr if config['color_order']=='BGR' else cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
                obs={'image':{config['camera_key']:frame},config['timestamp_key']:count/fps,config['frame_id_key']:count}
                if not evaluator.done:
                    done,success,reward,mask=evaluator.get_info_for_step(obs)
                    info=evaluator.last_info.copy()
                else:
                    done,success,reward,mask=True,evaluator.success,0.0,0.0
                    info=dict(state='success',reason='episode_already_ended')
                if reward and triggered is None: triggered=count/fps
                stream.write(json.dumps(dict(info,frame=count,timestamp_s=count/fps,done=done,success=success,reward=reward,mask=mask))+'\n')
                if args.annotated:
                    if writer is None:
                        writer=cv2.VideoWriter(str(args.output/'annotated.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,tuple(config['image_size']))
                        if not writer.isOpened(): raise OSError('Cannot open output video writer')
                    writer.write(evaluator.detector.annotate(frame))
                count+=1
        if count==0: raise ValueError('No video frames decoded')
        summary=dict(frames=count,fps=fps,success=evaluator.success,first_reward_time_s=triggered,
            expected=args.expected,false_positive=(args.expected=='failure' and evaluator.success),
            false_negative=(args.expected=='success' and not evaluator.success),
            note='One complete episode per video; timestamps reconstructed from FPS for offline replay only')
        save_json(args.output/'summary.json',summary)
        print(json.dumps(summary,indent=2))
    finally:
        cap.release()
        if writer is not None: writer.release()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('calibrate',help='Select cup interior in a clear EMPTY-cup raw frame')
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--image',type=Path); source.add_argument('--video',type=Path)
    p.add_argument('--time',type=float,default=0)
    p.add_argument('--camera-key',required=True)
    p.add_argument('--color-order',choices=['BGR','RGB'],default='BGR')
    p.add_argument('--polygon',type=Path,help='Normalized polygon JSON; omit for mouse UI')
    p.add_argument('--output',type=Path,required=True); p.set_defaults(func=calibrate)
    p=sub.add_parser('sample',help='Extract a manually labeled video interval; label the whole interval correctly')
    p.add_argument('--video',type=Path,required=True)
    p.add_argument('--start',type=float,required=True); p.add_argument('--end',type=float,required=True)
    p.add_argument('--every',type=float,default=0.5)
    p.add_argument('--label',choices=LABELS,required=True)
    p.add_argument('--episode-id',required=True)
    p.add_argument('--split',choices=['train','val','test'],required=True)
    p.add_argument('--output',type=Path,required=True); p.set_defaults(func=sample)
    p=sub.add_parser('train',help='Train a CPU OpenCV forest on fixed-view local image features')
    p.add_argument('--config',type=Path,required=True); p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--output',type=Path,required=True)
    p.set_defaults(func=train)
    p=sub.add_parser('evaluate',help='Replay one complete episode from its empty-cup reset')
    p.add_argument('--config',type=Path,required=True); p.add_argument('--video',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True); p.add_argument('--annotated',action='store_true')
    p.add_argument('--expected',choices=['success','failure','unknown'],default='unknown')
    p.set_defaults(func=evaluate)
    args=parser.parse_args(); args.func(args)


if __name__=='__main__':
    main()
