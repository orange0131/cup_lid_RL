"""Fixed-view, one-slice lemon reward. No robot SDK, network, or GPU required.

A clear empty cup must be observed after reset. Geometry/color is a baseline,
not proof of 3D containment; validate on real hard negatives before training RL.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

LABELS = ('empty', 'inside', 'uncertain')
FEATURE_VERSION = 'lab16-hsv16-context-v1'


def read_bgr(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Cannot read image: {path}')
    return image


def fingerprint(config):
    data = {k: config[k] for k in ('image_size', 'cup_polygon', 'context_margin')}
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def geometry(config):
    w, h = config['image_size']
    points = np.rint(np.asarray(config['cup_polygon']) * [w-1, h-1]).astype(np.int32)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [points], 255)
    if np.count_nonzero(mask) < 100:
        raise ValueError('Cup polygon is too small')
    x, y, bw, bh = cv2.boundingRect(points)
    margin = max(2, round(max(bw, bh) * config['context_margin']))
    bounds = (max(0, x-margin), max(0, y-margin), min(w, x+bw+margin), min(h, y+bh+margin))
    x0, y0, x1, y1 = bounds
    inner = mask[y0:y1, x0:x1] > 0
    # Use a narrow rim band: averaging over the whole context would dilute a
    # hand/tool crossing one side of the cup. The wider context feeds the classifier.
    radius = max(2, round(min(bw, bh) * 0.12))
    expanded = cv2.dilate(inner.astype(np.uint8), np.ones((2*radius+1, 2*radius+1),np.uint8))
    guard = (expanded > 0) & ~inner
    if guard.sum() < 20:
        raise ValueError('Cup ROI needs surrounding context')
    return points, bounds, inner, guard


def features(frame, config):
    _, (x0,y0,x1,y1), inner, _ = geometry(config)
    crop = frame[y0:y1, x0:x1]
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    small = cv2.resize(lab, (16,16), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()/255
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0,1], inner.astype(np.uint8), [16,8], [0,180,0,256]).ravel()
    hist /= max(1, hist.sum())
    return np.concatenate([small, hist]).astype(np.float32)


def load_config(path):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text())
    if cfg.get('schema_version') != 1:
        raise ValueError('Unsupported detector schema')
    size = cfg.get('image_size')
    if not isinstance(size, list) or len(size) != 2 or any(type(v) is not int or v < 32 for v in size):
        raise ValueError('image_size must be [width,height] of the raw camera frame')
    points = np.asarray(cfg.get('cup_polygon'), dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all() or np.any((points < 0)|(points > 1)):
        raise ValueError('cup_polygon requires >=3 normalized [x,y] points')
    defaults = dict(backend='reference', context_margin=0.35, color_order='BGR',
        timestamp_key='camera_timestamp_s', frame_id_key='camera_frame_id',
        confirm_seconds=0.8, empty_seconds=0.4, min_frames=4, max_frame_gap=0.35,
        difference_threshold=30, max_guard_change=0.12, max_motion_fraction=0.03,
        min_lemon_fraction=0.04, max_lemon_fraction=0.85, empty_change_fraction=0.03,
        hsv_lower=[12,65,45], hsv_upper=[45,255,255], classifier_threshold=0.9)
    cfg = {**defaults, **cfg}
    if cfg['backend'] not in ('reference','classifier') or cfg['color_order'] not in ('BGR','RGB'):
        raise ValueError('Invalid backend/color_order')
    if not isinstance(cfg.get('camera_key'), str) or not cfg['camera_key']:
        raise ValueError('Set the raw main-camera image key')
    for key in ('context_margin','confirm_seconds','empty_seconds','max_frame_gap'):
        if not np.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f'{key} must be positive')
    if type(cfg['min_frames']) is not int or cfg['min_frames'] < 2:
        raise ValueError('min_frames must be >=2')
    for key in ('max_guard_change','max_motion_fraction','min_lemon_fraction','max_lemon_fraction','empty_change_fraction','classifier_threshold'):
        if not np.isfinite(cfg[key]) or not 0 < cfg[key] <= 1:
            raise ValueError(f'Invalid {key}')
    if cfg['min_lemon_fraction'] >= cfg['max_lemon_fraction']:
        raise ValueError('Invalid lemon area bounds')
    for key in ('hsv_lower','hsv_upper'):
        a=np.asarray(cfg[key]); cap=np.array([179,255,255])
        if a.shape != (3,) or not np.isfinite(a).all() or np.any(a<0) or np.any(a>cap):
            raise ValueError(f'Invalid {key}')
    if np.any(np.asarray(cfg['hsv_lower']) > cfg['hsv_upper']):
        raise ValueError('Invalid HSV range')
    if not 0 < cfg['difference_threshold'] <= 255:
        raise ValueError('Invalid difference_threshold')
    for key in ('empty_reference','classifier_model'):
        if cfg.get(key):
            cfg[key] = str((path.parent / cfg[key]).resolve())
    if not cfg.get('empty_reference'):
        raise ValueError('Calibrate with a clear EMPTY-cup reference image first')
    geometry(cfg)
    return cfg


@dataclass(frozen=True)
class Detection:
    success: bool = False
    reward: float = 0.0
    state: str = 'waiting_empty'
    reason: str = 'reset'
    label: str = 'uncertain'
    score: float = 0.0
    inside_fraction: float = 0.0
    guard_change: float = 0.0
    motion_fraction: float = 0.0
    confirmed_seconds: float = 0.0

    def as_dict(self):
        return asdict(self)


class LemonInCupDetector:
    """detect(raw_obs)->(success, False); evaluate()->Detection with one-shot reward.

    Capture timestamps are seconds and must be increasing, from one clock.
    frame_id is optional with a real capture timestamp, never with a wall-clock
    timestamp synthesized on every RPC call. Missing metadata gives no reward.
    """
    def __init__(self, config_path):
        self.config = load_config(config_path)
        c = self.config
        self.points, self.bounds, self.inner, self.guard = geometry(c)
        self.reference = read_bgr(c['empty_reference'])
        if self.reference.shape[:2][::-1] != tuple(c['image_size']):
            raise ValueError('Reference size differs from calibration')
        x0,y0,x1,y1 = self.bounds
        self.ref_crop = cv2.GaussianBlur(self.reference[y0:y1,x0:x1],(5,5),0)
        self.model = None
        if c['backend'] == 'classifier':
            model_path = Path(c.get('classifier_model',''))
            metadata = json.loads(model_path.with_suffix('.json').read_text())
            if metadata.get('feature_version') != FEATURE_VERSION or metadata.get('labels') != list(LABELS) or metadata.get('geometry_sha256') != fingerprint(c):
                raise ValueError('Classifier geometry/feature/label mismatch; retrain for this calibration')
            if metadata.get('model_sha256') != hashlib.sha256(model_path.read_bytes()).hexdigest():
                raise ValueError('Classifier checksum mismatch')
            self.model = cv2.ml.RTrees_load(str(model_path))
            if not self.model.isTrained():
                raise ValueError('Classifier is not trained')
        self.reset_sequence()

    def reset_sequence(self):
        self.success = False
        self.armed = False
        self.last_timestamp = None
        self.last_frame_id = None
        self.previous_crop = None
        self._empty_start = self._candidate_start = None
        self._empty_count = self._candidate_count = 0
        self.last_result = Detection()

    def _clear_runs(self):
        self._empty_start = self._candidate_start = None
        self._empty_count = self._candidate_count = 0

    def _unknown(self, reason):
        self._clear_runs()
        self.previous_crop = None
        self.last_result = Detection(state='uncertain', reason=reason)
        return self.last_result

    def evaluate(self, raw_obs):
        c = self.config
        images = raw_obs.get('image', {}) if isinstance(raw_obs,dict) else {}
        if not isinstance(images, dict):
            images = {}
        def field(name):
            value = raw_obs.get(name) if isinstance(raw_obs,dict) else None
            return value.get(c['camera_key']) if isinstance(value,dict) else value
        return self.process(images.get(c['camera_key']), timestamp_s=field(c['timestamp_key']),
                            frame_id=field(c['frame_id_key']))

    def detect(self, raw_obs, debug=False, step=0, visualize_path=None):
        result = self.evaluate(raw_obs)
        if debug:
            print(f'[lemon_detector] step={step} {result.as_dict()}')
        if visualize_path is not None:
            frame=raw_obs.get('image',{}).get(self.config['camera_key'])
            if frame is not None:
                if not cv2.imwrite(str(visualize_path), self.annotate(frame)):
                    raise OSError(f'Could not write {visualize_path}')
        return result.success, False

    def process(self, frame, *, timestamp_s=None, frame_id=None):
        if self.success:
            self.last_result = Detection(success=True,state='success',reason='already_rewarded')
            return self.last_result
        try:
            timestamp = float(timestamp_s)
        except (TypeError,ValueError):
            return self._unknown('missing_capture_timestamp')
        if not np.isfinite(timestamp):
            return self._unknown('invalid_capture_timestamp')
        if self.last_timestamp is not None:
            if timestamp < self.last_timestamp:
                return self._unknown('out_of_order_timestamp')
            if timestamp == self.last_timestamp or (frame_id is not None and frame_id == self.last_frame_id):
                self.last_result = Detection(state='stale',reason='duplicate_frame')
                return self.last_result
            if timestamp-self.last_timestamp > self.config['max_frame_gap']:
                self._clear_runs()
                self.previous_crop = None
        self.last_timestamp, self.last_frame_id = timestamp, frame_id
        if not isinstance(frame,np.ndarray) or frame.dtype != np.uint8 or frame.shape != (*self.reference.shape[:2],3):
            return self._unknown('missing_or_invalid_frame')
        bgr = cv2.cvtColor(frame,cv2.COLOR_RGB2BGR) if self.config['color_order']=='RGB' else frame
        x0,y0,x1,y1=self.bounds
        crop=cv2.GaussianBlur(bgr[y0:y1,x0:x1],(5,5),0)
        threshold=self.config['difference_threshold']
        change=cv2.absdiff(crop,self.ref_crop).max(axis=2)>threshold
        # Test each side independently: a narrow finger on one side must not be
        # averaged away by three clear sides of the rim.
        yy,xx=np.indices(self.guard.shape)
        cy,cx=np.mean(np.argwhere(self.inner),axis=0)
        dx,dy=xx-cx,yy-cy
        sides=(dx>abs(dy), -dx>abs(dy), dy>=abs(dx), -dy>=abs(dx))
        guard_change=max(float(change[self.guard & side].mean())
                         for side in sides if np.any(self.guard & side))
        motion=1.0 if self.previous_crop is None else float((cv2.absdiff(crop,self.previous_crop).max(axis=2)>threshold).mean())
        self.previous_crop=crop.copy()
        hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
        yellow=cv2.inRange(hsv,np.array(self.config['hsv_lower'],np.uint8),np.array(self.config['hsv_upper'],np.uint8))>0
        candidate=(yellow & change & self.inner).astype(np.uint8)
        candidate=cv2.morphologyEx(candidate,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        n,_,stats,_=cv2.connectedComponentsWithStats(candidate,8)
        area=int(stats[1:,cv2.CC_STAT_AREA].max()) if n>1 else 0
        fraction=area/float(self.inner.sum())
        label,score='uncertain',0.0
        if guard_change<=self.config['max_guard_change'] and motion<=self.config['max_motion_fraction']:
            if self.model is None:
                if float(change[self.inner].mean())<=self.config['empty_change_fraction']:
                    label,score='empty',1.0
                elif self.config['min_lemon_fraction']<=fraction<=self.config['max_lemon_fraction']:
                    label,score='inside',1.0
            else:
                votes=self.model.getVotes(features(bgr,self.config)[None],0)
                counts=votes[1].astype(float)
                index=int(np.argmax(counts)); score=float(counts[index]/max(1,counts.sum()))
                if score>=self.config['classifier_threshold']:
                    label=LABELS[int(votes[0,index])]
        evidence=dict(label=label,score=score,inside_fraction=fraction,guard_change=guard_change,motion_fraction=motion)
        if not self.armed:
            if label=='empty':
                if self._empty_start is None: self._empty_start=timestamp
                self._empty_count+=1
                if timestamp-self._empty_start>=self.config['empty_seconds'] and self._empty_count>=self.config['min_frames']:
                    self.armed=True
                    self.last_result=Detection(state='ready',reason='empty_cup_confirmed',**evidence)
                    return self.last_result
            else:
                self._empty_start=None; self._empty_count=0
            self.last_result=Detection(state='waiting_empty',reason='need_clear_empty_cup',**evidence)
            return self.last_result
        if label!='inside':
            self._candidate_start=None; self._candidate_count=0
            self.last_result=Detection(state='ready' if label=='empty' else 'uncertain',
                reason=('guard_changed' if guard_change > self.config['max_guard_change']
                        else 'motion_detected' if motion > self.config['max_motion_fraction']
                        else label), **evidence)
            return self.last_result
        if self._candidate_start is None: self._candidate_start=timestamp
        self._candidate_count+=1
        elapsed=timestamp-self._candidate_start
        self.success=elapsed>=self.config['confirm_seconds'] and self._candidate_count>=self.config['min_frames']
        self.last_result=Detection(success=self.success,reward=float(self.success),
            state='success' if self.success else 'confirming',reason='stable_inside',confirmed_seconds=elapsed,**evidence)
        return self.last_result

    def annotate(self, frame):
        output=cv2.cvtColor(frame,cv2.COLOR_RGB2BGR) if self.config['color_order']=='RGB' else frame.copy()
        color=(0,200,0) if self.last_result.success else (0,180,255)
        cv2.polylines(output,[self.points],True,color,2)
        x0,y0,x1,y1=self.bounds
        cv2.rectangle(output,(x0,y0),(x1,y1),(255,150,0),1)
        cv2.putText(output,f'{self.last_result.state}: {self.last_result.reason}',(10,28),cv2.FONT_HERSHEY_SIMPLEX,0.65,color,2)
        return output


class LemonRewardEvaluator:
    """Robot-independent environment adapter. Termination is latched until reset.

    Call once per fresh observation. Repeated calls after termination return
    reward=0, done=True. The termination observation must remain in the trajectory.
    """
    def __init__(self, config_path):
        self.detector=LemonInCupDetector(config_path)
        self.done=False
        self.success=False
        self.last_info={}

    def reset(self):
        self.detector.reset_sequence()
        self.done=self.success=False
        self.last_info={}

    def get_info_for_step(self, raw_obs, *, timeout=False, failure=False, manual_success=False):
        if self.done:
            self.last_info={**self.last_info, 'reward':0.0, 'reason':'episode_already_ended'}
            return True,self.success,0.0,0.0
        result=self.detector.evaluate(raw_obs)
        # A simultaneous explicit task failure takes priority over visual success.
        self.success=bool((result.success or manual_success) and not failure)
        self.done=bool(self.success or timeout or failure)
        self.last_info={**result.as_dict(),'timeout':bool(timeout),'failure':bool(failure),
                        'success':self.success,'reward':float(self.success),'manual_success':bool(manual_success)}
        return self.done,self.success,float(self.success),float(not self.done)
