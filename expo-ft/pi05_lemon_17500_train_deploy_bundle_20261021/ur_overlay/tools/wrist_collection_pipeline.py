#!/usr/bin/env python3
"""One camera profile: closed rosbag -> verified server2 archive -> LeRobot -> cleanup."""
from __future__ import annotations

import argparse
from contextlib import closing
import fcntl
import json
from pathlib import Path
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
CONVERT = Path('/home/descfly/Convert_data')
DEFAULT_PROFILE = PROJECT / 'robot_control/config/collection_wrist_reset_20261008.json'
UNIT = 'lemon-wrist-reset-20261008.service'


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return default


def plain_path(path):
    path = Path(path).expanduser().absolute()
    if path.resolve() != path or path.is_symlink():
        raise ValueError(f'Refuse redirected/symlink path: {path}')
    return path


def alignment_metrics(record, fps):
    report = record['alignment']
    first = min((ep.get('source_start_ns', 0) for ep in record['episodes']), default=0)
    last = max((ep.get('source_end_ns', 0) for ep in record['episodes']), default=0)
    common = ((last - first) * fps + 500_000_000) // 1_000_000_000 + 1 if first and last else report['grid_frames']
    if not 0 < common <= report['grid_frames'] or report['retained_frames'] > common:
        raise ValueError('Invalid aligned source-time coverage')
    return {'raw_retention_ratio': report['retained_frames'] / max(1, report['grid_frames']),
            'common_interval_retention_ratio': report['retained_frames'] / common,
            'common_interval_grid_frames': common,
            'boundary_frames_excluded': report['grid_frames'] - common}


class Pipeline:
    def __init__(self, profile_path):
        sys.path.insert(0, str(CONVERT / 'src'))
        sys.path.insert(0, str(CONVERT / 'scripts'))
        import run_lemon_pi05_pipeline as archive
        from convest.config import load_config
        self.archive = archive
        self.profile_path = Path(profile_path).resolve()
        self.profile = read_json(self.profile_path)
        self.config_path = plain_path(self.profile['conversion_config'])
        self.config = load_config(self.config_path)
        self.raw = plain_path(self.profile['local_rosbag_root'])
        self.stage = plain_path(self.config['source_root'])
        self.output = plain_path(self.config['output_root'])
        self.state = plain_path(self.profile['state_dir'])
        self.check_paths()
        # Reuse the existing SHA-256 / rsync uploader in the new namespace.
        archive.LOCAL, archive.TASK = self.raw, self.state
        archive.REMOTE_HOST = self.profile['remote_host']
        archive.REMOTE_ROOT = self.profile['remote_rosbag_root']
        self.current = None

    def check_paths(self):
        tag = self.profile['profile_id']
        roots = (self.raw, self.stage, self.output, self.state)
        if not re.fullmatch(r'[A-Za-z0-9_-]+', tag):
            raise ValueError('Invalid camera profile id')
        for path in roots:
            if tag not in path.name:
                raise ValueError(f'Camera profile id must occur in each separate root: {path}')
            for other in roots:
                if path != other and (path.is_relative_to(other) or other.is_relative_to(path)):
                    raise ValueError('Raw/staging/dataset/state directories must not overlap')
        if len(set(roots)) != 4 or not self.output.is_relative_to(CONVERT / 'outputs'):
            raise ValueError('Use four separate roots and a new Convert_data/outputs dataset')
        if self.config['repo_id'].split('/')[-1] != self.output.name:
            raise ValueError('repo_id must match the new dataset name')
        if not self.stage.is_relative_to(CONVERT / 'staging') or not self.config.get('allow_missing_committed_sources'):
            raise ValueError('Use removable staging sources inside Convert_data/staging')
        remote = self.profile['remote_rosbag_root']
        if not re.fullmatch(r'/[A-Za-z0-9_./-]+', remote) or tag not in Path(remote).parts or '..' in Path(remote).parts:
            raise ValueError('Remote root must be an absolute separate camera-profile path')
        host = self.profile['remote_host']
        if not re.fullmatch(r'[A-Za-z0-9_.@:-]+', host) or host.startswith('-'):
            raise ValueError('Invalid SSH host')
        for key in ('settle_seconds', 'poll_seconds', 'retry_seconds'):
            if not isinstance(self.profile[key], (int, float)) or self.profile[key] <= 0:
                raise ValueError(f'{key} must be positive')
        if not 0 < self.profile['minimum_retained_frame_ratio'] <= 1:
            raise ValueError('Invalid retained-frame threshold')
        marker = self.output / 'conversion/manifest.json'
        if marker.exists():
            manifest = read_json(marker)
            if manifest.get('owner') != 'convest-data' or manifest['config'] != self.config:
                raise ValueError('Dataset belongs to a different conversion configuration')
        elif self.output.exists() and any(self.output.iterdir()):
            raise ValueError('Refuse a dataset without a conversion owner marker')

    def receipt_path(self, name):
        return self.state / 'episodes' / f'{name}.json'

    def save(self, **updates):
        self.current.update(updates, updated_at=time.time())
        self.archive.atomic_json(self.receipt_path(self.current['name']), self.current)

    def set(self, stage, percent=None, detail='', done=False):
        status = {'profile_id': self.profile['profile_id'], 'stage': stage,
                  'episode': self.current['name'] if self.current else None,
                  'percent': 100 if done else percent, 'detail': detail,
                  'dataset': str(self.output), 'updated_at': time.time()}
        self.archive.atomic_json(self.state / 'status.json', status)
        if self.current:
            self.save(stage=stage)
        if percent is None or done:
            print(f"{status['episode'] or '-'} [{stage}] {detail}", flush=True)

    def snapshot(self, directory, allow_sidecars=False):
        directory = plain_path(directory)
        if directory.parent != self.raw or not re.fullmatch(r'episode[0-9]+', directory.name):
            raise ValueError('Not a direct episode child of the configured raw root')
        files = {}
        for path in sorted(directory.iterdir()):
            plain_path(path)
            if not path.is_file() or (not allow_sidecars and path.name.endswith(('-wal', '-shm', '.tmp'))):
                raise ValueError(f'Bag is not fully closed or has unexpected entries: {path}')
            stat = path.stat()
            files[path.name] = {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
        return files

    def assert_unchanged(self, directory, files, missing_db3=False, allow_sidecars=False):
        actual = self.snapshot(directory, allow_sidecars=allow_sidecars)
        expected = {name: value for name, value in files.items()
                    if not (missing_db3 and name.endswith(('.db3', '.db3-wal', '.db3-shm', '.db3-journal')) and name not in actual)}
        if actual != expected:
            raise ValueError('Source changed after verification; keep local raw data')
        for name, value in expected.items():
            self.archive.assert_source(directory / name, value)

    @staticmethod
    def assert_not_open(path):
        code = subprocess.run(['fuser', '-s', str(path)], stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL).returncode
        if code != 1:
            raise ValueError(f'Bag still open, or fuser could not check it: {path}')

    def inspect(self, directory):
        import yaml
        files = self.snapshot(directory)
        state = read_json(directory / 'collection_state.json', {})
        if not state.get('finalized') or state.get('state') != 'finalized' or state.get('failures'):
            raise ValueError('Bag was not finalized successfully')
        if state.get('collection_profile_id', self.profile['profile_id']) != self.profile['profile_id']:
            raise ValueError('Recording camera profile differs from this pipeline')
        if state.get('rosbag_returncode', 0) != 0:
            raise ValueError('Recorder exited unsuccessfully')
        info = yaml.safe_load((directory / 'metadata.yaml').read_text())['rosbag2_bagfile_information']
        dbs = info['relative_file_paths']
        if (info['storage_identifier'] != 'sqlite3' or info.get('compression_format')
                or not dbs or len(set(dbs)) != len(dbs)
                or any(Path(name).name != name or not name.endswith('.db3') for name in dbs)
                or set(dbs) != {name for name in files if name.endswith('.db3')}):
            raise ValueError('Unsupported/mismatched SQLite bag file list')
        if info['duration']['nanoseconds'] <= 0:
            raise ValueError('Empty bag duration')
        expected = {row['topic_metadata']['name']: int(row['message_count'])
                    for row in info['topics_with_message_count']}
        topics = yaml.safe_load(Path(self.config['contract']).read_text())['topics']
        optional = {'left_hand_action', 'right_hand_action', 'hand_telemetry_status'}
        if any(expected.get(value['topic'], 0) <= 0 for key, value in topics.items() if key not in optional):
            raise ValueError('Required camera/joint/arm-action/status stream missing or empty')
        counts = {}
        for name in dbs:
            self.assert_not_open(directory / name)
            with closing(sqlite3.connect((directory / name).as_uri() + '?mode=ro', uri=True)) as db:
                if db.execute('PRAGMA quick_check').fetchall() != [('ok',)]:
                    raise ValueError(f'SQLite integrity check failed: {name}')
                sql = 'SELECT t.name, count(m.id) FROM topics t LEFT JOIN messages m ON t.id=m.topic_id GROUP BY t.id'
                for topic, count in db.execute(sql):
                    counts[topic] = counts.get(topic, 0) + count
        if counts != expected or sum(counts.values()) != info['message_count']:
            raise ValueError('SQLite topic/message counts differ from rosbag metadata')
        self.assert_unchanged(directory, files)
        return files

    def check_remote(self, name):
        remote = f"{self.archive.REMOTE_ROOT}/{name}"
        script = "from pathlib import Path; import sys; p=Path(sys.argv[1]); assert p.resolve()==p and not p.is_symlink(), 'remote symlink'; assert not p.exists() or all(not q.is_symlink() and (q.is_file() or q.name=='.rsync-partial') for q in p.iterdir()), 'unexpected remote entry'"
        self.archive.ssh('python3 -c ' + shlex.quote(script) + ' ' + shlex.quote(remote))

    def stage_source(self, directory, files):
        destination = plain_path(self.stage / directory.name)
        if destination.exists():
            if {p.name for p in destination.iterdir()} - set(files):
                raise ValueError('Staging differs from the frozen source')
            for path in destination.iterdir():
                self.archive.assert_source(path, files[path.name])
        else:
            destination.mkdir(parents=True)
        try:
            for name in files:
                source, target = directory / name, destination / name
                if target.exists():
                    continue
                if name.endswith('.db3'):
                    os.link(source, target)  # Same disk; no second multi-GB raw copy.
                else:
                    shutil.copy2(source, target)
        except Exception:
            shutil.rmtree(destination)
            raise
        self.assert_unchanged(directory, files)
        return destination

    def run_logged(self, args):
        with (self.state / 'build.log').open('a') as log:
            log.write('\n$ ' + shlex.join(args) + '\n')
            log.flush()
            subprocess.run(args, check=True, stdout=log, stderr=subprocess.STDOUT,
                           env={**os.environ, 'OMP_NUM_THREADS': '8', 'PYTHONNOUSERSITE': '1'})

    def converted_record(self, name):
        records = [read_json(path) for path in (self.output / 'conversion/records').glob('*.json')]
        matching = [record for record in records if record['source'] == str(self.stage / name)]
        if len(matching) != 1 or not matching[0]['episodes']:
            raise ValueError('No unique committed LeRobot record for this source')
        record = matching[0]
        report = record['alignment']
        # Recorder discovery and final draining are outside common sensor coverage.
        # Keep the raw ratio visible; never bridge a gap inside this interval.
        metrics = alignment_metrics(record, self.config['fps'])
        self.save(alignment_quality=metrics)
        if metrics['common_interval_retention_ratio'] < self.profile['minimum_retained_frame_ratio']:
            raise ValueError('Too few aligned frames retained; keep raw bag for inspection')
        if record['source_snapshot'] != [{'name': name, **value} for name, value in sorted(self.current['files'].items())]:
            raise ValueError('Converted source snapshot differs from the verified source')
        return record

    def cleanup(self, directory, files, record):
        verification = read_json(self.output / 'conversion/verification.json', {})
        info = read_json(self.output / 'meta/info.json')
        if (verification.get('status') != 'passed' or not verification.get('full_video_decode')
                or verification.get('episodes') != info['total_episodes']
                or verification.get('frames') != info['total_frames']):
            raise ValueError('Missing/current full-video LeRobot verification')
        for episode in record['episodes']:
            for relative in episode['paths']:
                path = plain_path(self.output / relative)
                if not path.is_relative_to(self.output) or not path.is_file() or path.stat().st_size == 0:
                    raise ValueError('Committed LeRobot output missing/redirected')
        self.check_remote(directory.name)
        if self.archive.remote_files(directory.name) != set(files):
            raise ValueError('Remote archive file list changed')
        if self.archive.remote_hashes(directory.name, sorted(files)) != self.current['hashes']:
            raise ValueError('Remote SHA-256 differs; keep local raw bag')
        recovering = bool(self.current.get('cleanup_authorized'))
        self.assert_unchanged(directory, files, missing_db3=recovering)
        for name in files:
            if name.endswith('.db3') and (directory / name).exists():
                self.assert_not_open(directory / name)
        staged = plain_path(self.stage / directory.name)
        if staged.exists():
            shutil.rmtree(staged)
        # Persist intent before unlink so an interrupted cleanup can resume safely.
        self.save(cleanup_authorized=True)
        for name, expected in files.items():
            if name.endswith('.db3') and (directory / name).exists():
                self.archive.assert_source(directory / name, expected)
                (directory / name).unlink()
        self.save(stage='complete', complete=True,
                  raw_bytes_deleted=sum(value['size'] for name, value in files.items() if name.endswith('.db3')),
                  lerobot_episodes=[ep['episode_index'] for ep in record['episodes']])

    def process(self, directory):
        self.current = read_json(self.receipt_path(directory.name), {'name': directory.name})
        state = read_json(directory / 'collection_state.json', {})
        if (self.current.get('archive_only') or self.current.get('discarded') or state.get('failures')
                or state.get('rosbag_returncode', 0) not in (0, None)):
            self.discard_failed_recording(directory, state)
            return
        if self.current.get('cleanup_authorized'):
            self.set('cleanup', detail='恢复已验证但中断的本地清理')
            record = self.converted_record(directory.name)
            # Reuse a full verification already covering the current dataset.
            verification = read_json(self.output / 'conversion/verification.json', {})
            info = read_json(self.output / 'meta/info.json', {})
            if not (verification.get('status') == 'passed'
                    and verification.get('full_video_decode') is True
                    and verification.get('episodes') == info.get('total_episodes')
                    and verification.get('frames') == info.get('total_frames')):
                self.run_logged([str(CONVERT / 'scripts/convest'), 'verify', str(self.output), '--full-video'])
            self.cleanup(directory, self.current['files'], record)
        else:
            self.set('validate', detail='检查收尾、SQLite 完整性及话题消息数量')
            files = self.inspect(directory)
            if self.current.get('files') not in (None, files):
                raise ValueError('Frozen source changed; refusing to replace an existing archive')
            self.save(files=files, error=None)
            if not self.current.get('hashes'):
                hashes, done = {}, 0
                total = sum(item['size'] for item in files.values())
                for name, expected in files.items():
                    hashes[name] = self.archive.hash_file(directory / name, expected,
                        lambda count, base=done: self.set('local_hash', (base + count) * 100 / max(total, 1)))
                    done += expected['size']
                self.save(hashes=hashes)
            self.assert_unchanged(directory, files)
            # Produce the urgently needed LeRobot data before the slower remote archive.
            self.set('convert', detail='先转换到独立 LeRobot 数据集；上传稍后进行')
            self.stage_source(directory, files)
            command = [str(CONVERT / 'scripts/convest'), 'convert', '--config', str(self.config_path),
                       '--episode', directory.name, '--workers', '1']
            if (self.output / 'conversion/manifest.json').exists():
                command.append('--resume')
            self.run_logged(command)
            record = self.converted_record(directory.name)
            self.set('dataset_verify', detail='验证 Parquet、索引和三路视频的全部帧')
            verification = read_json(self.output / 'conversion/verification.json', {})
            info = read_json(self.output / 'meta/info.json', {})
            if not (verification.get('status') == 'passed'
                    and verification.get('full_video_decode') is True
                    and verification.get('episodes') == info.get('total_episodes')
                    and verification.get('frames') == info.get('total_frames')):
                self.run_logged([str(CONVERT / 'scripts/convest'), 'verify', str(self.output), '--full-video'])
            self.set('upload', detail='LeRobot 已校验；上传服务器2并校验 SHA-256')
            self.check_remote(directory.name)
            self.archive.upload_and_verify({'selected': [{'name': directory.name, 'files': files}]},
                                           {directory.name: self.current['hashes']}, self)
            self.set('cleanup', detail='服务器归档已校验；删除本地 db3')
            self.cleanup(directory, files, record)
        self.save(error=None, retry_at=0)
        self.set('complete', detail='已归档、转换并释放本地原始数据')

    def discard_failed_recording(self, directory, state):
        """User policy: discard finalized interrupted recordings, without upload."""
        if not state.get('finalized') or state.get('state') != 'finalized':
            raise ValueError('Interrupted recording is still open')
        if state.get('collection_profile_id', self.profile['profile_id']) != self.profile['profile_id']:
            raise ValueError('Recording camera profile differs from this pipeline')
        files = self.current.get('files') or self.snapshot(directory, allow_sidecars=True)
        recovering = bool(self.current.get('discard_authorized'))
        self.assert_unchanged(directory, files, missing_db3=recovering, allow_sidecars=True)
        for name in files:
            if (directory / name).exists():
                self.assert_not_open(directory / name)
        self.save(files=files, archive_only=False, discarded=True, discard_authorized=True,
                  recording_failures=state.get('failures', []))
        self.set('discard', detail='按用户策略删除中断录制，不上传、不转换')
        for name, expected in files.items():
            if name.endswith(('.db3', '.db3-wal', '.db3-shm', '.db3-journal')) and (directory / name).exists():
                self.archive.assert_source(directory / name, expected)
                (directory / name).unlink()
        self.save(complete=True, error=None, retry_at=0,
                  raw_bytes_deleted=sum(v['size'] for n, v in files.items() if n.endswith('.db3')))
        self.set('discarded', detail='中断录制已删除；小型异常说明保留以防 episode 编号复用')

    def write_quality_report(self):
        records = [read_json(p) for p in sorted((self.output / 'conversion/records').glob('*.json'))]
        minimum = self.profile.get('minimum_training_segment_frames', 50)
        recommended, excluded, mappings, rows = [], [], {}, []
        for record in records:
            name = Path(record['source']).name
            metrics = alignment_metrics(record, self.config['fps'])
            ratio = metrics['common_interval_retention_ratio']
            ids = [ep['episode_index'] for ep in record['episodes']]
            mappings[name] = ids
            flags = []
            if metrics['boundary_frames_excluded']:
                flags.append(f"首尾未齐全 {metrics['boundary_frames_excluded']} 帧")
            if len(ids) > 1:
                flags.append('中途有效性缺口，分段保存')
            for ep in record['episodes']:
                ident = ep['episode_index']
                if ep['length'] >= minimum and ratio >= self.profile['minimum_retained_frame_ratio']:
                    recommended.append(ident)
                else:
                    excluded.append(ident)
                    flags.append(f"索引 {ident} 暂不训练（{ep['length']} 帧）")
            rows.append(f"| {name} | {','.join(map(str,ids))} | {','.join(str(ep['length']) for ep in record['episodes'])} | {metrics['raw_retention_ratio']:.2%} | {ratio:.2%} | {'；'.join(flags) or '时序满足当前标准'} |")
        discarded = []
        for p in sorted((self.state / 'episodes').glob('*.json')):
            r = read_json(p)
            if r.get('discarded'):
                discarded.append(r['name'])
                rows.append(f"| {r['name']} | — | — | — | — | 中断录制，按用户要求删除；{'；'.join(r.get('recording_failures',[])).split('；rosbag 输出')[0]} |")
        selection = {'dataset':str(self.output), 'minimum_segment_frames':minimum,
                     'recommended_episode_indices':sorted(recommended), 'excluded_episode_indices':sorted(excluded),
                     'source_to_episode_indices':mappings, 'discarded_recordings':discarded,
                     'note':'候选通过时间对齐及长度检查，不代表任务示教成功；按原始 rosbag 分组划分 train/val/test，训练窗口不得跨 episode。'}
        text = f'''# 新腕部相机数据质量报告

自动生成；相机布局 {self.profile['profile_id']}。原始 rosbag 编号和 LeRobot episode_index 不同。
rosbag：{self.raw}
服务器 rosbag：{self.profile['remote_rosbag_root']}
LeRobot：{self.output}

共 {len(records)} 条已转换原始录制，{sum(len(r['episodes']) for r in records)} 个连续片段；已丢弃中断录制 {len(discarded)} 条。
最低候选片段长度：{minimum} 帧（{minimum/self.config['fps']:.1f} 秒）；训练动作窗口应按实际 action_horizon 调整这个长度。
训练候选索引：{','.join(map(str,sorted(recommended)))}。
暂排除索引：{','.join(map(str,sorted(excluded)))}。

## 已查明的问题

episode18：首个右腕 RGB 到录制后约3.93秒才出现；有效段4.0–32.8秒内没有时间缺口。原始保留率87.58%，有效覆盖内保留率100%。索引18可以作为连续的部分任务候选，但不保证保留完整任务开头。
episode60：启动缺帧，末尾头部 RGB 覆盖不足，约3秒处双臂反馈出现198毫秒间隔。索引64只有7帧，暂排除；索引65有271帧，是连续部分任务候选。有效覆盖内保留278/279帧。真实缺口仍被隔开，未插值填补。
消息负载统计：/cam0/depth/points占episode18消息字节的58.2%，episode60的58.6%，而Pi0.5转换没有使用该话题。
录制日志：episode18传输层丢消息16条，episode60为224条。计数包含非训练话题，不等于同样数量的训练帧。
头部相机接收延迟中位数约265–268ms；这是观测到的端到端延迟，尚不能全部归因于时钟漂移。
episode67、68：日志明确显示SQLite磁盘满，录制未正常收尾；不用于训练，不再上传。

## 筛选和采集规则

首尾尚未同时覆盖的区间与中途丢帧分开统计；原始保留率仍完整报告。有效覆盖内仍用90%门槛，保留150ms新鲜度检查。
不拼接缺口，不用插值制造相机或机器人反馈，不把稀疏但合法的保持目标当作丢消息。
连续片段可训练；过短片段暂排除。来自同一次rosbag的多个片段必须进入同一个train/val/test集合。
新增录制去掉体积大的/cam0/depth/points，保留深度和内参；采用1GiB缓存、50ms发现间隔。
UI在全部话题订阅后预热1秒，显示“正在采集”后再开始示教；磁盘不足30GB不启动，低于10GB提前停止。
采集端改动需重启UI后生效。异步硬件与传输不能保证永久零丢帧，真实缺口仍会拒绝或拆分。

## 逐条记录

| 原始录制 | LeRobot索引 | 各段帧数 | 原始保留率 | 有效覆盖保留率 | 问题及处理 |
|---|---|---|---|---|---|
''' + '\n'.join(rows) + '\n'
        for destination in (self.raw/'DATA_QUALITY.md', self.output/'DATA_QUALITY.md'):
            if destination.parent == self.output and not (self.output/'conversion/manifest.json').exists():
                continue
            if not destination.exists() or destination.read_text() != text:
                temp=destination.with_name('.DATA_QUALITY.md.tmp')
                temp.write_text(text,encoding='utf-8');os.replace(temp,destination)
        if (self.output/'conversion/manifest.json').exists():
            path=self.output/'training_selection.json'
            if read_json(path) != selection:
                self.archive.atomic_json(path, selection)

    def tick(self):
        errors, pending = 0, 0
        for directory in sorted(self.raw.glob('episode*'), key=lambda p: int(p.name[7:]) if p.name[7:].isdigit() else -1):
            if not re.fullmatch(r'episode[0-9]+', directory.name):
                continue
            receipt = read_json(self.receipt_path(directory.name), {})
            if receipt.get('complete'):
                continue
            state = read_json(directory / 'collection_state.json', {})
            if not state.get('finalized'):
                continue
            pending += 1
            if receipt.get('retry_at', 0) > time.time():
                errors += 1
                continue
            try:
                failed_recording = bool(state.get('failures')) or state.get('rosbag_returncode', 0) not in (0, None)
                snapshot = self.snapshot(directory, allow_sidecars=failed_recording)
                if time.time_ns() - max((v['mtime_ns'] for v in snapshot.values()), default=time.time_ns()) < self.profile['settle_seconds'] * 1e9:
                    continue
                self.process(directory)
            except Exception as exc:
                self.current = read_json(self.receipt_path(directory.name), {'name': directory.name})
                self.save(error=f'{type(exc).__name__}: {exc}', retry_at=time.time() + self.profile['retry_seconds'])
                self.set('failed', detail=str(exc))
                errors += 1
        self.current = None
        receipts = [read_json(p) for p in (self.state / 'episodes').glob('*.json')]
        complete = sum(bool(p.get('complete')) and not p.get('archive_only') and not p.get('discarded') for p in receipts)
        archived_only = sum(bool(p.get('complete')) and bool(p.get('archive_only')) for p in receipts)
        discarded = sum(bool(p.get('complete')) and bool(p.get('discarded')) for p in receipts)
        remaining = sum(not p.get('complete') for p in receipts)
        self.write_quality_report()
        self.set('waiting', detail=f'已转换 {complete} 条；中断录制已丢弃 {discarded} 条；历史仅归档 {archived_only} 条；本轮失败 {errors} 条')
        return errors

    def watch(self, once=False):
        for path in (self.state, self.raw, self.stage):
            path.mkdir(parents=True, exist_ok=True)
        with (self.state / 'pipeline.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            while True:
                errors = self.tick()
                if once:
                    return int(bool(errors))
                time.sleep(self.profile['poll_seconds'])

    def check(self):
        for executable in ('rsync', 'ssh', 'fuser'):
            if shutil.which(executable) is None:
                raise RuntimeError(f'Missing {executable}')
        self.archive.ssh('python3 --version')
        print(json.dumps({'status': 'ready', 'profile': self.profile['profile_id'],
                          'local_rosbag': str(self.raw), 'lerobot': str(self.output),
                          'repo_id': self.config['repo_id'],
                          'server2_rosbag': self.profile['remote_rosbag_root']}, ensure_ascii=False, indent=2))


def start_service(pipeline):
    pipeline.check()
    pipeline.raw.mkdir(parents=True, exist_ok=True)
    pipeline.state.mkdir(parents=True, exist_ok=True)
    unit_path = Path.home() / '.config/systemd/user' / UNIT
    unit_path.parent.mkdir(parents=True, exist_ok=True)
    command = shlex.join([str(CONVERT / '.runtime/bin/python'), str(Path(__file__).resolve()),
                          '--profile', str(pipeline.profile_path), 'watch'])
    unit_path.write_text(f"""[Unit]
Description=Archive and convert new wrist-camera Lemon recordings
After=network-online.target

[Service]
Type=simple
ExecStart={command}
Restart=on-failure
RestartSec=15
Nice=10
Environment=PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 PYTHONNOUSERSITE=1
StandardOutput=append:{pipeline.state}/pipeline.log
StandardError=append:{pipeline.state}/pipeline.log

[Install]
WantedBy=default.target
""")
    subprocess.run(['systemctl', '--user', 'daemon-reload'], check=True)
    subprocess.run(['systemctl', '--user', 'enable', '--now', UNIT], check=True)
    print(f'后台监控已启动：{UNIT}；无需保持终端打开。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, default=DEFAULT_PROFILE)
    parser.add_argument('command', choices=['check', 'start', 'watch', 'once', 'status'])
    args = parser.parse_args()
    if args.command == 'status':
        profile = read_json(args.profile)
        state = Path(profile['state_dir'])
        recovery = subprocess.run(['systemctl', '--user', 'is-active', '--quiet',
                                   'lemon-emergency-space-20261008.service'],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if recovery.returncode == 0:
            print('正在腾出转换所需空间：旧部署 rosbag 上传并校验后清理，结束后自动恢复新数据流水线。')
            log = CONVERT / 'cleanup_20261008/emergency_offload.log'
            if log.exists():
                with log.open('rb') as stream:
                    stream.seek(max(0, log.stat().st_size - 1500))
                    lines = stream.read().decode(errors='replace').replace('\r', '\n').splitlines()
                if lines:
                    print(lines[-1].strip())
        print(json.dumps(read_json(state / 'status.json', {'stage': 'not_started'}), ensure_ascii=False, indent=2))
        raw = Path(profile['local_rosbag_root'])
        directories = [p for p in raw.glob('episode*') if re.fullmatch(r'episode[0-9]+', p.name)]
        receipts = [read_json(state / 'episodes' / f'{p.name}.json', {}) for p in directories]
        converted = sum(bool(r.get('complete')) and not r.get('archive_only') and not r.get('discarded') for r in receipts)
        archived = sum(bool(r.get('complete')) and bool(r.get('archive_only')) for r in receipts)
        discarded = sum(bool(r.get('complete')) and bool(r.get('discarded')) for r in receipts)
        raw_bytes = sum(p.stat().st_size for d in directories for p in d.glob('*.db3'))
        print(f'总采集 {len(directories)} | 已转换并清理 {converted} | 中断已丢弃 {discarded} | 历史仅归档 {archived} | 待处理 {len(directories)-converted-archived-discarded}')
        print(f'本地待清理 rosbag {raw_bytes / 2**30:.1f} GiB | 磁盘可用 {shutil.disk_usage(raw).free / 2**30:.1f} GiB')
        for path in sorted((state / 'episodes').glob('*.json')):
            receipt = read_json(path)
            if receipt.get('error'):
                print(f"{path.stem}: {receipt.get('stage')} {receipt['error']}")
        return 0
    pipeline = Pipeline(args.profile)
    if args.command == 'check':
        pipeline.check()
    elif args.command == 'start':
        start_service(pipeline)
    else:
        return pipeline.watch(once=args.command == 'once')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
