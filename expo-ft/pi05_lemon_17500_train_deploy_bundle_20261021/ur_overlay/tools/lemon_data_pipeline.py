#!/usr/bin/env python3
"""One guarded, resumable job for the September 21 Lemon 56 + 74 bag dataset.

Run with Convert_data/.runtime/bin/python; status/watch need only system Python.
Never controls the robot. Remote archives and the old Zarr are read-only here.
"""
import argparse
from decimal import Decimal
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

TASK = Path('/home/descfly/lemon-pipeline-130')
UPLOAD = Path('/home/descfly/lemon-upload-74-H5g5OiCg')
UPLOAD_UNIT = 'lemon-upload-74-202.service'
UNIT = 'lemon-data-130.service'
LOCAL = Path('/home/descfly/Desktop/Lemon_move')
CONVERT = Path('/home/descfly/Convert_data')
TRAIN = Path('/home/descfly/DP3_Bimanual_Training')
SEED = CONVERT / 'outputs/lemon_move_dp3_uncropped/lemon_all'
INTERMEDIATE = CONVERT / 'outputs/lemon_move_dp3_uncropped_130bags/lemon_all'
FINAL = TRAIN / '3D-Diffusion-Policy/data/lemon_move_dp3_4096_130bags.zarr'
TRAIN_EXPERIMENT = 'lemon-move-dp3-130bags-300ep-gaussian'
TRAIN_OUTPUT = TRAIN / 'data/outputs' / TRAIN_EXPERIMENT
TRAIN_EPOCHS = 300
CHECKPOINT_EVERY = 30
REMOTE = 'user@192.168.10.202:/data/data-fruits/real/scoop-lemon/rosbag/'
SSH = ['ssh', '-o', 'HostKeyAlias=192.168.10.39', '-o', 'StrictHostKeyChecking=yes',
       '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', '-o', 'ServerAliveInterval=30',
       '-o', 'ServerAliveCountMax=3']
NAMES = [f'episode{i}' for i in [*range(60, 132), 135, 136]]
STAGES = [('upload', '上传服务器'), ('archive_verify', '服务器内容校验'),
          ('cleanup', '本地哈希留档及释放 rosbag'), ('seed', '复制旧 56 条中间 Zarr'),
          ('convert', '逐条取回并扩充中间 Zarr'), ('verify', '中间 Zarr 完整性检查'),
          ('final', '原区域裁剪 + 4096 点采样'), ('final_verify', '最终 Zarr 验证'),
          ('training', 'DP3 训练 300 轮')]


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def tail(path, size=65536):
    try:
        with Path(path).open('rb') as stream:
            stream.seek(max(0, stream.seek(0, 2) - size))
            return stream.read().decode(errors='replace')
    except FileNotFoundError:
        return ''


def rsync_percent(path):
    matches = re.findall(r'[\d,]+\s+(\d+)%\s+[\d.]+\w+/s', tail(path))
    return float(matches[-1]) if matches else None


def service(unit):
    result = subprocess.run(['systemctl', '--user', 'show', unit, '-p', 'ActiveState',
                             '-p', 'SubState', '-p', 'ExecMainStatus', '-p', 'MainPID'],
                            check=True, capture_output=True, text=True)
    return dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)


def upload_finished(state):
    return (state.get('ActiveState') == 'active' and state.get('SubState') == 'exited'
            and state.get('ExecMainStatus') == '0')


class Status:
    def __init__(self):
        self.path = TASK / 'status.json'
        self.data = read_json(self.path) if self.path.exists() else {'steps': {}}
        self.last_write = 0

    def set(self, stage, percent=None, detail='', *, done=False, force=False):
        self.data.update(stage=stage, status='running', updated=time.time())
        self.data['steps'][stage] = dict(percent=100 if done else percent,
                                         detail=detail, status='done' if done else 'running')
        if force or done or time.monotonic() - self.last_write >= 1:
            atomic_json(self.path, self.data)
            self.last_write = time.monotonic()

    def finish(self, error=None):
        self.data.update(status='failed' if error else 'complete', error=error, updated=time.time(),
                         intermediate=str(INTERMEDIATE), final=str(FINAL), training=str(TRAIN_OUTPUT))
        atomic_json(self.path, self.data)


def parse_inventory(text, root=LOCAL, names=NAMES):
    inventory = {name: {} for name in names}
    for line in text.splitlines():
        filename, size, mtime = line.split('\t')
        path = Path(filename)
        if path.parent.parent != root or path.parent.name not in inventory:
            raise ValueError(f'Unexpected upload path: {path}')
        name = path.parent.name
        allowed = {'metadata.yaml', 'collection_state.json', 'rosbag_record.log', f'{name}_0.db3'}
        if path.name not in allowed or path.name in inventory[name]:
            raise ValueError(f'Unexpected/duplicate upload file: {path}')
        inventory[name][path.name] = {'size': int(size), 'mtime_ns': int(Decimal(mtime) * 10**9)}
    if any(len(files) != 4 for files in inventory.values()):
        raise ValueError('Upload inventory must contain exactly four files for each selected bag')
    return inventory


def check_file(path, expected):
    if path.is_symlink() or path.parent.is_symlink() or path.resolve() != path.absolute():
        raise ValueError(f'Refuse symlink or redirected path: {path}')
    stat = path.stat()
    if not path.is_file() or stat.st_size != expected['size'] or stat.st_mtime_ns != expected['mtime_ns']:
        raise ValueError(f'File changed since verified upload: {path}')


def hash_files(directory, files, progress=lambda done, total: None):
    total, done, hashes = sum(f['size'] for f in files.values()), 0, {}
    for name, expected in files.items():
        path = directory / name
        check_file(path, expected)
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(block)
                done += len(block)
                progress(done, total)
        check_file(path, expected)
        hashes[name] = digest.hexdigest()
    return hashes


def setup():
    TASK.mkdir(parents=True, exist_ok=True)
    plan_path = TASK / 'plan.json'
    if plan_path.exists():
        plan = read_json(plan_path)
        if 'contract_files' not in plan and not (TASK / 'archive_verified.json').exists():
            config = plan['config']
            plan['contract_files'] = {
                str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in [Path(config['contract']), *Path(config['schema_dir']).glob('*.msg')]
            }
            atomic_json(plan_path, plan)
        return plan
    if INTERMEDIATE.exists() or FINAL.exists():
        raise FileExistsError('New output path already exists without a task manifest')
    original = read_json(SEED / 'conversion/manifest.json')
    attrs = read_json(TRAIN / '3D-Diffusion-Policy/data/lemon_move_dp3_4096.zarr/.zattrs')
    if read_json(SEED / 'conversion/verification.json')['status'] != 'passed':
        raise ValueError('Old intermediate has no passing verification')
    records = sorted((SEED / 'conversion/records').glob('*.json'))
    if len(records) != 56 or not read_json(SEED / 'dataset_uncropped.zarr/.zattrs')['conversion_complete']:
        raise ValueError('Expected the complete original 56-bag intermediate')
    crop = {key: attrs[key] for key in ('crop_min', 'crop_max', 'clip_planes')}
    atomic_json(TASK / 'crop_config.json', crop)
    before = (UPLOAD / 'source.before').read_text()
    plan = dict(inventory=parse_inventory(before), config=original['config'],
                upload_inventory_sha256=hashlib.sha256(before.encode()).hexdigest(),
                seed_manifest=original, crop=crop, remote=REMOTE,
                seed_records={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in records},
                contract_files={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in [Path(original['config']['contract']),
                                          *Path(original['config']['schema_dir']).glob('*.msg')]})
    atomic_json(plan_path, plan)
    return plan


def converter_modules():
    sys.path.insert(0, str(CONVERT / 'src'))
    import yaml
    from convest.formats import dp3_zarr
    from convest.recipes import dp3
    from convest.sources import gello_rosbag2 as source
    from convest.dp3_pipeline import load_records
    return yaml, dp3_zarr, dp3, source, load_records


def preflight(plan):
    """Run real alignment and the full crop/final verifier on two recent frames."""
    yaml, writer, recipe, source, _ = converter_modules()
    config = plan['config']
    recipe.validate_config(config)
    contract = yaml.safe_load(Path(config['contract']).read_text())
    recipe.validate_contract(contract, config)
    item = source.discover(LOCAL / 'episode136')[0]
    if not (item['eligible'] or item['raw_finalized']):
        raise ValueError(item['reason'])
    with tempfile.TemporaryDirectory(prefix='preflight-', dir=TASK) as temporary:
        root = Path(temporary) / 'intermediate'
        atomic_json(root / 'conversion/manifest.json', plan['seed_manifest'])
        store = writer.recover(root, [], config)
        with source.Bag(item['path'], config['schema_dir']) as bag:
            streams, aligned = recipe.prepare(source, bag, item, config, contract)
            if not aligned.segments:
                raise ValueError('Recent bag has no valid aligned segments')
            begin, end = aligned.segments[0]
            episode = writer.append_segment(store, bag, streams, aligned,
                                            (begin, min(begin + 2, end)), config, contract, item['path'])
        episode.update(episode_index=0, segment_index=0, source_recording_id=item['source_recording_id'])
        record = dict(source=item['path'], episodes=[episode], alignment=aligned.report, elapsed_seconds=0)
        atomic_json(root / 'conversion/records/000000.json', record)
        writer.finalize(root, [record], config, contract, 'lemon_all')
        writer.verify(root)
        subprocess.run(final_command(root, Path(temporary) / 'probe.zarr', 1, episode['length'], 1),
                       check=True)
    atomic_json(TASK / 'preflight.json', dict(status='passed', bag='episode136', frames=episode['length'],
                                             crop=plan['crop'], time=time.time()))


def wait_upload(plan, status):
    receipt = TASK / 'archive_verified.json'
    if receipt.exists():
        if read_json(receipt)['inventory_sha256'] != plan['upload_inventory_sha256']:
            raise ValueError('Archive receipt belongs to a different inventory')
        return
    total = sum(f['size'] for files in plan['inventory'].values() for f in files.values())
    while True:
        state = service(UPLOAD_UNIT)
        if upload_finished(state):
            break
        if state.get('ActiveState') not in ('active', 'activating') or state.get('ExecMainStatus') != '0':
            raise RuntimeError(f'Upload service stopped or failed: {state}')
        verifying, read_bytes = False, 0
        for proc in Path('/proc').glob('[0-9]*'):
            try:
                args = (proc / 'cmdline').read_bytes().split(b'\0')
                if not args or Path(os.fsdecode(args[0])).name != 'rsync' or b'-rcn' not in args:
                    continue
                if REMOTE.encode() not in args:
                    continue
                verifying = True
                values = dict(line.split(': ', 1) for line in (proc / 'io').read_text().splitlines())
                read_bytes += int(values['rchar'])
            except (OSError, ValueError):
                continue
        if verifying or 'VERIFYING contents' in tail(UPLOAD / 'progress.log'):
            status.set('upload', done=True, detail='传输完成，尚未视为备份成功')
            status.set('archive_verify', min(99.9, read_bytes * 100 / total) if verifying else None,
                       'rsync 内容校验；百分比按本地读取字节估算，以校验退出结果为准', force=True)
        else:
            status.set('upload', rsync_percent(UPLOAD / 'progress.log'), '复用正在运行的上传任务', force=True)
        time.sleep(5)
    before, after = (UPLOAD / 'source.before').read_bytes(), (UPLOAD / 'source.after').read_bytes()
    if (hashlib.sha256(before).hexdigest() != plan['upload_inventory_sha256'] or before != after
            or (UPLOAD / 'verification.diff').read_bytes()
            or 'VERIFIED: all 74 episodes uploaded; checksums match' not in tail(UPLOAD / 'progress.log')):
        raise ValueError('Upload receipt/snapshot/checksum differences failed the deletion gate')
    for name, files in plan['inventory'].items():
        for filename, expected in files.items():
            check_file(LOCAL / name / filename, expected)
    atomic_json(receipt, dict(inventory_sha256=plan['upload_inventory_sha256'],
                              remote=REMOTE, service=state, time=time.time(), method='rsync -rcn; empty diff'))
    status.set('upload', done=True, detail='74 条传输完成')
    status.set('archive_verify', done=True, detail='全部文件校验一致；本地源文件未变化')


def delete_verified_db(directory, files, hashes):
    """Delete one exact, unmodified db3 only; caller persists its hashes first."""
    name = directory.name
    target = directory / f'{name}_0.db3'
    if (set(hashes) != set(files) or target.name not in files
            or any(not re.fullmatch('[a-f0-9]{64}', value) for value in hashes.values())):
        raise ValueError('Missing complete hash receipt')
    for filename, expected in files.items():
        if filename != target.name or target.exists():
            check_file(directory / filename, expected)
    if list(directory.glob('*.db3-wal')) or list(directory.glob('*.db3-shm')):
        raise ValueError(f'Possible active recording: {directory}')
    if target.exists():
        # Any open reader/recorder must finish before its backing bag is removed.
        opened = subprocess.run(['fuser', str(target)], capture_output=True)
        if opened.returncode != 1:
            raise RuntimeError(f'Bag is open, or fuser check failed: {target}')
        target.unlink()


def cleanup(plan, status):
    receipt = read_json(TASK / 'archive_verified.json')
    if receipt['inventory_sha256'] != plan['upload_inventory_sha256'] or receipt['remote'] != REMOTE:
        raise ValueError('Cleanup requires the matching verified archive receipt')
    total = sum(f['size'] for files in plan['inventory'].values() for f in files.values())
    finished = 0
    for index, name in enumerate(NAMES):
        files = plan['inventory'][name]
        directory = LOCAL / name
        receipt = TASK / 'hashes' / f'{name}.json'
        state = read_json(directory / 'collection_state.json')
        if not state.get('finalized') or state.get('failures'):
            raise ValueError(f'Unfinalized/failed source: {name}')
        if receipt.exists():
            hashes = read_json(receipt)
        else:
            hashes = hash_files(directory, files,
                lambda done, size: status.set('cleanup', (finished + done) * 100 / total,
                                             f'{name} 哈希留档；已清理 {index}/74 条'))
            atomic_json(receipt, hashes)  # durable before unlink; restart can reconcile a missing db3
        delete_verified_db(directory, files, hashes)
        finished += sum(f['size'] for f in files.values())
        status.set('cleanup', finished * 100 / total, f'已清理 {index + 1}/74 条 db3；保留元数据及编号', force=True)
    status.set('cleanup', done=True, detail='74 条本地 db3 已释放；服务器原始数据保留')


def run_logged(command, log, progress):
    with Path(log).open('wb') as output:
        with subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT,
                              env={**os.environ, 'RSYNC_RSH': shlex.join(SSH)}) as process:
            while process.poll() is None:
                progress()
                time.sleep(1)
            progress()
            if process.returncode:
                raise RuntimeError(f'Command exit {process.returncode}; see {log}: {tail(log, 1800)}')


def seed(plan, status):
    if (TASK / 'seed_complete.json').exists():
        return
    if shutil.disk_usage(CONVERT).free < 80 * 1024**3:
        raise OSError('Need at least 80 GiB free before copying and extending intermediate')
    for name, checksum in plan['seed_records'].items():
        if hashlib.sha256((SEED / 'conversion/records' / name).read_bytes()).hexdigest() != checksum:
            raise ValueError('Old intermediate records changed')
    log = TASK / 'seed.log'
    INTERMEDIATE.mkdir(parents=True, exist_ok=True)
    run_logged(['rsync', '-a', '--no-inc-recursive', '--info=progress2', str(SEED) + '/',
                str(INTERMEDIATE) + '/'], log,
               lambda: status.set('seed', rsync_percent(log), '独立复制，旧版中间 Zarr 保留'))
    marker = read_json(INTERMEDIATE / 'conversion/manifest.json')
    config = dict(plan['config'], output_root=str(INTERMEDIATE.parent),
                  repo_id='ur_o30/lemon_move_dp3_uncropped_130bags')
    marker.update(config=config, archive_extension=dict(seed=str(SEED), new_bags=NAMES,
                  remote=REMOTE, task=str(TASK), inventory_sha256=plan['upload_inventory_sha256']))
    # The archived old sources are intentionally absent. This job uses its own journal,
    # not the ordinary CLI's resume fingerprint/source-existence contract.
    marker['fingerprint'] = 'archive-extension:' + plan['upload_inventory_sha256']
    atomic_json(INTERMEDIATE / 'conversion/manifest.json', marker)
    atomic_json(TASK / 'seed_complete.json', dict(path=str(INTERMEDIATE), time=time.time()))
    status.set('seed', done=True, detail='原 56 条已独立复制')


def convert(plan, status):
    yaml, writer, recipe, source, load_records = converter_modules()
    config = read_json(INTERMEDIATE / 'conversion/manifest.json')['config']
    contract = yaml.safe_load(Path(config['contract']).read_text())
    records = load_records(INTERMEDIATE)
    committed = {Path(record['source']).name for record in records}
    expected = {Path(read_json(SEED / 'conversion/records' / name)['source']).name
                for name in plan['seed_records']} | set(NAMES)
    if len(committed) != len(records) or not committed <= expected:
        raise ValueError('Duplicate or unexpected source bag in conversion journal')
    store = writer.recover(INTERMEDIATE, records, config)
    cache = TASK / 'staging'
    cache.mkdir(exist_ok=True)
    for index, name in enumerate(NAMES):
        if name in committed:
            directory = cache / name
            if directory.exists():
                for filename, info in plan['inventory'][name].items():
                    path = directory / filename
                    if path.exists():
                        check_file(path, info)
                        path.unlink()
                directory.rmdir()
            continue
        if shutil.disk_usage(cache).free < 25 * 1024**3:
            raise OSError('Less than 25 GiB available for one-bag staging and conversion')
        started = time.monotonic()
        directory = cache / name
        files = plan['inventory'][name]
        hashes = read_json(TASK / 'hashes' / f'{name}.json')
        log = TASK / 'download.log'
        run_logged(['rsync', '-a', '--partial', '--no-inc-recursive', '--info=progress2',
                    REMOTE + name + '/', str(directory) + '/'], log,
                   lambda: status.set('convert', index * 100 / 74,
                       f'{index}/74 条已完成；{name} 下载 {rsync_percent(log)}%'))
        actual = hash_files(directory, files,
            lambda done, total: status.set('convert', index * 100 / 74,
                f'{name} 下载内容 SHA256 校验 {done * 100 / total:.1f}%'))
        if actual != hashes:
            raise ValueError(f'Remote/staged content changed: {name}')
        item = source.discover(directory)[0]
        if not (item['eligible'] or item['raw_finalized']):
            raise ValueError(f'{name}: {item["reason"]}')
        episodes, finished_frames = [], 0
        with source.Bag(directory, config['schema_dir']) as bag:
            status.set('convert', index * 100 / 74, f'{name} 解析时间戳并对齐', force=True)
            streams, aligned = recipe.prepare(source, bag, item, config, contract)
            total_frames = sum(end - begin for begin, end in aligned.segments)
            if not total_frames:
                raise ValueError(f'{name}: no valid aligned frames; refusing to silently omit a bag')
            for segment, bounds in enumerate(aligned.segments):
                def progress(done, total):
                    frame = finished_frames + done
                    status.set('convert', (index + frame / total_frames) * 100 / 74,
                               f'{index}/74 条已提交；{name} 帧 {frame}/{total_frames} ({frame * 100 / total_frames:.1f}%)')
                result = writer.append_segment(store, bag, streams, aligned, bounds, config, contract,
                                               str(LOCAL / name), progress=progress)
                result.update(episode_index=sum(len(r['episodes']) for r in records) + len(episodes),
                              segment_index=segment, source_recording_id=item['source_recording_id'])
                episodes.append(result)
                finished_frames += result['length']
        for filename, expected_file in files.items():
            check_file(directory / filename, expected_file)
        record = dict(source=str(LOCAL / name), source_snapshot=[dict(name=n, **v) for n, v in sorted(files.items())],
                      source_sha256=hashes, source_recording_id=item['source_recording_id'],
                      alignment=aligned.report, episodes=episodes, remote_source=REMOTE + name,
                      elapsed_seconds=round(time.monotonic() - started, 3))
        atomic_json(INTERMEDIATE / f'conversion/records/{len(records):06d}.json', record)
        records.append(record)
        committed.add(name)
        # Exact validated staging files only; never recurse through a user data root.
        for filename in files:
            (directory / filename).unlink()
        directory.rmdir()
        status.set('convert', (index + 1) * 100 / 74, f'{name} 已提交；{index + 1}/74 条', force=True)
    if len(records) != 130 or committed != expected:
        raise ValueError('Expected exactly 130 unique source bags')
    writer.finalize(INTERMEDIATE, records, config, contract, 'lemon_all')
    summary = dict(source_bags=130, added_bags=74, episodes=sum(len(r['episodes']) for r in records),
                   frames=sum(e['length'] for r in records for e in r['episodes']), errors=[])
    atomic_json(INTERMEDIATE / 'conversion/summary.json', summary)
    status.set('convert', done=True, detail=f'130 条原始 bag；{summary["frames"]} 帧')
    status.set('verify', 0, '检查数组、时间戳、点云有限值与 episode 边界', force=True)
    writer.verify(INTERMEDIATE, progress=lambda done, total: status.set(
        'verify', min(99.9, done * 100 / total), '点云扫描进度；结束后核对时间戳和 episode 边界'))
    status.set('verify', done=True, detail='中间 Zarr 验证通过')
    return summary


def final_command(source, output, episodes, frames, workers=32):
    return [str(TRAIN / '.conda/bin/python'), str(TRAIN / 'scripts/bimanual_zarr.py'),
            'convert', str(source), str(output), '--crop-config', str(TASK / 'crop_config.json'),
            '--voxel-size', '0.005', '--num-points', '4096', '--expected-dim', '52',
            '--allow-camera-frame', '--workers', str(workers), '--chunk-frames', '64',
            '--expected-episodes', str(episodes), '--expected-frames', str(frames)]


def final_convert(summary, status):
    progress_file = FINAL.with_name(FINAL.name + '.progress.json')
    if not FINAL.exists():
        def progress():
            if not progress_file.exists():
                status.set('final', 0, '初始化 32 个转换进程')
                return
            value = read_json(progress_file)
            if value['status'] == 'verifying':
                status.set('final', done=True, detail='裁剪与采样完成')
                status.set('final_verify', None, '逐块验证最终数组、state/action 和来源清单')
            else:
                eta = value.get('eta_seconds')
                status.set('final', value['percent'],
                           f'{value["processed_frames"]}/{value["total_frames"]} 帧；预计剩余 {eta} 秒')
        run_logged(final_command(INTERMEDIATE, FINAL, summary['episodes'], summary['frames']),
                   TASK / 'final.log', progress)
    manifest = read_json(FINAL.with_name(FINAL.name + '.manifest.json'))
    if manifest.get('status') != 'verified':
        raise ValueError('Final Zarr has no verified manifest')
    if (manifest.get('frames') != summary['frames'] or manifest.get('episodes') != summary['episodes']
            or manifest.get('source_manifest_sha256') != hashlib.sha256((INTERMEDIATE / 'manifest.json').read_bytes()).hexdigest()
            or manifest.get('crop_config_sha256') != hashlib.sha256((TASK / 'crop_config.json').read_bytes()).hexdigest()):
        raise ValueError('Final Zarr provenance/counts do not match this task')
    attrs = read_json(FINAL / '.zattrs')
    if not attrs.get('conversion_complete') or not attrs.get('training_ready'):
        raise ValueError('Final Zarr is not marked training ready')
    status.set('final', done=True, detail='沿用原裁剪区域，每帧 4096 点')
    status.set('final_verify', done=True, detail=f'{summary["frames"]} 帧，130 条来源；验证通过')


def training_command(dataset=FINAL, experiment=TRAIN_EXPERIMENT):
    # Reuse the original large model, grouped bag split, and 2 mm Gaussian augmentation.
    return ['bash', str(TRAIN / 'scripts/train_bimanual.sh'), str(dataset), 'full', experiment,
            f'training.num_epochs={TRAIN_EPOCHS}', 'training.checkpoint_every=1',
            'training.early_stopping_patience=0', 'training.resume=false',
            'checkpoint.topk_until_epoch=0', f'checkpoint.periodic_every_after_topk={CHECKPOINT_EVERY}',
            'checkpoint.save_last_ckpt=false', 'checkpoint.save_last_snapshot=false']


def latest_epoch(output=TRAIN_OUTPUT):
    text = tail(output / 'logs.json.txt')
    lines = text.split('\n')[:-1]  # a live writer may not have finished the last JSON line
    for line in reversed(lines):
        try:
            result = json.loads(line)
            if all(key in result for key in ('epoch', 'train_loss', 'val_loss', 'lr')):
                return result
        except (ValueError, TypeError):
            continue
    return None


def validate_training(output=TRAIN_OUTPUT):
    rows = [json.loads(line) for line in (output / 'logs.json.txt').read_text().splitlines() if line.strip()]
    if [row['epoch'] for row in rows] != list(range(1, TRAIN_EPOCHS + 1)):
        raise ValueError('Training did not complete all 300 epochs')
    if any(not math.isfinite(row[key]) for row in rows for key in ('train_loss', 'val_loss', 'lr')):
        raise ValueError('Non-finite training/validation metrics')
    checkpoints = sorted((output / 'checkpoints').glob('*.ckpt'))
    epochs = [int(path.name.split('-')[0].removeprefix('epoch=')) for path in checkpoints]
    if sorted(epochs) != list(range(CHECKPOINT_EVERY, TRAIN_EPOCHS + 1, CHECKPOINT_EVERY)):
        raise ValueError('Expected exactly the 30,60,...,300 checkpoints')
    if any(not zipfile.is_zipfile(path) for path in checkpoints):
        raise ValueError('Checkpoint archive is incomplete')
    return dict(epochs=TRAIN_EPOCHS, checkpoints=[str(p) for p in checkpoints], last_metrics=rows[-1])


def train(status):
    if read_json(FINAL.with_name(FINAL.name + '.manifest.json')).get('status') != 'verified':
        raise ValueError('Training requires a verified final Zarr')
    receipt = TASK / 'training_complete.json'
    if receipt.exists():
        validate_training()
        status.set('training', done=True, detail='300/300 轮；10 个 checkpoint 已保存')
        return
    if TRAIN_OUTPUT.exists():
        raise FileExistsError(f'Training output already exists; refusing to overwrite: {TRAIN_OUTPUT}')
    if shutil.disk_usage(TRAIN).free < 100 * 1024**3:
        raise OSError('Need 100 GiB free for 10 checkpoints and training logs')
    command = training_command()
    atomic_json(TASK / 'training_plan.json', dict(command=command, output=str(TRAIN_OUTPUT),
                dataset=str(FINAL), dataset_manifest_sha256=hashlib.sha256(
                    FINAL.with_name(FINAL.name + '.manifest.json').read_bytes()).hexdigest(),
                epochs=TRAIN_EPOCHS, checkpoint_epochs=list(range(30, 301, 30))))

    def progress():
        row = latest_epoch()
        if row is None:
            status.set('training', 0, '加载数据/模型或正在训练第 1 轮；等待首轮指标')
        else:
            status.set('training', min(99.9, row['epoch'] * 100 / TRAIN_EPOCHS),
                       f'{row["epoch"]}/300 轮完成；train_loss={row["train_loss"]:.6f} '
                       f'val_loss={row["val_loss"]:.6f} lr={row["lr"]:.3g}')

    status.set('training', 0, '最终 Zarr 验证通过，正在启动训练', force=True)
    run_logged(command, TASK / 'training.log', progress)
    atomic_json(receipt, validate_training())
    status.set('training', done=True, detail='300/300 轮；第 30、60…300 轮共 10 个 checkpoint 已保存')


def run():
    TASK.mkdir(parents=True, exist_ok=True)
    with (TASK / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = Status()
        try:
            plan = setup()
            for filename, checksum in plan['contract_files'].items():
                if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != checksum:
                    raise ValueError(f'Conversion contract/schema changed: {filename}')
            if read_json(TASK / 'crop_config.json') != plan['crop']:
                raise ValueError('Crop changed after this task was prepared')
            if not (TASK / 'preflight.json').exists():
                preflight(plan)
            wait_upload(plan, status)
            cleanup(plan, status)
            seed(plan, status)
            summary = convert(plan, status)
            final_convert(summary, status)
            train(status)
            status.finish()
        except BaseException as exc:
            status.finish(f'{type(exc).__name__}: {exc}')
            raise


def show():
    if not (TASK / 'status.json').exists():
        return 'Lemon 自动流程尚未启动。'
    value = read_json(TASK / 'status.json')
    rows = ['Lemon：56 + 74 → 130 条 | stride=2 | 原裁剪区域 | 4096 点/帧',
            f'任务状态：{value["status"]}  最后更新：{time.strftime("%H:%M:%S", time.localtime(value["updated"]))}']
    for index, (key, label) in enumerate(STAGES, 1):
        step = value['steps'].get(key, {})
        percent = step.get('percent')
        bar = '-' * 20 if percent is None else '#' * int(percent / 5) + '-' * (20 - int(percent / 5))
        text = '等待' if not step else '计算中（无可靠百分比）' if percent is None else f'{percent:5.1f}% 完成 / {100-percent:5.1f}% 剩余'
        rows.append(f'{index}. {label:<18} [{bar}] {text}')
        if step.get('detail'):
            rows.append('   ' + step['detail'])
    if value.get('error'):
        rows.append('错误（已停止后续步骤）：' + value['error'])
    rows += [f'中间：{INTERMEDIATE}', f'最终：{FINAL}', f'训练输出：{TRAIN_OUTPUT}', f'任务日志：{TASK}',
             'Ctrl+C 只退出此面板，不停止后台任务。']
    try:
        current = service(UNIT)
        rows.insert(2, f'后台服务：{current.get("ActiveState")}/{current.get("SubState")}')
    except (OSError, subprocess.CalledProcessError):
        rows.insert(2, '后台服务状态查询失败')
    return '\n'.join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'run', 'status', 'watch'])
    args = parser.parse_args()
    if args.mode == 'prepare':
        preflight(setup())
    elif args.mode == 'run':
        run()
    elif args.mode == 'status':
        print(show())
    else:
        try:
            while True:
                print(('\033[2J\033[H' if sys.stdout.isatty() else '') + show(), flush=True)
                time.sleep(2)
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
