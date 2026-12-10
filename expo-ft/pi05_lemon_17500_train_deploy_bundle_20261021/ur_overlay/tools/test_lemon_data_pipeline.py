"""Run: python3 tools/test_lemon_data_pipeline.py (only temporary test data)."""
import hashlib
import ast
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
import zipfile
from unittest.mock import patch

import lemon_data_pipeline as pipeline


class SafetyChecks(unittest.TestCase):
    def test_training_checkpoints_and_metrics(self):
        # Execute the real training entry's checkpoint branch without allocating a model.
        module = ast.parse((pipeline.TRAIN / '3D-Diffusion-Policy/train.py').read_text())
        branch = next(node for node in ast.walk(module) if isinstance(node, ast.If)
                      and 'cfg.training.checkpoint_every' in ast.unparse(node.test))
        code = compile(ast.fix_missing_locations(ast.Module(body=[branch], type_ignores=[])), '<checkpoint>', 'exec')
        saved = []
        fake = SimpleNamespace(epoch=0, output_dir='/unused', save_checkpoint=lambda **kwargs: saved.append(kwargs['path']))
        cfg = SimpleNamespace(training=SimpleNamespace(checkpoint_every=1), checkpoint=SimpleNamespace(
            save_ckpt=True, save_last_ckpt=False, save_last_snapshot=False, topk_until_epoch=0,
            periodic_every_after_topk=30, topk=SimpleNamespace(format_str='epoch={epoch:04d}-val_loss={val_loss:.6f}.ckpt')))
        for epoch in range(300):
            fake.epoch = epoch
            exec(code, dict(self=fake, cfg=cfg, os=os, step_log={'val_loss': .1}))
        self.assertEqual([int(Path(p).name.split('-')[0].split('=')[1]) for p in saved], list(range(30, 301, 30)))
        command = pipeline.training_command()
        self.assertIn('training.num_epochs=300', command)
        self.assertIn('checkpoint.periodic_every_after_topk=30', command)
        with tempfile.TemporaryDirectory() as root:
            output = Path(root)
            metrics = output / 'logs.json.txt'
            metrics.write_text(json.dumps(dict(epoch=1, train_loss=.1, val_loss=.2, lr=.001)) + '\n{"epoch": 2')
            self.assertEqual(pipeline.latest_epoch(output)['epoch'], 1)
            with self.assertRaises(ValueError):
                pipeline.validate_training(output)
            metrics.write_text(''.join(json.dumps(dict(epoch=i, train_loss=.1, val_loss=.2, lr=.001)) + '\n'
                                       for i in range(1, 301)))
            (output / 'checkpoints').mkdir()
            for filename in saved:
                with zipfile.ZipFile(output / 'checkpoints' / Path(filename).name, 'w') as archive:
                    archive.writestr('data.pkl', 'test checkpoint')
            self.assertEqual(pipeline.validate_training(output)['epochs'], 300)
            (output / 'checkpoints' / Path(saved[-1]).name).write_text('truncated')
            with self.assertRaises(ValueError):
                pipeline.validate_training(output)

    def test_upload_exit_and_progress(self):
        running = dict(ActiveState='active', SubState='running', ExecMainStatus='0')
        self.assertFalse(pipeline.upload_finished(running))
        self.assertTrue(pipeline.upload_finished(dict(running, SubState='exited')))
        self.assertFalse(pipeline.upload_finished(dict(running, SubState='exited', ExecMainStatus='1')))
        with tempfile.TemporaryDirectory() as root:
            log = Path(root) / 'progress'
            log.write_text('\r1,024  12%  100.00MB/s 0:01:00\r2,024  25%  95.00MB/s 0:00:50')
            self.assertEqual(pipeline.rsync_percent(log), 25)

    def test_upload_receipt_and_guarded_delete(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            local, task, upload = root / 'local', root / 'task', root / 'upload'
            directory = local / 'episode60'
            for path in (directory, task, upload):
                path.mkdir(parents=True)
            filenames = ['metadata.yaml', 'collection_state.json', 'rosbag_record.log', 'episode60_0.db3']
            for filename in filenames:
                (directory / filename).write_bytes(b'test')
            lines = []
            for filename in filenames:
                path = directory / filename
                stat = path.stat()
                sec, ns = divmod(stat.st_mtime_ns, 10**9)
                lines.append(f'{path}\t{stat.st_size}\t{sec}.{ns:09d}0\n')
            before = ''.join(lines)
            inventory = pipeline.parse_inventory(before, local, ['episode60'])
            for invalid in (before + lines[0], before.replace('episode60_0.db3', '../elsewhere.db3'), ''.join(lines[:3])):
                with self.assertRaises(ValueError):
                    pipeline.parse_inventory(invalid, local, ['episode60'])
            for name in ('source.before', 'source.after'):
                (upload / name).write_text(before)
            (upload / 'verification.diff').write_text('changed!')
            (upload / 'progress.log').write_text('VERIFIED: all 74 episodes uploaded; checksums match')
            plan = dict(inventory=inventory, upload_inventory_sha256=hashlib.sha256(before.encode()).hexdigest())
            ready = dict(ActiveState='active', SubState='exited', ExecMainStatus='0')
            status = SimpleNamespace(set=lambda *args, **kwargs: None)
            with patch.multiple(pipeline, LOCAL=local, TASK=task, UPLOAD=upload), patch.object(pipeline, 'service', return_value=ready):
                with self.assertRaises(ValueError):
                    pipeline.wait_upload(plan, status)
                self.assertFalse((task / 'archive_verified.json').exists())
                (upload / 'verification.diff').write_text('')
                pipeline.wait_upload(plan, status)
                self.assertTrue((task / 'archive_verified.json').exists())
            files = inventory['episode60']
            hashes = pipeline.hash_files(directory, files)
            target = directory / 'episode60_0.db3'
            with patch.object(pipeline.subprocess, 'run', return_value=SimpleNamespace(returncode=0)):
                with self.assertRaises(RuntimeError):
                    pipeline.delete_verified_db(directory, files, hashes)
            self.assertTrue(target.exists())
            target.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                pipeline.delete_verified_db(directory, files, hashes)
            target.unlink()
            target.symlink_to(directory / 'metadata.yaml')
            with self.assertRaises(ValueError):
                pipeline.delete_verified_db(directory, files, hashes)
            target.unlink()
            target.write_bytes(b'test')
            stat = target.stat()
            files[target.name] = dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
            with patch.object(pipeline.subprocess, 'run', return_value=SimpleNamespace(returncode=1)):
                pipeline.delete_verified_db(directory, files, hashes)
                pipeline.delete_verified_db(directory, files, hashes)  # restart after unlink
            self.assertFalse(target.exists())
            self.assertEqual(sorted(p.name for p in directory.iterdir()), sorted(filenames[:3]))


if __name__ == '__main__':
    unittest.main()
