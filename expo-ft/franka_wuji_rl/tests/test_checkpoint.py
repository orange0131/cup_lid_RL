import json

import pytest
import tensorstore as ts

from franka_wuji_rl.train import checkpoint_metadata, parser


def make_metadata(root, global_width):
    directory = root / "params"
    directory.mkdir()
    kv = ts.KvStore.open({"driver": "ocdbt", "base": {"driver": "file", "path": str(directory) + "/"}}).result()
    shapes = {("action_in_proj", "kernel"): ([54, 128], [54, global_width]),
              ("action_in_proj", "bias"): ([128], [global_width]),
              ("action_out_proj", "kernel"): ([128, 54], [global_width, 54]),
              ("action_out_proj", "bias"): ([54], [54])}
    tree = {}
    for (layer, parameter), (write_shape, shape) in shapes.items():
        parts = ("params", layer, parameter, "value")
        tree[str(parts)] = {"value_metadata": {"write_shape": write_shape}}
        kv.write(".".join(parts) + "/.zarray", json.dumps({"shape": shape}).encode()).result()
    (directory / "_METADATA").write_text(json.dumps({"tree_metadata": tree}))


def test_checkpoint_uses_global_shape_not_write_shard(tmp_path):
    make_metadata(tmp_path, 1024)
    result = checkpoint_metadata(tmp_path)
    assert result["projection_shapes"]["action_in_proj.kernel"] == [54, 1024]
    assert result["lora_leaves"] == 0


def test_checkpoint_rejects_incompatible_global_shape(tmp_path):
    make_metadata(tmp_path, 512)
    with pytest.raises(ValueError, match="54D Pi05"):
        checkpoint_metadata(tmp_path)


def test_default_checkpoint():
    assert parser().parse_args([]).checkpoint == "/home/user/Downloads/29999"
