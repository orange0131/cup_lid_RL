"""Four CPU processes, no devices or robot sessions."""

from pathlib import Path
import tempfile
import torch
from torch import distributed as dist
from dual.learner import Learner


def run(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=4, init_method=rendezvous)
    try:
        torch.manual_seed(rank)
        m = Learner(torch.device("cpu"))
        data = torch.rand(100, 182)
        m.step(data)
        for network in m.models:
            params = torch.nn.utils.parameters_to_vector(network.parameters()).detach()
            reference = params.clone()
            dist.broadcast(reference, 0)
            torch.testing.assert_close(reference, params)
        if rank == 0:
            print("4 CPU ranks agree after 20 critic updates and one actor update")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as path:
        torch.multiprocessing.spawn(run, args=((Path(path) / "store").as_uri(),), nprocs=4)
