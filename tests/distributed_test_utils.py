from deep_ep.utils.envs import init_dist as _init_dist
from distributed_launcher import spawn_with_store, worker_store


def init_dist(local_rank: int, num_local_ranks: int, seed: int = 0):
    return _init_dist(local_rank, num_local_ranks, seed=seed, store=worker_store())
