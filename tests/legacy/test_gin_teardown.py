"""PCCL GIN regression. Run with torchrun --standalone --nproc-per-node=2 tests/legacy/test_gin_teardown.py."""

import gc
import os
import tempfile
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist


def main():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo", timeout=timedelta(seconds=180))
    rank = dist.get_rank()
    assert dist.get_world_size() >= 2
    with tempfile.TemporaryDirectory() as root:
        cache = Path(root) / "jit"
        cache.mkdir()
        os.environ["EP_JIT_CACHE_DIR"] = str(cache)
        import deep_ep

        assert deep_ep._C.get_compiled_backend() == "pccl_gin"

        def create(explicit, nvl_bytes):
            return deep_ep.Buffer(dist.group.WORLD, num_nvl_bytes=nvl_bytes, num_rdma_bytes=32 << 20,
                                  low_latency_mode=True, explicitly_destroy=explicit, backend="pccl_gin")

        # Only rank 1 fails the cold barrier build. Every rank must fail in
        # construction, before any device communicator or window is published.
        if rank == 1:
            (cache / "locks").touch()
        try:
            create(False, 32 << 20)
        except RuntimeError as error:
            expected = "locks" if rank == 1 else "GIN barrier setup failed on rank 1"
            assert expected in str(error), str(error)
        else:
            raise AssertionError("Expected a coordinated GIN setup failure")
        if rank == 1:
            (cache / "locks").unlink()
        gc.collect()
        dist.barrier()
        print(f"rank {rank}: coordinated failure passed", flush=True)

        # Retry in the same processes. Block all new cache writes before the
        # first barrier launch. Exercise both explicit destroy and destruction by GC.
        for explicit, nvl_bytes in [(True, 32 << 20), (False, 0)]:
            buf = create(explicit, nvl_bytes)
            assert any((cache / "cache").glob("kernel.legacy_gin_world_barrier.*"))
            saved = Path(root) / "saved"
            cache.rename(saved)
            cache.touch()
            try:
                if explicit:
                    buf.destroy()
                else:
                    buf.barrier()
                del buf
                gc.collect()
                torch.cuda.synchronize()
            finally:
                cache.unlink()
                saved.rename(cache)
            dist.barrier()
            print(f"rank {rank}: teardown passed, explicit={explicit}, nvl_bytes={nvl_bytes}", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
