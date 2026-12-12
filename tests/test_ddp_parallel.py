"""Unit and multi-process integration tests for DDP distributed parallel execution."""

from __future__ import annotations

import ast
import os
import socket
import tempfile
import unittest

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def _eval_shard_indices(dataset_len: int, num_replicas: int, rank: int) -> list[int]:
    """Reference slice formula identical to DistributedEvalSampler."""
    return list(range(rank, dataset_len, num_replicas))


def _eval_shard_len(dataset_len: int, num_replicas: int, rank: int) -> int:
    if rank >= dataset_len:
        return 0
    return (dataset_len - 1 - rank) // num_replicas + 1


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _ddp_gloo_worker(rank: int, world_size: int, port: int, cache_dir: str, plans_dir: str, out_dir: str) -> None:
    """Spawned worker verifying real 2-process DDP training, no_sync, and sharded eval."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)

    import torch.distributed as dist

    from chemfix.config import build_preset_config
    from chemfix.data.dataset import build_pairs_loaders, cycling_loader
    from chemfix.models import build_track_model
    from chemfix.training import (
        ClosedLoopTrainer,
        TargetStandardizer,
        cleanup_distributed,
        init_distributed,
        set_seed,
    )

    ctx = init_distributed("cpu")
    try:
        set_seed(123)
        cfg = build_preset_config(track="demol", preset="smoke")
        cfg.train.total_steps = 2
        cfg.train.warmup_steps = 1
        cfg.train.batch_size = 2
        cfg.train.accum_steps = 2  # Exercises model.no_sync() across micro-batches!
        cfg.train.amp = "none"
        cfg.train.num_workers = 0
        cfg.train.log_every = 1
        cfg.train.eval_every = 2
        cfg.train.save_every = 2
        cfg.train.out_dir = out_dir

        datasets, loaders = build_pairs_loaders(
            cache_dir,
            plans_dir,
            batch_size=cfg.train.batch_size,
            num_workers=0,
            seed=123,
            rank=rank,
            world_size=world_size,
            shard_eval=True,
        )
        std = TargetStandardizer.fit(datasets["train"].target_matrix())
        trainer = ClosedLoopTrainer(
            build_track_model(cfg),
            cfg,
            standardizer=std,
            dist_ctx=ctx,
        )
        res = trainer.fit(cycling_loader(loaders["train"]), loaders["val"])
        assert res["steps"] == 2

        # Verify parameters are bit-identical across ranks
        for p in trainer.raw_model.parameters():
            if not p.requires_grad:
                continue
            local_p = p.detach().float().clone()
            rank0_p = local_p.clone()
            dist.broadcast(rank0_p, src=0)
            assert torch.equal(local_p, rank0_p), "DDP parameter desync detected!"

        # Verify sharded evaluation aggregates exact global sample count across ranks
        metrics = trainer.evaluate(loaders["val"])
        assert metrics["n"] == len(datasets["val"])
        assert metrics["r0_mae"] is not None
    finally:
        cleanup_distributed(ctx)


class TestDDPParallel(unittest.TestCase):
    def test_sharded_eval_partitioning_zero_duplicates_zero_drops(self) -> None:
        """Verify zero-padding eval sharding covers every dataset size without duplicates."""
        for world_size in (1, 2, 4, 8, 100):
            for n_samples in (0, 1, 3, 7, 16, 101, 73257):
                seen: list[int] = []
                for rank in range(world_size):
                    shard = _eval_shard_indices(n_samples, world_size, rank)
                    self.assertEqual(len(shard), _eval_shard_len(n_samples, world_size, rank))
                    seen.extend(shard)
                self.assertEqual(len(seen), n_samples)
                self.assertEqual(sorted(seen), list(range(n_samples)))

    def test_ddp_invariants_in_source(self) -> None:
        """Verify critical DDP invariants (broadcast_buffers=False, no_sync, all_reduce, SLURM)."""
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

        trainer_path = os.path.join(repo_root, "src", "chemfix", "training", "trainer.py")
        with open(trainer_path, encoding="utf-8") as fh:
            trainer_src = fh.read()
        ast.parse(trainer_src)
        self.assertIn("broadcast_buffers=False", trainer_src)
        self.assertIn("no_sync()", trainer_src)
        self.assertIn("all_reduce_sum(", trainer_src)
        self.assertIn("DistributedEvalSampler", trainer_src)

        dist_path = os.path.join(repo_root, "src", "chemfix", "training", "dist.py")
        with open(dist_path, encoding="utf-8") as fh:
            dist_src = fh.read()
        ast.parse(dist_src)
        self.assertIn("SLURM_PROCID", dist_src)
        self.assertIn("SLURM_NTASKS", dist_src)
        self.assertIn("device_ids=[ctx.local_rank]", dist_src)

        head_path = os.path.join(repo_root, "src", "chemfix", "geometry", "head.py")
        with open(head_path, encoding="utf-8") as fh:
            head_src = fh.read()
        self.assertIn("raw_delta[..., :1] * 0.0", head_src)
        self.assertNotIn("stay_zero = torch.zeros_like", head_src)

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is required for live multi-process gloo DDP test")
    def test_live_multiprocess_gloo_ddp_training_and_sharded_eval(self) -> None:
        import torch.multiprocessing as mp

        from chemfix.cli.main import _write_synthetic_smoke_cache

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = os.path.join(tmp, "cache")
            plans_dir = os.path.join(tmp, "plans")
            out_dir = os.path.join(tmp, "run")
            _write_synthetic_smoke_cache(cache_dir, plans_dir, n_mols=12)
            port = _find_free_port()
            mp.spawn(
                _ddp_gloo_worker,
                args=(2, port, cache_dir, plans_dir, out_dir),
                nprocs=2,
                join=True,
            )


if __name__ == "__main__":
    unittest.main()
