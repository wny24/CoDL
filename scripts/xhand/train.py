"""Train LeRobot ACT on an in-memory copy of the verified train split."""

import argparse
import csv
import json
import math
import shutil
import time
from pathlib import Path

import torch
from common import DATA, NAME, OUT, RGB, SLUG, STATE, H, W, manifest
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.configuration_act import ACTConfig
from policy import ACTPolicy, load, processors


def cache(single=False):
    root = DATA / "train"
    ds = LeRobotDataset(f"local/{SLUG}-train", root=root)
    rows = json.loads((root / "meta/seeds.json").read_text())
    if rows != [r for r in manifest() if r["split"] == "train"]:
        raise ValueError("Unexpected training seeds")
    if single:
        if rows[0]["seed"] != 0:
            raise ValueError("Expected training seed 0 first")
        rows = rows[:1]
        ds = torch.utils.data.Subset(ds, range(rows[0]["frames"]))
    ends = torch.tensor([r["frames"] for r in rows]).cumsum(0)
    if ends[-1] != len(ds) or any(r["split"] != "train" for r in rows):
        raise ValueError("Inconsistent train split")
    rgb = torch.empty((len(ds), H, W, 3), dtype=torch.uint8)
    q = torch.empty((len(ds), 38))
    actions = torch.empty_like(q)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=64, num_workers=4, shuffle=False
    )
    i = 0
    for b in loader:
        j = i + len(b[STATE])
        rgb[i:j] = (b[RGB].permute(0, 2, 3, 1) * 255).round().byte()
        q[i:j] = b[STATE]
        actions[i:j] = b["action"]
        i = j
    return (
        rgb,
        q.cuda(),
        actions.cuda(),
        torch.repeat_interleave(
            ends - 1, ends.diff(prepend=torch.zeros(1, dtype=torch.long))
        ).cuda(),
    )


def config(lr: float = 1e-4):
    return ACTConfig(
        device="cuda",
        push_to_hub=False,
        input_features={
            RGB: PolicyFeature(FeatureType.VISUAL, (3, H, W)),
            STATE: PolicyFeature(FeatureType.STATE, (38,)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (38,))},
        chunk_size=50,
        n_action_steps=25 if NAME == "Handover" else 50,
        dim_model=256,
        dim_feedforward=1024,
        n_encoder_layers=3,
        n_vae_encoder_layers=2,
        optimizer_lr=lr,
        optimizer_lr_backbone=1e-5,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--lr", type=float, help="Main learning rate for a fresh run")
    parser.add_argument(
        "--single",
        action="store_true",
        help="Only seed zero, one batch of all query boundaries",
    )
    parser.add_argument(
        "--deterministic-act", action="store_true", help="Disable VAE and dropout"
    )
    parser.add_argument(
        "--warm", type=Path, help="Initialize from weights and restart optimizer"
    )
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--chunk", type=int, default=50)
    parser.add_argument("--schedule", type=int, default=10000)
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument(
        "--hold",
        action="store_true",
        help="Supervise the padded suffix with the last valid target",
    )
    parser.add_argument(
        "--tail",
        type=int,
        default=0,
        help="Extra samples per episode within the last chunk",
    )
    parser.add_argument(
        "--noise",
        type=float,
        default=0.0,
        help="Normalized state noise standard deviation",
    )
    parser.add_argument(
        "--compact-path",
        action="store_true",
        help="Exclude laptop episodes with extreme right joint 4 travel",
    )
    parser.add_argument(
        "--terminal-anchor",
        type=int,
        help="Repeat a fixed pre-terminal query instead of cycling through the last chunk",
    )
    args = parser.parse_args()
    if args.terminal_anchor is not None and (
        not args.tail or not 0 < args.terminal_anchor <= args.chunk
    ):
        parser.error("Use a positive terminal offset within the oversampled chunk")
    if args.stride < 1 or args.chunk < 1 or (args.warm and args.resume):
        parser.error("Invalid training configuration")
    if args.single and args.warm:
        prior = args.warm.parent / f"options_{args.warm.name.split('_')[-1]}.json"
        if not prior.exists() or not json.loads(prior.read_text())["single"]:
            parser.error("Single-demo controls require a single-demo parent")
    if args.noise < 0 or args.batch <= 0 or args.schedule < args.steps:
        parser.error("Check noise, batch size and schedule")
    if args.out.resolve() == OUT.resolve() and (OUT / "step_10000").exists():
        parser.error("Use a fresh output directory to preserve the completed run")
    if args.warm:
        source = json.loads((args.warm / "stats.json").read_text())
        target = json.loads((DATA / "train/meta/stats.json").read_text())
        if (
            any(source[k] != target[k] for k in (STATE, "action"))
            or json.loads((args.warm / "setup.json").read_text())["task"] != NAME
        ):
            parser.error("Incompatible source checkpoint")
    if args.lr is not None and (args.resume or not 0 < args.lr < 1):
        parser.error(
            "Specify a positive initial learning rate below one for a fresh run"
        )
    if args.resume and not (args.resume / "resume.pt").is_file():
        parser.error("Resume requires a completed training stage with resume.pt")
    if (
        args.resume
        and (args.resume / "stats.json").read_bytes()
        != (DATA / "train/meta/stats.json").read_bytes()
    ):
        parser.error("Resume checkpoint uses different training statistics")
    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest" if args.fp32 else "high")
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    if (root / f"loss_{args.steps}.csv").exists() or (
        not args.resume and any(root.glob("step_*"))
    ):
        parser.error("Use a new output directory")
    (root / f"options_{args.steps}.json").write_text(
        json.dumps(vars(args), default=str, indent=2)
    )
    print(torch.cuda.get_device_name(), flush=True)
    if args.resume:
        model, pre, _ = load(args.resume)
    else:
        cfg = config(args.lr or 1e-4)
        cfg.chunk_size = args.chunk
        cfg.n_action_steps = (
            args.chunk
            if args.single or args.stride == args.chunk
            else min(cfg.n_action_steps, args.chunk)
        )
        if args.deterministic_act:
            cfg.use_vae = False
            cfg.dropout = 0.0
        model = ACTPolicy(cfg).cuda()
        if args.warm:
            from safetensors.torch import load_file

            weights = load_file(args.warm / "model.safetensors")
            if args.deterministic_act:
                keys = set(model.state_dict())
                weights = {k: v for k, v in weights.items() if k in keys}
            model.load_state_dict(weights, strict=True)
        pre, _ = processors(model, DATA / "train/meta")
    opt = torch.optim.AdamW(
        model.get_optim_params(),
        lr=model.config.optimizer_lr,
        weight_decay=model.config.optimizer_weight_decay,
        fused=True,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.schedule, eta_min=1e-6
    )
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    params = [p for group in opt.param_groups for p in group["params"]]
    if len(params) != len(trainable) or {id(p) for p in params} != trainable:
        raise ValueError("AdamW must cover each trainable parameter exactly once")
    rgb, q, a, end = cache(args.single)
    starts = torch.cat([end.new_zeros(1), torch.unique_consecutive(end)[:-1] + 1])
    candidates = torch.cat(
        [
            torch.arange(i, j + 1, args.stride, device="cuda")
            for i, j in zip(
                starts.tolist(), torch.unique_consecutive(end).tolist(), strict=True
            )
        ]
    )
    if args.tail:
        if args.single or args.tail < 0:
            parser.error("Tail sampling requires multi-demo training")
        last = torch.unique_consecutive(end)
        extra = (
            last[:, None]
            - torch.arange(args.tail, device="cuda") % model.config.chunk_size
        ).maximum(starts[:, None])
        if args.terminal_anchor:
            extra = (
                (last + 1 - args.terminal_anchor)
                .maximum(starts)[:, None]
                .expand(-1, args.tail)
            )
        candidates = torch.cat([candidates, extra.flatten()])
    if args.compact_path:
        if NAME != "LaptopCleanup" or args.single:
            parser.error("Path filtering is for multi-demo LaptopCleanup")
        keep = torch.ones(len(a), device="cuda", dtype=torch.bool)
        for start_i, last_i in zip(
            starts.tolist(), torch.unique_consecutive(end).tolist(), strict=True
        ):
            if a[start_i : last_i + 1, 22].max() > 3.7:
                print("Excluded episode at", start_i, last_i)
                keep[start_i : last_i + 1] = False
        candidates = candidates[keep[candidates]]
        if not len(candidates):
            raise ValueError("No remaining samples")
    if args.single:
        args.batch = len(candidates)
    # Upload only observations used as query starts. Keep every target on device.
    query = torch.unique(candidates, sorted=True)
    rgb = rgb[query.cpu()].cuda()
    rgb_idx = torch.full_like(end, -1)
    rgb_idx[query] = torch.arange(len(query), device="cuda")
    offset = torch.arange(model.config.chunk_size, device="cuda")
    start = 0
    if args.resume:
        state = torch.load(
            args.resume / "resume.pt", map_location="cpu", weights_only=True
        )
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.cuda.set_rng_state(state["rng"])
        start = state["step"]
        del state
    if not start < args.steps <= args.schedule:
        raise ValueError("Expected increasing steps within schedule")
    probes = {
        k: p
        for k, p in model.named_parameters()
        if k.endswith(("backbone.conv1.weight", "action_head.weight"))
    }
    if len(probes) != 2:
        raise ValueError(list(probes))
    audit = []
    model.train()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with (root / f"loss_{args.steps}.csv").open("w") as f:
        log = csv.writer(f)
        log.writerow(["step", "seconds", "loss", "l1", "kl", "lr", "peak_MiB"])
        for step in range(start + 1, args.steps + 1):
            idx = (
                candidates
                if args.single
                else candidates[
                    torch.randint(len(candidates), (args.batch,), device="cuda")
                ]
            )
            future = idx[:, None] + offset
            limit = end[idx, None]
            b = pre(
                {
                    STATE: q[idx],
                    RGB: rgb[rgb_idx[idx]].permute(0, 3, 1, 2).float() / 255,
                    "action": a[future.minimum(limit)],
                    "action_is_pad": (future > limit) & (not args.hold),
                }
            )
            if args.noise:
                b[STATE] = b[STATE] + torch.randn_like(b[STATE]) * args.noise
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not args.fp32):
                loss, metrics = model(b)
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError(step)
            loss.backward()
            check = step in (start + 1, args.steps)
            if check:
                before = {k: p.detach().clone() for k, p in probes.items()}
                lrs = [g["lr"] for g in opt.param_groups]
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 10.0, error_if_nonfinite=True
            )
            opt.step()
            scheduler.step()
            if step % 100 == 0 or check:
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            if check:
                changes = {
                    k: float((p.detach() - before[k]).abs().max())
                    for k, p in probes.items()
                }
                if min(changes.values()) <= 0 or any(p.grad is None for p in params):
                    raise RuntimeError("Missing parameter gradient or update")
                audit.append(
                    {
                        "step": step,
                        "grad_norm": norm.item(),
                        "lrs": lrs,
                        "max_changes": changes,
                        "parameters": sum(p.numel() for p in params),
                        "tensors": len(params),
                    }
                )
                print(audit[-1], flush=True)
            peak = torch.cuda.max_memory_allocated() / 2**20
            log.writerow(
                [
                    step,
                    elapsed,
                    value,
                    metrics["l1_loss"],
                    metrics.get("kld_loss", 0.0),
                    scheduler.get_last_lr()[0],
                    peak,
                ]
            )
            if step % 100 == 0 or step == start + 1:
                f.flush()
                print(step, round(value, 5), round(elapsed, 2), round(peak), flush=True)
            if step in (500, 2500, 5000, 7500, args.steps) or step % 5000 == 0:
                torch.cuda.synchronize()
                path = root / f"step_{step}"
                model.save_pretrained(path)
                for src in (
                    DATA / "train/meta/stats.json",
                    DATA / "train/meta/seeds.json",
                    DATA / "setup.json",
                ):
                    shutil.copy(src, path)
                if step == args.steps:
                    torch.save(
                        {
                            "step": step,
                            "optimizer": opt.state_dict(),
                            "scheduler": scheduler.state_dict(),
                            "rng": torch.cuda.get_rng_state(),
                        },
                        path / "resume.pt",
                    )
                    counters = {int(v["step"].item()) for v in opt.state.values()}
                    if counters != {step} or scheduler.last_epoch != step:
                        raise RuntimeError("Incomplete optimizer updates")
                    summary = {
                        "audit": audit,
                        "updates": step,
                        "task": NAME,
                        "start": start,
                        "step": step,
                        "seconds": elapsed,
                        "batch": args.batch,
                        "peak_MiB": peak,
                        "reserved_MiB": torch.cuda.max_memory_reserved() / 2**20,
                    }
                    (path / "run.json").write_text(json.dumps(summary, indent=2))
                    print(summary)
    del model, opt, scheduler
    model, pre, post = load(path)
    model.reset()
    pred = post(
        model.select_action(
            pre({STATE: q[:1], RGB: rgb[:1].permute(0, 3, 1, 2).float() / 255})
        )
    )
    if pred.shape != (1, 38) or not torch.isfinite(pred).all():
        raise ValueError("Reload inference failed")
    print("Reload OK", pred.shape, pred.min().item(), pred.max().item())


if __name__ == "__main__":
    main()
