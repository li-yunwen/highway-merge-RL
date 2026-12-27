"""Save and restore the actor, critic, optimizer, simulator and partial rollout."""

import torch

MILLION = 1_000_000


def save(c, total, pending, folder):
    state = {
        "decisions": total,
        "model": c.model.state_dict(),
        "optimizer": c.model.optimizer.state_dict(),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(),
        "env": {k: v for k, v in vars(c.e).items() if torch.is_tensor(v)},
        "rollout": c.batch[:pending].clone(),
    }
    path = folder / f"state_{total}.pt"
    torch.save(state, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)


def restore(c, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    c.model.load_state_dict(state["model"])
    c.model.optimizer.load_state_dict(state["optimizer"])
    for key, value in state["env"].items():
        # Old checkpoints include unused route and risk prediction tensors.
        if key in ("lanes", "merged", "horizon"):
            continue
        # Older goal policies stored unused single-ramp controller state.
        if "goal_x" in state["env"] and key in (
            "source_y", "stable", "stable_since", "u", "curve", "path", "lane", "prev"
        ):
            continue
        if key == "exit_x":
            key = "traffic_x"
        getattr(c.e, key).copy_(value)
    n = len(state["rollout"])
    c.batch[:n].copy_(state["rollout"])
    c.index.fill_(n)
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["cuda"])
    return state["decisions"], n
