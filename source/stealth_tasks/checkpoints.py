"""Continue a version 1 policy with the extra version 2 inputs."""
import torch


def widen(ckpt, n_obs):
    """Add inputs with zero weights to the first layer of the actor and the critic: the policy then acts exactly as before.
    The optimizer's running averages are padded the same way. Checkpoints that already have n_obs inputs are not changed."""
    def pad(w):
        return torch.cat([w, w.new_zeros(w.shape[0], n_obs - w.shape[1])], 1)

    old = ckpt["actor_state_dict"]["mlp.0.weight"].shape
    if old[1] == n_obs:
        return ckpt
    for net in ("actor_state_dict", "critic_state_dict"):
        ckpt[net]["mlp.0.weight"] = pad(ckpt[net]["mlp.0.weight"])
    for st in ckpt["optimizer_state_dict"]["state"].values():
        for k in ("exp_avg", "exp_avg_sq"):
            if st[k].shape == old:
                st[k] = pad(st[k])
    return ckpt
