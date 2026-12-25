"""Network and PPO settings, plus loading a trained policy for evaluation."""


def train_cfg(name, steps=24, entropy=0.004):
    return {
        "algorithm": {
            "class_name": "PPO", "clip_param": 0.2, "desired_kl": 0.01, "entropy_coef": entropy, "gamma": 0.99,
            "lam": 0.95, "learning_rate": 1e-3, "max_grad_norm": 1.0, "num_learning_epochs": 5,
            "num_mini_batches": 4, "schedule": "adaptive", "use_clipped_value_loss": True, "value_loss_coef": 1.0,
        },
        "actor": {
            "class_name": "MLPModel", "hidden_dims": [512, 256, 128], "activation": "elu", "obs_normalization": True,
            "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.8, "std_type": "scalar"},
        },
        "critic": {"class_name": "MLPModel", "hidden_dims": [512, 256, 128], "activation": "elu",
                   "obs_normalization": True},
        "obs_groups": {"actor": ["policy"], "critic": ["critic"]},
        "num_steps_per_env": steps,
        "save_interval": 500,
        "run_name": name,
        "logger": "tensorboard",
    }


def load_actor(path, env):
    """The trained actor in evaluation mode, from an rsl_rl checkpoint or an exported policy file."""
    import torch
    from rsl_rl.models import MLPModel

    data = torch.load(path, map_location=env.device, weights_only=False)
    cfg = dict(train_cfg("eval")["actor"])
    cfg.pop("class_name")
    actor = MLPModel(env.get_observations(), {"actor": ["policy"]}, "actor", env.num_actions, **cfg).to(env.device)
    actor.load_state_dict(data["actor_state_dict"])
    return actor.eval()
