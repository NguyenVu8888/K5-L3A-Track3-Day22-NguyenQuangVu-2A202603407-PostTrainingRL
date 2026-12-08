"""Build default GRPO and DAPO trainer configuration."""

import copy

_SHARED_FIELDS = {
    "beta": 0.0,
    "chat_template_kwargs": {"enable_thinking": False},
    "gradient_accumulation_steps": 4,
    "gradient_checkpointing": True,
    "importance_sampling_level": "token",
    "learning_rate": 2e-05,
    "logging_steps": 1,
    "max_completion_length": 128,
    "max_steps": 60,
    "num_generations": 8,
    "num_iterations": 2,
    "optim": "adamw_torch",
    "per_device_train_batch_size": 8,
    "remove_unused_columns": False,
    "report_to": "none",
    "scale_rewards": "group",
    "temperature": 0.8,
    "top_k": 0,
    "top_p": 1.0,
    "use_vllm": False,
}

_PROFILE_OVERRIDES = {
    "grpo": {
        "loss_type": "grpo",
        "epsilon": 0.2,
        "epsilon_high": 0.2,
        "mask_truncated_completions": False,
    },
    "dapo": {
        "loss_type": "dapo",
        "epsilon": 0.2,
        "epsilon_high": 0.28,
        "mask_truncated_completions": True,
    },
}


def build_profile(name: str, out_dir: str, seed: int = 22) -> dict:
    """Trả dict mới chứa đúng kwargs GRPOConfig, xem slide 80–81."""
    if name not in _PROFILE_OVERRIDES:
        raise ValueError("name phải là 'grpo' hoặc 'dapo'.")
    if not isinstance(out_dir, str) or not out_dir.strip():
        raise ValueError("out_dir phải là str khác rỗng.")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed phải là int không âm.")

    config = copy.deepcopy(_SHARED_FIELDS)
    config.update(
        output_dir=out_dir,
        seed=seed,
        fp16=False,
        bf16=False,
    )
    config.update(_PROFILE_OVERRIDES[name])
    return config


def reward_setup(name: str) -> tuple[list[str], list[float]]:
    """Trả hai list mới gồm tên callback và trọng số, xem slide 64 và 79–81."""
    if name == "grpo":
        names = ["correctness_reward", "format_reward"]
    elif name == "dapo":
        names = ["correctness_reward", "format_reward", "overlong_penalty"]
    else:
        raise ValueError("name phải là 'grpo' hoặc 'dapo'.")
    return names, [1.0] * len(names)