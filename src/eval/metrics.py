import numpy as np

def _numeric_array(values, name):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"{name} must be a nonempty 1D array")

    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains non-finite values")

    return values


def _binary_array(values, name, expected_length):
    values = _numeric_array(values, name)
    if values.size != expected_length:
        raise ValueError(f"{name} length mismatch")
    if not np.isin(values, [0, 1]).all():
        raise ValueError(f"{name} must contain only 0 or 1")

    return values.astype(bool)


def _range_metrics(bg, expected_steps):
    completed_steps = bg.size
    missing_steps = expected_steps - completed_steps

    masks = {
        "tbr_70": bg < 70,
        "tbr_54": bg < 54,
        "tir": (bg >= 70) & (bg <= 180),
        "tar_180": bg > 180,
        "tar_250": bg > 250
    }

    results = {}

    for name, mask in masks.items():
        count = int(np.count_nonzero(mask))

        results[f"{name}_count"] = count

        results[f"{name}_pct"] = (
            100.0 * count / completed_steps
        )

        results[f"{name}_lower_pct"] = (
            100.0 * count / expected_steps
        )

        results[f"{name}_upper_pct"] = (
            100.0 * (count + missing_steps)
            / expected_steps
        )

    return results


def compute_episode_metrics(
    *,
    bg,
    rewards,
    applied_insulin,
    sample_time,
    horizon_minutes,
    terminated,
    truncated,
    deferred=None,
    action_changed=None
):
    bg = _numeric_array(bg, "bg")
    rewards = _numeric_array(rewards, "rewards")

    applied_insulin = _numeric_array(
        applied_insulin,
        "applied_insulin"
    )

    n = bg.size

    if rewards.size != n or applied_insulin.size != n:
        raise ValueError("Trajectory length mismatch")

    if np.any(bg <= 0):
        raise ValueError("BG must be positive")

    if np.any(applied_insulin < 0):
        raise ValueError("Applied insulin cannot be negative")

    sample_time = float(sample_time)
    horizon_minutes = float(horizon_minutes)

    if not np.isfinite([
        sample_time,
        horizon_minutes
    ]).all():
        raise ValueError("Non-finite duration")

    if sample_time <= 0 or horizon_minutes <= 0:
        raise ValueError("Durations must be positive")

    ratio = horizon_minutes / sample_time
    expected_steps = int(round(ratio))

    if (
        expected_steps < 1
        or not np.isclose(
            ratio,
            expected_steps,
            rtol=0.0,
            atol=1e-9
        )
    ):
        raise ValueError(
            "Horizon must be divisible by sample time"
        )

    if n > expected_steps:
        raise ValueError("Trajectory exceeds episode horizon")

    if not isinstance(terminated, (bool, np.bool_)):
        raise ValueError("terminated must be boolean")

    if not isinstance(truncated, (bool, np.bool_)):
        raise ValueError("truncated must be boolean")

    terminated = bool(terminated)
    truncated = bool(truncated)

    if terminated and truncated:
        raise ValueError("Conflicting episode end flags")

    if not (terminated or truncated):
        raise ValueError("Episode is not finished")

    if truncated and n != expected_steps:
        raise ValueError("Unexpected early truncation")

    elapsed_minutes = n * sample_time
    missing_minutes = (expected_steps - n) * sample_time

    mean_bg = float(np.mean(bg))
    std_bg = float(np.std(bg, ddof=0))

    results = {
        "completed_steps": int(n),
        "expected_steps": expected_steps,
        "elapsed_minutes": elapsed_minutes,
        "missing_minutes": missing_minutes,
        "completion_pct": 100.0 * n / expected_steps,
        "horizon_reached": bool(n == expected_steps),
        "terminated": terminated,
        "truncated": truncated,

        "mean_bg": mean_bg,
        "std_bg": std_bg,
        "cv_bg_pct": 100.0 * std_bg / mean_bg,
        "min_bg": float(np.min(bg)),
        "max_bg": float(np.max(bg)),
        "final_bg": float(bg[-1]),

        "cumulative_reward": float(np.sum(rewards)),
        "mean_step_reward": float(np.mean(rewards)),

        "total_insulin_u": float(
            np.sum(applied_insulin) * sample_time
        ),

        "mean_insulin_rate": float(
            np.mean(applied_insulin)
        ),

        "max_insulin_rate": float(
            np.max(applied_insulin)
        ),

        "deferral_count": None,
        "deferral_rate_pct": None,
        "deferral_minutes": None,

        "action_changed_count": None,
        "action_changed_rate_pct": None,
        "changed_given_deferral_pct": None
    }

    results.update(
        _range_metrics(bg, expected_steps)
    )

    if deferred is not None:
        deferred = _binary_array(
            deferred,
            "deferred",
            n
        )

        count = int(np.count_nonzero(deferred))

        results["deferral_count"] = count
        results["deferral_rate_pct"] = 100.0 * count / n
        results["deferral_minutes"] = count * sample_time

    if action_changed is not None:
        if deferred is None:
            raise ValueError(
                "Changed-action accounting requires deferral flags"
            )

        changed = _binary_array(
            action_changed,
            "action_changed",
            n
        )

        if np.any(changed & ~deferred):
            raise ValueError(
                "Changed action recorded without deferral"
            )

        changed_count = int(np.count_nonzero(changed))

        results["action_changed_count"] = changed_count

        results["action_changed_rate_pct"] = (
            100.0 * changed_count / n
        )

        if count > 0:
            results["changed_given_deferral_pct"] = (
                100.0 * changed_count / count
            )

    return results