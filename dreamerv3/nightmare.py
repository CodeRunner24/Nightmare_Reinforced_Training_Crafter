"""Imagination-start selection; no observation, model, or reward modification."""
import jax
import jax.numpy as jnp


def select_starts(danger, key, fraction=0.25):
    """Fixed shape mixture within the unchanged world-model minibatch.

    Targeted draws use replacement. If the batch contains no eligible pre-death
    state the entire quota falls back to ordinary starts. Ordinary starts are a
    random subset of the original batch, without replacement.
    """
    danger = danger.reshape(-1).astype(bool)
    size = danger.shape[0]
    quota = int(size * fraction)
    ordinary_key, danger_key = jax.random.split(key)
    indices = jax.random.permutation(ordinary_key, size)
    available = danger.sum()
    if quota:
        logits = jnp.where(danger, 0.0, -1e30)
        targeted = jax.random.categorical(danger_key, logits, shape=(quota,))
        indices = indices.at[:quota].set(jnp.where(available > 0, targeted, indices[:quota]))
    return indices, {
        'nightmare/available': available.astype(jnp.float32),
        'nightmare/targeted_fraction': jnp.where(available > 0, quota / size, 0.0),
        'nightmare/selected_danger_fraction': danger[indices].mean(),
        'nightmare/fallback_fraction': jnp.where(available > 0, 0.0, quota / size),
    }


def align_bootstrap(indices, returns, original_values):
    """Map resampled returns back to replay positions; never reshape unrelated starts.

    Multiple sampled trajectories for one state are averaged. States omitted by
    the sampler bootstrap from the critic at that state. This bookkeeping is
    needed because the upstream replay-value loss expects contiguous replay order.
    """
    size = original_values.size
    sums = jnp.zeros(size, returns.dtype).at[indices].add(returns)
    counts = jnp.zeros(size, jnp.int32).at[indices].add(1)
    values = jnp.where(counts > 0, sums / jnp.maximum(counts, 1), original_values.reshape(-1))
    return values.reshape(original_values.shape), (counts > 0).mean()
