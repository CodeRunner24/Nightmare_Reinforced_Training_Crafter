"""Run using the training venv: python -m unittest dashboard.tests.test_nightmare."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
import os
import importlib.util
if importlib.util.find_spec('jax') is None:
    raise unittest.SkipTest('JAX tests use the original training venv, not the UI venv.')
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'dashboard')]
import jax
import jax.numpy as jnp
import numpy as np
from dreamerv3.nightmare import select_starts, align_bootstrap
from nightmare_replay import DeathLabeledReplay
from telemetry import TelemetryCrafter


def transition(first=False, last=False, terminal=False):
    return dict(is_first=np.bool_(first), is_last=np.bool_(last), is_terminal=np.bool_(terminal), reward=np.float32(0))


class NightmareTests(unittest.TestCase):
    def test_logging_keeps_reward_and_policy_inputs_unchanged(self):
        from types import SimpleNamespace
        import crafter
        adapter = object.__new__(TelemetryCrafter)
        adapter._logs = True
        adapter._achievements = crafter.constants.achievements
        adapter._telemetry_health = 9
        inventory = {key: 0 for key in crafter.constants.items}
        inventory.update(health=8, food=9, drink=9, energy=9)
        adapter._env = SimpleNamespace(_player=SimpleNamespace(inventory=inventory))
        obs = adapter._obs(np.zeros((64,64,3),np.uint8), .9,
                           dict(inventory=inventory,reward=.9,achievements={k:0 for k in adapter._achievements}))
        self.assertAlmostEqual(float(obs['log/health_reward']),-.1,places=6)
        self.assertAlmostEqual(float(obs['log/achievement_reward']),1,places=6)
        self.assertAlmostEqual(float(obs['reward']),.9,places=6)
        self.assertEqual(set(k for k in obs if not k.startswith('log/')),
                         {'image','reward','is_first','is_last','is_terminal'})

    def test_new_flags_parse_without_instantiating_an_agent(self):
        import elements
        from ruamel.yaml import YAML
        configs = YAML(typ='safe').load((ROOT/'dreamerv3/configs.yaml').read_text())
        config = elements.Config(configs['defaults']).update(configs['crafter'])
        parsed = elements.Flags(config).parse(['--agent.nightmare.enabled','True','--batch_size','14','--replay.size','20000','--run.steps','100000'])
        self.assertTrue(parsed.agent.nightmare.enabled)
        self.assertEqual(parsed.agent.imag_length,15)
        self.assertEqual(parsed.run.train_ratio,512)

    def test_quota_and_no_danger_fallback(self):
        danger = jnp.array([True, False, False, False] * 4)
        ids, metrics = jax.jit(select_starts)(danger, jax.random.PRNGKey(5))
        self.assertTrue(np.asarray(danger[ids[:4]]).all())
        self.assertEqual(float(metrics['nightmare/targeted_fraction']), .25)
        ids, metrics = select_starts(jnp.zeros(16, bool), jax.random.PRNGKey(0))
        np.testing.assert_array_equal(np.sort(ids), np.arange(16))
        self.assertEqual(float(metrics['nightmare/targeted_fraction']), 0)
        self.assertEqual(float(metrics['nightmare/fallback_fraction']), .25)

    def test_baseline_replay_contract(self):
        replay = DeathLabeledReplay(length=3, capacity=40)
        replay.add(transition(first=True))
        for _ in range(7): replay.add(transition())
        self.assertNotIn('is_danger', replay.sample(2))
        replay.include_danger = True
        self.assertEqual(replay.sample(2)['is_danger'].shape, (2,3))

    def test_bootstrap_alignment_and_gradients(self):
        ids = jnp.array([2, 2, 0, 3])
        result, coverage = align_bootstrap(ids, jnp.array([10., 20., 30., 40.]), jnp.array([[1., 2., 3., 4.]]))
        np.testing.assert_allclose(result, [[30, 2, 15, 40]])
        self.assertEqual(float(coverage), .75)
        grad = jax.grad(lambda x: align_bootstrap(ids, x, jnp.zeros((1,4)))[0].sum())(jnp.ones(4))
        np.testing.assert_allclose(grad, [.5, .5, 1, 1])

    def test_exact_five_before_death_and_chunk_boundary(self):
        replay = DeathLabeledReplay(length=3, capacity=40, chunksize=4)
        replay.add(transition(first=True))
        for _ in range(7): replay.add(transition())
        replay.add(transition(last=True, terminal=True))
        values = np.concatenate([c.data['is_danger'][:c.length] for c in replay.chunks.values() if c.length])
        np.testing.assert_array_equal(values, [0,0,0,1,1,1,1,1,0])
        self.assertEqual(replay.death_labels, 5)

    def test_timeout_and_episode_boundaries(self):
        replay = DeathLabeledReplay(length=3, capacity=40, chunksize=4)
        replay.add(transition(first=True))
        for _ in range(4): replay.add(transition())
        replay.add(transition(last=True))
        replay.add(transition(first=True))
        replay.add(transition(last=True, terminal=True))
        values = np.concatenate([c.data['is_danger'][:c.length] for c in replay.chunks.values() if c.length])
        np.testing.assert_array_equal(values, [0,0,0,0,0,0,1,0])

    def test_labels_survive_save_and_eviction(self):
        with tempfile.TemporaryDirectory() as directory:
            replay = DeathLabeledReplay(length=3, capacity=12, chunksize=4, directory=directory, save_wait=True)
            replay.add(transition(first=True))
            for _ in range(5): replay.add(transition())
            replay.save()  # Save some chunks BEFORE the future death is known.
            replay.add(transition(last=True, terminal=True))
            replay.save()
            other = DeathLabeledReplay(length=3, capacity=12, chunksize=4, directory=directory, save_wait=True)
            other.load()
            count = sum(int(c.data['is_danger'][:c.length].sum()) for c in other.chunks.values() if c.length)
            self.assertEqual(count, 5)
            for i in range(70):
                replay.add(transition(first=(i%10==0), last=(i%10==9), terminal=(i%10==9)))
            self.assertLessEqual(len(replay), 12)
            replay.workers.shutdown(); other.workers.shutdown()


if __name__ == '__main__': unittest.main(verbosity=2)
