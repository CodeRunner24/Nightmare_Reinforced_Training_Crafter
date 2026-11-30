"""Logging-only Crafter fields. No reward shaping or extra policy observations."""
import numpy as np
import elements
import crafter
from embodied.envs.crafter import Crafter


class TelemetryCrafter(Crafter):
    @property
    def obs_space(self):
        spaces = super().obs_space
        if self._logs:
            spaces.update({f'log/{k}': elements.Space(np.float32) for k in
                           ('health', 'food', 'drink', 'energy', 'health_reward', 'achievement_reward')})
            spaces.update({f'log/inventory_{k}':elements.Space(np.int32) for k in crafter.constants.items})
            spaces['log/applied_action']=elements.Space(np.int32)
        return spaces

    def step(self, action):
        self._telemetry_action=-1 if action['reset'] or self._done else int(action['action'])
        return super().step(action)

    def _obs(self, image, reward, info, is_first=False, is_last=False, is_terminal=False):
        obs = super()._obs(image, reward, info, is_first, is_last, is_terminal)
        inventory = info.get('inventory', self._env._player.inventory)
        health = float(inventory['health'])
        delta = 0.0 if is_first else (health - getattr(self, '_telemetry_health', health)) / 10
        self._telemetry_health = health
        if self._logs:
            obs.update({f'log/inventory_{k}':np.int32(inventory[k]) for k in crafter.constants.items})
            obs['log/applied_action']=np.int32(getattr(self,'_telemetry_action',-1))
            obs.update({f'log/{k}': np.float32(inventory[k]) for k in ('health', 'food', 'drink', 'energy')})
            obs['log/health_reward'] = np.float32(delta)
            obs['log/achievement_reward'] = np.float32(0 if is_first else reward - delta)
        return obs
