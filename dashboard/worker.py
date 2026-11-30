"""Run a configured experiment with real game telemetry and explicit lifecycle records."""
import json
import os
from pathlib import Path
import runpy
import signal
import sys
import time
from timeit import default_timer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
import embodied
import elements
import numpy as np
import crafter
from PIL import Image
from tqdm import tqdm
from nightmare_replay import DeathLabeledReplay
from telemetry import TelemetryCrafter
from demo_trace import DemoTrace
import embodied.envs.crafter as crafter_adapter

OUT = Path(os.environ['NIGHTMARE_LIVE_DIR'])
TARGET = int(sys.argv[sys.argv.index('--run.steps') + 1])
started = default_timer()
evaluation_episodes = int(os.environ.get('NIGHTMARE_EVAL_EPISODES', '0'))
demo_episodes = int(os.environ.get('NIGHTMARE_DEMO_EPISODES','0'))
demo_trace=DemoTrace(OUT) if demo_episodes else None
episode_target=evaluation_episodes or demo_episodes
progress = tqdm(total=episode_target or TARGET, desc='Crafter',
                unit='episode' if episode_target else 'step', mininterval=5)
original_init = embodied.Driver.__init__
state = dict(step=0, deaths=0, episodes=0, episode_length=0, reward=0.0,
             last_reward=0.0, positive_reward=0.0, penalty=0.0,
             reward_min=0.0, reward_max=0.0, health_reward=0.0, achievement_reward=0.0)
last_write = 0.0
latest_frame = None
checkpoints = []
original_checkpoint = elements.Checkpoint
evaluation_complete = False
demo_complete = False


class EvaluationComplete(Exception):
    pass


class DemoComplete(Exception):
    pass


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def observe(tran, worker):
    global last_write, latest_frame, evaluation_complete, demo_complete
    if worker == 0:
        latest_frame = np.asarray(tran['image'])
    state['step'] += 1
    if tran['is_first']:
        state['episode_number']=state['episodes']+1
        state['episode_length'] = 0
        state['reward'] = 0.0
        state['positive_reward'] = 0.0
        state['penalty'] = 0.0
    else:
        state['episode_length'] += 1
        state['reward'] += float(tran['reward'])
        parts = [float(tran.get('log/health_reward', tran['reward'])),
                 float(tran.get('log/achievement_reward', 0))]
        state['positive_reward'] += sum(max(0, part) for part in parts)
        state['penalty'] += sum(min(0, part) for part in parts)
    state['last_reward'] = float(tran['reward'])
    state['reward_min'] = min(state['reward_min'], state['last_reward'])
    state['reward_max'] = max(state['reward_max'], state['last_reward'])
    for key in ('health', 'food', 'drink', 'energy', 'health_reward', 'achievement_reward'):
        if f'log/{key}' in tran:
            state[key] = float(tran[f'log/{key}'])
    state['achievements'] = {k.removeprefix('log/achievement_'): int(v)
                             for k, v in tran.items() if k.startswith('log/achievement_') and k.removeprefix('log/achievement_') in crafter.constants.achievements}
    state['inventory']={k.removeprefix('log/inventory_'):int(v) for k,v in tran.items() if k.startswith('log/inventory_')}
    action_id=int(tran.get('log/applied_action',-1))
    state['action']='reset' if action_id<0 else crafter.constants.actions[action_id]
    state['terminal']=bool(tran['is_terminal'])
    state['is_first']=bool(tran['is_first'])
    state['is_last']=bool(tran['is_last'])
    if not episode_target:
        progress.update(1)
    if tran['is_last']:
        state['episodes'] += 1
        if episode_target:
            progress.update(1)
        state['deaths'] += int(tran['is_terminal'])
        record = {**state, 'terminal': bool(tran['is_terminal']),
                  'achievements': {k.removeprefix('log/achievement_'): int(v)
                                   for k, v in tran.items() if k.startswith('log/achievement_') and k.removeprefix('log/achievement_') in crafter.constants.achievements}}
        with (OUT / 'episodes.jsonl').open('a') as f:
            f.write(json.dumps(record) + '\n')
        if evaluation_episodes and state['episodes'] >= evaluation_episodes:
            evaluation_complete = True
        if demo_episodes and state['episodes']>=demo_episodes:
            demo_complete=True
    now = default_timer()
    if worker == 0 and (demo_trace or now - last_write > .25 or tran['is_last']):
        last_write = now
        image = Image.fromarray(np.asarray(tran['image']))
        image.save(OUT / 'live.tmp', format='PNG')
        (OUT / 'live.tmp').replace(OUT / 'live.png')
        write_json(OUT / 'live.json', {**state, 'updated': time.time(), 'elapsed': now - started})
        with (OUT / 'step_metrics.jsonl').open('a') as f:
            f.write(json.dumps({k: state[k] for k in ('step', 'reward', 'last_reward', 'positive_reward', 'penalty', 'health_reward', 'achievement_reward')}) + '\n')
        if demo_trace:
            demo_trace.record(np.asarray(tran['image']),{**state,'updated':time.time(),'elapsed':now-started})
    if evaluation_complete:
        raise EvaluationComplete
    if demo_complete:
        raise DemoComplete
    if demo_trace and state['step']<TARGET:
        demo_trace.wait_next()
    if (OUT / 'stop.request').exists():
        raise KeyboardInterrupt


def driver_init(self, *args, **kwargs):
    original_init(self, *args, **kwargs)
    self.on_step(observe)


class Checkpoint(original_checkpoint):
    def __init__(self, *args, **kwargs):
        if args and args[0] and not episode_target:
            kwargs.setdefault('keep', int(os.environ.get('NIGHTMARE_TRAIN_CHECKPOINTS', '2')))
        super().__init__(*args, **kwargs)
        checkpoints.append(self)

    def save(self, *args, **kwargs):
        if {'step', 'replay'} <= self._saveables.keys():
            self._step = self.step
            self.replay.save_wait = True
        return super().save(*args, **kwargs)


def interrupted(signum, frame):
    raise KeyboardInterrupt


embodied.Driver.__init__ = driver_init
embodied.replay.Replay = DeathLabeledReplay
crafter_adapter.Crafter = TelemetryCrafter
elements.Checkpoint = Checkpoint
signal.signal(signal.SIGTERM, interrupted)
code = 0
try:
    namespace = runpy.run_path(str(ROOT / 'dreamerv3/main.py'), run_name='nightmare_upstream')
    upstream = namespace['main'].__globals__
    original_make_env = upstream['make_env']
    original_make_replay = upstream['make_replay']

    def seeded_env(config, index, **overrides):
        if config.task.startswith('crafter_'):
            overrides.setdefault('seed', (int(config.seed) + int(index)) % (2**32 - 1))
        return original_make_env(config, index, **overrides)

    upstream['make_env'] = seeded_env

    def labeled_replay(config, *args, **kwargs):
        replay = original_make_replay(config, *args, **kwargs)
        replay.include_danger = config.agent.nightmare.enabled
        return replay

    upstream['make_replay'] = labeled_replay
    if evaluation_episodes:
        # Crafter's default length is 10K; this guard permits 30 full episodes.
        # The callback stops exactly at the requested terminal observation.
        pos = sys.argv.index('--run.steps') + 1
        sys.argv[pos] = str(evaluation_episodes * 10001 + 10)
    namespace['main']()
except EvaluationComplete:
    print(f'Completed exactly {evaluation_episodes} evaluation episodes.', flush=True)
except DemoComplete:
    print(f'Completed exactly {demo_episodes} demo episodes (inference only).',flush=True)
except KeyboardInterrupt:
    print('Stop requested. Saving the latest available training checkpoint.', flush=True)
    code = 130
except BaseException:
    code = 1
    raise
finally:
    if latest_frame is not None:
        Image.fromarray(latest_frame).save(OUT / 'live.tmp', format='PNG')
        (OUT / 'live.tmp').replace(OUT / 'live.png')
        write_json(OUT / 'live.json', {**state, 'updated': time.time(), 'elapsed': default_timer() - started})
    for cp in checkpoints:
        if code != 1 and {'agent', 'step', 'replay'} <= cp._saveables.keys():
            step = int(cp.step)
            print(f'FINAL CHECKPOINT: step={step}', flush=True)
            latest = cp.latest()
            if not (latest and latest.name.endswith(f'-{step:012d}') and (latest / 'done').exists()):
                cp.save()
            write_json(OUT / 'final_state.json', dict(final_step=step,
                       checkpoint=str(cp.latest()), replay=cp.replay.stats(), interrupted=bool(code),
                       optimizer_calls_this_process=int(cp.agent.n_updates)))
    write_json(OUT / 'worker_result.json', dict(elapsed_s=default_timer() - started,
               observed_steps=state['step'], returncode=code, episodes=state['episodes'],
               requested_episodes=evaluation_episodes, evaluation_complete=evaluation_complete,
               demo_requested_episodes=demo_episodes,demo_complete=demo_complete))
    progress.close()
    print(f'Worker elapsed: {default_timer() - started:.2f}s', flush=True)
sys.exit(code)
