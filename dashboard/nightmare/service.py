"""Local experiment control. Training dependencies stay in the original WSL venv."""
from __future__ import annotations

import base64
import collections
import csv
import io
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import threading
import time
import uuid
import hashlib
from ruamel.yaml import YAML

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
import crafter
import numpy as np
import psutil
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / 'logs'
RUNTIME = ROOT / 'dashboard' / '.runtime'
RUNTIME.mkdir(exist_ok=True)
TRAIN_PY = ROOT / '.venv-wsl/bin/python'
LOCK = threading.RLock()
JOBS: dict[str, subprocess.Popen] = {}
GAMES: dict[str, 'Game'] = {}
ALLOW_RUNS = os.environ.get('NIGHTMARE_ALLOW_RUNS', '0') == '1'
ALLOW_DEMOS = os.environ.get('NIGHTMARE_ALLOW_DEMOS', '1') == '1'
GPU_HISTORY = collections.deque(maxlen=180)
METHODS = ('baseline', 'nightmare')
MAIN_STEPS = 100_000
PILOT_STEPS = 20_000
TRAIN_CHECKPOINTS = 2
GIB = 2**30
# Measured from the completed full-model batch-14 5K run.
FULL_CHECKPOINT_BYTES = 2_043_002_449
REPLAY_BYTES_PER_STEP = math.ceil(84_751_859 / 5000)
RUN_ARTIFACT_ALLOWANCE = 256 * 2**20
DISK_RESERVE = 5 * GIB


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def jsonl(path):
    try:
        lines = Path(path).read_text().splitlines()
    except OSError:
        return []
    result = []
    for line in lines:
        try:
            result.append(json.loads(line))
        except ValueError:
            continue  # The writer may be halfway through its latest line.
    return result


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def run_path(name):
    path = (LOGS / name).resolve()
    if path.parent != LOGS.resolve() or not path.is_dir():
        raise ValueError('Geçersiz run dizini')
    return path


def runs():
    return sorted([p.name for p in LOGS.iterdir() if p.is_dir() and
                   any((p / f).exists() for f in ('config.yaml', 'job.json', 'metrics.jsonl'))])


def image_data(image):
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()


class Game:
    def __init__(self, seed=0):
        self.env = crafter.Env(seed=seed, size=(256, 256))
        self.rng = np.random.default_rng(seed)
        self.frame = self.env.reset()
        self.step = 0
        self.total = 0.0
        self.done = False
        self.info = {}
        self.last_reward = 0.0
        self.positive = self.penalty = self.minimum = self.maximum = 0.0
        self.health_reward = self.achievement_reward = 0.0
        self.last_seen = time.monotonic()

    def act(self, action):
        if not self.done:
            previous_health = self.env._player.health
            self.frame, reward, self.done, self.info = self.env.step(int(action))
            self.last_reward = float(reward)
            self.health_reward = (self.info['inventory']['health'] - previous_health) / 10
            self.achievement_reward = float(reward) - self.health_reward
            self.positive += max(0, self.health_reward) + max(0, self.achievement_reward)
            self.penalty += min(0, self.health_reward) + min(0, self.achievement_reward)
            self.minimum = min(self.minimum, float(reward))
            self.maximum = max(self.maximum, float(reward))
            self.total += float(reward)
            self.step += 1
        self.last_seen = time.monotonic()
        return self.snapshot()

    def snapshot(self):
        inventory = self.info.get('inventory', self.env._player.inventory.copy())
        return dict(frame=image_data(self.frame), step=self.step, reward=round(self.total, 2),
                    done=self.done, inventory=inventory,
                    achievements=self.info.get('achievements', {}),
                    last_reward=self.last_reward, positive=self.positive, penalty=self.penalty,
                    minimum=self.minimum, maximum=self.maximum,
                    health_reward=self.health_reward, achievement_reward=self.achievement_reward)


def game(token, reset=False, seed=0):
    with LOCK:
        for key, instance in list(GAMES.items()):
            if time.monotonic() - instance.last_seen > 3600:
                del GAMES[key]
        if reset or token not in GAMES:
            GAMES[token] = Game(seed)
        return GAMES[token]


def checkpoint(name):
    path = run_path(name)
    latest = path / 'ckpt/latest'
    if not latest.exists():
        raise ValueError('Bu run için checkpoint yok')
    target = (latest.parent / latest.read_text().strip()).resolve()
    if (target.parent != latest.parent.resolve() or not (target / 'done').is_file()
            or not (target / 'agent.pkl').is_file()):
        raise ValueError('Checkpoint bulunamadı')
    return target


def training_storage(steps):
    """Estimate retained disk bytes for one full-model training run."""
    return TRAIN_CHECKPOINTS * FULL_CHECKPOINT_BYTES + steps * REPLAY_BYTES_PER_STEP + RUN_ARTIFACT_ALLOWANCE


def _experiment_jobs():
    jobs = []
    for path in LOGS.glob('ui_train_*/job.json'):
        job = read_json(path, {})
        if (job.get('mode') == 'train' and not job.get('debug') and
                job.get('steps') == MAIN_STEPS and
                job.get('batch') == 14 and job.get('replay') == 20000 and
                job.get('protocol_version') == 2 and job.get('method') in METHODS and
                job.get('seed') in (0, 1, 2)):
            jobs.append((path.parent, job))
    return jobs


def _completed_training(folder, job):
    if job.get('status') != 'completed' or job.get('returncode') != 0:
        return False
    final = read_json(folder / 'final_state.json', {})
    if (final.get('final_step') != job['steps'] or final.get('interrupted') or
            not final.get('optimizer_calls_this_process', 0)):
        return False
    try:
        target = checkpoint(folder.name)
    except (OSError, ValueError):
        return False
    return (target == Path(final.get('checkpoint', '')).resolve() and
            all((target / f).is_file() for f in ('step.pkl', 'replay.pkl')))


def seed_progress():
    jobs = _experiment_jobs()
    completed = {(j['seed'], j['method']) for p, j in jobs if _completed_training(p, j)}
    approved = read_json(RUNTIME / 'seed_approvals.json', {})
    stages = []
    active = active_job()
    for seed in (0, 1, 2):
        steps = {}
        for method in METHODS:
            if (seed, method) in completed:
                steps[method] = MAIN_STEPS
                continue
            run = next((p for p, j in jobs if p.name == active and
                        (j['seed'], j['method']) == (seed, method)), None)
            steps[method] = min(MAIN_STEPS, read_json(run / 'live.json', {}).get('step', 0)) if run else 0
        stages.append(dict(seed=seed, steps=sum(steps.values()), completed=sum(
            (seed, method) in completed for method in METHODS)))
    stage = next((row for row in stages if row['completed'] < len(METHODS)), None)
    return dict(stages=stages, active=active, seed=stage['seed'] if stage else None,
                method=next((m for m in METHODS if (stage['seed'], m) not in completed), '') if stage else '',
                approved=bool(stage and (stage['seed'] == 0 or str(stage['seed']) in approved)))


def approve_seed(seed):
    with LOCK:
        state = seed_progress()
        if seed not in (1, 2) or state['seed'] != seed or state['approved']:
            raise ValueError('Yalnızca önceki çift tamamlandığında sıradaki seed onaylanabilir.')
        path = RUNTIME / 'seed_approvals.json'
        approved = read_json(path, {})
        approved[str(seed)] = time.time()
        atomic_json(path, approved)


def _check_main_training(batch, seed, debug, method):
    state = seed_progress()
    if debug or batch != 14:
        raise ValueError('100K ana deney tam model ve batch 14 kullanır.')
    if (seed, method) != (state['seed'], state['method']):
        raise ValueError('100K koşuları seed sırasıyla, önce baseline sonra Nightmare olarak ilerler.')
    if not state['approved']:
        raise ValueError(f'Seed {seed} için açık onay gerekli.')


def active_job():
    for record in LOGS.glob('ui_*/job.json'):
        data = read_json(record, {})
        if data.get('status') == 'running':
            try:
                proc = psutil.Process(data['pid'])
                if abs(proc.create_time() - data['process_created']) < 1 and proc.status() != psutil.STATUS_ZOMBIE:
                    return record.parent.name
            except (psutil.Error, KeyError):
                pass
    return ''


def build_command(name, steps, batch, seed, mode='train', source='', debug=False, method='baseline'):
    if steps not in (300, 1000, 5000, 20000, 100000) and not (mode=='eval' and 100<=steps<=5000 and steps%100==0):
        raise ValueError('Desteklenmeyen adım bütçesi')
    if batch not in (12, 14) or seed not in (0, 1, 2):
        raise ValueError('Geçersiz batch/seed')
    if mode not in ('train', 'eval'):
        raise ValueError('Geçersiz çalışma modu')
    if method not in ('baseline', 'nightmare'):
        raise ValueError('Geçersiz yöntem')
    out = LOGS / name
    command = [str(TRAIN_PY), '-u', str(ROOT / 'dashboard/worker.py'),
               '--configs', 'crafter']
    if debug:
        command += ['debug']
    command += ['--logdir', str(out), '--batch_size', str(batch), '--seed', str(seed),
                '--run.steps', str(steps), '--run.envs', '1', '--replay.size', '20000',
                '--jax.platform', 'cuda', '--jax.prealloc', 'False',
                '--run.log_every', '1' if debug else '10', '--run.save_every', '600',
                '--env.crafter.logs', 'True', '--agent.nightmare.enabled', str(method == 'nightmare')]
    if mode == 'eval':
        if debug:
            raise ValueError('Checkpoint demosunda model boyutu değiştirilemez')
        saved = YAML(typ='safe').load((run_path(source) / 'config.yaml').read_text())
        if saved['agent']['dyn']['rssm']['deter'] != 8192:
            raise ValueError('Bu checkpoint küçük smoke modeline ait. Canlı demo için tam model 5K run seçin.')
        command += ['--script', 'eval_only', '--run.from_checkpoint', str(checkpoint(source))]
    return command


def launch(steps, batch, seed, mode='train', source='', debug=False, method='baseline', eval_episodes=0):
    if not ALLOW_RUNS:
        raise ValueError('Hazırlık modu: eğitim ve değerlendirme başlatılması kapalı. Hiçbir run çalıştırılmadı.')
    with LOCK:
        if mode == 'train' and steps == MAIN_STEPS:
            _check_main_training(batch, seed, debug, method)
        return _launch(steps, batch, seed, mode, source, debug, method, eval_episodes)


def demo_models():
    """Only local checkpoints with the full Crafter architecture can use this viewer."""
    result = []
    for name in runs():
        try:
            target = checkpoint(name)
            config = YAML(typ='safe').load((run_path(name) / 'config.yaml').read_text())
            if config['agent']['dyn']['rssm']['deter'] != 8192:
                continue
            result.append(dict(id=name, checkpoint=str(target)))
        except (ValueError, OSError, KeyError, TypeError):
            continue
    return result


def launch_demo(source, seed=0, episodes=1, max_steps=1000, speed=1):
    """User-triggered, bounded inference only; never unlocks training/final eval."""
    if not ALLOW_DEMOS:
        raise ValueError('Model demosu kapalı.')
    if not (isinstance(episodes,int) and 1<=episodes<=10 and isinstance(max_steps,int)
            and 100<=max_steps<=5000 and max_steps%100==0 and 1<=speed<=20):
        raise ValueError('Demo ayarları geçersiz.')
    if source not in {row['id'] for row in demo_models()}:
        raise ValueError('Uyumlu bir Crafter checkpoint seçin.')
    if not resources()['gpu_available']:
        raise ValueError('WSL GPU kontrolü başarısız. Model demosu başlatılmadı; GPU bağlantısı düzeltilmeli.')
    return _launch(max_steps, 14, seed, mode='eval', source=source,
                   demo_options=dict(episodes=episodes,speed=speed))


def _launch(steps, batch, seed, mode='train', source='', debug=False, method='baseline', eval_episodes=0, demo_options=None):
    if eval_episodes not in (0, 30):
        raise ValueError('Final değerlendirme protokolü seed başına 30 episode olmalı')
    if mode == 'eval':
        source_job = read_json(run_path(source) / 'job.json', {})
        method = source_job.get('method', 'baseline')
        if eval_episodes:
            seed = source_job.get('seed', seed)
    with LOCK:
        running = active_job()
        if running:
            raise ValueError(f'GPU zaten kullanılıyor: {running}')
        storage = 8 * GIB
        if mode == 'train' and not debug:
            storage = max(storage, training_storage(steps) + FULL_CHECKPOINT_BYTES + DISK_RESERVE)
        if shutil.disk_usage(ROOT).free < storage:
            raise ValueError(f'Bu koşu için en az {storage / GIB:.1f} GiB boş disk gerekli.')
        if psutil.virtual_memory().available < 3 * 2**30:
            raise ValueError('En az 3 GiB kullanılabilir WSL RAM gerekli')
        name = f'ui_{mode}_{time.strftime("%Y%m%d_%H%M%S")}_{uuid.uuid4().hex[:6]}'
        command = build_command(name, steps, batch, seed, mode, source, debug, method)
        out = LOGS / name
        out.mkdir(exist_ok=False)
        if demo_options:
            atomic_json(out/'demo_control.json',dict(speed=demo_options['speed'],paused=False,advance=0))
        env = {**os.environ, 'XLA_CLIENT_MEM_FRACTION': '0.90',
               'XLA_PYTHON_CLIENT_PREALLOCATE': 'false', 'PYTHONUNBUFFERED': '1',
               'NIGHTMARE_LIVE_DIR': str(out), 'NIGHTMARE_EVAL_EPISODES': str(eval_episodes)}
        if mode == 'train':
            env['NIGHTMARE_TRAIN_CHECKPOINTS'] = str(TRAIN_CHECKPOINTS)
        if demo_options:
            env['NIGHTMARE_DEMO_EPISODES']=str(demo_options['episodes'])
        with (out / 'terminal.log').open('w') as log:
            proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        JOBS[name] = proc
        record = dict(name=name, command=command, status='running', pid=proc.pid,
                      process_created=psutil.Process(proc.pid).create_time(),
                      started=time.time(), steps=steps, batch=batch, seed=seed,
                      mode=mode, source=source, debug=debug, replay=20000, method=method,
                      eval_episodes=eval_episodes, protocol_version=2)
        if demo_options:
            record.update(demo_episodes=demo_options['episodes'],demo_speed=demo_options['speed'],trace_version=1)
        atomic_json(out / 'job.json', record)

        def watch():
            with (out / 'resources.csv').open('w', buffering=1) as resource_log:
                writer = csv.DictWriter(resource_log, fieldnames=['elapsed_s', 'available_ram_gib', 'disk_free_gib', 'process_tree_rss_gib', 'vram_used_gib', 'gpu_util_pct'])
                writer.writeheader()
                while proc.poll() is None:
                    available = psutil.virtual_memory().available / 2**30
                    free_disk = shutil.disk_usage(ROOT).free / 2**30
                    try:
                        parent = psutil.Process(proc.pid)
                        rss = sum(p.memory_info().rss for p in [parent, *parent.children(recursive=True)]) / 2**30
                    except psutil.Error:
                        rss = 0
                    hardware = resources()
                    writer.writerow(dict(elapsed_s=round(time.time()-record['started'], 2), available_ram_gib=available,
                                         disk_free_gib=free_disk, process_tree_rss_gib=rss,
                                         vram_used_gib=hardware['vram_used'], gpu_util_pct=hardware['gpu_util']))
                    if available < 2 or free_disk < 5:
                        with LOCK:
                            current = read_json(out / 'job.json', record)
                            if not current.get('stop_requested'):
                                current['stop_reason'] = 'WSL RAM < 2 GiB' if available < 2 else 'Disk < 5 GiB'
                                atomic_json(out / 'job.json', current)
                                stop(name)
                    time.sleep(2)
            code = proc.wait()
            with LOCK:
                current = read_json(out / 'job.json', record)
                current.update(status=('completed' if code == 0 else
                                       'stopped' if current.get('stop_requested') else 'failed'),
                               returncode=code, finished=time.time())
                atomic_json(out / 'job.json', current)
                JOBS.pop(name, None)
        threading.Thread(target=watch, daemon=True).start()
        return name


def demo_control(name, *, speed=None, paused=None, advance=False):
    folder=run_path(name)
    job=read_json(folder/'job.json',{})
    if job.get('mode')!='eval' or not job.get('trace_version'):
        raise ValueError('Bu kayıt adım kontrolünü desteklemiyor.')
    with LOCK:
        control=read_json(folder/'demo_control.json',dict(speed=1,paused=False,advance=0))
        if speed is not None:
            if not 1<=speed<=20: raise ValueError('Demo ayarları geçersiz.')
            control['speed']=speed
        if paused is not None: control['paused']=bool(paused)
        if advance:
            control['paused']=True
            control['advance']=int(control.get('advance',0))+1
        atomic_json(folder/'demo_control.json',control)
        return control


def demo_frame(name, step=0):
    folder=run_path(name)
    latest=int(read_json(folder/'trace/index.json',{}).get('latest',0))
    if not latest:return dict(latest=0,data={},image='')
    selected=max(1,min(latest,int(step or latest)))
    stem=f'{selected:08d}'
    return dict(latest=latest,data=read_json(folder/'trace'/f'{stem}.json',{}),
                image=f'trace/{stem}.png')


def stop(name):
    with LOCK:
        out = run_path(name)
        record = read_json(out / 'job.json', {})
        if record.get('status') != 'running':
            raise ValueError('Bu run çalışmıyor')
        if record.get('stop_requested'):
            return
        proc = psutil.Process(record['pid'])
        if abs(proc.create_time() - record['process_created']) > 1:
            raise ValueError('Süreç kimliği değişmiş')
        record['stop_requested'] = True
        atomic_json(out / 'job.json', record)
        os.killpg(proc.pid, signal.SIGTERM)


def tail(path, count=100):
    try:
        with Path(path).open(errors='replace') as f:
            return ''.join(collections.deque(f, maxlen=count))
    except OSError:
        return 'Terminal çıktısı henüz yok.'


def snapshot(name):
    path = run_path(name)
    rows = jsonl(path / 'metrics.jsonl')
    final = read_json(path / 'final_state.json', {})
    live = read_json(path / 'live.json', {})
    job = read_json(path / 'job.json', {})
    profile = read_json(path / 'profile.json', {})
    result = read_json(path / 'worker_result.json', {})
    step = max([r.get('step', 0) for r in rows] + [final.get('final_step', 0), live.get('step', 0), result.get('observed_steps', 0)])
    points = [dict(step=int(r['step']), score=round(float(r['episode/score']), 3),
                   length=int(r.get('episode/length', 0))) for r in rows if 'episode/score' in r]
    loss = [dict(step=int(r['step']), loss=round(float(r['train/opt/loss']), 4))
            for r in rows if 'train/opt/loss' in r and math.isfinite(r['train/opt/loss'])]
    fps = next((r['fps/policy'] for r in reversed(rows) if 'fps/policy' in r), 0)
    elapsed = (job.get('finished', time.time()) - job['started']) if job else profile.get('elapsed_s', 0)
    target = job.get('steps', profile.get('target_steps', 0))
    state = job.get('status', 'completed' if final else 'historical')
    if state == 'running' and active_job() != name:
        state = ('completed' if result.get('returncode') == 0 else
                 'stopped' if result.get('returncode') == 130 else 'interrupted')
    eta = max(0, target - step) / fps if fps > 0 and state == 'running' else None
    frame = ''
    try:
        frame = 'data:image/png;base64,' + base64.b64encode((path / 'live.png').read_bytes()).decode()
    except OSError:
        pass
    videos = sorted(p.relative_to(path).as_posix() for p in path.glob('scope/epstats-policy_image.mp4/*.mp4'))
    latest = {}
    for row in rows:
        latest.update(row)
    episodes = jsonl(path / 'episodes.jsonl')
    history = jsonl(path / 'step_metrics.jsonl')[-240:]
    config = YAML(typ='safe').load((path / 'config.yaml').read_text()) if (path / 'config.yaml').exists() else {}
    return dict(step=step, target=target, status=state, elapsed=elapsed, eta=eta,
                fps=fps, points=points, loss=loss, frame=frame, videos=videos,
                terminal=tail(path / 'terminal.log'), job=job, live=live,
                latest=latest, episodes=episodes, reward_history=history, parsed_config=config,
                config=(path / 'config.yaml').read_text() if (path / 'config.yaml').exists() else '',
                progress=min(100, int(100 * step / target)) if target else 0)


def resources():
    result = dict(ram=f'{psutil.virtual_memory().available / 2**30:.1f} GiB boş',
                  disk=f'{shutil.disk_usage(ROOT).free / 2**30:.1f} GiB boş', gpu='GPU bilgisi yok',
                  vram_used=0.0, vram_total=0.0, vram_percent=0, gpu_util=0.0, gpu_available=False)
    try:
        value = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu',
                 '--format=csv,noheader,nounits'], text=True, timeout=3).strip().splitlines()[0]
        used, total, util = value.split(',')
        result['gpu'] = f'{float(used)/1024:.1f} / {float(total)/1024:.1f} GiB · %{util.strip()}'
        result.update(gpu_available=True, vram_used=round(float(used)/1024, 3), vram_total=round(float(total)/1024, 3),
                      vram_percent=int(100*float(used)/float(total)), gpu_util=float(util))
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    with LOCK:
        if result['gpu_available']:
            GPU_HISTORY.append(dict(time=time.strftime('%H:%M:%S'), vram=result['vram_used'], util=result['gpu_util']))
        result['history'] = list(GPU_HISTORY)
        result['peak'] = max((p['vram'] for p in GPU_HISTORY), default=0)
    return result


def export_plot(name):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data = snapshot(name)
    with plt.style.context('default'):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for ax, values, key, title in [(axes[0], data['points'], 'score', 'Episode reward (not Achievement Score)'),
                                       (axes[1], data['loss'], 'loss', 'Training loss')]:
            ax.plot([r['step'] for r in values], [r[key] for r in values], color='#6251d7', marker='.', markersize=4)
            ax.set(title=title, xlabel='Environment steps')
            ax.grid(alpha=.15)
        fig.suptitle(name)
        fig.tight_layout()
        out = run_path(name) / 'dashboard_summary.png'
        fig.savefig(out, dpi=160)
        plt.close(fig)
    return out


def prepare_suite():
    """Write a reviewable manifest. Never calls launch, Popen, or a scheduler."""
    protocol = dict(version=2, task='crafter_reward', steps=100000, seeds=[0,1,2],
                    batch_size=14, replay_size=20000, train_ratio=512, imag_length=15,
                    danger_window=5, targeted_fraction=.25, evaluation_episodes=30,
                    primary='training_episode_achievement_score', bootstrap='paired seed percentile',
                    sampling='current minibatch; replacement; fallback when no candidate',
                    status='prepared_not_executed',
                    seed_order='baseline then nightmare, one seed at a time',
                    pilot_required=False,
                    approval_required=[1, 2], checkpoint_interval_seconds=600,
                    retained_checkpoints=TRAIN_CHECKPOINTS,
                    storage_estimate_gib=dict(
                        per_100k=round(training_storage(MAIN_STEPS) / GIB, 2),
                        seed_pair=round(2 * training_storage(MAIN_STEPS) / GIB, 2),
                        main_with_reserve=round((6 * training_storage(MAIN_STEPS) +
                            FULL_CHECKPOINT_BYTES + DISK_RESERVE) / GIB, 2),
                        pilots_and_main_with_reserve=round((6 * training_storage(MAIN_STEPS) +
                            2 * training_storage(PILOT_STEPS) + FULL_CHECKPOINT_BYTES + DISK_RESERVE) / GIB, 2)))
    tasks = []
    for method in ('baseline', 'nightmare'):
        name = f'ui_pilot_{method}_seed0'
        tasks.append(dict(name=name, phase='pilot', mode='train', method=method, seed=0,
                          command=build_command(name, 20000, 14, 0, method=method), status='draft'))
    for seed in protocol['seeds']:
        for method in ('baseline', 'nightmare'):
            logical_name = f'ui_main_{method}_seed{seed}'
            tasks.append(dict(name=logical_name, phase='main', mode='train', method=method, seed=seed,
                              command=build_command(logical_name, 100000, 14, seed, method=method),
                              status='draft', approval_required=seed > 0))
            tasks.append(dict(name=logical_name+'_eval30', mode='eval', method=method, seed=seed,
                              source=logical_name, episodes=30, status='draft',
                              note='Training checkpoint must exist before the eval command can be resolved.'))
    code_hashes = {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
                   ('dreamerv3/agent.py','dreamerv3/nightmare.py','dreamerv3/configs.yaml',
                    'dashboard/worker.py','dashboard/nightmare_replay.py','dashboard/telemetry.py',
                    'dashboard/nightmare/service.py')}
    manifest = dict(protocol=protocol, tasks=tasks, created=time.time(), execution_enabled=False,
                    code_hashes=code_hashes)
    atomic_json(RUNTIME / 'experiment_manifest.json', manifest)
    return manifest
