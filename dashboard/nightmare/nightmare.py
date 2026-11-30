"""Nightmare Training research cockpit, entirely in Python/Reflex."""
import asyncio
import time
import uuid
from urllib.parse import quote
from typing import Any

import crafter
import reflex as rx
from starlette.applications import Starlette
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

from . import service as svc
from . import analysis
from .i18n import translate
from . import ui_helpers


async def media(request):
    try:
        folder = svc.run_path(request.path_params['run'])
        file = (folder / request.path_params['file']).resolve()
        if folder not in file.parents or file.suffix not in ('.mp4', '.png', '.json', '.yaml', '.log', '.jsonl', '.csv') or not file.is_file():
            raise ValueError('Dosya bulunamadı')
        return FileResponse(file)
    except ValueError as exc:
        return JSONResponse({'error': str(exc)}, status_code=404)


async def health(request):
    return JSONResponse({'status': 'ok', 'runs': svc.runs(), 'active_job': svc.active_job(), 'execution_enabled': svc.ALLOW_RUNS,
                         'demo_enabled': svc.ALLOW_DEMOS})


async def document(request):
    key = request.path_params['name']
    if key == 'presentation':
        file = next(svc.ROOT.glob('*.html'), None)
    elif key == 'proposal':
        file = next(svc.ROOT.glob('*Proposal*.pdf'), None)
    elif key == 'manifest':
        file = svc.RUNTIME / 'experiment_manifest.json'
    else:
        file = None
    if file and file.is_file():
        return FileResponse(file)
    return JSONResponse({'error': 'Belge yok'}, status_code=404)


api = Starlette(routes=[Route('/lab/media/{run}/{file:path}', media), Route('/lab/health', health), Route('/lab/documents/{name}', document)])


def duration(seconds):
    if seconds is None:
        return '—'
    return f'{int(seconds)//3600:02d}:{int(seconds)%3600//60:02d}:{int(seconds)%60:02d}'


class State(rx.State):
    language: str = rx.LocalStorage('en', name='nightmare_language')
    keyboard_active: bool = False
    run_options: list[dict[str,str]] = []
    recording_details: str = ''
    tab: str = 'arena'
    run_names: list[str] = []
    selected: str = ''
    _training_run: str = ''
    frame: str = ''
    train_frame: str = ''
    demo_step: int = 0
    demo_reward: str = '0.0'
    demo_status: str = 'Ready'
    vitals: list[dict[str, str]] = []
    achievements: list[str] = []
    action: str = 'noop'
    auto: bool = False
    seed: str = '0'
    batch: str = '14'
    budget: str = str(svc.MAIN_STEPS)
    method: str = 'DreamerV3 baseline'
    debug: bool = False
    step: int = 0
    target: int = 0
    progress: int = 0
    run_status: str = 'Select a run'
    run_kind: str = ''
    elapsed: str = '00:00:00'
    eta: str = 'Awaiting measurement'
    fps: str = '—'
    gpu: str = 'Measuring'
    ram: str = 'Measuring'
    disk: str = 'Measuring'
    terminal: str = ''
    config_text: str = ''
    command: str = ''
    message: str = ''
    scores: list[dict[str, float]] = []
    losses: list[dict[str, float]] = []
    videos: list[str] = []
    video: str = ''
    video_url: str = ''
    export_url: str = ''
    survival: str = 'Bu tarihsel run için ölüm/achievement etiketleri kaydedilmemiş.'
    _token: str = ''
    _watching: bool = False
    allow_runs: bool = svc.ALLOW_RUNS
    allow_demos: bool = svc.ALLOW_DEMOS
    model_options: list[dict[str,str]] = []
    model_source: str = 'crafter_memory_batch14_actual_01'
    model_path: str = ''
    agent_run: str = ''
    agent_frame: str = ''
    agent_step: int = 0
    agent_reward: str = '—'
    agent_status: str = ''
    agent_running: bool = False
    agent_terminal: str = ''
    agent_speed: int = 1
    agent_episode_target: int = 1
    agent_step_limit: int = 1000
    agent_generated: int = 0
    agent_view_step: int = 0
    agent_follow: bool = True
    agent_paused: bool = False
    agent_replaying: bool = False
    agent_trace_options: list[dict[str,str]] = []
    agent_vitals: list[dict[str,str]] = []
    agent_inventory: list[dict[str,str]] = []
    agent_numbers: list[dict[str,str]] = []
    agent_meta: list[dict[str,str]] = []
    agent_achievements: list[str] = []
    _agent_play_time: float = 0.0
    vram_percent: int = 0
    vram_detail: str = 'Measuring'
    vram_peak: str = '—'
    gpu_util: str = '—'
    gpu_history: list[dict[str, Any]] = []
    demo_numbers: list[dict[str, str]] = []
    demo_history: list[dict[str, Any]] = []
    demo_achievement_count: str = '0 / 22'
    demo_breakdown: list[dict[str, str]] = []
    train_numbers: list[dict[str, str]] = []
    train_vitals: list[dict[str, str]] = []
    train_achievements: list[str] = []
    train_metrics: list[dict[str, str]] = []
    training_breakdown: list[dict[str, str]] = []
    reward_history: list[dict[str, Any]] = []
    episode_rows: list[dict[str, str]] = []
    achievement_score: str = '—'
    episode_summary: str = '—'
    targeted_fraction: str = '—'
    selected_fraction: str = '—'
    progress_text: str = 'Veri bekleniyor'
    report_step: str = '—'
    training_checkpoint: str = '—'
    seed_queue: list[dict[str, str]] = []
    seed_pair_progress: int = 0
    seed_pair_text: str = ''
    seed_next_run: str = ''
    seed_next_unlocked: bool = False
    seed_approval_needed: bool = False
    manifest_ready: bool = (svc.RUNTIME / 'experiment_manifest.json').exists()
    comparison_message: str = 'Karşılaştırma için altı eşleşmiş ana koşu ve final değerlendirmeleri gerekli.'
    comparison_ready: bool = False
    document_name: str = 'presentation'

    def _t(self, text):
        return translate(text, self.language)

    @rx.var
    def main_run_selected(self) -> bool:
        return self.budget == str(svc.MAIN_STEPS)

    @rx.var
    def selected_label(self) -> str:
        return next((row['label'] for row in self.run_options if row['id']==self.selected), '')

    @rx.var
    def video_options(self) -> list[dict[str,str]]:
        return [dict(id=name,label=ui_helpers.video_label(name,self.language)) for name in self.videos]

    @rx.var
    def status_label(self) -> str:
        en={'completed':'Completed','running':'Running','failed':'Failed','stopped':'Stopped',
            'interrupted':'Interrupted','historical':'Historical record'}
        tr={'completed':'Tamamlandı','running':'Çalışıyor','failed':'Başarısız','stopped':'Durduruldu',
            'interrupted':'Yarıda kaldı','historical':'Geçmiş kayıt'}
        return (en if self.language=='en' else tr).get(self.run_status,self.run_status)

    @rx.event
    def set_language(self, value: str):
        if value not in ('tr','en'): return
        self.language=value
        self.message=self._t(self.message)
        self.comparison_message=self._t(self.comparison_message)
        if self._token:
            self._demo(svc.game(self._token).snapshot())
        self._refresh()

    @rx.event
    def toggle_language(self, checked: bool):
        self.set_language('en' if checked else 'tr')

    @rx.event
    def focus_keyboard(self):
        self.keyboard_active=True
        self.auto=False

    @rx.event
    def blur_keyboard(self):
        self.keyboard_active=False

    @rx.event
    def keyboard_key(self, key: str, modifiers: dict[str,bool]):
        if self.tab!='arena' or not self.keyboard_active: return
        if any(modifiers.get(k,False) for k in ('alt_key','ctrl_key','meta_key')): return
        if key.lower()=='r':
            self.reset_game()
        elif key.lower()=='escape':
            self.keyboard_active=False
        elif key.lower() in ui_helpers.KEY_ACTIONS:
            self.play(ui_helpers.KEY_ACTIONS[key.lower()])

    @rx.var
    def document_url(self) -> str:
        return 'http://localhost:8050/lab/documents/' + self.document_name

    @rx.event
    def select_document(self, value: str):
        self.document_name = value

    @rx.event
    def prepare_suite(self):
        svc.prepare_suite()
        self.manifest_ready = True
        self.message = self._t('2 pilot + 6 ana eğitim + 6 adet 30-episode değerlendirme taslağı hazırlandı. Hiçbir süreç başlatılmadı.')

    @rx.event
    def compare(self):
        try:
            report = analysis.compare_runs()
            self.comparison_ready = report['status'] == 'complete'
            self.comparison_message = report.get('message', self._t('Tam eşleşmiş karşılaştırma comparison.json dosyasına yazıldı.'))
        except Exception as exc:
            self.comparison_message = str(exc)

    @rx.event
    def set_tab(self, value: str):
        self.keyboard_active=False
        self.auto=False
        self.tab = value
        if value == 'training':
            self._refresh()

    @rx.event
    def set_action(self, value: str):
        self.action = value

    @rx.event
    def set_seed(self, value: str):
        self.seed = value

    @rx.event
    def set_batch(self, value: str):
        self.batch = value

    @rx.event
    def set_budget(self, value: str):
        self.budget = value
        if self.main_run_selected:
            self._refresh_seed_queue()

    @rx.event
    def set_method(self, value: str):
        self.method = value

    @rx.event
    def set_debug(self, value: bool):
        self.debug = value

    def _demo(self, value):
        self.frame = value['frame']
        self.demo_step = value['step']
        self.demo_reward = str(value['reward'])
        self.demo_status = self._t('Episode bitti · Yeni dünya ile sıfırla') if value['done'] else self._t('Canlı Crafter · Manuel / rastgele')
        vital_names={'health':'Sağlık','food':'Yiyecek','drink':'Su','energy':'Enerji'}
        self.vitals = [dict(name=self._t(vital_names[k]), value=str(v)) for k, v in value['inventory'].items() if k in vital_names]
        self.achievements = [k.replace('_', ' ') for k, v in value['achievements'].items() if v > 0]
        self.demo_achievement_count = f'{len(self.achievements)} / 22'
        self.demo_numbers = [dict(name=title, value=f'{value[key]:+.2f}') for title,key in
                             [(self._t('Son adım ödülü'),'last_reward'), (self._t('Toplam pozitif'),'positive'), (self._t('Toplam ceza'),'penalty'),
                              (self._t('En düşük adım'),'minimum'), (self._t('En yüksek adım'),'maximum')]]
        self.demo_breakdown = [dict(name=title, value=f'{value[key]:+.2f}') for title,key in
                               [(self._t('Sağlık değişimi / 10'),'health_reward'), (self._t('Yeni achievement bonusu'),'achievement_reward')]]
        if value['step'] == 0:
            self.demo_history = []
        elif not self.demo_history or self.demo_history[-1]['step'] != value['step']:
            self.demo_history = (self.demo_history + [dict(step=value['step'], reward=value['reward'],
                                  last_reward=value['last_reward'], penalty=value['penalty'])])[-180:]

    @rx.event
    def reset_game(self):
        self.auto = False
        if not self._token:
            self._token = uuid.uuid4().hex
        self._demo(svc.game(self._token, reset=True, seed=int(self.seed)).snapshot())

    @rx.event
    def play(self, action: str):
        if action not in crafter.constants.actions: return
        self._token = self._token or uuid.uuid4().hex
        self.auto = False
        self._demo(svc.game(self._token).act(crafter.constants.actions.index(action)))

    @rx.event
    def chosen_action(self):
        self.play(self.action)

    @rx.event
    def toggle_auto(self):
        self.auto = not self.auto

    @rx.event
    def select_run(self, name: str):
        if self.tab == 'training':
            self._training_run = name
        self._set_selected_run(name)
        self._refresh()

    def _set_selected_run(self, name: str):
        if self.selected == name:
            return
        self.selected = name
        self.video = ''
        self.video_url = ''
        self.recording_details = ''
        self.export_url = ''

    @rx.event
    def select_video(self, name: str):
        if name not in self.videos: return
        self.video = name
        self.video_url = f'http://localhost:8050/lab/media/{quote(self.selected)}/{quote(name)}'
        self.recording_details = ui_helpers.video_details(self.selected,name,self.language)

    def _refresh(self):
        self.run_names = svc.runs()
        self.run_options = ui_helpers.run_options(self.run_names,self.language)
        models = svc.demo_models()
        self.model_options = ui_helpers.run_options([row['id'] for row in models],self.language)
        if self.model_source not in {row['id'] for row in models}:
            self.model_source = models[0]['id'] if models else ''
        self.model_path = next((row['checkpoint'] for row in models if row['id']==self.model_source),'')
        traces=[name for name in self.run_names if (svc.run_path(name)/'trace/index.json').exists()]
        self.agent_trace_options=ui_helpers.run_options(traces,self.language)
        if not self.agent_run and traces:
            self.agent_run=traces[-1]
        self._refresh_agent()
        if self.tab == 'training':
            self._refresh_seed_queue()
            if self._training_run not in self.run_names:
                active = svc.active_job()
                self._training_run = active if active.startswith('ui_train_') else ''
            self._set_selected_run(self._training_run)
        elif not self.selected or self.selected not in self.run_names:
            preferred = 'crafter_memory_batch14_actual_01'
            self._set_selected_run(svc.active_job() or (preferred if preferred in self.run_names
                                                       else (self.run_names[-1] if self.run_names else '')))
        if self.selected:
            data = svc.snapshot(self.selected)
            self.step, self.target, self.progress = int(data['step']), int(data['target']), data['progress']
            self.run_status = data['status']
            self.run_kind = (self._t('Checkpoint değerlendirmesi') if data['job'].get('mode') == 'eval' else
                             self._t('SMOKE · küçük model') if data['job'].get('debug') else
                             'Nightmare Training' if data['job'].get('method') == 'nightmare' else 'DreamerV3 baseline')
            self.elapsed = duration(data['elapsed'])
            self.eta = duration(data['eta']) if self.run_status == 'running' else ('00:00:00' if self.run_status == 'completed' else '—')
            self.fps = f"{data['fps']:.2f} step/s"
            self.scores, self.losses = data['points'], data['loss']
            self.train_frame = data['frame']
            try:
                self.training_checkpoint = svc.checkpoint(self.selected).name
            except (OSError, ValueError):
                self.training_checkpoint = '—'
            self.terminal, self.config_text = data['terminal'], data['config']
            self.command = svc.shlex.join(data['job'].get('command', []))
            self.videos = data['videos']
            if self.videos and not self.video:
                self.select_video(self.videos[-1])
            elif self.video in self.videos:
                self.recording_details = ui_helpers.video_details(self.selected,self.video,self.language)
            episodes = svc.jsonl(svc.run_path(self.selected) / 'episodes.jsonl')
            summary = analysis.episode_summary(episodes)
            self.achievement_score = f"{summary['score']:.2f}" if summary else '—'
            self.episode_summary = str(len(episodes)) if episodes else ('Eski log: ' + str(len(data['points'])) if data['points'] else '—')
            latest, live = data['latest'], data['live']
            def value(key):
                return f'{float(live[key]):+.3f}' if key in live else '—'
            self.train_numbers = [dict(name=title, value=value(key)) for title,key in
                                  [(self._t('Anlık adım ödülü'),'last_reward'), (self._t('Episode toplam ödül'),'reward'),
                                   (self._t('Pozitif ödül toplamı'),'positive_reward'), (self._t('Ceza toplamı'),'penalty'),
                                   (self._t('Min adım ödülü'),'reward_min'), (self._t('Max adım ödülü'),'reward_max')]]
            recorded_returns = [e['reward'] for e in episodes] or [e['score'] for e in data['points']]
            self.train_numbers += [dict(name=title, value=f'{fn(recorded_returns):+.2f}' if recorded_returns else '—')
                                   for title,fn in [(self._t('Min episode return'),min),(self._t('Max episode return'),max)]]
            self.training_breakdown = [dict(name=title, value=value(key)) for title,key in
                                       [(self._t('Sağlık değişimi / 10'),'health_reward'), (self._t('Achievement bonusu'),'achievement_reward')]]
            vital_names={'health':'Sağlık','food':'Yiyecek','drink':'Su','energy':'Enerji'}
            self.train_vitals = [dict(name=self._t(vital_names[key]), value=str(int(live[key]))) for key in vital_names if key in live]
            self.train_achievements = [k.replace('_',' ') for k,v in live.get('achievements',{}).items() if v > 0]
            self.reward_history = data['reward_history']
            self.episode_rows = [dict(episode=str(i+1), reward=f"{e['reward']:+.2f}", length=str(e['episode_length']),
                                      ending=self._t('Ölüm') if e['terminal'] else self._t('Zaman limiti'), step=str(e['step']))
                                 for i,e in list(enumerate(episodes))[-8:]]
            if not episodes:
                self.episode_rows = [dict(episode=str(i+1), reward=f"{e['score']:+.2f}", length=str(e['length']),
                                         ending=self._t('Etiket kaydedilmemiş'),step=str(e['step']))
                                     for i,e in list(enumerate(data['points']))[-8:]]
            self.train_metrics = []
            goals = {'train/ret':self._t('maksimize · normalize imagined return'), 'train/ret_min':self._t('normalize return alt sınırı'),
                     'train/ret_max':self._t('normalize return üst sınırı'), 'train/rew':self._t('modelin tahmin ettiği ödül'),
                     'train/con':self._t('devam olasılığı'), 'train/val':self._t('critic değer tahmini'),
                     'train/ent/action':self._t('keşif entropisi'), 'train/opt/loss':self._t('minimize · ağırlıklı toplam loss')}
            goals.update({'train/opt/grad_norm':self._t('gradyan normu · izleme değeri'),
                          'replay/items':self._t('replay içindeki örneklenebilir başlangıçlar'),
                          'replay/ram_gb':'replay RAM (GiB)',
                          'replay/danger_labels_total':self._t('bu süreçte ölüm öncesi etiketlenen durumlar'),
                          'replay/actual_deaths':self._t('bu süreçte gerçek ölüm sayısı'),
                          'train/nightmare/bootstrap_coverage':self._t('imagination return ile kapsanan replay konum payı'),
                          'train/nightmare/fallback_fraction':self._t('aday yokluğu nedeniyle normal seçimle doldurulan pay')})
            goals.update({f'train/loss/{key}': f'minimize · {key} loss' for key in ('image','dyn','rep','rew','con','policy','value','repval')})
            for key,goal in goals.items():
                if key in latest:
                    if key.startswith('train/loss/'):
                        loss_key = key.rsplit('/',1)[-1]
                        weight = data['parsed_config'].get('agent',{}).get('loss_scales',{}).get('rec' if loss_key=='image' else loss_key)
                        if weight is not None:
                            goal += f' · katsayı {weight:g}'
                    self.train_metrics.append(dict(name=key, value=f'{latest[key]:.5g}', goal=self._t(goal)))
            self.targeted_fraction = f"%{100*latest['train/nightmare/targeted_fraction']:.1f}" if 'train/nightmare/targeted_fraction' in latest else '—'
            self.selected_fraction = f"%{100*latest['train/nightmare/selected_danger_fraction']:.1f}" if 'train/nightmare/selected_danger_fraction' in latest else '—'
            self.report_step = str(latest.get('step', '—'))
            blocks = '━' * (self.progress // 5) + '─' * (20-self.progress//5)
            self.progress_text = f"{self.progress:3d}% [{blocks}] {self.step:,}/{self.target:,} · {self.elapsed} geçen · {self.eta} kalan · {self.fps}"
            if data['job'].get('eval_episodes'):
                count = len(episodes)
                self.progress = min(100, int(100*count/data['job']['eval_episodes']))
                self.progress_text = f"{count} / {data['job']['eval_episodes']} episode · {self.step:,} ortam adımı · {self.elapsed}"
            if episodes:
                deaths = sum(int(e['terminal']) for e in episodes)
                length = sum(e['episode_length'] for e in episodes) / len(episodes)
                names = crafter.constants.achievements
                rates = [100 * sum(e['achievements'].get(k, 0) > 0 for e in episodes) / len(episodes) for k in names]
                score = float(svc.np.expm1(svc.np.log1p(rates).mean()))
                self.survival = f'{len(episodes)} tamamlanan episode · ölüm oranı %{100*deaths/len(episodes):.1f} · ort. uzunluk {length:.0f} · Achievement Score {score:.2f} (bu run, eğitim/eval ayrımı config içinde)'
            else:
                self.survival = self._t('Bu run için ölüm/achievement etiketleri henüz yok. Episode reward, Achievement Score değildir.')
        for field in ('run_kind','eta','episode_summary','progress_text','survival','message','comparison_message'):
            setattr(self,field,self._t(getattr(self,field)))

    @rx.event
    def refresh(self):
        self._refresh()

    def _refresh_seed_queue(self):
        status = svc.seed_progress()
        seed = status['seed']
        stage = status['stages'][seed] if seed is not None else status['stages'][-1]
        total = 2 * svc.MAIN_STEPS
        self.seed_pair_progress = 100 * stage['steps'] // total
        self.seed_pair_text = f"Seed {stage['seed']} · {stage['steps']:,}/{total:,} · {stage['completed']}/2"
        self.seed_approval_needed = seed in (1, 2) and not status['approved']
        self.seed_next_unlocked = bool(self.allow_runs and seed is not None and
                                       status['approved'] and not status['active'])
        method = {'baseline': 'DreamerV3 baseline', 'nightmare': 'Nightmare Training'}.get(status['method'], '')
        self.seed_next_run = f'Seed {seed} · {method} · 100K · Batch 14' if seed is not None else self._t('Tamamlandı')
        if self.main_run_selected and seed is not None:
            self.seed = str(seed)
            self.method = method
            self.batch = '14'
            self.debug = False
        self.seed_queue = []
        for row in status['stages']:
            index = row['seed']
            if row['completed'] == 2:
                label = 'Tamamlandı'
            elif index != seed:
                label = 'Önceki çift ve onay bekleniyor'
            elif not status['approved']:
                label = 'Onay bekliyor'
            else:
                label = 'Sıradaki seed'
            self.seed_queue.append(dict(seed=f'Seed {index}', status=self._t(label),
                                        count=f"{row['completed']} / 2"))

    @rx.event
    def approve_next_seed(self):
        try:
            svc.approve_seed(svc.seed_progress()['seed'])
            self._refresh_seed_queue()
        except (OSError, ValueError) as exc:
            self.message = str(exc)

    @rx.event
    def start_training(self):
        try:
            self._training_run = svc.launch(
                int(self.budget), int(self.batch), int(self.seed), debug=self.debug,
                method='nightmare' if self.method == 'Nightmare Training' else 'baseline')
            self.tab = 'training'
            self.message = f'Başlatıldı: {self._training_run}'
            self._refresh()
        except Exception as exc:
            self.message = str(exc)

    @rx.event
    def start_evaluation(self):
        try:
            self.auto = False
            self.agent_run = svc.launch_demo(self.model_source,int(self.seed),episodes=self.agent_episode_target,
                                             max_steps=self.agent_step_limit,speed=self.agent_speed)
            self.agent_follow=True
            self.agent_paused=False
            self.agent_replaying=False
            self.agent_view_step=0
            self.selected = self.agent_run
            self.video = ''
            self.video_url = ''
            self.message = self._t('Model yükleniyor. İlk JAX derlemesi zaman alabilir; canlı görüntü burada görünecek.')
            self._refresh()
            self.tab = 'agent'
        except Exception as exc:
            self.message = self._t(str(exc))

    @rx.event
    def select_model(self, name: str):
        if name in {row['id'] for row in self.model_options}:
            self.model_source = name
            self._refresh()

    def _refresh_agent(self):
        if not self.agent_run:return
        folder=svc.run_path(self.agent_run)
        job=svc.read_json(folder/'job.json',{})
        result=svc.read_json(folder/'worker_result.json',{})
        self.agent_running=job.get('status')=='running' and not result
        self.agent_terminal=svc.tail(folder/'terminal.log')
        control=svc.read_json(folder/'demo_control.json',{})
        if self.agent_running:self.agent_paused=bool(control.get('paused',False))
        frame=svc.demo_frame(self.agent_run,0 if self.agent_follow else self.agent_view_step)
        self.agent_generated=frame['latest']
        status=('Duraklatıldı' if self.agent_paused else 'Çalışıyor') if self.agent_running else ('Tamamlandı' if result.get('returncode')==0 else 'Durduruldu' if result.get('returncode')==130 else 'Başarısız' if result.get('returncode') else job.get('status',''))
        self.agent_status=self._t('Model hazırlanıyor' if self.agent_running and not frame['latest'] else status)
        data=frame['data'] or svc.read_json(folder/'live.json',{})
        if not data:
            self.agent_frame=''
            self.agent_step=0
            self.agent_numbers=[]; self.agent_meta=[]; self.agent_vitals=[]; self.agent_inventory=[]; self.agent_achievements=[]
            return
        self.agent_step=int(data['step'])
        self.agent_view_step=self.agent_step
        self.agent_frame=(f"http://localhost:8050/lab/media/{quote(self.agent_run)}/{frame['image']}"
                          if frame['image'] else f"http://localhost:8050/lab/media/{quote(self.agent_run)}/live.png?t={data.get('updated',0)}")
        if self.message==self._t('Model yükleniyor. İlk JAX derlemesi zaman alabilir; canlı görüntü burada görünecek.'):
            self.message=''
        names={'health':'Sağlık','food':'Yiyecek','drink':'Su','energy':'Enerji','sapling':'Fidan','wood':'Odun',
               'stone':'Taş','coal':'Kömür','iron':'Demir','diamond':'Elmas','wood_pickaxe':'Tahta kazma',
               'stone_pickaxe':'Taş kazma','iron_pickaxe':'Demir kazma','wood_sword':'Tahta kılıç',
               'stone_sword':'Taş kılıç','iron_sword':'Demir kılıç'}
        inventory=data.get('inventory',{})
        self.agent_vitals=[dict(name=self._t(names[k]),value=str(inventory.get(k,data.get(k,'—')))) for k in ('health','food','drink','energy')]
        self.agent_inventory=[dict(name=self._t(names[k]),value=str(v)) for k,v in inventory.items() if k not in ('health','food','drink','energy')]
        def signed(key):return f"{float(data[key]):+.2f}" if key in data else '—'
        self.agent_reward=signed('reward')
        self.agent_numbers=[dict(name=self._t(title),value=signed(key)) for title,key in
            [('Son adım ödülü','last_reward'),('Toplam pozitif','positive_reward'),('Toplam ceza','penalty'),
             ('Sağlık değişimi / 10','health_reward'),('Yeni achievement bonusu','achievement_reward'),
             ('En düşük adım','reward_min'),('En yüksek adım','reward_max')]]
        self.agent_achievements=[k.replace('_',' ') for k,v in data.get('achievements',{}).items() if v>0 and k in crafter.constants.achievements]
        action_names={'reset':'Yeni dünya','noop':'Bekle','move_left':'Sola git','move_right':'Sağa git','move_up':'Yukarı git','move_down':'Aşağı git','do':'Etkileşim','sleep':'Uyu'}
        action=data.get('action','—')
        self.agent_meta=[dict(name=self._t(title),value=str(value)) for title,value in
            [('Episode',f"{data.get('episode_number',1)} / {job.get('demo_episodes','—')}"),
             ('Tamamlanan episode',data.get('episodes',0)),('Ölümler',data.get('deaths',0)),
             ('Episode uzunluğu',data.get('episode_length',0)),('Son hareket',self._t(action_names.get(action,action.replace('_',' '))))]]

    @rx.event
    def set_agent_speed(self, values: list[float]):
        speed=int(values[0])
        if not 1<=speed<=20:return
        self.agent_speed=speed
        if self.agent_running:svc.demo_control(self.agent_run,speed=speed)

    @rx.event
    def set_agent_episodes(self, values: list[float]):
        if not self.agent_running and 1<=int(values[0])<=10:self.agent_episode_target=int(values[0])

    @rx.event
    def set_agent_limit(self, values: list[float]):
        value=int(values[0])
        if not self.agent_running and 100<=value<=5000 and value%100==0:self.agent_step_limit=value

    def _pause_agent(self):
        self.agent_replaying=False
        if self.agent_running:
            svc.demo_control(self.agent_run,paused=True)
            self.agent_paused=True

    @rx.event
    def seek_agent(self, values: list[float]):
        if not self.agent_generated:return
        self._pause_agent()
        self.agent_follow=False
        self.agent_view_step=max(1,min(self.agent_generated,int(values[0])))
        self._refresh_agent()

    @rx.event
    def previous_agent(self):
        self.seek_agent([max(1,self.agent_view_step-1)])

    @rx.event
    def next_agent(self):
        if self.agent_view_step<self.agent_generated:
            self.seek_agent([self.agent_view_step+1])
        elif self.agent_running:
            svc.demo_control(self.agent_run,advance=True)
            self.agent_paused=True
            self.agent_follow=True

    @rx.event
    def toggle_agent_play(self):
        if self.agent_running:
            self.agent_paused=not self.agent_paused
            svc.demo_control(self.agent_run,paused=self.agent_paused)
            if not self.agent_paused:self.agent_follow=True
        elif self.agent_generated:
            self.agent_follow=False
            self.agent_replaying=not self.agent_replaying
            if self.agent_replaying and self.agent_view_step>=self.agent_generated:self.agent_view_step=1
            self._agent_play_time=time.monotonic()

    @rx.event
    def follow_agent(self):
        self.agent_follow=True
        self.agent_replaying=False
        if self.agent_running:
            self.agent_paused=False
            svc.demo_control(self.agent_run,paused=False)
        self._refresh_agent()

    @rx.event
    def select_agent_trace(self, name: str):
        if not self.agent_running and name in {row['id'] for row in self.agent_trace_options}:
            self.agent_run=name
            self.agent_follow=True
            self.agent_replaying=False
            self._refresh_agent()

    @rx.event
    def stop_demo(self):
        try:
            if self.agent_run and svc.read_json(svc.run_path(self.agent_run)/'job.json',{}).get('mode')=='eval':
                svc.stop(self.agent_run)
                self.message = self._t('Demo durduruluyor.')
        except Exception as exc:
            self.message = self._t(str(exc))

    @rx.event
    def final_evaluation(self):
        try:
            self.selected = svc.launch(100000, int(self.batch), int(self.seed), mode='eval', source=self.selected, eval_episodes=30)
            self._refresh()
            self.tab = 'training'
        except Exception as exc:
            self.message = str(exc)

    @rx.event
    def stop_training(self):
        try:
            svc.stop(self.selected)
            self.message = self._t('Durdurma istendi. Mevcut eğitim durumu checkpoint olarak kaydediliyor.')
        except Exception as exc:
            self.message = str(exc)

    @rx.event
    def export(self):
        try:
            svc.export_plot(self.selected)
            self.export_url = f'http://localhost:8050/lab/media/{quote(self.selected)}/dashboard_summary.png?t={time.time()}'
            self.message = self._t('PNG grafiği run klasörüne kaydedildi.')
        except Exception as exc:
            self.message = str(exc)

    @rx.event(background=True)
    async def watch(self):
        async with self:
            if self._watching:
                return
            self._watching = True
            self._token = self._token or uuid.uuid4().hex
            self._demo(svc.game(self._token).snapshot())
        tick = 0
        try:
            while True:
                if self.router.session.client_token not in app.event_namespace.token_to_sid:
                    break
                async with self:
                    if self.auto:
                        instance = svc.game(self._token)
                        self._demo(instance.act(instance.rng.integers(instance.env.action_space.n)))
                        if instance.done:
                            self.auto = False
                    if tick % 5 == 0:
                        self._refresh()
                    elif self.tab=='agent':
                        self._refresh_agent()
                    if self.tab=='agent' and self.agent_replaying and not self.agent_running:
                        now=time.monotonic()
                        advance=int((now-self._agent_play_time)*self.agent_speed)
                        if advance:
                            self.agent_view_step=min(self.agent_generated,self.agent_view_step+advance)
                            self._agent_play_time=now
                            if self.agent_view_step>=self.agent_generated:self.agent_replaying=False
                            self._refresh_agent()
                if tick % 5 == 0 and (self.tab == 'training' or self.agent_running):
                    values = await asyncio.to_thread(svc.resources)
                    async with self:
                        self.gpu, self.ram, self.disk = self._t(values['gpu']), self._t(values['ram']), self._t(values['disk'])
                        self.vram_percent = values['vram_percent']
                        self.vram_detail = (f"{values['vram_used']:.2f} / {values['vram_total']:.2f} GiB"
                                            if values['gpu_available'] else self._t('GPU ölçümü alınamıyor'))
                        self.vram_peak = f"{values['peak']:.2f} GiB" if values['history'] else '—'
                        self.gpu_util = f"%{values['gpu_util']:.0f}" if values['gpu_available'] else '—'
                        self.gpu_history = values['history']
                tick += 1
                await asyncio.sleep(.2)
        finally:
            async with self:
                self._watching = False


from .views import index

app = rx.App(theme=rx.theme(appearance='light', accent_color='purple', gray_color='slate', radius='large'),
             api_transformer=api, style={'font_family': 'Inter, ui-sans-serif, system-ui, sans-serif'})
app.add_page(index, title='Nightmare Training | Research Studio', on_load=State.watch)
app.add_page(index, route='/training', title='Training Monitor | Nightmare Research Studio',
             on_load=[State.set_tab('training'), State.watch])
