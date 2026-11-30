"""Human labels derived from metadata; identifiers are never changed or persisted."""
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from functools import lru_cache
from . import service as s

KEY_ACTIONS = {
    'arrowup':'move_up','w':'move_up','arrowdown':'move_down','s':'move_down',
    'arrowleft':'move_left','a':'move_left','arrowright':'move_right','d':'move_right',
    ' ':'do','e':'do','q':'sleep','.':'noop',
    '1':'place_stone','2':'place_table','3':'place_furnace','4':'place_plant',
    '5':'make_wood_pickaxe','6':'make_stone_pickaxe','7':'make_iron_pickaxe',
    '8':'make_wood_sword','9':'make_stone_sword','0':'make_iron_sword',
}


def short_steps(value):
    value=int(value or 0)
    return f'{value//1000}K' if value >= 1000 and value%1000==0 else f'{value:,}'


@lru_cache(maxsize=256)
def _run_label(name, language, revision):
    folder=s.run_path(name)
    job=s.read_json(folder/'job.json',{})
    profile=s.read_json(folder/'profile.json',{})
    config=s.YAML(typ='safe').load((folder/'config.yaml').read_text()) if (folder/'config.yaml').exists() else {}
    batch=job.get('batch',config.get('batch_size','?'))
    seed=job.get('seed',config.get('seed','?'))
    steps=job.get('steps',profile.get('target_steps',config.get('run',{}).get('steps',0)))
    small=job.get('debug',False) or config.get('agent',{}).get('dyn',{}).get('rssm',{}).get('deter',8192)<512
    if job.get('mode')=='eval':
        title=('Agent demo' if language=='en' else 'Ajan demosu') if job.get('demo_episodes') else ('Checkpoint evaluation' if language=='en' else 'Checkpoint değerlendirmesi')
    elif small:
        title='Small-model interface test' if language=='en' else 'Küçük model arayüz testi'
    elif 'profile' in name or 'memory_batch' in name:
        title='Full-model hardware test' if language=='en' else 'Tam model donanım testi'
    elif name=='crafter_memory_5k_01':
        title='Interrupted baseline memory test' if language=='en' else 'Yarıda kalan baseline bellek testi'
    else:
        title=('Nightmare training' if job.get('method')=='nightmare' else 'DreamerV3 baseline')
    if job.get('started'):
        trial=datetime.fromtimestamp(job['started'],ZoneInfo('Europe/Istanbul')).strftime('%d/%m %H:%M:%S')
    else:
        trial=('Repeat ' if 'repeat' in name else 'Trial ') + name.rsplit('_',1)[-1].lstrip('0')
        if language=='tr': trial=trial.replace('Repeat ','Tekrar ').replace('Trial ','Deneme ')
    mode=(' · '+str(job['eval_episodes'])+(' episodes' if language=='en' else ' bölüm')) if job.get('eval_episodes') else ' · '+short_steps(steps)+(' steps' if language=='en' else ' adım')
    return f'{title}{mode} · Batch {batch} · Seed {seed} · {trial}'


def run_label(name,language='en'):
    folder=s.run_path(name)
    revision=tuple((folder/file).stat().st_mtime_ns if (folder/file).exists() else 0
                   for file in ('config.yaml','job.json','profile.json'))
    return _run_label(name,language,revision)


def run_options(names,language):
    rows=[dict(id=name,label=run_label(name,language)) for name in names]
    counts={label:sum(row['label']==label for row in rows) for label in {r['label'] for r in rows}}
    seen={}
    for row in rows:
        original=row['label']; seen[original]=seen.get(original,0)+1
        if counts[original]>1:
            row['label']+=f" · {'Record' if language=='en' else 'Kayıt'} {seen[original]}"
    return rows


def video_label(name,language):
    try: step=int(Path(name).stem.split('-')[0])
    except ValueError: return 'Gameplay clip' if language=='en' else 'Oyun kaydı'
    return f'Gameplay clip · logged step {step:,}' if language=='en' else f'Oyun kaydı · log adımı {step:,}'


def video_details(run,video,language):
    if not video: return ''
    file=s.run_path(run)/video
    date=datetime.fromtimestamp(file.stat().st_mtime,ZoneInfo('Europe/Istanbul')).strftime('%d/%m/%Y %H:%M')
    return (f'{video_label(video,language)} · File timestamp: {date}' if language=='en' else
            f'{video_label(video,language)} · Dosya zamanı: {date}')
