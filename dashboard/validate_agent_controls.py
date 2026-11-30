"""Opt-in real GPU verification of pause, pacing, seek, HUD and episode targets."""
import json
import sys
from pathlib import Path
from timeit import default_timer
from playwright.sync_api import sync_playwright, expect

if '--run-demo' not in sys.argv:
    raise SystemExit('Use --run-demo only with authorization for bounded inference.')
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'dashboard/.runtime'
SOURCE=ROOT/'logs/crafter_memory_batch14_actual_01'
before={str(p): (p.stat().st_size,p.stat().st_mtime_ns) for p in (SOURCE/'ckpt').rglob('*') if p.is_file()}
started=default_timer()
errors=[]
with sync_playwright() as p:
    browser=p.chromium.launch(args=['--no-sandbox'])
    page=browser.new_page(viewport={'width':1680,'height':1100})
    page.on('pageerror',lambda error:errors.append(str(error)))
    page.goto('http://localhost:3050',wait_until='networkidle')
    page.get_by_text('Live Crafter · Manual / random',exact=True).wait_for(timeout=30000)
    assert page.locator('#model-viewer').count()==0
    page.get_by_role('button',name='Live Agent',exact=True).click()
    panel=page.locator('#model-viewer')
    panel.get_by_text('SAVED MODEL / CHECKPOINT',exact=True).wait_for()
    speed=page.locator('#agent-speed').get_by_role('slider')
    episodes=page.locator('#agent-episodes').get_by_role('slider')
    timeline=page.locator('#agent-timeline').get_by_role('slider')
    speed.focus();speed.press('End')
    episodes.focus();episodes.press('Home');episodes.press('ArrowRight')
    expect(speed).to_have_attribute('aria-valuenow','20')
    expect(episodes).to_have_attribute('aria-valuenow','2')
    assert page.request.get('http://localhost:8050/lab/health').json()['active_job']==''
    page.get_by_role('button',name='Watch selected agent',exact=True).click()

    def wait_for(predicate,seconds=15):
        until=default_timer()+seconds
        while default_timer()<until:
            value=predicate()
            if value:return value
            page.wait_for_timeout(100)
        raise AssertionError('Timed out waiting for demo state')

    run=wait_for(lambda:page.request.get('http://localhost:8050/lab/health').json()['active_job'])
    folder=ROOT/'logs'/run
    def read(name):
        file=folder/name
        return json.loads(file.read_text()) if file.exists() else {}
    def latest():return int(read('trace/index.json').get('latest',0))
    def viewed():return int(timeline.get_attribute('aria-valuenow'))
    job=read('job.json')
    assert job['mode']=='eval' and job['demo_episodes']==2 and job['demo_speed']==20
    print('Real inference:',run,'| waiting for model initialization',flush=True)
    wait_for(lambda:latest()>=3,240)
    page.get_by_role('button',name='Pause',exact=True).click()
    wait_for(lambda:read('demo_control.json').get('paused'))
    page.wait_for_timeout(700)
    stable=latest()
    wait_for(lambda:viewed()==stable)
    page.wait_for_timeout(600)
    assert latest()==stable
    page.get_by_role('button',name='Step once',exact=True).click()
    wait_for(lambda:latest()==stable+1)
    page.wait_for_timeout(600)
    assert latest()==stable+1
    print('Pause and single-step verified at step',stable+1,flush=True)
    speed.focus();speed.press('Home')
    wait_for(lambda:read('demo_control.json').get('speed')==1)
    page.get_by_role('button',name='Return to live / end',exact=True).click()
    wait_for(lambda:latest()>=stable+5,10)
    slow_times=[read(f'trace/{step:08d}.json')['updated'] for step in range(stable+3,stable+6)]
    intervals=[b-a for a,b in zip(slow_times,slow_times[1:])]
    assert all(dt>=.85 for dt in intervals),intervals
    print('1 movement/sec intervals:',intervals,flush=True)
    timeline.focus();timeline.press('Home')
    wait_for(lambda:viewed()==1 and read('demo_control.json').get('paused'))
    expect(page.locator('#agent-game-image')).to_have_attribute('src',f'http://localhost:8050/lab/media/{run}/trace/00000001.png')
    page.get_by_text('Wood',exact=True).wait_for()
    page.get_by_text('Health',exact=True).wait_for()
    page.locator('#agent-game-panel').scroll_into_view_if_needed()
    page.screenshot(path=str(OUT/'agent_seek_step1.png'))
    page.wait_for_timeout(600)
    paused_at=latest()
    page.get_by_role('button',name='Step once',exact=True).click()
    wait_for(lambda:viewed()==2)
    assert latest()==paused_at
    speed.focus();speed.press('End')
    page.get_by_role('button',name='Return to live / end',exact=True).click()
    wait_for(lambda:read('worker_result.json'),120)
    result=read('worker_result.json')
    assert result['returncode']==0 and result['demo_complete'] is True
    assert result['episodes']==result['demo_requested_episodes']==2
    assert result['observed_steps']<=1000
    wait_for(lambda:page.request.get('http://localhost:8050/lab/health').json()['active_job']=='',30)
    page.wait_for_timeout(1000)
    end=latest()
    timeline.focus();timeline.press('Home')
    wait_for(lambda:viewed()==1)
    speed.focus();speed.press('Home')
    page.get_by_role('button',name='Play',exact=True).click()
    wait_for(lambda:viewed()>=2,5)
    page.get_by_role('button',name='Pause',exact=True).click()
    assert latest()==end
    image=page.locator('#agent-game-image').bounding_box()
    center=page.locator('#agent-game-center').bounding_box()
    assert abs(image['x']+image['width']/2-center['x']-center['width']/2)<3
    page.screenshot(path=str(OUT/'agent_controls_complete.png'),full_page=True)
    mobile=browser.new_page(viewport={'width':390,'height':844})
    mobile.goto('http://localhost:3050',wait_until='networkidle')
    mobile.get_by_role('button',name='Live Agent',exact=True).filter(visible=True).click()
    mobile.locator('#agent-game-image').wait_for(timeout=30000)
    mobile.get_by_role('switch',name='Türkçe / English').filter(visible=True).click()
    mobile.get_by_text('ENVANTER',exact=True).wait_for()
    assert mobile.evaluate('document.documentElement.scrollWidth<=innerWidth')
    mobile.screenshot(path=str(OUT/'agent_controls_mobile_tr.png'),full_page=True)
    after={str(p): (p.stat().st_size,p.stat().st_mtime_ns) for p in (SOURCE/'ckpt').rglob('*') if p.is_file()}
    assert before==after
    health=page.request.get('http://localhost:8050/lab/health').json()
    assert health['execution_enabled'] is False and health['active_job']==''
    assert not errors,errors
    evidence=dict(run=run,result=result,pause=True,single_step=True,slow_intervals=intervals,
                  seek_with_matching_frame=True,recorded_playback=True,centered=True,
                  mobile_no_overflow=True,source_checkpoint_unchanged=True,training_started=False,
                  errors=errors,elapsed_s=round(default_timer()-started,2))
    (OUT/'agent_controls_validation.json').write_text(json.dumps(evidence,indent=2))
    print(json.dumps(evidence,indent=2),flush=True)
    browser.close()
