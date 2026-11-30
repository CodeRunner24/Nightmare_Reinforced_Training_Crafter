"""Browser checks of keyboard and localization. No training or evaluation."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright, expect
from timeit import default_timer

OUT = Path(__file__).parent / '.runtime'
errors = []
started = default_timer()
with sync_playwright() as p:
    browser = p.chromium.launch(args=['--no-sandbox'])
    page = browser.new_page(viewport={'width': 1680, 'height': 1100})
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.goto('http://localhost:3050', wait_until='networkidle')
    page.get_by_text('Live Crafter · Manual / random', exact=True).wait_for(timeout=30000)
    switch = page.get_by_role('switch', name='Türkçe / English').first
    health = page.request.get('http://localhost:8050/lab/health').json()
    assert health['active_job'] == '' and health['execution_enabled'] is False
    assert health['demo_enabled'] is True
    assert page.locator('#model-viewer').count() == 0
    assert page.get_by_text('LIVE VRAM',exact=True).count() == 0
    game = page.locator('#crafter-keyboard-surface')
    before = game.locator('img').get_attribute('src')
    game.click()
    page.get_by_text('Keyboard active', exact=True).wait_for()
    page.keyboard.press('ArrowRight')
    page.wait_for_function('(before) => document.querySelector("#crafter-keyboard-surface img").src !== before', arg=before)
    for key in ('w', 'a', 's', 'd', 'e', 'q', '.', '1', '5', '8'):
        page.keyboard.press(key)
    page.get_by_text('11 steps', exact=True).wait_for()
    y = page.evaluate('window.scrollY')
    page.keyboard.press('Space')
    page.get_by_text('12 steps', exact=True).wait_for()
    assert page.evaluate('window.scrollY') == y
    page.keyboard.press('Control+d')
    page.wait_for_timeout(400)
    page.get_by_text('12 steps', exact=True).wait_for()
    page.screenshot(path=str(OUT / 'arena_keyboard_en.png'), full_page=True)
    page.keyboard.press('Escape')
    page.get_by_text('Keyboard inactive', exact=True).wait_for()
    page.keyboard.press('ArrowRight')
    page.wait_for_timeout(300)
    page.get_by_text('12 steps', exact=True).wait_for()
    game.click()
    page.keyboard.press('r')
    page.get_by_text('0 steps', exact=True).wait_for()
    page.keyboard.press('Escape')
    switch.click()
    page.get_by_role('button', name='Eğitim Merkezi', exact=True).wait_for()
    page.get_by_text('Sağlık', exact=True).wait_for()
    page.screenshot(path=str(OUT / 'arena_keyboard_tr.png'), full_page=True)
    page.reload(wait_until='networkidle')
    page.get_by_role('button', name='Eğitim Merkezi', exact=True).wait_for(timeout=30000)
    switch.click()
    page.get_by_role('button',name='Live Agent',exact=True).click()
    page.get_by_text('SAVED MODEL / CHECKPOINT',exact=True).wait_for()
    assert page.get_by_role('button', name='Watch selected agent', exact=True).is_enabled()
    assert page.get_by_role('slider').count()==4
    assert page.get_by_text('LIVE VRAM',exact=True).count()==0
    page.screenshot(path=str(OUT/'live_agent_controls.png'),full_page=True)
    page.get_by_role('button', name='Training Monitor', exact=True).click()
    page.get_by_text('NEW RUN SETTINGS', exact=True).wait_for()
    page.get_by_text('LIVE VRAM',exact=True).wait_for()
    assert page.get_by_role('button', name='Start training', exact=True).is_disabled()
    page.screenshot(path=str(OUT / 'training_bilingual_en.png'), full_page=True)
    page.get_by_role('button', name='Experiment Setup', exact=True).click()
    page.get_by_role('heading',name='Experiment Setup',exact=True).wait_for()
    expect(page.get_by_text('LIVE VRAM',exact=True)).to_have_count(0)
    expect(page.get_by_role('combobox')).to_have_count(0)
    page.screenshot(path=str(OUT / 'setup_bilingual_en.png'))
    page.get_by_role('button', name='Run Archive', exact=True).click()
    page.get_by_text('RECORDING SOURCE', exact=True).wait_for()
    page.get_by_role('combobox').first.click()
    labels = page.get_by_role('option').all_text_contents()
    assert any('Batch 14' in label and 'Full-model hardware test' in label for label in labels)
    assert all('crafter_memory_' not in label for label in labels)
    page.keyboard.press('Escape')
    video = page.locator('video').first
    video.evaluate('(video) => video.play()')
    page.wait_for_function('document.querySelector("video").currentTime > .1')
    video.evaluate('(video) => video.pause()')
    page.screenshot(path=str(OUT / 'archive_bilingual_en.png'), full_page=True)
    page.get_by_role('button', name='Presentation & Proposal', exact=True).click()
    page.locator('iframe').wait_for()
    expect(page.get_by_text('LIVE VRAM',exact=True)).to_have_count(0)
    expect(page.get_by_role('combobox')).to_have_count(0)
    assert page.request.get('http://localhost:8050/lab/documents/presentation').status == 200
    assert page.request.get('http://localhost:8050/lab/documents/proposal').status == 200
    assert page.request.get('http://localhost:8050/lab/health').json()['active_job'] == ''
    mobile = browser.new_page(viewport={'width':390, 'height':844})
    mobile.goto('http://localhost:3050', wait_until='networkidle')
    mobile.get_by_text('Live Crafter · Manual / random', exact=True).wait_for(timeout=30000)
    assert mobile.evaluate('document.documentElement.scrollWidth <= innerWidth')
    mobile.get_by_role('switch', name='Türkçe / English').filter(visible=True).click()
    mobile.get_by_role('button', name='Eğitim Merkezi', exact=True).filter(visible=True).wait_for()
    expect(mobile.get_by_role('switch', name='Türkçe / English').filter(visible=True)).to_have_attribute('aria-checked', 'false')
    mobile.get_by_text('Canlı Crafter · Manuel / rastgele', exact=True).wait_for()
    mobile.screenshot(path=str(OUT / 'mobile_bilingual_tr.png'), full_page=True)
    assert not errors, errors
    result = dict(keyboard=True, scoped_focus=True, language_persistence=True, mobile_no_overflow=True,
                  elapsed_seconds=round(default_timer()-started, 2),
                  friendly_labels=labels, recorded_video_playback=True, errors=errors,
                  training_started=False, evaluation_started=False)
    (OUT / 'controls_validation.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(result, indent=2, ensure_ascii=False))
    browser.close()
