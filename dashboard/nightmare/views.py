"""Light research workspace. Everything displayed comes from game state or logs."""
import crafter
import reflex as rx
from .nightmare import State
from .i18n import EN
from .keyboard import SCRIPT as KEYBOARD_SCRIPT, KeyboardSurface

BG = '#f4f6fb'
PANEL = '#ffffff'
BORDER = '#e2e7f0'
INK = '#18243d'
MUTED = '#697790'
ACCENT = '#5446dc'
GREEN = '#12876f'
RED = '#d14d67'


def t(text):
    return rx.cond(State.language=='en', EN.get(text,text), text)


def language_control():
    return rx.hstack(rx.text('Türkçe',size='2'),
        rx.switch(checked=State.language=='en',on_change=State.toggle_language,aria_label='Türkçe / English'),
        rx.text('English',size='2'),spacing='2',align='center')


def run_select(placeholder=None, **props):
    return rx.select.root(rx.select.trigger(width='100%',min_width='0',placeholder=placeholder),
        rx.select.content(rx.foreach(State.run_options,lambda row: rx.select.item(row['label'],value=row['id']))),
        value=State.selected,on_change=State.select_run,**props)


def video_select():
    return rx.select.root(rx.select.trigger(width='100%',min_width='0'),
        rx.select.content(rx.foreach(State.video_options,lambda row: rx.select.item(row['label'],value=row['id']))),
        value=State.video,on_change=State.select_video,width='100%',margin_top='12px')


def recording_source():
    return rx.box(label(t('VİDEONUN KAYNAĞI')),
        rx.text(t('Bu videolar mevcut yerel koşuların Scope logger kaydıdır: gerçek ajan–ortam etkileşimi. World-model hayali görüntüleri değildir. Videoyu oynatmak yeni eğitim başlatmaz.'),size='2',color=MUTED,margin_top='8px'),
        rx.text(State.selected_label,size='2',weight='bold',margin_top='8px'),
        rx.text(State.recording_details,size='1',color=MUTED,margin_top='6px'),
        background='#f4f5fd',padding='14px',border_radius='12px',margin_y='14px')


def keyboard_surface():
    return KeyboardSurface.create(
        rx.center(rx.image(src=State.frame,width='100%',max_width='470px',image_rendering='pixelated',aspect_ratio='1'),
                  background='radial-gradient(ellipse, #dbeadd, #eff5ef)',padding='20px',border_radius='15px'),
        id='crafter-keyboard-surface',role='application',aria_label='Crafter game keyboard controls',tab_index=0,
        on_focus=State.focus_keyboard,on_blur=State.blur_keyboard,on_key_down=State.keyboard_key,
        on_click=rx.call_script("document.getElementById('crafter-keyboard-surface')?.focus({preventScroll:true})"),
        cursor='pointer',border=rx.cond(State.keyboard_active,'2px solid #5446dc','2px solid transparent'),
        border_radius='16px',margin_y='14px',outline='none')


def label(text):
    return rx.text(text, size='1', color=MUTED, font_weight='600', letter_spacing='.08em')


def box(*children, **props):
    defaults = dict(background=PANEL, border=f'1px solid {BORDER}', border_radius='18px', padding='22px',
                    box_shadow='0 4px 20px rgba(30,50,100,.025)')
    defaults.update(props)
    return rx.box(*children, **defaults)


def metric(title, value, subtitle='', color=INK):
    return box(label(title), rx.text(value, size='6', weight='bold', color=color, margin_top='8px'),
               rx.text(subtitle, size='1', color=MUTED, margin_top='6px'), padding='17px', min_width='0')


def field(title, component):
    return rx.vstack(label(title), component, spacing='2', width='100%', align='stretch')


def section(title, text=''):
    return rx.vstack(rx.heading(title, size='6', color=INK), rx.text(text, color=MUTED, size='2'), spacing='2', margin_bottom='18px')


def small_values(data):
    return rx.vstack(rx.foreach(data, lambda row: rx.hstack(
        rx.text(row['name'], size='2', color=MUTED), rx.spacer(),
        rx.text(row['value'], size='3', weight='bold', font_family='ui-monospace, monospace'), width='100%')),
        spacing='3', width='100%')


def vitals(data):
    return rx.grid(rx.foreach(data, lambda row: rx.vstack(
        label(row['name']), rx.text(row['value'] + ' / 9', weight='bold', size='4', color=GREEN), spacing='1',
        background='#f1f9f6', padding='12px', border_radius='12px')),
        columns='2', spacing='2', width='100%')


def tags(data):
    return rx.flex(rx.foreach(data, lambda item: rx.badge(item, color_scheme='green', variant='soft')), gap='6px', flex_wrap='wrap')


def chart(data, key, color=ACCENT, height=210, x='step'):
    return rx.recharts.line_chart(
        rx.recharts.cartesian_grid(stroke_dasharray='3 4', stroke=BORDER, vertical=False),
        rx.recharts.x_axis(data_key=x, stroke=MUTED, font_size=10, min_tick_gap=35),
        rx.recharts.y_axis(stroke=MUTED, font_size=10, width=48), rx.recharts.tooltip(),
        rx.recharts.line(data_key=key, stroke=color, dot=False, stroke_width=2.2, is_animation_active=False),
        data=data, height=height, width='100%', margin={'top': 18, 'right': 12, 'left': 0, 'bottom': 0})


def navigation():
    def item(key, icon, text):
        return rx.button(rx.icon(icon, size=17), text, on_click=State.set_tab(key),
            variant='ghost', color=rx.cond(State.tab == key, ACCENT, MUTED),
            background=rx.cond(State.tab == key, '#eeecff', 'transparent'),
            justify_content='start', width='100%', size='3')
    return rx.vstack(
        rx.hstack(rx.box(rx.icon('moon-star', size=23, color=ACCENT), padding='10px', background='#eeecff', border_radius='13px'),
            rx.vstack(rx.text('NIGHTMARE', weight='bold', letter_spacing='.12em', size='3'), label('RESEARCH STUDIO'), spacing='0'), spacing='3'),
        rx.box(language_control(),margin_y='14px'), label(t('ÇALIŞMA ALANI')),
        item('arena', 'gamepad-2', 'Crafter Arena'), item('agent','bot',t('Canlı Ajan')),
        item('training', 'chart-no-axes-combined', t('Eğitim Merkezi')),
        item('experiments', 'flask-conical', t('Deney & Hazırlık')), item('artifacts', 'folder-open', t('Run Arşivi')),
        item('documents', 'presentation', t('Sunum & Proposal')), rx.spacer(),
        rx.cond(State.tab!='training',
            box(label(t('MEVCUT ÇALIŞMA MODU')), rx.badge(rx.cond(State.allow_runs, t('Çalıştırma açık'), t('Yalnızca hazırlık')),
                color_scheme='purple', margin_top='10px'), rx.text(rx.cond(State.allow_runs,t('Oyun ve GPU run başlatma açık'),t('Oyun açık · GPU run başlatma kapalı')), size='1', color=MUTED, margin_top='8px'),
                padding='14px', width='100%')),
        width='230px', min_width='230px', height='100vh', position='sticky', top='0', padding='26px 18px',
        background='white', border_right=f'1px solid {BORDER}', spacing='3', display=rx.breakpoints(initial='none',lg='flex'))


def model_viewer():
    return rx.vstack(
        section(t('Canlı Ajan'),t('Eğitilmiş modeli yavaşlat, duraklat ve her adımı ayrıntılarıyla incele.')),
        box(field(t('KAYITLI MODEL / CHECKPOINT'),rx.select.root(rx.select.trigger(width='100%'),
            rx.select.content(rx.foreach(State.model_options,lambda row: rx.select.item(row['label'],value=row['id']))),
            value=State.model_source,on_change=State.select_model,disabled=State.agent_running,width='100%')),
        rx.grid(
            field(rx.fragment(t('Oyun hızı'),': ',State.agent_speed,t(' adım/sn')),rx.slider(id='agent-speed',value=[State.agent_speed],min=1,max=20,step=1,on_change=State.set_agent_speed,aria_label=t('Oyun hızı'))),
            field(rx.fragment(t('Episode hedefi'),': ',State.agent_episode_target),rx.slider(id='agent-episodes',value=[State.agent_episode_target],min=1,max=10,step=1,on_change=State.set_agent_episodes,disabled=State.agent_running,aria_label=t('Episode hedefi'))),
            field(rx.fragment(t('En fazla adım'),': ',State.agent_step_limit),rx.slider(id='agent-limit',value=[State.agent_step_limit],min=100,max=5000,step=100,on_change=State.set_agent_limit,disabled=State.agent_running,aria_label=t('En fazla adım'))),
            columns={'initial':'1','md':'3'},gap='24px',width='100%',margin_y='24px'),
        rx.flex(rx.button(rx.icon('play',size=16),t('Seçili ajanı izle'),on_click=State.start_evaluation,
                          disabled=(~State.allow_demos)|(State.model_source=='')|State.agent_running),
                rx.button(t('Demoyu durdur'),on_click=State.stop_demo,disabled=~State.agent_running,variant='outline'),
                rx.badge(t('Öğrenme kapalı · sadece oyun'),color_scheme='green'),gap='10px',flex_wrap='wrap',align='center'),
        rx.text(t('Hedef episode sayısına veya adım sınırına ulaşınca durur. En yavaş hız saniyede bir harekettir; ilk model derlemesi ayrıca bekletebilir.'),size='1',color=MUTED,margin_top='12px'),width='100%'),
        rx.cond(State.agent_trace_options.length()>0,box(field(t('KAYITLI DEMOYU İNCELE'),rx.select.root(rx.select.trigger(width='100%'),
            rx.select.content(rx.foreach(State.agent_trace_options,lambda row:rx.select.item(row['label'],value=row['id']))),
            value=State.agent_run,on_change=State.select_agent_trace,disabled=State.agent_running,width='100%')),width='100%')),
        box(rx.hstack(rx.badge(State.agent_status,color_scheme='purple'),
            rx.badge(rx.cond(State.agent_follow & State.agent_running,t('CANLI MODEL'),t('KAYITLI ADIMLAR')),color_scheme='green'),
            rx.spacer(),rx.text(t('Görüntülenen adım'),': ',State.agent_view_step,' / ',State.agent_generated,size='2'),flex_wrap='wrap',width='100%'),
            rx.box(rx.slider(id='agent-timeline',value=[rx.cond(State.agent_view_step>0,State.agent_view_step,1)],min=1,
                max=rx.cond(State.agent_generated>1,State.agent_generated,2),step=1,on_change=State.seek_agent,
                disabled=State.agent_generated<2,aria_label=t('Adım zaman çizelgesi')),margin_y='18px',width='100%'),
            rx.flex(rx.button(rx.icon('skip-back',size=16),t('Önceki adım'),on_click=State.previous_agent,disabled=State.agent_view_step<=1,variant='outline'),
                rx.button(rx.cond((State.agent_running & ~State.agent_paused)|State.agent_replaying,t('Duraklat'),t('Oynat')),on_click=State.toggle_agent_play,disabled=(State.agent_run=='')),
                rx.button(t('Tek adım ilerle'),rx.icon('skip-forward',size=16),on_click=State.next_agent,disabled=(State.agent_generated==0)|((State.agent_view_step>=State.agent_generated)&~State.agent_running),variant='outline'),
                rx.button(t('Canlıya / sona dön'),on_click=State.follow_agent,disabled=State.agent_generated==0,variant='soft'),
                gap='10px',flex_wrap='wrap'),
            rx.text(t('Geçmiş bir adıma gitmek canlı oyunu duraklatır. Görüntü, envanter ve ödüller seçili adıma aittir.'),size='1',color=MUTED,margin_top='12px'),width='100%'),
        rx.flex(
            rx.vstack(metric(t('Episode toplam ödül'),State.agent_reward,t('Seçili adımın episode getirisi'),GREEN),
                box(label(t('ÖDÜL / CEZA')),small_values(State.agent_numbers),width='100%'),
                box(label(t('EPISODE DURUMU')),small_values(State.agent_meta),width='100%'),
                width=rx.breakpoints(initial='100%',lg='245px'),spacing='3'),
            box(rx.center(rx.cond(State.agent_frame!='',rx.image(src=State.agent_frame,id='agent-game-image',
                    width='512px',max_width='100%',image_rendering='pixelated',display='block'),
                    rx.vstack(rx.icon('bot',size=44,color=ACCENT),rx.text(rx.cond(State.agent_running,
                        t('Model hazırlanıyor'),t('Model seçip yeni bir demo başlat veya kayıtlı adımları aç.')),color=MUTED,text_align='center'),align='center')),
                    id='agent-game-center',width='100%',min_height='300px',padding='14px',background='#edf4ed',border_radius='14px'),
                rx.box(rx.hstack(label(t('ACHIEVEMENTS')),rx.spacer(),rx.badge(State.agent_achievements.length(),' / 22',color_scheme='green')),
                    tags(State.agent_achievements),margin_top='16px'),
                flex='1',min_width='0',id='agent-game-panel'),
            rx.vstack(box(label(t('YAŞAM GÖSTERGELERİ')),rx.box(vitals(State.agent_vitals),margin_top='12px'),width='100%'),
                box(label(t('ENVANTER')),rx.box(small_values(State.agent_inventory),margin_top='14px'),width='100%'),
                width=rx.breakpoints(initial='100%',lg='270px'),spacing='3'),
            width='100%',gap='16px',align='start',flex_direction=rx.breakpoints(initial='column',lg='row')),
        rx.el.details(rx.el.summary(t('Terminal ve checkpoint ayrıntıları'),cursor='pointer'),
            rx.text(State.model_path,size='1',color=MUTED,overflow_wrap='anywhere',margin_y='10px'),
            rx.el.pre(State.agent_terminal,white_space='pre-wrap',overflow_wrap='anywhere',max_height='250px',overflow='auto',font_size='11px'),
            width='100%'),
        id='model-viewer',width='100%',spacing='4')


def arena():
    return rx.vstack(
        section('Crafter Arena', t('Gerçek Crafter 1.8.3 · 22 achievement · manuel oyun ve canlı rastgele ajan')),
        rx.script(KEYBOARD_SCRIPT),
        rx.callout(rx.el.span(t('Oyuna tıkla, klavyeyle oyna'),rx.el.br(),t('WASD / yön tuşları: hareket · Space / E: etkileşim · Q: uyu · .: bekle · R: yeni dünya · Esc: bırak')),
                   icon='keyboard',color_scheme='purple',width='100%'),
        rx.flex(
            rx.vstack(
                box(label(t('BU EPISODE')), rx.heading(State.demo_reward, size='8', color=ACCENT, margin_top='8px'),
                    rx.text(t('Toplam ortam ödülü'), color=MUTED, size='2'), rx.separator(margin_y='16px'),
                    small_values(State.demo_numbers), width='100%'),
                metric(t('ACHIEVEMENTS'), State.demo_achievement_count, t('Bu episode keşfedilen farklı başarımlar'), GREEN),
                box(label(t('SON ADIMIN ÖDÜL HESABI')), small_values(State.demo_breakdown),
                    rx.text(t('Yeni başarı varsa +1; sağlık değişimi / 10. Ayrı bir ölüm cezası eklenmez.'), size='1', color=MUTED, margin_top='14px'), width='100%'),
                width=rx.breakpoints(initial='100%',lg='245px'), spacing='3'),
            box(rx.hstack(rx.badge(t('GERÇEK OYUN'), color_scheme='green'), rx.spacer(), rx.badge(State.demo_step, t(' adım'), color_scheme='gray')),
                keyboard_surface(),
                rx.badge(rx.cond(State.keyboard_active,t('Klavye etkin'),t('Klavye odağı kapalı')),color_scheme='purple'),
                rx.text(State.demo_status, color=MUTED, size='2'), rx.badge(t('Manuel / rastgele · eğitilmiş ajan değil'), color_scheme='amber', margin_top='10px'),
                rx.box(tags(State.achievements), margin_top='12px'), flex='1', min_width='300px'),
            rx.vstack(
                box(label(t('YAŞAM GÖSTERGELERİ')), rx.box(vitals(State.vitals), margin_top='12px'), width='100%'),
                box(label(t('KONTROLLER')), rx.hstack(rx.button(t('Yeni dünya'), on_click=State.reset_game, variant='outline'),
                    rx.button(rx.cond(State.auto,t('Duraklat'),t('Rastgele ajan')), on_click=State.toggle_auto), margin_top='14px', flex_wrap='wrap'),
                    rx.center(rx.vstack(rx.button('↑', on_click=State.play('move_up'), size='3'),
                        rx.hstack(rx.button('←', on_click=State.play('move_left'), size='3'), rx.button('•', on_click=State.play('noop'), size='3'),
                                  rx.button('→', on_click=State.play('move_right'), size='3')),
                        rx.button('↓', on_click=State.play('move_down'), size='3'), align='center'), padding_y='20px'),
                    rx.hstack(rx.button(t('Etkileşim'), on_click=State.play('do'), variant='soft'), rx.button(t('Uyu'), on_click=State.play('sleep'), variant='soft')),
                    rx.separator(margin_y='15px'), field(t('17 OYUN AKSİYONU'), rx.select(crafter.constants.actions, value=State.action, on_change=State.set_action)),
                    rx.button(t('Aksiyonu uygula'), on_click=State.chosen_action, width='100%', variant='outline', margin_top='10px'), width='100%'),
                width=rx.breakpoints(initial='100%',lg='275px'), spacing='3'), gap='16px', width='100%', flex_direction=rx.breakpoints(initial='column',lg='row')),
        rx.grid(box(label(t('OYUNDA TOPLAM ÖDÜL · MAKSİMİZE')), chart(State.demo_history,'reward')),
                box(label(t('SON ADIM ÖDÜLÜ / CEZASI')), chart(State.demo_history,'last_reward',GREEN)),
                columns={'initial':'1','md':'2'}, spacing='4', width='100%'),
        box(section(t('Kayıtlı eğitim videoları'), t('Bunlar geçmiş koşuların kayıtlarıdır. Yeni oyun için sayfanın üstündeki Model yükle ve izle panelini kullan.')),
            recording_source(),
            run_select(width='100%'),
            rx.cond(State.video_url != '', rx.el.video(src=State.video_url, controls=True, loop=True,
                    style={'width':'100%','maxHeight':'420px','imageRendering':'pixelated','background':'#edf2ec','marginTop':'16px','borderRadius':'12px'}),
                    rx.text(t('Bu run için policy videosu bulunmuyor.'), color=MUTED, size='2', margin_top='12px')), width='100%'),
        spacing='4', width='100%')


def reward_contract():
    return box(label(t('ÖDÜL, CEZA VE OPTİMİZASYON AYRIMI')),
        rx.text(t('Ortam: reward = (sağlıkₜ − sağlıkₜ₋₁) / 10 + yeni başarı bonusu'), weight='bold', margin_top='10px'),
        rx.text(t('Bonus, bu adımda en az bir yeni achievement açıldıysa +1. Sağlık kaybı negatif, iyileşme pozitif katkı yapar. Ölüm için ayrıca sabit −1 eklenmez.'), color=MUTED, size='2', margin_top='8px'),
        rx.text(t('Ajan beklenen indirgenmiş getiriyi artırır. World model / policy / critic loss’ları optimizer tarafından azaltılır. Loss veya entropy terimleri oyunun cezası değildir; policy loss negatif olabilir.'), color=MUTED, size='2', margin_top='8px'), width='100%')


def training():
    running = (State.selected != '') & (State.run_status == 'running')
    return rx.vstack(
        rx.flex(
            rx.heading(t('Eğitim Merkezi'), size='7'),
            rx.box(run_select(placeholder=t('İzlenecek koşuyu seç'), width='100%'),
                   width=rx.breakpoints(initial='100%', md='390px'), min_width='0'),
            justify='between', align='center', gap='12px', flex_wrap='wrap', width='100%'),
        rx.cond(State.selected != '', training_progress()),
        rx.cond(State.selected != '', training_observation()),
        rx.cond(~running, training_launch()),
        rx.cond(State.selected != '', training_details()),
        rx.cond(running,
            rx.el.details(rx.el.summary(t('Deney sırası'), style={'cursor': 'pointer', 'fontWeight': 600}),
                rx.box(seed_queue(), margin_top='12px'), width='100%'),
            seed_queue()),
        rx.cond(State.selected == '', training_hardware()),
        id='training-monitor', spacing='4', width='100%')


def training_launch():
    steps = rx.select.root(
        rx.select.trigger(width='100%', aria_label=t('Ortam adımı')),
        rx.select.content(*[rx.select.item(text, value=value) for value, text in (
            ('300', '300'), ('1000', t('1.000')), ('5000', t('5.000')),
            ('20000', t('20.000')), ('100000', t('100.000')))]),
        value=State.budget, on_change=State.set_budget, width='100%')
    return box(
        rx.heading(t('Yeni eğitim'), size='5'),
        rx.grid(
            field(t('ORTAM ADIMI'), steps),
            field(t('YÖNTEM'), rx.select(['DreamerV3 baseline', 'Nightmare Training'], value=State.method,
                on_change=State.set_method, disabled=State.main_run_selected)),
            field(t('BATCH'), rx.select(['12', '14'], value=State.batch,
                on_change=State.set_batch, disabled=State.main_run_selected)),
            field('SEED', rx.select(['0', '1', '2'], value=State.seed,
                on_change=State.set_seed, disabled=State.main_run_selected)),
            columns={'initial': '1', 'sm': '2', 'xl': '4'}, spacing='3', width='100%', margin_top='14px'),
        rx.flex(
            rx.cond(~State.main_run_selected,
                rx.hstack(rx.switch(checked=State.debug, on_change=State.set_debug),
                          rx.text(t('Küçük model (smoke)'), size='2'))),
            rx.button(rx.icon('play', size=16), t('Eğitimi başlat'), on_click=State.start_training,
                disabled=~State.allow_runs | (State.main_run_selected & ~State.seed_next_unlocked), size='3'),
            gap='10px', align='center', flex_wrap='wrap', margin_top='14px'),
        id='training-launch', width='100%')


def training_progress():
    def stat(title, value):
        return rx.vstack(
            label(title),
            rx.text(value, size=rx.breakpoints(initial='4', md='6'), weight='bold',
                    font_variant_numeric='tabular-nums'),
            spacing='1', min_width='0')

    return box(
        rx.flex(
            rx.hstack(
                rx.box(width='8px', height='8px', border_radius='50%',
                    background=rx.cond(State.run_status == 'running', GREEN, '#8b97ae'),
                    box_shadow=rx.cond(State.run_status == 'running', '0 0 0 4px #dcf4e9', 'none')),
                rx.text(State.status_label, size='2', weight='medium'), spacing='3'),
            rx.cond(State.run_status == 'running',
                rx.button(rx.icon('square', size=13), t('Durdur ve kaydet'), on_click=State.stop_training,
                    variant='soft', color_scheme='red', size='2')),
            justify='between', align='center', gap='8px', flex_wrap='wrap'),
        rx.grid(
            stat(t('ORTAM ADIMI'), rx.fragment(State.step, ' / ', State.target)),
            stat(t('GEÇEN SÜRE'), State.elapsed),
            stat(t('KALAN SÜRE TAHMİNİ'), State.eta),
            stat(t('EĞİTİM HIZI'), State.fps),
            columns={'initial': '2', 'md': '4'}, spacing='4', width='100%', margin_y='13px'),
        rx.progress(value=State.progress, max=100, color_scheme='purple', height='6px'),
        id='training-progress', width='100%', padding='17px 20px')


def training_hardware():
    return box(
        rx.flex(
            rx.hstack(rx.icon('gpu', size=18, color=ACCENT), rx.heading('GPU', size='3')),
            rx.text(State.gpu_util, weight='bold', size='4'), justify='between', align='center'),
        rx.flex(label(t('ANLIK VRAM')), rx.text(State.vram_detail, weight='medium', size='2'),
                justify='between', gap='6px', flex_wrap='wrap', margin_top='12px', margin_bottom='7px'),
        rx.progress(value=State.vram_percent, max=100, color_scheme='purple', height='6px'),
        rx.grid(
            rx.vstack(label('WSL RAM'), rx.text(State.ram, size='2', weight='medium'), spacing='1'),
            rx.vstack(label(t('DİSK')), rx.text(State.disk, size='2', weight='medium'), spacing='1'),
            width='100%', columns='2', spacing='3', margin_top='15px'),
        width='100%', padding='17px 19px', id='training-hardware')


def training_observation():
    expanded_game = rx.dialog.root(
        rx.dialog.trigger(rx.button(rx.icon('maximize', size=14), t('Büyüt'), variant='soft',
            size='1', color='#ddd8ff', background='#272845')),
        rx.dialog.content(
            rx.flex(rx.dialog.title('Crafter', color='#f6f7ff', margin_bottom='0'),
                rx.dialog.close(rx.button(rx.icon('x', size=16), t('Kapat'), variant='soft',
                    color='#ddd8ff', background='#272845', size='2')),
                justify='between', align='center', gap='8px', margin_bottom='12px'),
            rx.center(rx.image(src=State.train_frame, alt=t('Crafter oyun karesi'),
                image_rendering='pixelated', width='min(74vh,100%)', border_radius='9px')),
            background='#101627', max_width='min(92vw,740px)', padding='16px'))
    game = rx.box(
        rx.flex(rx.hstack(rx.icon('gamepad-2', size=17, color='#b9afff'),
                          rx.heading('Crafter', size='3', color='#f6f7ff'), spacing='2'),
                rx.cond(State.train_frame != '', expanded_game),
                justify='between', align='center', padding='12px 15px'),
        rx.center(
            rx.cond(State.train_frame != '',
                rx.image(src=State.train_frame, alt=t('Crafter oyun karesi'), image_rendering='pixelated',
                    width='clamp(190px, 38vh, 410px)', max_width='100%', aspect_ratio='1',
                    object_fit='contain', border_radius='10px', box_shadow='0 14px 38px #0306118c'),
                rx.text(rx.cond(State.run_status == 'running', t('İlk oyun karesi bekleniyor'),
                    t('Bu run için canlı kare yok')), color='#cbd1e9', size='2')),
            min_height='clamp(204px, 39vh, 418px)', padding='5px 14px 13px',
            background='radial-gradient(ellipse at 50% 52%, #2a304b 0%, #141a2b 72%)'),
        rx.cond(State.train_vitals.length() > 0,
            rx.flex(rx.foreach(State.train_vitals, lambda row: rx.hstack(
                rx.text(row['name'], size='1', color='#b1bdd5'),
                rx.text(row['value'] + ' / 9', size='2', weight='medium', color='#edf1ff'), spacing='2')),
                justify='center', gap='10px 19px', flex_wrap='wrap', padding='10px 12px',
                border_top='1px solid #2a3347')),
        background='#101627', border='1px solid #252e46', border_radius='18px', overflow='hidden',
        box_shadow='0 8px 25px #111b3b18', min_width='0', id='training-game')
    summary = box(
        rx.grid(
            rx.vstack(label('ACHIEVEMENT SCORE'), rx.text(State.achievement_score, size='5', weight='bold'), spacing='1'),
            rx.vstack(label(t('TAMAMLANAN EPISODE')), rx.text(State.episode_summary, size='5', weight='bold'), spacing='1'),
            columns='2', spacing='3'),
        rx.cond(State.train_numbers.length() > 1,
            rx.box(small_values(State.train_numbers[1:2]), margin_top='13px')),
        width='100%', padding='17px 19px')
    return rx.grid(
        game, rx.vstack(training_hardware(), summary, spacing='3', width='100%'),
        grid_template_columns=rx.breakpoints(initial='minmax(0,1fr)', lg='minmax(0,1.7fr) minmax(250px,1fr)'),
        gap='12px', width='100%')


def training_details():
    charts = rx.grid(
        box(label('EPISODE RETURN'), chart(State.scores, 'score', GREEN), min_width='0'),
        box(label(t('TOPLAM LOSS')), chart(State.losses, 'loss'), min_width='0'),
        columns={'initial': '1', 'md': '2'}, spacing='3', width='100%')
    episode_table = rx.table.root(
        rx.table.header(rx.table.row(*[rx.table.column_header_cell(value) for value in
            ['Episode', t('Bitiş adımı'), 'Return', t('Uzunluk'), t('Bitiş')]])),
        rx.table.body(rx.foreach(State.episode_rows, lambda row: rx.table.row(
            *[rx.table.cell(row[key]) for key in ['episode', 'step', 'reward', 'length', 'ending']]))))
    episodes = box(
        rx.cond(State.survival.contains(' · '),
            rx.flex(rx.foreach(State.survival.split(' · ')[1:3],
                lambda value: rx.text(value, size='2', color=MUTED)),
                gap='12px', flex_wrap='wrap', margin_bottom='10px')),
        tags(State.train_achievements),
        rx.box(episode_table, overflow_x='auto', margin_top='12px'), width='100%')
    metric_table = rx.table.root(
        rx.table.header(rx.table.row(rx.table.column_header_cell(t('Metrik')),
            rx.table.column_header_cell(t('Değer')), rx.table.column_header_cell(t('Anlam / hedef')))),
        rx.table.body(rx.foreach(State.train_metrics, lambda row: rx.table.row(
            rx.table.cell(row['name']), rx.table.cell(row['value'], font_family='monospace'),
            rx.table.cell(row['goal'], color=MUTED)))))
    diagnostics = rx.vstack(
        rx.cond((State.targeted_fraction != '—') | (State.selected_fraction != '—'),
            rx.grid(metric(t('NIGHTMARE HEDEFLİ PAY'), State.targeted_fraction),
                    metric(t('SEÇİLEN TÜM TEHLİKELİ PAY'), State.selected_fraction),
                    columns={'initial': '1', 'sm': '2'}, spacing='3', width='100%')),
        rx.grid(
            box(label(t('ANLIK ORTAM ÖDÜLÜ / CEZASI')), chart(State.reward_history, 'last_reward', GREEN), min_width='0'),
            box(label(t('CANLI VRAM · AYGIT TOPLAMI (GiB)')),
                chart(State.gpu_history, 'vram', '#169aaf', x='time'),
                rx.text(t('Aygıt toplamı · izleme penceresi tepe: '), State.vram_peak, size='1', color=MUTED),
                min_width='0'),
            columns={'initial': '1', 'md': '2'}, spacing='3', width='100%'),
        box(label(t('ÖĞRENME METRİKLERİ')),
            rx.text(t('Son rapor adımı: '), State.report_step, size='1', color=MUTED, margin_top='7px'),
            rx.box(metric_table, overflow_x='auto', margin_top='10px'), width='100%'),
        rx.el.details(rx.el.summary(t('Ödül dökümü'), style={'cursor': 'pointer', 'fontWeight': 600}),
            rx.vstack(
                box(rx.vstack(small_values(State.train_numbers[:1]),small_values(State.train_numbers[2:]),
                              small_values(State.training_breakdown),spacing='3',width='100%'),width='100%'),
                reward_contract(), spacing='3', width='100%', margin_top='10px'),
            width='100%'),
        width='100%', spacing='3')
    names = [('charts', t('Grafikler')), ('episodes', t('Episode’lar')),
             ('details', t('Ayrıntılar')), ('terminal', t('Terminal'))]
    return rx.tabs.root(
        rx.tabs.list(*[rx.tabs.trigger(name, value=key) for key, name in names], aria_label=t('Koşu verileri')),
        rx.tabs.content(charts, value='charts', padding_top='12px'),
        rx.tabs.content(episodes, value='episodes', padding_top='12px'),
        rx.tabs.content(diagnostics, value='details', padding_top='12px'),
        rx.tabs.content(terminal(), value='terminal', padding_top='12px'),
        default_value='charts', width='100%', id='training-data')


def seed_queue():
    return box(
        label(t('100K EĞİTİM SIRASI')),
        rx.progress(value=State.seed_pair_progress,max=100,color_scheme='purple',height='8px',margin_top='12px'),
        rx.text(State.seed_pair_text,font_family='ui-monospace, monospace',font_size='12px',color=ACCENT,margin_top='6px'),
        rx.grid(rx.foreach(State.seed_queue, lambda row: rx.hstack(
            rx.text(row['seed'],weight='bold',size='2'),rx.spacer(),
            rx.text(row['count'],size='2'),rx.badge(row['status'],color_scheme='gray',white_space='normal'),
            border='1px solid '+BORDER,padding='8px',border_radius='8px',flex_wrap='wrap',min_width='0')),
            columns={'initial':'1','lg':'3'},spacing='2',width='100%',margin_y='12px'),
        rx.cond(State.seed_approval_needed,
            rx.button(t('Sıradaki seed’i onayla'), on_click=State.approve_next_seed, variant='outline')),
        width='100%')


def terminal():
    return box(
        rx.flex(label(t('SON 100 SATIR')),
            rx.link(t('Tam terminal kaydını aç'), href='http://localhost:8050/lab/media/'+State.selected+'/terminal.log',
                    is_external=True, size='2'), justify='between', flex_wrap='wrap', gap='8px'),
        rx.el.pre(State.terminal, height='350px', overflow='auto', white_space='pre-wrap',
            font_family='ui-monospace, monospace', font_size='12px', line_height='1.65', color='#d4ddf5',
            background='#101627', padding='16px', border_radius='12px', margin_y='12px'),
        rx.text(t('Son checkpoint'), ' · ', State.training_checkpoint, size='1', color=MUTED,
                overflow_wrap='anywhere'),
        rx.el.details(rx.el.summary(t('Çalıştırma komutu'), style={'cursor': 'pointer', 'fontWeight': 600}),
            rx.el.pre(State.command, white_space='pre-wrap', overflow_wrap='anywhere', color=ACCENT,
                      font_size='11px'), margin_top='8px'),
        width='100%')


def experiments():
    rows=[(t('01 · Crafter ve demo'),t('Hazır'),t('Gerçek ortam, 17 aksiyon, oyun HUD ve canlı ödül hesabı')),
          (t('02 · Gözlem altyapısı'),t('Hazır'),t('VRAM, RAM, ilerleme, terminal, episode ve loss ekranları')),
          (t('03 · Nightmare mekanizması'),t('Kod hazır; eğitim testi yapılmadı'),t('Ölüm öncesi 5 state, %25 slot, fallback, bootstrap hizalama')),
          (t('04 · 20K pilot'),t('Çalıştırılmadı'),t('Örnekleme, gerçek oyun etiketleri ve uzun RAM kararlılığı')),
          (t('05 · 100K × 3 seed'),t('Taslak hazırlanabilir'),t('6 eşleşmiş eğitim, aynı model/batch/replay/bütçe')),
          (t('06 · Final değerlendirme'),t('Kod hazır; çalıştırılmadı'),t('Run başına tam 30 episode, eğitimden ayrı kayıt')),
          (t('07 · İstatistik'),t('Veri bekliyor'),t('Seed düzeyinde eşleşmiş bootstrap; eksik veride sonuç üretilmez'))]
    return rx.vstack(section(t('Deney & Hazırlık'),t('Sunumun ve proposal’ın gereksinimleriyle eşleştirilmiş çalışma alanı. Hiçbir koşu otomatik başlatılmaz.')),
        rx.grid(box(label(t('Önce tasarla')),rx.text(t('Deney Tasarımı: yöntemleri, seed’leri ve değerlendirmeyi eşleştirir; sadece taslak yazar.'),size='2',color=MUTED,margin_top='10px')),
                box(label(t('Tek koşuyu izle')),rx.text(t('Eğitim Takibi: tek bir ajanın öğrenmesini ve o koşunun metriklerini izler. Başlatma şu anda kilitli.'),size='2',color=MUTED,margin_top='10px')),
                box(label(t('Kayıtları incele')),rx.text(t('Run Arşivi: geçmiş koşuların videolarını, ayarlarını ve loglarını açar.'),size='2',color=MUTED,margin_top='10px')),
                columns={'initial':'1','md':'3'},spacing='3',width='100%'),
        rx.grid(metric(t('ANA DENEY'),'6 × 100K',t('2 yöntem × aynı 3 seed')),metric('FINAL POLICY EVAL','30 / run',t('6 eğitim checkpoint’i için ayrı değerlendirme')),
            metric(t('NIGHTMARE KARIŞIMI'),'%25 + %75',t('Aynı world model ve imagination bütçesi')),columns={'initial':'1','md':'3'},spacing='3',width='100%'),
        box(rx.heading(t('Hazırlık durumu'),size='5'),rx.table.root(rx.table.header(rx.table.row(*[rx.table.column_header_cell(x) for x in [t('Gereksinim'),t('Durum'),t('Açıklama')]])),
            rx.table.body(*[rx.table.row(rx.table.cell(a),rx.table.cell(rx.badge(b,color_scheme='purple')),rx.table.cell(c,color=MUTED)) for a,b,c in rows]),margin_top='16px'),width='100%'),
        box(section(t('Deney paketini hazırla'),t('Komutları ve sabit protokolü JSON taslağına yazar. Kuyruk oluşturmaz, eğitim başlatmaz.')),
            rx.hstack(rx.button(rx.icon('file-json',size=17),t('Deney taslağını hazırla'),on_click=State.prepare_suite),
                rx.cond(State.manifest_ready,rx.link(t('JSON taslağını incele'),href='http://localhost:8050/lab/documents/manifest',is_external=True)),flex_wrap='wrap'),
            rx.button(t('Seçili checkpoint: 30 episode değerlendir'),on_click=State.final_evaluation,disabled=~State.allow_runs,variant='outline',margin_top='14px'),width='100%'),
        box(section(t('Sonuç karşılaştırması'),t('Achievement Score eğitim episode’larından hesaplanır; final-policy evaluation ayrı raporlanır.')),
            rx.button(t('Mevcut sonuçları denetle'),on_click=State.compare,variant='outline'),rx.text(State.comparison_message,color=MUTED,margin_top='12px'),width='100%'),
        box(rx.heading(t('Mekanizmanın açık sınırları'),size='4'),rx.text(t('Tehlikeli başlangıçlar mevcut world-model minibatch’inde aranır; hedefli seçim replacement ile yapılır. Aday yoksa normal başlangıç kullanılır. Hem hedeflenen slot payı hem toplam seçilen tehlikeli pay loglanır. Resampled return’ler replay sırasına hizalanır; seçilmeyen konumlarda critic bootstrap kullanılır. Bu uygulama ayrıntıları 20K pilotta ayrıca doğrulanmalıdır.'),size='2',color=MUTED,margin_top='10px'),width='100%'),
        spacing='4',width='100%')


def artifacts():
    return rx.vstack(section(t('Run Arşivi'),t('Her run kendi config, terminal, video ve ölçüm dosyalarıyla saklanır.')),
        box(field(t('KAYITLI RUN'),run_select(width='100%')),
            rx.text(t('Dosya adları değiştirilmedi; burada yalnızca okunabilir etiketler gösterilir.'),size='1',color=MUTED,margin_top='10px'),
            rx.hstack(rx.button(t('Grafiği PNG olarak kaydet'),on_click=State.export),
                rx.cond(State.export_url!='',rx.link(t('PNG’yi aç / indir'),href=State.export_url,is_external=True)),margin_top='16px'),width='100%'),
        rx.cond(State.export_url!='',box(rx.image(src=State.export_url,width='100%'),width='100%')),
        box(label(t('POLICY VİDEOLARI')),video_select(),recording_source(),
            rx.cond(State.video_url!='',rx.el.video(src=State.video_url,controls=True,style={'width':'100%','maxHeight':'420px','imageRendering':'pixelated','marginTop':'12px'})),width='100%'),
        box(label(t('GERÇEK RUN CONFIG · YAML')),rx.text(t('Teknik dosyalar ve ham loglar kaydedildikleri dilde ve adlarıyla korunur.'),size='1',color=MUTED,margin_top='8px'),rx.el.pre(State.config_text,font_size='11px',white_space='pre-wrap',max_height='450px',overflow='auto',margin_top='16px',color=MUTED),width='100%'),
        spacing='4',width='100%')


def documents():
    return rx.vstack(section(t('Sunum & Proposal'),t('HTML sunumunun tamamı ve orijinal iki sayfalık proposal. Kaynak dosyalar değiştirilmedi.')),
        rx.hstack(rx.button(t('HTML sunumu'),on_click=State.select_document('presentation'),variant='outline'),
            rx.button('Proposal PDF',on_click=State.select_document('proposal'),variant='outline'),
            rx.link(t('Yeni sekmede aç'),href=State.document_url,is_external=True),flex_wrap='wrap'),
        box(rx.el.iframe(src=State.document_url,width='100%',height='780px',border='0',title=t('Sunum veya proposal')),width='100%',padding='8px'),
        spacing='4',width='100%')


def index():
    running_notice = ((State.tab == 'training') & (State.run_status == 'running') &
                      (State.message.startswith('Başlatıldı: ') | State.message.startswith('Started: ')))
    return rx.box(rx.flex(navigation(),rx.vstack(
        rx.cond(State.tab!='training',
            rx.flex(rx.vstack(label('DREAMERV3 × CRAFTER / CMP620'),rx.heading('Nightmare Training',size='8'),
                rx.text(t('Oyna. Gözlemle. Öğrenmeyi ölç.'),color=MUTED,size='3'),spacing='2'),rx.spacer(),
                rx.badge(rx.cond(State.allow_runs,t('ÇALIŞTIRMA AÇIK'),t('HAZIRLIK MODU')),color_scheme='purple',size='2'),
                align='center',width='100%')),
        rx.box(language_control(),display=rx.breakpoints(initial='block',lg='none')),
        rx.flex(*[rx.button(t(title),on_click=State.set_tab(key),variant='soft') for key,title in
            [('arena','Crafter Arena'),('agent','Canlı Ajan'),('training','Eğitim Merkezi'),('experiments','Deney & Hazırlık'),
             ('artifacts','Run Arşivi'),('documents','Sunum & Proposal')]],
            gap='6px',flex_wrap='wrap',display=rx.breakpoints(initial='flex',lg='none')),
        rx.cond((State.message!='') & ~running_notice,
                rx.callout(State.message,icon='info',color_scheme='purple',width='100%')),
        rx.match(State.tab,('arena',arena()),('agent',model_viewer()),('training',training()),('experiments',experiments()),('artifacts',artifacts()),('documents',documents()),arena()),
        padding=['18px','24px','30px'],spacing='5',width='100%',max_width='1700px',margin_x='auto',min_width='0'),min_height='100vh'),
        background=BG,color=INK,min_height='100vh')
