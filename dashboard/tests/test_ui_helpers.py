from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import crafter
from nightmare import service as s
from nightmare import ui_helpers as h
from nightmare.i18n import translate


def test_keyboard_maps_only_to_real_actions():
    assert set(h.KEY_ACTIONS.values()) <= set(crafter.constants.actions)
    assert h.KEY_ACTIONS['w'] == h.KEY_ACTIONS['arrowup'] == 'move_up'
    assert h.KEY_ACTIONS[' '] == h.KEY_ACTIONS['e'] == 'do'


def test_labels_are_metadata_based_and_do_not_rename_files():
    before=s.runs()
    options=h.run_options(before,'en')
    assert [row['id'] for row in options] == before
    assert len({row['label'] for row in options}) == len(options)
    label=h.run_label('crafter_memory_batch14_actual_01','en')
    assert 'hardware test' in label and '5K steps' in label and 'Batch 14' in label
    # The folder name misleadingly mentions 16, but its saved config says 12.
    assert 'Batch 12' in h.run_label('crafter_memory_batch16_repeat_01','en')
    assert s.runs() == before


def test_labels_and_recordings_translate_without_changing_identity():
    name='crafter_memory_batch14_actual_01'
    assert h.run_label(name,'en') != h.run_label(name,'tr')
    clip=s.snapshot(name)['videos'][-1]
    assert '4,960' in h.video_label(clip,'en')
    assert 'logged step' in h.video_label(clip,'en')
    assert 'Dosya zamanı' in h.video_details(name,clip,'tr')


def test_translation_preserves_metrics_and_raw_identifiers():
    assert translate('Eğitim Merkezi','en')=='Training Monitor'
    assert translate('Training Monitor','tr')=='Eğitim Merkezi'
    assert translate('11.5 GiB boş','en')=='11.5 GiB free'
    assert translate('train/loss/image','tr')=='train/loss/image'
    assert translate('crafter_memory_batch14_actual_01','en')=='crafter_memory_batch14_actual_01'
