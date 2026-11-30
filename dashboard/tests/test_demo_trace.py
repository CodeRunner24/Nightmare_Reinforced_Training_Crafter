import json
from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from demo_trace import DemoTrace, atomic_json
from nightmare import service as s


def test_one_step_per_second_and_live_speed_change(tmp_path):
    now=[0.0]
    trace=DemoTrace(tmp_path,clock=lambda:now[0],sleep=lambda dt:now.__setitem__(0,now[0]+dt))
    atomic_json(tmp_path/'demo_control.json',dict(speed=1,paused=False,advance=0))
    trace.record(np.zeros((64,64,3),np.uint8),dict(step=1,inventory=dict(health=9),reward=0))
    trace.wait_next()
    assert 1<=now[0]<1.03
    atomic_json(tmp_path/'demo_control.json',dict(speed=20,paused=False,advance=0))
    trace.record(np.zeros((64,64,3),np.uint8),dict(step=2,inventory=dict(health=8),reward=-.1))
    before=now[0]
    trace.wait_next()
    assert .05<=now[0]-before<.08


def test_pause_holds_and_single_step_permit_is_consumed_once(tmp_path):
    atomic_json(tmp_path/'demo_control.json',dict(speed=1,paused=True,advance=0))
    ticks=[0]
    def sleep(dt):
        ticks[0]+=1
        if ticks[0]==4:atomic_json(tmp_path/'demo_control.json',dict(speed=1,paused=True,advance=1))
        elif ticks[0]==7:(tmp_path/'stop.request').touch()
    trace=DemoTrace(tmp_path,sleep=sleep)
    trace.wait_next()
    assert ticks[0]==4 and trace.consumed==1
    with pytest.raises(KeyboardInterrupt):trace.wait_next()
    assert ticks[0]==7


def test_seek_returns_matching_image_and_inventory_and_clamps(tmp_path,monkeypatch):
    monkeypatch.setattr(s,'LOGS',tmp_path)
    folder=tmp_path/'ui_eval_test';folder.mkdir()
    trace=DemoTrace(folder)
    for step in range(1,4):
        trace.record(np.full((8,8,3),step,np.uint8),dict(step=step,inventory=dict(health=10-step),reward=step))
    frame=s.demo_frame(folder.name,2)
    assert frame['latest']==3 and frame['data']['inventory']['health']==8
    assert frame['image']=='trace/00000002.png'
    assert s.demo_frame(folder.name,999)['data']['step']==3
    assert s.demo_frame(folder.name,0)['data']['step']==3
    assert s.demo_frame(folder.name,-2)['data']['step']==1


def test_controls_reject_training_and_preserve_speed_when_pausing(tmp_path,monkeypatch):
    monkeypatch.setattr(s,'LOGS',tmp_path)
    folder=tmp_path/'ui_test';folder.mkdir()
    atomic_json(folder/'job.json',dict(mode='train',trace_version=1))
    with pytest.raises(ValueError):s.demo_control(folder.name,paused=True)
    atomic_json(folder/'job.json',dict(mode='eval',trace_version=1))
    assert s.demo_control(folder.name,speed=5)['speed']==5
    assert s.demo_control(folder.name,advance=True)==dict(speed=5,paused=True,advance=1)


def test_demo_options_are_bounded_without_unlocking_training(monkeypatch):
    monkeypatch.setattr(s,'ALLOW_DEMOS',True)
    for opts in (dict(episodes=0),dict(episodes=11),dict(speed=0),dict(speed=21),dict(max_steps=5100)):
        with pytest.raises(ValueError,match='ayarları'):s.launch_demo('unused',**opts)
    assert s.build_command('unused',200,14,0,mode='eval',source='crafter_memory_batch14_actual_01')
    with pytest.raises(ValueError):s.build_command('unused',200,14,0,mode='train')


def test_inventory_and_applied_action_are_log_only_observations():
    pytest.importorskip('elements')
    from telemetry import TelemetryCrafter
    from embodied.envs.crafter import Crafter
    env=TelemetryCrafter('reward',logs=True,seed=7)
    base=Crafter('reward',logs=True,seed=7)
    try:
        assert {k for k in env.obs_space if not k.startswith('log/')} == {k for k in base.obs_space if not k.startswith('log/')}
        first=env.step(dict(reset=True,action=0))
        base.step(dict(reset=True,action=0))
        assert first['log/applied_action']==-1
        obs=env.step(dict(reset=False,action=2))
        assert obs['log/applied_action']==2
        assert obs['log/inventory_health']==obs['log/health']
        assert obs['log/inventory_wood']==env._env._player.inventory['wood']
        reference=base.step(dict(reset=False,action=2))
        assert obs['reward']==reference['reward']
        assert np.array_equal(obs['image'],reference['image'])
    finally:
        env.close();base.close()
