"""Per-observation demo recording and interruptible real-time pacing (no learner)."""
import json
import time
from pathlib import Path
from PIL import Image


def atomic_json(path, value):
    path=Path(path)
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value),encoding='utf-8')
    temporary.replace(path)


class DemoTrace:
    def __init__(self, folder, clock=time.monotonic, sleep=time.sleep):
        self.folder=Path(folder)
        self.trace=self.folder/'trace'
        self.trace.mkdir(exist_ok=True)
        self.clock,self.sleep=clock,sleep
        self.saved_at=self.clock()
        self.consumed=0

    def record(self, image, metadata):
        step=int(metadata['step'])
        stem=f'{step:08d}'
        temporary=self.trace/(stem+'.tmp')
        Image.fromarray(image).save(temporary,format='PNG')
        temporary.replace(self.trace/(stem+'.png'))
        atomic_json(self.trace/(stem+'.json'),metadata)
        atomic_json(self.trace/'index.json',dict(latest=step))
        self.saved_at=self.clock()

    def wait_next(self):
        while True:
            if (self.folder/'stop.request').exists():
                raise KeyboardInterrupt
            try:
                control=json.loads((self.folder/'demo_control.json').read_text())
            except (OSError,ValueError):
                control=dict(speed=1,paused=False,advance=0)
            advance=int(control.get('advance',0))
            if advance>self.consumed:
                self.consumed+=1
                return
            if not control.get('paused',False):
                delay=1/max(1,min(20,float(control.get('speed',1))))
                if self.clock()-self.saved_at>=delay:
                    return
            self.sleep(.025)
