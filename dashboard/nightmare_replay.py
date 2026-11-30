"""Replay with retrospective labels, identical sequence sampling for both methods."""
from collections import defaultdict, deque
import json
import numpy as np
from embodied.core.replay import Replay


class DeathLabeledReplay(Replay):
    def __init__(self, *args, danger_window=5, **kwargs):
        super().__init__(*args, **kwargs)
        self.history = defaultdict(lambda: deque(maxlen=danger_window))
        self.death_labels = 0
        self.actual_deaths = 0
        self.include_danger = False

    def sample(self, batch, mode='train'):
        data = super().sample(batch, mode)
        if not self.include_danger:
            data.pop('is_danger', None)
        return data

    def add(self, step, worker=0):
        history = self.history[worker]
        if bool(step['is_first']):
            history.clear()
        if bool(step['is_terminal']):
            self.actual_deaths += 1
            with self.rwlock.writing:
                for chunkid, index in history:
                    chunk = self.chunks.get(chunkid)
                    if chunk is not None:
                        if not chunk.data['is_danger'][index]:
                            self.death_labels += 1
                        chunk.data['is_danger'][index] = True
        # Terminal observation itself is never a candidate.
        step = {**step, 'is_danger': np.asarray(False)}
        super().add(step, worker)
        if not bool(step['is_last']):
            # The just-appended location is in the stream, even at chunk boundaries.
            history.append(self.streams[worker][-1])
        else:
            history.clear()

    def stats(self):
        return {**super().stats(), 'danger_labels_total': self.death_labels,
                'actual_deaths': self.actual_deaths}

    def save(self):
        result = super().save()
        if self.directory:
            # Older chunks may already be on disk before a later death labels
            # their final states. Persist a label overlay instead of mutating
            # chunks while asynchronous compression could still be reading them.
            labels = {str(uid): np.flatnonzero(c.data['is_danger'][:c.length]).tolist()
                      for uid, c in self.chunks.items() if c.data and 'is_danger' in c.data}
            (self.directory / 'danger_labels.json').write(json.dumps(labels))
        return result

    def load(self, *args, **kwargs):
        result = super().load(*args, **kwargs)
        labels_file = self.directory and self.directory / 'danger_labels.json'
        labels = json.loads(labels_file.read()) if labels_file and labels_file.exists() else {}
        for uid, chunk in self.chunks.items():
            if chunk.data:
                chunk.data.setdefault('is_danger', np.zeros(chunk.size, bool))
                for index in labels.get(str(uid), []):
                    if index < chunk.length:
                        chunk.data['is_danger'][index] = True
        return result
