"""Prepare experiment commands and verify their sources, without launching a run."""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).parent))
from nightmare import service

manifest = service.prepare_suite()
for filename, expected in manifest['code_hashes'].items():
    actual = hashlib.sha256((service.ROOT/filename).read_bytes()).hexdigest()
    assert actual == expected, filename
summary = dict(status=manifest['protocol']['status'],
               pilot_tasks=sum(t.get('phase')=='pilot' for t in manifest['tasks']),
               main_training_tasks=sum(t.get('phase')=='main' for t in manifest['tasks']),
               evaluation_tasks=sum(t['mode']=='eval' for t in manifest['tasks']),
               all_draft=all(t['status']=='draft' for t in manifest['tasks']),
               source_hashes_verified=True, execution_enabled=service.ALLOW_RUNS,
               active_job=service.active_job(), spawned_processes=0)
service.atomic_json(service.RUNTIME/'readiness_status.json',summary)
print(json.dumps(summary,indent=2))
print('Manifest:',service.RUNTIME/'experiment_manifest.json')
