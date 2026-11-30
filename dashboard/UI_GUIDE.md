# Dashboard controls

Open http://localhost:3050. Use the Türkçe / English switch on the left; the
choice is kept in browser local storage. On small screens it appears above the
page content. Source documents, YAML, metric identifiers and raw terminal logs
retain their original language and names.

Hardware telemetry is shown in Training Monitor only. Its selected-run control
also belongs to that page. Live Agent has its saved-model selector; Arena has
a recorded-video selector; Run Archive has its own archive selector. Experiment Setup and
Presentation have no global hardware cards or unrelated run dropdown.

Click the actual Crafter image to focus the game. WASD or arrow keys move;
Space/E interacts; Q sleeps; period waits; R resets the world; Esc releases focus.
Number keys 1–4 place stone/table/furnace/plant, 5–7 craft wood/stone/iron pickaxes,
and 8/9/0 craft wood/stone/iron swords. Actions obey the real environment's resource
requirements. Clicking another control also releases keyboard focus. The game
does not intercept form input. The random agent is an untrained demo.

Run labels are display-only. For example, `crafter_memory_batch14_actual_01`
appears as “Full-model hardware test · 5K steps · Batch 14 · Seed 0 · Trial 1”.
Labels read saved configuration, not presumed settings from folder names. Batch
size means the number of replay sequences in a training batch. No run folder,
checkpoint, command, or saved config is renamed or changed by localization.

## Watch a saved agent

Open **Live Agent / Canlı Ajan** in the left sidebar.
Select the full-model Batch 14 / 5K checkpoint, then click **Watch selected agent /
Seçili ajanı izle**. Its new live game, steps, episode reward and terminal appear
in that panel. Use **Stop demo / Demoyu durdur** to stop it. Initial JAX compilation
can take time. The viewer uses `eval_only` and
`agent.policy(mode='eval')`; no training loop or optimizer updates are performed.
It lists compatible local full-size Crafter checkpoints, excluding small debug
models and models from other games. Merely opening the page or selecting a model
does not launch a job. GPU preflight must succeed before a demo can start.

The sliders set **speed (1–20 steps/sec)**, **episode target (1–10)** and
**maximum steps (100–5,000)**. It stops when either the episode target or step
limit is reached. Speed 1 paces the actual environment, not just the displayed
frames. Pause waits after the current observation; Step once grants one more
transition. Episode/step limits are fixed at launch; speed can change live.

Every new demo saves matching PNG and JSON per observation in its `trace/`
directory. The step timeline, Previous step, Step once and Return to live/end
let you inspect this history. Seeking pauses a running demo. For completed demos,
Play/Pause replays recorded steps without loading the GPU model again. The selected
image, vitals, inventory, applied action, episode counters and reward breakdown
all come from the same observation. Older runs without `trace/` do not gain a
scrubbable history retroactively. Read-only replay does not launch training.

The videos come from existing local runs under
`logs/<run>/scope/epstats-policy_image.mp4/*.mp4`. They show actual agent-environment
observations logged by Scope, rather than imagined world-model rollouts. The
selected batch-14 clip is from 25 October 2026 and is logged at step 4,960.
Other archive entries include previous hardware tests and small-model interface
checks. Playing a recording does not start a run. File timestamps are shown in
Europe/Istanbul time; they are file metadata, not guaranteed capture times.

| Area | Purpose |
| --- | --- |
| Crafter Arena | Play the real game; watch a random agent or existing recording. |
| Live Agent / Canlı Ajan | Watch a saved model with speed, episode and step controls; inspect each recorded step and its HUD. |
| Experiment Setup / Deney & Hazırlık | Prepare matched methods, seeds, pilot and evaluation commands; check readiness. |
| Training Monitor / Eğitim Merkezi | Configure one training run and monitor its steps, rewards, losses, episodes and terminal output. |
| Run Archive / Run Arşivi | Inspect existing runs, recordings, YAML and plots. |
| Presentation & Proposal | View the original local source documents. |

Preparation means configuration, validation and draft generation. Training means
optimizer updates to an agent. An experiment includes matched training runs and
their evaluations and statistical comparison. Training and final evaluation remain locked by default
(`NIGHTMARE_ALLOW_RUNS=0`). Short inference demos are used to verify the viewer;
no new optimizer training is performed. The 20K pilot and six 100K main runs remain uncompleted.
Bounded model demos are separately enabled (`NIGHTMARE_ALLOW_DEMOS=1` by default)
and start only when the user clicks Watch selected agent.

If nvidia-smi fails, hardware cards show telemetry unavailable and no fabricated
zero measurement is appended to the live GPU chart. This does not establish CUDA
readiness; a real GPU measurement is required before a future training launch.

Validation: `python -m pytest dashboard/tests -q`, then with the dashboard running
`python dashboard/validate_controls.py`. This browser check only plays manual
Crafter actions and an existing video; it never launches training or evaluation.
