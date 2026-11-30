# WSL GPU repair — 2 November 2026

Observed before repair: Windows NVIDIA-SMI read RTX 5070 Ti and driver 621.01;
WSL NVIDIA-SMI exited with signal 11. CUDA device initialization also failed.
Windows driver-store records show a new NVIDIA driver package installed at
01:41. The running WSL VM still exposed the older driver-loader mapping.
The timing and the successful VM restart support stale WSL driver mappings as
the cause; no Linux NVIDIA driver was installed or replaced to repair it.

Restarting Ubuntu alone did not fix it. Docker Desktop kept the WSL VM alive.
After explicit user approval, the six running Langfuse containers were recorded
in `.runtime/docker_running_before_gpu_repair.txt`, stopped gracefully, and
Docker Desktop was stopped. `wsl --shutdown` then restarted the VM. Docker and
the same six existing containers were started again, preserving their data.

After repair, native WSL NVIDIA-SMI returned RTX 5070 Ti, driver 621.01,
16,303 MiB total memory. JAX returned `CudaDevice(id=0)` and completed a GPU
calculation: sum of squared float32 integers 0..1023 = 357,389,824.

Use the live app at http://localhost:3050. A saved-agent demo is a separate
inference operation; training/final evaluation stay locked. The explicit
`validate_model_demo.py --run-demo` check runs at most 1,000 inference steps
from the existing 5K Batch 14 checkpoint. Its JSON evidence is stored in
`.runtime/gpu_model_demo_validation.json` after a successful check.

Verified run: `ui_eval_20261102_021928_feeee1`, exactly 1,000 observed steps,
5 completed episodes, exit code 0, 115.46 worker seconds. The browser saw changing
live frames with no JavaScript errors. The source checkpoint files retained their
sizes and modification timestamps, and no training metrics were produced.
Whole-device peak VRAM was 10.33 GiB over 61 samples; the demo output was about
250 KB. See `.runtime/gpu_demo_resources.png` and `gpu_repair_summary.json`.
All six original containers were restored; the Langfuse web endpoint returned 200.

If a future Windows GPU driver update causes the same issue, first inspect
Windows/WSL NVIDIA-SMI and running WSL workloads. A full WSL shutdown also
interrupts Docker and other distributions; preserve and restore those workloads.
Do not replace WSL's Windows-provided GPU bridge with a Linux display driver.

References: [NVIDIA CUDA on WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/),
[Microsoft WSL troubleshooting](https://learn.microsoft.com/en-us/windows/wsl/troubleshooting),
[Docker Desktop CLI](https://docs.docker.com/desktop/features/desktop-cli/).
