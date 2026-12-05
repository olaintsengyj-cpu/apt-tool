# Notes for Claude sessions working on apttool

- Replies to the owner in Traditional Chinese.
- Experimental data never goes into git (see .gitignore). The MoS2 manuscript is unpublished: do not quote it in public places.
- Keep ion order: every table carries `seq` (evaporation order). Reconstruction depends on it.

## mem-gate (required on the owner's laptop)

Any run on the laptop that uses more than ~1 GB or takes longer than ~1 minute
(loading full CSVs, reconstructions, field simulations, full test runs with real data)
must go through the shared gate, following the `memory-gate` skill:

```powershell
python "$env:USERPROFILE\tools\memgate\mem_gate.py" status
python "$env:USERPROFILE\tools\memgate\mem_gate.py" run --est 2GB --tag <thread> -- python -I <script> ...
```

- Single process by default; no multiprocessing / numba parallel threads unless the owner agrees and it is counted in `--est`.
- Single-job limit 5 GB: split work (by ion chunks, detector bins, simulation steps) instead of using `--big`.
- Batchable work (simulation time steps, parameter scans, chunked reconstructions) must be written resumable
  (write each batch to disk as it finishes, skip finished batches on restart, fixed output folder,
  use `MEMGATE_RESUME_KEY`) and launched with `--resumable --detach`.
- Never kill other processes.
