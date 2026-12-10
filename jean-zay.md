# JeanZay: All tips to work smoothly on the jeanzay supercomputer

Add here everyhting you need to know about my account or about how jeanzay works here.

- doc: https://www.idris.fr/docs/jean-zay/jean-zay/jean-zay-presentation/

## My account
- Be mindful about my hours consumption. I only have 4000/year. Use exclusive ONLY if you are doing benchmarks.
- **The compil partitions (`compil`, `compil_h100`) are always full (user, 2026-12-02): never submit there. Build in a
  shared 1-GPU job instead** (`-C h100 --qos=qos_gpu_h100-dev --gres=gpu:1`, not exclusive). GPU nodes are offline:
  do the downloads first on the login node (git clone, CPM/FetchContent pre-fetch, `spack fetch`), then build in the job.
- CPU hours: `trt` has none. Use `aih@cpu` (project 101137, ~10.5M h.cpu shared with `srs@cpu`; aih has the better fairshare), `--partition=cpu_p1 --qos=qos_cpu-t3` (20 h), 40 cores/node. The user OK'd any allocation that still has hours (2026-12-09).
- Unix groups: `pri`, `trt`. GPU hours for TRUST work: `-A trt@h100 -C h100`. One GPU is enough for build+tests: `--gres=gpu:1` (H100 node = 4 GPUs, 96 cores / 192 threads).
- Work dir: `/lustre/fswork/projects/rech/pri/ujq29su`; TRUST tmp/test dir: `/lustre/fsn1/projects/rech/pri/ujq29su/.tmp_TRUST_ujq29su`.

## Rules
- Never build on the login node (frontale). Build/test only through `sbatch`. Never game Slurm; waiting in the queue is fine.
- Downloads (git lfs pull, pip, git clone, ...) must be done on the login node: GPU compute nodes have **no internet**.
- `--partition=compil` / `compil_h100` nodes have internet (proxy) but are always full: don't count on them (see above).
- Benchmarks: always `--exclusive` (whole node; `scontrol show job` then shows AllocTRES gres/gpu=4, billing=4).

## How the machine behaves
- HOME quota is 3 GiB and almost full (91% on 2026-11-26): keep tool caches (spack `SPACK_USER_CONFIG_PATH`/`SPACK_USER_CACHE_PATH`, pip, ...) under `$WORK`.
- Storage: `$WORK` 5 TiB / 500k inodes (persistent), `$SCRATCH` (= /lustre/fsn1, purged, good for build stages), `$STORE` 50 TiB (few inodes, archives).
- Login nodes are cascadelake; compil_h100 (jean-zay12) and H100 nodes are sapphirerapids (Xeon 8468): build H100 software on an H100 node (shared GPU job).
- `openmpi/4.1.x-cuda` modules have compiler prereqs: 4.1.6-cuda works with gcc/13.3.0; 4.1.8-cuda needs gcc 11.5/14.2/15.2 or nvidia-compilers.
- Watch jobs with `sacct -X -j ID -o State` (squeue forgets finished jobs, a watcher based on squeue missed a failure).
- Hostnames: login `jean-zay*`, H100 compute nodes `jzxh*` (e.g. `jzxh202`), CPU compute nodes `r<rack>i<n>n<n>` (e.g. `r2i0n2`).
- CPU compute nodes (cpu_p1) lack `cmake` (login has `/usr/bin/cmake` 3.26.5) and `patch` (login `/usr/bin/patch`, copied to `$WORK/tools/bin`); they do have `/usr/bin/swig`.
- Inside a job with `--ntasks=1 --cpus-per-task=N`, `srun` refuses to launch (`cpus-per-task set by two different environment variables`): for MPI steps allocate `--ntasks=N --cpus-per-task=1`.
- Compute nodes have fewer system packages than login: no `swig` (login has `/usr/bin/swig`), no python3 headers in `/usr/include`.
- Module `python/3.11.5` = anaconda env `/lustre/fshomisc/sup/pub/anaconda-py3/2024.06/envs/python-3.11.5` (has libpython + headers), but CMake's legacy `FindPythonLibs` cannot find it (on Linux it doesn't derive `<prefix>/lib` from PATH, module sets no `CMAKE_PREFIX_PATH`).
- Sourcing envs/modules in a batch job prints `conda.sh: No such file or directory` / `conda: command not found` and returns non-zero: don't use `set -e` around `source`.
- `error: Unable to create TMPDIR []` at job start is harmless.
- Spack OpenMPI (`openmpi/4.1.5-cuda`, `4.1.8-cuda`): `mpirun`/`mpiexec` are stubs ("installed without the mpiexec/mpirun commands ... use srun"). Launch MPI with `srun` only. To run several MPI steps concurrently inside one allocation: `export SLURM_OVERLAP=1` and allocate enough tasks (`--ntasks=24 --cpus-per-task=1`).
- The Slurm controller is sometimes very slow: `squeue`/`scancel` can hang > 60 s. Wrap them in `timeout 100`.
- Cancelled jobs stay `COMPLETING` in `squeue` for a while.
- Pending reasons seen: `Priority`, `QOSGrpGRES` (group GPU quota), `QOSMaxCpuPerJobLimit`.
- HOME was 100% full on 2026-12-03: `hf upload` then fails with `MerkleDB Shard error: File I/O error` (xet chunk
  cache in `~/.cache/huggingface/xet`). Set `HF_XET_CACHE` under `$WORK` (token can stay in `HF_HOME`).
- Nsight Systems: `$CUDA_HOME/bin/nsys` (2024.6 with CUDA 12.8). On H100 nodes perf_event_paranoid=2: process-tree
  CPU sampling works (`--sample=process-tree --backtrace=lbr`), system-wide does not. `--sampling-frequency` does not
  exist in this version. Set `TMPDIR=$SCRATCH/tmp` (the raw `.qdstrm` goes there; TMPDIR is empty in jobs). A report
  is only written when the profiled process ends normally: a killed step leaves an incomplete `.qdstrm` that
  `QdstrmImporter` refuses. Big traces (GB) take minutes to flush; run `nsys stats`/sqlite queries in a job.
- `pkill -f PATTERN` / `pgrep -f` from a shell whose own command line contains PATTERN kills/matches that shell
  (exit 144): use a bracket trick (`pgrep -f "nsys-ru[n]"`) or kill by PID.
