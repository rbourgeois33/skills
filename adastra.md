# Adastra: All tips to work smoothly on the Adastra supercomputer (CINES)

- Doc: https://dci.dci-gitlab.cines.fr/webextranet/index.html (user_support/, software_stack/, other/changelogs.html).

## My account (2026-12-01)
- Login `rbourgeois`, login node seen: `login7` (AMD EPYC 9654 = Genoa/zen4, 384 CPUs; it is NOT Trento).
- Projects (Unix groups + Slurm accounts `<proj>`, `<proj>_mi250`, `_mi300`, `_genoa`, `_hpda`):
  - **genden15** (RES1, DARI R1001010339R3, 2026-11-01 -> 2027-10-31): mi250 87,000 h, mi300 51,000 h,
    genoa 23.5M h. **Default account for GPU hours** (`-A genden15` / `export SBATCH_ACCOUNT=genden15`).
  - **cad18545** (CT2B, until 2027-10-19): 4,000 h mi250 + 4,000 h mi300, empty storage. **Use its storage**
    (`$WORK_cad18545=/lus/work/CT2B/cad18545/rbourgeois`) for anything inode-heavy.
  - cad15970: expired 2026-10-26 ("OUTSIDE PROJECT TIME"), do not use.
- **genden15 /work is over its inode quota** (2.02M files vs soft 2.0M / hard 2.1M on 2026-12-01; the whole
  group shares it): never put spack/builds there. genden15 scratch also near full (1.31M / 1.5M files).
  Check: `lfs quota -gh <group> /lus/work` (and /lus/scratch). The user wants builds on WORK, not scratch.
- Hours/quotas: `/usr/local/sbin/myproject.py -s <proj>` (`myproject` is a shell alias, not in PATH for
  scripts/`timeout`). Usage is PROJECT-wide and refreshed ~daily (genden15 mi250 went 1,741 -> 5,771 h in one
  afternoon from other members): per-job cost = `sacct -X -j ID -o AllocTRES,Elapsed`.
- `$WORK`, `$SCRATCH`, `$HOME` point to genden15; other projects via `$WORK_<proj>`, `$SCRATCH_<proj>`, ...
  Files created under a project dir get that project's group (setgid) and count on its quota.

## Rules
- **NEVER build on the login node** (user rule, 2026-12-03). CINES killed a process (`claude`) of mine on
  login7 for using too much ("Un processus de votre login consomme trop sur un noeud de login ... Il vient
  d'etre supprime"), even with `nice` and `-j 48`. This reverses the 2026-12-01 decision. On login: only
  light work (editing, git, submitting jobs, downloads: spack bootstrap / fetch, small tests).
  Compiling (spack install, Trilinos, drivers) goes to a compute job: CPU work in a GENOA job, GPU-linked
  builds in a GPU job (MI250 whole node = 64 cores, MI300 = 96 cores, `--exclusive`).

## Slurm rules
- **`--partition` is refused** ("You are not allowed to ask for a partition") and `--qos` must not be set.
  Select nodes with `--constraint=MI250` / `MI300` / `GENOA`.
- Without `--exclusive` a job is in SHARED mode ("Only calculated resources required are charged":
  MI250 1 GCD per 8 cores; a 1-GPU MI300 job with 24 cores is charged 1 APU + 126 GB). It lands in
  `mi250-shared` (16 nodes only) / `mi300` partitions automatically.
- `rocm-smi` lists all GPUs of the node even in a shared job; what the job may use is `ROCR_VISIBLE_DEVICES`
  (MI250 1-GCD shared job: `ROCR_VISIBLE_DEVICES=2`, billing 16 cpus = 1 GCD).
- **MI300: a 1-GPU job is placed in partition `mi300` and gets/bills the WHOLE node** (4 APUs, 192 cpus,
  `ROCR_VISIBLE_DEVICES=0,1,2,3`) although sbatch prints "treated in SHARED mode" (seen 2026-12-01, sacct
  AllocTRES gres/gpu:mi300a=4 billing=192). `mi300-shared` = same nodes; not obtained by --constraint=MI300.
- Shared 1-GPU skeleton: `-A genden15 --constraint=MI250 --nodes=1 --gpus-per-node=1 --ntasks=1
  --cpus-per-task=8 --threads-per-core=1 -t ...` (MI300: `--cpus-per-task=24`).
- Exclusive node: MI250 = 64 cores (128 HW threads) + 8 GCDs; MI300 = 96 cores (192 threads) + 4 APUs.
- `squeue --start` often says N/A. Job arrays: <= 11 jobs.
- **Queue reality (2026-12-01 evening)**: ~840 pending GPU jobs; our priority ~400,000 (QOS term only,
  fairshare 0) vs 800k-1M for the top of the queue. 4 h jobs (exclusive or shared) sat >1.5 h PENDING
  (Priority) even with 200+ idle MI250 nodes (held for bigger jobs). Builds still go to jobs (never login).
  2026-12-02 morning: 30-min shared 1-GPU jobs started after 2 min (MI250) / 15 min (MI300).
  Jobs <= 30 min get QoS `debug` (priority 800k) automatically. This is a fact, NOT a lever: never pick a
  time limit (or duplicate jobs) to influence priority (user rule, see general.md).

## Network
- Login has internet through the proxy (`http(s)_proxy=http://proxy-l-adastra.cines.fr:3128`, set by default):
  git clone over https and **ssh to github work** (push from login OK).
- **Compute nodes have NO internet.** Download on login (spack bootstrap, `spack fetch`), concretize and
  build from the caches in jobs.

## CPE 26.03 / ROCm 7.2.4 (released 2026-12-10, announced as the new default; checked 2026-12-12)
- cpe/26.03: cray-mpich 9.1.0, rocm/7.2.4 (`/opt/AMD/rocm-7.2.4`, AMD clang 22), cray-pmi 6.1.17, libfabric 2.3.1;
  gcc-native/14, cmake/4.4.3, python/3.12.1 unchanged. Login still defaulted to cpe/25.09 on 2026-12-12. 25.09 stays supported.
- **NOT usable for sma yet** (user decision: stay on 25.09): spack's trilinos recipe has
  `conflicts("cxxstd=20", when="+rocm ^hip@7:")` (clang HIP bug llvm/llvm-project#184856: "reference to __host__
  function 'deallocate' in __host__ __device__ function" in C++20 HIP code; fixed in llvm main 2026-03, per spack
  only in ROCm >= 7.13, not 7.0-7.2). Trilinos 17 needs C++20, Kokkos 5 needs >= 20. Workaround
  `-Xclang -fno-cuda-host-device-constexpr` was NOT tried. Re-check when CINES installs ROCm >= 7.13.
- No mixing: cray-mpich 9.1.0 GTL links libamdhip64.so.7 (ROCm 7), 9.0.1 GTL links .so.6 (ROCm 6).
- CINES GPU tips judged irrelevant for sma (user agreed): HSA_XNACK/unified memory (hipMalloc, discrete mode),
  hugepages (no craype-hugepages module), HSA_ENABLE_SDMA (copies outside timers), MPICH IPC/NIC policy (1 rank),
  OMP pinning (host backends serial). Possibly relevant, NOT checked (user: later): on MI300 a 1-GPU job gets the
  whole node; the driver's 24 cores may not be on the socket of the APU HIP uses as device 0 (--gpu-bind=closest;
  the CINES doc contradicts itself about gpu-bind).
- GENOA (CPU) jobs can wait hours when GENOA is full (2026-12-12: 534/538 nodes allocated, start estimate +4 h)
  while MI300 has idle nodes. With the user's OK, concretize ran on MI300 instead:
  `export SMA_SBATCH_CPU="--constraint=MI300 --gpus-per-node=1 --cpus-per-task=24"` (cmd-line options override
  cpu.slurm's #SBATCH lines; bills the whole node for ~1 min). Ask before doing it again.

## Toolchain (CPE 25.09, checked 2026-12-01)
- Modules: `cpe/25.09 PrgEnv-gnu gcc-native/14 craype-x86-{trento|genoa} craype-accel-amd-gfx{90a|942}
  rocm/6.4.3 cray-mpich/9.0.1 python/3.12.1 cmake/4.4.3`.
  - gcc-native/14 = `/opt/rh/gcc-toolset-14/root/usr` (gcc 14.2.1); `$GCC_PREFIX` set.
  - ROCm 6.4.3 = CINES default; **ROCm >= 7 is not compatible with the deployed cray-mpich** (changelog).
    ROCm 5.2 .. 7.2 exist under `/opt/rocm-*`.
  - cray-mpich 9.0.1: `$CRAY_MPICH_DIR=/opt/cray/pe/mpich/9.0.1/ofi/gnu/11.2`; GTL in
    `/opt/cray/pe/mpich/9.0.1/gtl/lib` (`$PE_MPICH_GTL_{DIR,LIBS}_amd_gfx90a` = `-lmpi_gtl_hsa`);
    pmi `/opt/cray/pe/pmi/6.1.16`, libfabric `/opt/cray/libfabric/2.2.0rc1`.
  - **Load python/3.12.1 BEFORE cmake/4.4.3**: the python module ships its own cmake 4.3.2 that shadows it.
    Use `$CMAKE_ROOT` for the cmake prefix.
  - python/3.12.1 (CINES spack 6.0.0) has numpy, scipy, pyyaml, matplotlib, huggingface_hub (`hf`).
    System python is 3.9. `cray-python` lacks matplotlib.
- Module paths are identical on login and compute nodes.
- Never pipe `module load` (e.g. `module load X | tail`): it runs in a subshell and is silently lost.
- MI250X node: EPYC 7A53 (Trento, zen3), gfx90a, `sramecc+:xnack-`. MI300A node: zen4 + gfx942, `xnack-`
  by default. AMD kernel driver 6.19.4 (`rocm-smi --showdriverversion`).
- Tools present on login: `bwrap`, `tmux`, `git`, `claude` (in ~/.local/bin). No `socat`, no `gh`.

## Spack (own spack v1.2.2 with system externals, learned 2026-12-01)
- cray-mpich as a Spack external: its libmpi needs `libfabric.so.1` (`/opt/cray/libfabric/2.2.0rc1/lib64`)
  and libpmi (`/opt/cray/pe/pmi/6.1.16/lib`). An external is a LEAF unless its dependencies are declared, so
  MPI test programs fail to link ("Could NOT find MPI (missing: MPI_C_WORKS)", ld: libfabric.so.1 not found).
  Fix (spack 1.x): give the cray-pmi and libfabric externals an `id:` and add
  `dependencies: [{id: cray-pmi}, {id: libfabric}]` to the cray-mpich external.
- `cray-mpich@9.0.1 +rocm amdgpu_target=gfx90a` (external) makes spack link libmpi_gtl_hsa (GPU-aware MPI).
- The builtin repo (spack-packages) is cloned on first use into `$SPACK_USER_CACHE_PATH/package_repos/`
  (needs internet: do it on login).

## Misc pitfalls (2026-12-01)
- Lustre (/lus/work) sometimes stalls for minutes (process in `cl_sync_io_wait`, e.g. sourcing spack's
  setup-env.sh): wait, it recovers. Commands then exceed 2 min: run them in the background.
- Slurm priority = QOS term mostly (sprio weights: QOS 1e6, fairshare 1e5, age 1e4); fairshare is flat for
  my projects (same for genden15 and cad18545): switching project does not change priority.
- A process crashing on login (e.g. a GPU driver without GPU) drops `core.<pid>` files (~150 MB) in the cwd:
  delete them, never commit them.
