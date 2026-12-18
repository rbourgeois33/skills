# solver-market-agentic: tooling for an agent that picks and tunes GPU AMG (MueLu / BoomerAMG / GAMG)

- Repo: `git@github.com:rbourgeois33/solver-market-agentic.git`, clone at `$WORK/solver-market-agentic`.
  Design agreed with me: `docs/design.md` (read it first). Work branch `main` (2026-11-30; `phase1` and `blocks`
  are older; GitHub default branch must be switched to main by hand: no `gh` on Jean Zay). Branch
  `review-fixes` (2026-11-30): adversarial-review cleanup, new commands below; merge into main when approved.

## Adastra / AMD port (2026-12-01, all decisions asked to me; branch `adastra`, pushed, not merged)
- Branch `adastra` = 2 commits on main: a02fdf0 vendor-neutral core, f7e348a Adastra profiles. Clone on Adastra:
  `/lus/work/CT2B/cad18545/rbourgeois/solver-market-agentic` (cad18545 storage: genden15 /work is over its inode
  quota). Jean Zay CUDA path re-tested 2026-12-03 (fresh install, see below).
- Core (approved): `SMA_GPU_BACKEND=cuda|hip` (required, no default) + `SMA_GPU_ARCH` (spack cuda_arch or
  amdgpu_target; replaced SMA_CUDA_ARCH/@CUDA_ARCH@, no legacy compat: no users yet). Driver runtime calls go
  through `drivers/common/sma_gpu.hpp` (gpu::alloc/to_device/sync/mem_info/...), CMake switch
  `drivers/common/sma_gpu.cmake`. One shared `spack/spack.yaml.in` (since 2026-12-03, see Spack on Jean Zay); every `@X_PREFIX@`
  of packages.yaml.in is filled from `SMA_X_PREFIX`. gpu_support.yaml lists keyed `{cuda, hip}` (aijhipsparse,
  hip vectors, hipsparse factor). Results record `gpu_driver` (nvidia-smi or rocm-smi) and
  `gpu_toolkit`. tests/conftest.py pins backend cuda.
- **GPU-aware MPI ALWAYS, every machine** (user rule): hypre `+gpu-aware-mpi` in spack/spack.yaml.in (all
  machines). Tpetra is built with TPETRA_ASSUME_GPU_AWARE_MPI by default on GPU; PETSc defaults use_gpu_aware_mpi=1.
- Profiles `machines/adastra-mi250` (gfx90a, zen3, 8 cores/GCD) and `adastra-mi300` (gfx942 DISCRETE mode, not
  APU, zen4, 24 cores/APU): PrgEnv-gnu gcc-native/14, ROCm 6.4.3, cray-mpich 9.0.1, cmake/4.4.3, python/3.12.1.
  Kokkos Kernels +rocsparse +rocblas (counterpart of +cusparse). SMA_WORK =
  /lus/work/CT2B/cad18545/rbourgeois/sma-work-{mi250,mi300} (stage sma-stage-* next to it, no scratch).
  Hours on genden15 (`export SBATCH_ACCOUNT=genden15`).
- Build on Adastra: **never on the login node** (CINES killed my `claude` process on login7 on 2026-12-03 for
  overuse; see adastra.md). Since 2026-12-03 (commit 38fdb21) plain `sma build` does it right on every machine:
  spack bootstrap + `spack fetch` on login (downloads only), concretize in a CPU job (GENOA), install + drivers
  + catalogues in ONE GPU job (Adastra: `SMA_SBATCH_BUILD="--exclusive --cpus-per-task=64|96"`, whole node).
  The old /lus/work/CT2B/cad18545/rbourgeois/login_build.sh is obsolete: do not use it.
- **Profile since 2026-12-03: `machines/adastra/`** (adastra-mi250/-mi300 merged). Before sourcing:
  `export SMA_ADASTRA_GPU=mi250|mi300`, `SMA_WORK=/lus/work/CT2B/cad18545/rbourgeois/sma-work-<gpu>` (required,
  no default), `SMA_STAGE_DIR=/lus/work/CT2B/cad18545/rbourgeois/sma-stage-<gpu>` (else $SMA_WORK/stage),
  `SBATCH_ACCOUNT=genden15`. My Adastra scripts (campaign.sh, smoke.sh) still source the old
  machines/adastra-mi250/env.sh: update them. sma refuses an SMA_WORK rendered for another machine/GPU.
- Smoke (poisson64, shared, 2026-12-01) all valid: MI250X hypre 22.1 / PETSc 18.2 / MueLu 10.8 ms;
  MI300A 13.3 / 9.5 / 7.5 ms. Script /lus/work/CT2B/cad18545/rbourgeois/smoke.sh (catalog + 1 deck per lib).
- Campaigns trust_vef_P0_2592000 (tol 1e-8, k=0) budget 40 --no-exclusive, DONE 2026-12-02 (user choice:
  30-min workers, `--worker-time 00:30:00`; the WorkerKeeper resubmits a worker whenever a request is pending
  and no job is queued, so a timed-out worker is replaced automatically; a run cut by the walltime = infra_error,
  not charged). Launcher: /lus/work/CT2B/cad18545/rbourgeois/campaign.sh <mi250|mi300> (sources the profile,
  SBATCH_ACCOUNT=genden15, runs in tmux). Workers started after 2 min (MI250) / 15 min (MI300) PENDING.
  - MI250X (1 GCD): agent DONE after 32/40, best 45.9-46.2 ms MueLu (CG + SA, serial D2 coloring, min agg 4,
    Chebyshev deg 1, KLU2 coarse, float hierarchy), 22 its; hypre baseline 104 ms. Worker 15 min (16 billing cpus).
  - MI300A (1 APU, discrete mode): agent DONE after 26/40, best 21.8 ms (re-run 23.0) MueLu same family + the CG
    convergence norm folded into the allreduce, 23 its. Close to H100 (17-23 ms). Worker 22 min, billed whole node.
  - Agent suggestions (suggestions.md, NOT done, core changes = user's call): MueLu driver support for native
    Belos-Tpetra solvers (reset() throws "Not implemented"; single-reduce CG), full Teuchos timer summary at
    verbosity medium, a GPU coarse direct solver (Amesos2 Tacho / rocSOLVER), `sma derive` keys with ':' and '.'.
  - Campaign dirs: $SMA_WORK/campaigns/adastra-<m>-trust_vef_P0_2592000 (index.md, report.md/png, best.yaml).
- 2026-12-02: the 4 suggestions implemented (commit d98b436), `adastra` MERGED into main (fast-forward).
  - Native Belos-Tpetra solvers (TPETRA CG SINGLE REDUCE, ...): driver calls setProblem() instead of reset();
    catalogue probes the TPETRA names (TPETRA GMRES(S) not registered). Their CG stops on sqrt(r'Mr):
    tol 1e-8 -> true relres ~2e-6 (invalid); a deck can tighten "Convergence Tolerance" in solver_params.
  - MueLu verbosity medium/high/extreme -> Teuchos TimeMonitor summary in lib.log (per level only at high).
  - Trilinos overlay `+tacho` (all machines). Pitfalls: Tacho enables the gtest TPL even without tests
    (TPL_ENABLE_gtest=OFF); Tacho<float> needs Trilinos_ENABLE_FLOAT=ON (builtin +float only sets
    Teuchos/Tpetra float -> undefined Tacho::Driver<float> at driver link); HIP needs ROCBLAS/ROCSPARSE/
    ROCSOLVER TPLs (<TPL>_DIR = $ROCM/lib/cmake/<name>). Trilinos rebuild ~45-55 min on 48 cores (now in a GPU job).
    Tacho coarse (200 rows) did not beat KLU2: MI250 51.7 vs 50.1 ms, MI300 27.0 vs 25.6 ms.
  - sma derive: PARENT.KEY follows PARENT ("smoother: params.chebyshev: degree"); new Ifpack2-only key ->
    under "smoother: params".
  - Jean Zay validated 2026-12-03 (commit 38fdb21+): FRESH install from the README into an empty SMA_WORK,
    plain `sma build` = bootstrap + fetch on login, concretize job 2.5 min, GPU build job 62 min (24 cores),
    petsc catalogue 101/120 scenarios (normal). Smoke `sma campaign` poisson3d:64 budget 5, exclusive H100:
    all valid; hypre 11.2 / PETSc 7.5 / MueLu 5.5 ms; worker stopped. Fresh dir deleted. Tacho run: not done.
- Ctrl-C on `sma campaign ... | tee LOG` did NOT cancel the worker (pipeline killed before cleanup): stop with
  `sma worker stop --campaign DIR` and check squeue. Don't pipe sma campaign into tee.
- MI300: a 1-GPU job lands in partition `mi300` and is billed the WHOLE node (4 APUs, 192 cpus) although sbatch
  says SHARED (accepted by the user; runs are labelled `shared`). MI250 1-GCD jobs are really shared (billing 16).
- Kokkos prints "running kernels for MI300X (discrete GPU) on a MI300A (APU)": expected (discrete mode).
- 2026-12-12: MI300 rebuilt from main (fe0e441) + branch `adastra-cpe2603` (MERGED into main c0e02d8, pushed; name is
  historical: it stays on cpe/25.09): vendor-neutral GAMG example comment, HF_XET_CACHE in the Adastra env.sh, and a
  FIX: the Adastra packages.yaml.in header comment contained a placeholder (@X@) -> render stopped with "SMA_X is not
  set" (bug since 38fdb21, never hit because Adastra was not rebuilt). Symmetry NVIDIA/AMD of the 12-03..12-11 changes
  checked: template, BACKEND_SPECS, Tacho TPLs, hypre FSAI (HYPRE_USING_ROCSOLVER 1), gpu_support mgr/fsai, drivers.
  Rebuild = only PETSc (-O3) + drivers + catalogues, GPU job 7.6 min. Petsc catalogue 101/120 (normal).
  Smoke `sma campaign` poisson64 budget 3 per lib, --no-exclusive, all 9 runs valid: hypre 13.5 / PETSc 6.41 (GAMG
  Cheb 2) / MueLu 5.45 ms (SA, Chebyshev coarse on GPU). Dirs $SMA_WORK/campaigns/smoke-main-<lib>. Scripts
  /lus/work/CT2B/cad18545/rbourgeois/{build-mi300.sh,smoke-main-mi300.sh} (current profile; smoke.sh/campaign.sh are stale).
  MI250 not rebuilt since 12-03 (same profile; needs `sma build` too).

## Codex agent (2026-12-18, all asked to me; branch `codex` 429758d, pushed, NOT merged)
- `sma campaign --agent codex` = built-in, same features as Claude (status line, login check, session error,
  usage-limit wait). **NEVER RUN**: the user has no Codex access. Written from openai/codex sources @951b67c
  (sparse clone: codex-rs/exec/src/exec_events.rs = JSON events, core/src/exec_policy.rs = rules,
  protocol/src/error.rs = usage-limit message, login/src/auth/storage_file.rs = auth symlink). The first real
  run must check: rules honoured with approval never, the real JSONL shape, the usage-limit text.
- Design: `codex exec --json --ephemeral --skip-git-repo-check --sandbox workspace-write -C DIR`; NO `--add-dir`
  (in Codex it adds WRITABLE roots). CODEX_HOME per campaign, outside DIR: `$SMA_WORK/codex-home/<name>-<sha8>/`
  (config.toml + rules/sma.rules rewritten each session, auth.json = symlink to the user's; Codex writes token
  refreshes through the symlink). Rules: `allow` = outside the sandbox only when EVERY segment is allowed
  (sma, cd, squeue/sacct | nvidia-smi/rocm-smi); AGENT_FORBIDDEN subcommands `forbidden`.
- Accepted weakness (user choice over a read-only sandbox): the agent's shell can write the record inside DIR
  (warned at start, documented). Same prompt for both agents (user choice: comparable results).
- Dataset: column `agent` (claude|codex|cmd) from the orchestrator.log line; old agent rows -> claude at the next
  add-study. Card row added in $SMA_WORK/dataset/README.md LOCALLY only, not pushed: add-study refreshes the
  card from HF first and would drop it -> push the card (when the user asks) before the next add-study.

## Public HF dataset (redesigned 2026-12-10, all asked to me)
- 2026-12-12/13: MI300A studies of ALL 8 dataset matrices published (user's settings: tol 1e-8, k=0, budget 50,
  --no-exclusive, claude-opus-5-5 effort medium = same as H100; 3 campaigns in parallel = 1 matrix at a time; expert
  AMD deck measured in a separate `--no-agent` campaign `mi300-<m>-expert` (as on H100; label "TRUST 1.9.9_beta");
  push per matrix). Driver script /lus/work/CT2B/cad18545/rbourgeois/hf-studies-mi300.sh (+ .log), campaigns
  $SMA_WORK/campaigns/mi300-<m>-<lib>. ~14 h wall, mostly Claude usage-limit pauses (sma waits for the reset and
  resumes; workers exit on idle, no node-hours lost). MI300A is 1.0-1.6x slower than H100 except
  trust_vef_P0P1_2514909 (MueLu 367 vs 75 ms). Agents beat the AMD expert by 1.6-5.1x.
- `sma dataset push` used the hf CLI `--include f1 f2 ...`, which huggingface_hub 1.x (Adastra python/3.12.1 = 1.14.0)
  rejects ("Got unexpected extra arguments"): since f2f42e4 push uses HfApi.upload_folder(allow_patterns,
  delete_patterns) in $SMA_HF_SETUP's env. Not yet re-checked on Jean Zay's older hub.
- Adastra HF token: user ran `hf auth login` (python/3.12.1) on 2026-12-12; it wrote ~/.cache/huggingface/token
  world-readable: chmod 600 it.
- A driver crash dropped a 3 GB `gpucore.<pid>` in the repo root (cwd of the worker): delete such files; never commit.
- `moletteremi/solver-market-agentic-database` (CC-BY-4.0), local copy `$SMA_WORK/dataset` (backup of the
  pre-2026-12-10 small files: `$SMA_WORK/dataset-backup-20261210/`). Matrices added by hand; results published with
  **`sma dataset add-study CAMPAIGN_DIR... [--expert DIR:RUN_ID --expert-label TEXT]` then `sma dataset push --yes
  --message M`** (sma/publish.py, docs/dataset.md "Publishing a study"). Designed so an agent publishes without
  thinking: add-study refreshes the small files from HF first (`--offline` skips), finds the matrix by sha256 (results
  may ONLY refer to dataset matrices), replaces rows of the same (matrix, gpu, lib, kind), prints the push command. push lists, asks y/N
  (`--yes`), deletes only run files of local studies gone locally + explicit `--delete PATH`. Still: push to HF only
  when the user asks. Old hand scripts `$SMA_WORK/dataset-tools-*.py` are obsolete.
- HF page = card (README.md, markdown: relative links work) + viewer (the .jsonl files, every column; a string is
  clickable ONLY if it is a full https URL; tiny floats are displayed as 0 -> true_relres stored as text "8.8e-09").
- results.jsonl columns: matrix, gpu (full name), lib, kind (agent|expert), expert_label, run, valid, failure_reason,
  solve_ms, setup_ms, iterations, true_relres (text), peak_mem_gib, speedup_vs_expert, deck (inline YAML),
  deck_file + reasoning (full `.../blob/main/...` URLs), tol, solves_per_setup, budget, agent_model, agent_effort,
  versions (journal `stack` filtered by the lib's deps), sma_commit, date. No `note`. Only runs measured by sma (the
  TRUST AmgX timing row was dropped). Failed runs kept.
- Run files `matrices/<m>/results/<gpu>/<lib>/runs/<run>.yaml` (expert: `.../<lib>/expert/<run>.yaml`) = comment
  header (result, versions, the config in the library's own input form for external code) + the sma deck, runnable as
  is. GPU folder from the GPU name (h100, mi250x).
- Card (README.md, by hand) = RAW DATA ONLY (user, 2026-12-10): header (license, viewer subsets), intro, column
  meanings, ONE SQL example (user, 2026-12-11): HF SQL Console, `FROM results`. `FROM 'hf://...'` FAILS in the
  console ("file system operations are disabled"): never put hf:// queries on the card. No matrix/results tables. DuckDB on login:
  `duckdb.connect(config={'extension_directory': <not HOME>})` (HOME quota full -> httpfs install fails).
- matrices.jsonl: `sma_decks` renamed `expert_decks` ({nvidia, amd}: full URL, `?`, or text e.g. AmgX not portable);
  files `matrices/<m>/expert_{nvidia,amd}.yaml` (were trust_*.yaml) must stay valid sma decks. origin = `TRUST 1.9.9_beta, <VDF|VEF> <P0|P0P1>, <test case>` only. Never in the tables:
  source file names, block hints, system_sha256 (info.json only), TRUST input decks.
- Upload token: hf() sets HF_HOME=~/.cache/huggingface (token there); a bare `hf` from $WORK needs
  `HF_TOKEN_PATH=$HOME/.cache/huggingface/token` (else 401). pip/hf downloads on login can hit transient proxy 500s.
- Pitfall (2026-12-10): before claiming a library ignores / does not support a parameter, grep its sources in
  `$SMA_WORK/share/sma/src/`. MueLu "half precision" IS a MueLu feature, read only by its Stratimikos adapter
  (Thyra_MueLuPreconditionerFactory_def.hpp:313), not by CreateTpetraPreconditioner (our driver re-implements it).
  Same for hypre: MGR/FSAI exist; a renderer that assumes BoomerAMG is our bug, not hypre's. Name the exact entry
  point and file:line when explaining.
- Pitfall: explain a design term (e.g. "run file") with a concrete example IN the question dialog: text written
  before AskUserQuestion may be hidden while it is open.
- Expert decks mirror TRUST's hand-tuned pressure solver per vendor (backend differs even when the solver does not:
  aijcusparse/cuda vs aijhipsparse/hip). Tolerance is NOT in the deck (campaign --tol). Host setup for sma
  (fieldsplit, PCHYPRE): runnable at k=0 only.
- What TRUST 1.9.9 `AMG GCP` builds (src/Kernel/Math/SolvSys/Solv_AMG.cpp): CUDA 1 rank -> BoomerAMG, CUDA >1 rank ->
  AmgX, ROCm -> BoomerAMG (gfx1100: kokkos backend); 2 blocks (VEF P0/P1) -> PCFIELDSPLIT additive, per block
  `pc_type hypre boomeramg strong_threshold 0.1` + `pc_mg_galerkin_mat_product_algorithm hypre`, rest = PETSc GPU defaults;
  1 block -> PMIS, ext+i, l1scaled-Jacobi, no_CF, threshold 0.3, `mat_type hypre`; CG falls back to GMRES on divergence;
  `TRUST_AMG` env overrides. Always cg + `ksp_norm_type unpreconditioned`. Tests that do NOT use AMG GCP: OpenMP_Iterateur
  (check_perf.sh runs `_BENCH_AmgX` native AmgX on NVIDIA -> "no sma equivalent, because AmgX is not portable";
  `_BENCH_PETSc` = `petsc gcp { precond boomeramg }` -> threshold 0.7 on AMD).
- Provenance of the TRUST matrices: `/lustre/fsn1/projects/rech/pri/ujq29su/trust-matrices/<case>/` (modified
  `*_MATRIX.data`, `*.out_err` with the exact `[AMG] Creating solver: ...` line, summary.tsv, ingest.sh, compare.py).
  `<test>_BENCH.data` = `<test>.data` with the fine Nombre_de_Noeuds uncommented (check_perf.sh); `_BENCH_AMD.data` decks
  are for AMD weak scaling only. DomainFlowLES: the saved matrix is problem pb_box (rtol 1e-6), same as BENCH_AMD.
  ColdLegMixing: only the BENCH matrix (2610241) is kept. P0 2592000 = OpenMP_Iterateur_BENCH (same as aij_2592000).
  trust_vdf_8000000 (sbaij_VDF_8000000.mtx + mat_rhs1.mtx): TRUST deck unknown.

## Spack on Adastra (learned the hard way, 2026-12-01)
- cray-mpich external: declare `dependencies: [{id: cray-pmi}, {id: libfabric}]` (+ `id:` on those externals),
  else MPI tests fail to link (libfabric.so.1 not found). See adastra.md.
- GTL (Cray MPICH GPU transport, libmpi_gtl_hsa): needed in the PROCESS when MPICH_GPU_SUPPORT_ENABLED=1, else
  MPI_Init aborts "GPU_SUPPORT_ENABLED is requested, but GTL library is not linked". Only Cray cc/CC add it;
  spack and the driver CMake use mpicc/mpicxx -> profiles export LDFLAGS=$PE_MPICH_GTL_DIR_amd_<arch>
  $PE_MPICH_GTL_LIBS_amd_<arch> + rpath, read by CMake for the drivers (spack clears LDFLAGS). Check with ldd.
- hypre 3 on GPU: spack REQUIRES +umpire (CUDA and ROCm); hypre headers include umpire/config.hpp (+camp).
  PETSc's HIP sources including hypre are compiled by hipcc OUTSIDE spack's wrapper -> 'umpire/config.hpp'
  not found. Overlay petsc recipe passes --with-hypre-include=[hypre,umpire,camp] when ^hypre+umpire.
- PETSc configure on Adastra login (no GPU): BLAS index check correct (32-bit). Its "MPI not configured
  with GPU support" message = link test of MPICH yaksa HIP symbol, absent in Cray MPICH (GTL instead); only
  affects PETSc's CI test options. At runtime use_gpu_aware_mpi defaults TRUE and is checked at device init.
- PETSc's configure tries `srun -n 1` for MPI tests on login: fails harmlessly (MPIEXEC=/usr/bin/srun).

## Running it (since review-fixes)
- Every shell: `export SBATCH_ACCOUNT=trt@h100` FIRST (no account in the repo any more), then
  `source machines/jean-zay/env.sh` from the repo root.
- Machine profile = `machines/jean-zay/{env.sh,packages.yaml.in,cpu.slurm,gpu.slurm}`; every job goes through
  `sma/slurm.py` (`--job-name`, logs `$SMA_WORK/logs/%x-%j.out`). Commands: `sma prepare MATRIX --out DIR`
  (CPU job, waits), `sma build [--drivers]` (CPU concretize job + GPU install job), `sma campaign ...`,
  `sma dataset get NAME` (+ add-study / push since 2026-12-10, see "Public HF dataset"; get replaces the
  manual hf download + prepare and checks sha256).
- compil_h100 is ALWAYS full: never use it (user, 2026-12-02); `machines/jean-zay/cpu.slurm` is a shared H100 job.
  GPU nodes are offline: since 2026-12-03 plain `sma build` handles it (bootstrap + fetch on login, concretize
  in cpu.slurm, install in gpu.slurm); no more hand-made sbatch one-liner.
- If a worker hits its `--time` while requests are pending (e.g. a driver hang), `sma run` stays blocked on them:
  `sma worker start --campaign DIR --time ...` again and it picks up the queue (hung run reported "timed out after
  ~930 s", later ones run normally).
- PETSc GAMG with aijcusparse on H100 can hang at random (driver at 100% GPU, no stderr, killed after ~930 s), on
  different nodes and matrices; aijkokkos did not: prefer `mat_type: aijkokkos` for H100 GAMG decks.
- PCHYPRE relax names: `relax_type_all Jacobi` is hypre type 0 = host-only (sma refuses the deck on GPU); type 7
  (GPU weighted Jacobi) has no PETSc name; on GPU use `l1scaled-Jacobi` (18): its `relax_weight` w acts like Jacobi
  weight w/2 on zero-row-sum rows (l1 norm ~ 2*diag). `SpMVUseVendor` exists only in native hypre decks.
- Example decks with a split need the unpreconditioned norm (`TwoNorm: 1` / `ksp_norm_type: unpreconditioned`),
  else the library stops on the preconditioned norm before the true residual meets tol.
- Branch `agent-tools` (2026-12-01): `sma prepare` projects an incompatible b on a singular A (constant left+right
  null space) by default, loud WARNING, original kept as `b.orig.vec` (`--no-project-rhs` to keep b): re-prepare
  old singular systems into a NEW dir. Agent tools `sma derive / runs / show / log` replace sed/python one-liners;
  residual history of the warm-up solve is always in result.json; PETSc `log_view` now times GPU events.
- State dir `SMA_WORK=$WORK/sma-work`: `spack/` (v1.2.2), `spack-user/` (spack config+cache, NOT in HOME),
  `env/` (rendered spack env + `build_log.md`), `install/`, `view/`, `bin/` (drivers), `data/` (converted
  systems), `logs/` (job outputs + `watch.sh`). Build stage: `$SCRATCH/sma-stage`.

## Decisions (2026-11-26, all asked to me)
- GPU only, portable libs: Trilinos 17.3.0 (Tpetra + MueLu + Belos, `+cusparse`; **Epetra is deprecated,
  never use it**), hypre 3.2.1, PETSc 3.26.1 (+kokkos). Kokkos/KK 5.2.2. Pin true upstream latest.
- Toolchain on Jean Zay H100: `arch/h100 gcc/13.3.0 cuda/12.8.0 openmpi/4.1.6-cuda cmake/3.31.4`.
- Each lib uses its own Krylov. Decks = YAML with the library's own parameter names; only keys present are set.
- Objective = runtime: cost = (t_setup + k t_solve)/k, k = solves per setup, k=0 -> t_solve only.
  Convergence = TRUE relative residual recomputed by the driver. Memory = peak GPU mem (constraint only).
- Persistent driver servers: matrix read + uploaded once, many configs. Own binary CSR format.
- Cluster: orchestrator + agent on login, worker = sbatch on exclusive H100 node fed by a Lustre queue.
  The worker must die when the agent stops (STOP file + scancel + idle timeout + walltime).
- Agents via CLI adapters (`claude -p` or any CLI agent). Budget enforced by `sma run` (needs `--why`).
- Expert decks live in `bench/` of the same repo (public info, we trust the agent). Matrices: public HF dataset.
- The agent does NOT edit the build: it writes proposals in `suggestions.md`; we implement them (recipe converges).
- Always build Trilinos `+float` (MueLu "half precision" is then a per-deck option the agent may choose).
- Measurement: 1 warm-up, then S setups + N solves on the last setup, no reload; k=0 -> 1+10, k>0 -> 5+10; median.
- Every documented parameter is exposed: hypre setter tables generated from the installed headers; catalogues
  from the libraries themselves (`sma params`); sources + user guides of the built versions in
  `$SMA_WORK/share/sma/src/`. MueLu parameter descriptions come from its `doc/UsersGuide/masterList.xml`.
- GPU only (`sma/gpu_support.yaml`, every rule cites a doc quote or source file:line): host-only values refused
  (not charged); coarsest-level solve exempt (host direct solve OR GPU smoother both allowed); host setup options
  refused when setup is not measured (k=0) [REVERSED 2026-11-27: allowed at k=0, refused at k>0]; "ruled out" = clearly bad on GPU (MueLu unsmoothed aggregation,
  MT Gauss-Seidel), with our runs as evidence. No runtime host/device-traffic check. No reordering (RCM): the
  application solves in its own ordering. Anti-cheat dropped entirely (no deny on bench/, no anonymization).
- Phase 2 `sma campaign`: `claude -p` (model = CLI option, default = account default), dontAsk + generated
  `.claude/settings.json`, `--setting-sources ""`; relaunch until DONE / budget / 2 sessions without a run;
  worker on demand (idle 10 min); final index.md + report.png/md (every config linked) + best.yaml.
- Agent shell loops: `sma shell 'SCRIPT'` under bwrap (writable only decks/ + work/). Claude Code's own
  sandbox needs socat, absent on Jean Zay. Claude Code path rules: only Read(...) and Edit(...) count
  (Glob/Grep/Write rules are ignored); allow the directory itself too for Grep roots.

## Decisions (2026-11-27, after the hands-on + blind agent campaigns; all asked to me)
- Old aij_2592000 campaigns (test-, agent-, diag-) DELETED for blind tests. New: `campaigns/hands-aij2592000`
  (Claude by hand, 32 runs) and `campaigns/agent2-aij2592000` (blind `sma campaign`, 28 runs, $1.83): both
  plateau 22.3-23.6 ms (MueLu SA + Cheb(1) + KLU2). `campaigns/validate-changes`: checks of the fixes below.
- MueLu "half precision": implemented IN THE DRIVER (float A via convert<float>, MueLu<float> hierarchy,
  HalfPrecOp double<->float wrapper), like the Stratimikos adapter; no Stratimikos/Thyra build. Before, the
  key was a silent no-op (CreateTpetraPreconditioner ignores it). Check: 19.3 ms vs 22.4 ms at 22 its.
- Hierarchy visible: result.json level_rows/level_nnz (all 3 libs), run output `hierarchy`, and
  `runs/<id>/lib.log` = library output of that run (dispatcher captures non-protocol stdout + stderr).
- Agent shell: widen allow rules only (no hook): read-only cmds (cd cat grep sort diff ...) chainable;
  read roots + repo passed with --add-dir (else `cd <outside dir>; ...` is refused); loops/sed/python only
  in `sma shell`. Claude Code cannot allow `for` loops by prefix rule (tested). Bash(cat:*) can still
  read any path (accepted).
- Ruled-out -> `do_not_try` list in gpu_support.yaml, NO justification shown (evidence removed from the
  repo: it leaked our results). Added hypre AggInterpType 6 (host-routine crash with AggNumLevels 1).
- GPU-only rule restated: explore only GPU options, EXCEPT setup when it does not matter. Host setup is now
  ALLOWED at k=0 and REFUSED at k>0 (reverses 2026-11-26), defaults included: MueLu's default
  "aggregation: coloring algorithm" = serial colors on the host (COLORING_D2_SERIAL) -> k>0 decks must pick
  default / vertex based / net based bit set / mis2 ... `params` hides host-only + do-not-try values (--all).
- Half precision = preconditioner only (float hierarchy); Krylov + true residual stay double. The
  double<->float copies (Tpetra copyConvert) run on the device.
- Catalogue (sma/srcscan.py, `sma catalog --parse-only` rebuilds without GPU): string values from the
  MueLu user guide tables + values the sources compare to; declared keys nobody reads flagged NO EFFECT
  (e.g. "aggregation: phase 1 algorithm" in 17.3: MIS2 is "aggregation: coloring algorithm"); keys read but
  not declared listed as `source-only`.

## Blocks / fieldsplit (2026-11-29/30, all asked to me; branch `blocks`)
- sma must stay APPLICATION-AGNOSTIC (TRUST is only the first app): no app names/logic in sma code. The analysis names
  detected blocks b0, b1, ...; decks carry `split: {name: [start, end)}` and the agent names blocks as it likes.
  App-specific mapping (e.g. TRUST's P0/P1) belongs to the validation step and these notes.
- Detection (`analysis.json` -> `blocks`): change points of per-row features (nnz/row, log|diag|, row sum), gain vs the
  whole variance, min block 2% of rows. Boundaries are APPROXIMATE (VEF P0/P1: 9027 vs true 9000; 2332825 vs 2332800):
  the agent reads the +-32-row zoom and checks with `sma split-stats SYSTEM --at ROWS`. Cross-block coupling is
  info only, never a filter (VEF P0/P1 is strongly coupled on small meshes: 42% of off-diagonals).
- Deck keys: PETSc = native `pc_type: fieldsplit` + `fieldsplit_<name>_*` (driver sets one strided IS per name);
  hypre = `blocks: {name: {precond_params}}` (additive block-Jacobi, one BoomerAMG per block, offset vector views);
  MueLu = Teko via Stratimikos ("Inverse Type" + "Inverse Factory Library", entries "Type: MueLu").
- PETSc fieldsplit (MatCreateSubMatrix) and PCHYPRE (MatConvert_AIJ_HYPRE COO from host) are HOST SETUP steps:
  allowed at k=0, refused at k>0.
- PETSc block PCs (fieldsplit, bjacobi, asm) build their sub-solvers lazily in KSPSetUpOnBlocks inside the first
  KSPSolve: the driver calls KSPSetUpOnBlocks inside the setup timer (else setup reads ~0 and the first solve pays it).
- MueLu 17.3 refuses MIS2 aggregation unless "aggregation: symmetrize graph after dropping" is set (e.g. strong wins).
- PETSc `-help` prints 3 line formats: `-name <v>: doc` (types), `-name: <v>: doc` (numbers), `-name: <v> doc`
  (enums/bools). The catalogue parser missed the 3rd until 2026-11-30 (545 -> 1159 options).
- Tests: `pytest` from `pip install --target $SMA_WORK/pylib` (PYTHONPATH set by env.sh: source it first).
  GPU smoke system: `$SMA_WORK/data/jel_bous_coarse_P0P1` (11,499 rows, TRUST JEL_bous 4x4x26, split at 9000;
  not in git/HF). After an analysis change: re-analyze in a CPU job, then put the new analysis in the dataset's
  `matrices/<name>/info.json` (`analysis`) by hand (no refresh command since 2026-12-04).
- After rebuilding a driver, restart the worker (servers are long-lived and keep the old binary).
- Driver hygiene (2026-11-30): the dispatcher restarts a driver after ANY library error (a PETSc error or a device
  OOM left state that hung the next run 930 s, leaked GPU memory, or gave `invalid device ordinal`).
- Invalid combinations are refused free (status `invalid` in gpu.py, evidence in gpu_support.yaml): MueLu MIS2
  without a symmetrized graph; PETSc `pc_gamg_prolongator_filter` with aijkokkos (PETSc 3.26.1 crash in
  MatEliminateZeros -> MatAssemblyEnd_SeqAIJKokkos; aijcusparse works). Add new ones the same way.
- PETSc driver: `-log_view` is honoured per run (PetscLogDefaultBegin + PetscLogView into lib.log, then restart);
  `-mat_*` options (e.g. mat_cusparse_spmv_alg) need MatSetFromOptions on a FRESH matrix (they keep their last
  value as default, so never on the cached one).
- `sma campaign` worker idle timeout = 600 s: a new worker job starting mid-campaign just means the agent thought
  >10 min between runs (worker log ends with "idle for 600.0 s: exiting").

## Spack on Jean Zay (learned the hard way)
- BUILD the GPU libs ON AN H100 NODE (`machines/jean-zay/build_libs_gpu.slurm`): configure test programs linking CUDA
  cannot run on compil_h100 (no libcuda) -> PETSc silently assumed 64-bit BLAS indices -> GAMG crash in LAPACKgeqrf.
  compil_h100 only for concretize + source download (GPU nodes are offline: sources must be in the spack cache).
- spack-built OpenBLAS 0.3.33 .so had a misaligned LOAD segment (glibc refuses it): BLAS = netlib-lapack.
- Installed drivers need RPATH (`CMAKE_INSTALL_RPATH_USE_LINK_PATH=ON`), and a clean CMake build dir after any env
  rebuild (cached HYPRE_DIR/Trilinos_DIR point to old hashes). Linking Kokkos on a GPU-less node needs the libcuda stub.
- Teko on Trilinos 17: `+thyra +stratimikos +teko +anasazi` (none deprecated). The builtin recipe still has pre-17
  conflicts (`+teko` needs `+epetraext` / `+ml`): the overlay drops them by filtering
  `_directives_to_be_executed["conflicts"]` partials (their `when` is stored as a tuple). Check with `spack python`.
- PETSc `+hypre` reuses the env's hypre (PCHYPRE on device matrices picks GPU defaults: PMIS, ext+i, l1-Jacobi 18).
- Overnight jobs can sit PENDING for hours even on compil_h100 (2026-11-29: 22:38 -> 07:11): record
  `squeue -o %R` at submit and tell the user early instead of waiting silently.
- Never concretize/build on login: target differs (login = cascadelake, compil_h100/H100 nodes = sapphirerapids) and module paths may differ.
- Spack does NOT expand env variables in external `prefix`/`compilers` paths: `sma build` (step concretize)
  writes real paths (from the loaded modules) into `$SMA_WORK/env/packages.yaml`.
- A manually declared gcc external needs `extra_attributes: compilers: {c, cxx, fortran}` (else `SPACK_CC=None`,
  "C compiler cannot create executables").
- `SPACK_PYTHON=/usr/bin/python3`: the `python/3.11.5` module (arch/h100) lacks `os.O_PATH` -> spack 1.2 crashes.
- Trilinos 17 removed Epetra/AztecOO/ML/Ifpack/Amesos: naming `~epetra` etc. silently pins trilinos@:16.
- builtin petsc recipe requires `kokkos+cuda_lambda`, which no longer exists in Kokkos 5: overlay fixes it.
- `build_libs.slurm` must stop if concretize fails (otherwise `spack install` reuses an old spack.lock).
- One `spack/spack.yaml.in` for all machines (2026-12-03): GPU variants are placeholders filled from
  `BACKEND_SPECS` in `sma/spackenv.py`; machine-only settings (externals, providers, `require: target=...`) go in
  `machines/<m>/packages.yaml.in`. Placeholders inside YAML comments get substituted too: never write `@X@` in a comment.
- builtin kokkos-kernels recipe turns ETI for CUDA OFF unless `+execspace_cuda +memspace_cudaspace`; its TPL
  variants show False even when KK's CMake enables cuBLAS/cuSPARSE by default: name the TPLs explicitly.
- Concretize works offline on an H100 node when the sources are already in the spack source cache.
- PETSc overlay carries `kokkos-sync-host-fence.patch` (unconditional fence in KokkosDualViewSyncHost = one
  cudaStreamSynchronize per MatGetRow on aijkokkos). Re-check it when bumping PETSc (drop it if upstream fixed it).
- PETSc driver: never attach the transpose null space (KSPSolve would duplicate+project the RHS of every inner
  smoother solve); the driver projects b itself in the timed region.

## Profiling a driver (nsys)
- Put nsys in `SMA_DRIVER_LAUNCHER` before `sma worker start` (the worker captures it):
  `srun ... $CUDA_HOME/bin/nsys profile --trace=cuda,nvtx --sample=none --duration=200 --kill=none -o $SCRATCH/x`.
  The driver is a persistent server step, so the report is written only when collection stops: use `--duration`
  and a long `--idle-timeout` (e.g. 1500) so the worker does not kill nsys while it flushes; then `sma worker stop`.
- First look: `-log_view` and compare a parent event (KSPSolve, PCApply) with the sum of its children: a big gap
  = un-instrumented host overhead. Then CUDA API counts (`nsys stats --report cuda_api_sum`), a per-second
  histogram of syncs/kernels from the sqlite, and CPU sampling (above) for the host call stacks.

## Testing conventions
- Small work on login is OK (pytest, small matrices); analysis/conversion of big matrices in a CPU job (the `--eigs`
  Lanczos on a 52k matrix took 9 min).
- Test matrices: `$WORK/aij_51840.mtx` (dev), `$WORK/aij_2592000.mtx` (first real target), rhs = ones.
  aij_51840: SPD-like, M-matrix pattern, 98.9% zero row sums, cond(D^-1/2 A D^-1/2) ~ 2.8e4 -> CG + AMG.
- Skills repo: other sessions push here too -> `git pull --rebase` before committing, never reset.
- Job watcher: `$SMA_WORK/logs/watch.sh JOBID LOG` (sacct state + grep `==> Error` / `[x] ... failed`); run in background.

## First campaign (2026-11-26): aij_2592000, rhs=1, tol 1e-8 true residual, 1 H100 (non-exclusive), k=0
- Claude in this session acted as the agent (phase 2 orchestrator not built yet): 65/100 configs, stopped on purpose.
  Campaign dir `$SMA_WORK/campaigns/test-aij2592000` (journal.jsonl, reasoning.md, decks/).
- Matrix: 2D 5-point pressure Poisson (SPD, M-matrix). Best: MueLu SA + Chebyshev(1) + KLU2 coarse (<=2000) + CG,
  22 its, ~23 ms/solve. hypre best 36.5 ms (PMIS, ext+i, Pmax 4, Jacobi w 0.9; GPU defaults 46.6).
  GAMG best 43.2 ms (defaults 47.1). MueLu default smoother (sym GS) = 4.15 s: never on GPU.
- Lessons: cheapest smoother wins (latency-bound cycles); SA prolongator smoothing essential; GAMG needs tiny coarse
  grids (host LU), MueLu likes 2000-row KLU2; hypre AggNumLevels 1 + AggInterpType 6 segfaults on GPU (host routine),
  AggInterpType 8 works; one-sided smoothing breaks CG; MueLu rejects pg for symmetric problems.
- Noise on a non-exclusive node is ±3-5%: final rankings need --exclusive and more repeats.
- Next lever proposed: half-precision MueLu hierarchy (needs Trilinos +float rebuild) -> user decision.

## First agent campaign (2026-11-26): same system, Claude CLI default model (claude-opus-5-5), exclusive H100
- `$SMA_WORK/campaigns/agent-aij2592000`: stopped itself after 38/100 (DONE: plateau = noise), 25.7 min, $2.5,
  16 min exclusive node (~1.1 GPU h, 4 GPUs billed) + 8 min queue. Best 22.7 ms = same as manual, reached in 10 runs.
- Exclusive node spread 0.3% (shared ±3-5%); remaining 22/23-iteration jitter = non-deterministic GPU aggregation.
- PETSc GAMG baseline 32.6 ms on exclusive node (43 ms on shared node by hand).
- Agent used: run+why, params --grep/--section, params --gpu, analysis.json. Unused: sources, web docs.
  It missed "half precision" (now: prompt says search the catalogue first). Proposed RCM (bandwidth 1.35M).
- GitHub ssh push from login sometimes times out: retry (`timeout 90 git push`).

## TRUST-criterion campaign (2026-11-27): trust_vef_P0_2592000, PETSc + hypre only, tol 5e-4, k=0, shared H100
- Goal: beat TRUST's own solver on tests/GPU/OpenMP_Iterateur (TRUST has no MueLu -> `--libs petsc,hypre`).
- TRUST criterion = `gcp rtol 5e-4`, unpreconditioned norm, relative to the initial residual
  (Solv_Petsc.cpp: KSP_NORM_UNPRECONDITIONED + KSPConvergedDefaultSetUIRNorm). With x0=0 this equals sma `--tol 5e-4`.
- Matrix fetched fresh from HF (no sma tool for it; user: the agent can figure it out): on login
  `module load pytorch-gpu/py3/2.8.0; HF_HOME=~/.cache/huggingface hf download moletteremi/solver-market-agentic-database
  --repo-type dataset --include "matrices/<name>/*" --local-dir DIR`, then gunzip A.mtx.gz + prepare (now: `sma dataset get NAME`).
  sha256 of A.csr/b.vec matched info.json both directly and after re-preparing from the .mtx.
  If `hf download` fails with a xet CAS error: `HF_HUB_DISABLE_XET=1`. Publishing: `sma dataset add-study` + `push`, only when the user asks
  (see "Public HF dataset").
- Run it detached: `tmux new -d -s NAME "...; sma campaign ... | tee LOG"`.
- `$SMA_WORK/campaigns/trust-petsc-hypre-P0_2592000`: agent stopped after 42/100 (DONE: plateau), ~22 min.
  Best PETSc CG + GAMG agg: 13.6 ms, 8 its (threshold 0.01, MIS min-degree ordering, Jacobi-Chebyshev degree 1,
  degree 2 on the fine level `mg_levels_4_ksp_max_it 2`, coarse <=1000 eq solved by 4 Chebyshev its, aijcusparse).
  Uses 23.8 GB GPU mem, setup ~4 s. hypre best 26 ms (GPU defaults). Earlier MueLu half precision: 9.5 ms at 5e-4.
- Validated inside TRUST v1.9.8 (exclusive H100, OpenMP_Iterateur_BENCH_PETSc, solver time per step):
  boomeramg 32.6 ms (13.7 its) / TRUST sa-amg defaults 12.1 ms (5.9 its) / sa-amg + sma options in `cli { }` 10.4 ms (7 its).
  Most of the gain is boomeramg -> sa-amg; sma tuning adds -15%. All options known to TRUST's PETSc ("no unused options").
- Pushed as TRUST branch `rbs/bench-petsc-tuned-gamg` (gitlab.com, .data only). Dataset published with the campaign
  (new leaderboard row k=0 tol=5e-4; results removed from the dataset 2026-12-04). Validation + nsys dirs: `/lustre/fsn1/projects/rech/pri/ujq29su/trust-gamg-validate/`.
- nsys (exclusive H100, v1.9.8, 10 steps; `trust-gamg-validate/nsys_{boomeramg,gamg}/`): median solve call 34.1 -> 9.95 ms,
  first call (setup) 8.6 -> 5.0 s, kernel launches 40k -> 12k. boomeramg time is cuSPARSE SpMV (~52%) + hypre vector
  kernels; tuned GAMG's top kernel is a CUB radix sort in the one-time setup.

- 2026-12-03: `sma-tools` alias REMOVED (only `sma`); sma/tools.py split into derive.py / runview.py / logdigest.py.
