# Building on Windows

Native MSVC build of NInfer V100X2. Targets `sm_70` with CUDA 12.8, one build tree per media
configuration. This document records the settings that were actually required on the porting host,
including the ones that are environment-specific.

## 1. Entry points

```bat
scripts\windows\configure-novcvars.cmd          :: write build-win (media stubbed)
scripts\windows\build-novcvars.cmd              :: full incremental build, -j2
scripts\windows\build-novcvars.cmd -j2 ninfer_ops   :: one target

scripts\windows\fetch_cuda_toolkit.py           :: portable CUDA 12.8 into _toolchain
scripts\windows\fetch-media-deps.cmd            :: FFmpeg 8.1 + OpenBLAS + libcurl into _toolchain\media
scripts\windows\configure-media.cmd             :: write build-win-media (media enabled)
scripts\windows\build.cmd ninfer ninfer-serve   :: build that tree
```

`configure.cmd` / `build.cmd` are the vcvars-based variants and only work on hosts where
`vcvars64.bat` can run; see §3 for why they fail on the porting host.

Both novcvars scripts take the toolchain from, in order:

| Root | Variable | Default |
|---|---|---|
| CUDA 12.8 + CUTLASS | `NINFER_TOOLCHAIN_ROOT` | `%ROOT%\_toolchain`, else `..\NInfer-V100-Duo-win\_toolchain` |
| cmake / ninja / python venv | `NINFER_TOOLS_ROOT` | `%ROOT%\.tools`, else `..\NInfer-V100-Duo-win\.tools` |

The sibling checkout is read in place through a plain path string — **do not** point these roots at a
junction or symlink. When the roots resolve through a link, nvcc fails to create its output files
(`Could not open output file`) and cmake fails to create its build tree, even though the same
binaries work when invoked from their real path.

Overridable: `NINFER_MSVC_VER` (default `14.38.33130`), `NINFER_SDK_VER` (default `10.0.19041.0`),
`NINFER_BUILD_DIR`, `NINFER_BUILD_JOBS` (default 2), `NINFER_CMAKE`.

## 2. What the configure step produces

```bat
cmake -S . -B build-win -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_CUDA_ARCHITECTURES=70 ^
  -DCMAKE_CUDA_COMPILER=<toolchain>\cuda-12.8\bin\nvcc.exe ^
  -DCUDAToolkit_ROOT=<toolchain>\cuda-12.8 ^
  -DNINFER_STUB_MEDIA=ON ^
  -DFETCHCONTENT_SOURCE_DIR_CUTLASS=<toolchain>\cutlass
```

`NINFER_STUB_MEDIA=ON` removes the FFmpeg and libcurl dependencies: image and video input throw at
runtime instead of decoding, libcurl URL acquisition throws as well, and external Vision cannot be
configured at all. That keeps the whole
product link graph buildable without a media toolchain. The media-enabled scripts pass
`-DOPENBLAS_ROOT` from the fetched prebuilt OpenBLAS (LP64 x64), so the CPU vision tower links a
real BLAS instead of the portable fallback; the stub tree keeps the fallback. The media configure
enables `BUILD_TESTING=ON` so CI can build the CPU-only smoke subset; normal builds still target
only `ninfer` and `ninfer-serve`.
`-DFETCHCONTENT_SOURCE_DIR_CUTLASS` points CUTLASS at a pre-cloned checkout; without it,
configure clones CUTLASS over the network.

## 3. Host constraints that shaped the scripts

**`reg.exe` is on the program blacklist.** `vcvars64.bat` reads the VS and SDK locations from the
registry, so it cannot run. Its entire output is `PATH` / `INCLUDE` / `LIB` / `TMP`, which the
scripts set directly. The sandbox policy that blacklists `reg.exe` is independent of the tool
sandbox; a shell with full permissions does not lift it.

**cmake 3.31.6 cannot create its build tree here.** It fails with

```
CMake Error: Unable to (re)create the private pkgRedirects directory: .../CMakeFiles/pkgRedirects
```

cmake 3.30.5 configures the same tree cleanly, so `_toolchain\cmake-3.30\bin\cmake.exe` is the
default when present. Note that `venv\Scripts\cmake.exe` is a python launcher, not the compiler
driver; the native binary it wraps lives at
`venv\Lib\site-packages\cmake\data\bin\cmake.exe`.

**Compiler children run at low integrity.** Windows gives a new directory the integrity level of
its parent, so a build tree created under a medium-integrity checkout stays medium and the
low-integrity compiler children cannot write into it. nvcc then reports

```
nvcc fatal : Could not open output file '<tmp>/tmpxft_0000xxxx_00000000'
```

Both scripts therefore run `icacls <dir> /setintegritylevel (OI)(CI)low` on the build tree and on
its `-tmp` directory as soon as those exist. This is the single most confusing failure on this host:
the file cannot be created, yet any shell can write to the directory by hand.

**`-j2` is the measured ceiling.** `-j4` has twice driven this machine into an Infinity-Fabric WHEA
storm that ended in a hard reset with no BugCheck. The default stays at 2; raising it is a hardware
decision, not a build one.

## 4. Portability changes this port needed

| Area | Change |
|---|---|
| Artifact reader | `CreateFileW` + `CreateFileMappingW`/`MapViewOfFile` plus positional `ReadFile`/`GetOverlappedResult` on a `FILE_FLAG_OVERLAPPED` handle, replacing `open`/`mmap`/`pread`. Paths render as UTF-8 for diagnostics. |
| Host KV archive | `VirtualAlloc`/`VirtualFree` in place of anonymous `mmap`. |
| Terminal detection | `_isatty(_fileno(stderr))` instead of `isatty(STDERR_FILENO)`. |
| Timestamps | `localtime_s(&tm, &t)` — MSVC reverses the POSIX argument order. |
| Process id | `_getpid`. |
| utf8proc | `UTF8PROC_STATIC=1`, otherwise the vendored header declares `dllimport` and the definition is rejected with C2491. |
| BLAS | Optional. The media-enabled build links the fetched prebuilt OpenBLAS (LP64 x64) for `sgemm_`; its DLLs are staged next to the executables and packaged. When `find_package(BLAS)` misses, `src/ops/host/sgemm_fallback.cpp` provides a single-threaded fallback (correct, much slower) so stub trees still build. |
| Media | `decode_stub_win.cpp` / `acquire_stub_win.cpp` under `NINFER_STUB_MEDIA`. |
| External Vision | `external_vision_stub.cpp` under `NINFER_STUB_MEDIA`; `serve/external_vision.cpp` includes `<curl/curl.h>` unconditionally, so the stub keeps `external_vision_endpoint`/`describe_image` in the serving link graph. An empty `--vision-api-base-url` still returns an empty endpoint, which is the "external Vision disabled" signal `GenerationService` tests; setting the flag in a stub build fails at startup rather than silently degrading. |
| Source charset | `/utf-8` for every language, not only tests. MSVC reads sources as the ANSI code page, which spams C4819 and, in `gqa_attention_volta_splitd.cu`, turns a Chinese comment line into invalid tokens ("expected an expression"). All 717 sources under `src`/`include`/`apps` verify as UTF-8. |
| NVTX v3 | `<cstdlib>` before `nvtx3/nvToolsExt.h` in `core/nvtx.h` and `core/nvtx_range.h`; the v3 init path calls `_wgetenv`, which MSVC declares in `<cstdlib>`. Without it, `ops/wrapper/sparse_moe.cpp` fails with C3861. |
| `M_LOG2E` | The MSVC CRT only declares it under `_USE_MATH_DEFINES`; `gqa_attention_volta_splitd.cu` defines the same value itself. |
| Plan move operations | `targets/qwen3_6/impl/runtime/api_impl.h` spells out the four plan types' move constructor and move assignment. MSVC does not emit an out-of-line defaulted specialization the defining translation unit never odr-uses, so `= default` leaves them undefined at link time; GCC emits weak definitions and hides the problem. |
| CuTe conformance | `ops/launcher/gqa_attention_volta_splitd.cu` compiles with `-Xcompiler=/permissive`. Its layout helpers are accepted by GCC but rejected by MSVC's conforming two-phase lookup ("Layout: template argument for template parameter T must be a type"). Scoped to that one file. |
| Host memory admission | `check_host_memory` uses `GlobalMemoryStatusEx().ullAvailPhys` instead of `/proc/meminfo`'s `MemAvailable`; the 1 GiB headroom threshold is unchanged. |
| Vision preprocessing | `media/decode/vision_patches.cpp` now backs `smart_resize_image`/`smart_resize_video`, `resize_bicubic` and `write_vision_patch_pair` for the Qwen3.6 and Qwen4 frontends. It has no FFmpeg dependency and is compiled into the stub-media decode library as well. |
| WebP probe | Upstream's optional libwebp probe runs behind `find_package(PkgConfig QUIET)`: the Windows media path resolves FFmpeg/libcurl through `find_package(FFMPEG)`/`find_package(CURL)`, not pkg-config. |
| Host test binary16 | MSVC 14.38 lacks the C++23 `_Float16` type used by the new host test oracles. `tests/ops/op_tester.h` defines a two-byte `HostFloat16` with IEEE binary16 round-to-nearest-even conversions and aliases `_Float16` only under MSVC; GCC/Clang keep the native type. |
| Ngram hash test | `tests/ops/test_ngram_hash.cpp` evaluates exact unsigned 64-bit products per the Op contract instead of `__int128`. |
| Selected attention `fmax` | `gqa_attention_selected.cu` casts the double partial maximum to `Acc` before `fmax`; mixed float/double operands otherwise select the host `std::fmax` template inside device code on MSVC/nvcc. |
| Qwen4 verifier spin | `text_decoder.cpp` treats `_M_X64` like `__x86_64__` for `_mm_pause()`, preserving the wait-loop hint under MSVC. |

## 5. Smoke test

```bat
scripts\windows\smoke.cmd          :: usage banner + host-only test subset
scripts\windows\smoke.cmd --gpu    :: additionally enumerates the devices
```

Three stages, each fatal, exit code = number of failed stages:

1. `ninfer.exe` with no arguments must print its usage banner **and** exit non-zero. That single
   check proves the binary starts, the static cudart and MSVC runtime imports resolve on the host,
   and the argument path rejects an empty request. The executable also imports `nvcuda.dll`
   through the artifact materializer, so a host without the NVIDIA driver cannot even print the
   banner; on such a machine the stage reports `skipped` instead of failing. Machines with a card
   installed always run the real check.
2. A host-only test subset through ctest: `public_api`, `artifact_reader`, `tensor_slice`,
   `kv_capacity`, `request_log`, `runtime_mechanisms`, `admission_policy`, `host_vision`. Each of
   these touches neither a GPU nor an artifact, so the result is meaningful on a machine whose
   cards are busy. `host_vision` exercises the CPU Vision tower (the OpenBLAS link in the media
   build, or the portable `sgemm_` fallback in stub trees). `sharded_materialization` is excluded:
   it imports the CUDA driver and only skips without a `.ninfer` artifact and a second device.
3. `--gpu` only: `ninfer_device_test`, which enumerates devices without allocating.

The script sets `TMP`/`TEMP` into the build tree and drops that directory to low integrity. Skip
that step and the artifact tests fail with `failed to write artifact fixture` while
`ninfer_request_log_test` dies with 0xC0000409 — both are the unwritable temp directory, not a
product defect.

## 6. Verified state

The `build-windows` job on `windows-2022` is media enabled (`NINFER_STUB_MEDIA=OFF`), `sm_70`,
portable CUDA 12.8. It configures, compiles and links `ninfer` and `ninfer-serve`, builds the
CPU-only host test subset, runs `scripts\windows\smoke.cmd` on the GPU-less runner (where the
usage-banner stage reports `skipped` because `nvcuda.dll` is absent, and the host subset must
pass), stages FFmpeg/libcurl/OpenBLAS DLLs, packages the release archive, and verifies the
archive round-trip. No GPU execution or numerical check runs in CI.

Earlier stub-media host verification with MSVC 14.38 / CUDA 12.8 / Windows SDK 10.0.19041 in
`build-win-32` produced `ninfer.exe` and `ninfer-serve.exe` plus the full host test suite, and
`scripts\windows\smoke.cmd` passed (usage banner, 9 host tests with 8 passing and 1 skipped by
design, plus `--gpu` device enumeration). Nothing has been executed on a GPU yet: load, decode,
prefill, serving, TP2/TP4 collectives and the vision path remain unverified on Windows.

Notes on the build itself:

- `BUILD_TESTING` ends up `ON` even though this tree defaults it to `OFF`: CUTLASS's
  `FetchContent_MakeAvailable` pulls in `CTest`, which sets it. Configure with
  `-DBUILD_TESTING=OFF` to skip the test tree.
- Link every target through `${NINFER_CUDART_TARGET}`, never `CUDA::cudart` directly. On Windows
  the former is the static runtime, and mixing the two aborts the link with LNK2005 for every
  runtime symbol.
- The MSVC CRT stays dynamic (`/MD`): `ninfer.exe` imports `MSVCP140.dll`, `VCRUNTIME140.dll` and
  `VCRUNTIME140_1.dll`. Target machines need the Visual C++ 2015-2022 x64 Redistributable; the
  release archive bundles the FFmpeg, libcurl and OpenBLAS DLLs. `ninfer.exe` additionally imports
  `nvcuda.dll`, so it cannot start on a host without the NVIDIA driver, not even for `--help`.
- Expect a `warning D9002: ignoring unknown option '/NODEFAULTLIB:LIBCMT'` per C compile; the flag
  is a link option reaching cl. Harmless, and it does apply at link time.

Known gaps:

- Local host trees keep media stubbed (`NINFER_STUB_MEDIA=ON`); CI builds and packages the
  media-enabled configuration. Neither has been exercised on cards yet. The JPEG regression in
  `test_media_decode` expects real FFmpeg decoding and is not part of the stub-media smoke subset.
- Qwen4 tests that need checkpoints or `NINFER_QWEN4_SOURCE` fixtures are not run by CI; the new
  frontend test also requires the media decoder.
- TP4 has no Windows precedent (the sibling port validated TP2 only).
- The CPU vision tower uses the portable fallback sgemm in stub trees; the media-enabled build
  links OpenBLAS, so vision latency depends on the bundled BLAS build and host CPU.
- ESP vector loading in `serve/generation_service.cpp` still opens `esp_vectors_path` as a narrow
  `std::string`; non-ASCII paths on Windows are not guaranteed there, unlike artifact paths.
- `tests/test_model_residency_real.cpp` uses `create_symlink`, which needs Developer Mode or an
  elevated shell on Windows.

## 7. Continuous integration and release

`.github/workflows/build-windows.yml` is the repository's only build pipeline. It calls the same
`scripts\windows\*.cmd` a developer calls, so a CI tree and a local tree come from identical CMake
arguments: `sm_70`, `NINFER_STUB_MEDIA=OFF`, portable CUDA 12.8, FFmpeg 8.1 and libcurl 8.11.1.

One entry point: a manual dispatch with the inputs `tag` (base tag) and `prefix`. `prefix: test-`
publishes a **prerelease**; an empty prefix publishes a real release. There is no tag-push trigger.

Four constraints shaped the job:

- **`windows-2022`, not `windows-latest`.** The newest runner image ships Visual Studio 2026 (MSVC
  14.51). CUDA 12.8's front end rejects it (`crt/host_config.h` allows `_MSC_VER < 1950`) and then
  dies in `cudafe++` with `0xC0000005`. `windows-2022` stays on MSVC 14.4x, inside the accepted range.
- **`NINFER_BUILD_JOBS=4`.** A hosted runner has 4 cores and 16 GB; each `nvcc` can hold several GB
  while expanding CUTLASS templates.
- **The release tag is created through the Releases API** (`softprops/action-gh-release`), not by
  `git push`: `GITHUB_TOKEN` acts as a GitHub App and may not create a ref whose commit touches
  `.github/workflows/*` without the `workflows` scope.
- **Dispatch-only, no tag-push trigger.** A promotion creates the release tag through the API, which
  fires the same push event; a `push: tags` trigger therefore started a second build that failed in
  `Publish release` because the release already existed.

The release ships **one zip archive** (`ninfer-<tag>-windows-x64-cuda12.8-sm70.zip`) plus a
sha256sum-style `.sha256` sidecar. The archive holds both executables and every FFmpeg and libcurl
DLL, staged next to the binaries by `apps/CMakeLists.txt`. A separate step extracts the archive
again and compares every file with the staged build output, so a truncated archive fails the run
instead of the download.

The runner has no GPU, so CI proves the tree configures, compiles, links and packages — it does
**not** prove throughput or output. Numerical checks, the `ctest` suite and the media fixtures stay
local, on the run below.

### Release flow

1. Push the code to the fork (`master`).
2. `Run workflow` with `tag` set to the next unused `vX.Y.Z-win.N` and `prefix` set to `test-`. The
   run publishes `test-<tag>` as a **prerelease**, so it never becomes Latest.
3. Download the archive on the V100 host, unzip it into an empty directory, and run
   `scripts\windows\smoke.cmd` plus the media fixtures. Record measured numbers.
4. Pass: promote in place with
   [`scripts\windows\promote-release.ps1`](../scripts/windows/promote-release.ps1) — it renames the
   tag, clears `prerelease`, drops the `[TEST]` title prefix, replaces the TEST BUILD banner with
   `-AcceptanceNote`, renames both assets, rewrites the `.sha256` sidecar and deletes the leftover
   `test-` tag. The archive keeps its bytes and its digest. Fail: delete the release and its tag,
   fix the code, and build the next number — `win.N` only moves forward.

```powershell
$env:GH_TOKEN = '<token with repo scope>'
scripts\windows\promote-release.ps1 -Tag v0.2.0-win.1 `
  -AcceptanceNote 'Accepted on 2x V100: media smoke, TP2 text, archive extract.' -DryRun
```

Dry run first: it prints the tag, title, asset renames and body change and writes nothing.

### Tracking upstream

This checkout is a port on top of `tuxKOH/ninfer-v100xN`, so upstream moves independently.
`build-windows.yml` also takes a `publish` input (`true`/`false`): `false` runs the whole build and
package path and skips `Publish release`. That is the compile gate, not a release.

`.github/workflows/track-upstream.yml` runs daily at 01:00 UTC and on dispatch:

1. fetch `upstream/master`; if it is already an ancestor of the default branch, stop;
2. otherwise merge it into `sync/upstream-<sha7>`;
3. **clean merge** → push the branch, open a pull request, and dispatch `build-windows` on that
   branch with `publish=false`. Green PR means the merge applied *and* the media tree still
   compiles on `windows-2022`; nothing else is proven, and a real release still goes through
   `test-` on the cards;
4. **conflict** → push nothing, open an issue with the conflicting file list and the local rebase
   recipe. Conflict resolution stays manual on purpose; a bot that guesses at a 246-line
   `CMakeLists.txt` conflict is worse than a bot that asks.

It is idempotent per upstream commit: an open pull request for the branch, or an open issue whose
body carries `<!-- upstream-sync-sha: ... -->` for that commit, both stop a second run from
duplicating work. Pull-request creation needs **Settings → Actions → General → Workflow
permissions → Allow GitHub Actions to create and approve pull requests**; without it the job opens
an issue naming that setting instead of failing silently.

Two GitHub-side constraints: scheduled workflows stay disabled on a fork until Actions is enabled
once, and the schedule stops itself after 60 days without repository activity.

