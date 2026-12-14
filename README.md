# Source SDK 2013 - GMOD Tools GPU (CUDA+OpenCL)

FR [Version française](README_FR.md)

VVIS and VRAD for Garry's Mod (64-bit), with part of the work moved to the GPU.

## Under construction, frequent updates!

## Project status

I said it in the old version: I was starting over on a **CUDA** base with a stable plan. Done.
CUDA is the primary GPU backend; VVIS also supports OpenCL GPUs as a fallback or helpers.

It's still **experimental**. I use it on my own maps, but keep a backup of your `.bsp` files
and check in game before publishing anything.

| Tool | Status |
|---|---|
| **VRAD** | Usable. Transfers and static prop lighting on GPU. |
| **VVIS** | Usable but **not identical** to Valve's VVIS (see below). |
| VBSP | Untouched. |

## Download

From the [Releases](https://github.com/Lumino-2-0/GMOD-Source-SDK-Tools-GPU/releases), or
straight from [`bin/`](bin).

One `.exe` per tool: the required DLLs are embedded and extracted on first launch into
`%LOCALAPPDATA%`. Garry's Mod is found automatically through Steam, so `-game` is optional.

**You need:** 64-bit Windows. VVIS can use an NVIDIA RTX 20xx or newer through CUDA, or a
compatible OpenCL GPU; without a usable GPU it falls back to CPU raycasting. VRAD's CUDA path
requires compute capability 7.5 or newer. The GPU driver is sufficient; the CUDA toolkit is
not needed to run the tools.

## VRAD

```
vrad_gpu.exe -cuda -StaticPropLighting [usual VRAD options] my_map.bsp
```

| Option | Effect |
|---|---|
| `-cuda` | Enable the GPU |
| `-cudaverify` | Run CPU **and** GPU and count mismatches (slow, for testing) |
| `-NoIndirectGPU` | Keep static prop indirect lighting on the CPU |

What runs on the GPU:
- patch-to-patch **transfer** visibility (`MakeAllScales`);
- **direct** shadow rays for static props;
- **indirect** lighting for static props (one batch per prop).

On my small test map, prop lighting (`.vhv`) comes out byte-for-byte identical between CPU and
GPU. Transfers still have a few tiny differences (0.0024% of rays): the CPU computes
reciprocals with an SSE approximation, the GPU with a real division.

On `gm_kindercity_night` (my big map, ~837,000 patches, ~4,700 static props), RTX 4090 +
Ryzen 9 7900X: **10 min 28 s** total, 7 min of that on static props. There's still room:
about 40% of prop vertices fall back to the CPU (mostly because of displacements the GPU can't
traverse yet). That's the next thing on the list.

Along the way I fixed a VRAD crash on faces with very large lightmaps (over 32×32 luxels): the
sample buffer had a fixed size that was too small.

## VVIS

```
vvis_gpu.exe [options] my_map.bsp
```

| Option | Effect |
|---|---|
| (default) | Raycast on **every engine at once**: the main GPU, other GPUs (integrated GPU, through OpenCL) and the CPU threads (AVX2 when available) |
| `-gpuonly` | Main GPU only; CPU raycasting takes over if no usable GPU remains |
| `-nogpu` | CPU ray threads only (same PVS, slower) |
| `-cuda` / `-opencl` | API for the main GPU (default: CUDA on NVIDIA, otherwise OpenCL) |
| `-cpu` | Valve's original recursive CPU flow (no raycast) |
| `-fast` | No raycast, just `portalflood` (huge PVS, very fast) |
| `-final`, `-Ray`, `-RaycastType`, `-Pass` | Accepted but ignored: the precision is fixed (see below) |
| `-debug` | Detailed GPU output (engines, each pass, candidate pairs, work share) |
| `-nocolor` | Plain text output (also `NO_COLOR=1`; `FORCE_COLOR=1` keeps colors when redirected) |
| `-noupdate` | Skip the update check at startup (also `VVIS_GPU_NOUPDATE=1`) |

The idea: instead of Valve's `RecursiveLeafFlow`, rays are shot from one portal to another
through the leafs. If one ray gets through, the pair is visible. By default there are six
passes:

1. **Rings**: the centre of the portal plus rings towards its corners, stopping at the first
   ray that gets through.
2. **Opening-guided sampling** retries unresolved pairs from large portals facing much smaller
   neighboring openings. Points projected from those openings help rays find sightlines through
   doors and windows without densifying every portal on the map.
3. **Dense sampling** on the pairs the preceding passes could not prove, every ray cast. The number
   of points (up to 128 per portal) comes from a work budget that only depends on the map
   (at least 600 M rays, or 1/8 of the first pass): full on small maps, light or skipped on
   huge ones, so compile time stays close to the first pass.
4. **Intermediate-portal sampling** retries remaining pairs when a small opening lies beyond
   another aligned portal. It uses a separate set of points after the previous passes, so their
   visibility results are preserved.
5. **Opening-aimed rays** project a line through a small opening onto the source portal. This
   helps find narrow, oblique sightlines through multiple openings without enlarging every PVS.
6. **Portal-chain sampling** also aims through small openings reached after up to two wide,
   aligned portal splits, including openings perpendicular to the source portal. It only
   retries unresolved pairs and preserves the earlier passes.

Rays may not graze portal edges, samples stay slightly inside the portal corners, and the
result is clamped to `portalflood`. These precautions reduce false visibility, but sampling
is still an approximation and cannot guarantee that every visible pair is found.

**Reproducible PVS.** Sampling does not depend on machine speed: rays are cast in fixed groups
of 32 and every engine uses the same algorithm. CUDA, OpenCL and CPU SSE2/AVX2 produced
byte-identical results on the tested maps. That's why `-final` is gone: there is one fixed
precision level.

**All engines together.** The work is cut into small batches that the GPUs and the CPU
threads pick up as they finish, so a fast GPU does most of the work and nothing waits. The GPU
spreads the rays of each pair over a whole warp (and over many warps in the dense pass), and
keeps two batches in flight to reduce idle time. GPU load can still vary by map and hardware.

Compared with Valve's VVIS (`-cpu`), the test maps below have no extra visible links and still
have some missing links. Counts are directed cluster links, summed across all PVS rows; a
two-way pair counts twice:

| Map | Missing links, v0.1 | Missing links, v0.2 |
|---|---|---|
| `campaign_1` | 92 | 8 |
| `map_test_vis` | 244 | 18 |
| `gm_teste_vvis` | 2968 | 714 |

On one `gm_kindercity_night` test (9,130 clusters, RTX 4090 + Ryzen 9 7900X), the complete
VVIS took about 61 s with v0.1 and 28 s with v0.2. These are individual local runs; times vary
with the map, hardware and system load. If you see a visibility hole, please open an issue with
the position (`getpos`).

On that Kindercity test map, the guided passes restored sampled sightlines through the reported
openings. The v0.2 PVS was 20.18%.

At the end, every mode (GPU, `-cpu`, `-fast`) prints the same `PVS final: x%.` line: the share
of the map visible from an average cluster (lower means more culling). On `campaign_1`: GPU
41.96 %, CPU 42.11 %, `-fast` 65.78 %. The CPU line `Optimized: N visible clusters (x%)`
counts one-way links removed by the final crosscheck, not the size of the PVS, so the GPU only
prints it with `-debug`.

The console output is in color with an ASCII-art banner and a single `PortalFlow_RayGPU`
progress bar (plain text when redirected, and in the `.log`). The banner's build date is the
executable's PE link date in UTC, also used by the updater; it is not the date of an individual
source file or a guarantee that the launcher was rebuilt after its DLL.

**Regression tests:** after building the launcher, run `python tests\vvis_visibility_test.py`.
It compares ray engines and Valve's CPU result on `map_test_vis` and `gm_teste_vvis`, and on
`campaign_1` when available. The Kindercity coordinate tests run when its BSP and PRT are present
in `map_test\Kindercity` (or when
`VVIS_KINDERCITY_BSP` points to the BSP). Set `VVIS_TEST_EXE` to test another executable.
The standalone guide-geometry checks can also be run from an x64 Visual Studio developer prompt:

```bat
cl /nologo /std:c++14 /EHsc /fp:precise /Isrc\utils\vvis tests\vvis_guided_samples_test.cpp src\utils\vvis\flow_cpu_ray.cpp /Fe:vvis_guided_samples_test.exe
.\vvis_guided_samples_test.exe
```

**Updates:** at startup `vvis_gpu.exe` checks the
[GitHub tags](https://github.com/Lumino-2-0/GMOD-Source-SDK-Tools-GPU/tags). If a tag is newer
than the exe and its release has a download, it downloads it, replaces itself (the old exe is
kept as `vvis_gpu.exe.old` until the next start) and restarts with the same arguments. Without
network, or if the exe sits in a folder it can't write to, it just keeps the current version.
## Building

Visual Studio 2022 or newer (C++ desktop, MSVC, Windows SDK), **Release x64**. The CUDA toolkit
(`nvcc`) is only needed if you edit a `.cu` kernel.

**Order matters**: the launcher embeds the DLL at the time it's built. If you forget to rebuild
it, it keeps running the old DLL without a word.

VRAD:
1. If `vrad_gpu_kernel.cu` changed: `src/utils/vrad/vrad_build_ptx.ps1`
2. `src/utils/vrad/vrad_dll_win64.vcxproj`
3. `src/utils/vrad_launcher/vrad_launcher_win64.vcxproj`

VVIS:
1. If `flow_gpu_kernel.cu` changed: `src/utils/vvis/build_ptx.ps1` (and mirror the change in
   `flow_gpu_kernel.h`, the OpenCL version)
2. `src/utils/vvis/vvis_dll_win64.vcxproj`
3. `src/utils/vvis_launcher/vvis_launcher_win64.vcxproj`

## Interesting files

| File | Role |
|---|---|
| `src/utils/vrad/vrad_gpu.cpp` | Host side of VRAD's GPU code (CUDA loading, batches, queues) |
| `src/utils/vrad/vrad_gpu_kernel.cu` | VRAD kernels: k-d tree, shadows, indirect |
| `src/utils/vrad/vradstaticprops.cpp` | Static prop lighting wired to the GPU |
| `src/utils/vvis/flow_gpu_host.cpp` | Host side of VVIS's raycast (engines, scheduler, passes) |
| `src/utils/vvis/flow_gpu_kernel.cu` | VVIS kernel, shared by CUDA and the CPU (the idea is explained at the top) |
| `src/utils/vvis/flow_cpu_ray*.cpp` | The same kernel compiled for the CPU threads (SSE2 and AVX2) |
| `src/utils/vvis/vvis_ui.cpp` | VVIS console output (colors, banner, progress bar) |
| `src/utils/vvis_launcher/vvis_updater.cpp` | Startup update check and self-update from GitHub |
| `src/utils/*_launcher/` | Launchers embedding the DLLs |
| `tools/` | Small Python scripts: PVS from a point, lightmap sizes, crash symbols |

## Credits

- Based on [ficool2's Source SDK 2013](https://github.com/ficool2/source-sdk-2013).
- [ficool2's VVIS++ / VRAD++](https://ficool2.github.io/HammerPlusPlus-Website/tools.html),
  still the reference on the CPU side.
- [Valve Developer Wiki - Source SDK 2013](https://developer.valvesoftware.com/wiki/Source_SDK_2013)

## License

**Source 1 SDK** license, see [LICENSE](LICENSE). Non-commercial use.

---

Development moves when I have time, between school and my GMod map. Issues are open, thanks
for your patience :)
