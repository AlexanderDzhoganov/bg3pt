# Evidence for the Linux prototype

Research snapshot before implementation, 24 December 2026. [Subsequent validation](results.md) · [Plan](../PLAN.md) · [Design](design.md)

## Local observations

The investigation combined a read-only installation survey with an isolated launch of the unmodified game. The live profile, saves, Steam launch options and installation were left unchanged. No game files or third-party source were added to the project.

| Item | Observed on the development machine | What still needs a live check |
| --- | --- | --- |
| Game | Steam app 1086940, build 27290467, game 4.1.1.7854485, native x86-64 ELF `bin/bg3`, build ID `2d8e30e60aec72985764b359adf96515327dc7c9` | Actual in-world renderer configuration and active shader variants |
| Host | Arch Linux, Ryzen 9 9950X3D, RTX 4090, 24,564 MiB reported, NVIDIA 620.85.02 | Clock stability, memory use, CPU and GPU frame times under load |
| Display | 3840×2160 at about 120 Hz. DLSS Quality selectable in the isolated session | Real input subrect, frame caps, VSync and compositor pacing under load |
| Vulkan | BG3 requests 1.1. Device API 1.4.357. Ray queries, acceleration structures, buffer device address, descriptor indexing, transform feedback, timeline semaphores, synchronization2, memory budget and timestamps available | Device extensions and features BG3 enables and what the loader exposes inside the Steam runtime |
| Tools | RenderDoc, Khronos validation, Vulkan tools, SPIR-V disassembler and validator installed. DXC absent from the shell search path | Pin a Linux and Windows DXC release for the future HLSL build. Test capture and NGX separately |
| NGX | Game depends on `libnvsdk_ngx.so` and ships DLSS SR 3.7.20. Host driver has `libnvidia-ngx-builtin-dlssd.so.310.9.0` | Actual RR availability, selected model and version, correct output and cost inside the game |

Larian documents the [native Steam Deck build](https://larian.com/support/faqs/steam-deck-native-version_121). This machine has that kind of native executable. Treat desktop Linux compatibility as our own test responsibility. Keep Proton separate from the native test matrix.

### Why the Linux NGX route is promising

The executable’s dynamic imports include Vulkan NGX initialization, required extensions, create, **EvaluateFeature_C**, release and shutdown. Its shared client exports parameter allocation, capability and per-feature extension queries, both create variants and both evaluation entry points. This makes a scoped ELF interposition experiment plausible. The C evaluation entry point matters. Watching only Vulkan dispatches or the other evaluation symbol can miss the upscale entirely.

Recheck with `file bin/bg3`, `readelf -n -d bin/bg3`, `nm -D bin/bg3` and `nm -D bin/libnvsdk_ngx.so` from the install root. Compare against the actual loaded modules in a future trace. File presence cannot establish feature eligibility.

### Headless Gamescope check

Gamescope 3.17.1 ran the stock Linux binary using `--backend headless -w 3840 -h 2160 -W 3840 -H 2160 -r 120 -o 120`. The client ran on the private Xwayland display with isolated audio, network namespace, disposable HOME and XDG directories, and a read-only host filesystem apart from scratch and device access. Direct launch needed `libssl.so.1.1` and `libcrypto.so.1.1` from the installed Steam Linux Runtime Sniper. This test did not use Steam’s full launch environment.

The empty profile reached the first-run license screen. That run stopped without accepting anything. A second run with copies of existing profile preferences and no saves reached the main menu. The video menu showed the RTX 4090, 3840×2160 and DLAA with upscaling off. Selecting NVIDIA DLSS and Quality in the test profile resulted in `ResolutionUpscaleType=3`, `DLSS2Mode=2` and `AntiAliasing=0`. The game recreated its swapchain during the test, so persistent identification by image handle is unsafe.

The Gamescope WSI log recorded engine version 7854485, application API version 4198400 (Vulkan 1.1.0) and a four-image BGRA8 UNORM swapchain with nonlinear sRGB color space. Process mappings included both the bundled SR 3.7.20 library and the driver's built-in DLSSD 310.9.0. Loading a library does not demonstrate creation or evaluation of an RR feature. No in-world frames, reliable frame timing or lighting substitutions were measured. Both runs ended and the temporary test directory was removed.

## Independent inspection of the Linux shader package

`Data/EngineShaders.pak` SHA-256 `873032240975b99d35366edf1cd7da289940c419f279bd14b1989a7c670b9ca8`. The LSPK v18 directory contains 579 entries under `Shaders/Vulkan/`. None of the three installed `Patch8_HotFix9` through `11` package indexes had entries under that path.

For this survey the directory and selected compressed BSHD entries were read in memory. For single-module compute entries, SPIR-V was passed directly to `spirv-dis`. The checks followed descriptor decorations through image loads to writes and inspected local sizes, storage classes, array strides and atomics. Reproduce these structural checks against the modules delivered to Vulkan before making a runtime profile. No package extraction is needed for normal use.

| Family | Static observation | Design consequence |
| --- | --- | --- |
| `ClusteredLighting` | 14 numbered variants, each with a second `_SSR` version. Both sets also occur under `Orthographic`. Three additional debug variants per projection were excluded | 56 non-debug candidates. A single observed pipeline or a dispatch count cannot identify the complete family |
| All 56 | 8×8×1 compute groups. Exactly two image write instructions targeting set 1 bindings 10 and 11. All ordinary stores traced to function storage. No atomic or image read instructions | Promising location to replace the whole group with one full-view lighting sequence. Inspect live formats, preserved pixels and other passes first |
| Reflection branch | All 28 plain variants declare set 1 bindings 35 and 37. All 28 `_SSR` variants instead declare 12. Eight separate `SSSR` compute entries exist | Trace both paths. Presence in the package says nothing about which path runs in a scene |
| Numbered variant 4, both branches | Set 1 runtime array strides in bytes are 23→16, 24→4, 25→80, 28→64, 29→128, 33→144, 40→96 | Test the proposed cluster, light, skin, projector, probe and shadow record mappings by varying one input at a time |
| `ClusteredAssignment` and `ClusteredLightingClassification` | The first writes buffers. The second writes a buffer and an image. Their workgroup sizes differ | Distinguish the distribution of light records from material tile scheduling. Identify every consumer before cutting either |
| `VolumetricFogLighting` | Separate 4×4×4 compute stage with a 3D image write and 80, 128 and 144 byte record strides | Opaque replacement alone leaves independent volume lighting |
| `SkinningCompute` | 64×1×1 compute, storage writes at set 1 binding 4 | Candidate current-pose source. Test draw association and lifetime |

**Two discrepancies need resolution.** The stored variant 4 modules declare `Rgba32f` storage images. The Windows reference reports packed R11G11B10 floating-point targets. Capture live shader modules, image views and formats before selecting a write path. Also, the reference observed probe reflections in its test frame. The Linux package has both reflection branches. Neither observation establishes universal behavior.

## What the starting mod teaches us

[Nexus 26453](https://www.nexusmods.com/baldursgate3/mods/26453) is NIG0s’s BG3RTX. The listing was read via the public Nexus API, game 3474, mod 26453, version 0.9.7. Its linked GitHub documentation was reviewed at [edbcc458](https://github.com/NIGos/BG3RTX/tree/edbcc458866908c2635cf093a4a74fd53c9ce12d). These are Windows observations and engineering leads. No fork, checkout, code, shader patches, generated tables, captures or assets were imported.

- The [frame map](https://github.com/NIGos/BG3RTX/blob/edbcc458866908c2635cf093a4a74fd53c9ce12d/docs/FRAME_MAP.md) suggests a decal-adjusted G-buffer, separate object and camera motion, diffuse and specular outputs, then subsurface scattering, fog, forward surfaces, post and UI. It corrects its initial normal-space inference to view space. It also reports memory reuse before DLSS. Rotate the camera and test resource lifetimes independently.
- The [GI notes](https://github.com/NIGos/BG3RTX/blob/edbcc458866908c2635cf093a4a74fd53c9ce12d/docs/TRACK_C_GI.md) describe CPU recording order differing from GPU execution order. Frame identity must follow submitted dependencies. The [RR notes](https://github.com/NIGos/BG3RTX/blob/edbcc458866908c2635cf093a4a74fd53c9ce12d/docs/TRACK_A_RR.md) also suggest the Windows NGX boundary differs from the native Linux import path.
- The [scene experiments](https://github.com/NIGos/BG3RTX/blob/edbcc458866908c2635cf093a4a74fd53c9ce12d/docs/TRACK_D_SCENE_BUILD.md) support using post-transform geometry for comparison. The [feasibility study](https://github.com/NIGos/BG3RTX/blob/edbcc458866908c2635cf093a4a74fd53c9ce12d/docs/PT_FEASIBILITY_OFFLINE.md) exposes the importance of missing roofs, unseen hits, stale objects and material coverage. Eliminating shadow draws removes a potential source of off-camera geometry.
- [Light observations](https://github.com/NIGos/BG3RTX/blob/edbcc458866908c2635cf093a4a74fd53c9ce12d/docs/LIGHT_CONVENTIONS.md) and [water analysis](https://github.com/NIGos/BG3RTX/blob/edbcc458866908c2635cf093a4a74fd53c9ce12d/docs/WATER_SURFACE_ANALYSIS.md) motivate tests for authored fill, channels, projector falloff, transparent lighting and duplicate specular. Do not equate array capacity with active light count.

## Primary technical references

| Source | Decision it informs |
| --- | --- |
| NVIDIA research on [ReSTIR DI](https://research.nvidia.com/publication/2020-07_spatiotemporal-reservoir-resampling-real-time-ray-tracing-dynamic-direct) and [ReSTIR GI](https://research.nvidia.com/publication/2021-06_restir-gi-path-resampling-real-time-path-tracing) | Independent estimators and statistical tests |
| [RTXDI v3.2.0](https://github.com/NVIDIA-RTX/RTXDI/tree/v3.2.0), [MinimalSample](https://github.com/NVIDIA-RTX/RTXDI/tree/v3.2.0/Samples/MinimalSample), [FullSample](https://github.com/NVIDIA-RTX/RTXDI/tree/v3.2.0/Samples/FullSample) and its pinned [RTXDI-Library b67f61cd](https://github.com/NVIDIA-RTX/RTXDI-Library/tree/b67f61cd0bfa6792acbf5429bb29a68ee5cdd808) | Both algorithms live in the RTXDI family. Use the minimal DI progression, then full GI and RR integration. [Version 3.2 changes](https://github.com/NVIDIA-RTX/RTXDI/blob/v3.2.0/ChangeLog.md) remove the old fused DI pass |
| [Integration](https://github.com/NVIDIA-RTX/RTXDI/blob/v3.2.0/Doc/Integration.md), [application bridge](https://github.com/NVIDIA-RTX/RTXDI/blob/v3.2.0/Doc/RtxdiApplicationBridge.md), [GI](https://github.com/NVIDIA-RTX/RTXDI/blob/v3.2.0/Doc/RestirGI.md), [noise and bias](https://github.com/NVIDIA-RTX/RTXDI/blob/v3.2.0/Doc/NoiseAndBias.md) | Light remapping, previous surfaces, visibility correction, path proposals, glossy behavior and bias controls |
| NVIDIA [DLSS v310.9.16 RR guide](https://github.com/NVIDIA/DLSS/blob/v310.9.16/doc/DLSS-RR%20Integration%20Guide.pdf) §§2–3, [Vulkan helpers](https://github.com/NVIDIA/DLSS/blob/v310.9.16/include/nvsdk_ngx_helpers_dlssd_vk.h), [Vulkan sample](https://github.com/nvpro-samples/vk_denoise_dlssrr) | Direct NGX, feature queries, guide buffers, scheduling and sampling requirements |
| Khronos [loader interface](https://github.com/KhronosGroup/Vulkan-Loader/blob/main/docs/LoaderLayerInterface.md), [device creation](https://docs.vulkan.org/refpages/latest/refpages/source/VkDeviceCreateInfo.html), [acceleration structures](https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_acceleration_structure.html), [ray queries](https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_ray_query.html) and [Steam runtime](https://github.com/ValveSoftware/steam-runtime) | Process-local activation, feature negotiation and deployment |

Keep NVIDIA SDK material separate from project code. Check the pinned [RTXDI](https://github.com/NVIDIA-RTX/RTXDI-Library/blob/b67f61cd0bfa6792acbf5429bb29a68ee5cdd808/LICENSE.txt) and [DLSS](https://github.com/NVIDIA/DLSS/blob/v310.9.16/LICENSE.txt) terms, notices and release binary requirements before packaging. Use local, user-owned game data only. Ship no proprietary shaders, asset extracts or saves.
