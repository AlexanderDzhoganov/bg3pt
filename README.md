# BG3PT

BG3PT replaces lighting in the **Vulkan** version of Baldur’s Gate 3. It runs in the native Linux game on build **4.1.1.7854485**. The Windows x64 layer has passed standalone GPU tests including Ray Reconstruction on an RTX 3090. Testing inside the Windows game is still pending.

[Build and test](docs/build.md) · [Install, run and compare](docs/PLAY.md) · [Validation and limitations](docs/results.md)

**Experimental source preview.** Start with the [Linux build instructions](docs/build.md) and a separate save. The launcher targets Vulkan. DirectX 11 and Proton are outside the tested configuration. Hair brightness, fog stability during camera motion and shadows from off-screen geometry are under active development.

The renderer uses the game's primary visibility, materials, lights, camera and motion vectors. It captures geometry for Vulkan ray queries, samples direct and indirect light with ReSTIR, and passes the result and material guides to DLSS Ray Reconstruction (RR) for denoising and upscaling. It shades recognized forward materials and participating media, including sky, cloud and atmospheric scattering. The game retains visible emissive art, post-processing and UI.

The goal is **at least 60 rendered FPS on an RTX 4090 at 3840 × 2160 with DLSS Quality**. No frame generation is counted. In an [earlier outdoor test](docs/results.md#outdoor-turns-at-4k), a minute of repeated camera turns with RR averaged 71.83 FPS uncapped. Its slowest rolling second delivered 63 frames. GPU p99 intervals exceeded 16.67 ms. Performance varies by level and build. The minimum across gameplay remains unverified.

## How to check replacement

1. Inspect a frame for the replacement passes and one successful RR evaluation. Check the execution trace for work that still runs, including shadows, deferred and forward shading, occlusion, reflections and fog.
2. Switch from mode 8 (combined) to 6 (direct), 7 (indirect) and 14 (transport off). Check linear lighting values before exposure and tone mapping. Emissive sources and unlit content can remain visible.
3. Switch to 0 for an engine reference. Compare the same camera and save. Restore 8 and wait for histories to settle before timing.

Coverage is tied to measured shader variants. The renderer cannot recover every off-screen mesh or stop all CPU-side preparation inside the game. Keep frame captures private. They can contain game shaders and scene data.

## References

The implementation is independent. [BG3RTX](https://www.nexusmods.com/baldursgate3/mods/26453) informed the investigation. The sampling references are NVIDIA’s [RTXDI samples](https://github.com/NVIDIA-RTX/RTXDI/tree/v3.2.0) and [RTXDI runtime](https://github.com/NVIDIA-RTX/RTXDI-Library/tree/b67f61cd0bfa6792acbf5429bb29a68ee5cdd808). The [DLSS SDK](https://github.com/NVIDIA/DLSS/tree/v310.9.16) provides the NGX interfaces. No game assets, third-party mod code or DLSS model binaries are included.

The [original plan](PLAN.md), [design notes](docs/design.md) and [pre-implementation research](docs/evidence.md) record the starting assumptions.
