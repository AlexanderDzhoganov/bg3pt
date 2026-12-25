# Original implementation plan

This document records the initial investigation. For the working renderer and measured timings, see [validation](docs/results.md).

[Project scope](README.md) · [Local and published evidence](docs/evidence.md) · [Renderer and removal strategy](docs/design.md)

**Start with a trace of an unmodified Linux gameplay frame and a controlled lighting shutdown.** The deciding questions are how much frame time remains once the stock work is gone, whether we can recover a sufficiently complete moving scene, and whether Ray Reconstruction (RR) can replace Super Resolution (SR) exactly once.

The [Gamescope check](docs/evidence.md) established that the local game accepts DLSS Quality at 4K. Full replacement at 60 FPS remains an open feasibility question. Two risks could force changes to the integration. A Vulkan layer may never see some off-screen actors or their current poses. It may also be too late to cancel CPU work that prepares shadow draws. Test both before scaling up scene coverage.

## Performance contract

Use the local RTX 4090 and 9950X3D, native Linux, 3840×2160 output, DLSS Quality, RR enabled, fixed render scale and no frame generation. Expect about 2560×1440 internally. Query NGX and record the actual subrect. At that size the renderer handles 3.686 million primary pixels per frame, or 221 million per second at 60 FPS. Four full-grid rays per pixel would mean about 885 million rays per second before extra visibility or alpha work.

The **16.67 ms** limit applies to a whole rendered frame. The proposed GPU allocations below are engineering targets, with no measured BG3PT timings yet. They overlap only where timestamps prove concurrent execution.

| GPU work | Initial allocation |
| --- | ---: |
| Retained game work including raster, non-lighting post and UI | 5.25 ms |
| Geometry updates, BLAS and TLAS | 1.15 ms |
| Surface decoding, light preparation and RR guides | 0.45 ms |
| DI sampling, reuse, visibility and shading | 1.65 ms |
| GI tracing, secondary shading, reuse and reconnection | 2.45 ms |
| Forward and volume transport, composition | 0.85 ms |
| RR Quality, replacing SR | 4.00 ms |
| Scheduling and variance margin | 0.87 ms |
| **Total** | **16.67 ms** |

NVIDIA’s [RR guide, table 3](https://github.com/NVIDIA/DLSS/blob/v310.9.16/doc/DLSS-RR%20Integration%20Guide.pdf) reports 2.64 ms for a 4090 in a standalone **Performance** test at 4K. Quality needs its own measurement. The draft allows 6.55 ms for the replacement renderer apart from RR. Recalculate this allowance after measuring retained work and RR in each scene. If either the retained GPU critical path plus RR or the CPU critical path already exhausts the frame, solve that first.

As a storage reference, the [DI](https://github.com/NVIDIA-RTX/RTXDI-Library/blob/b67f61cd0bfa6792acbf5429bb29a68ee5cdd808/Include/Rtxdi/DI/ReSTIRDI.h) and [GI](https://github.com/NVIDIA-RTX/RTXDI-Library/blob/b67f61cd0bfa6792acbf5429bb29a68ee5cdd808/Include/Rtxdi/GI/ReSTIRGI.h) contexts use three and two reservoir arrays respectively. With 24 and 32 byte packed elements, this is about **478 MiB** at 2560×1440. Account separately for pitch, additional histories, RR, transient images, materials, acceleration structures, scratch and the game. Plan residency with the device’s reported budget. Track peaks during traversal and repeated reloads.

## Milestones in dependency order

### 1 · Passive Linux trace and stock cost

Build the smallest process-local observer. First record a bounded metadata trace with all calls forwarded unchanged. Validate that disabling the wrapper restores ordinary launch. Collect CPU spans and GPU timestamps separately from validation and frame capture. Compare clean stock, observer enabled, and observer with timings. Reproduce Linux startup under Gamescope, then verify Steam runtime packaging.

Deliver a per-view graph with shader fingerprints, image formats and lifetimes, indirect dispatch groups, descriptor roles, dynamic offsets, depth, camera, motion, NGX inputs, queue order and every possible lighting producer. Capture the settings change from DLAA to Quality and a reload to exercise handle reuse. Require a repeatable scene and a stable graph across launches before interception.

### 2 · Prove the three integration constraints

- **Ray tracing.** Test supported Vulkan 1.1 extension dependencies against a negotiated 1.2 path, including any existing EXT buffer address usage. Build one triangle and trace a known hit and miss on BG3’s device. Check validation against a stock run and verify safe opt-out.
- **RR.** Log the real Quality request, feature type, render dimensions and reset behavior. Validate depth, jitter, motion and guide alignment. In a separate diagnostic run substitute one RR evaluation per view for SR using the unchanged scene. Measure RR, guide generation and extra copies separately. Check a camera cut and resize. Confirm zero SR evaluations on RR frames.
- **Lighting shutdown.** Start with a controlled black or constant-color write at the proposed lighting boundary. Disable each independent lighting family and then its dead dependencies, one group at a time. Attribute all remaining energy before tonemapping. Record GPU cost saved and CPU work left. Limit the diagnostic to the isolated session.

Use matched runs to measure stock with SR, stock with RR, and lighting disabled with RR. Hold exposure, camera, coverage and post settings fixed. Subtract the last configuration's critical-path time and a safety margin from 16.67 ms to estimate the available replacement cost. Repeat with representative noisy input because a black frame can change later work. Confirm the estimate against end-to-end timings as each new stage lands. A menu-only run does not pass.

### 3 · One room with complete light transport inputs

Choose an interior with a roof, daylight opening, movable door, local light, shiny prop and animated character. Freeze a reference view and then move the camera. Reconstruct the scene, active lights and hit materials. Compare raster depth with ray hits and inspect material, channel, emission and instance-ID views. Move the door, extinguish the light and turn away from the caster. Repeat with all native shadows omitted. Require correct occlusion and light response independent of camera culling. Resolve missing scene state now.

### 4 · Independent reference, DI, then GI

Build a small deterministic Vulkan replay test with original synthetic scenes and optional local-only game inputs. Use exhaustive direct lighting and accumulated independent path samples as references. Test dark scenes, known emitter power, a white furnace, occluded lights, color bleed and mirrors.

Add DI initial sampling, then temporal and spatial reuse, with independent switches and debug views for sample identity, weight, age, rejection and visibility. Compare means over independent seeds before enabling RR. Add one fresh indirect path, verify the no-reuse GI estimator, then enable GI temporal and spatial reuse. Require agreement within estimated statistical uncertainty for unbiased tests. Quantify any bias introduced by optimizations. Verify light changes do not leave persistent energy in either reservoir.

### 5 · Complete the frame and remove dependencies

Work through the [removal table](docs/design.md) for all material classes, forward layers, volumes, reflections and every game view. Replace shared producers before deleting them. Keep composition, gameplay indicators and cinematic effects correct. Test hidden roofs, wind, skinned characters, water, camera cuts, dialogue lighting, split views, reloads and streaming. Run all three acceptance tests below on every supported profile.

### 6 · Optimize continuously, then qualify Windows

Measure at each earlier step. Prioritize eliminating duplicate work, caching static geometry, compacting active light lists and reducing memory traffic. Test one visibility query for the selected DI sample, adaptive proposal counts, bounded reuse, coherent work queues and reduced volume-grid cost. Profile alpha-heavy and glossy scenes separately. Try narrower precision and pass fusion only after correctness comparisons. Maintain dense RR inputs. Keep resolution, Quality and full lighting coverage fixed.

After the Linux prototype passes the one-room and RR tests, bring up the Windows Vulkan adapter on a Windows machine. Start with device and build inventory, then passive trace and replay. Use an interactive Windows graphics session for real GPU tests. Repeat the same qualification on Windows and report its hardware separately.

## Acceptance tests

**Energy isolation.** Turn off all transport sources, clear histories and freeze exposure. All lit test regions must go dark in linear HDR, including water reflections and fog, within format tolerance. Account explicitly for visible emission, unlit art and UI. Enable one emitter at a time. Compare DI only, GI only and the combined raw image before reconstruction. Change disabled stock buffers to conspicuous sentinel values in a controlled replay. Any response indicates a hidden dependency.

**Work elimination.** Compare frame traces with and without BG3PT. Require zero executed stock lighting draws and dispatches, including redundant shadows, AO, probes, SSR, volume and forward-light work, dead generation passes, clears and copies. Inspect mixed shaders and CPU preparation separately. Confirm no stock-SR or duplicate denoising pass, undefined reads, invalid synchronization, stale histories or silent fallbacks. An unexplained producer or unmeasured residual prevents sign-off.

**Performance.** Test a sunlit exterior with foliage, torchlit interior, effect-heavy combat, moving dialogue close-up, reflective water, Act 2 fog and dense Act 3 traversal. For each, use a repeatable route and fixed settings, warm for 30 seconds, then record three 60-second runs. Include in-play streaming and cuts. Report loading and first-use compilation separately. Capture stock Quality, retained game work, RR cost, full replacement, CPU critical path, GPU critical path, present intervals, peak VRAM and active pass counts.

Require at least 60 real rendered FPS in each gameplay run. Check the lowest rolling one-second rate for dips below 60. As a proposed consistency test, also require p99 frame time at or below 16.67 ms and report the worst frame, every missed deadline and longest run of misses. List scenes individually so an easy scene cannot conceal a slow one. Recheck a longer traversal with repeated reloads for leaks and stutter. A CPU bottleneck, unsupported view or fallback counts as an unresolved result.

## First implementation deliverable

A native Linux pass-through layer, a launcher scoped to BG3, and one compact stock-frame report. The report must answer which API and device features were enabled, what NGX evaluated, what wrote the two lighting images, which operations depend on those images, and how much time each group costs. Keep raw captures local and short-lived. No renderer code is part of this planning phase.
