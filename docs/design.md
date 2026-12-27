# Initial renderer design

See [validation](results.md) for what runs in the current build.

[Milestones and performance](../PLAN.md) · [Evidence and references](evidence.md)

## Runtime boundary

Build an original C++20 Vulkan layer, small platform-specific launch and NGX adapters, and HLSL compute shaders compiled offline to SPIR-V with pinned DXC. Use CMake and validate every shader. Keep the scene model, resamplers, GPU resource management, tests and profiling common across both platforms. Use NVIDIA’s papers and RTXDI as references and independent comparison targets. Write the resampling code here. RR uses NVIDIA’s NGX runtime.

- **Native Linux first.** Launch just `bin/bg3` through a Steam-compatible wrapper. Verify manifest discovery and shared-library resolution inside the actual runtime. Use additive explicit layer discovery where supported, respect existing loader settings and verify the layer loaded once on the render device. Isolate helpers and transient instances. No global installation.
- **Windows x64.** Use an explicit layer DLL and a process-local launcher for Vulkan `bin/bg3.exe`. Re-identify NGX calls, shader layouts, timing and resource lifetimes on Windows. Do not rely on ELF interposition, identical shader IDs or a global driver modification. Exclude DX11 from this design.
- **Device requirements.** Audit instance version, device extension names, feature chains, queue support and NGX requirements before creation. BG3 requested Vulkan 1.1 in the smoke test. The 1.1 path needs the descriptor indexing, KHR buffer device address and SPIR-V 1.4 dependencies, including shader float controls. Test a negotiated Vulkan 1.2 path with core buffer device address. Both need KHR acceleration structures, deferred host operations and ray query. Match DXC’s target to the chosen path. Avoid conflicting EXT/KHR address requests or duplicate feature structs. Use copies of create information. If negotiation cannot preserve BG3’s requirements, stay in stock mode.
- **Lifetime.** Track command buffers including secondary execution, descriptor updates and dynamic offsets, image aliases, barriers, queue families, semaphore dependencies and in-flight generations. Identify views by camera, extent, render targets and submission history. Record source snapshots on the GPU at their producers. Restore expected state and layouts. Retire only on GPU completion. Avoid per-frame host readback, global device waits and CPU recording-order assumptions.

### Proposed data flow

```mermaid
flowchart TD
    A[Depth, materials, decals and motion] --> D[ReSTIR DI and GI]
    B[Meshes, poses and hit materials] --> E[Ray tracing scene]
    E --> D
    C[Active lights, emitters and sky] --> D
    D -->|Diffuse and specular| F[Skin scattering]
    D -->|Forward and volume lighting| G[Composition]
    F --> G
    A --> H[RR guides, depth and motion]
    D -->|Specular hit distance| H
    H --> I[DLSS RR Quality]
    G -->|Noisy HDR| I
    I --> J[Post effects, tonemap and UI]
```

Forward and volume lighting have separate receivers and reuse the same scene and light data. The diagram shows composition order. The actual recording points depend on the measured GPU graph.

## Remove engine lighting at the source

Build a per-build, per-view dependency graph from shader fingerprints, reflected descriptor roles, resource generations, usages, render scopes and downstream reads. Walk backwards from final scene color, including histories and shared auxiliary consumers. Classify each operation as **retain**, **replace**, **remove** or **unresolved**. An unresolved lighting operation blocks full mode. Store a reason and before/after GPU time for each retained operation.

| Engine work | Full-mode treatment | Proof needed |
| --- | --- | --- |
| Visibility, skinning, G-buffer, decals, linear depth, motion | Retain needed geometry and material work. Split out any lighting embedded in material outputs | Unlit base colors remain invariant under light changes. Baked illumination cannot enter as reflectance |
| Light uploads, cluster assignment, clearing, tile classification, indirect arguments | Read active source records upstream. Replace list construction if necessary. Eliminate redundant classification, counters and clears once unused | Every retained producer has a real consumer. Stale light slots never contribute |
| Clustered lighting, other deferred draws, sun, local and projector shading | Suppress the whole recognized family. Write the required diffuse and specular results once per view at the proven boundary before scattering and composition | No surviving additive draws, indirect variants, probe terms or later relighting |
| Sun cascades, local shadow atlases, depth-only caster draws, filters, screen masks, contact shadows, AO | Replace visibility with ray queries. Stop shadow rasterization, downsampling and occlusion work. Keep shared camera depth only where consumed | Roofs, foliage and off-screen occluders still work with all shadow producers absent |
| Ambient irradiance, probe filtering, environment specular, SSR, reflection captures | Remove lighting lookups, generation, tracing, resolve and history maintenance. Use source sky and live geometry | Reflections and bounce still respond off screen. No sampled stock radiance or old history |
| Skin, hair, cloth, translucent foliage | Supply class-specific BSDFs. Preserve only validated redistribution such as a skin blur of BG3PT diffuse | Scattering applies base color once. No embedded lights, old visibility or ambient |
| Water, glass, lit particles, spells and other forward materials | Separate coverage, depth, normals, emission and transmission from lighting. Replace mixed shaders or generate a material layer and composite our lighting in depth order | No original light loops, probe fallback, stock highlights or duplicate refraction lighting |
| Fog, atmosphere, clouds, shafts | Retain source density, extinction and authored sky emission. Replace in-scattering and visibility. Remove duplicate lighting, shadow lookups and redundant integration | Volume-only and zero-emitter tests isolate all incident energy. Transmittance applied once |
| Exposure, bloom, depth of field, grading, UI, outlines, cinematics | Keep purely photographic and unlit content. Move or adapt post effects for RR. Remove stock SR, extra TAA/denoisers and any light-producing post effect | One RR execution. No double upscale, old lighting history, UI ghosting or lost gameplay indicators |

**Suppression strategy.** First prove the boundary with an intentionally dark output and a diagnostic replacement. Then omit the original draws and dispatches at command recording. Remove the entire dead scope where legal, including attachment clears, resolves, transfers and redundant synchronization. Retain required layout transitions, semaphore signals, matching query scopes and non-lighting side effects. Replace mixed shaders at their material boundary. A zero multiplier, output subtraction, a no-op shader that still rasterizes geometry, or a full lighting pass followed by an overwrite all fail the performance requirement.

The layer can remove GPU work while BG3 still constructs shadow lists and records commands on the CPU. Measure both. Pursue an earlier per-platform renderer switch or pass scheduling change where remaining CPU preparation is wasteful. Verify that it leaves the required scene data intact. Record residual CPU work as an open issue until removed.

**Activation and failure.** Observe a complete stock graph and preflight the profile, memory, scene and RR before eliding work. Only commit at a safe view or frame boundary with a validated schedule. If uncertain, preserve the complete stock path. Already omitted commands cannot be recovered by a late switch. For a late fault, isolate the failed frame, use the last valid displayable scene if safe, invalidate all histories and return to stock at the next safe boundary. Disable the profile until revalidated. Log the reason. A fallback frame fails qualification.

## Scene data is the main feasibility risk

1. **Primary surfaces.** Resolve the last decal-adjusted material data before aliasing. Decode view normals, class flags, channels, albedo, specular response, roughness, depth and motion. Verify world-space reconstruction by projecting known points back to pixels during camera rotation. Distinguish camera-relative and absolute coordinates and handle projection changes.
2. **Geometry.** Prefer indexed mesh buffers, per-instance transforms and current skinned positions. Where usage or memory allocation prevents tracing directly, arrange legal copies into owned buffers at creation and production. Use post-transform capture on selected draws to validate deformations. Preserve UVs, tangents, primitive IDs, instance identity and alpha tests for hit shading.
3. **Beyond camera visibility.** Start with one closed room, its roof, openings, adjacent blockers and a moving door. Compare visible, shadow-only and off-screen geometry during discovery. Build a persistent streamed static set from observed resources and, where needed, a local asset index. Never require continued shadow rendering for geometry. Reconcile spawns, destruction, doors, equipment, animation, room visibility and level epochs with live state. If Vulkan omits essential state, test a narrow read-only engine data adapter on each OS. Missing authoritative state is a blocker for complete replacement.
4. **Acceleration structures.** Reuse compact static bottom-level structures (BLAS), refit compatible deforming meshes, rebuild on topology or quality changes and update the instance structure (TLAS) for the current view. Separate camera cutaways from physical shadow, reflection and bounce visibility. Track build, scratch and residency costs. Validate build-to-trace dependencies.
5. **Lights and materials.** Distinguish active records from stale capacity. Preserve units, color, transforms, channels, falloff, cookies, box and projector masks, cinematic rigs and authored fills. Maintain bidirectional light identity across frames. Deduplicate emissive geometry and proxy sources based on evidence. Recover virtual-texture residency and material overrides at secondary hits. Use independent debug colors and counters for missing data. No gray surrogate or stock probe qualifies.

## Light through leaves

For class 4 surfaces, the red byte in the fourth G-buffer attachment selects a material profile and the blue byte modulates thickness. The first three clustered lighting dispatches expose complementary inputs. BG3PT holds the first two until the third provides the 16 KiB profile table. They must target the same images and camera. If the sequence breaks, the layer replays the pending dispatches with their original bindings and dynamic offsets. Only the material data is copied to the GPU atlas. No lit pixels are copied.

The transmitted fraction varies with tint, radius and thickness. We approximate it with the tail integral of [Burley’s normalized diffusion profile](https://blog.selfshadow.com/publications/s2015-shading-course/burley/s2015_pbs_disney_bsdf_notes.pdf#page=7). For a channel with diffusion length `d` and thickness `t`, the relative transmission is `(exp(-t/d) + 3 exp(-t/(3d))) / 4`. Interpreting a radius as ten diffusion lengths is an estimate. The shader limits the extra diffuse energy according to the front albedo. Missing or unusable entries keep the original scalar approximation.

Direct illumination, GI and continuation rays at mapped hits use the same material response. The probability of sampling the back hemisphere remains 30% even on a thick leaf. Reprojected samples retain the surface class but lack its thickness. Changing the probability without retaining it in history would bias the estimator. Offscreen hit materials still have less information than the G-buffer.

## Hair and fabric

The surface pass treats class 5 as hair. RGB in the auxiliary material attachment stores an octahedral axis with two 12-bit coordinates. The sheet normal controls the ray origin and the distribution of light around the strand. The strand axis sets the orientation of the highlights. A spherical proposal mixed with a band about the reflection cone gives the estimator support on both sides of the card. The scattering model separates surface reflection, transmission through the fiber and an internally reflected path. It approximates an unresolved bundle, with additional attenuation for each traversal. The angular spread and escape probability are tuning parameters. See [Scattering from Hair in Physically Based Rendering](https://www.pbr-book.org/4ed/Reflection_Models/Scattering_from_Hair) for the scattering mechanisms.

The shader projects the incoming and viewing directions onto the strand cross section. The sheet normal gives the outside of the bundle. This lets sunlight favor the side facing the light while keeping a response on the far side. At a fixed strand elevation the broad lobe moves energy around the strand in proportion to the signed projection. For each of the three highlight lobes, subtracting its own mean projection preserves the integral of the angular profile before Fresnel and pigment are applied.

For bounced light, three eighths of the samples come from the band around the reflection cone and the rest from the full sphere. Once the branch is chosen, the remaining fraction of that random number selects between two opposite directions around the strand. The sampling density includes this preference for the outside of the bundle. The least likely direction still gets at least 32% of its original azimuthal density.

The shader uses the diffuse color as an approximation of single-pass transmittance. A transmitted ray (TT) crosses the pigment once. A ray that reflects inside the strand (TRT) crosses it twice. The Ray Reconstruction specular guide uses the same attenuation as the lighting estimator. The Vulkan test differences two transmission masks at fixed incidence to isolate TT and checks that halving the pigment multiplier halves its contribution.

For dark hair with a weak scatter value, the original broad lobe loses most of the light on the outside of the bundle. A second estimate models a shorter path through the dye. It uses the brighter of the two responses in each channel. Both stay within the energy left after reserving the transmitted share. This is an empirical fit. It fades out for black, pale and strongly scattering hair, and contributes nothing when scatter is zero.

The [diffuse guide for Ray Reconstruction](https://github.com/NVIDIA-RTX/Streamline/blob/main/docs/ProgrammingGuideDLSS_RR.md#411-diffuse-albedo) describes the linear reflectance of the bundle. Hair uses the same broad reflectance estimate as the lighting shader, before Fresnel and directional weighting. Feeding the single-pass pigment into that guide made weakly scattering dark dyes look less reflective to the denoiser than to the lighting estimator. A Vulkan test reads the guide back and checks it against the diffuse response at a fixed angle for grey, tinted and non-scattering strands.

On classes 6 and 7 the same RGB channels can instead carry a colored fabric sheen. The layer evaluates a sine-power microfacet lobe with a simplified visibility term, following the distribution in [Estevez and Kulla, Production Friendly Microfacet Sheen BRDF](https://fpsunflower.github.io/ckulla/data/s2017_pbs_imageworks_sheen.pdf). The underlying response returns as the sheen fades toward metal trim. Tests swap the red and green channels of this attachment while holding the other material inputs fixed.

## Transport and reconstruction

- **DI.** Sample directional, local, projector, emissive and environment sources with known probabilities. Give every contributing source nonzero support. Test a mixture of local proposals and a global distribution. Evaluate a BSDF-weighted luminance target, reservoir normalization and current visibility. Progress from initial sampling through temporal reprojection, spatial reuse and final shadow queries. Validate against exhaustive direct lighting. Test bias correction and stale visibility with moving blockers.
- **GI.** First build an ordinary one-indirect-bounce estimator. Sample the primary BSDF, trace into the scene, shade the secondary material with fresh light sampling and visibility, and retain position, normal, outgoing radiance and the proposal’s solid-angle density for reservoir construction. Verify the no-reuse result before temporal and spatial reuse. Reconnect with the correct Jacobian, account for source probabilities and retrace visibility. Partition direct sky and emitter hits against DI or use multiple importance sampling. Keep the fresh path available for sharp specular where reuse is unreliable. Validate longer paths against the reference before adding cost.
- **Other receivers.** Use front-layer material and motion data for forward surfaces, with distinct history per layer. For volumes, test lower-resolution froxels with direct light resampling, phase-function targets, shadow transmittance and indirect radiance from the same transport solution. Integrate along the view ray. Surface reuse equations require separate derivation and validation for volume samples. Budget this as research.
- **History.** Randomize temporal sample locations and spatial neighbors. Reproject with previous minus current pixel position and predicted linear depth change. Validate sign, jitter, velocity of dynamic objects, disocclusion, material similarity, light identity and secondary-hit stability. Reject invalid history before reuse. Reset reservoirs and RR together on cuts, view changes, reload, resize or mode changes. Reject local history for changed lights and moving objects.
- **RR.** Query NGX feature requirements for `NVSDK_NGX_Feature_RayReconstruction`, then confirm availability, creation and evaluation. On Linux first test process-local interception of the game’s existing Vulkan NGX lifecycle. Respect its initialization and shutdown ownership. Isolate RR parameters and handles. Use only a verified runtime search path and log the loaded version. On Windows independently verify the SR call boundary. If the boundary is inaccessible, test owning the upscale slot via the render graph with stock SR disabled.
- **RR inputs.** Provide full render-grid noisy linear HDR, dense motion including animation, matching depth and reversed-Z convention, jitter, subrect, reset, linear diffuse and view-dependent specular albedos, normalized world shading normals and validated linear roughness. Provide specular motion or primary-origin specular hit distance with matching camera matrices. Clear sky guides explicitly. Check preset-specific transparency, scattering and depth-of-field guidance. Validate radiometric scale without relying on SR sharpening or auto-exposure controls.
- **Scheduling.** Prefer RR before depth of field, bloom and tone mapping. Preserve original output color management and UI. If an effect cannot move, verify the specific guide and model combination first. Do not feed RR checkerboard holes, a second denoiser’s history or smoothed previous-frame scene color. Evaluate one RR per active view in place of SR.
