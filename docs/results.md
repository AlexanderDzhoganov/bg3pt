# Validation on build 4.1.1.7854485

This is a work in progress. The test target is the native Linux Vulkan game on a Ryzen 9 9950X3D and RTX 4090, NVIDIA 620.85.02, 3840 × 2160 output, DLSS Quality at 2560 × 1440, with Ray Reconstruction and no frame generation. Measurements use a headless Gamescope session.

## Startup

Two isolated Linux tests crashed at the title screen before loading a save. Both reports point to the same instruction inside the game. Both times the kernel recorded two [NVIDIA Xid 32 events](https://docs.nvidia.com/deploy/xid-errors/archive/index.html#xid-32-pbdma-error) for BG3 in the same second as the crash. These indicate a communication fault between the driver and GPU. An older game report had the same instruction offset without a matching Xid in the available log. The cause is still open.

| GPU and driver | 4K rendering mode | Last available evidence |
| --- | --- | --- |
| RTX 4090, 620.85.02 | DLSS Quality | The first RR evaluation returned success. A retry loaded the forest and completed both timing passes. Four more launches reached the menu and exited normally. |
| RTX 3090, 615.78.08 | DLAA | With the separate Linux RR library, feature creation succeeded and BG3 evaluated SR. The log stops before the first RR evaluation. An earlier launch without the RR library used the engine renderer and loaded a save. |

The logs show CPU calls to NGX. A successful return does not confirm that the GPU finished the recorded commands. The layer now logs the first Vulkan error it sees during command buffer recording, submission, waits or presentation, including a later device loss. Ordinary timeouts, an unsignaled fence and an out-of-date swapchain do not trigger this message.

### Ray Reconstruction startup

In a 4K DLAA title-screen test on the RTX 4090, BG3 created Super Resolution (SR) on a transfer-only queue. Creating Ray Reconstruction (RR) there as well caused four additional [Vulkan barrier errors](https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdPipelineBarrier.html) (02815, 02816, 02819 and 02820). BG3PT now saves the requested device and parameters and creates RR on the command buffer of the first successful SR evaluation. The engine keeps rendering until RR has its inputs. An old feature finishing after a resize cannot reactivate the previous resolution.

The retest reached the cave menu, recorded over 1,200 RR evaluations and exited normally. All four additional errors were gone. The five remaining message IDs also appeared in the stock game, with matching messages after removing object handles. Validation logged at most two instances of each ID. This test does not establish a cause for the crashes above.

One validation run showed stretched geometry in the cave menu. The distortion was still visible after switching to the engine renderer in the same process. A separate stock run with validation and a fresh run of the same BG3PT binary without validation both showed the expected scene. The latter recorded over 1,200 RR evaluations and exited normally. A second validation run on the 4090 also reached the cave without visible distortion and matched the five stock message IDs. The cause of the first incident is still open.

### Forward material cache

The Linux linker test processed the same 49 captured game materials in one thread, with final SPIR-V validation on every path. All six runs produced the same per-material checksums.

| Cache state | Reused modules | Wall time |
| --- | ---: | --- |
| Disabled | 0 | 15.80 s, 17.78 s |
| Empty on entry | 0 | 19.07 s |
| Populated | 49 | 4.41 s, 3.83 s, 4.25 s |

The files occupied 20.1 MiB. This isolates the linking work. Game startup also includes parallel loading and driver pipeline compilation. The cache test checks changes to the game material, lighting code and descriptor set, truncation, corruption, invalid SPIR-V, a competing writer and several unusable slots in a row.

Two native Linux launches on the RTX 3090 reached the title screen with the same 122 shader and descriptor set pairs. The first launch linked all 122. The second reused all 122 before the first successful Ray Reconstruction evaluation. Neither run logged a rejected module. Background CPU load varied enough that startup times would give a misleading measure of the speedup.

## Lighting and removal checks

- The layer recorded GPU geometry in the main view and assembled additional terrain and rigid instances from draws whose stock shadow rendering was suppressed. One outdoor capture contained 413 camera draws with zero missed, plus 750 additional rigid instances with 2,799,417 triangles. Deformation and incomplete visibility limit coverage beyond the camera.
- A closer outdoor frame replaced all 14 deferred lighting dispatches and 95 lit forward draws, and included custom clouds, atmosphere, aerial perspective and fog. The trace showed nine shadow passes elided and no identified stock light, AO, reflection or shadow shader left running. The visibility probe counted 522 camera instances and 759 additional instances after removing duplicates. Of those, 65 only block the sun. The check is specific to the measured signatures. A Vulkan trace cannot rule out CPU work still performed by BG3.
- The remaining game steps include depth, motion, diffuse subsurface blur, exposure, fog density setup and composition, and cloud depth and composition. The mod supplies the light used for composition.
- In mode 14 all 3,686,400 pixels in each of the two linear light targets read zero. Test this before tone mapping. A nonblack final image can still contain the background, emission and UI.
- The standalone Vulkan tests include direct and indirect energy, occlusion, local projectors, transparent cards, moving foliage masks, terrain changes, reprojection, sky and volume lighting, sharp reflections and mixed material edges. Synthetic tests validate math and resource handling. They do not measure gameplay speed.

### Native 4K DLAA and lighting comparisons

Four spherical emitters restore light to the title cave when the camera and lighting parameters match the menu. The cool sources illuminate the fog at a quarter of their surface intensity. The warm source uses three quarters. At full strength the blue fog obscured the rock above the arch.

| Native 4K DLAA | Stock | ReSTIR |
| --- | ---: | ---: |
| Mean incoming fog light, 64 × 36 probes | 79.5 | 81.0 |
| Upper arch, mean incoming blue | 67 | 84 |
| Mean final brightness, 8-bit image | 32.5 | 38.2 |

The upper arch covers columns 16–27 and rows 0–11. Across 6,814 columns with similar visible depths, the median ratio of incoming light weighted by the scattering material was 1.048. This [density capture](build.md#comparing-hair-and-fog) used the earlier grid-depth measurement. On 2,106 matched shaded surfaces, the ratio of summed diffuse light was 1.033. With all four sources off, it fell to 0.416 on 2,110 surfaces. These measurements used the RTX 3090 on Linux. Surface and fog values account for pre-exposure. The final image still looks brighter than stock in parts of the cave, especially around the arch. Fire and smoke move between captures.

Outdoor levels can redirect part of the solar beam into the upper hemisphere. The default 12% limit is a visual tuning choice. Each channel uses the fraction scattered by the atmosphere along the path to the sun. Clouds above the ground use the incident sunlight at their altitude. This reduces the orange cast in the opening view. A test integrates the new sky radiance and the attenuated beam on a horizontal surface with no occluders. It checks each channel against the irradiance removed from the beam with a tolerance of 1.2% of that transfer. The sky is sampled through visibility rays. This adjustment is inactive in the title cave.

### Sunlight through the wreck

The wreck uses masked planes above the playable area to shape direct sunlight. The flat, wind-affected planes keep each corner at a fixed distance from the instance origin while changing its direction. Using the undeformed quad shifted a shadow edge and merged two distinct shafts. BG3PT now fits a separate instance transform to each triangle and retains the original texture coordinates. These planes affect sunlight only. They are excluded from local lights, reflections and bounced rays.

On the RTX 4090, a native 3840 × 2160 DLAA capture compared the dominant overhead plane with the first available stock cascade. The median distance difference along the solar ray fell from 1.44 m to 0.02 m. In the revised image 570 of 1,114 matching shadowed receivers were within 0.15 m. The two measurements can hit different surfaces where several objects overlap. A cascade records the first object from the sun, whereas a ray from a surface finds the closest blocker to the receiver. The stock depth is only read in the reference capture.

Across two 64-frame camera turns, none of 158,345 matched fog column pairs fell below 40% or rose above 250% of the previous luminance. These comparisons use common visible segments with at least 80% overlap. The 99th percentile of the symmetric relative change was 3.35% and 3.71% for the two directions of travel. Stock measured 2.23% and 2.04%. New or disoccluded regions are outside this comparison. The narrower shafts still look softer than the originals.

A separate 40-second turn at the 24 FPS capture limit recorded 960 frames. Every frame had volume history, aerial scattering and successful reconstruction. No known stock lighting program ran. Switching both lighting paths off in mode 14 left all 8,294,400 pixels in each of the two linear light targets at zero.

A later 4K DLAA test on the RTX 4090 estimates a second scatter from the fog's density and scattering coefficients. The extra term uses only the sun and sky and has a default reach of 12 m. Integrating the measured incident light with the visible scattering material gave the following ratios to stock. The sum emphasizes bright columns, while the median gives each column equal weight. The captures are separate runs and the smoke moves between them.

| View | Sum, earlier / revised | Median, earlier / revised |
| --- | ---: | ---: |
| Wreck | 0.838 / 0.943 | 0.756 / 0.815 |
| Looking up the shaft | 0.880 / 0.989 | 0.722 / 0.796 |

Repeating two 64-frame turns with both modes limited to 24 FPS gave a 99th percentile change of 2.34% and 2.52% in the traced light versus 2.84% and 3.55% in stock. None of the 154,324 traced pairs with at least 80% overlap crossed the 40% or 250% thresholds. This leaves two visible risks. Stationary light varied more (1.13% versus 0.50%). Where less than 5% of the previous segment remained, changes were larger (33.6% and 41.7% versus 5.7% and 10.7%). The brightness of the main shaft is close, but the surrounding haze is still darker. A separate 41-second turn ran all 985 frames with volume lighting, aerial perspective, clouds and RR. It recorded no missing opacity masks or known stock lighting programs.

### Fog at foreground edges

The indirect fog pass traces one proposal per 4 × 4 × 4 block. The old shader allowed rays to start up to two slices past the visible fog. A ray starting behind an object could then compete with visible paths. Proposals now stay inside the visible part of the block. When the chosen column is closed, the pass tries the deepest open column in that block. It skips fully hidden blocks and clips the final block to the volume depth.

A Vulkan test uses a 13 × 9 × 7 grid. The second layer of blocks starts at slice 4. Two blocks end at slices 2 and 3 and a third has just one open column ending at 4. The old shader produced proposals for both hidden blocks. Across eight frames the revised shader produced none for those blocks and kept a proposal for every open block, including the partial right and bottom edges.

A moving edge can hide one corner of a four-column lighting sample. The history filter now blends the visible corners with their original relative weights. The two depth slices of the sunlight pass each check their own sampling position. The previous shader could trace the sun from inside the object even after choosing an open column for bounced light.

The nearest column can also be the one that disappears. Dropping the whole footprint at that point caused a sudden loss of light at moving edges. The revised filter keeps the visible taps even when the nearest one is hidden. It retains the usual amount of history while at least half the footprint remains, then fades toward the current measurement. Each tap also fades over the final half slice before its depth limit.

A Vulkan test reprojects a red shaft toward a foreground object with no light in the new measurement. The values below come from the fog texture before composition and reconstruction. One cell spans the distance between two adjacent fog columns.

| Shift in cells | Previous filter | Revised filter |
| ---: | ---: | ---: |
| 0.499 | 0.844 | 0.844 |
| 0.501 | 0 | 0.836 |
| 0.750 | 0 | 0.422 |
| 1.000 | 0 | 0 |

A Vulkan test leaves one column open and aims it at the peak of a phase function. The previous shader returned 1.36 in place of 6. The revised shader stayed within 0.07 of 6 for both layers in all four sample positions. A separate test checks the history weights where a wall clips one corner.

Daylight could also pass through fog at full intensity near a foreground edge. If a wall hid all four usual material samples in a 4 × 4 block, a visible sliver could lose its fog. The original RTX 4090 test transmitted 100% of a unit beam through two metres of fog with extinction 0.5 per metre. The expected transmission is 36.8%. With the fallback to nearby open columns, all 16 opening positions passed within 1.5 percentage points on both the RTX 4090 and RTX 3090. The test puts absorbing material only in visible columns and checks three slices, including the last partial depth block.

Two more Vulkan tests cover rounding at the upper end of a random interval. In the first, only the middle of three projectors illuminates the fog. Adding a random offset just below one to the middle index rounded up to the last index. The old shader skipped the middle light and a reconstructed sample fell from 1 to 0.5. Full light lists now use integer indices. Partial lists still sample across the full range.

The second test closes a 4 × 4 group of columns beside a single opening. A bounced-light sample rounded into that opening and the old shader generated a path for the closed group. The renderer now keeps jittered positions inside the selected footprint, including when a sample moves to an open column. Both failures reproduced on the RTX 4090. These tests target specific sample positions. They do not measure how often either error occurs in play.

The movement results below used an earlier diagnostic. Whenever one corner was clipped, it sampled the nearest column for the previous frame. The renderer already used the visible neighbors. The current diagnostic uses their relative weights for both stock and traced captures. This affects the reported change near silhouettes. It leaves the rendered image and the stationary measurements unchanged.

A regression test moves a probe by a quarter of a cell along each image axis. Its right neighbor has intensity 4. A wall hides the lower neighbor after the first slice. The expected average intensity is 0.89835 over seven slices. The old diagnostic reported 0.10714 on the RTX 4090. The shared filter returned 0.89835 on both the RTX 4090 and RTX 3090.

In another pair of 64-frame turns at the wreck on the RTX 4090, the 99th percentile change fell to 26.2% and 32.8% in the group with less than 5% overlap. Stock measured 5.6% and 10.8%. These 613 traced comparisons are mostly short segments along the screen edges. The 156,576 comparisons with at least 80% overlap measured 2.29% and 2.63% versus 2.82% and 3.48% in stock. No traced sample in either group crossed the 40% or 250% thresholds. Stationary light still varied more at 1.31% versus 0.50%. The close view of the shaft gave 0.996 times the stock total and a median ratio of 0.798. These are measurements of fog lighting before image reconstruction.

We widened the filter for bounced light in the three depth slabs closest to the camera. It shares the input samples across an 8 × 8 workgroup and filters horizontally and vertically. Direct sunlight keeps the original footprint. Two more turns in each direction gave the following 99th percentile changes.

| Visible overlap | First turn / return | Repeat / return |
| --- | ---: | ---: |
| Under 5% | 12.6% / 20.1% | 14.1% / 18.1% |
| At least 80% | 2.16% / 2.40% | 2.12% / 2.32% |

None of the 302,359 well-matched pairs crossed the 40% or 250% thresholds. Stationary variation was 1.27% and 1.33%. The shaft’s total was 1.001 times stock, its median ratio 0.792. In separate 41-second camera turns, the median GPU time for the whole fog pass was 1.060 ms before the wider filter and 1.037 ms with it. The difference is small enough to be run-to-run variation. All 981 frames in the second turn had fog history and RR, with five late cloud recordings and no missing masks or known stock lighting draws.

### Thin shafts and the end of a camera turn

The volume pass samples one corner of each 2 × 2 tile on each depth slice. A steady view now gives that corner more weight than the interpolated samples. The four corners rotate through a full cycle. In this earlier test, large lighting changes kept the ordinary response. The [updated filter](#keeping-light-and-shadow-separate) treats bright and dark samples equally. An exposed surface with no visible history uses the current sample immediately. During camera motion the shader relies more on valid reprojected indirect light. After a turn the fine and coarse grids both briefly give extra weight to new light.

The comparison used a close view of the shafts above the pointed hull at the wreck on Linux, native 3840 × 2160 DLAA with a 24 FPS limit. The [fog diagnostics](build.md#comparing-hair-and-fog) measure incident light before the final composition. For moving comparisons they skip the first frame and require a displacement of at least half a grid cell. The minimum light level was 100 in the diagnostic’s scene units.


We recorded four turns per mode, each lasting 64 frames. The table shows the median of the four 99th percentiles. The middle columns compare the light in the part of the column visible in both frames, using the absolute difference divided by the average. The last column weights the difference by overlap and divides it by the light in the entire current column.

| Shared length | Traced pairs | Stock change | Traced change | Share of current column, stock / traced |
| --- | ---: | ---: | ---: | ---: |
| 80% or more | 334,657 | 2.10% | 1.84% | — |
| 20% to under 80% | 24,286 | 2.81% | 3.33% | 1.46% / 1.88% |
| 5% to under 20% | 7,390 | 3.27% | 8.80% | 0.68% / 1.27% |
| Below 5%, excluding zero | 1,293 | 2.76% | 5.31% | 0.06% / 0.11% |

None of these traced comparisons fell below 40% or rose above 250% of the previous light. This test misses newly revealed parts of the scene. When the camera was still, across four recordings per mode, the average coefficient of variation for lit columns with stable depth was 0.86% traced and 0.13% stock.

Recovery after a turn takes several frames. We compared four-frame averages with the final 12 frames of each recording. The results are the median 99th percentiles over four stops with the previous filter and six with the current one. The last column measures the change between consecutive frames over the first 16 steps. Recovery is faster at the cost of bigger steps.

| Filter | Columns | Frames 1–4 | 9–12 | 17–20 | 25–28 | Step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous | 9,044 | 29.17% | 20.94% | 15.73% | 11.05% | 1.97% |
| Current | 13,514 | 27.17% | 15.48% | 11.00% | 7.41% | 2.88% |

### Sunlight scattered twice

The first and second scattering events for the sun share a visibility test. Previously the second event went through the wider filter for indirect light, which blurred the shafts and let light cross shadow boundaries. Both events now stay on the grid with separate visibility for each depth slice. The second event keeps its wider angular distribution. No extra rays are needed.

We measured the shafts above the hull in two sweeps on a Linux RTX 3090 at 3840 × 2160 DLAA. For each screenshot we took median brightness along 444 lines pointing toward the sun. We averaged the profiles and subtracted the mean of the neighbors 18 pixels to either side of each line. Contrast is the mean absolute difference. The last column compares those signed differences to stock. All brightness values use a 0–255 scale.

| Version | Frames | Mean brightness | Contrast | Mean absolute error in contrast |
| --- | ---: | ---: | ---: | ---: |
| Stock | 26 | 116.48 | 1.35 | — |
| Wider filter | 26 | 109.04 | 0.99 | 0.47 |
| Separate slices | 19 | 109.23 | 1.37 | 0.34 |

The shafts stand out more clearly, though the area is still dimmer. After normalizing each frame to the same mean brightness within each version, the average standard deviation of the differences rose from 0.28 to 0.29, against 0.22 in stock. Smoke and debris also move between frames.

We repeated four 64-frame turns per traced version at a 10 FPS limit to keep frame pacing comparable on this GPU. For columns with at least 80% overlap, the median 99th percentile change rose from 1.79% to 1.83% across 96,819 and 96,721 pairs. At 5–20% overlap it fell from 10.85% to 9.25%. After stopping, the 99th percentile change between successive frames rose from 2.77% to 2.87%. The first four frames were still about 28% away from the final average at that percentile.

### Slow changes in fog brightness

BG3PT stores the light in each fog cell in a 32-bit RGB texture. A small update can round back to the same value every frame, leaving an imprint of a previous light level. BG3PT now varies the rounding threshold over time during history reuse. The three channels use the same threshold fraction. Adjacent cells start at different points in the cycle. This uses the existing history and adds no rays.

A Vulkan test with a 13 × 9 × 7 grid lowers a uniform light from 1 to 0.90625, then tests the reverse change from a fresh history. After 64 frames the previous shader still missed the lower target by 0.03125 in red and 0.06250 in blue. These are the mean absolute errors with the new rounding, measured over all 819 cells on Linux with an RTX 3090 and an RTX 4090.

| Target | Red | Blue |
| --- | ---: | ---: |
| 0.90625 | 0.00128 | 0.00164 |
| 1 | 0.00068 | 0.00021 |

The filter can read one history cell directly during stationary interleaved sampling. The reprojection already checked the centre column and its depth. A Vulkan test places a bright red stripe beside dark columns, offsets the projection by one eighth of a cell in each direction and checks all seven depth slices. The adjacent columns stay dark. A quarter-cell pan still uses the visibility-weighted filter.

In an isolated 427 × 240 × 128 test on the RTX 4090, the median GPU time for fog lighting and filtering on a fixed view went from 0.427 to 0.410 ms. With a reprojection offset it went from 0.419 to 0.418 ms. The timer starts after the density grid is ready and ends after the final history filter. Each version ran four times with 76 timed frames per case, using both open and striped depth limits. Checksums of the visible cells on slice 61 matched in all four cases.

### Keeping light and shadow separate

The steady fog filter used to give a bigger update to a dark sample than to a bright one equally far from the running average. It divided the difference by the sum of the two values. In a partly lit column this could dim the beam and brighten its shadow. The revised filter bases the weight on where the ray was measured. When the camera settles, an exact measurement contributes 11%, interpolation along one axis contributes 3.5%, and interpolation along both axes contributes 1.5%. While the camera moves, the shader keeps the original response.

The Vulkan test alternates incident light between 0.25 and 1.75, giving each of the four sampling positions both values. After 32 frames it averages the next 48. A second test places beams one column wide on every other column. Each frame samples only one side of a 2 × 2 tile, so a filter that forgets the sampling location can turn the stripes into uniform gray.

| Steady view, incident light | Reference | Earlier | Revised |
| --- | ---: | ---: | ---: |
| Alternating light, mean | 1 | 0.826 | 1.001 |
| Lit columns | 1 | 0.429 | 0.740 |
| Shadowed columns | 0 | 0.380 | 0.261 |

The revised results matched on Linux with an RTX 3090 and an RTX 4090. These measurements use a 13 × 9 × 7 grid before reconstruction. Thin beams still lose contrast. The fixed weights also slow the response when a light really goes out. After 64 dark frames about 3.3% of the original light remains in the test.

At the wreck, the 4090 measured light in the upper-left 16 × 16 columns of the 64 × 36 probe grid, looking toward the sun at native 4K DLAA. We kept columns with mean light above 100, stable depth and more than 80% overlap. For each 64-frame recording at a 10 FPS limit we took the 99th percentile of the change between consecutive frames divided by their average.

| Stationary view | Recordings | Average of the 99th percentiles | Mean coefficient of variation |
| --- | ---: | ---: | ---: |
| Earlier filter | 4 | 2.82% | 1.49% |
| Revised filter | 2 | 2.39% | 1.40% |

This measures the light before the final image. In a separate, shorter check of the displayed shafts, we repeated the 444-line measurement above. Contrast rose from 1.40 to 1.64, compared with 1.40 in stock. The mean absolute error in contrast grew from 0.37 to 0.44. Four stock frames, four earlier traced frames and eight revised frames completed before the test stopped for low free video memory. The traced shafts were still about eight brightness levels darker than stock on an 8-bit scale. The change improves the stationary light estimate, but the displayed beams can have too much contrast. This test did not cover camera motion.

### Direct light through small gaps

The renderer traces one direct ray per 2 × 2 group of fog columns at each depth. When a wall covers the chosen column, another visible column in that group receives the ray. Both the reconstruction and the stationary history weight now follow that measurement. The change uses the same ray budget.

A Vulkan test alternates incident brightness of 1 and 0.5 between groups. All 15 nonempty visibility patterns occur in the grid, which also has a partial row and column. The old reconstruction missed the measured brightness by up to 0.25. With the new filter, the maximum error before history reuse is 0. A second pass starts from a uniform history of 0.75 and checks the 11% update on the measured column. The largest error was 0.0041 on both the RTX 3090 and the RTX 4090 under Linux. This isolates the filter from noise in the lighting estimate.

### Indirect light in fog

A lit probe can point at a surface whose back faces the next fog cell. Reconnecting that path contributes zero, just like sampling a dark surface. Previously a failed reconnection could remove the draw from the average entirely and brighten the remaining directions. The estimator now counts every probe that took a sample. A probe fully hidden behind a wall still adds no draw.

A Vulkan test reads the unfiltered result for a single visible sky sample. Adding a black sample or an unusable surface connection must halve the result. Adding a clipped probe must leave the result unchanged. The earlier shader failed the surface case.

### Indirect history at narrow openings

One indirect fog sample covers four columns by four rows and two depth slices. A solid surface can hide the middle while a sliver of fog is still visible. The filter now measures motion at a visible point in that footprint. It applies the displacement to the original centre, so a stationary view keeps sampling the same lighting. It still checks that the chosen point was visible in the previous frame.

The Vulkan regression opens one of the 16 columns at a time, leaving only the nearer depth slice exposed. The old filter dropped history even when the opening stayed in place. The new one keeps it for a stationary opening and rejects it if that opening moves to a different column. It also checks a partial footprint at the viewport edge.

With both slices open, the centre of a 4 × 4 tile sits on a corner shared by four columns. The filter used to check one column and project from that corner. Moving the projection by an eighth of a column could discard the history of a visible shaft or accept light from an adjacent opening. The shader now projects from the centre of the column it tested. It still applies just the motion to the lighting sample. The test checks retention and rejection with a shift on each axis.

### Partial tiles at the edge of the fog grid

The last indirect tile can be narrower than four columns, shorter than four rows, or only one slice deep. The spacing between tile centres shrinks at that edge. The filter now maps this shorter interval to the distance between two samples in the history texture. A fixed camera no longer pulls light in from the next tile each frame.

A 13 × 9 × 7 Vulkan test gives the visible tiles green history and leaves their neighbours dark with the same weight. The former filter lost green at the bottom right corner. The corrected filter retains it and still rejects light from a closed opening.

On an RTX 4090, a synthetic 427 × 240 × 128 fog grid had median GPU times of 0.479 ms for the previous pipeline, 0.487 ms with the redirected direct rays and 0.490 ms with both changes. Four runs per version covered flat and striped depth maps with both stationary and moving projections. These timings cover medium preparation and fog lighting.

A later fix uses the same tile centres in the final reconstruction. The depth filter now applies both offsets in fine slices before looking up the coarser samples. In a separate test, only the last column carries red, the last row green and the last slab blue. At the bottom right the old coordinates gave the outermost tile just 62.5% of the weight on each screen axis. The GPU test checks all 819 cells against the expected color ramps, including both depth taps.

### Hair at the wreck

The strand shader and RR guide now apply transmittance once for light passing through a strand and twice for paths with one internal reflection. In a synthetic test, halving the strand transmittance left 50.3% of the transmitted signal.

The table shows mean brightness in the final 8-bit image, sampled at the hair material coordinates in matched views of the same save. Poses, exposure and strand coverage can change while switching modes.

| Character | Wide, stock / traced | Close, stock / traced | Front, stock / traced |
| --- | ---: | ---: | ---: |
| Tav | 139 / 140 | 137 / 149 | 134 / 142 |
| Astarion | 112 / 109 | 111 / 107 | 126 / 121 |
| Shadowheart | — | 22 / 25 | 55 / 53 |

In the first Steam test, Tav’s close view averaged 227 and 55% of the hair samples exceeded 235. No sampled hair in the revised close view exceeded 235. The rear view still has less contrast than stock. These comparison images use 4K DLAA on the Linux RTX 3090. The shader estimates strand escape at 41% and limits broad scattering by the remaining energy after transmission. The same escape estimate feeds the RR guide.

### Dark hair and daylight exposure

The [strand model](design.md#hair-and-fabric) now restores light on dark outer strands when the material has weak scattering. At the Lodge, a red-haired character in profile averaged 75 versus 77 in stock in a fixed 70 × 84 pixel patch. From the front, samples of that material averaged 79 versus 91 in stock. The other character’s brown hair averaged 145 versus 147. The red hairline still looks too dark from the front.

Pale hair exposed a separate problem with [cloud brightness](#directional-tint-and-the-cloud-layer). The table shows medians of frame means on an 8-bit scale from native 4K DLAA on the RTX 4090. Each measurement used six captures per mode, or five for the earlier cloud limit. The material mask was sampled at half resolution and eroded three times to avoid the background. The image and mask come from nearby frames. Poses, coverage and flame brightness change, especially in the front view.

| View | Stock | Earlier cloud limit | Revised lighting |
| --- | ---: | ---: | ---: |
| Tav from behind | 141 | 168 | 150 |
| Tav from the front | 151 | 156 | 150 |
| Blue-black hair at Emerald Grove | 45 | — | 46 |

At the rear camera the ratio of traced to stock pre-exposure fell from 1.24 to 1.00. The average is closer, but the left side of the hair remains too bright and the right side lacks highlights. At the Grove the 99th percentile was still higher than stock (116 versus 99).

The 4K comparison at the wreck sampled 2,253 matched locations with a mean absolute brightness difference of 6.73. Looking up the shafts, the difference was 7.13 over 2,030 locations. Two 64-frame turns at 24 FPS gave 99th-percentile changes of 2.37% and 2.14% for traced fog with at least 80% overlap. None of those 167,257 pairs fell below 40% of the previous signal or rose above 250%. With under 5% overlap the 99th percentiles were 4.30% and 6.76%. This measures incident light in sampled segments, so a good result can still miss a visible defect in the final image. The shafts look warmer and the surrounding smoke looks darker than stock.

### The direction of light on a hair bundle

A strand can run in the same direction on opposite sides of a head. Using the strand axis alone gave those surfaces the same response, even when only one side faced the sun. The [revised model](design.md#hair-and-fabric) also uses the surface normal.

For Tav at the wreck on the RTX 3090 we recorded the image and the material mask from the same frame at native 4K DLAA. The first three columns of measurements give the median of the per-frame mean brightness on an 8-bit scale. The last two give the mean absolute difference from stock across four horizontal groups of hair samples. The party and the flames can move between frames.

| View | Stock | Earlier | Revised | Earlier error | Revised error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Behind | 141.8 | 156.9 | 145.3 | 19.3 | 7.8 |
| Front | 145.3 | 147.6 | 143.9 | 10.2 | 5.7 |

The rear comparison used 6 stock, 6 earlier and 8 revised frames. The front used 5, 6 and 6. The four-group error still improved when dropping any one frame. At the rear, the left quarter remained too bright (141 versus 130) and the right quarter too dark (151 versus 158).

At the Lodge the result was mixed. In three frames per mode, the red hair went from 76.6 to 91.6 against 84.8 in the game. The quarter errors averaged 9.0 before and 9.4 after, with brighter highlights. A nearby character’s brown hair still looked too dark. The samples here are too small to establish an improvement across dyes.

A separate Vulkan test sampled 2,304 directions under uniform white illumination. With the new response held fixed, the standard deviation of the estimated light fell from 0.436 to 0.252 when the sampler favored the outer face of the bundle. This measures a single draw before visibility, reservoir reuse and reconstruction.

### Foliage and fog in daylight

The [leaf transmission model](design.md#light-through-leaves) reads a profile from the clustered material table. The Vulkan test selected the last of 256 profiles. Increasing the thickness from zero to three diffusion lengths reduced the red signal from 0.254 to 0.074, a ratio of 0.292 against the analytic 0.288. Updating the profile to black removed the transmitted signal. The tests also exercise colored GI, invalid entries and replay after a rejected cluster sequence.

These Linux captures use stock and mode 8 at 3840 × 2160 with DLAA. Each sample is a matched surface in a pair of final screenshots. The last three columns use 8-bit display values. Exposure, vegetation and clouds can change between captures. These values flag visible differences. Ray tracing can produce different shadows and bounced light even when the input materials match.

| Scene | Matches | Stock luma | ReSTIR luma | Mean absolute luma difference |
| --- | ---: | ---: | ---: | ---: |
| Forest | 1,525 | 84.00 | 84.21 | 10.96 |
| Under the canopy | 1,380 | 80.41 | 78.99 | 12.83 |
| Bloomridge Park | 1,715 | 92.44 | 100.77 | 18.81 |
| Emerald Grove stairs | 2,188 | 66.00 | 74.98 | 15.47 |
| Goblin Camp | 2,092 | 70.02 | 80.66 | 12.99 |

The forest still has too much blue in the distance. In the canopy view, the integrated blue fog signal on paths of at least 90 m was 1.87 times stock before exposure. Separate direct and indirect runs gave 0.37 and 1.50 respectively. In the park, paths shorter than 15 m were dimmer than stock. Use `tools/fog.py --compare-sections` to check the linear channels before and after exposure.

Two 41-second turns at a 24 FPS cap each covered 984 frames. Lighting, fog history and RR were present throughout both. Emerald Grove had no missing masks. The park had four frames with missing masks, up to 13 per frame. Two cloud recordings in the grove and three in the park arrived late. The frame cap lets us test continuity. See the uncapped runs below for throughput.

### Attenuating the incoming daylight

In the homogeneous fog test, a unit isotropic sky produced 1.016 in clear air and 1.020 with scattering but no absorption. With absorption alone at optical depth one, the measured ratio was 0.370 against the expected 0.368. The direct-only test now reads the same material as the full pass.

In two forest captures looking along the same path, the far blue signal before exposure changed from 1.68 to 1.58 times stock. After exposure it was still 1.80 times stock. In a separate canopy view, extending the local path from 12 to 32 m changed the far blue ratio from 1.74 to 1.73. This leaves most of the excess blue unexplained. Two more turns in the park covered 2,473 frames without a missing mask. The earlier intermittent failure remains open.

### Overcast and indoor comparisons

Six more saves loaded on a second Linux PC with an RTX 3090. The comparison uses the same native 4K DLAA method as the foliage test. These measurements precede the change to leaf transmission and the attenuation of daylight in fog. For each scene, `tools/test-linux --scene NAME` targets the position of the first party member in that save. A teleport does not reproduce the save’s camera or story state.

| Scene | Matches | Stock luma | ReSTIR luma | Mean absolute luma difference |
| --- | ---: | ---: | ---: | ---: |
| Sussur Tree | 2,224 | 86.64 | 84.39 | 8.22 |
| Moonrise Towers docks | 1,985 | 87.81 | 85.53 | 9.40 |
| Reithwin Tollhouse | 1,952 | 60.72 | 89.87 | 29.15 |
| Jannath’s Estate | 2,009 | 87.47 | 98.58 | 22.49 |
| Flymm Cargo | 2,109 | 89.79 | 89.46 | 11.39 |
| Devil’s Fee | 2,169 | 41.59 | 33.67 | 9.73 |

At the tollhouse, average sun visibility agreed within 0.3 percentage points, but the integrated fog had 1.77 times the green signal of stock before exposure. In the estate courtyard, 110 of 1,581 matched receivers saw sunlight through the ray scene where the stock mask transmitted at most 20%. Inside the shop, both sun tests were blocked on all 1,989 matched samples. Indirect lighting there still looks dark and warm.

The 41-second turn at the tollhouse recorded 612 frames with lighting, volume history and RR present throughout. There were 39 late cloud recordings and no missing masks. On quitting after the test, the headless Gamescope process exited with signal 11. The system journal identified Gamescope after the game process had exited. The cause has not been established.

### Cloud brightness in overcast areas

The old cloud pass treated every positive weather brightness as full sunlight. Replacing that switch with a limit on the incident beam reduced the excess indirect light at two fixed cameras. The table compares each pass with a stock capture from the same camera at native 4K. A ratio of 1 means equal energy. Surface values sum the diffuse and specular terms at matched receivers. Fog values integrate green light through the visible medium. Both are measured before exposure.

| Camera | GPU | Surface before | Surface after | Fog before | Fog after |
| --- | --- | ---: | ---: | ---: | ---: |
| Reithwin Tollhouse | RTX 3090 | 1.65 | 1.12 | 1.73 | 1.36 |
| Moonrise Towers docks | RTX 4090 | 1.51 | 1.13 | 1.70 | 1.32 |

At the docks, the ratio of traced to stock pre-exposure changed from 0.58 to 0.76. That left integrated green light within 1% of stock **after** exposure in both captures. Across 1,967 matched pixels the new final image averaged 86.35 versus 88.40 in stock. Mean absolute brightness error was 7.12 on an 8-bit scale. Moving water, fog and slight changes of position make separate captures differ.

At the tollhouse the exposure ratio reached 1.00, leaving a visible excess. In two separate captures direct fog lighting accounted for 78% of the stock green signal and indirect lighting for 54%. The combined capture was taken at a different instant in the animated fog.

The figures use a development build with a switch between the two light levels. The current shader uses the second setting. Further testing at the tollhouse stopped when free video memory fell to 2.24 GiB. During forced compositor shutdown, the system recorded segmentation faults in both the game and Gamescope. No core was available to attribute the failure.

### Directional tint and the cloud layer

A single limit on the strength of the sun also dimmed clouds at the wreck. The game raised the exposure in response, which made pale hair much brighter. Some skies supply an extra directional color close to unit luminance. For that group the mod compares the weather limit with the light falling on a horizontal layer at cloud height, accounting for solar elevation, tint and atmospheric extinction. It does this in scene units before pre-exposure. A zero color keeps the previous calibration, and intermediate values blend the two estimates. This distinction comes from the sampled weather states. It may need revisiting for other skies.

Irradiance and scalar limits were tested alternately in the same 4K session. Mean absolute brightness error on an 8-bit scale fell from 11.61 to 11.32 in the forest, 14.91 to 14.24 in Blighted Village and 11.76 to 11.16 at Rosymorn. Using the projected value everywhere would have made several zero-color skies worse. At Emerald Grove the error rose from 14.24 to 15.33 and at the Lower City docks it rose from 15.18 to 15.93. Those skies retain the scalar limit. Changes below a level can be hard to distinguish from moving weather.

### Follow-up with the weather limit enabled

Five more native 4K DLAA comparisons on the RTX 3090 used the weather limit, the updated leaf transmission and attenuation in fog. Each scene used a separate save. The table measures the final image at matched receivers. Character animation and moving shadows contribute to the differences.

| Scene | Matches | Stock luma | ReSTIR luma | Mean absolute luma difference |
| --- | ---: | ---: | ---: | ---: |
| Reithwin Tollhouse | 1,871 | 61.68 | 75.94 | 14.40 |
| Goblin Camp | 2,081 | 71.28 | 75.04 | 8.88 |
| Blighted Village | 2,193 | 81.92 | 82.93 | 15.15 |
| Bloomridge Park | 1,677 | 92.43 | 100.93 | 19.11 |
| Jannath’s Estate | 1,940 | 87.46 | 95.91 | 20.19 |

The tollhouse mist still had 38% too much green light before exposure. In the village, the average luma concealed an almost black stump at the lower edge. All 16 samples on its cut surface were in direct shadow in both captures. Their combined diffuse output was 2.3% of stock before correcting for the difference in exposure. Their independent indirect samples had no sky visibility. Excluding all additional shadow casters lit the stump but also erased the shadow of the tree on the road.

A video memory warning interrupted the launcher during startup. The game continued in the isolated session. Gamescope crashed on shutdown after the captures. The journal for that exit identified Gamescope and recorded no game crash.

### Tent shadows and additional interiors

At the wilderness camp two instanced boxes crossed the lower half of a tent. Neither box left its material in the camera samples. Converting their bounds to solid triangles blocked paths to the sky and the sun. The capture now leaves that specific 36-index draw in the raster pass and skips its triangles for tracing. Other indexed draws, other shaders and the game's dedicated dark blockers still cast shadows.

On the first tent, eight patches matched in all four captures in probe columns 16–19 and rows 7–9. Mean display luma rose from 14.0 to 50.5. Stock measured 85.0 and 86.8. The sharp black band disappeared, though the interior remains darker. Across 1,799 common patches in the whole view, mean absolute error against the second stock capture fell from 17.14 to 16.07. Two stock captures differed by 1.62 on average. Clothing, movement and exposure can affect individual patches.

The table uses fresh pairs at native 3840 × 2160 with DLAA. Each measurement averages 15 × 15 pixels around a probe with a matching surface. Values are display luma on a 0–255 scale. Both camp pairs in this table used the box fix.

| View | Matches | Stock | BG3PT | Mean absolute difference |
| --- | ---: | ---: | ---: | ---: |
| Wilderness camp | 1,971 | 124.30 | 120.48 | 16.54 |
| Wyrm’s Crossing campsite | 1,828 | 112.60 | 108.14 | 6.96 |
| The Risen Road | 1,575 | 111.09 | 109.60 | 12.48 |
| Soft-Step Trial | 2,181 | 42.61 | 38.65 | 7.84 |
| Moonrise throne room | 2,068 | 67.54 | 79.46 | 12.29 |

For the throne room, one zoom step cleared a foreground beam in both views. The room remains too bright, particularly around the throne and pillars.

### Cutaway trees in Blighted Village

The cut end of a trunk looked almost black. The camera saw the stump, but many rays leaving it hit the inside of a complete tree supplied for shadows. For that pair of shadow shaders, first bounces and connections to reused GI samples now ignore the back faces of the hidden mesh. Direct shadows, visible geometry and other casters still work from both sides. A Vulkan test reverses the winding of a half plane and checks those cases separately.

At 3840 × 2160 with DLAA, the 20 matched patches in columns 27–31 and rows 29–32 had mean display luma 13.77 before the change and 52.59 afterwards. The two stock captures measured 74.59 and 74.46. Against the latter, mean absolute error in this region fell from 62.97 to 24.58. All 16 matched probes on the cut surface still found a blocker towards the sun in both versions.

This is a local improvement. Across 2,114 matched patches in the full view, mean absolute error changed from 15.75 to 15.89. The two stock captures differed by 0.56 on average. The stump remains darker than stock.

### Tree shadows at Jannath’s Estate

Light passed through the leaves above the steps and left bright patches on the shaded pavement. Two groups of tree materials keep texels at 2/9 or 1/3 opacity. The ray tracer used half opacity for both. It now applies the matching threshold when it fills the material cache, including on the corresponding camera draws. A test traces rays through the two adjacent 8-bit values on either side of each threshold.

We loaded the same save twice on a Linux RTX 3090 at 3840 × 2160 with DLAA. For each build we recorded the shadow rays in three frames and took a stock reference. We kept points on the same surfaces across all captures where the stock sunlight visibility was below 5% or above 95% and the dot product of the normal and sun direction exceeded 0.2. The table counts a disagreement when at least two of three traced rays disagreed with the stock classification.

| Stock lighting | Matched points | Earlier disagreements | Revised disagreements |
| --- | ---: | ---: | ---: |
| Shade | 929 | 70 | 2 |
| Direct sun | 234 | 15 | 17 |

A separate comparison used the final image and the same 1,798 patches across all four screenshots. Mean absolute brightness error fell from 22.49 to 16.65 on a 0–255 scale. The two stock images differed by 1.31. On 945 shaded patches the error fell from 27.67 to 18.88. Shaded surfaces still look cooler than stock. The revised mean differences were −7.32 red, +2.60 green and +7.19 blue.

### Opacity during area loads

Several materials pack multiple images onto a 256 × 256 page. During a load, the previous set can still be in use when a new set arrives. BG3PT now gives these materials priority on 96 pages, up from 32. Ordinary masks can use 128 × 128 pages or borrow the larger pages when both pools fill. The allocation size and 16-frame retention period are unchanged.

On the Linux RTX 3090 at 4K DLAA, earlier loads of Jannath’s Estate and the upstairs room at the Devil’s Fee lost 40 and 23 packed masks respectively. A retest of each area lost none. These failures depend on streaming order. At the Estate, ordinary masks on small pages increased from 8 to 18 in one view. The mean absolute brightness difference from stock on 1,767 matched patches changed from 16.58 to 16.65 on a 0–255 scale.

Two 34-second turns produced 390 and 617 frames respectively. Every frame used replacement lighting, volume history and Ray Reconstruction. There were no missing packed masks or missed camera draws. A separate depth material arrived late in one Estate frame and another arrived late while loading the second area. Cloud data was one frame old on 16 of the 1,007 moving frames.

### Instance counts in diagnostic captures

Of 47 frame traces with matching lighting probes, 24 had an instance count that differed from the recorded acceleration structure build. A draw worker could replace the CPU list before the probe read its size. In the village frame, for example, the trace showed 5,471 instances while the probe reported 5,722. This can assign blockers to the wrong group and affects earlier instance counts. The lighting rays themselves traversed the GPU scene.

The probe and mode 10 now use range markers stored with that scene. A Vulkan regression test changes the CPU count after the build and checks that the original camera and hidden ranges survive in the probe, including GPU deduplication. Another test uses a half-transparent card and verifies that the opaque half is still identified as a hidden sun blocker in mode 10.

### Direct light from a partially sampled list

A synthetic scene has two local emitters. One contributes to the surface and the other has zero intensity. With one candidate per frame, discarding the zero-weight histories favored the bright samples. The renderer now counts a dark estimate when its receiver and source list are still valid. Each cell records a compact identifier for all its emitters. Changes to a light slot or its on/off state invalidate the old estimates, including ones that selected a different light. As with other compact tags, collisions are possible.

| RTX 3090, mean red | Enumerate both | One sample, first frame | One sample, eighth frame |
| --- | ---: | ---: | ---: |
| Previously | 0.019149 | 0.019111 | 0.024913 |
| Retain dark estimates | 0.019149 | 0.019111 | 0.019100 |

The single-candidate tests average eight independent runs. Linux and Windows agreed to the displayed precision on the corrected result. Switching off both lights yielded zero on the next frame. Switching one back on rejected the old history. This case exercises incomplete sampling. The default budget of four candidates enumerates both emitters in this particular scene.

With the normal budget of four, another test moves the single active emitter through all nine slots of a larger list. Sampling at uneven intervals produced a mean of 0.019144 on the first frame and 0.019166 on frame eight. The latter was 0.09% above the 0.019149 reference. Both RTX 3090 systems gave the same result.

Each selected light now records a six-bit hint for its position in the list. Reuse verifies the emitter type and index at that position. If either differs, the shader searches the current list. A GPU test assigns the same list tag to several different arrangements of 66 lights. The only active light is in slot 65, which shares its hint with slot 1. Its samples survived a move to slot 7. Removing the light from the list while keeping it in the light buffer produced zero illumination on the next frame.

### Light through narrow gaps

A synthetic receiver sees an upper hemisphere of constant color through black slats. Translating the receiver across eight periods exposes half of the sky on average. Each tile traces a new path at a rotating pixel, called the pilot. Other pixels reconnect to a compatible path and test visibility. Ray Reconstruction is disabled in this test so the raw samples remain observable.

The earlier shader sometimes multiplied the entire reservoir weight by a large correction when a newly visible path won the selection. The new shader tests the two directions of reuse before selecting a path. If the previous receiver could not have seen the fresh path, only the fresh path receives its share of the weight. A zero-light sample keeps its endpoint for the next frame. A stationary pixel can use its own sample from the previous frame after compatibility and visibility checks.

| RTX 3090, four sequences of 12 measured frames | All pixels | Pilots | RMS deviation | Largest individual sample |
| --- | ---: | ---: | ---: | ---: |
| Earlier correction | 0.450 | 0.489 | 0.319 | 18.38 |
| Weight each candidate first | 0.457 | 0.500 | 0.255 | 4.05 |
| Also reuse the exact stationary pixel | 0.480 | 0.500 | 0.276 | 4.05 |

All quantities use the mean red response of the unobstructed receiver as one unit. RMS measures how far each pixel's 12-frame average is from 0.5. It includes spatial variation. The last row trades a little more correlation between frames for lower bias in the image average. These results concern a specific visibility test. Real scenes can contain much brighter lights and reflections.

Each setting ran the same four sample sequences with six warm-up frames apiece on Windows and a 2 × 2 tile. The older shader failed the peak check. Linux matched the last row to the precision shown.

A pilot behind a slat may have a neighbor with an unobstructed view of the sky. A ray that hits the slat now proposes both the surface and sky along its direction. One endpoint is selected, its sampling probability is accounted for, and each receiver tests its own visibility to the sky. The volume uses the same rule.

| Linux RTX 4090, tile | All pixels | Pilots | RMS deviation | Largest individual sample |
| --- | ---: | ---: | ---: | ---: |
| 2 × 2 | 0.506 | 0.502 | 0.277 | 2.34 |
| 2 × 3 | 0.507 | 0.505 | 0.273 | 2.34 |
| 3 × 2 | 0.503 | 0.501 | 0.272 | 2.32 |
| 3 × 3 | 0.508 | 0.508 | 0.273 | 2.28 |

The 3 × 3 profile previously averaged 0.445 with a peak of 4.52. In a separate test, a solid wall hid the entire sky. Changing the sky from black to bright changed the mean wall bounce from 0.2775 to 0.2779 in this profile.

## Checks across acts

The [isolated launcher](build.md#visiting-a-different-area) can load a scene save or take the party from one save to a location recorded in another. Jumps from the wreck reached the Myconid Colony, the Rosymorn Monastery Trail, Bloomridge Park, Moonrise Towers and the Gauntlet of Shar. In the last two cases a new test save confirmed the destination subregion and coordinates. Quest state still comes from the starting save. Use a scene save instead when the state of a location matters.

The following camera turns used 3840 × 2160 DLAA with a 24 FPS capture limit. Each frame was checked for missing opacity masks, overflow in the camera geometry buffer and offscreen shadow casters rejected by the cache. None were reported in the listed runs. The counts measure coverage of recognized materials and geometry. They cannot detect a material the renderer has never classified.

| Location | Frames | What the comparison showed |
| --- | ---: | --- |
| Rivington | 1,070 | The patterned window now transmits sunlight onto the rug. The lattice shadow is sharper than stock. |
| Astral Plane | 576 | A nearby rock forces the camera forward and back in both modes. The renderer resets its history on those jumps. |
| Moonrise Towers | 1,008 + 745 | After changing acts, small props can reuse larger idle cache pages. Both the first and second turns retained their shadows. |
| Gauntlet of Shar | 816 | Repeating opacity on the temple materials is now tracked during the turn. |
| House of Hope | 841 | Recreating the vertices each frame no longer loses the scrolling material when the colour worker arrives first. |
| Grymforge | 1,104 | A second animated material with a shorter list of controls passed the same coverage checks. |
| Owlbear Nest | 984 | All frames ran surface and fog lighting with Ray Reconstruction. The shafts above the water were brighter than stock. |
| Arcane Tower | 622 | The magic cylinder lights the platform. Some upper corners are darker than stock. |
| Lower City docks | 931 | The painted cutouts kept their masks through the turn. The traced pavement is brighter in sunlight. |
| Lower City stairs | 247 | The larger material buffer held the entire view. The latest cutout test removed the black borders around fallen leaves. |
| Undercity Ruins, doorway | 947 | The camera fade kept the projected material intact. The area around the party is brighter than stock. |
| Undercity Ruins, pier | 876 | The path to the water and the brazier are visible in both versions. |

In the first Undercity view the ratio of summed diffuse and specular light over 2,271 matched surfaces was 1.29. The separate fog comparison was also brighter, with a median ratio of 1.32 across 6,831 columns. At the pier the fog ratio was 0.97 across 6,829 columns. A single level-wide exposure adjustment would affect both views.

Before the changes, Moonrise reported missing masks on 355 of 577 frames and rejected casters on 71. A second turn still had errors. The Gauntlet reported missing masks on all 768 frames. A depth-only camera fade can reveal a character to the player while the wall behind them stays solid for lighting. BG3PT now distinguishes those fades from physical openings and evaluates the opacity of repeated and animated materials separately.

At the stairs, 214 of 546 frames had at least one missing mask. A single view needed 83,630 painted triangles. The renderer now splits larger batches according to the device's compute dispatch limit. In the Undercity, overlapping camera fades used to make otherwise identical masks conflict. That test went from 720 affected frames out of 720 to 101 out of 730 after adding the projected material, then to zero after comparing the constants used for coverage. Both new runs used the RTX 3090. The stairs run had two history resets and seven frames without fog history.

A leaf on the paving exposed a different problem. When a transparent texel lay within millimetres of the ground, the camera depth could make its entire triangle opaque. BG3PT now trusts resolved coverage and consults camera depth only when the material has no coverage information. The black borders disappeared in a repeated 4K DLAA comparison. The count of very dark contacts on sunlit receivers fell from seven samples to zero in the fixed view. Some curled leaves still cast distinct shadows.

The matching Vulkan test places a two-texel card 6 mm above the receiver. Its transparent half transmitted the full 0.265625 reference value and its opaque half transmitted zero. A 42-second follow-up turn at the stairs recorded 317 frames with no missing masks or dropped draws. One frame reset reconstruction and eight lacked volume history. The test stopped after the measurement when another workload left less than 2,400 MiB of VRAM free.

At the docks, the earlier run lost up to 18 masks per frame and reported a loss on all 610 frames. The opacity of these surfaces depends on a painted vertex weight. BG3PT now interpolates that weight on the triangle and evaluates the cutout on the appropriate layer. During the new run the camera turned for 33 of the 60 seconds. Both this run and the Arcane Tower run used a Linux RTX 3090. Use the separate RTX 4090 timings below for performance.

### Cellar, campsite, Reithwin and Elfsong

Four saved positions were loaded directly on Linux with an RTX 3090, native 3840 × 2160 DLAA and a 24 FPS limit. The table compares display luma on a 0–255 scale at matched surface patches in a stock and a traced screenshot. The last column counts frames in a separate camera turn.

| Scene | Patches | Stock mean | Traced mean | Mean absolute difference | Turn frames |
| --- | ---: | ---: | ---: | ---: | ---: |
| Risen Road Toll House basement (`cellar`) | 1,806 | 18.41 | 19.16 | 2.93 | 978 |
| Underground campsite (`stonecamp`) | 2,186 | 56.48 | 64.18 | 8.51 | 828 |
| West of the House of Healing (`healing`) | 1,730 | 28.23 | 38.96 | 14.75 | 712 |
| Elfsong Tavern rooms (`elfsong`) | 2,035 | 35.50 | 41.15 | 6.40 | 712 |

All 3,230 frames recorded traced lighting, clouds, volume lighting and Ray Reconstruction. No tracked stock lighting, missing masks, dropped camera draws or caster overflows appeared. The campsite missed one aerial pass. Eight camera jumps there reset fog history and five reset Ray Reconstruction.

The Reithwin mean hides a very dark patch of ground in the lower left. At one sample the first ray hit was 3.73 m in front of the visible ground. All 32 independent paths there returned zero indirect light. This is a useful check for foreground objects that the game cuts away.

### Ground behind a camera cutaway

At the `healing` position the game cuts through a foreground rock to reveal the ground. The depth pass enabled clipping on four of twelve instances of one mesh. Treating all twelve as solid trapped bounced light. BG3PT now matches depth and colour draws by world transform and uses the active camera volumes for indirect rays on the affected instances. Direct shadows stay solid. The approximation uses the middle of the dither band when entering a surface and its outer edge when leaving. Unmatched or conflicting instances stay solid.

In native 4K DLAA captures on the Linux RTX 3090, the lower-left region covers the first 17 columns of the last 12 rows on the 64 × 36 probe grid. Each sample averages a 15 × 15 pixel patch. The table counts display luma below 3 on a 0–255 scale.

| Capture | Nearly black patches, stock / traced | Mean luma, stock / traced | Mean absolute difference |
| --- | ---: | ---: | ---: |
| Before | 10 / 104 of 204 | 19.42 / 12.11 | 11.66 |
| With cutaways | 10 / 11 of 204 | 19.55 / 23.04 | 9.46 |

The ground is visible again. Across 1,538 common surfaces in the whole view, mean absolute luma error fell from 14.31 to 13.66. The traced view still looks too warm and bright, especially in open areas. A Vulkan regression test draws clipped and solid copies together, verifies indirect light on the clipped side and checks that both copies still block sunlight.

### Last Light Inn and the Rosymorn waypoint

An RTX 4090 comparison used a save at the gate to Last Light Inn and a separate party sent to `WAYP_CRE_Monastery`. Both cameras ran at native 3840 × 2160 with DLAA. The first two columns compare summed diffuse and specular light on matched surfaces before reconstruction. The last two use the median along the camera rays. Lighting ratios are traced divided by stock.

| View | In sunlight | In shade | Fog transmission, stock / traced | Scattered light ratio |
| --- | ---: | ---: | ---: | ---: |
| Inn gate | 1.29 (446 probes) | 1.06 (764) | 0.880 / 0.880 | 1.62 |
| Monastery waypoint | 0.98 (600 probes) | 0.97 (871) | 0.938 / 0.938 | 1.10 |

The Inn path and mist look brighter. Transmission agrees in both views, so changing the density everywhere would also change a property that already matches. Individual shadows can differ even when the sums are close. At the monastery the median of individual ratios in shade was 0.11. The samples include stochastic lighting before denoising.

During a 984-frame turn at the Inn, every frame used fog history. A 984-frame wide turn at the monastery recorded 18 camera jumps of 5.2–6.9 metres in one frame, 18 frames without fog history and 17 reconstruction resets. Moving closer avoided the jumps in a 671-frame turn with continuous fog history and zero reconstruction resets. All three tests ran at the 24 FPS capture limit. All frames used Ray Reconstruction and had zero missed draws, missing opacity masks or stock lighting dispatches counted by the layer.

### Painted surfaces at Wyrm’s Crossing and the monastery

In the market under the arches at Wyrm’s Crossing, the vertex shader reads paint weights separately for each instance. BG3PT now captures the resulting weights and UV coordinates for every triangle. With the previous code, at least one transparency mask was missing on 319 of 956 frames during a camera turn. With the fix, all 1,009 frames kept their masks, volumetric history and Ray Reconstruction. In a separate pair of stills, the sunlit surfaces had 97% of the stock combined diffuse and specular light by sum. The shaded surfaces had 80%. The stalls look darker near the left wall.

The shadow pass for three-layer stone has different texture bindings from the camera draw. Reading those bindings made a difference even when the object casting the shadow was outside the view. In Rosymorn Monastery’s courtyard, open rays on receivers that stock marked as shadowed fell from 138 of 1,870 matched samples to 21 of 1,847. At the Lower City docks, the count fell from 160 of 1,776 to 22 of 1,761. The reverse disagreement rose from 53 to 60 in the courtyard and fell from 34 to 28 at the docks. These counts compare two visibility estimates. Foliage and moving objects can disagree even when both renderers have the geometry.

The camera can see a newly loaded mesh before the shadow pass finishes preparing it. In this case the camera makes a temporary copy. Once both are available, the renderer counts each placement only once. A turn on the Lower City stairs recorded missing opacity masks on 90 of 869 frames before this change and zero of 983 afterwards. The camera jumped by 4.6 to 5.4 metres on 18 frames in the second run. Each jump reset temporal history. The tests in this section used an RTX 4090 at 4K DLAA with a 24 FPS capture limit.

### Painted cutouts at the Lodge

The balcony view exposed a 30,228-index draw whose material applies a cutout only where the vertices carry green paint. Its depth pass includes an extra object block before the texture scale and mask. Reading the shifted bindings restored the cutout on the same draw. Captures on either side of a camera turn showed the valid mask on both visits. A GPU test checks both layouts, including a triangle that should remain solid.

In a 34-second turn on the Linux RTX 3090 at 4K DLAA, the layer recovered 32 delayed masks and reported zero unresolved masks, missed camera draws or rejected casters. All 337 frames used replacement lighting, volume history and Ray Reconstruction. On 17 frames the cloud data was one frame old. This check averaged 9.9 FPS on a shared machine and measured coverage only.

### Late opacity masks

A camera turn at the Lodge exposed two masks 0.51 and 1.50 ms after their colour draws reported a miss. At Emerald Grove another arrived 0.08 ms late. These delays are measured from the miss. They do not tell us how long the renderer had already waited.

A single presentation can contain multiple depth passes. An early pass can be complete before the worker that supplies the requested mask has started. The renderer now checks the pending draw keys against the published depth data and keeps one 3 ms budget for the entire colour pass. A test schedules the replacement after an earlier pass on the same frame and checks both delivery and timeout. An image that arrives after the budget can still be missed.

### Sunlight on the Lower City pavement

The old cloud grid used 64 m cells. It could shade a whole street from samples on opposite sides of a gap in the clouds. For authored masks, BG3PT now takes samples every 4 m around the camera. The two grids use fixed world positions and blend over the last 16 m of the inner region. The volume and surface shaders read the same shadow values.

The table compares the combined diffuse and specular light on matched, sunlit receivers before denoising. A value of 1 means the sum equals the stock sum. Each comparison uses separate 4K DLAA captures. Different characters, exposure changes and stochastic reflections can affect the totals.

| Location | Coarse grid | Local detail | Second sample with local detail |
| --- | ---: | ---: | ---: |
| Lower City docks | 1.93 | 1.26 | 1.45 |
| Lower City stairs | 1.00 | 1.16 | 1.16 |
| Wyrm’s Crossing | 0.97 | 1.06 | 1.08 |
| Monastery courtyard, projected shadow strength zero | 0.97 | 0.98 | 0.98 |

At the docks, the median individual ratio improved from 1.61 to 0.94 and a third capture gave a sum ratio of 1.15. Some sections of pavement are still too bright and shaded stone looks bluer than stock. The stairs show why one exposure change for the entire act would be unreliable. The final images at the docks averaged 86.4 in stock and 90.5 with BG3PT on a 0–255 display luma scale.

### Gauntlet of Shar

Two bright projectors referenced a texture beyond slot 31 in the shared array of cubemaps and 2D textures. The light fell across the entire projection because the old cache never saw that texture. A 32 KiB table now maps sparse game indices onto the existing 32 tiles. The Vulkan test shifts an unchanged texture between slots 250 and 46, checks stale and empty entries and tests surface and fog sampling.

The black disks around the braziers had a second cause. Some lights mix an inverse-square lamp and an area fill. BG3PT now estimates the fill share from the two intensities at half the lamp's radius. The fill follows separate surface and fog shadow controls. A wall still fully blocks a pure inverse-square light.

In a 4K DLAA comparison the [regional lighting check](build.md#in-game-measurements) flagged 43 regions before either change, 33 with the texture fix and 16 with both changes. At 36 samples around the right brazier, mean linear light rose from 13.0 after the texture change to 73.0 with both changes, against 74.6 in the game. The lower right remained darker at 31.8 versus 44.5. All 912 frames in the subsequent turn used ReSTIR, RR and fog history with no missing masks or dropped casters.

### Grymforge landing

The view across the chasm showed a black gap after removing the baked lighting. Most of the visible rock lies outside the local lamps' range, with a black sky above. The primary and independent path estimates both showed very little indirect light. Relaxing local shadows brightened the floor by the brazier and left the gap dark.

BG3PT adds four soft sources in world coordinates near the landing. They are an artistic choice. Their light is sampled on surfaces, bounced paths and in the fog, subject to traced visibility. They taper out away from the cavern and require the dark underground sky. Set `BG3PT_FORGE_LIGHTS=0` to disable them.

With the same camera and pre-exposure, average incident fog light across the 64 × 36 grid went from 27.8 to 64.8 against 65.9 in stock. The ratio of summed diffuse and specular light on matched receivers without a directional source went from 0.63 to 0.96. Individual shadows, moving flames and reflections differ. Neither measurement is a target applied by the renderer.

### Myconid Colony

The colony showed two different problems. A cutout shell around a lantern blocked nearly all of its own light. BG3PT allows for a cover at the emitter end of a ray from a point light with no authored shadow. The allowance is at most 6% of the light's range, 50 cm, or half the ray, whichever is smallest. Solid blockers, more distant cutouts and shadow-casting lights retain full occlusion. The Vulkan test checks each case.

The glowing mushroom caps also lost the light formerly supplied by the irradiance probes. Three spherical sources now illuminate their surroundings. A fourth, linked to character hair, restores the rim light in dialogue. These are artistic choices confined to this section of the Underdark. Set `BG3PT_COLONY_LIGHTS=0` for a comparison.

For diffuse bounces in the colony, Grymforge and the title cave, the renderer samples one of the spheres according to its power and projected area. In the synthetic test scene the two sources measured 2.71 and 5.88 separately and 8.72 together. In two 841-frame DLAA turns at the colony entrance the median indirect pass went from 4.10 to 3.94 ms. All frames retained RR and fog history.

### Offscreen light sampling

At the Myconid Colony, orange points shimmered across a character's hair and face. The scene listed 72 point lights and 54 projectors. For a bounce outside the camera view, two candidates drawn from all 126 sources frequently missed the nearby lamp. When a path did find that lamp it received a large weight. Removing local lighting at bounces eliminated most of the specks. Turning off emission, the extra colony sources, history reuse or diffuse continuation individually left the problem visible.

The [bounce grid](build.md#sampling-at-4k) tests the bounds of lights against world-space cells. The renderer samples from the intersecting lights with the corresponding probability. This keeps the original light intensity, with no limit on the brightness of a path. Synthetic tests cover lights behind the camera, projector-only cells, stale entries and overflow.

In five alternating runs of seven 3840 × 2160 DLAA captures, the mean count of orange outlier pixels fell from **27.86 to 1.86**. Mean RGB level in the same patch was 34.79 and 34.81 out of 255. The measurement covered x = 1820–2259 and y = 315–608. A pixel counted if red exceeded both blue and the median red of its 7 × 7 neighbourhood by more than 18. This checks one visible artifact in one dialogue. Individual bright pixels are still possible.

There is a performance cost in the native 4K dialogue. Across three 433-frame runs at 24 FPS, median GPU time for GI plus reflection refinement was 17.76, 16.67 and 17.78 ms with the grid on, off and on. These were native DLAA captures. See the [4K Quality measurements](#timing) for the lower internal resolution.

## Timing

### Tracking duplicate shadow casters

A mesh can appear in the camera and several shadow cascades. The CPU now reuses the table of placements and rounds transforms consistently on both sides of zero. The table grows on demand. A developer capture reports the number of unique CPU entries as `hostPlacements` in the `rigid arena` line. The wilderness camp frame had 923 entries.

An isolated Linux C++ test timed key calculation and insertion with thread CPU time, including table reset. It rotated the order of the implementations, discarded a warmup round and took the middle of 14 measurements. With 12,500 inputs and every fifth placement repeated, the original code took 630 µs and the new code took 137 µs. A regular grid of 12,500 distinct placements of one mesh took 623 and 135 µs respectively. Keys and unique counts agreed on both sets. These large synthetic workloads exclude game logic, transform readback, GPU processing and waiting for presentation. They cannot establish a frame rate gain.

### Reading mapped uploads

BG3PT reads object transforms and virtual texture coordinates from buffers the game updates on the CPU. On x86-64, aligned translations now use one ordinary vector load. Aligned matrices and texture fields can use [SSE4.1 streaming loads](https://www.intel.cn/content/dam/develop/external/us/en/documents/d9156103-705230.pdf#page=83) with fences on either side. Both paths apply only to [host-visible memory without the host-cached flag](https://docs.vulkan.org/refpages/latest/refpages/source/VkMemoryPropertyFlagBits.html). A widened read must fit inside the descriptor, the backing buffer and the mapped range. The fallback copies just the requested bytes.

In two 32-second camera turns at the wreck with native 4K DLAA and a 24 FPS cap, the old build used an estimated 9.91 and 9.85 CPU ms per frame in BG3PT. The matrix and texture changes alone brought this down to 7.16 and 6.74. The estimate uses 23 seconds of user-space CPU clock samples at 577 Hz per running thread. It sums time in the layer across game threads, so the saving does not translate directly into frame time.

### Bloomridge Park at 4K Quality

In a similar 32-second turn with 2,339,854 grass triangles at the starting position, the full upload change including translations reduced the estimate from **21.48 to 12.51 CPU ms per frame**. Both builds used DLSS Quality on a Linux RTX 4090, with 2560 × 1440 input and 3840 × 2160 output.

The following 60-second runs used the same route with CPU sampling off, no BG3PT frame cap and no frame generation. The baseline was `25d9ce0`. The last column shows GPU time outside the measured stages, including game work and gaps between submissions.

| Build | Frames | Average FPS | Lowest host / GPU 1 s | Host / GPU p99 | Outside stages, median / p99 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 3,725 | 62.07 | 55 / 55 | 24.16 / 18.10 ms | 4.03 / 4.90 ms |
| Baseline | 3,628 | 60.44 | 14 / 14 | 43.08 / 42.47 ms | 4.02 / 30.10 ms |
| Optimized | 3,755 | 62.58 | 56 / 57 | 19.68 / 17.69 ms | 4.03 / 4.81 ms |
| Optimized | 3,742 | 62.35 | 55 / 57 | 24.35 / 18.19 ms | 4.05 / 4.94 ms |

All 14,850 frames had replacement lighting, volume history, aerial perspective and Ray Reconstruction. No missing masks, missed draws, rejected casters, RR resets or tracked stock lighting passes were reported. On 47 frames the cloud pass was late. The renderer used the preceding cloud field. The second baseline run had a long stall outside the timed stages. Other workloads shared the machine, so the results do not isolate the cause of the stall. Both optimized runs averaged above 60 FPS and both dipped below 60 during the turn.

### Memory for static ray tracing geometry

BG3PT used to reserve the full 2,112 MiB for static mesh acceleration structures at startup at the 25,165,824-triangle limit. It now starts with 704 MiB and adds blocks of 256 MiB as needed, up to the same limit. It keeps existing addresses valid for frames still on the GPU. Blocks stay allocated across level changes. The initial allocation is 1,408 MiB smaller. The saving later depends on which areas have loaded.

Across 71 earlier diagnostic logs with usage readings, the median of the highest reported values was 1,412 MiB. The highest was 1,696 MiB. The readings are periodic samples of this pool, so they can miss peaks and exclude other GPU allocations. The log now reports `committedMiB` beside `usedMiB` so they can be checked separately.

The Vulkan regression creates two blocks, checks the first acceleration structure's address after growth and checks that a smaller request can use a gap in the first block. It also simulates a failed allocation and checks that existing storage remains available without repeated allocation attempts.

### Returning grass patches

When a grass patch comes back into view, BG3PT updates it immediately and picks a frame in the three-frame cycle for later updates. Previously the scheduler could overlook work assigned to slots after the patch it found. That put too many updates on one frame. It now counts all active patches except the slot being assigned. Patches that stay visible keep their previous schedule.

A CPU replay used patch sizes and slot order from two Bloomridge Park captures. It simulated every patch coming back after a gap, then repeated the test with 5,000 shuffled orders for each capture. In each trial we counted triangles on the busiest of the three scheduled frames after the initial update.

| Patches | Triangles | Median before → after | 95th percentile before → after |
| ---: | ---: | ---: | ---: |
| 37 | 2,339,854 | 917,847 → 814,499 | 1,096,582 → 880,056 |
| 31 | 2,031,301 | 811,714 → 712,261 | 983,479 → 782,685 |

These counts measure the balance of scheduled work. Actual frame times also depend on how often the patches leave the camera and how much other geometry changes.

### GI visibility queries

Sky connections and connections to finite surfaces now use the same ray query loop. Each keeps its own origin, direction and distance limits. This lets adjacent pixels that chose different kinds of paths traverse the scene together.

The [isolated lighting test](build.md#isolated-lighting-timing) ran at 2560 × 1440 on an RTX 4090, with 72 timed frames per case after warmup and two runs per version in opposite orders. Each row averages the relative change in the median time across nine combinations of zero to two local lights and three blocker arrangements. The total covers GI, resolve and refinement. These timings exclude the game, geometry builds, reconstruction and display.

| Test surface | Resolve time | Total time |
| --- | ---: | ---: |
| Uniform | −3.8% | −2.5% |
| Material stripes | −4.7% | −2.9% |

In the striped two-light case with an opacity mask, the two runs averaged 1.128 ms before and 1.089 ms after. The test with no local lights and an open view was sensitive to the GPU's idle clock. The benchmark now issues 384 extra warmup frames before recording that first case.

### Opacity queries

The shader checks ordinary material tiles before decoding terrain, vertex paint, animation or a packed mask. It also uses the triangle-only layout of the ray scene to skip checking for procedural geometry at each candidate intersection. The GPU test places a card 6 mm above the receiver and checks both sides of the alpha cutoff, the transmitting glass value and the missing-texture fallback.

These are [isolated lighting timings](build.md#isolated-lighting-timing) on an RTX 4090 at 2560 × 1440. Each run recorded 84 frames per case after warmup. We took the median of four run medians per version in alternating order, then averaged the six cases per row across three light counts and two surface layouts. The times include GI, resolve and refinement.

| Pilot spacing | Local lights | Masked card before | After | Change |
| --- | --- | ---: | ---: | ---: |
| 3 × 3, sampled glossy | 0, 1, 2 | 0.770 ms | 0.758 ms | −1.47% |
| 3 × 3, sampled glossy | 3, 4, 9 | 0.993 ms | 0.981 ms | −1.20% |
| 2 × 2, full glossy | 0, 1, 2 | 0.944 ms | 0.931 ms | −1.36% |

All 18 masked cases were faster. The corresponding averages for an open view or a solid half-plane changed by −0.52% to +0.60%. These differences are small in a complete frame. A separate experiment storing sky visibility at the original pilot slowed the resolve pass and was dropped.

### Local light selection

For a one-sided surface, a light behind the receiver has zero weight. The shader counts that proposal without evaluating the BRDF. With the default four proposals, lists with more than four emitters can also reuse the [previously selected light](#direct-light-from-a-partially-sampled-list) with a verified list position hint.

The same 2560 × 1440 test with 3 × 3 pilots and sampled glossy paths gave the following timings. Each row averages the two surface layouts and three visibility cases after four runs per version. The time covers the lighting passes only.

| Lights per cell | Before | After | Change |
| ---: | ---: | ---: | ---: |
| 0 | 0.461 ms | 0.469 ms | +1.68% |
| 1 | 0.592 ms | 0.589 ms | −0.46% |
| 2 | 0.647 ms | 0.649 ms | +0.25% |
| 3 | 0.679 ms | 0.664 ms | −2.11% |
| 4 | 0.690 ms | 0.661 ms | −4.08% |
| 9 | 0.926 ms | 0.864 ms | −6.71% |

Empty cells were slightly slower. Savings were largest for long lists. In snapshots from the game, about 87% of the sampled receivers in the Devil’s Fee and Undercity views had at least six local lights. The Wreck view had about 9%. These snapshots tell us where the change can matter. They do not predict the change in frame rate.

### Specializing the main lighting shader

When starting the renderer, BG3PT asks Vulkan to compile an extra version of the lighting resolve with full lighting, four local light proposals and one spatial neighbour. This lets the driver remove diagnostic views and branches for additional emitters. Custom budgets, diagnostics and views with those emitters still use the general pipeline. It also serves as the fallback if the specialized pipeline fails to compile. Set `BG3PT_SPECIALIZE_RESOLVE=0` to skip the extra compilation.

The Vulkan test replays the same random sequence with empty history and two local lights. The two paths produced identical output bits for every pixel on the RTX 4090 and RTX 3090 in that test.

These RTX 4090 timings use the same build with specialization off and on, at 2560 × 1440 with 3 × 3 pilots and sampled glossy paths. Each configuration covers two surface layouts and three visibility cases. Each run measured 84 frames after warmup. We took the median of the runs for each case, then averaged the six cases. There were two runs per case for 0–2 lights and three for 3–9 lights.

| Lights per cell | General resolve | Specialized resolve | Lighting before | Lighting after | Lighting change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.3353 ms | 0.3282 ms | 0.4648 ms | 0.4577 ms | -1.51% |
| 1 | 0.4514 ms | 0.4339 ms | 0.5901 ms | 0.5734 ms | -2.83% |
| 2 | 0.5057 ms | 0.4864 ms | 0.6477 ms | 0.6294 ms | -2.82% |
| 3 | 0.5173 ms | 0.4978 ms | 0.6638 ms | 0.6436 ms | -3.04% |
| 4 | 0.5158 ms | 0.4997 ms | 0.6607 ms | 0.6452 ms | -2.35% |
| 9 | 0.7116 ms | 0.6815 ms | 0.8594 ms | 0.8290 ms | -3.54% |

These are synthetic GPU times for lighting alone. They exclude scene construction, Ray Reconstruction and the rest of the game.

### Finding the sample in a 3 × 3 tile

The 4K Quality preset shares an indirect sample across a 3 × 3 tile. The specialized resolve now uses constant divisors to find each sample in full tiles. At the right and bottom edges it still rotates through exactly the valid pixels. In a 96 × 64 test with a partial bottom row, all 6,144 pixels matched the general shader bit for bit on both GPUs. Changing either stride during the test selected the general shader.

We repeated the RTX 4090 lighting test above with both versions of the specialized resolve, alternating the order and collecting four runs for each of the six cases. These are fresh paired measurements. The lighting pass saved about 0.01 ms in this test.

| Lights per cell | Variable tile resolve | Fixed tile resolve | Lighting before | Lighting after | Lighting change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 0.5013 ms | 0.4915 ms | 0.6481 ms | 0.6381 ms | -1.55% |
| 4 | 0.5035 ms | 0.4939 ms | 0.6497 ms | 0.6397 ms | -1.55% |
| 9 | 0.6907 ms | 0.6817 ms | 0.8400 ms | 0.8307 ms | -1.11% |

In the game, one 60-second turn through [Bloomridge Park](#bloomridge-park-at-4k-quality) with the current renderer averaged **63.52 FPS** at 4K DLSS Quality on the Linux RTX 4090. The slowest rolling second had 58 presents and 59 GPU completions. The p99 intervals were 18.65 ms and 17.16 ms, respectively. All 3,812 frames had replacement lighting, fog, aerial perspective and Ray Reconstruction. No tracked stock lighting, missed draws or missing opacity masks were reported. Eight frames used the preceding cloud field and one RR evaluation used the previous camera. We excluded a second run because the launcher's low-memory guard triggered. This measures the combined renderer after several changes. It still dips below 60 FPS.

In the same run, 219 of 3,811 GPU completion intervals exceeded the benchmark’s 16.67 ms threshold. The renderer rebuilt geometry after a visibility change in 364 intervals. Of those, 98 exceeded the threshold, with a median of 16.30 ms and a p99 of 17.93 ms across all 364. Another 50 intervals included a periodic refresh, with seven over the threshold. These counts include the rest of the frame. The [benchmark report](build.md) separates rebuild causes so each group can be compared under the same camera movement.

### Keeping nearby rays together

The standard lighting resolve now visits complete blocks of 8 × 32 workgroups together. Each group shades 8 × 8 pixels. The [workgroup ordering technique described by NVIDIA](https://developer.nvidia.com/blog/optimizing-compute-shaders-for-l2-locality-using-thread-group-id-swizzling/) can improve cache reuse. Only the order changes. Pixel coordinates still determine the random seed, pilot location and history address. Partial blocks at the screen edges retain their original order.

We compared both orders in one experimental build on an RTX 4090 in Bloomridge Park at 4K DLSS Quality. Each row is a 32-second camera turn. The middle comparison used shorter blocks, 8 × 16 workgroups. The first and last runs used the original order.

| Order | Frames | Median resolve | Median Ray Reconstruction | FPS | Lowest host 1 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 1,900 | 2.553 ms | 3.818 ms | 59.35 | 40 |
| 8 × 32 | 1,971 | 2.480 ms | 3.819 ms | 61.58 | 43 |
| 8 × 16 | 1,925 | 2.489 ms | 3.818 ms | 60.13 | 45 |
| 8 × 32 | 1,663 | 2.478 ms | 3.812 ms | 51.95 | 35 |
| Original | 1,499 | 2.551 ms | 3.801 ms | 46.83 | 28 |

The 8 × 32 layout saved about **0.07 ms in the resolve** on both passes. Overall FPS varied substantially. The median gap before the first timed stage grew from 0.51 ms in the first run to 4.38 ms in the last. None of the runs maintained 60 FPS for every second.

An additional Vulkan test compares a 197 × 531 image and all four words of every direct-light reservoir against the general resolve. This viewport includes six complete blocks and partial workgroups on both axes. Both 2 × 2 and 3 × 3 GI strides matched bit for bit on a Linux RTX 3090.

### Reading groups of GI rays together

When a diffuse ray continues to another surface, BG3PT queues its state for a second compute pass. Each job has 13 pairs of 32-bit words. Storing each field across 16 jobs lets adjacent GPU threads fetch consecutive words. The first tile starts at byte 128. The queue rounds the last tile up to 16 jobs, adding at most 1,640 bytes to the requested queue size. The buffer is shared with reflections, so a larger reflection allocation already covers that padding.

The Vulkan test compares the queued result to the same paths traced inline. It checks every output pixel and all eight words of each GI reservoir. The first test continues every eligible path. A second sequence runs four frames with Russian roulette and reservoir reuse. The test covers a 96 × 64 frame and a 197 × 531 frame with partial tiles. Changing a saved lamp index in a test build kept the output pixels identical but failed the new reservoir check.

In the [isolated lighting benchmark](build.md#isolated-lighting-timing) we timed just the GI stage at 2560 × 1440 with 3 × 3 pilots. Each row covers 12 cases combining six local light counts with and without material stripes. Both versions included the same experimental hair shader. The fixture has no hair. Times are medians across the cases. The change column takes the median of the individual percentage changes. The test excluded the game, geometry builds, reconstruction and display.

| GPU | Blocker | Before | Grouped | Change |
| --- | --- | ---: | ---: | ---: |
| RTX 3090 | None | 123.0 µs | 122.8 µs | −0.1% |
| RTX 3090 | Solid | 270.6 µs | 265.0 µs | −2.1% |
| RTX 3090 | Cutout | 438.5 µs | 415.4 µs | −4.6% |
| RTX 4090 | None | 58.2 µs | 58.0 µs | −0.3% |
| RTX 4090 | Solid | 119.2 µs | 116.6 µs | −2.1% |
| RTX 4090 | Cutout | 178.4 µs | 167.7 µs | −5.1% |

On the 3090 we ran the layouts in both orders and averaged the two 84-frame medians per case. On the shared 4090 the same procedure gave changes of +2.7%, −1.2% and −3.3%. To reduce the effect of changes in GPU load, we repeated the test with both layouts in one process. The table uses this second 4090 measurement. We alternated in groups of eight frames, reversing the order in each pair of groups and again between batches. We took the median of the last six frames per group, then the median of 24 groups per layout. With identical shaders on both sides, the median change stayed within 0.15% in six control cases per row. The open scene is close to that variation. All 12 cutout cases improved on both cards.

These are small changes to one pass. On the 3090 the median reduction across the entire synthetic lighting workload was 0.5%.

### GI reuse with one previous receiver

The default GI queue samples one receiver from the previous frame. Both compute passes can use that fixed sample count. With a 3 × 3 tile, they can also use constant divisors to locate the pilot. Changing the reuse policy, spatial budget or fixed tile dimensions selects the general queue. The two passes switch together. An environment path supplies a direction, so the support test now checks the previous normal and material without reconstructing the previous position.

The Vulkan test compares the lighting pixels and all eight words of each GI reservoir with the general queue and inline tracing. It runs with complete and partial tiles, with and without roulette. A deliberately broken version always sampled the neighboring disk and failed the pixel comparison.

In the [isolated benchmark](build.md#isolated-lighting-timing) on a Linux RTX 3090 at 2560 × 1440, we ran the previous queue and the new shaders in groups of eight frames in both orders. We discarded the first two frames per group. Each row covers zero, one and two local lights, each with and without material stripes. Values are medians across the six cases. The change column uses the paired percentage differences within each case.

| GI tile | Blocker | Paired groups per case | Previous | Updated | Change |
| --- | --- | ---: | ---: | ---: | ---: |
| 3 × 3 | None | 48 | 124 µs | 111 µs | −10.2% |
| 3 × 3 | Opaque | 48 | 247 µs | 231 µs | −6.4% |
| 3 × 3 | Cutout | 48 | 382 µs | 349 µs | −8.4% |
| 2 × 2 | None | 24 | 193 µs | 172 µs | −10.7% |
| 2 × 2 | Opaque | 24 | 452 µs | 436 µs | −3.8% |
| 2 × 2 | Cutout | 24 | 736 µs | 664 µs | −9.5% |

With identical shaders and material stripes, the median paired change was under 0.1% for each blocker. A separate 3 × 3 run with three, four and nine lights measured savings of 6.0–9.8%. These timings cover GI alone and exclude scene construction, direct lighting, reflections, reconstruction and display.

### Sharing the material response between GI candidates

A pilot ray can nominate its first surface hit or the sky behind it. The material at the camera sees the same incoming direction in both cases. The GI shader evaluates that response once and weights it by each candidate’s radiance. When the light grid contains a valid global list, the shaders also skip a local cluster lookup when checking whether the previous frame’s lighting is still valid.

We kept the earlier inline shader and compared its results with the updated queue on the RTX 3090. All the output pixels and the eight words of each reservoir matched on 197 × 531 and 96 × 64 images. A separate Vulkan test checks that the global counts take precedence even with zero emitters and that a missing or truncated header falls back to local counts.

The [isolated benchmark](build.md#isolated-lighting-timing) used the global header on an RTX 3090 at 2560 × 1440. For each blocker we tested six light counts with both uniform and striped materials, giving 12 cases. We alternated shaders in groups of eight frames, timing the last six. Each row gives the median of the case medians. The percentage is the median of the relative changes across those cases.

| GI tile | Blocker | Paired groups per case | Previous | Updated | Change |
| --- | --- | ---: | ---: | ---: | ---: |
| 3 × 3 | None | 48 | 111.1 µs | 110.4 µs | −0.7% |
| 3 × 3 | Opaque | 48 | 249.6 µs | 242.6 µs | −2.7% |
| 3 × 3 | Cutout | 48 | 380.5 µs | 368.0 µs | −3.1% |
| 2 × 2 | None | 24 | 175.8 µs | 170.2 µs | −2.6% |
| 2 × 2 | Opaque | 24 | 481.3 µs | 467.1 µs | −2.9% |
| 2 × 2 | Cutout | 24 | 751.1 µs | 704.3 µs | −6.7% |

GI time fell in all 72 cases. Including the lighting resolve reduced the median gain to 0.4–1.0% with 3 × 3 tiles. With a raw list, that combined interval was about 1% slower in the open and opaque cases and nearly unchanged with a cutout in a smaller 18-case run. These timings exclude the game and Ray Reconstruction.

### Finishing reflections

Resolve now writes the miss distance for each queued reflection. A later hit replaces it even if the ray returns no light. For an invalid direction or a black result, the reflection pass skips the second read and write of the lighting textures. Reflected paths that need another bounce store each field across 16 jobs. A shorter final tile keeps the same memory budget.

The Vulkan tests compare every output pixel with and without the queue, including overflow and a four-entry final tile at 197 × 531. A separate check reads back the Ray Reconstruction guide. An unlit wall about two units away gives a hit near 2. Removing the wall changes the distance to 65,504 in both indirect-only and full lighting modes.

On a Linux RTX 3090 we alternated the old and new shaders in groups of eight frames at 2560 × 1440. Each result uses the last six frames per group and 48 paired groups per case. The table gives the median of the paired changes, first within each case and then across six cases per row (zero to two local lights, with and without material stripes).

| Blocker | Reflection time saved | Reflection change | Resolve and reflection change |
| --- | ---: | ---: | ---: |
| None | 14 µs | −6.1% | −1.3% |
| Opaque | 18 µs | −3.1% | −1.3% |
| Cutout | 22 µs | −3.6% | −1.1% |

With identical shaders and material stripes, the median paired change in the combined passes stayed within 0.03% per row. With three, four or nine local lights and stripes, the combined savings were smaller at 0.3–0.7%. These synthetic timings exclude geometry setup, reconstruction and display.

### Ray Reconstruction on Linux

The [standalone NGX test](build.md#isolating-ray-reconstruction) used the game's Linux client and synthetic guides on the RTX 4090. The output was 3840 × 2160. The table shows two GPU medians per preset, once in each test order. Each run discarded 40 warmup frames and measured 378 Quality frames or 248 DLAA frames. The preset numbers are the [NVIDIA SDK hints](https://github.com/NVIDIA/DLSS/blob/v310.9.16/include/nvsdk_ngx_defs_dlssd.h).

| Preset | Quality, 2560 × 1440 input | DLAA, 3840 × 2160 input |
| --- | ---: | ---: |
| F (6, default) | 3.79 / 3.81 ms | 8.45 / 8.43 ms |
| E (5) | 3.91 / 3.92 ms | 9.10 / 9.16 ms |
| D (4) | 3.95 / 3.96 ms | 9.20 / 9.18 ms |

The default had the lowest median at both input resolutions. All runs returned the expected constant color to within 0.00115 per channel and completed NGX shutdown. These numbers measure the cost of the adapter and reconstruction in isolation. Real game frames include other work and can have different GPU clock speeds. The flat input cannot measure fine detail, ghosting or flicker.

A second series using the updated startup sequence ran in both orders. Each number below is the mean of two run medians. Each run skipped 40 warmup frames and measured 198 Quality frames or 128 DLAA frames. Validation was off for the timings.

| Preset | 4K Quality | 4K DLAA |
| --- | ---: | ---: |
| F | 3.79 ms | 8.13 ms |
| E | 3.86 ms | 9.33 ms |
| D | 3.93 ms | 9.48 ms |

With both the driver’s built-in RR library (310.9.0) and [the Linux RR library from NVIDIA’s SDK](https://github.com/NVIDIA/DLSS/releases/tag/v310.9.16), Vulkan validation reported two image layout errors (09600) during the first F evaluation at both resolutions in the standalone test. The images were internal to RR. The errors also reproduced with the earlier creation order. Neither the standalone tests with D and E nor the 4K DLAA game test above showed the layout errors. F remains the default. To compare E on Linux, set `BG3PT_RR_PRESET=5` for one launch.

In a follow-up Linux test with the game’s NGX client, the game directory supplied SR 3.7.20 even with both 310.9.16 libraries in a folder later in the search list. Moving that folder first with [the optional launcher setting](PLAY.md#dlss-transformer-presets) loaded SR and RR 310.9.16. NGX reported the K title default for SR and F for RR at both 4K Quality and DLAA. Passing K or 11 as an RR override produced a warning and requested F. All nine synthetic runs completed one SR frame and four RR frames, with a maximum per-channel error below 0.00115. Only the E run had validation enabled in this series.

A separate native Linux 4K DLAA launch through the Steam wrapper loaded both 310.9.16 libraries in the BG3 process. The game reached the cave menu, logged `requested=F(6)` and more than 1,200 successful RR evaluations, then exited normally. The game log confirms the request. The preset selection messages above came from the standalone NGX client.

### Rivington at 4K Quality

In a 60-second turn, the camera stream exceeded 524,288 opaque triangles in 97% of frames. Reusing the same acceleration structure for foliage and moving models sometimes made the next ray queries much more expensive. A larger separate opaque stream avoids that interaction. These three tests used the same loaded game and camera movement on the RTX 4090, with no mod frame cap. The middle test temporarily restored the old limits for comparison.

| Opaque / transient triangle limits | Average FPS | Lowest rolling second | CPU present interval p99 | GPU interval p99 |
| --- | ---: | ---: | ---: | ---: |
| 1,048,576 / 524,288 | 80.89 | 68 | 17.28 ms | 14.02 ms |
| 524,288 / 262,144 | 76.60 | 60 | 34.11 ms | 34.70 ms |
| 1,048,576 / 524,288 | 80.84 | 74 | 17.59 ms | 13.37 ms |

All 14,303 frames included ReSTIR, RR and volume history with no reported missing masks or discarded casters. CPU present intervals still exceeded 16.67 ms at the 99th percentile. A separate experiment allowing 20% changes and 24 frames between refreshes had one frame with three late opacity masks. The defaults remain 12.5% and 12 changed frames.

We check average FPS and the minimum over rolling one-second windows during at least 60 seconds of uninterrupted gameplay. We also flag p99 intervals over 16.67 ms and verify per-frame light, resolution and reconstruction counters. Host timing uses presents. GPU timing uses intervals between completed RR evaluations.

### Linux package at 4K Quality

Each row covers one minute of left and right camera turns after loading a save and warming the shader cache. The test used the Steam wrapper from the portable Linux archive in a 120 Hz session. Per-stage profiling and diagnostic readback were off. The frame limit is optional and defaults to off. A rolling second can meet the 60 FPS target while individual frames still exceed 16.67 ms.

| Scene | BG3PT limit | Frames | Average FPS | Lowest host / GPU 1 s | Host p99 | GPU p99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wreck | 70 | 4,138 | 68.955 | 63 / 63 | 18.949 ms | 19.289 ms |
| Wreck | Off | 4,354 | 72.565 | 64 / 64 | 20.235 ms | 16.830 ms |
| Forest | 70 | 4,105 | 68.406 | 62 / 62 | 17.601 ms | 17.390 ms |
| Forest | Off | 4,335 | 72.241 | 61 / 62 | 18.738 ms | 17.093 ms |

All 16,932 frames had one RR evaluation, direct and indirect lighting enabled, cloud lighting, aerial scattering and volume history. The counters recorded no SR fallbacks, RR resets, known stock lighting passes, missed camera draws, unresolved masks or shadow-caster requests declined for lack of cache space. The game used SR during startup before it had reconstruction guides. None of these four runs passed the stricter p99 checks.

Two earlier profiling runs at the wreck on the same machine averaged 69.05 and 64.48 FPS. The slowest seconds fell to 37 and 29 frames during spikes in CPU scheduling delays. In the first run, one 61.27 ms interval contained 10.23 ms of timed renderer and RR work. The rest includes game work and scheduling. We cannot assign all of that time to one cause. With the same settings, the torchlit crypt averaged 69.99 FPS with the 70 FPS cap and 119.32 FPS with it off. Its slowest seconds delivered 69 and 114 frames respectively. The uncapped crypt run passed both p99 checks.

### Grass in Bloomridge Park

The RTX 4090 profile separates two kinds of instanced grass from the shared geometry that changes every frame. In a stationary view these accounted for 2,339,854 triangles across 37 draws. Each group keeps its own ray-tracing acceleration structure. A camera move translates the saved vertices into the new view. A change to a tracked input, a gap in visibility or more than 42 ms since capture requires a fresh copy. At most two frames of grass motion are reused. The game still draws the current blades every frame.

To measure the error from this delay, a diagnostic build compared the saved vertices with the **current** deformed positions during a camera turn. It sampled all three corners of every 64th triangle over a wider set of large wind draws, testing delays of one to six frames. All 162,202,722 samples had valid positions and unchanged encoded texture coordinates. At two frames, 15,557,424 samples projected inside the 2560 × 1440 input. The 99th percentile fell in the 0.08–0.12 pixel bin and 180 moved more than one pixel, up to 1.82. This measures vertex motion before occlusion. It does not bound shadow movement on a distant receiver.

The separate structures and their vertex data reserve about 427 MiB on the 4090. Set `BG3PT_WIND_FRAMES=1` to update all these structures every frame or `0` to use the original shared geometry. A separate GPU test moves the camera by 300 units, reverses the order of the draws and culls one group. It checks the resulting shadows and the transparent portions of each card.

These 60-second camera turns used 4K DLSS Quality, RR and no frame limiter. The first run used the shared path because the initial eligibility check excluded all grass groups. The two geometry columns give median GPU times for frames that rebuilt or refitted the main structure. The gap is the mean interval between the previous RR completion and the first timed GPU stage. It includes game work and scheduling delays.

| Geometry | Frames | Average FPS | Lowest 1 s | Host / GPU p99 | Rebuild | Refit | Gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared geometry | 3,043 | 50.71 | 31 | 35.29 / 34.96 ms | 5.22 ms | 2.03 ms | 3.54 ms |
| Separate groups, fast build | 2,998 | 49.97 | 17 | 69.95 / 69.88 ms | 2.17 ms | 1.51 ms | 4.17 ms |
| Fast build, repeat | 3,335 | 55.57 | 17 | 57.90 / 54.95 ms | 2.11 ms | 1.48 ms | 2.38 ms |
| Fast build, repeat | 3,569 | 59.47 | 33 | 42.26 / 40.45 ms | 2.09 ms | 1.47 ms | 1.23 ms |
| Separate groups, fast trace | 3,461 | 57.67 | 34 | 30.67 / 30.94 ms | 2.27 ms | 1.57 ms | 1.55 ms |

Geometry updates cost less with separate groups. The stages that trace rays took longer in this sample. In the first three runs with separate groups the median GI stage took 1.64–1.66 ms compared with 1.48 ms in the shared run. Vulkan’s fast-trace hint increased both median geometry times without a consistent reduction in tracing time. The default keeps the fast-build hint. The machine was under varying load, which makes the difference in overall FPS hard to attribute to the geometry change. None of these runs held 60 FPS throughout.

All 16,406 frames had both lighting stages, RR, volume history and aerial perspective. The counters showed no missing opacity masks, dropped camera draws, rejected casters or known stock lighting passes. In 253 frames the cloud pass was late and the renderer used the preceding cloud field.

### Geometry reuse during camera turns

For each run the camera turned left for 5.85 seconds and right for 5.85 seconds, with a second between turns. It repeated this sequence four times during a 60-second sample. All runs used the 70 FPS limiter, a warm shader cache, the 3 × 3 GI grid and per-stage GPU timestamps. Other applications shared the machine. The two p99 columns are milliseconds between frames. The last column counts frames where the direct lighting and resolve stage alone exceeded 4 ms.

| Scene and rebuild rule | Frames | Average FPS | Lowest host / GPU 1 s | Host p99 | GPU p99 | Full builds | Resolve over 4 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest, 12.5% overall | 4,195 | 69.91 | 67 / 66 | 14.582 | 17.782 | 363 | 36 |
| Forest, 5% overall | 4,196 | 69.92 | 66 / 65 | 14.330 | 16.456 | 831 | 5 |
| Forest, 12.5% overall and per group | 4,194 | 69.89 | 66 / 66 | 14.339 | 16.850 | 500 | 0 |
| Forest, repeat | 4,192 | 69.86 | 63 / 62 | 14.303 | 16.559 | 498 | 0 |
| Wreck, 12.5% overall and per group | 4,183 | 69.72 | 66 / 65 | 16.794 | 16.662 | 656 | 8 |
| Wreck, repeat | 4,154 | 69.22 | 62 / 60 | 17.255 | 16.867 | 666 | 11 |
| Wreck, rebuild on visibility changes | 4,106 | 68.42 | 53 / 53 | 17.580 | 16.637 | 3,054 | 0 |

In the forest, most triangles belong to foliage. The visible solid geometry can change substantially while the overall number of changed triangles stays low. Checking solid and alpha-tested geometry separately kept the full build count below the 5% setting and eliminated the long resolve times in both forest runs. At the wreck, the same check left short spikes at particular angles. Rebuilding the whole scene whenever visibility changed removed the spikes but spent more time on geometry and had the slowest rolling second.

All seven runs used one RR evaluation per frame, with no SR fallback, missing opacity masks, missed camera draws, rejected shadow-caster requests or known stock lighting. Both repeat tests kept at least 60 frames in every rolling second. Only one of the two forest runs with separate limits also passed both p99 checks. Neither wreck run with those limits did.

Two instanced cutout shaders at the wreck reused a draw identifier while samples moved over eight metres within a refit. Moving those draws into the separate animated geometry stream reduced displacement-triggered full builds from 265 to zero on the same route. The next two runs recorded 491 and 482 total full builds. They are the two profiling runs with CPU scheduling delays described above.

### Earlier measurements

The tables below were collected during development. Their sampling, scattering, cache settings and geometry updates vary. Treat the results as measurements of the indicated configurations.

| Outdoor checkpoint | Duration | Frames | Average FPS | Lowest 1 s | Host p99 | GPU p99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Before the sharp reflection path | 60.012 s | 4,997 | 83.27 | 79 | 23.27 ms | 13.13 ms |
| Refined reflections and foliage | 60.027 s | 3,949 | 65.79 | 31 | 33.39 ms | 31.88 ms |
| Close view with atmospheric scattering, limit 66 | 60.006 s | 3,959 | 65.98 | 64 | 15.64 ms | 17.60 ms |
| Same view with other GPU work, limit 72 | 60.003 s | 4,050 | 67.50 | 32 | 32.62 ms | 33.41 ms |

The second capture included other compute workloads on the same GPU. All 3,949 frames reported one successful RR evaluation, no SR evaluation, no missed camera draws and zero known stock lighting programs. Median RR time was 3.78 ms. Neither run passed both timing checks. Do not infer the cost of the new shaders from the difference between these runs.

The close view used `BG3PT_EDGE_REUSE=1`, `BG3PT_ROULETTE=1` and per-stage GPU timestamps. In the 66 FPS run, all 3,959 frames used RR, clouds and volume lighting, with no known stock lighting, missed camera draws or missing opacity masks reported. RR median was 3.77 ms. The host missed 16.67 ms eight times, with a longest streak of two frames. P99 remained above budget on the GPU. Another compute client started during the 72 FPS run. These figures predate the separate particle acceleration structure.

## Outdoor turns at 4K

The Linux game ran on the RTX 4090 at 3840 × 2160 with a 2560 × 1440 DLSS Quality input. The test held Q for six seconds, paused a second, held E for six seconds and paused again. It repeated this cycle four times within a one-minute capture. BG3's Linux workers could share the 96 MiB L3 cache group on this 9950X3D. Affected meshes used per-instance canopy placement, separate particle builds and a 25% visibility change allowance. The last two runs had the GPU to themselves. Stage timestamps were enabled.

| View and frame limit | Frames | Average FPS | Lowest 1 s | Host p99 | GPU p99 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Turning, 66, shared GPU | 3,940 | 65.65 | 57 | 17.10 ms | 23.77 ms |
| Stationary, 66, shared GPU | 3,959 | 65.98 | 65 | 15.19 ms | 17.51 ms |
| Turning, 72 | 4,197 | 69.94 | 59 | 20.65 ms | 23.36 ms |
| Turning, uncapped | 4,272 | 71.19 | 62 | 24.62 ms | 23.17 ms |

All four runs recorded one RR evaluation per frame, no SR evaluations, no known stock lighting, no missed camera draws and no missing opacity masks. The uncapped test met 60 FPS over every measured one-second window on both timelines. Of its 4,272 host intervals, 877 exceeded 16.67 ms, with a longest streak of nine. This scene still missed the stricter p99 target.

### Linux worker placement and geometry updates

A second session used the same outdoor save, camera controls, GPU settings and four turning cycles. The launcher put the 38 existing game threads on the 16 logical CPUs sharing the larger L3 cache. Each row covers 60 seconds with stage timestamps. The visibility limit sets how much geometry can enter and leave before rebuilding the acceleration structure.

| Limit (FPS) | Visibility limit | Frames | Average FPS | Lowest host / GPU 1 s | Host p99 | GPU p99 | Worst GPU interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uncapped | 2.5% | 4,310 | 71.83 | 63 / 63 | 19.06 ms | 16.74 ms | 32.27 ms |
| 66 | 2.5% | 3,957 | 65.94 | 63 / 62 | 15.74 ms | 17.75 ms | 42.93 ms |
| 69 | 1% | 4,095 | 68.25 | 64 / 63 | 17.40 ms | 17.05 ms | 19.33 ms |
| 67 | 1% | 4,006 | 66.76 | 64 / 63 | 16.98 ms | 17.51 ms | 25.37 ms |

All four runs passed the rolling one-second FPS target and frame-content checks. Only the run limited to 66 FPS passed the host p99 check. All four exceeded the GPU p99 budget. The 1% runs had shorter worst GPU intervals, though the frame limits also differed. These results cover a single outdoor location. Crowds, vegetation, indoor light counts and other GPU workloads can change the result.

### Forest at 4K

This second outdoor save has dense animated ground cover. Each row covers 60 seconds at DLSS Quality on the RTX 4090, with stage timestamps and RR. The moving runs use the same four turns in both directions. The configuration reserved 2,359,296 opaque feedback triangles, 2,883,584 masked triangles and 8,388,608 cached mesh triangles. Other GPU applications were active intermittently. The longer stalls have no confirmed cause.

| View | FPS cap | Change limit | Frames | Average FPS | Lowest host / GPU 1 s | Host p99 | GPU p99 | Full builds | Median geometry |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Wide | 66 | 12.5% | 3,943 | 65.71 | 59 / 59 | 15.19 ms | 17.49 ms | 25 | 1.18 ms |
| Turning | 66 | 12.5% | 3,961 | 66.00 | 65 / 65 | 15.18 ms | 17.80 ms | 503 | 1.39 ms |
| Turning | 69 | 25% | 4,093 | 68.21 | 59 / 59 | 18.71 ms | 19.51 ms | 311 | 1.41 ms |
| Turning | 66 | 1% | 3,934 | 65.55 | 59 / 58 | 17.54 ms | 19.10 ms | 2,680 | 2.43 ms |
| Turning again | 66 | 12.5% | 3,961 | 66.00 | 65 / 65 | 15.20 ms | 17.88 ms | 508 | 1.40 ms |
| Close | 66 | 12.5% | 3,961 | 66.00 | 65 / 65 | 15.20 ms | 17.15 ms | 22 | 0.93 ms |

The 12.5% change limit gave the best repeated results during these turns. In the first such turn, 180 of 503 GPU intervals ending on a full build exceeded 16.67 ms, compared with 85 of 3,457 intervals ending on a refit. The figures include the rest of the frame. Every frame had one RR evaluation, no SR evaluations and no known stock lighting, missed camera draws or unresolved masks. All six GPU p99 intervals exceeded 16.67 ms. The two stationary cameras differ substantially in vegetation and geometry load.

In the wide view, 1,831 of 2,304 probe positions had four or fewer local lights. The shader can evaluate every candidate in those cells, sample one for the final visibility ray, and avoid reusing a previous estimate. A two-light synthetic scene on the Windows RTX 3090 took 0.76 ms after this change and 1.06 ms before, measured across the indirect, resolve and refinement kernels. With an occluder, the same comparison was 1.01 ms and 1.27 ms. These timings exclude the game and RR.

## Moving-camera diagnostics

### Keeping the camera current in Ray Reconstruction

The game sometimes records Ray Reconstruction before deferred lighting. On the RTX 4090, RR saw the previous frame’s camera in 156 of 6,002 frames across five native 4K DLAA tests. In all 156 frames, at least one depth, G-buffer or motion pass already had the same camera as the later lighting pass. In a separate 828-frame turn at the stone campsite on the RTX 3090, fog history reset on all eight sudden camera moves, but RR reset on only five.

RR now accepts an earlier pass’s camera if that pass matched deferred lighting on the previous frame and the current readings agree. Lighting and RR use the same camera cut test. A translation of 2 m or more resets both view histories. A translation shorter than one 4 m cloud shadow cell can still use the world-space sky when its worker records late. A frame gap, a change of mode or an explicit reset rules that out.

We repeated the stone campsite test with native 4K DLAA at a 24 FPS limit on the RTX 4090. These runs check recording order and history resets.

| Camera | Frames | RR using an early pass | Cuts | Cuts with early RR | Late cloud records |
| --- | ---: | ---: | ---: | ---: | ---: |
| Turning | 1,200 | 30 | 11 | 2 | 1 |
| Turning and zooming | 2,305 | 54 | 7 | 1 | 1 |

Both runs reset RR and fog on exactly the same frames. RR never used the previous camera. Surface lighting, clouds, fog, aerial perspective and RR ran on every frame. There were no missed camera draws, missing opacity masks or known stock lighting programs. These counters cannot measure ghosting or flicker in the final image.

### Outdoor turns

At 1280 × 720 with DLSS Quality and a 30 FPS limit, the outdoor camera turned in both directions twice. These are correctness checks with other GPU clients active. They do not measure performance at 4K.

| Configuration | Frames | Main structure rebuilds | Refits | Frames with missing masks |
| --- | ---: | ---: | ---: | ---: |
| Separate particles, before visibility refits | 540 | 386 | 154 | 8 |
| Visibility refits, unsplit rigid meshes | 536 | 213 | 323 | 33 |
| Visibility refits, rigid meshes in sections | 534 | 192 | 342 | 2 |
| Current-draw albedo and a late opacity check | 540 | 208 | 332 | 0 |
| Second run with the same changes | 529 | 205 | 324 | 0 |

All 1,069 frames in the last two runs used RR with no missed camera draws or known stock lighting. Each run recovered one opacity mask between the color draw and the acceleration structure build. One separate first-use material in the level load lacked depth data, before the timed sections. A transition capture found the dissolve mask on all ten appearances of that material.

### Animated opacity in the forest and torchlit room

Two observed materials animate their alpha tests with per-vertex inputs and sampled textures. For these pairs the layer links the locally loaded depth shader to a compute shader. It interpolates the vertex outputs, evaluates the discard rule at the centers of 64 equal-area subtriangles and stores one coverage bit per sample. It uses mip zero because the compute shader has no raster derivatives. Very thin features can differ from the primary surface.

In the 720p forest test the camera turned for 5.85 seconds each way, twice. The original run missed alpha masks on 214 of 870 frames. After adding the animated coverage path and the 20% threshold material, the same turn had zero missing masks and recovered five late inputs. The 1% visibility allowance still caused 708 full builds. A diagnostic run with 25% produced 304 full builds, including 268 after large changes in position. The second run also had zero missing masks.

In the torchlit room, all 630 moving frames used RR with no known stock lighting, missed camera draws or missing opacity masks. A separate blackout test found zero diffuse and specular energy in all 409,440 internal pixels. A synthetic test on the RTX 4090, the integrated Radeon and the Windows RTX 3090 checked 256 subtriangle bits, image replacement and shadow visibility across a split quad.

### Mesh tracking during camera turns

Repeated animations and plant instances can use identical buffers and index ranges. The renderer tracks those draws using their world-space transforms or approximate actor origins where available. It still captures the current pose for ray queries. In the torchlit room this removed all 120 displacement-triggered builds and reduced total builds from 262 in 630 frames to 200 in 631 frames with the 1% visibility allowance.

The forest test repeated the 5.85-second turns at 1280 × 720, DLSS Quality, 30 FPS, with another workload on the 4090. All runs used RR throughout with no identified stock light programs, missing camera draws or missing opacity masks. A separate mode 14 frame measured zero lighting in both linear targets over all 409,440 pixels.

| Visibility change allowed | Frames | Full builds | Due to displacement |
| --- | ---: | ---: | ---: |
| 1% | 870 | 696 | 0 |
| 5% | 870 | 440 | 0 |
| 12.5% | 871 | 235 | 0 |
| 25% | 870 | 118 | 0 |

The 5% run also enabled sampling of the glossy transition. This changes shading after the geometry update. The table measures rebuild counts only. Increasing the limit can make ray queries more expensive and needs separate 4K timing.

### Glossy transition

The 4K DLSS Quality profile samples the transition between fresh and reused glossy paths at roughness 0.24 to 0.34. At roughness 74/255 on a metal plane it traced 70.47% of the usual rays across 20 frames. The RTX 4090 and Windows RTX 3090 both measured a mean red channel of 0.0301903, compared with 0.0301912 for full sampling. The mirror test still traced a fresh path for every pixel. These averages do not establish temporal quality with RR. Native DLAA uses full sampling by default.

## Secondary materials

The manual lighting probe traces up to 2,304 independent first-bounce rays from a 64 × 36 grid. It records how many finite hits use a visible G-buffer pixel, a cached diffuse texture or an approximate material. The weighted fraction uses BSDF throughput divided by the sampling density and excludes sky misses. The percentage describes material coverage. Estimating the impact on indirect energy would also require incoming radiance at each hit.

In the 720p Dank Crypt wide view, adding the painted and foliage opacity paths resolved all 22 outstanding camera masks. The weighted fallback fraction fell from 21.63% to 4.09%. All 49 remaining fallback hits were terrain. In a separate dialogue close-up 402 of 404 fallback hits were terrain. Both figures precede the terrain albedo cache. An offscreen object that has never exposed its material can still require an estimate.

After correcting terrain material addressing, 853 of 853 matching terrain probes in a wide 4K outdoor view and 955 of 955 in a close view returned cached colors. Mean absolute differences from the corresponding G-buffer diffuse luminance were 0.063 and 0.068. The coarse bake omits some surface detail. The weighted fallback fraction over all secondary surfaces was 0.91% and 0.16%, respectively.

A 720p torchlit room exposed terrain with very little paint coverage. Reading the patch's base layer and blending the four strongest painted layers reduced unresolved secondary hits from 244 of 985 to 0 of 975 in the wide view and from 62 of 2,243 to 0 of 2,242 in the close view. The mean absolute terrain luminance error in the wide view fell from 0.0982 to 0.0502. These are sample counts from matching camera positions. Animated geometry can change between captures.

The forest exposed two opaque materials that need additional processing for secondary rays. One uses a three-color dye palette. Its atlas includes the paint weights and tint, omitting a second detail UV. The other combines multiple textures and controls. The renderer extracts that material’s diffuse output at run time, after removing unused outputs and checking that it uses only material data and UVs. A synthetic test changes the color controls while reusing the images. A separate shader test checks that extra view or light inputs cause the extraction to fail.

In the 4K forest, the frame audit found valid color textures for all recognized dye and layered draws. The wide view still estimated the color at nine of 1,415 finite hits. A close-up of the group resolved all 1,259 sampled hits. In a separate 720p test, turning off DI and GI left both lighting buffers at zero, with the weapon effects still visible after composition.

### Batched acceleration structure builds

A standalone Vulkan test starts with 262,144 opaque triangles, 1,310,720 masked triangles and 32,768 moving triangles. For each full build it measures seven refits with successively more visible geometry. Batching uses separate aligned scratch ranges so Vulkan can run the independent builds concurrently. The test alternates the order of the two configurations and excludes the first pair.

| RTX 3090 | Full builds per setting | Full build median, separate → batched | Refit median, separate → batched |
| --- | ---: | ---: | ---: |
| Linux | 20 | 3.275 → 3.066 ms | 1.063 → 0.838 ms |
| Windows | 18 | 3.218 → 3.006 ms | 1.047 → 0.824 ms |

The Windows row is the middle of three runs by refit time. Both systems ran with Vulkan validation enabled, using the mixed layout. These isolated GPU timings exclude shading, RR and other game work.

A repeat on the RTX 4090 under Linux with validation enabled measured 20 builds and 140 refits per setting. The default split layout rebuilds opaque geometry every frame so changes in actors need not force a full foliage build. With batched commands its median build took 1.558 ms and its median refit took 0.831 ms. The mixed layout took 1.783 and 0.711 ms. This fixture adds triangles in a regular order, so it measures the extra cost on refits but misses the benefit when a crowded view would otherwise force a rebuild.

## Windows

The native Windows launcher passed file checks against a temporary installation with a non-ASCII path and spaces. It rejected the DirectX filename and an incomplete installation. These checks use inert test files. The PowerShell script parsed successfully, but the test machine’s script policy prevented running it. Neither the file picker nor an actual game launch has been tested on Windows.

An RTX 3090 running Windows passed the standalone renderer, DLL, buffer device address and shader tests with Vulkan validation enabled. A standalone NGX host submitted SR once before the lighting guides became available, then four RR frames per configuration. Each frame was read back at nine locations using the quarter, half and three-quarter positions along each axis. The host supplied a constant linear input of 0.2 per channel.

| RR input | Output | NGX quality | Maximum absolute error across all samples |
| --- | --- | --- | ---: |
| 2560 × 1440 | 3840 × 2160 | Quality (2) | 0.001147 |
| 3840 × 2160 | 3840 × 2160 | DLAA (5) | 0.001147 |

A longer run of preset F discarded 40 warmup frames and measured 118 Quality frames and 78 DLAA frames. Both runs reproduced the error bound above and released the features successfully. A constant signal cannot establish detail preservation, motion quality or frame rate in BG3.

NGX shutdown stalled in the remote session. The last log line indicated that the SDK was sending shutdown telemetry. A standalone initialization and shutdown test without the layer still had not returned after 247 seconds. The same issue occurred without the feature DLLs next to the executable. A watchdog stopped the test hosts. These checks do not establish the cause of the stall or how it affects the Windows game, which remains untested.

## Limits

The measured profile covers particular shaders and saves. Coverage for unseen levels, cutscenes, transparent effects, off-screen animated objects and split screen is incomplete. Lighting at secondary hits approximates materials. Reused samples can cause noise and temporal lag. Verify changes with [single-frame audits and new timing captures](build.md).
