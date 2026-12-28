# Building and testing BG3PT

Run from the root of this checkout on x86-64 Linux. The build uses C++20, CMake 3.24 or newer, Ninja, Python 3, Vulkan headers (including `vk_layer.h`) and a Vulkan loader. Install SPIRV-Tools for `spirv-val` and the Khronos validation layer to check the GPU tests. The default CMake configuration fetches pinned, hash-checked SPIRV-Tools and SPIRV-Headers sources for static linking. If development libraries for both are already installed, pass `-DBG3PT_SYSTEM_SPIRV=ON` for a faster development build.

```bash
python3 tools/fetch_headers.py
python3 tools/fetch_dxc.py
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
```

The two setup scripts verify NVIDIA DLSS headers and a Linux DXC distribution. To use existing installations, configure with `-DNGX_INCLUDE_DIR=/path/to/include -DDXC=/path/to/dxc`. The NGX client enters through the game's own runtime. The mod does not need a developer key. The GPU tests need a ray-query device. Check the CTest summary for skipped tests and the verbose output for `validation=on`. The standalone renderer tests use synthetic scenes and run without the game. The Linux launcher test checks Vulkan discovery, command-line arguments and paths with spaces and non-ASCII characters. A small test client loaded behind the NGX adapter checks that the original search paths survive, that the executable directory is present exactly once and that the optional RR library directory is appended. This test needs neither the game nor the NVIDIA binaries.

The terrain tests exercise both RGBA and indexed paint weights. On devices exposing nonuniform indexing and a sufficient descriptor limit, the layer tests bind 4,096 sampled images with a dynamic offset, then simulate loss of a streamed texture. The sparse lighting probe also checks terrain ray hits against the visible material at matching depths. It reports mean luminance and mean absolute error in linear units.

## Isolating Ray Reconstruction

The optional Linux NGX test loads the installed game's client library and calls the BG3PT adapter without launching the game. It uses synthetic color, depth, motion and material buffers. Each frame is read back at nine locations. Use a separate build directory so the test entry point stays out of playable packages.

```bash
export BG3_DIR="$HOME/.steam/steam/steamapps/common/Baldurs Gate 3"
cmake -S . -B build/rr -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DNGX_INCLUDE_DIR="$PWD/build/ngx" -DDXC="$PWD/build/dxc/bin/dxc" \
  -DBG3PT_SYSTEM_SPIRV=ON -DBG3PT_NGX_TEST_HELPER=ON
cmake --build build/rr --target test_ngx --parallel 3
ctest --test-dir build/rr -R '^ngx$' --output-on-failure
BG3PT_RR_PRESET=F BG3PT_TEST_RR_FRAMES=300 ctest --test-dir build/rr -R '^ngx$' -V
```

The example requires local SPIRV-Tools development files. Omit `-DBG3PT_SYSTEM_SPIRV=ON` to build the pinned dependency instead. The quick check submits SR creation on its own and verifies that RR is still inactive. It then submits one SR frame and four 4K Quality RR frames. The test uses a compute-capable queue for both submissions. Set `BG3PT_TEST_DLAA=1` for native 4K. The optional timing run warms up for 40 frames, then measures 16 to 2,000 evaluations. GPU timestamp queries surround the adapter and NGX commands. Input clears, output readback, presentation and all game rendering are excluded. Compare [the isolated timings](results.md#ray-reconstruction-on-linux) with real game runs.

The adapter and test host accept `BG3PT_RR_PRESET` values `F`, `E`, `D` (or `6`, `5`, `4`) and `0` for NGX’s own default. Unsupported values produce a warning and request F. The adapter sends one hint for the selected quality mode. If BG3 reports Quality with identical input and output sizes, the adapter uses the DLAA hint. The standalone Linux test also honors [the optional NGX directory and search order](PLAY.md#dlss-transformer-presets). Run it with `ctest -V` to see library versions and NGX preset messages when the runtime reports them.

## Portable builds

For Linux use Zig 0.15 targeting glibc 2.28. For Windows use x86-64 MinGW-w64 with POSIX threads, Clang for the MSVC ABI bridge, and the same Linux shader compiler. The Windows configuration also fetches MinHook. The scripts use the headers and compiler under `build/` by default.

```bash
tools/build-linux
tools/cross-windows
python3 tools/package.py both
```

You can run just one build script and pass `linux` or `windows` to the packaging tool. It produces launchable folders and ZIPs under `out/`. See [the launch instructions](PLAY.md) for runtime requirements. Do not mix libraries and shaders from different builds.

The Windows package includes a native file picker and a PowerShell launcher. CMake generates the native launcher's shader list before adding test fixtures. On Windows, run `python tests/windows_launcher.py path\to\bg3pt-windows` with a current Python 3 interpreter to check the extracted files without launching the game.

To compare builds, run `sha256sum out/bg3pt-*.zip` in each checkout. Use the same toolchain, runtime notices and `SOURCE_DATE_EPOCH` setting. Packaging fixes the ZIP entry dates and honors `SOURCE_DATE_EPOCH` for the Windows executable headers. The MinGW linker zeros the separate DLL export timestamp. Two builds in different directories on the same Linux machine produced identical archives for each platform.

## Finding repeatable scenes

`tools/areas.py` reads the level, subregion, first party member's world position and game version from the save metadata. It does not open the game or change saves. Install Python `lz4` for the inventory and locator. On Python before 3.14 install `zstandard` as well for saves compressed with Zstandard.

```bash
python3 tools/areas.py
python3 tools/areas.py --match UND_
python3 tools/areas.py /path/to/selected-saves --match LOW_
TEST_DLAA=1 tools/test-linux --file "/path/to/selected-saves/City.lsv"
```

With no path, the first column is the current save index for `tools/test-linux`. Writing a new save can change those indices. With a path, the inventory lists files directly inside the directory or one level below it. Use `--json` for one record per line.

Use a trusted, compatible save. Extract only the desired `.lsv` file from any archive. The harness copies it to a directory named by its contents inside the offline test profile, where it becomes the **Continue** target. It imports no mods or external profile data. Wait for save conversion and dismiss any in-game notices before recording. Use **F8** to reload the staged save and recover the original camera.

To switch between areas without restarting the game, pass `--file` once for each save and open **Load Game**. The launcher checks every package header before changing the selection and keeps one slot per distinct file. It prints the slot identifiers in argument order. Match the `Area-…` names against the printed list. The in-game order can differ. Use a single file when you need a predictable **Continue** target.

```bash
TEST_DLAA=1 tools/test-linux --file "Tower.lsv" --file "Docks.lsv" --file "Ruins.lsv"
```

### Visiting a different area

Use a **disposable single-player save**. Story triggers, progression, dialogue and autosaves can all fire after a jump. Choose a starting save from the same act when you can. The test harness works offline and never writes these changes back to your campaign. Do not move a test save into your normal profile.

For a quick comparison, list the named scenes and choose one. The list includes locations away from waypoints, such as the wreck, the park and the House of Hope. The names contain story spoilers.

```bash
tools/test-linux --list-scenes
TEST_DLAA=1 tools/test-linux --scene wreck 0
TEST_DLAA=1 tools/test-linux --scene nest 0
TEST_DLAA=1 tools/test-linux --scene park 0
```

Each name selects a map position or a waypoint. You can also give the launcher an in-game waypoint key, a destination save or coordinates of your own.

```bash
tools/test-linux --list-waypoints
TEST_DLAA=1 tools/test-linux --waypoint WAYP_UND_Myconid 0
TEST_DLAA=1 tools/test-linux --waypoint WAYP_CRE_Monastery 0
TEST_DLAA=1 tools/test-linux --position WLD_Main_A 100.75 45.125 -101.25 0
TEST_DLAA=1 tools/test-linux --at-save "/path/to/other-scene.lsv" 0
```

The final `0` chooses the most recent local save. You can substitute `--file "/path/to/scene.lsv"` for that index. The test launcher generates a small Osiris add-on in `.local/test/locator` and mounts it only inside that session. Select **Continue**, check that **BG3PT Locator** is enabled on the verification screen and choose **Start Game**. Wait for the second loading screen and the final move. The next plain `tools/test-linux 0` uses your original save again without the add-on.

For early Act 1 tests, `nest` looks into the Owlbear Nest, `goblins` leads to the Goblin Camp courtyard and `emerald` takes the party to the stone steps in Emerald Grove. Choose `grove` for the Sacred Pool. The Owlbear Nest is useful for checking the shafts of light above the water.

Use `village` for the Blighted Village near the ruined houses. Look for tree trunks cut away by the camera. Compare the light on the cut surface and the shadow from the full tree on the road.

For a small interior, try `cellar` in the basement of the Risen Road Toll House. In Act 2, use `healing` to check foreground shadows on the ridge west of the House of Healing.

Compare the light shafts in `stonecamp` with the firelight in the rented rooms at the Elfsong Tavern (`elfsong`).

Use `camp` to check the light under tents in the wilderness camp or `plains` to compare tree shadows on the Risen Road. In Act 2, try `softstep` for the Soft-Step Trial or `hall` for the Moonrise throne room. If the camera is behind a beam, zoom in one step before capturing either view. In Act 3, use `wyrmcamp` for the campsite near Wyrm’s Crossing. A camp coordinate alone does not set up a rest or populate all the tents. Load a matching save for those checks.

In Act 1, use `sussur` for the tree in the Underdark. In Act 2, compare the mist over the Moonrise Towers docks (`wharf`) with the archway at Reithwin Tollhouse (`tollhouse`). In the Lower City, try the courtyard at Jannath’s Estate (`estate`), the walkway outside Flymm Cargo (`cargo`) and the interior of the Devil’s Fee (`curios`). Starting from a save in the same act helps keep local NPCs and objects consistent.

Use `--scene monastery` for the waypoint outside Rosymorn and `--scene cloister` for its courtyard. The other comparison positions include `sanctum`, `battlefield`, `lookout`, `crossing` and `fortress`. The coordinates come from saves loaded in the corresponding areas. A direct load at Wyrm's Lookout reproduces the night view at the end of Act 2. A jump to that coordinate from a different act can trigger story events.

Use `--at-save` to take your test party to the first character's coordinates in another save. Only the destination comes from that file. Your starting save supplies the characters and story state. This is useful when comparing the same hair and armour across locations. `--file` alone loads the other party and story as well.

For an indoor check in the Lower City, use `diabolist` to reach the room above Devil’s Fee and face the stairs. For daylight on hair, use `lodge` and turn the camera to see the party in profile against the woodwork on the balcony. Both locations can trigger encounters. The saved position does not include camera direction or zoom.

For `--position`, supply the internal level ID and the three world coordinates from `tools/areas.py` in order. **Y is elevation**. The map shows only two coordinates. A location can be inaccessible or unsafe without the right quest state, and a scripted transition can redirect the party. Use a scene save for exact lighting, time of day, party and camera.

The locator uses [level start events](https://docs.baldursgate3.game/index.php?title=LevelGameplayStarted), [party transfer](https://docs.baldursgate3.game/index.php?title=TeleportPartiesToLevelWithMovie), [waypoint targets](https://docs.baldursgate3.game/index.php?title=TeleportTo) and [world positions](https://docs.baldursgate3.game/index.php?title=TeleportToPosition). The waypoint list comes from the local game installation.

## In-game measurements

The Linux harness writes the exit code of the sandboxed game command to `.local/test/child.status`. A value of `pending` means the command has yet to report an exit. Check this file alongside `.local/test/console.log` if Gamescope fails during shutdown. The harness returns a failure if either process fails.

Use a separate run directory and an offline save for reproducible tests. On this workstation the optional `tools/test-linux 1` developer harness copies the second most recently modified save to a private home under `.local/test`. It expects a native installation, an existing local profile and graphics settings, Gamescope with a headless backend, Bubblewrap, and Steam Linux Runtime. The harness runs for a bounded time. It takes a snapshot of the layer and prevents writes to the original profile. It sets DLSS Quality on the copy by default. Launch with `TEST_DLAA=1 tools/test-linux 1` for native 3840 × 2160 with DLAA. The timing check deliberately excludes these captures. It does not automate menu input. The default 420-second timeout includes shader compilation. Allow extra time on a machine with an empty shader cache, for example `BG3PT_TEST_SECONDS=3600 TEST_DLAA=1 tools/test-linux 1`.

For normal launches, set `BG3PT_PROBE=1` before launch to enable the optional lighting readback during single-frame captures. Let the level settle. Set `run` to the directory containing the active log. With the developer harness, use `run=.local/test/run`.

```bash
run="${XDG_STATE_HOME:-$HOME/.local/state}/bg3pt"
touch "$run/capture"
# Wait for "capture complete" in bg3pt.log.
python3 tools/frame.py "$run"
python3 tools/audit.py "$run"
python3 tools/probes.py "$run"
```

A capture overwrites the preceding trace. Copy the evidence you want to keep before the next capture. `tools/probes.py --require-dark` checks both linear outputs in mode 14. With a matching mode 0 capture, `--baseline DIR` compares sparse sun visibility to the stock shadow result. For mode 8 it also reports median diffuse and combined diffuse plus specular ratios on matching receivers. The comparison removes pre-exposure and restores the skin albedo. These medians describe lighting changes before tone mapping. They do not measure transport accuracy. Differences can come from visibility, alpha coverage, shadow bias and penumbrae. Keep shader and uniform dumps local.

The `no_sun` comparison includes all matching receivers where the traced scene has no directional source. When there is sunlight and the stock capture has no shadow mask, those samples appear under `no_sun_mask`. A cloud blocking the sun at the camera still counts as a daylight scene if the capture includes clear-sky power.

For paired mode 8 and 0 captures, `tools/probes.py --baseline` also lists up to three regions with unusually different lighting. Each covers 4 × 4 points on the 64 × 36 grid and needs at least eight matching surfaces. Coordinates mark the center of the region in render pixels from the top left. The tool flags summed diffuse plus specular energy below 0.4× or above 2.5× stock, then sorts by the absolute difference in mean radiance. Use these locations to inspect the images and repeat the capture. A stochastic reflection, a moving prop or an intended shadow can also cross those thresholds.

Use `tools/probes.py "$run" --cell 29 31` to inspect one point on that grid. New captures identify which side of a triangle blocked the sun or the sampled bounce. A separate ray checks for a mesh between the camera and the visible surface. If a hidden tree casts a shadow over its cut stump, compare the instance IDs on those rays. A match can explain a missing bounce even when the direct shadow agrees with stock.

The instance counts come from the same GPU buffer used to build the ray scene. BG3PT uses inline ray queries, so the [24-bit hit table offset](https://docs.vulkan.org/refpages/latest/refpages/source/VkAccelerationStructureInstanceKHR.html) is available for these markers. Both the probe reader and gallery compare the camera and hidden ranges with the build trace. Older captures lack this check and can report counts from a different frame.

The contact report flags individual samples that the regional averages can miss. It looks for a shadow hit within 25 mm of a receiver, less than one quarter of the stock diffuse light and a sunlit stock surface. Inspect the reported cells to distinguish coverage errors from real, sharply resolved contact shadows.

Use `tools/probes.py --cell X Y` with **grid** coordinates (0–63, 0–35) to inspect a receiver. If a local light is blocked, the probe identifies the largest lost contribution and its first hit. Four extra sums estimate how much light would return if visibility rays skipped the first 2, 8 or 25 cm or the last 25 cm. A second set of sums ignores only cutouts within 2, 8 or 25 cm or at any distance, retaining all solid blockers. These comparisons can separate hair or foliage near the receiver from a lamp inside an opaque fixture. The extra rays run only during a capture and never alter the lighting.

New replacement probes report clear-sky solar power before clouds, cloud transmission at the camera and the resulting direct RGB in the same pre-exposed units. The reader checks that their product matches. The direction for surface shading can differ from the atmospheric sun direction. Older probes still work without this section.

For a closer look at bright pixels, add `--peak-threshold 15` to the probe command. The probe checks the brightest channel in each of 2,304 interleaved sets of pixels across the image. For each output it counts the sets that exceed the chosen pre-exposed value and identifies the strongest contribution from direct light, indirect light or atmospheric scattering. This gives a lower bound on the number of bright pixels. Use the same exposure and camera when comparing runs.

The frame audit checks that recognized opaque dye and layered materials have a static atlas tile, even when the sparse probe happens to miss them. For the layered material, the loader isolates its diffuse output from the live G-buffer shader and links it into a UV-only compute pass. It rejects dependencies on camera or lighting data. The two shader templates for albedo and animated opacity require runtime linking. Both are part of the package.

The material probe traces one independent proposal per sample. For an unresolved secondary hit on a streamed mesh, the report matches the triangle to its vertex and fragment shaders using the recorded draw order. A gap represents a culled draw. Both auxiliary geometry streams are included. For a cached mesh, check `bounce fallback` in the layer log for the buffer serials and index range.

The default `BG3PT_GI_REUSE=2` draws a previous receiver from the reprojected pixel or a nearby disk, with 60% and 40% probability respectively at the default spatial budget. It caps their history weights at two and one samples. Raise `BG3PT_SPATIAL` above 1 to include additional neighbors. Use reuse mode 0 for fresh pilots only, 1 to diagnose uncorrected reuse, or 3 for corrected temporal reuse alone. In a profiling session the `gi_reuse` file selects the same values. A manual mode 8 capture also reports independent path estimates and the locations and components of the brightest samples for each linear output.

### Sun and exposure comparisons

Use the same save and camera for each run. Allow several seconds for exposure to settle after switching lighting modes. Modes 6 through 8 keep the game's exposure adaptation and tone mapping. When the expected 64 × 64 exposure pass is present, BG3PT averages small groups of samples in linear light before measuring their brightness in stops. Otherwise a single black ray can make an entire scene appear brighter. A frame capture records this pass as `pt-meter`. Set `BG3PT_METER=0` for the original meter or choose a group size with `1` (2 × 2), `2` (4 × 4) or `3` (8 × 8). These are samples in the metering grid, so no filtering is applied to the displayed image.

Directional cloud masks authored for a level are projected onto the lighting grid when available. `pt-solar-mask` marks this pass. Its two 64 × 64 grids cover 4,096 m and 256 m. The inner grid blends into the outer field between 108 and 124 m in the plane of the shadow. The game's cloud shadow strength applies even where no mask is supplied. A level can keep the clouds visible without dimming the ground. A valid projected mask then applies its own attenuation once. Set `BG3PT_AUTHORED_CLOUDS=0` to compare with the simulated clouds alone. With stage timestamps enabled, use the `meter` and `authored_clouds` files next to `mode` to change these controls during a test.

Cloud brightness also controls how much light can enter the cloud scattering calculation. BG3PT treats it as an equivalent diffuse radiance and limits the incident irradiance to π times that value. This conversion is a lighting approximation. It scales all three channels together and preserves the phase function. The surface sun, opacity and projected shadows keep their own controls. A Vulkan test varies the weather and checks both fixed and atmospheric lights, the raw shadow and the history reset.

### Sampling at 4K

With RR on build 4.1.1.7854485, a 2560 × 1440 input and 3840 × 2160 output select the faster sampling profile. Look for `GI stride=3x3 sampleGlossy=1 glossyRoulette=1` in the layer log. Native DLAA uses 2 × 2 and leaves both options off. Set `BG3PT_PERFORMANCE=0` or `1` to override the automatic selection with RR enabled. The following settings override individual parts of the profile.

- `BG3PT_GI_STRIDE_X` and `BG3PT_GI_STRIDE_Y` set the indirect sampling footprint from 1 to 3 pixels per axis. The resolve still visits every pixel, including partial tiles at the edge. For a 3 × 3 footprint, the specialized resolve uses fixed divisors inside full tiles and checks the actual width and height at the edges. Changing the footprint at runtime falls back to the general shader if the compiled settings no longer match.
- `BG3PT_SAMPLE_GLOSSY=1` stochastically blends new and reused specular paths through the roughness transition. In a profiling session the control file `sample_glossy` accepts 0 or 1 and resets history. Compare `Fresh paths`, especially the glossy-only count, at a fixed camera and let RR settle before judging shimmer.
- `BG3PT_GLOSSY_ROULETTE=1` reduces the chance of tracing an additional diffuse bounce for weak reflections. It keeps first hits and direct light, and compensates surviving paths for their selection probability.
- `BG3PT_BOUNCE_GRID=0` uses the full light list for rays that hit a surface outside the camera view. By default, a 16 × 16 × 16 grid selects nearby lights up to 64 m along each axis. A cell holds 31 lights. Overflow, out-of-range hits and buffers with insufficient space fall back to the full list. In a profiling session, set `bounce_grid` to 0 or 1 to compare the two.
- `BG3PT_QUEUE_GI=0` keeps secondary diffuse rays in the first GI dispatch. Normally, only rays that survive sampling go into a second pass. This reuses the reflection buffer before resolve and preserves the random sequence and full precision for each path. The buffer must fit one 104-byte record per GI tile within the device limits and twice the reflection storage. Other configurations run inline. In profiling mode the `queue_gi` control file accepts 0 or 1.
- `BG3PT_SPECIALIZE_GI=0` keeps the general GI queue for timing comparisons. With the default reuse and spatial settings, both queue shaders can specialize for one previous receiver. Changing those settings at runtime selects the general shaders automatically.
- `BG3PT_COMPACT=0` disables the separate dispatch that groups surviving reflection continuation rays together. The default queue holds one eighth of the input pixel count, rounded up. Overflow paths finish in the first dispatch. The renderer test compares both routes with identical seeds.

### Comparing hair and fog

Add `BG3PT_PROBE_DETAIL=1` to a launch with `BG3PT_PROBE=1` to record `surface.bin` during manual captures. Save it alongside the matching trace. The file contains at most 1920 × 1080 material and lighting samples, about 63 MiB at 4K. `tools/surface.py` requires NumPy. Its rectangle uses the coordinates of the internal render target. Class 5 selects hair. The optional `--light` filter selects samples with diffuse base red above 0.4.

```bash
python3 tools/surface.py .local/strands-dlaa-stock .local/strands-dlaa \
    --kind 5 --rect 1710 775 3310 1250 --light
```

When comparing a hairstyle, a similar overall brightness can hide a missing rim or a bright patch on the opposite side. Add `--by-facing` to group the samples by their surface normal in camera space. The left group has a horizontal normal component below −0.25, the right group above 0.25. The middle group includes both boundaries. The groups describe which way the material faces, regardless of its position on screen. The table gives mean linear light with exposure removed. Use `--scatter 102` to restrict the report to class 5 samples with that particular scatter byte. The value depends on the material. Multiple characters can have the same value, so also use `--rect` to isolate the character.

Compare the same pose and inspect both the pre-exposed image values and the scene-linear estimates. The report checks that the capture frame matches. It reports the distribution over the selected material, so a moving character can change the sample set.

For fog, launch with `BG3PT_PROBE=1 BG3PT_STAGE_TIMESTAMPS=1`. Settle the camera, finish any benchmark or manual capture and request 64 consecutive frames. Keep the camera and rendering mode fixed until the log reports `fog series complete` with `write=1`. Copy the result before the next request.

```bash
touch "$run/fog-series"
# After completion
python3 tools/fog.py "$run/fog.bin" --floor 100
```

This samples incident light at 64 × 36 columns through the fog grid, before density integration. Each column stores a path-length-weighted mean and a peak, with the exposure and fixed scale removed. The report uses the mean. It skips columns whose depth changes by more than one slice and those below the requested mean luminance. Adjust the threshold for darker levels. It reports relative standard deviation over time, absolute step divided by mean luminance and samples below 40% of the column median. Animated effects can also change the signal. Passing capture directories in frame order instead of a binary series measures more widely separated frames.

The same file includes a second measurement for camera turns. For each sample it reprojects the current grid through the previous camera, rejects clipped segments and integrates both exposures over the same visible length. For example, start a series just before turning the camera. Then run

```bash
python3 tools/fog.py "$run/fog.bin" --motion --floor 100 --min-motion 0.5
```

The report drops the first frame and measures displacement in 3D grid cells. At a silhouette it uses the same depth test and bilinear weights as the renderer, dropping blocked columns and redistributing their weights among the visible ones. Both stock and traced measurements use the actual reprojected position, including camera jitter. For each match, it divides the absolute change in light by the mean of the two luminances. A value of 2 means one measurement is zero. Changes in view direction, participating media and moving occluders still affect this metric. Use a matching stock turn for context.

- The main measurement uses rays that retained at least 80% of their visible length. `no_overlap` counts rays without a usable previous segment.
- `partial_overlap` groups shorter matches by shared length. Each group locates the largest relative change by frame and 64 × 36 probe coordinate.
- `column_fraction` shows how much that shared segment matters to the whole ray. It divides the absolute change integrated over the segment by the total incident light in the current column. A value of 0.01 means the change amounts to 1% of the current total. The report counts columns at or below `--floor` separately. The estimate excludes density, extinction and the unseen part of the previous ray. It cannot predict final pixel brightness.

To check how quickly the lighting settles, start recording **during** a turn at 24 FPS and release the camera control about half a second later. Leave the camera still until the recording finishes.

```bash
python3 tools/fog.py "$run/fog.bin" --settling --floor 100
```

The report needs at least three moving frames followed by 40 stationary frames. It treats a median shift above half a fog cell as motion. Each stationary frame needs at least 95% of its columns to retain 80% of their visible length. The comparison excludes columns that lost coverage, varied by more than one depth slice or ended too dim to measure.

`change_from_final` compares four-frame averages starting 0, 4, 8, 16 and 24 frames after the stop with the average over the last 12 frames. `consecutive_change` measures the first 16 steps between frames. Both use the same relative difference as `--motion`. A faster response can increase the size of individual steps. The final frames provide a local reference and can still contain motion from particles or changing lights.

The daylight fog pass uses [Beer’s law](https://pbr-book.org/4ed/Volume_Scattering/Transmittance) to estimate how much light reaches a fog sample from the sun and sky. It takes extinction and scattering coefficients from the current view. With transmittance `T` and scattering albedo `a`, the original direction receives weight `T` and the broader, twice-scattered lobe receives `a × (1 − T)`. This leaves the direct shafts separate from the broader contribution. Direct-only mode includes attenuation and indirect-only mode includes the broader lobe. Unlit mode skips both.

The shader reads at most four material samples per 4 × 4 × 2 block. When a foreground object clips a sample, the shader looks for an open column in the same 2 × 2 quadrant and clamps the read to the last visible slice. The path length grows with distance from the camera and stops at 12 metres by default. This assumes a locally uniform medium and reuses the incoming visibility, so it can still miss light around a corner.

Set `BG3PT_VOLUME_SCATTER_RADIUS=0` to disable the local attenuation and extra scattering event. Values from 1 to 32 specify the maximum path length in metres. In timing runs you can change `volume_scatter_radius` in the run directory to compare the values without restarting. Look for `pt-medium` in the capture trace to check that the density pass ran. If the material, view or depth range is unavailable the mod uses the existing direct and indirect passes alone.

Set `BG3PT_PROBE_VOLUME=1` for full depth profiles during manual frame captures. `volume.bin` starts with width, height, depth and row count as four little-endian uint32 values, followed by the frame number as a uint32 and exposure, phase anisotropy and near boundary as three floats. The remaining float4 values contain linear incident RGB and the end of each interval. The current format measures distance along the camera ray, starting at the near plane and advancing to the center of each slice. Zero indicates a clipped interval. The 16 evenly spaced horizontal rows are stored in row, column, depth order. At 4K the file is about 13 MiB. This opt-in readback is independent of the surface material readback.

When the fog material is available for readback, the same capture writes `medium.bin` (about 7 MiB at 4K). Keep the two files from the same frame together. The sixth uint32 in the material header identifies the units. Version 2 uses ray length. Version 1 used grid depth, so the two versions give different extinction and scattered light estimates. To distinguish an unlit region from a gap in the fog, run

```bash
python3 tools/fog.py "$run" --sections
```

For a fixed camera comparison, pass `--sections` to both `gallery.py capture` commands below. This saves the matching volume and medium beside each receipt and checks the frame numbers. Keep the camera and lens fixed while switching modes. The two profiles take about 40 MiB together at 4K. Run the following command with the reference first.

```bash
python3 tools/fog.py --compare-sections .local/forest-dlaa-stock .local/forest-dlaa
```

The ratios divide the candidate by the reference for each matched column. `weight` measures scattering after attenuation. `incident` measures the average incoming light weighted by that scattering. `scattered` measures their product. A change in one can explain a darker beam even when the other stays constant. The report excludes columns with negligible scattering, a dark reference or a depth mismatch of more than one slice. `dark` counts those receiving less than a quarter of the reference light. Similar slice counts alone cannot verify the camera pose.

For a colour shift that gets worse with distance, check `scattered_rgb`. It sums the scattered red, green and blue light across those same matched columns, then divides the candidate totals by the reference totals. A channel with no measurable reference returns `null`. `scene` uses scene light. `pre_exposed` includes the exposure of each capture, before final colour grading. With path lengths, the report also groups complete columns by their reference end distance, with boundaries at 15, 40 and 90 metres. A far column includes the fog between the eye and the endpoint.

To see where light enters a shaft, check `path_bands`. It splits each matched column at 5, 15, 25, 35, 50 and 90 metres from the near plane and keeps the extinction from the segments closer to the camera. Each pair lists the reference first. `weight` and `scattered` are totals over the matched columns. `incident` divides the latter by the former. `share` is the fraction of total scattered light contributed by the band. This can reveal excessive light in the foreground even when the totals match. Legacy captures without path lengths return an empty object.

The report counts columns clipped by depth, columns without scattering material and columns with material but no light. For illuminated and dark columns together it estimates the transmitted fraction, incident light weighted by the scattering coefficient, and light scattered toward the camera. It integrates along each camera ray before tone mapping. Older captures used axial view depth. The estimates are useful for comparing captures from the same camera. The two headers must agree on dimensions, row count and frame. The remaining three header words in `medium.bin` are the format version (2 for ray distance or 1 for axial depth) and two reserved zeros. Each row contains depth slices of RGBA half floats in X order. Divide by 8192 for RGB scattering and scalar extinction.

For sustained camera motion, run the benchmark below. `frames_with_aerial` counts aerial passes. `late_cloud_records` counts work recorded by a second worker after the surface pass began. `frames_with_volume_history` counts eligible history frames. Individual samples can still reject history. `rr_resets` helps distinguish reconstruction resets from lighting dropouts. `rr_early_camera` counts successful RR evaluations using a current camera obtained before the deferred pass. `rr_previous_camera` counts those using the previous frame’s camera. Older logs report these counts as `null`. The check flags a mismatch between aerial and cloud passes. For short diagnostic comparisons, the profiling controls `aerial_light` and `volume_light` accept 0 or 1. With the main renderer in mode 8, `volume_mode` accepts 6 for direct light only, 7 for indirect light only or 8 for both. This isolates the source of noise inside the fog while keeping surface lighting active. Restore `aerial_light` and `volume_light` to 1 and `volume_mode` to 8. Let the history settle before timing.

### Timing a gameplay sequence

With mode 8 restored, avoid further capture or mode changes during timing. Run

```bash
python3 tools/benchmark.py "$run" --seconds 60 --require-pass --require-gpu
```

Without `--seconds`, the tool reads an existing `timings.tsv`. The host check covers consecutive presents. The GPU check covers completion of consecutive reconstruction workloads. Neither measures the physical monitor's scanout. Both check resolution, per-frame replacement counts, known stock passes and RR versus SR. [Results and remaining gaps](results.md) explain the acceptance criteria.

When every GPU timestamp is valid, `gpu_reconstruction.geometry_groups` groups intervals by the geometry work in the frame that ends each interval. It distinguishes full builds and refits and, when available, frames with or without new static geometry uploads. For full builds, `gpu_reconstruction.rebuild_groups` also splits the intervals by cause, including changes in visibility and periodic refreshes. Missing or unrecognized causes appear under `unknown`. The first frame supplies the initial timestamp. An interval over 16.67 ms includes work outside the geometry pass, so use the stage timings to investigate the association.

### Profiling a change

Set `BG3PT_STAGE_TIMESTAMPS=1` before launch to time geometry, indirect lighting, direct lighting and resolve, refinement rays, volumes, sky, aerial scattering and light selection separately. The report includes medians, p99 and the slowest frame for each stage. Repeat the final test with the extra timestamp commands off.

With stage timestamps, `frame_gaps` reports the time between measured passes from the previous Ray Reconstruction completion to the current one. For example, `between_stages.emitters_to_geometry` covers the gap between selecting lights and processing geometry. That gap can include the game's own draws, other GPU work and waits. A long gap alone cannot identify its cause.

- `unmeasured_gpu_interval` totals the gaps per frame and counts overlapping stages once. Compare its sample count with `intervals`. A missing stage or a timestamp outside the frame excludes that interval from the gap statistics.
- `host_calls` measures CPU time spent inside Vulkan queue submission and presentation calls completed between consecutive samples. Calls can overlap GPU work. Keep these numbers separate when adding up the frame time.

**Sampling**

These settings isolate parts of the [sampling profile](#sampling-at-4k). The GI grid controls the spacing between proposals. Shading and final visibility still run at the input resolution.

| Experiment | Launch setting | What changes |
| --- | --- | --- |
| Denser sampling at DLSS Quality | `BG3PT_PERFORMANCE=0` | Select the native profile for GI and glossy transport. |
| Isolate GI grid density | `BG3PT_GI_STRIDE_X=2 BG3PT_GI_STRIDE_Y=2` | Change just the sampling strides. Both accept 1 through 3. |
| Check indirect paths | `BG3PT_QUEUE_GI=0` | Continue each GI pilot inline. |
| Check reflection paths | `BG3PT_COMPACT=0` | Continue reflected rays inline. |
| Check moving shafts of light | `BG3PT_VOLUME_INTERLEAVE=0` | Disable cycling through the four corners of each 2 × 2 block in the fog grid. |
| Check sun visibility in fog | `BG3PT_VOLUME_SPLIT=0` | Take one depth sample instead of one in each half of a slice. |

Change one setting at a time. Use [the moving fog comparison](#comparing-hair-and-fog) to check stability. A timing capture alone cannot reveal shifts in brightness or holes in the image.

**Geometry**

Look at `static_mesh_builds` for newly built meshes in the camera and extra shadow geometry. `caster_declined` counts requests that exceeded the cache. Some declined requests can share a textured mesh already in the scene. For recognized game builds on discrete GPUs with at least 20 GiB in a single device-local heap the default cache holds up to 25,165,824 triangles. On other GPUs the game requests 7,340,032. The larger allocation can fall back to the smaller one. Set `BG3PT_RIGID_TRIANGLES` to override the request. Buffer limits and alignment can reduce the actual capacity.

The separate stream for alpha-tested geometry reserves 3,670,016 triangles on the larger profile and 2,097,152 on the smaller profile. `BG3PT_MAX_CUTOUTS` overrides this request. Check `overflow_triangles` and `missing_masks` independently. An overflowing stream can turn a cutout into an opaque blocker. A missing mask can also mean the material, vertex layout or texture allocation needs investigation.

For a missing mask on a painted surface or panel, use `BG3PT_TRACE_MASKS=1` for one short turn. In the `packed mask` line, a nonzero `acquired` means the draw found a texture before mesh capture. If it is zero, check whether `recent` reached `pages`. That means all large pages were still in use or protected from eviction. `live` counts those seen in the current frame. The remaining counters describe the recording batch and may include other draws. Disable tracing before timing another run.

The geometry summary separates full builds from refits, counts particle builds and identifies refits that kept the layout while visibility changed. `entered_triangles_peak` is the largest separately built range. It includes the opaque stream when it runs separately. `hidden_triangles_peak` counts the largest number of triangles removed from a reused layout. The visibility budget counts incoming and outgoing triangles in that layout. The renderer checks the overall count and each of the opaque and alpha-tested groups separately, so a lot of foliage cannot hide a large change to the opaque geometry. Each group can change by at least one 4,096-triangle batch within the overall limit.

- `BG3PT_REFIT_PERMILLE` sets a fixed limit in thousandths from 0 to 250. The larger cache profile defaults to 125 (12.5%). Other GPUs default to `-1`, which uses 12.5% and tightens to 1% for 120 stable frames after a large displacement. Displacement still triggers a rebuild with a fixed limit. With `BG3PT_STAGE_TIMESTAMPS=1`, you can change the setting between runs by writing the value to `refit_permille` next to `mode`.
- With both opaque and alpha-tested geometry in view, BG3PT can build up to 524,288 moving opaque triangles separately. On discrete GPUs with at least 20 GiB of local memory, that capacity doubles to 1,048,576, with room for another 524,288 transient or newly visible masked triangles. This keeps changes in crowds from invalidating the much larger tree of leaves and branches. The streams share the main build when the separate range is too small. Set `BG3PT_SPLIT_OPAQUE=0` to compare with the mixed layout.
- For a live comparison on the larger profile, write `524288 262144 12` to `refit_budgets` alongside `mode` between measurements. These three integers set the opaque limit, masked limit and number of changed frames before a fresh build. Use `1048576 524288 12` to restore the defaults. Values above the allocated capacities are ignored. As with `refit_permille`, enable stage timings first.
- `BG3PT_WIND_FRAMES` controls grass shadows on the larger profile. The default `3` refreshes each qualifying group at least every third frame. Set `1` for current-frame wind with separate acceleration structures, or `0` for the original shared stream. The visible grass always uses the game’s current animation. The ray-traced geometry can trail it by up to two frames. A gap longer than 42 ms since capture, a change to the source geometry, or a return after culling triggers a fresh capture.
- The separate wind structures cover two verified instanced grass meshes. Check `wind frame` in the log for the total and newly captured triangle counts. Look for `geom=wind` and `wind_update=1` in a frame trace to find the draw that refreshed a patch. Other meshes and groups that cannot fit still use the per-frame path.
- `BG3PT_VIEW_REFIT=0` forces a rebuild on changes to view geometry. `BG3PT_PARTICLE_BLAS=0` also keeps transient triangles in the main structure.
- `BG3PT_BATCH_BLAS=0` issues separate Vulkan build commands for the camera, transient and newly visible geometry. By default these builds share a command when they have enough disjoint scratch space.

For a short diagnostic run, `BG3PT_TRACE_MOTION=1` samples one vertex in every 128 triangles. Set `BG3PT_TRACE_MOTION=2` to sample triangle centroids at a stride of eight for narrow meshes. The dense setting increases readback cost. Both settings log the four draws with the most displaced samples after a refit. Each record includes a vertex shader identifier, mesh and instance references, and the previous owner of a sample at the same primitive offset. It also samples new mesh uploads every eight frames and records any batch of at least 16 jobs. For each category, the two counts give the number of acceleration structures and their total triangles. During timing it also reports unique mesh requests over 300 frames, including those that exceeded the cache. `distinctPositions` is the minimum storage in triangles if opaque surfaces could share geometry across material variants. The diagnostic adds GPU readback and logging. Leave it off during timing runs.

## Isolated lighting timing

Run these commands on a quiet GPU to time GI, resolve and refinement without launching BG3. The test runs at 2560 × 1440 and reports the median of each GPU timestamp interval in milliseconds. Use the same binary and vary only the shaders for comparisons. The full renderer tests still run with Vulkan validation enabled.

```bash
for edges in 0 1; do
    BG3PT_BIN="$PWD/build" BG3PT_DATA="$PWD/build/testdata" \
    BG3PT_TEST_VALIDATION=0 BG3PT_BENCHMARK=72 \
    BG3PT_BENCHMARK_CUTOUTS=1 BG3PT_BENCHMARK_EDGES="$edges" build/test_renderer
done
```

Blockers 0, 1 and 2 use an open view, a partial solid occluder and an opacity mask, respectively. Set `BG3PT_BENCHMARK_CLUSTER=1` for 3, 4 and 9 lamps with differing ranges, channels and positions. The default budget of four candidates enumerates the first two lists and enables temporal and spatial reuse in the third. To time the 4K Quality sampling pattern, set `BG3PT_GI_STRIDE_X=3 BG3PT_GI_STRIDE_Y=3 BG3PT_SAMPLE_GLOSSY=1 BG3PT_GLOSSY_ROULETTE=1`. Set `BG3PT_BENCHMARK_GRID=1` to include the global light counts that BG3PT writes ahead of the list in the game. The default uses a raw list to exercise the fallback. Test the actual game separately before making frame rate claims.

## Isolated geometry timing

After building the test targets, use the device you want to measure and leave the main geometry capacity at its default. The following command limits the unrelated rigid mesh cache, then times 20 full builds and 140 refits per setting. It compares separate and batched Vulkan commands in a single process. The default split layout rebuilds opaque geometry every frame. Add `BG3PT_SPLIT_OPAQUE=0` to reproduce the mixed layout in the [original measurements](results.md).

```bash
BG3PT_BIN="$PWD/build" BG3PT_DATA="$PWD/build/testdata" \
BG3PT_RIGID_TRIANGLES=65536 BG3PT_BENCHMARK_GEOMETRY=20 build/test_renderer
```

## Native 4K comparison gallery

With an active `tools/test-linux` session, use `TEST_DLAA=1` and `BG3PT_PROBE=1` when launching. Install Python's Pillow package to check the final frame for blackouts. A valid lighting probe can still precede a broken post-processing pass. Choose a view and let generation and reconstruction stabilize. The following commands capture an existing view without moving the camera. The capture tool waits up to 90 seconds for both the PNG and the matching audit. It refuses to overwrite a saved image or receipt. The mode argument checks the current renderer. Change the mode in the run directory before capture.

```bash
echo 8 > .local/test/run/mode
sleep 5
python3 tools/gallery.py capture forest-dlaa 8
echo 0 > .local/test/run/mode
sleep 5
python3 tools/gallery.py capture forest-dlaa-stock 0
echo 8 > .local/test/run/mode
```

For moving details such as hair, also set `BG3PT_STAGE_TIMESTAMPS=1` when launching the test session. Add `--hold` to a capture command to pause presentation on the audited frame while Gamescope reads it.

```bash
python3 tools/gallery.py capture hair-dlaa 8 --hold
```

The layer resumes as soon as the tool releases the frame, or after six seconds if the tool stops responding. The tool rejects expired holds and mismatched frame numbers. Keep the camera still between the two captures. Animation, exposure and projection jitter can still change between modes. Leave this option off during performance tests.

The `capture` command records each receipt, so skip `record` and use `build` directly. For manual collection, run with `TEST_DLAA=1` and capture the same camera in modes 8 and 0. Allow the exposure and reconstruction history to stabilize after switching modes. Save an unmodified Gamescope PNG from each mode and request a frame capture at the same time. Keep `bg3pt.log`, `trace.txt` and `lighting.bin` from that capture in a directory under `.local/` with the PNG's stem. The audit refers to a nearby frame. The game clock continues running, so animation can differ between images.

For a scene called `forest`, use `out/screenshots/forest-dlaa.png` and `out/screenshots/forest-dlaa-stock.png`. Record each image once. The tool checks the 3840 × 2160 input and output, renderer, DLAA mode and frame audit and saves a receipt with the PNG hash. The build rechecks the receipts and requires each image in the directory to be listed. It compares viewing directions and surface positions at 2,304 locations to catch a camera change, such as a cut to dialogue. This allows some character motion and projection jitter. Still check the framing on the slider.

```bash
python3 tools/gallery.py record forest-dlaa 8
python3 tools/gallery.py record forest-dlaa-stock 0
python3 tools/gallery.py build .local/scenes.json
xdg-open out/screenshots/index.html
```

To check what reaches the display after reconstruction and tone mapping, install Pillow and compare two recorded captures. Give the stock stem first, followed by the mode 8 stem.

```bash
python3 tools/gallery.py compare forest-dlaa-stock forest-dlaa
```

This checks both receipts and the camera before matching surface probes. Around each match it averages a 15 × 15 pixel patch in the final 8-bit RGB image. `stock_luma` and `traced_luma` use the Rec. 709 luma coefficients on those display values. `mean_absolute` and `p90_absolute` describe absolute luma differences. `rgb_change` is the mean traced value minus stock for each channel. Sunlight and material groups can overlap. Hair is also counted in the broader `thin` group. Check the sample counts before drawing conclusions about small objects. Use `tools/surface.py` for dense hair measurements. Use the result to locate differences, then inspect the slider and the linear lighting and fog reports. Poses, exposure, the interface and particles can change between captures. Keep the HUD hidden.

In the gallery, select a location or use the arrow buttons to move between scenes. The `[` and `]` keys also switch scenes when the dropdown is closed and unfocused. Drag the divider to compare lighting at the same spot. At **1:1**, drag the image to pan and the gold handle to move the divider.

A minimal `.local/scenes.json` contains an array of scenes.

```json
[
  {"key": "forest", "title": "Forest", "note": "The leaves moved between captures."}
]
```

Add an optional `"variants": {"indirect": "Indirect light"}` to include a mode 7 image named `forest-dlaa-indirect.png`. The reserved suffixes `direct`, `indirect` and `off` require modes 6, 7 and 14. Custom variants use mode 8. Keep raw captures and the generated gallery out of the release archive.
