# Trying BG3PT

BG3PT is an experimental lighting replacement for the **Vulkan** version of Baldur’s Gate 3. It targets the native Linux and Windows x64 executables reporting engine build **7854485**. The Linux native game has been tested. On Windows the Vulkan DLL and Ray Reconstruction have been exercised in test applications. A full Windows game session remains unverified.

Use a GeForce RTX GPU with Vulkan ray queries, transform feedback and a driver providing DLSS Ray Reconstruction. Keep the game’s original files. The launcher enables the Vulkan layer and NGX adapter for that launch only. It doesn't install a system-wide layer or ship NVIDIA models.

1. Launch the unmodified game once, choose **DLSS Quality**, set **3840 × 2160** for the target configuration, apply the settings and close the game. Leave frame generation off.
2. Extract the archive to a separate directory. Keep the launcher, layer manifest, library and entire `shaders` directory together. Keep Steam running for the Steam version.
3. Launch with the appropriate command below. Let the first level finish loading before checking the log. On Linux, generating shaders for a new cache can take tens of minutes.

### Native 4K screenshots

In **Options → Video**, set **Resolution** to **3840 × 2160**, **Upscaling Type** to **Off** and **Anti-Aliasing** to **DLAA**. Apply the changes and return to the game. With the mod active, check for `NGX RR creation 0x1 3840x2160 -> 3840x2160 quality=5` and successful RR evaluations. The game may still report `quality=2` when it first creates its own DLAA feature. The RR adapter selects the native mode when both dimensions match.

Native 4K traces 2.25 times as many primary pixels as DLSS Quality. Switch back to DLSS Quality for the 60 FPS test.

## Linux

Use the native game executable. Both the mod and game paths may contain spaces. From the extracted `bg3pt-linux` folder, run

```bash
game="$HOME/.steam/steam/steamapps/common/Baldurs Gate 3/bin/bg3"
./run-linux --check "$game"
./run-linux "$game"
```

If your extractor didn't retain the executable bit, run `chmod +x run-linux`. If the library check reports missing OpenSSL 1.1 libraries, set `BG3PT_SNIPER` to your installed SteamLinuxRuntime_sniper directory. Only the two required compatibility libraries are linked into the mod’s own state directory.

### When the Linux driver has no RR library

Check `bg3pt.log` after launching. If RR is available, no extra files are needed. We saw `NGX RR capabilities available=0 init=0xbad00004` on a Linux driver that provided NGX without the RR feature. BG3's own DLAA still worked on that machine.

For that case, obtain `libnvidia-ngx-dlssd.so.310.9.16` from the [Linux release libraries in NVIDIA’s DLSS SDK](https://github.com/NVIDIA/DLSS/tree/v310.9.16/lib/Linux_x86_64/rel). Review the [SDK terms](https://github.com/NVIDIA/DLSS/blob/v310.9.16/LICENSE.txt). Keep just the RR library in a separate folder you control, for example `$HOME/NGX-RR`. Leave its versioned filename intact.

```bash
BG3PT_NGX_DIR="$HOME/NGX-RR" ./run-linux --check "$game"
BG3PT_NGX_DIR="$HOME/NGX-RR" ./run-linux "$game"
```

The layer keeps the game’s existing paths and adds the directory containing the native executable so NGX can still find the game’s DLSS library. The optional folder supplies RR. The log should show `NGX search paths` with `executable=1`. When the application requests a capability report, `SR=1` and `RR=1` indicate that it found both features. If the game hides DLAA and selects TAA, confirm that `libnvidia-ngx-dlss.so.*` is still present in the game’s `bin` folder. The launcher checks file presence. Only the creation and evaluation results in the game log confirm that RR works. Neither game files nor system libraries need to change.

### Launch from Steam on Linux

Keep the extracted Linux folder on a drive visible to Steam. Make both `run-steam` and `run-linux` executable. In BG3’s **Properties → General → Launch Options**, put the absolute path to `run-steam` just before `%command%`. For a folder installed at `~/.local/share/bg3pt`, this keeps an existing X11 preference.

```text
SDL_VIDEODRIVER=x11 "$HOME/.local/share/bg3pt/run-steam" %command%
```

With the native Linux version selected, press **Play**. The script runs the layer inside Steam Linux Runtime and preserves the launcher, overlay and game arguments. To temporarily play without the mod, create an empty `steam-disabled` file next to `run-steam`. Steam will pass the original command through on the next launch. Remove that file to re-enable BG3PT. You can also restore the previous launch options or add `BG3PT_DISABLE=1` at the start. Clearing launch options also removes other settings you added there. See [Steam’s launch options instructions](https://help.steampowered.com/en/faqs/view/7d01-d2dd-d75e-2955).

## Windows

Use a regular 64-bit PowerShell window in the extracted `bg3pt-windows` folder. Choose the Vulkan executable `bg3.exe`. The DirectX 11 executable and Proton are outside this build's scope. Adjust the drive and path for your Steam library.

```powershell
$game = 'D:\SteamLibrary\steamapps\common\Baldurs Gate 3\bin\bg3.exe'
.\run-windows.ps1 -Game $game -Check
.\run-windows.ps1 -Game $game
```

The check only verifies paths and files. Windows can ignore user-selected Vulkan layers for elevated processes. If your system blocks the script, check its contents and your local PowerShell policy.

## Verify the renderer

Read `bg3pt.log` in `$XDG_STATE_HOME/bg3pt` (defaults to `~/.local/state/bg3pt`) or `%LOCALAPPDATA%\BG3PT`. Set `BG3PT_DATA` before launch to choose another directory.

- Look for `BG3PT initialized mode=8`, `replace lighting`, `suppression active=1` and repeated `NGX RR evaluate 0x1` messages.
- At the target settings the RR creation line should include `2560x1440 -> 3840x2160 quality=2`. A startup SR evaluation can occur before the first scene supplies guides.
- At 4K DLSS Quality on the supported build, `GI stride=3x3` means the faster sampling profile is active. Native DLAA uses `GI stride=2x2`. Set `BG3PT_PERFORMANCE=0` before launch to keep the denser sampling grid at Quality.
- Unsupported builds, missing features or a failed RR setup can leave the game renderer active. Check for `unavailable`, `rejected`, `missed` or growing SR fallback counts. An image on screen alone doesn't prove the mod is active.

To compare lighting, write a single integer to a file named `mode` without an extension in that directory. Use **0** for the game renderer, **6** for direct light, **7** for indirect light and **8** for combined lighting. Mode **14** isolates emission and unlit content by switching off surface, sky, cloud and fog lighting. The file persists across launches. Restore 8 before comparing performance. Exposure and temporal history need a few frames to settle.

Two settings let you compare the lighting at launch. In the title cave, four additional spherical lights illuminate the set through ray-traced visibility and indirect bounces. Set `BG3PT_MENU_LIGHTS=0` to remove them. In levels with atmospheric daylight, `BG3PT_HAZE_PERCENT` controls how much of the sun's energy is scattered into the sky. It defaults to 12 and accepts 0 to 50. Lower values give stronger directional light. Occluders still block sky illumination.

An optional frame limiter is available when replacement is active. Set `BG3PT_FRAME_LIMIT` to a positive integer in FPS before launch, or put a rate in a file named `limit` next to `mode`. Use 0 for uncapped rendering, the default. The file overrides the launch setting and persists until you remove it. Changes take effect after up to 32 frames outside timed runs.

On Linux the launcher checks the CPU affinity it inherited. When all CPUs are available and the processor has a distinct high-capacity L3 cache, BG3PT lets the game threads share the cores attached to that cache. Look for `CPU affinity policy=cache` in the log. This helped with contention on our Ryzen 9 9950X3D. Set `BG3PT_CPU_AFFINITY=game` to leave BG3's assignments alone. Set it to `inherit` to let the workers use the launcher's original CPU set. These options only affect threads of the launched game.

### Reproduce the outdoor test settings

The RTX 4090 test used a 66 FPS limit. Reuse of compatible GI samples at edges and Russian roulette on the second bounce are enabled by default. To reproduce the test on Linux, launch from the extracted directory with

```bash
BG3PT_FRAME_LIMIT=66 ./run-linux "$game"
```

In Windows PowerShell, set the limit in the same window that launches the game.

```powershell
$env:BG3PT_FRAME_LIMIT = '66'
.\run-windows.ps1 -Game $game
```

The measured Linux result covers one camera and save. Check that the `mode` and `limit` files, if present, contain 8 and 66. To compare edge detail and indirect noise at a higher ray cost, launch with `BG3PT_EDGE_REUSE=0` or `BG3PT_ROULETTE=0`.

## Scope and removal

The game still supplies the camera, primary surfaces, lights as scene data, visible emissive art, post-processing and UI. A Vulkan layer can only trace geometry it observes. Expect possible shadows or reflections missing beyond the submitted scene, inaccurate secondary materials, noise, occasional ghosting and lighting differences. Split screen, all cinematics and all areas have yet to be verified. No minimum frame rate has been established across the game.

To turn BG3PT off completely, close BG3 and launch it normally without the wrapper. To uninstall, delete the extracted mod folder and, if desired, its dedicated state directory. No files need to be removed from the game directory.
