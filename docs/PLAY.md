# Trying BG3PT

BG3PT replaces direct light, bounced light and shadows in **Baldur’s Gate 3 on Vulkan**. This is an experimental build for game version **4.1.1.7854485**. Start with a separate save.

- **Linux** has been tested with the native game on an RTX 4090. One launch crashed at the title screen. Five subsequent launches succeeded. The cause is still unknown.
- **Windows x64** has passed standalone renderer and Ray Reconstruction tests on an RTX 3090. The remote test stalled during NGX shutdown. The game itself still needs testing. Use `bg3.exe` for Vulkan.
- For an easy way back, keep a copy of your Steam launch options. You can [compare lighting in game](#compare-lighting-in-game) or [disable the mod](#scope-and-removal).

### Before you launch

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

If the launcher gives a permission error after extraction, run `chmod +x run-linux run-steam`. If the library check reports missing OpenSSL 1.1 libraries, set `BG3PT_SNIPER` to your installed SteamLinuxRuntime_sniper directory. Only the two required compatibility libraries are linked into the mod’s own state directory.

### When the Linux driver has no RR library

Check `bg3pt.log` after launching. If RR is available, no extra files are needed. We saw `NGX RR capabilities available=0 init=0xbad00004` on a Linux driver that provided NGX without the RR feature. BG3's own DLAA still worked on that machine.

For that case, obtain `libnvidia-ngx-dlssd.so.310.9.16` from the [Linux release libraries in NVIDIA’s DLSS SDK](https://github.com/NVIDIA/DLSS/tree/v310.9.16/lib/Linux_x86_64/rel). Review the [SDK terms](https://github.com/NVIDIA/DLSS/blob/v310.9.16/LICENSE.txt). Keep just the RR library in a separate folder you control, for example `$HOME/NGX-RR`. Leave its versioned filename intact.

```bash
BG3PT_NGX_DIR="$HOME/NGX-RR" ./run-linux --check "$game"
BG3PT_NGX_DIR="$HOME/NGX-RR" ./run-linux "$game"
```

The layer keeps the game’s existing paths and adds the directory containing the native executable so NGX can still find the game’s DLSS library. The optional folder supplies RR. The log should show `NGX search paths` with `executable=1`. When the application requests a capability report, `SR=1` and `RR=1` indicate that it found both features. If the game hides DLAA and selects TAA, confirm that `libnvidia-ngx-dlss.so.*` is still present in the game’s `bin` folder. The launcher checks file presence. Only the creation and evaluation results in the game log confirm that RR works. Neither game files nor system libraries need to change.

### DLSS transformer presets

BG3PT requests [preset F for Ray Reconstruction](https://www.nvidia.com/en-us/geforce/news/gamescom-2026-nvidia-geforce-rtx-dlss-4-5-announcements/) by default, including at DLSS Quality and DLAA. RR denoises and reconstructs the path-traced frame in one pass. Check for `requested=F(6)` on the `NGX RR creation` line and repeated successful evaluations. The log shows what BG3PT requested. Driver overrides and the installed libraries can affect what actually runs.

[Preset K](https://github.com/NVIDIA/DLSS/blob/v310.9.16/include/nvsdk_ngx_defs.h) is for Super Resolution (SR) at Quality, Balanced and DLAA. BG3 uses its own SR feature at startup and when BG3PT falls back to the engine renderer. It can also use SR in comparison mode. K is [unsupported for RR](https://github.com/NVIDIA/DLSS/blob/v310.9.16/include/nvsdk_ngx_defs_dlssd.h). Leave `BG3PT_RR_PRESET` unset for normal play.

For the optional K fallback on Linux, put these two [NVIDIA release libraries](https://github.com/NVIDIA/DLSS/tree/v310.9.16/lib/Linux_x86_64/rel) in a private folder such as `$HOME/NGX-BG3PT`. Review the [SDK terms](https://github.com/NVIDIA/DLSS/blob/v310.9.16/LICENSE.txt) and use only files you trust. Keep the game’s originals in place.

- `libnvidia-ngx-dlss.so.310.9.16` supplies SR.
- `libnvidia-ngx-dlssd.so.310.9.16` supplies RR.

Run the following from the Linux package directory.

```bash
BG3PT_NGX_DIR="$HOME/NGX-BG3PT" BG3PT_NGX_FIRST=1 ./run-linux "$game"
```

With `BG3PT_NGX_FIRST=1`, the optional directory goes first in the NGX search list. Look for `first=1` on the `NGX search paths` line. The SDK’s SR library chose K at Quality and DLAA in our [Linux test](results.md#ray-reconstruction-on-linux). Remove both variables to restore normal library selection. No model binaries are included with BG3PT.

For Steam, use this command in the same folder to print the launch option with both paths filled in.

```bash
printf 'BG3PT_NGX_DIR="%s/NGX-BG3PT" BG3PT_NGX_FIRST=1 "%s/run-steam" %%command%%\n' "$HOME" "$PWD"
```

### Launch from Steam on Linux

From the extracted Linux folder, run this command to print a launch option with the exact path to the launcher. Keep the quotes around paths with spaces.

```bash
printf '"%s/run-steam" %%command%%\n' "$PWD"
```

In Steam, right-click Baldur’s Gate 3 and open **Properties → General → Launch Options**. Save the original text, then paste the line you just printed. Keep the folder where Steam can reach it. If you already use X11, keep `SDL_VIDEODRIVER=x11` at the beginning. A setup in `~/.local/share/bg3pt` would look like this.

```text
SDL_VIDEODRIVER=x11 "$HOME/.local/share/bg3pt/run-steam" %command%
```

With the native Linux version selected, press **Play**. The script runs the layer inside Steam Linux Runtime and preserves the launcher, overlay and game arguments. To temporarily play without the mod, create an empty `steam-disabled` file next to `run-steam`. Steam will pass the original command through on the next launch. Remove that file to re-enable BG3PT. You can also restore the previous launch options or add `BG3PT_DISABLE=1` at the start. Clearing launch options also removes other settings you added there. See [Steam’s launch options instructions](https://help.steampowered.com/en/faqs/view/7d01-d2dd-d75e-2955).

## Windows

Keep Steam running for the Steam version. Double-click `run-windows.exe` and select **Baldurs Gate 3 → bin → bg3.exe**. Use a regular Windows account without elevation. Leave the console window open while you play.

You can also use a terminal to check the extracted files first. These examples use PowerShell in the extracted `bg3pt-windows` folder. Adjust the drive and path for your Steam library.

```powershell
$game = 'D:\SteamLibrary\steamapps\common\Baldurs Gate 3\bin\bg3.exe'
.\run-windows.exe --check $game
.\run-windows.exe $game
```

The check verifies the file paths and that the required layer and shader files have content. It does not initialize Vulkan or test RR. The separate `run-windows.ps1` launcher remains available for existing shortcuts. The native launcher works without PowerShell. Use the Vulkan executable. The DirectX 11 executable and Proton are outside this build’s scope.

## Verify the renderer

Read `bg3pt.log` in `$XDG_STATE_HOME/bg3pt` (defaults to `~/.local/state/bg3pt`) or `%LOCALAPPDATA%\BG3PT`. Set `BG3PT_DATA` before launch to choose another directory.

- Look for `BG3PT initialized mode=8`, `replace lighting`, `suppression active=1` and repeated `NGX RR evaluate 0x1` messages.
- At the target settings the RR creation line should include `2560x1440 -> 3840x2160 quality=2`. A startup SR evaluation can occur before the first scene supplies guides.
- At 4K DLSS Quality on the supported build, `GI stride=3x3` means the faster sampling profile is active. Native DLAA uses `GI stride=2x2`. Set `BG3PT_PERFORMANCE=0` before launch to keep the denser sampling grid at Quality.
- Unsupported builds, missing features or a failed RR setup can leave the game renderer active. Check for `unavailable`, `rejected`, `missed` or growing SR fallback counts. An image on screen alone doesn't prove the mod is active.

### Compare lighting in game

In the same folder as `bg3pt.log`, save a single number in a file called `mode` without an extension. In Windows, check that the filename does not end with `.txt`. Leave the camera still for a few seconds so the exposure settles.

| Number | Lighting |
| ---: | --- |
| 8 | BG3PT with direct and bounced light. This is the default. |
| 0 | Original game lighting |
| 6 | Direct light only |
| 7 | Indirect light only |
| 14 | Emission and unlit content, with surface, sky, cloud and fog lighting disabled |

The number persists between launches. Restore `8` before measuring performance. To remove the layer entirely, [start without the launcher](#scope-and-removal).

### Shader cache

BG3PT saves the lighting shaders it links to game materials in `forward-cache` beside `bg3pt.log`. This can speed up repeat launches and the first appearance of a material in a level. The game and driver still build their own caches.

The mod checks each entry before use and rebuilds missing or outdated shaders. The cache holds up to 192 MiB, plus temporary files while writing. **Keep it private** because it contains parts of the game’s shaders. You can delete this folder with the game closed or set `BG3PT_FORWARD_CACHE=0` before launch to skip reading and writing it.

### Optional settings

Two settings let you compare the lighting at launch. In the title cave, four additional spherical lights illuminate the set through ray-traced visibility and indirect bounces. Set `BG3PT_MENU_LIGHTS=0` to remove them. In levels with atmospheric daylight, `BG3PT_HAZE_PERCENT` sets an upper limit on the percentage of sunlight redirected into the sky. It defaults to 12 and accepts 0 to 50. The amount varies with the atmosphere and the sun’s angle. Lower values give stronger directional light. Occluders still block sky illumination.

On cards with at least 20 GB of VRAM, BG3PT spreads ray-traced grass updates across three frames. The blades you see still animate every frame. If shadows lag behind the grass, try `BG3PT_WIND_FRAMES=1`. Set it to `0` to free the extra grass buffers on the next launch.

For regular play with the default light sampling settings, BG3PT uses a specialized version of the main lighting shader. If you see a difference after updating, try `BG3PT_SPECIALIZE_RESOLVE=0` before launch. This keeps the same light samples and switches back to the general shader. Diagnostic modes, custom sampling budgets and areas with extra spherical emitters use the general shader automatically.

An optional frame limiter is available when replacement is active. Set `BG3PT_FRAME_LIMIT` to a positive integer in FPS before launch, or put a rate in a file named `limit` next to `mode`. Use 0 for uncapped rendering, the default. The file overrides the launch setting and persists until you remove it. Changes take effect after up to 32 frames outside timed runs.

On Linux the launcher checks the CPU affinity it inherited. When all CPUs are available and the processor has a distinct high-capacity L3 cache, BG3PT lets the game threads share the cores attached to that cache. Look for `CPU affinity policy=cache` in the log. This helped with contention on our Ryzen 9 9950X3D. Set `BG3PT_CPU_AFFINITY=game` to leave BG3's assignments alone. Set it to `inherit` to let the workers use the launcher's original CPU set. These options only affect threads of the launched game.

### Try the 4K performance settings

The capped Linux tests used **3840 × 2160**, **DLSS Quality**, no frame generation and a **70 FPS limit**. At the wreck and in the forest, the test camera turned left and right for a minute. Some frames took longer than 16.67 ms even when the average stayed above 60 FPS.

For Steam, add `BG3PT_FRAME_LIMIT=70` at the beginning of the launch option. From a Linux terminal, use the same `game` path as before.

```bash
BG3PT_FRAME_LIMIT=70 ./run-linux "$game"
```

In Windows PowerShell, set the limit in the same window that launches the game.

```powershell
$env:BG3PT_FRAME_LIMIT = '70'
.\run-windows.exe $game
```

If the limit has no effect, check the `mode` and `limit` files in the log directory. If present, they should contain `8` and `70` respectively. To try the denser GI grid at the same output resolution, set `BG3PT_PERFORMANCE=0` before launching. This costs more GPU time.

## Scope and removal

The game still supplies the camera, primary surfaces, lights as scene data, visible emissive art, post-processing and UI. A Vulkan layer can only trace geometry it observes. Expect occasional missing shadows and reflections outside the camera view, approximate secondary materials, noise and ghosting. Hair can still look brighter from behind. Narrow shafts of sunlight can be softer and less stable in motion than the originals. Split screen, all cinematics and all areas have yet to be verified. No minimum frame rate has been established across the game.

To turn BG3PT off completely, close BG3 and launch it normally without the wrapper. To uninstall, delete the extracted mod folder and, if desired, its dedicated state directory. No files need to be removed from the game directory.
