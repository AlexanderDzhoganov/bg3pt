# BG3PT

**Path-traced lighting for Baldur’s Gate 3 on Vulkan.**

BG3PT traces light from the sun, torches and other sources through the game world. A wall can block direct sunlight while light bouncing off the ground still reaches a character’s face. The same geometry shapes shadows and shafts of light in the fog.

[Try it on Linux](#try-it-on-linux) · [Windows setup](docs/PLAY.md#windows) · [Settings and troubleshooting](docs/PLAY.md) · [Benchmarks](docs/results.md#timing)

> [!IMPORTANT]
> This is an **experimental source preview**. You’ll need to build it first. Try it on a separate save and keep your usual Steam launch options handy. [Some Linux launches crashed before the menu](docs/results.md#startup) on both an RTX 4090 and an RTX 3090. Hair can still look brighter from behind. Thin shafts of sunlight can be softer and less stable in motion, and objects outside the camera view can cast incomplete shadows. See [the lighting comparisons](docs/results.md#sunlight-through-the-wreck).

## Can I run it?

Use **Baldur’s Gate 3 build 4.1.1.7854485** and a **GeForce RTX** GPU with a driver that supports Vulkan ray queries, transform feedback and DLSS Ray Reconstruction.

| Platform | Status |
| --- | --- |
| Native Linux x86-64 | Tested in game on an RTX 4090. Start here. |
| Windows x64 | The Vulkan layer and RR rendered test frames on an RTX 3090. [NGX shutdown stalled in the remote test](docs/results.md#windows). In-game testing is pending. |
| DirectX 11 or Proton | Outside the tested setup. Select the native Vulkan executable. |

## Try it on Linux

### 1. Set up the game

Launch BG3 normally, open **Options → Video**, select **DLSS Quality**, apply the settings and quit. For native 4K screenshots, use [DLAA instead](docs/PLAY.md#native-4k-screenshots).

### 2. Build the Steam launcher

Install the [Linux build dependencies](docs/build.md), including Zig 0.15, CMake, Ninja, Python 3, Vulkan headers, SPIRV-Tools and GNU binutils. From the repository root, run

```bash
python3 tools/fetch_headers.py
python3 tools/fetch_dxc.py
tools/build-linux
python3 tools/package.py linux
printf '"%s/run-steam" %%command%%\n' "$PWD/out/bg3pt-linux"
```

The last line prints your Steam launch option, including the quotes. Keep the whole `out/bg3pt-linux` folder together. You can leave it here if Steam can access it. BG3PT runs alongside the game and leaves the original game files in place.

### 3. Press Play

In Steam, right-click **Baldur’s Gate 3** and open **Properties → General → Launch Options**. Save your existing options, then paste the printed line. You can [keep custom settings such as X11](docs/PLAY.md#launch-from-steam-on-linux).

Press **Play** and load a save. The first shader build can take tens of minutes. You can also [launch from a terminal](docs/PLAY.md#linux).

### 4. Check that it’s working

Open `bg3pt.log` in `~/.local/state/bg3pt` (or `$XDG_STATE_HOME/bg3pt` if set). Look for `replace lighting`, `suppression active=1` and repeated `NGX RR evaluate 0x1` entries. If the game looks unchanged, check the [renderer log guide](docs/PLAY.md#verify-the-renderer) and [Linux Ray Reconstruction setup](docs/PLAY.md#when-the-linux-driver-has-no-rr-library).

BG3PT requests **preset F**, NVIDIA’s second-generation Ray Reconstruction transformer. The [preset guide](docs/PLAY.md#dlss-transformer-presets) explains when preset K applies and how to use it for the separate Super Resolution fallback on Linux.

## Compare the lighting or switch back

Leave the camera still and give the exposure a few seconds to settle after each change. These commands use the default Linux settings folder.

**Show the original lighting**

```bash
echo 0 > "${XDG_STATE_HOME:-$HOME/.local/state}/bg3pt/mode"
```

**Restore BG3PT**

```bash
echo 8 > "${XDG_STATE_HOME:-$HOME/.local/state}/bg3pt/mode"
```

The mode persists between launches. You can also try `6` for direct light alone or `7` for bounced light alone.

### Play without the mod

Quit BG3 and restore your previous Steam launch options. If you’d like to keep the shortcut, create an empty file called `steam-disabled` beside `run-steam` instead. Delete that file when you want to enable BG3PT again.

## How fast is it?

The target is **60 FPS at 3840 × 2160 with DLSS Quality on an RTX 4090**, without frame generation. In [one-minute camera turns with the Linux package](docs/results.md#linux-package-at-4k-quality), BG3PT averaged **72.6 FPS at the wreck** and **72.2 FPS in the forest** with its limiter off. The slowest seconds delivered 64 and 61 frames respectively. Some frames took longer than 16.67 ms. Other runs dipped below 60 during heavy system load. Performance across the full game remains unverified.

## Compare locations

On Linux, use the [isolated test launcher](docs/build.md#finding-repeatable-scenes) to load a copy of a save. To take the same party to a different area, [choose a scene, waypoint or map position](docs/build.md#visiting-a-different-area). These jumps can trigger quests and dialogue. Keep them in the test profile.

```bash
tools/test-linux --list-scenes
TEST_DLAA=1 tools/test-linux --scene park 0
```

The example takes the party from a copy of your latest save to Bloomridge Park. The scene list contains spoilers.

## How it works

The game supplies the camera, visible surfaces, materials, lights and motion vectors. BG3PT builds a scene for Vulkan ray queries and uses **ReSTIR DI** for direct light and **ReSTIR GI** for bounced light. These techniques reuse light samples across nearby pixels and frames. **DLSS Ray Reconstruction** denoises and reconstructs the image. BG3 retains its post-processing and interface.

For a closer look, see the [build and test guide](docs/build.md), [lighting checks and known limits](docs/results.md), [renderer design](docs/design.md) and [original plan](PLAN.md).

### Credits

BG3PT is an independent implementation. [BG3RTX](https://www.nexusmods.com/baldursgate3/mods/26453) informed the [initial research](docs/evidence.md). NVIDIA’s [RTXDI samples](https://github.com/NVIDIA-RTX/RTXDI/tree/v3.2.0) and [RTXDI runtime](https://github.com/NVIDIA-RTX/RTXDI-Library/tree/b67f61cd0bfa6792acbf5429bb29a68ee5cdd808) are the sampling references. The [DLSS SDK](https://github.com/NVIDIA/DLSS/tree/v310.9.16) provides the NGX interfaces. Game assets, other mods’ code and DLSS model binaries are excluded from this repository.
