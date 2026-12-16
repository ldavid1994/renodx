# Batman: Arkham City — HDR, DLAA/FSR, 64-bit PhysX & CPU Fixes (`batmanac`)

Native HDR10, DLAA/FSR anti-aliasing, modern AO/DoF/motion blur, a 64-bit GPU PhysX bridge, and UE3 CPU stutter fixes for the **Steam GOTY** release of Batman: Arkham City (DX11, 32-bit).

- **Tested:** Full main story end-to-end; Harley Quinn's Revenge and challenge maps spot-checked.
- **Requirements:** DirectX 11 enabled in the game launcher, and ReShade (with add-on support) installed as `dxgi.dll` in `Binaries\Win32\`.

## Installation

1. Extract `renodx-batmanac.addon32`, `renodx-batmanac-dlaa-host64.exe`, and `renodx-batmanac-physx-host64.cache` into `Binaries\Win32\` next to `BatmanAC.exe`.
2. **DLAA (NVIDIA RTX):** Drop `nvngx_dlss.dll` (310+ / DLSS 4, not bundled due to license) into `Binaries\Win32\`.
3. **FSR (AMD / Intel / non-RTX NVIDIA):** Drop `amd_fidelityfx_loader_dx12.dll` and `amd_fidelityfx_upscaler_dx12.dll` from AMD FidelityFX SDK v2.4.0 into `Binaries\Win32\`. Without `nvngx_dlss.dll` (or on non-RTX cards), the mod falls back to FSR automatically.
4. **Launcher settings:**
   - **DirectX 11 Features:** On (DX9 is not supported).
   - **Anti-Aliasing:** Off when using DLAA/FSR (enabling MSAA disables DLAA/FSR and custom AO).
   - **Motion Blur:** Off if you want to use the mod's Motion Blur.
   - **Depth of Field:** Keep **On** in the launcher — turning it off skips the game's color grading. Use the mod's **Depth of Field** slider if you want to turn blur off.
   - **In-game Brightness:** Leave at 50% and adjust **Game Brightness** in the RenoDX overlay.

## Features

### HDR & Color
- **True HDR10 output** on a borderless flip-model swap chain, pulling linear HDR straight from the float scene buffer before the game's SDR clip.
- **Tone mapping:** **Prism** (default, by Jon), **None**, or **Vanilla** (matches original SDR).
- **Color-grade bridge & 16-bit targets:** Runs HDR highlights cleanly through UE3's 16³ 3D LUT without crushing the vanilla look below white, and upgrades the LUT strip, DoF blur targets, and FXAA input to `RGBA16F`.
- **Effect fixes (outside Vanilla):** Unclips particle, lamp, puddle, and electric glows; keeps bloom hue intact; fixes dim flame cores (Steel Mill, Clayface, Wonder Tower); and restores clipped orange-to-white fire cores on 8-bit flipbook explosions instead of turning lime-green.

### DLAA & FSR Anti-Aliasing
Since `BatmanAC.exe` is 32-bit and DLSS/FSR 3.1+ are 64-bit only, `renodx-batmanac-dlaa-host64.exe` runs the upscaler out-of-process over shared DX11/DX12 textures and a GPU fence:
- **Inputs:** Pre-tonemap `RGBA16F` color, 8-phase Halton jitter (with `-1` texture LOD bias), 24-bit hardware depth, and temporally stabilized depth for flicker-free DoF.
- **Per-object motion vectors:** Tracks skinned characters, cloth/capes, rigid movers, PhysX debris, DX11 tessellated meshes, shader-animated foliage/vines, ropes/chains, ocean waves, and depth-writing particles.
- **Masks & edge cases:** Feeds translucency into DLSS/FSR reactive masks, delays falling rain and menu dirt until after upscaling, and keeps museum glass wire-mesh straight.

### Post-Processing (Optional)
- **Ambient Occlusion:** Replaces stock HBAO with **CORTAO** or **GT-VBAO** (requires MSAA off). Temporally filtered when DLAA/FSR is on, or denoised standalone when off.
- **Bokeh Depth of Field:** Replaces the game's quarter-res blur with a half-res split near/far bokeh DoF that preserves HDR highlights and follows the game's focus limits.
- **Motion Blur:** Jimenez 2014 reconstruction (`Object Only` or `Camera + Object`) driven by the same per-object motion vectors as DLAA/FSR (requires DLAA/FSR on).

### 64-bit GPU PhysX Bridge (NVIDIA)
Intercepts `PhysXCore.dll`'s 32-bit CUDA calls and executes the original PhysX PTX kernels on D3D12 via NVAPI inside the 64-bit helper, instead of in the game's 32-bit CUDA runtime.
- Ships with `renodx-batmanac-physx-host64.cache` to pre-build known kernels at startup (Courthouse, open world, Wonder City, challenge maps) and appends new ones automatically.
- Falls back cleanly to stock PhysX behavior on AMD/Intel or unsupported drivers. Can be toggled under **PhysX (Advanced)** (requires restart).

### UE3 & PhysX CPU Optimizations
- **Input layout caching:** Deduplicates UE3's per-frame `CreateInputLayout` churn (~`2.65 ms/frame` saved even with AA off).
- **Fast `_CIfmod` & radix particle sort:** Replaces `msvcr90`'s hot `fmod` calls on the x87 path (bit-identical) and swaps `Sort<FParticleOrder>` to a stable radix sort above 64 particles.
- **Render ring wakeups:** Short 100 us spin-poll on `GRenderCommandBuffer` before sleeping, skipping redundant `SetEvent` kernel calls when the render thread is already awake.
- **Staging-free texture uploads:** Replaces per-mip DX11 staging textures in `FD3D11Texture2D::Lock` with a reused CPU upload buffer (capped at 16 MB idle) + `UpdateSubresource`.
- **Multithreaded GC walk:** Runs UE3's `UObject` reachability walk across up to 6 worker threads with prefetching.
- **AVX2 / SSE4.1 PhysX ID search:** Vectorizes `PhysXCore.dll!IDPool::getNewID`'s `O(N)` free-list scan (32 IDs/step on AVX2, 16 on SSE4.1), eliminating 20–30 ms PhysX actor-burst hitches.
- **Automatic `PoolSize` overflow guard:** `BatmanAC.exe` shifts `BmEngine.ini`'s `PoolSize` left by 20 bits into a signed 32-bit int, so values like `2048` or `4096` (including texture pack launcher presets) wrap negative or to zero and cause heavy texture-creation stalls. Any value outside `1..2000` is automatically clamped in memory to half of available GPU VRAM (`512–1536 MiB`) without editing your ini file.

## Settings Quick Reference

- **Tone Mapper:** `Prism` (default), `None`, or `Vanilla`.
- **Brightness / Gamma:** Peak matches your display; Game & UI default to `203 nits`; Gamma defaults to `2.2`.
- **Grading & Effects:** Exposure (`1.15`), Prism sliders (`Highlight Definition 60`, `Contrast 53`), plus `Scene Grading`, `Bloom`, and `Depth of Field` (`50` = vanilla, `0` = off).
- **Anti-Aliasing:** Off by default. Choose `DLAA` (presets `K` default / `L` / `M`) or `FSR` (RCAS sharpening default On, `80`).
- **Motion Blur:** `Off` (default), `Object Only`, or `Camera + Object` (`Strength` = shutter angle, `Quality` = Low / Medium / High).
- **Ambient Occlusion:** `Game Default`, `CORTAO`, or `GT-VBAO` (`Quality` = Low / Medium / High, `Strength` = `100` default).
- **Depth of Field:** `Game Default` or `Bokeh` (`Quality` = Low 36 / Medium 64 / High 100).
- **64-bit PhysX Bridge (Advanced):** `Enabled` (default) or `Disabled` (applies on restart).

## Known Limitations

- **Avoid MSAA:** Lightmapped surfaces can blow out bright edge pixels into HDR bloom blobs under MSAA; use DLAA, FSR, or FXAA instead.
- **Subtitles & HUD:** Subtitles have no backing box over bright lamps, and HUD/map elements are unclipped outside Vanilla.
- **First-frame movers & distant LOD swaps:** Newly appearing objects or distant skeletal LOD switches fall back to the motion mask for 1 frame.
- **Untested configs:** FSR 4 (needs an FSR 4 AMD GPU on Windows 11; Windows 10 uses FSR 3.1) and super-ultrawide ratios (e.g. 32:9).
- **Steam GOTY only:** Engine hooks check exact byte signatures on startup; unsupported builds automatically disable AA while keeping HDR active.

## Building

Requires Visual Studio Build Tools (`x86` prompt for the add-on, `x64` prompt for the helper) and CMake + Ninja:

- **Add-on (x86):**
  ```bat
  cmake --preset clang-x86
  cmake --build --preset clang-x86-release --target batmanac
  ```
  Outputs `build32/Release/renodx-batmanac.addon32` (`clang-x86-debug` enables debug views/logging).

- **64-bit Helper (x64):**
  Optional FSR SDK v2.4.0 checkout (`PowerShell` or `cmd`, not Git Bash):
  ```bat
  git clone --depth 1 --filter=blob:none --sparse -b v2.4.0 https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK.git build/downloads/fsr/sdk
  git -C build/downloads/fsr/sdk sparse-checkout set --no-cone /Kits/FidelityFX/api/include/ /Kits/FidelityFX/upscalers/include/ /Kits/FidelityFX/signedbin/amd_fidelityfx_loader_dx12.dll /Kits/FidelityFX/signedbin/amd_fidelityfx_upscaler_dx12.dll /Kits/FidelityFX/docs/license.md
  ```
  Then build:
  ```bat
  cmake --preset clang-x64
  cmake --build --preset clang-x64-release --target batmanac_dlaa_host64
  ```
  Outputs `build/Release/renodx-batmanac-dlaa-host64.exe` alongside the FSR DLLs.

## Credits
- **RenoDX** — ShortFuse and contributors
- **Prism tone mapper** — Jon
- **CORTAO** — Daniel Isheden (Fenris Creations), MIT (https://github.com/theagentd/CORTAO)
- **GT-VBAO** — Intel XeGTAO (MIT, https://github.com/GameTechDev/XeGTAO) with visibility bitmask by Therrien, Levesque & Gilet (2023, https://arxiv.org/abs/2301.11376)
- **64-bit upscaler helper design** — adapted from ATN's Total War: Attila helper
