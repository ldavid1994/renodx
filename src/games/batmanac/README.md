# Batman: Arkham City HDR + DLAA/FSR (`batmanac`)

HDR10 and native-resolution DLAA / FSR anti-aliasing for the **Steam GOTY** release of Batman: Arkham City (DX11, 32-bit).

- **Tested:** Main story end-to-end; Harley Quinn's Revenge and challenge maps spot-checked.
- **Requirements:** DX11 renderer enabled in the launcher, and ReShade (with add-on support) installed as `dxgi.dll` in `Binaries\Win32\`.

## Installation

1. Extract `renodx-batmanac.addon32`, `renodx-batmanac-dlaa-host64.exe` and `renodx-batmanac-physx-host64.cache` from `renodx-batmanac.zip` into `Binaries\Win32\` next to `BatmanAC.exe`. **For AMD FSR:** grab `amd_fidelityfx_loader_dx12.dll` and `amd_fidelityfx_upscaler_dx12.dll` from AMD's FidelityFX SDK v2.4.0 (not bundled, just like `nvngx_dlss.dll` for DLAA) and place them in `Binaries\Win32\` too.
2. **For NVIDIA DLAA (optional):** Place `nvngx_dlss.dll` (DLSS 310 or newer, not bundled due to NVIDIA's license) into `Binaries\Win32\`. Without it, or on non-RTX GPUs, the mod automatically falls back to FSR.
3. **Recommended launcher settings:**
   - **DirectX 11 Features:** On (DX9 is unsupported).
   - **Anti-Aliasing:** Off when using DLAA or FSR (MSAA disables DLAA/FSR and CORTAO/GT-VBAO automatically; FXAA is optional if not using DLAA/FSR).
   - **Motion Blur:** Off when using the mod's **Motion Blur** (while it is on, the mod's motion blur is skipped and its settings are greyed out).
   - **Depth of Field:** Keep **On** in the launcher (turning it off skips the game's color grade). Use the mod's **Depth of Field** slider if you want to disable blur.
   - **In-game Brightness:** Leave at the default middle (50%) and adjust **Game Brightness** in the RenoDX overlay instead.

## What It Does

### HDR & Color
- **HDR10 output** on a borderless flip-model swap chain, pulling linear HDR directly from the game's float scene before its SDR clip.
- **Tone mapping:** **Prism** (default, by Jon, with C-infinity roll-off and BT.2020 clip), **None**, or **Vanilla** (matches the original SDR presentation).
- **Color-grade bridge:** Smoothly scales HDR highlights through UE3's `[0, 1]` 16³ 3D LUT and restores full HDR range before tone mapping, preserving the original look below white.
- **Upgraded intermediates:** Upgrades the 256×16 LUT strip, DOF blur targets, and FXAA input target to `RGBA16F`.
- **HDR effect fixes (outside Vanilla):**
  - Unclips particle, electric, shockwave, puddle, and lamp glows and caps bloom by max channel so fire/glows keep their hue.
  - Fixes dim cores in emissive flame sheets (Steel Mill, Clayface, Wonder Tower).
  - Rebuilds clipped red in 8-bit flipbook fire/explosion textures (burning helicopter, Courthouse, Museum, Church) so cores transition cleanly from orange to warm white instead of lime-green.

### Native-Resolution DLAA & FSR (via 64-bit Helper)
Because DLSS and FSR 3.1/4 only ship as 64-bit DLLs while `BatmanAC.exe` is 32-bit, `renodx-batmanac-dlaa-host64.exe` runs the upscaler out-of-process over shared DX11 textures and a GPU fence:
- **Inputs:** Linear `RGBA16F` pre-tonemap color, 8-phase Halton camera jitter (with `-1` texture LOD bias twins and unjittered post-upscale passes), true 24-bit hardware depth (`R24_UNORM_X8`), and temporally stabilized depth for flicker-free post-upscale DOF.
- **Engine-driven per-object motion vectors:** Covers skinned characters, CPU cloth/capes, rigid movers and PhysX debris, DX11 tessellated meshes (dual-frame Hull + Domain evaluation), shader-animated foliage/vines/LOD fades, ropes and chains, ocean waves, and depth-writing particles/snow, with lifetimes tied to engine destructors.
- **Masks & overlays:** Feeds translucent effects into DLSS's bias-current-color mask and AMD-spec FSR Transparency & Composition / reactive masks; holds back falling rain and front-end menu dirt until after the upscaler; writes closest-pane depth/motion on museum wire-mesh display glass so the grid stays straight.

### 64-bit PhysX Bridge (NVIDIA)
With PhysX on High, the game runs PhysXCore's CUDA kernels through the 32-bit CUDA runtime. The bridge records PhysXCore's CUDA work in the add-on and runs it in the 64-bit helper on D3D12 instead, with the kernels' own PTX compiled through NVAPI:
- **Setting:** **64-bit PhysX Bridge** (PhysX section, Advanced), default `Enabled`. Read at game start: restart the game after changing it.
- **Shader cache:** `renodx-batmanac-physx-host64.cache` beside `renodx-batmanac-dlaa-host64.exe` lists the kernel shapes already seen; the helper builds them at launch, before PhysX switches over, so play does not stop to compile them. New shapes are appended as they appear. The bundled file covers the Courthouse, the open world, Wonder City and challenge maps.
- **Fallback:** Without a CUDA device, without NVAPI, or on a driver without D3D12 cubin shaders, the add-on logs the reason in `ReShade.log` and PhysX keeps running as it does without the mod.

### CPU Performance Fixes
- Deduplicates UE3's per-frame vertex declarations and holds bound shader states until their vertex shader ends, eliminating `~2.65 ms/frame` of redundant DX11 `CreateInputLayout` rebuilds (active whether DLAA/FSR is on or off).
- **`_CIfmod` x87 fast path:** particle rotation wraps call msvcr90's `fmod` about 370 000 times a second at the Courthouse; the common case is answered on the x87 registers, bit-identical to msvcr90, and every other input goes to msvcr90 itself.
- **Particle sort:** the sprite particle sort (`Sort<FParticleOrder>`) uses a stable radix sort above 64 entries, in the engine's order (largest key first); smaller sorts and NaN keys stay on the engine's own sort.
- **Render thread wakeups:** on the render command ring (`GRenderCommandBuffer`), the render thread polls for about 100 us before it sleeps, and the game thread calls `SetEvent` only when the render thread sleeps. Every other event is unchanged.
- **Streamed texture uploads:** a write-only `FD3D11Texture2D::Lock` hands out a reused CPU buffer (at most 16 MB kept idle) and `Unlock` uploads it with `UpdateSubresource`, instead of creating a staging texture for every mip.
- **Garbage collection:** the walk that finds every object still in use (UE3's reachability analysis, about 186 000 objects in the open world) runs on up to six worker threads with memory prefetching. It marks the same objects and clears the same references as the engine's walk.
- **PhysX object IDs:** PhysX 2.8 searches its whole list of freed IDs for the lowest one at every new object (`IDPool::getNewID` in `PhysXCore.dll`), which takes over 20 ms in a burst of new objects. The search now reads 32 IDs at a time with AVX2 (16 with SSE4.1) and returns the same ID. An unknown `PhysXCore.dll` keeps its own search.

## Key Settings

- **Tone Mapper:** `Prism` (default), `None`, or `Vanilla`.
- **Peak / Game / UI Brightness:** Peak defaults to your display's peak; Game and UI default to 203 nits.
- **Gamma Correction:** `2.2` (default) or `Off` (sRGB).
- **Color Grading:** Exposure (`1.15` default) works with None and Prism; Prism grading sliders (defaults: Highlight Definition `60`, Contrast `53`) adjust highlights, shadows, contrast, and saturation. **Scene Grading**, **Bloom**, and **Depth of Field** scale the game's effects (`50` = vanilla, `0` = off).
- **Anti-Aliasing:** Off by default. **Upscaling Method** selects `DLAA` (RTX + `nvngx_dlss.dll`) or `FSR` (FSR 4 where supported, FSR 3.1 elsewhere, requires D3D12 FL 12_0).
  - **DLAA Preset:** `K` (default, steadiest on thin geometry/grates), `L` / `M` (less trailing on fog/beams/flares, more shimmer on thin edges).
  - **FSR Sharpening / Sharpness:** Built-in RCAS pass (default On, `80`).
- **Motion Blur** (with Anti-Aliasing on): `Off` (default), `Object Only` (moving objects such as characters, capes and combat, without camera blur), or `Camera + Object`. Jimenez 2014 reconstruction (foreground/background split, directional neighbor dilation) on the anti-aliased HDR image, from the same motion vectors and depth the upscaler gets. **Strength** is the shutter angle (`50` = 180°), **Quality** the taps per pixel (`Low (9)`, `Medium (15)` default, `High (21)`). Requires the launcher's Motion Blur off.
- **Ambient Occlusion:** `Game Default` (the game's HBAO), `CORTAO` (Circular Occluder Ray-Traced AO) or `GT-VBAO` (ground-truth AO with a visibility bitmask), each replacing HBAO and requiring MSAA off (with MSAA on, the game's HBAO is used). **Quality** picks the depth samples per pixel (`Low`, `Medium` default, `High`: CORTAO 4 / 8 / 16, GT-VBAO 12 / 24 / 48), **Strength** is the power its occlusion is raised to, times 50 (`50` = base occlusion, `100` default = squared, `200` = fourth power, `0` = off). Filtered over time by DLAA/FSR when they are on; without them CORTAO uses its 13-tap filter and GT-VBAO three denoise passes.
- **Depth of Field** (its own section): **Mode** is `Game Default` (the game's quarter-resolution blur) or `Bokeh` (near and far objects blurred separately at half resolution, at the game's own focus and blur limits, with HDR highlights kept). **Quality** is the samples per blur kernel (`Low` 36, `Medium` 64 default, `High` 100; views with several blur sizes use several kernels). The **Depth of Field** slider under Effects sets the blur size (`50` = a full blur of 1% of the screen height). Works with or without DLAA/FSR; Tone Mapper `Vanilla`, detective mode and the game-over screen keep the game's depth of field.
- **Upscaler Status:** Displays the active upscaler and DLL version, or explains why anti-aliasing was disabled.
- **64-bit PhysX Bridge** (PhysX section, Advanced): `Enabled` (default) or `Disabled`; applies at the next game start.

## Optional: `BmEngine.ini` Texture Streaming Tweak

Optional and applied by you, not by the mod. It cuts UE3's DX11 `CreateTexture2D` mip churn while gliding through the open world. Back up `Documents\WB Games\Batman Arkham City GOTY\BmGame\Config\BmEngine.ini` first, then set:

```ini
[TextureStreaming]
PoolSize=1024
MemoryMargin=64
HysteresisLimit=60
DropMipLevelsLimit=48
StopIncreasingLimit=48
StopStreamingLimit=24
MinTimeToGuaranteeMinMipCount=10
MaxTimeToGuaranteeMinMipCount=60

[SystemSettings]
OnlyStreamInTextures=True
```

- Keep `PoolSize` at 2000 or below. The engine turns it into a signed 32-bit byte count, so 2048 becomes negative and 4096 becomes 0. The mod replaces any value outside 1 to 2000 for the session with half of the GPU's available memory, from 512 to 1536 (a line in `ReShade.log`), without changing the file.
- In the Steel Mill, `1024` instead of `4096` removed the six frames over 30 ms of a one-minute run and lifted 0.1% lows from 30.7 to 54.2 FPS.
- With 4K/8K texture packs (such as Redux), watch the 32-bit game's memory on very long sessions.
- The game or launcher can reset `PoolSize`; making `BmEngine.ini` read-only keeps it.
- Excluding the game folder from Windows Defender real-time scanning avoids scan spikes on `.upk` / `.tfc` streaming reads.

## Known Limitations

- **MSAA is not recommended:** Under MSAA, certain lightmapped surfaces extrapolate extreme bright edge pixels that bloom into blobs in HDR. Use DLAA, FSR, or FXAA instead.
- **Bright lamps behind subtitles & HUD overlays:** Subtitles have no backing box and HUD/map elements are no longer clipped at 1.0 outside Vanilla.
- **Distant skeletal LOD switches & first-frame movers:** Objects entering view or distant characters switching skeletal LODs have no prior-frame data for newly evaluated bones and fall back cleanly to the mask for 1 frame.
- **FSR 4 & non-16:9 aspect ratios:** FSR 4 (requires an FSR 4-capable AMD GPU; Windows 10 falls back to FSR 3.1) and ultrawide resolutions like 32:9 are untested.
- **Steam GOTY build:** Engine hooks verify exact byte patterns at startup; on an incompatible executable, anti-aliasing disables itself cleanly while HDR continues working.

## Building

Requires Visual Studio Build Tools (`x86` shell for the add-on, `x64` shell for the helper) and CMake/Ninja:

- **Add-on (x86):**
  ```bat
  cmake --preset clang-x86
  cmake --build --preset clang-x86-release --target batmanac
  ```
  Outputs `build32/Release/renodx-batmanac.addon32` (use `clang-x86-debug` for dev tools/debug views).
- **64-bit Helper (x64):**
  Optional FSR SDK v2.4.0 checkout before configuring (`PowerShell`/`cmd`, not Git Bash):
  ```bat
  git clone --depth 1 --filter=blob:none --sparse -b v2.4.0 https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK.git build/downloads/fsr/sdk
  git -C build/downloads/fsr/sdk sparse-checkout set --no-cone /Kits/FidelityFX/api/include/ /Kits/FidelityFX/upscalers/include/ /Kits/FidelityFX/signedbin/amd_fidelityfx_loader_dx12.dll /Kits/FidelityFX/signedbin/amd_fidelityfx_upscaler_dx12.dll /Kits/FidelityFX/docs/license.md
  ```
  Then configure and build:
  ```bat
  cmake --preset clang-x64
  cmake --build --preset clang-x64-release --target batmanac_dlaa_host64
  ```
  Outputs `build/Release/renodx-batmanac-dlaa-host64.exe` and copies the two FSR DLLs beside it.

## Credits
- **RenoDX** by ShortFuse and contributors
- **Prism tone mapper** by Jon
- **CORTAO** ambient occlusion by Daniel Isheden (Fenris Creations), MIT, https://github.com/theagentd/CORTAO
- **GT-VBAO**: Intel XeGTAO, MIT, https://github.com/GameTechDev/XeGTAO, with the visibility bitmask of Therrien, Levesque and Gilet, "Screen Space Indirect Lighting with Visibility Bitmask" (2023), https://arxiv.org/abs/2301.11376
- **DLAA/FSR 64-bit helper architecture** adapted from ATN's Total War: Attila helper
