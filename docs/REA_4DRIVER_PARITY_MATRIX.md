# REA 4-Driver Parity Matrix (`582.78` / `582.99` / `621.14` / `621.47`)

Living machine-checked parity ledger comparing `nvdriver-windows` (`nvdriver_wddm.sys`, pure `#![no_std]` Rust) against all four reference NVIDIA Windows driver packages extracted under `C:\Users\Eric\nvdriver-ref\`:

| Package | Branch / SKU | `nvlddmkm.sys` Size | GSP Branch | Key Characteristics |
|---|---|---|---|---|
| `582.78` | R580 Desktop (WHQL DCH) | `110,691,560` B | R580 (`582.78`) | Consumer WDDM 3.2/3.3, GeForce locks (unlocked in `nvdriver-windows`) |
| `582.99` | R580 Datacenter / Tesla | `110,684,904` B | R580 (`582.99`) | TCC/WDDM dual mode, P2P/BAR1/ECC/MIG/vGPU controls |
| `621.14` | R620 Datacenter / Tesla | `102,238,952` B | R620 (`621.14`) | Blackwell/Rubin R620 GSP-RM (`0x47` continuations), Datacenter/TCC/NVML |
| `621.47` | R620 Desktop (WHQL DCH) | `102,285,544` B | R620 (`621.47`) | Blackwell RTX 5090 (`GB202`), WDDM 3.3, CUDA 13.5, D3D12/DML, Vulkan 1.4, OpenGL 4.6, NVENC/NVDEC |

---

## 1. Current Driver Surface Coverage (`v0.5.7.156`, `oem189.inf`)

- **WDDM `DriverInitializationData` DDIs Populated:** **89** (compile-time `offset_of!`-verified WDDM 2.4–3.3 table).
- **`DxgkDdiQueryAdapterInfo` (`DXGKQAITYPE`) Arms Handled:** **1** (`_`).
- **`D3DKMTEscape` ABI Constants (`src/common/abi/src/wddm.rs`):** **77** opcodes across KMD (`0x0100_xxxx`), Common (`0x0200_xxxx`), and RM (`0x0500_xxxx`) namespaces.
- **`\\.\NvAdminDevice` IOCTLs:** `0x08DE0004` (`ENUM_ADAPTERS`), `0x08DE0008` (`NVOS54` / `RM_ALLOC` / `RM_CONTROL` / `RM_FREE` with `PASSIVE_LEVEL` `MmCopyVirtualMemory` bounce marshaling).
- **Adapter Hot-Swap Stability:** `LAST_NOTIFIED_NODE_FENCE`, `last_completed_fence`, `d3d_q_head/tail`, and `gsp_lock` reset cleanly in `StartDevice`/`StopDevice` (zero-reboot `pnputil /install` verified `[H]`).

---

## 2. Subsystem Parity Tracker (Waves 21–26)

| Wave | Subsystem / API | Target Reference Packages | Status | Verification Gate |
|---|---|---|---|---|
| **Wave 16–20** | WDDM 3.3 Miniport, FSP CoT + R620 GSP-RM, CUDA 13.5 (`sm_120`), `llama.cpp` + `Qwen4-35B-A3B`, Windows ML / DirectML / Inbox WinML / ORT-CUDA, `strata` + Direct NVMe Engrams + HTTP API | `621.47`, `621.14` | **COMPLETE `[H]`** | `live-wire-probe`, `llama-completion` (`62.06 tok/s`), `verify_all_gpu.ps1` (4/4 x2), `strata` (`75.2 tok/s`) |
| **Wave 21** | Hot-Swap Adapter Restart + 4-Driver REA Parity Matrix | All 4 (`582.78`/`582.99`/`621.14`/`621.47`) | **COMPLETE `[H]`** | Zero-reboot hot-swap `v0.5.7.156` -> `verify_all_gpu.ps1` 4/4 PASS |
| **Wave 22** | Vulkan 1.4 (`nvoglv64.dll`: `vkEnumeratePhysicalDevices`, compute, graphics) & OpenGL 4.6 | `621.47`, `582.78` | **NEXT** | Live Vulkan compute + offscreen graphics + OpenGL 4.6 render probes |
| **Wave 23** | Direct3D 12 3D Graphics (VS/PS/RTV/DSV/Copy/Present), Direct3D 11, DXGI Swapchain/Flip | `621.47`, `582.78` | **PENDING** | Live D3D12 3D + D3D11 compute/3D + DXGI present probes |
| **Wave 24** | Hardware Video Engines (NVENC H.264/HEVC/AV1 unlimited sessions, NVDEC, OFA, NVJPG) | `621.47`, `621.14`, `582.78`, `582.99` | **PENDING** | Live NVENC concurrent encode + NVDEC decode probes |
| **Wave 25** | WDDM 3.3 Display/VidPn/MPO3/VRR/HDR, Full `nvidia-smi`/NVML (`Bus-Id`, `driver_version`, clocks, ECC, TCC/P2P), R580 + Pre-GSP parity | All 4 (`582.78`/`582.99`/`621.14`/`621.47`) | **PENDING** | `nvidia-smi` / `nvidia-smi -q` zero `ERR!` + exact `Bus-Id`/`driver_version` + full unit/replay suite |
| **Wave 26** | Full-Stack E2E Regression & Release Gate | All 4 | **PENDING** | All 8 E2E workloads + `validate_all.ps1` 6/6 PASS |
