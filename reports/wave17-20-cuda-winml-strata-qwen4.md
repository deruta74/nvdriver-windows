# Waves 17–20 Live RTX 5090 E2E Verification Report (`nvdriver_wddm.sys` v0.5.7.155)

**Date:** 2026-12-06  
**Target Hardware:** Live VFIO-attached NVIDIA GeForce RTX 5090 (`GB202`, `PCI\VEN_10DE&DEV_2B85&SUBSYS_176119DA&REV_A1`), 32 GiB GDDR7 (`30,720 MiB` DXGI / `32,607 MiB` CUDA), 170 SMs (`CC 12.0` / `sm_120`), Windows 11 x64 VM (`win10`).  
**Driver Build:** Pure `#![no_std]` Rust WDDM 3.3 miniport `nvdriver_wddm.sys` (`DriverVer = 12/06/2026,0.5.7.155`, installed as `oem188.inf`, `158,720` bytes, SHA-256 `9824208552b94ba6028faddcc52020f4c9673a2c257b02c669d64d7a25425536`).  
**Validation Gate (`tools/validate_all.ps1`):** **6/6 PASS** (`ntoskrnl.exe`: 42 imports, `HAL.dll`: 1 import, `largest_stack`: 616 bytes, `simd_instructions`: 0, `FORCE_INTEGRITY` `0x01e0`, 46/46 Rust unit tests + 7/7 PE gate self-tests).  
**Linux Reference Sync:** `nvdriver/nvdriver` checked at `cf955f97`.

---

## Executive Summary

All four target end-to-end GPU workloads now execute and pass numerically and functionally on the live RTX 5090 (`GB202`) under `nvdriver_wddm.sys` `v0.5.7.155`:

| Stage | Workload | Measured Result on `nvdriver_wddm.sys` v0.5.7.155 (`oem188.inf`) | Status |
|---|---|---|---|
| **Stage 1** | CUDA 13.5 Wire & RM Surface (`live-wire-probe.exe`) | All `\\.\NvAdminDevice` IOCTLs (`0x08DE0004`, `0x08DE0008`), `D3DKMTEscape` KMD/RM/NVML controls, and `UMDRIVERPRIVATE (0xCDF8)` scans return `0x00000000` | **PASS `[H]`** |
| **Stage 2** | `llama.cpp` CUDA 13.5 (`sm_120`, FlashAttention, CUDA Graphs) + `Qwen4-35B-A3B-UD-Q4_K_XL` | Prompt eval `57.59 tok/s` (`451.45 ms / 26 tok`), generation **`62.06 tok/s`** (`1417.92 ms / 88 tok`), **87 CUDA Graphs reused**, `0` reallocs, coherent output | **PASS `[H]`** |
| **Stage 3** | Windows ML & DirectML Suite (`verify_all_gpu.ps1` x2 back-to-back, `NVIDIA_TF32_OVERRIDE=0`) | **[1/4]** DXGI RTX 5090 `30720 MiB`; **[2/4]** ORT DirectML EP `min=31.594 ms`, `max_abs_err=1.430511e-06`, `cos_sim=1.00000000`; **[3/4]** Inbox `Windows.AI.MachineLearning.dll` `min=47.352 ms`, `max_abs_err=1.430511e-06`; **[4/4]** ORT CUDA EP (546/546 nodes) `min=2.920 ms`, `max_abs_err=1.668930e-06`, `cos_sim=1.00000000` (2/2 back-to-back runs) | **PASS 4/4 `[H]`** |
| **Stage 4** | `strata` (`strata-q4-lite.exe` + `serve.server`) + `Qwen4-35B-A3B-Balanced` + Direct NVMe Engrams (`--ple-io direct`) + MTP (`--spec 2`) + INT8 KV | 100% experts in VRAM (`18.20 GiB`), 160M-row `IQ4_NL` PLE table, `GET /health` HTTP 200, `POST /v1/chat/completions` HTTP 200: prompt **`185.4 tok/s`**, generation **`75.2 tok/s`** (`51/73` = 69.9% MTP acceptance) | **PASS `[H]`** |

---

## Key Root-Cause Fixes Landed in Waves 17–20

1. **GB202 `SM_120` Shader ISA ID (`src/nvidia/src/rmapi/mod.rs`):**
   - `UMDRIVERPRIVATE[+0x1893]` (`shader_isa_id`) previously reported `0x9003` (`SM_100` GB100 datacenter Blackwell), causing `nvgpucomp64.dll` to emit SM_100 SASS that miscomputed `RWByteAddressBuffer` bounds (`N/4` outputs) and DirectML compute kernels on RTX 5090.
   - Sweeping the field against `GetCachedBlob` bytecode size (`3618` B vs stock `3570` B) isolated the exact consumer Blackwell `SM_120` ISA ID as **`0x9004`**, and populated chip revision `rev_id` (`0xA1`) at `UMDRIVERPRIVATE[+0x00f4]`. This restored exact `256/256` `RWByteAddressBuffer` output and `1.43e-06` accuracy across the full 546-node DirectML / Inbox Windows ML graph.
2. **DirectML Node 3 Local Memory Setup (`kernel-wddm/src/hw_exec.rs`):**
   - Generalized `SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A/B/C` (`4 MiB` per-warp non-throttled local memory, `170` SMs) insertion to all Node 3 compute submissions (`n >= 1 && n < 255`), eliminating `SKEDCHECK05_LOCAL_MEMORY_TOTAL_SIZE` faults on 546-node DirectML graphs.
   - Wired Node 3 `SUBPB3` sibling GPFIFO dispatch, `flush_tlb_gb202` prior to `HwSelf`, and `PD2[3]` KMD page-table mapping in `ensure_channel_live`.
3. **DIRQL Fence Monotonicity & TDR Engine Reset DDIs (`kernel-wddm/src/dxgk.rs`):**
   - Enforced monotonic `LAST_NOTIFIED_NODE_FENCE[node]` inside DIRQL `sync_notify_dma_completed` strictly gated on `interrupt_type == 1` (`DXGK_INTERRUPT_DMA_COMPLETED`), preventing `DXGK_INTERRUPT_DMA_PREEMPTED` (`interrupt_type == 2`) from corrupting fence tracking and causing `BugCheck 0x119 (1, X, X)`.
   - Implemented `DdiQueryDependentEngineGroup`, `DdiQueryEngineStatus`, and `DdiResetEngine`.
4. **Eliminated DISPATCH_LEVEL `gsp_lock` Priority-Inversion Deadlock (`kernel-wddm/src/dxgk.rs`, `kernel-wddm/src/admin.rs`):**
   - `dxgk_ddi_escape` and `admin.rs` IOCTL handlers previously acquired `ctx.state_lock.lock_raise_to_dpc()` (DISPATCH_LEVEL) before acquiring `GspLockGuard`, which could deadlock against PASSIVE_LEVEL `gsp_lock` holders (`dxgk_ddi_destroy_context`, `dxgk_ddi_set_root_page_table`) during rapid process teardown/startup transitions.
   - Switched `dxgk_ddi_escape` and `admin.rs` to acquire `GspLockGuard` at PASSIVE_LEVEL with periodic `KeDelayExecutionThread(100us)` yields under contention, eliminating intermittent freezes across back-to-back DirectML / WinML / CUDA transitions.
5. **Driver Package Staging (`tools/package_driver.ps1 -StageHostUmdData`):**
   - Verified that staging `nvcubins.bin` alongside the INF in the gitignored `target/package` directory is required so `nvcuda64.dll` does not hit `CUDA_ERROR_FILE_NOT_FOUND` (`0x12d`) during `cuInit(0)`.
