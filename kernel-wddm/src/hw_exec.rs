//! Live RTX 5090 (`GB202` / R620) hardware execution engine:
//! - Per-process Blackwell `GMMU_FMT_VERSION_3` 6-level wrapper (`PD4 -> PD3 -> WDDM PD2`)
//!   with private KMD 40-bit sub-window at `0x0000_00ff_ffe0_0000` (`PD2[3] -> KMD_PD1[511] -> KMD_PD0[255] -> KMD_PT_4K`).
//! - Live GSP-RM `FERMI_VASPACE_A` (`0x90f1`, externally owned) + `NV0080_CTRL_CMD_DMA_SET_PAGE_DIRECTORY` (`0x0080_1813`).
//! - Per-context live GSP-RM `KEPLER_CHANNEL_GROUP_A` (`0xa06c`) + `BLACKWELL_CHANNEL_GPFIFO_B` (`0xca6f`)
//!   + `BLACKWELL_COMPUTE_B` (`0xcec0`) / `BLACKWELL_B` (`0xce97`) / `BLACKWELL_DMA_COPY_B` (`0xcab5`).
//! - Hardware GPFIFO ring submission + 64-bit WFI semaphore release + BAR0 `0x00BB_0090` doorbell.
//!
//! Allocated exclusively in NonPagedPool to maintain `largest_stack <= 1024` and `simd_instructions == 0`.

use crate::dma::{DmaAllocation, DEFAULT_DMA_MAX_PHYS};
use crate::gsp_session::GspRuntimeSession;
use crate::klog;
use crate::nt::{
    ExAllocatePool2, ExFreePoolWithTag, KeDelayExecutionThread, KeQueryUnbiasedInterruptTime,
    NVWIN_POOL_TAG, POOL_FLAG_NON_PAGED,
};
use crate::pci::MappedBar0;
use core::mem::size_of;
use core::ptr;
use core::sync::atomic::{fence, AtomicU32, AtomicU64, Ordering};
use nv_win_abi::NvStatus;
use nv_win_core::channels::{GpEntry, HostFormat};
use nv_win_core::fifo::{NV_VIRTUAL_FUNCTION_DOORBELL_BAR0, USERD_GP_GET, USERD_GP_PUT};
use nv_win_core::gpu::MmioAccess;
use nv_win_core::mmu::{
    encode_dual_pde0_v3, encode_pde_v3, encode_pte_v3_with_kind, Aperture, Protection, Pte, K4,
    V3_PDE_INVALID,
};

pub const MAX_HW_VASPACES: usize = 16;
pub const MAX_HW_CHANNELS: usize = 16;

/// Private 2 MiB KMD GPU VA window inside 40-bit GPFIFO segment (`PD2[3] -> PD1[511] -> PD0[255]`).
/// Covers `512` x `4 KiB` pages: 16 channels x 32 pages (`0x2_0000` B per channel).
pub const KMD_VA_BASE: u64 = 0x0000_00ff_ffe0_0000;
/// Private 254 MiB KMD GR context buffer GPU VA window (`PD2[3] -> PD1[511] -> PD0[128..254]`):
/// - `0x0000_00ff_f000_0000..0x0000_00ff_f800_0000` (128 MiB): GPU-global GR context buffers
/// - `0x0000_00ff_f800_0000..0x0000_00ff_fc00_0000` (64 MiB): 16 x 4 MiB fixed per-channel `MAIN` + `PATCH`
pub const KMD_GR_VA_BASE: u64 = 0x0000_00ff_f000_0000;
const KMD_CH_GR_VA_BASE: u64 = 0x0000_00ff_f800_0000;
const KMD_CH_GR_STRIDE: u64 = 0x0040_0000; // 4 MiB per channel (>= 0x377000 + 0x9000)
/// `0x0000_00ff_fc00_0000..0x0000_00ff_fd00_0000` (16 MiB): 16 channels x 7 siblings x 128 KiB
const KMD_SIB_VA_BASE: u64 = 0x0000_00ff_fc00_0000;
const KMD_SIB_CH_STRIDE: u64 = 0x0010_0000; // 1 MiB per HwChannel (up to 8 x 128 KiB)
const KMD_SIB_SLOT_STRIDE: u64 = 0x0002_0000; // 128 KiB per sibling channel
const GR0_SIBLING_COUNT: usize = 7;
const SIB_GPFIFO_RING_BYTES: usize = 0x4000; // 16 KiB = 2,048 GPFIFO entries per sibling
const SIB_GPFIFO_ENTRIES: u32 = (SIB_GPFIFO_RING_BYTES / 8) as u32;
const SIB_GPFIFO_MASK: u32 = SIB_GPFIFO_ENTRIES - 1;
const KMD_GR_PD0_START: usize = 128;
const KMD_GR_PT_SLOTS: usize = 127;
const KMD_PD2_INDEX: usize = 3;
const KMD_PD1_INDEX: usize = 511;
const KMD_PD0_INDEX: usize = 255;

/// Number of GPU-wide global GR context buffers managed for `GB202` `PROMOTE_CTX`.
const GR_GLOBAL_COUNT: usize = 7;
/// `NV_LITTER_NUM_SUBCTX` on Blackwell `GB202`: 64 x 4 KiB per-VEID subcontext headers appended to `MAIN`.
const GB202_SUBCTX_HEADER_BYTES: usize = 64 * 0x1000;

/// Per-channel GPFIFO ring size: `64 KiB` (`8,192` x `8 B` entries = `16` x `4 KiB` pages).
const GPFIFO_RING_BYTES: usize = 0x1_0000;
const GPFIFO_ENTRIES: u32 = (GPFIFO_RING_BYTES / 8) as u32;
const GPFIFO_MASK: u32 = GPFIFO_ENTRIES - 1;

/// RM class IDs verified against `NVIDIA/open-gpu-kernel-modules` `621.73.03` for `GB202` (RTX 5090).
const CLASS_FERMI_VASPACE_A: u32 = 0x90f1;
const CLASS_KEPLER_CHANNEL_GROUP_A: u32 = 0xa06c;
const CLASS_BLACKWELL_CHANNEL_GPFIFO_B: u32 = 0xca6f;
const CLASS_BLACKWELL_COMPUTE_B: u32 = 0xcec0;
const CLASS_BLACKWELL_B: u32 = 0xce97;
const CLASS_BLACKWELL_DMA_COPY_B: u32 = 0xcab5;
const CLASS_KEPLER_INLINE_TO_MEMORY_B: u32 = 0xa140;
const CLASS_FERMI_TWOD_A: u32 = 0x902d;

/// RM control commands verified against `621.73.03` / `620.85.02`.
const CTRL_DMA_SET_PAGE_DIRECTORY: u32 = 0x0080_1813;
const CTRL_STATIC_KGR_GET_CTX_BUFS: u32 = 0x2080_0a32;
const CTRL_GPU_PROMOTE_CTX: u32 = 0x2080_012b;
const CTRL_GPU_EVICT_CTX: u32 = 0x2080_012c;
const CTRL_TSG_GPFIFO_SCHEDULE: u32 = 0xa06c_0101;
const CTRL_CHAN_GPFIFO_SCHEDULE: u32 = 0xa06f_0103;
const CTRL_CHAN_STOP_CHANNEL: u32 = 0xa06f_0112;
const CTRL_CHAN_GET_WORK_SUBMIT_TOKEN: u32 = 0xc36f_0108;

/// Blackwell `GB202` PF VREG MMU TLB invalidate & L2 sysmem invalidate BAR0 offsets (`gb100/dev_vm.h`).
const BAR0_MMU_INVALIDATE: u32 = 0x00b8_30b0;
const BAR0_L2_SYSMEM_INVALIDATE: u32 = 0x00b8_0f10;
const BAR0_L2_SYSMEM_INVALIDATE_COMPLETED: u32 = 0x00b8_0f14;

/// Exact R620.85.02 Blackwell `GB202` synchronous MMU TLB flush (`ACK_GLOBALLY | SYS_MEMBAR | ALL_PDB | ALL_VA`)
/// + GPU L2 sysmem cache invalidation so newly updated PTEs/PDEs and user-mode pushbuffers are immediately coherent.
#[inline(never)]
pub fn flush_tlb_gb202(bar0: &mut MappedBar0) {
    fence(Ordering::SeqCst);
    let mut attempt = 0u32;
    while attempt < 2 {
        let mut spins = 0u32;
        while (bar0.read32(BAR0_MMU_INVALIDATE) & 0x8000_0000) != 0 && spins < 100_000 {
            core::hint::spin_loop();
            spins += 1;
        }
        // TRIGGER(31) | ACK_GLOBALLY(7) | SYS_MEMBAR(6) | ALL_PDB(1) | ALL_VA(0) = 0x8000_00c3
        bar0.write32(BAR0_MMU_INVALIDATE, 0x8000_00c3);
        let mut status = bar0.read32(BAR0_MMU_INVALIDATE);
        spins = 0;
        while (status & 0x8000_0000) != 0 && spins < 100_000 {
            core::hint::spin_loop();
            status = bar0.read32(BAR0_MMU_INVALIDATE);
            spins += 1;
        }
        // Retry once if HW reported SKIPPED (bit 30).
        if (status & 0x4000_0000) == 0 {
            break;
        }
        attempt += 1;
    }
    // Also flush GPU L2 cached sysmem lines (GB202 NV_VIRTUAL_FUNCTION_PRIV_FUNC_L2_SYSMEM_INVALIDATE).
    let tok = bar0.read32(BAR0_L2_SYSMEM_INVALIDATE) & 0x7fff_ffff;
    let mut spins = 0u32;
    while spins < 50_000 {
        let comp = bar0.read32(BAR0_L2_SYSMEM_INVALIDATE_COMPLETED);
        if (comp & 0x8000_0000) == 0 {
            break;
        }
        let diff = tok.wrapping_sub(comp & 0x7fff_ffff) & 0x7fff_ffff;
        if diff > 140 {
            break;
        }
        core::hint::spin_loop();
        spins += 1;
    }
    fence(Ordering::SeqCst);
}

/// Engine types (`NV2080_ENGINE_TYPE_*`, `621.73.03`).
const ENGINE_GR0: u32 = 1;
const ENGINE_COPY0: u32 = 9;

/// `NV_ADDRESS_SPACE` / `NV_MEMORY_*` (`621.73.03`).
const ADDR_SYSMEM: u32 = 1;
const NV_MEMORY_CACHED: u32 = 0;

/// Per-WDDM-process hardware VASpace wrapping WDDM's 47-bit `PD2` under `PD4[0] -> PD3[0]`.
pub struct HwVaSpace {
    pub in_use: bool,
    pub root_pd2_pa: u64,
    pub root_ap: Aperture,
    pub gsp_vaspace_handle: u32,
    pub pd_bound: bool,
    pub pd4_dma: Option<DmaAllocation>,
    pub pd3_dma: Option<DmaAllocation>,
    pub kmd_pd1_dma: Option<DmaAllocation>,
    pub kmd_pd0_dma: Option<DmaAllocation>,
    pub kmd_pt_dma: Option<DmaAllocation>,
    /// Lazy 4 KiB page tables for `PD0[224..254]` (`KMD_GR_VA_BASE`, 62 MiB GR context window).
    pub kmd_gr_pts: [Option<DmaAllocation>; KMD_GR_PT_SLOTS],
    /// Mapped GPU VAs for the 8 GPU-global GR context buffers inside this VASpace.
    pub global_gr_vas: [u64; GR_GLOBAL_COUNT],
    /// Next free 64 KiB-aligned GPU VA inside `KMD_GR_VA_BASE..KMD_VA_BASE`.
    pub next_gr_va: u64,
}

/// GPU-wide global GR context buffer descriptors & DMA allocations (`GB202` `bClientRmAllocatedCtxBuffer`).
pub struct GrGlobalCtx {
    pub queried: bool,
    pub initialized: bool,
    pub main_size: usize,
    pub patch_size: usize,
    pub sizes: [usize; GR_GLOBAL_COUNT],
    pub bufs: [Option<DmaAllocation>; GR_GLOBAL_COUNT],
}

/// Sibling hardware channel (`subctx 1..7`) inside a `GR0` TSG for concurrent multi-PB execution.
pub struct SiblingChannel {
    pub ready: bool,
    pub chan_handle: u32,
    pub compute_handle: u32,
    pub gr3d_handle: u32,
    pub twod_handle: u32,
    pub work_submit_token: u32,
    pub gp_put: u32,
    pub gpfifo_va: u64,
    pub fence_pb_va: u64,
    pub sem_va: u64,
    pub submitted_fence: AtomicU32,
    pub sem_cpu_va: AtomicU64,
    pub instance_dma: Option<DmaAllocation>,
    pub userd_dma: Option<DmaAllocation>,
    pub mthdbuf_dma: Option<DmaAllocation>,
    pub gpfifo_dma: Option<DmaAllocation>,
    pub fence_pb_dma: Option<DmaAllocation>,
    pub sem_dma: Option<DmaAllocation>,
}

/// Per-WDDM-context live GSP-RM Blackwell hardware channel.
pub struct HwChannel {
    pub in_use: bool,
    pub ready: bool,
    pub context_handle: u32,
    pub node_ordinal: u32,
    pub vaspace_idx: usize,
    pub tsg_handle: u32,
    pub chan_handle: u32,
    pub compute_handle: u32,
    pub gr3d_handle: u32,
    pub i2m_handle: u32,
    pub twod_handle: u32,
    pub copy_handle: u32,
    pub work_submit_token: u32,
    pub cid: u32,
    pub gp_put: u32,
    pub gpfifo_va: u64,
    pub fence_pb_va: u64,
    pub sem_va: u64,
    pub main_ctx_va: u64,
    pub patch_ctx_va: u64,
    pub pb0_ring_base: u64,
    pub last_gp_count: AtomicU32,
    pub last_gp0: AtomicU64,
    pub last_gp1: AtomicU64,
    pub last_gp2: AtomicU64,
    pub stall_fence: AtomicU32,
    pub stall_gp_count: AtomicU32,
    pub stall_gp0: AtomicU64,
    pub stall_gp1: AtomicU64,
    pub submitted_fence: AtomicU32,
    pub notified_fence: AtomicU32,
    pub pending_sib_mask: AtomicU32,
    pub engine_ordinal: AtomicU32,
    pub sem_cpu_va: AtomicU64,
    pub pending_since_us: AtomicU64,
    pub hung_logged: AtomicU32,
    pub instance_dma: Option<DmaAllocation>,
    pub userd_dma: Option<DmaAllocation>,
    pub mthdbuf_dma: Option<DmaAllocation>,
    pub err_notif_dma: Option<DmaAllocation>,
    pub gpfifo_dma: Option<DmaAllocation>,
    pub fence_pb_dma: Option<DmaAllocation>,
    pub sem_dma: Option<DmaAllocation>,
    pub main_ctx_dma: Option<DmaAllocation>,
    pub patch_ctx_dma: Option<DmaAllocation>,
    pub num_siblings: u8,
    pub siblings: [SiblingChannel; GR0_SIBLING_COUNT],
}

/// Adapter-wide NonPagedPool manager for live Blackwell VASpaces and hardware channels.
pub struct HwExecManager {
    pub next_rm_handle: u32,
    pub last_ce_pb_pa: u64,
    pub poller_epoch: AtomicU64,
    pub gr_global: GrGlobalCtx,
    pub vaspaces: [HwVaSpace; MAX_HW_VASPACES],
    pub channels: [HwChannel; MAX_HW_CHANNELS],
    /// Off-stack scratch buffer for GSP-RM alloc/control payloads (`0x700` B >= `0x680` KGR_GET_CTX_BUFS).
    pub rpc_buf: [u8; 0x700],
    /// Off-stack scratch buffer for D3D12 GPU-resident GPFIFO entries.
    pub d3d_gp_scratch: [u64; 256],
}

#[inline(never)]
fn fill_invalid_pdes_4k(dma: &mut DmaAllocation, dual: bool) {
    let ptr = dma.as_mut_ptr().cast::<u64>();
    let count = dma.size() / 8;
    let mut i = 0usize;
    while i < count {
        unsafe { ptr::write_volatile(ptr.add(i), V3_PDE_INVALID) };
        i += 1;
    }
    let _ = dual;
}

#[inline(never)]
fn write_mem_desc(buf: &mut [u8], off: usize, base: u64, size: u64) {
    buf[off..off + 8].copy_from_slice(&base.to_le_bytes());
    buf[off + 8..off + 16].copy_from_slice(&size.to_le_bytes());
    buf[off + 16..off + 20].copy_from_slice(&ADDR_SYSMEM.to_le_bytes());
    buf[off + 20..off + 24].copy_from_slice(&NV_MEMORY_CACHED.to_le_bytes());
}

#[inline(never)]
fn zero_slice(buf: &mut [u8]) {
    let mut i = 0usize;
    while i < buf.len() {
        buf[i] = 0;
        i += 1;
    }
}

#[inline]
fn now_us() -> u64 {
    unsafe { KeQueryUnbiasedInterruptTime() / 10 }
}

#[inline(never)]
fn sleep_100us() {
    if crate::sync::SpinLock::at_or_above_dpc() {
        let dl = now_us().saturating_add(50);
        while now_us() < dl {
            core::hint::spin_loop();
        }
        return;
    }
    let ticks: i64 = -1_000; // 100 us
    unsafe {
        let _ = KeDelayExecutionThread(0, 0, &ticks);
    }
}

impl HwExecManager {
    /// Allocates and zero-initializes `HwExecManager` in NonPagedPool.
    #[inline(never)]
    pub unsafe fn alloc_uninit() -> *mut Self {
        let raw =
            unsafe { ExAllocatePool2(POOL_FLAG_NON_PAGED, size_of::<Self>(), NVWIN_POOL_TAG) };
        if raw.is_null() {
            return ptr::null_mut();
        }
        let p = raw.cast::<Self>();
        unsafe {
            ptr::write_bytes(p, 0, 1);
            (*p).next_rm_handle = 0x7700_0001;
        }
        p
    }

    #[inline]
    fn alloc_rm_handle(&mut self) -> u32 {
        let h = self.next_rm_handle;
        self.next_rm_handle = self.next_rm_handle.wrapping_add(1);
        if self.next_rm_handle < 0x7700_0001 {
            self.next_rm_handle = 0x7700_0001;
        }
        h
    }

    /// Finds or allocates a `HwVaSpace` keyed by WDDM's root `PD2` physical address.
    #[inline(never)]
    pub unsafe fn get_or_create_vaspace(&mut self, root_pd2_pa: u64) -> Option<usize> {
        if root_pd2_pa == 0 {
            return None;
        }
        for i in 0..MAX_HW_VASPACES {
            if self.vaspaces[i].in_use && self.vaspaces[i].root_pd2_pa == root_pd2_pa {
                return Some(i);
            }
        }
        let mut slot = None;
        for i in 0..MAX_HW_VASPACES {
            if !self.vaspaces[i].in_use {
                slot = Some(i);
                break;
            }
        }
        let idx = slot?;
        let mut pd4 = unsafe { DmaAllocation::alloc_coherent(0x1000, DEFAULT_DMA_MAX_PHYS)? };
        let mut pd3 = unsafe { DmaAllocation::alloc_coherent(0x1000, DEFAULT_DMA_MAX_PHYS)? };
        let mut kmd_pd1 = unsafe { DmaAllocation::alloc_coherent(0x1000, DEFAULT_DMA_MAX_PHYS)? };
        let mut kmd_pd0 = unsafe { DmaAllocation::alloc_coherent(0x1000, DEFAULT_DMA_MAX_PHYS)? };
        let kmd_pt = unsafe { DmaAllocation::alloc_coherent(0x1000, DEFAULT_DMA_MAX_PHYS)? };

        fill_invalid_pdes_4k(&mut pd4, false);
        fill_invalid_pdes_4k(&mut pd3, false);
        fill_invalid_pdes_4k(&mut kmd_pd1, false);
        fill_invalid_pdes_4k(&mut kmd_pd0, true);

        // Wire PD4[0] -> PD3
        if let Ok(pde4) = encode_pde_v3(pd3.phys_addr(), Aperture::SystemCoherent, false) {
            unsafe { ptr::write_volatile(pd4.as_mut_ptr().cast::<u64>(), pde4) };
        }
        // Wire KMD_PD1[511] -> KMD_PD0
        if let Ok(pde1) = encode_pde_v3(kmd_pd0.phys_addr(), Aperture::SystemCoherent, false) {
            unsafe {
                ptr::write_volatile(kmd_pd1.as_mut_ptr().cast::<u64>().add(KMD_PD1_INDEX), pde1);
            }
        }
        // Wire KMD_PD0[255] -> KMD_PT (SMALL 4K half)
        if let Ok([lo, hi]) = encode_dual_pde0_v3(
            None,
            Some((kmd_pt.phys_addr(), Aperture::SystemCoherent, false)),
        ) {
            unsafe {
                let p0 = kmd_pd0.as_mut_ptr().cast::<u64>().add(KMD_PD0_INDEX * 2);
                ptr::write_volatile(p0, lo);
                ptr::write_volatile(p0.add(1), hi);
            }
        }
        fence(Ordering::SeqCst);

        let va = &mut self.vaspaces[idx];
        va.in_use = true;
        va.root_pd2_pa = root_pd2_pa;
        va.root_ap = Aperture::SystemCoherent;
        va.gsp_vaspace_handle = 0;
        va.pd_bound = false;
        va.pd4_dma = Some(pd4);
        va.pd3_dma = Some(pd3);
        va.kmd_pd1_dma = Some(kmd_pd1);
        va.kmd_pd0_dma = Some(kmd_pd0);
        va.kmd_pt_dma = Some(kmd_pt);
        va.next_gr_va = KMD_GR_VA_BASE;
        Some(idx)
    }

    /// Patches `PD2[3]` inside WDDM's CPU-mapped root `PD2` page to point to our KMD subtree.
    #[inline(never)]
    pub unsafe fn patch_wddm_pd2(&mut self, pd2_pa: u64, pd2_cpu: *mut u8) {
        if pd2_pa == 0 || pd2_cpu.is_null() {
            return;
        }
        let Some(idx) = (unsafe { self.get_or_create_vaspace(pd2_pa) }) else {
            return;
        };
        if let Some(ref kmd_pd1) = self.vaspaces[idx].kmd_pd1_dma {
            if let Ok(pde) = encode_pde_v3(kmd_pd1.phys_addr(), Aperture::SystemCoherent, false) {
                unsafe {
                    ptr::write_volatile(pd2_cpu.cast::<u64>().add(KMD_PD2_INDEX), pde);
                }
                fence(Ordering::SeqCst);
            }
        }
    }

    /// Maps `num_pages` contiguous 4 KiB SysMem pages into `vaspace[va_idx]`'s KMD PT at `gpu_va`.
    #[inline(never)]
    fn map_kmd_pages(&mut self, va_idx: usize, gpu_va: u64, phys_base: u64, num_pages: usize) {
        let Some(ref mut pt) = self.vaspaces[va_idx].kmd_pt_dma else {
            return;
        };
        let start_idx = ((gpu_va >> 12) & 0x1ff) as usize;
        let pt_ptr = pt.as_mut_ptr().cast::<u64>();
        let mut i = 0usize;
        while i < num_pages && start_idx + i < 512 {
            let pa = phys_base + (i as u64) * K4;
            if let Ok(pte) = encode_pte_v3_with_kind(
                Pte {
                    address: pa,
                    aperture: Aperture::SystemCoherent,
                    protection: Protection::ReadWriteAtomic,
                    cached: true,
                    access_counters_disabled: true,
                },
                6, // NV_MMU_PTE_KIND_GENERIC_MEMORY
            ) {
                unsafe { ptr::write_volatile(pt_ptr.add(start_idx + i), pte) };
            }
            i += 1;
        }
        fence(Ordering::SeqCst);
    }

    /// Maps `size` bytes (4 KiB multiple) of contiguous SysMem at `phys_base` to explicit `va_start`
    /// inside `vaspaces[va_idx]`'s 254 MiB KMD GR context window (`PD0[128..254]`).
    #[inline(never)]
    unsafe fn map_gr_va_at(
        &mut self,
        va_idx: usize,
        va_start: u64,
        phys_base: u64,
        size: usize,
    ) -> Option<u64> {
        let aligned = (size + 0xfff) & !0xfff;
        if va_start < KMD_GR_VA_BASE || va_start.checked_add(aligned as u64)? > KMD_VA_BASE {
            return None;
        }
        let pages = aligned / 0x1000;
        let mut p = 0usize;
        while p < pages {
            let cur_va = va_start + (p as u64) * K4;
            let pd0_idx = ((cur_va >> 21) & 0xff) as usize;
            if pd0_idx < KMD_GR_PD0_START || pd0_idx >= KMD_GR_PD0_START + KMD_GR_PT_SLOTS {
                return None;
            }
            let slot = pd0_idx - KMD_GR_PD0_START;
            if self.vaspaces[va_idx].kmd_gr_pts[slot].is_none() {
                let pt = unsafe { DmaAllocation::alloc_coherent(0x1000, DEFAULT_DMA_MAX_PHYS)? };
                let pt_pa = pt.phys_addr();
                if let Some(ref mut pd0) = self.vaspaces[va_idx].kmd_pd0_dma {
                    if let Ok([lo, hi]) =
                        encode_dual_pde0_v3(None, Some((pt_pa, Aperture::SystemCoherent, false)))
                    {
                        unsafe {
                            let dst = pd0.as_mut_ptr().cast::<u64>().add(pd0_idx * 2);
                            ptr::write_volatile(dst, lo);
                            ptr::write_volatile(dst.add(1), hi);
                        }
                    }
                }
                self.vaspaces[va_idx].kmd_gr_pts[slot] = Some(pt);
            }
            let pt_idx = ((cur_va >> 12) & 0x1ff) as usize;
            if let Some(ref mut pt) = self.vaspaces[va_idx].kmd_gr_pts[slot] {
                if let Ok(pte) = encode_pte_v3_with_kind(
                    Pte {
                        address: phys_base + (p as u64) * K4,
                        aperture: Aperture::SystemCoherent,
                        protection: Protection::ReadWriteAtomic,
                        cached: true,
                        access_counters_disabled: true,
                    },
                    6,
                ) {
                    unsafe { ptr::write_volatile(pt.as_mut_ptr().cast::<u64>().add(pt_idx), pte) };
                }
            }
            p += 1;
        }
        fence(Ordering::SeqCst);
        Some(va_start)
    }

    #[inline(never)]
    unsafe fn alloc_and_map_gr_va(
        &mut self,
        va_idx: usize,
        phys_base: u64,
        size: usize,
    ) -> Option<u64> {
        let aligned = (size + 0xfff) & !0xfff;
        let va_start = (self.vaspaces[va_idx].next_gr_va + 0xffff) & !0xffff;
        if va_start.checked_add(aligned as u64)? > KMD_CH_GR_VA_BASE {
            return None;
        }
        let mapped = unsafe { self.map_gr_va_at(va_idx, va_start, phys_base, aligned)? };
        self.vaspaces[va_idx].next_gr_va = va_start + (aligned as u64);
        Some(mapped)
    }

    /// Queries `NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO` (`0x2080_0a32`) once
    /// and allocates GPU-wide global GR context buffers for `GB202` (`bClientRmAllocatedCtxBuffer`).
    #[inline(never)]
    unsafe fn ensure_gr_global_ctx(
        &mut self,
        gsp: &mut GspRuntimeSession,
        bar0: &mut MappedBar0,
    ) -> bool {
        if self.gr_global.queried {
            return self.gr_global.main_size > 0;
        }
        let client = gsp.static_info.internal_client;
        let subdev = gsp.static_info.internal_subdevice;
        zero_slice(&mut self.rpc_buf[..0x680]);
        let res = gsp.forward_rm_control_obj_live(
            bar0,
            client,
            subdev,
            CTRL_STATIC_KGR_GET_CTX_BUFS,
            &mut self.rpc_buf[..0x680],
        );
        let st = match res {
            Ok(s) => s.0,
            Err(e) => e.0,
        };
        if !matches!(res, Ok(NvStatus::OK)) {
            klog::record(b"GrBufErr", u64::from(st), u64::from(subdev), 0, 0);
            return false;
        }
        let rd_sz = |buf: &[u8], idx: usize| -> usize {
            let off = idx * 8;
            u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as usize
        };
        let main_raw = rd_sz(&self.rpc_buf, 0x00);
        let patch_raw = rd_sz(&self.rpc_buf, 0x10);
        let global_indices: [usize; GR_GLOBAL_COUNT] = [0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x18];
        let mut gsz = [0usize; GR_GLOBAL_COUNT];
        let mut i = 0usize;
        while i < GR_GLOBAL_COUNT {
            let s = rd_sz(&self.rpc_buf, global_indices[i]);
            gsz[i] = if s > 0 { (s + 0xfff) & !0xfff } else { 0 };
            i += 1;
        }
        // Only allocate GFXP_CTRL_BLK ([5]) if GFXP_POOL ([4]) is also non-zero.
        if gsz[4] == 0 {
            gsz[5] = 0;
        }
        self.gr_global.main_size = if main_raw > 0 {
            ((main_raw + 0xfff) & !0xfff) + GB202_SUBCTX_HEADER_BYTES
        } else {
            0
        };
        self.gr_global.patch_size = if patch_raw > 0 {
            (patch_raw + 0xfff) & !0xfff
        } else {
            0
        };
        self.gr_global.sizes = gsz;
        klog::record(
            b"GrBuf0",
            self.gr_global.main_size as u64,
            self.gr_global.patch_size as u64,
            gsz[0] as u64,
            gsz[1] as u64,
        );
        klog::record(
            b"GrBuf1",
            gsz[2] as u64,
            gsz[3] as u64,
            gsz[4] as u64,
            gsz[6] as u64,
        );

        let mut g = 0usize;
        while g < GR_GLOBAL_COUNT {
            if gsz[g] > 0 {
                let dma = unsafe { DmaAllocation::alloc_coherent(gsz[g], DEFAULT_DMA_MAX_PHYS) };
                if dma.is_none() {
                    klog::record(b"GrOom", g as u64, gsz[g] as u64, 0, 0);
                }
                self.gr_global.bufs[g] = dma;
            }
            g += 1;
        }
        self.gr_global.queried = true;
        self.gr_global.main_size > 0
    }

    /// Allocates per-channel `MAIN` & `PATCH` GR context buffers, maps all GR context buffers into
    /// `va_idx`, and promotes the channel via `NV2080_CTRL_CMD_GPU_PROMOTE_CTX` (`0x2080_012b`).
    #[inline(never)]
    unsafe fn promote_gr_channel_ctx(
        &mut self,
        gsp: &mut GspRuntimeSession,
        bar0: &mut MappedBar0,
        va_idx: usize,
        ch_idx: usize,
        chan_h: u32,
        instance_dma: &DmaAllocation,
    ) -> (Option<DmaAllocation>, Option<DmaAllocation>, u64, u64) {
        if !unsafe { self.ensure_gr_global_ctx(gsp, bar0) } {
            return (None, None, 0, 0);
        }
        let Some(main_dma) = (unsafe {
            DmaAllocation::alloc_coherent(self.gr_global.main_size, DEFAULT_DMA_MAX_PHYS)
        }) else {
            klog::record(b"GrOom", 0xfe, self.gr_global.main_size as u64, 0, 0);
            return (None, None, 0, 0);
        };
        let patch_dma = if self.gr_global.patch_size > 0 {
            unsafe {
                DmaAllocation::alloc_coherent(self.gr_global.patch_size, DEFAULT_DMA_MAX_PHYS)
            }
        } else {
            None
        };

        // Ensure GPU-global GR buffers are mapped into `va_idx` (once per VASpace).
        let mut g = 0usize;
        while g < GR_GLOBAL_COUNT {
            if self.vaspaces[va_idx].global_gr_vas[g] == 0 {
                if let Some((pa, sz)) = self.gr_global.bufs[g]
                    .as_ref()
                    .map(|d| (d.phys_addr(), d.size()))
                {
                    if let Some(va) = unsafe { self.alloc_and_map_gr_va(va_idx, pa, sz) } {
                        self.vaspaces[va_idx].global_gr_vas[g] = va;
                    }
                }
            }
            g += 1;
        }
        // Map per-channel MAIN + PATCH into fixed non-leaking 4 MiB slot for `ch_idx`.
        let ch_gr_base = KMD_CH_GR_VA_BASE + (ch_idx as u64) * KMD_CH_GR_STRIDE;
        let Some(main_va) = (unsafe {
            self.map_gr_va_at(va_idx, ch_gr_base, main_dma.phys_addr(), main_dma.size())
        }) else {
            return (Some(main_dma), patch_dma, 0, 0);
        };
        let patch_off = ((main_dma.size() as u64) + 0xffff) & !0xffff;
        let patch_va = match patch_dma.as_ref() {
            Some(d) => unsafe {
                self.map_gr_va_at(va_idx, ch_gr_base + patch_off, d.phys_addr(), d.size())
            },
            None => None,
        };

        // Synchronous GB202 TLB + L2 flush so GSP/FECS sees the newly mapped GR context buffer PTEs.
        flush_tlb_gb202(bar0);

        // Build NV2080_CTRL_GPU_PROMOTE_CTX_PARAMS (0x230 B).
        let client = gsp.static_info.internal_client;
        let subdev = gsp.static_info.internal_subdevice;
        zero_slice(&mut self.rpc_buf[..0x230]);
        self.rpc_buf[0x00..0x04].copy_from_slice(&ENGINE_GR0.to_le_bytes());
        self.rpc_buf[0x0c..0x10].copy_from_slice(&client.to_le_bytes());
        self.rpc_buf[0x10..0x14].copy_from_slice(&chan_h.to_le_bytes());

        let mut count = 0usize;
        let push_entry = |buf: &mut [u8],
                          idx: &mut usize,
                          pa: u64,
                          va: u64,
                          sz: u64,
                          buf_id: u16,
                          init: bool| {
            if *idx >= 16 || va == 0 || (init && (pa == 0 || sz == 0)) {
                return;
            }
            let base = 0x30 + (*idx) * 0x20;
            // Per R620 kgrctxPreparePromoteCtxBuffer_IMPL: only pass PA/size/physAttr when bInitialize == 1.
            if init {
                buf[base..base + 8].copy_from_slice(&pa.to_le_bytes());
                buf[base + 16..base + 24].copy_from_slice(&sz.to_le_bytes());
                // physAttr = APERTURE_COH_SYS (1) | (GPU_CACHEABLE_NO (1) << 2) = 0x5
                buf[base + 24..base + 28].copy_from_slice(&0x5u32.to_le_bytes());
            }
            buf[base + 8..base + 16].copy_from_slice(&va.to_le_bytes());
            buf[base + 28..base + 30].copy_from_slice(&buf_id.to_le_bytes());
            buf[base + 30] = u8::from(init);
            buf[base + 31] = 0; // bNonmapped = 0
            *idx += 1;
        };

        // Per-channel MAIN (id=0) & PATCH (id=2)
        push_entry(
            &mut self.rpc_buf,
            &mut count,
            main_dma.phys_addr(),
            main_va,
            main_dma.size() as u64,
            0,
            true,
        );
        if let (Some(pd), Some(pva)) = (&patch_dma, patch_va) {
            push_entry(
                &mut self.rpc_buf,
                &mut count,
                pd.phys_addr(),
                pva,
                pd.size() as u64,
                2,
                true,
            );
        }
        // Global buffers: BUNDLE_CB(3), PAGEPOOL(4), ATTR_CB(5), RTV_CB(6),
        //                 GFXP_POOL(7), GFXP_CTRL_BLK(8), UNRESTRICTED_PRIV_ACCESS_MAP(11)
        // Note: PRIVILEGE_KERNEL channels on PF require bufferId = 11 (UNRESTRICTED_PRIV_ACCESS_MAP), NOT 10!
        const GLOBAL_IDS: [u16; GR_GLOBAL_COUNT] = [3, 4, 5, 6, 7, 8, 11];
        const GLOBAL_INIT_ONCE: [bool; GR_GLOBAL_COUNT] =
            [false, false, false, false, false, true, true];
        let first_init = !self.gr_global.initialized;
        let mut gi = 0usize;
        while gi < GR_GLOBAL_COUNT {
            if let Some(ref gd) = self.gr_global.bufs[gi] {
                let gva = self.vaspaces[va_idx].global_gr_vas[gi];
                push_entry(
                    &mut self.rpc_buf,
                    &mut count,
                    gd.phys_addr(),
                    gva,
                    gd.size() as u64,
                    GLOBAL_IDS[gi],
                    first_init && GLOBAL_INIT_ONCE[gi],
                );
            }
            gi += 1;
        }

        self.rpc_buf[0x28..0x2c].copy_from_slice(&(count as u32).to_le_bytes());
        let res = gsp.forward_rm_control_obj_live(
            bar0,
            client,
            subdev,
            CTRL_GPU_PROMOTE_CTX,
            &mut self.rpc_buf[..0x230],
        );
        let st = match res {
            Ok(s) => s.0,
            Err(e) => e.0,
        };
        if matches!(res, Ok(NvStatus::OK)) {
            self.gr_global.initialized = true;
        }
        let inst_p = instance_dma.as_ptr().cast::<u32>();
        let wfi_lo = unsafe { ptr::read_volatile(inst_p.add(0x210 / 4)) };
        let wfi_hi = unsafe { ptr::read_volatile(inst_p.add(0x214 / 4)) };
        klog::record(
            b"GrProm",
            u64::from(st),
            count as u64,
            u64::from(wfi_lo),
            u64::from(wfi_hi),
        );
        (Some(main_dma), patch_dma, main_va, patch_va.unwrap_or(0))
    }

    /// Promotes a sibling `GR0` TSG channel (`k = 1..7`) reusing the TSG's shared `MAIN`/`PATCH`/global
    /// VAs with `bInitialize = 0` (programming `NV_RAMIN_ENGINE_WFI_PTR` without re-initializing).
    #[inline(never)]
    unsafe fn promote_gr_sibling_ctx(
        &mut self,
        gsp: &mut GspRuntimeSession,
        bar0: &mut MappedBar0,
        va_idx: usize,
        chan_h: u32,
        main_va: u64,
        patch_va: u64,
        instance_dma: &DmaAllocation,
    ) {
        let inst_p = instance_dma.as_ptr().cast::<u32>();
        let wfi_lo = unsafe { ptr::read_volatile(inst_p.add(0x210 / 4)) };
        let wfi_hi = unsafe { ptr::read_volatile(inst_p.add(0x214 / 4)) };
        if wfi_lo != 0 || wfi_hi != 0 || main_va == 0 {
            return;
        }
        let client = gsp.static_info.internal_client;
        let subdev = gsp.static_info.internal_subdevice;
        zero_slice(&mut self.rpc_buf[..0x230]);
        self.rpc_buf[0x00..0x04].copy_from_slice(&ENGINE_GR0.to_le_bytes());
        self.rpc_buf[0x0c..0x10].copy_from_slice(&client.to_le_bytes());
        self.rpc_buf[0x10..0x14].copy_from_slice(&chan_h.to_le_bytes());

        let mut count = 0usize;
        let push_va = |buf: &mut [u8], idx: &mut usize, va: u64, buf_id: u16| {
            if *idx >= 16 || va == 0 {
                return;
            }
            let base = 0x30 + (*idx) * 0x20;
            buf[base + 8..base + 16].copy_from_slice(&va.to_le_bytes());
            buf[base + 28..base + 30].copy_from_slice(&buf_id.to_le_bytes());
            // bInitialize = 0, bNonmapped = 0, PA/size/physAttr = 0
            *idx += 1;
        };
        push_va(&mut self.rpc_buf, &mut count, main_va, 0);
        if patch_va != 0 {
            push_va(&mut self.rpc_buf, &mut count, patch_va, 2);
        }
        const GLOBAL_IDS: [u16; GR_GLOBAL_COUNT] = [3, 4, 5, 6, 7, 8, 11];
        let mut gi = 0usize;
        while gi < GR_GLOBAL_COUNT {
            if self.gr_global.bufs[gi].is_some() {
                push_va(
                    &mut self.rpc_buf,
                    &mut count,
                    self.vaspaces[va_idx].global_gr_vas[gi],
                    GLOBAL_IDS[gi],
                );
            }
            gi += 1;
        }
        self.rpc_buf[0x28..0x2c].copy_from_slice(&(count as u32).to_le_bytes());
        let _ = gsp.forward_rm_control_obj_live(
            bar0,
            client,
            subdev,
            CTRL_GPU_PROMOTE_CTX,
            &mut self.rpc_buf[..0x230],
        );
    }

    /// Allocates 7 sibling `GR0` channels inside `tsg_h` before `CTRL_TSG_GPFIFO_SCHEDULE`.
    #[inline(never)]
    unsafe fn alloc_gr0_siblings(
        &mut self,
        gsp: &mut GspRuntimeSession,
        bar0: &mut MappedBar0,
        va_idx: usize,
        ch_idx: usize,
        tsg_h: u32,
        main_va: u64,
        patch_va: u64,
    ) -> u8 {
        let client = gsp.static_info.internal_client;
        let mut created = 0u8;
        let mut s = 0usize;
        while s < GR0_SIBLING_COUNT {
            let (Some(inst), Some(userd), Some(mthd), Some(gp), Some(fpb), Some(sem)) = (
                unsafe { DmaAllocation::alloc_coherent(0x1000, DEFAULT_DMA_MAX_PHYS) },
                unsafe { DmaAllocation::alloc_coherent(0x1000, DEFAULT_DMA_MAX_PHYS) },
                unsafe { DmaAllocation::alloc_coherent(0x1_0000, DEFAULT_DMA_MAX_PHYS) },
                unsafe {
                    DmaAllocation::alloc_coherent(SIB_GPFIFO_RING_BYTES, DEFAULT_DMA_MAX_PHYS)
                },
                unsafe { DmaAllocation::alloc_coherent(0x1000, DEFAULT_DMA_MAX_PHYS) },
                unsafe { DmaAllocation::alloc_coherent(0x1000, DEFAULT_DMA_MAX_PHYS) },
            ) else {
                break;
            };
            let base_va = KMD_SIB_VA_BASE
                + (ch_idx as u64) * KMD_SIB_CH_STRIDE
                + (s as u64) * KMD_SIB_SLOT_STRIDE;
            let gp_va = base_va;
            let fpb_va = base_va + 0x1_0000;
            let sem_va = base_va + 0x1_1000;
            if unsafe { self.map_gr_va_at(va_idx, gp_va, gp.phys_addr(), SIB_GPFIFO_RING_BYTES) }
                .is_none()
                || unsafe { self.map_gr_va_at(va_idx, fpb_va, fpb.phys_addr(), 0x1000) }.is_none()
                || unsafe { self.map_gr_va_at(va_idx, sem_va, sem.phys_addr(), 0x1000) }.is_none()
            {
                break;
            }
            let chan_h = self.alloc_rm_handle();
            zero_slice(&mut self.rpc_buf[..0x178]);
            self.rpc_buf[0x08..0x10].copy_from_slice(&gp_va.to_le_bytes());
            self.rpc_buf[0x10..0x14].copy_from_slice(&SIB_GPFIFO_ENTRIES.to_le_bytes());
            self.rpc_buf[0x88..0x8c].copy_from_slice(&ENGINE_GR0.to_le_bytes());
            write_mem_desc(&mut self.rpc_buf, 0x98, inst.phys_addr(), 0x1000);
            write_mem_desc(&mut self.rpc_buf, 0xb0, userd.phys_addr(), 0x200);
            write_mem_desc(&mut self.rpc_buf, 0xc8, inst.phys_addr(), 0x200);
            write_mem_desc(&mut self.rpc_buf, 0xe0, mthd.phys_addr(), 0x1_0000);
            self.rpc_buf[0xfc..0x100].copy_from_slice(&0x16u32.to_le_bytes());
            let r_ch = gsp.forward_rm_alloc_live(
                bar0,
                client,
                tsg_h,
                chan_h,
                CLASS_BLACKWELL_CHANNEL_GPFIFO_B,
                &mut self.rpc_buf[..0x178],
            );
            if !matches!(r_ch, Ok(NvStatus::OK)) {
                break;
            }
            let mut cmp_h = 0u32;
            let mut g3d_h = 0u32;
            let mut g2d_h = 0u32;
            let h_cmp = self.alloc_rm_handle();
            zero_slice(&mut self.rpc_buf[..0x10]);
            self.rpc_buf[0x00..0x04].copy_from_slice(&2u32.to_le_bytes());
            self.rpc_buf[0x08..0x0c].copy_from_slice(&16u32.to_le_bytes());
            if matches!(
                gsp.forward_rm_alloc_live(
                    bar0,
                    client,
                    chan_h,
                    h_cmp,
                    CLASS_BLACKWELL_COMPUTE_B,
                    &mut self.rpc_buf[..0x10]
                ),
                Ok(NvStatus::OK)
            ) {
                cmp_h = h_cmp;
            }
            let h_3d = self.alloc_rm_handle();
            zero_slice(&mut self.rpc_buf[..0x10]);
            self.rpc_buf[0x00..0x04].copy_from_slice(&2u32.to_le_bytes());
            self.rpc_buf[0x08..0x0c].copy_from_slice(&16u32.to_le_bytes());
            if matches!(
                gsp.forward_rm_alloc_live(
                    bar0,
                    client,
                    chan_h,
                    h_3d,
                    CLASS_BLACKWELL_B,
                    &mut self.rpc_buf[..0x10]
                ),
                Ok(NvStatus::OK)
            ) {
                g3d_h = h_3d;
            }
            let h_2d = self.alloc_rm_handle();
            if matches!(
                gsp.forward_rm_alloc_live(bar0, client, chan_h, h_2d, CLASS_FERMI_TWOD_A, &mut []),
                Ok(NvStatus::OK)
            ) {
                g2d_h = h_2d;
            }
            unsafe {
                self.promote_gr_sibling_ctx(gsp, bar0, va_idx, chan_h, main_va, patch_va, &inst);
            }
            let sib = &mut self.channels[ch_idx].siblings[s];
            sib.ready = false;
            sib.chan_handle = chan_h;
            sib.compute_handle = cmp_h;
            sib.gr3d_handle = g3d_h;
            sib.twod_handle = g2d_h;
            sib.work_submit_token = 0;
            sib.gp_put = 0;
            sib.gpfifo_va = gp_va;
            sib.fence_pb_va = fpb_va;
            sib.sem_va = sem_va;
            sib.submitted_fence.store(0, Ordering::Release);
            sib.sem_cpu_va.store(0, Ordering::Release);
            sib.instance_dma = Some(inst);
            sib.userd_dma = Some(userd);
            sib.mthdbuf_dma = Some(mthd);
            sib.gpfifo_dma = Some(gp);
            sib.fence_pb_dma = Some(fpb);
            sib.sem_dma = Some(sem);
            created += 1;
            s += 1;
        }
        flush_tlb_gb202(bar0);
        created
    }

    /// Schedules sibling `GR0` channels (`0..num_siblings`), binds subchannels 0/1/3, and verifies WFI.
    #[inline(never)]
    unsafe fn schedule_and_init_gr0_siblings(
        &mut self,
        gsp: &mut GspRuntimeSession,
        bar0: &mut MappedBar0,
        ch_idx: usize,
        num_siblings: u8,
    ) {
        let client = gsp.static_info.internal_client;
        let mut ok_cnt = 0u32;
        let mut s = 0usize;
        while s < num_siblings as usize {
            let chan_h = self.channels[ch_idx].siblings[s].chan_handle;
            if chan_h == 0 {
                s += 1;
                continue;
            }
            self.rpc_buf[0] = 1;
            self.rpc_buf[1] = 0;
            self.rpc_buf[2] = 0;
            let _ = gsp.forward_rm_control_obj_live(
                bar0,
                client,
                chan_h,
                CTRL_CHAN_GPFIFO_SCHEDULE,
                &mut self.rpc_buf[..3],
            );
            zero_slice(&mut self.rpc_buf[..4]);
            let r_tok = gsp.forward_rm_control_obj_live(
                bar0,
                client,
                chan_h,
                CTRL_CHAN_GET_WORK_SUBMIT_TOKEN,
                &mut self.rpc_buf[..4],
            );
            let tok = u32::from_le_bytes(self.rpc_buf[0..4].try_into().unwrap());
            let sib = &mut self.channels[ch_idx].siblings[s];
            sib.work_submit_token = tok;
            sib.ready = tok != 0
                && (matches!(r_tok, Ok(NvStatus::OK)) || matches!(r_tok, Ok(NvStatus(0x40))));
            if sib.ready {
                let mut init_gp = 0u64;
                if let Some(ref mut fpb) = sib.fence_pb_dma {
                    const INIT_OFF: usize = 0xF80;
                    let p = unsafe { fpb.as_mut_ptr().add(INIT_OFF).cast::<u32>() };
                    let mut nw = 0usize;
                    let mut push_set_obj = |subch: u32, class_id: u32| {
                        let hdr = 0x2001_0000u32 | ((subch & 7) << 13);
                        unsafe {
                            ptr::write_volatile(p.add(nw), hdr);
                            ptr::write_volatile(p.add(nw + 1), class_id);
                        }
                        nw += 2;
                    };
                    if sib.gr3d_handle != 0 {
                        push_set_obj(0, CLASS_BLACKWELL_B);
                    }
                    if sib.compute_handle != 0 {
                        push_set_obj(1, CLASS_BLACKWELL_COMPUTE_B);
                    }
                    if sib.twod_handle != 0 {
                        push_set_obj(3, CLASS_FERMI_TWOD_A);
                    }
                    if nw > 0 {
                        fence(Ordering::SeqCst);
                        let init_va = sib.fence_pb_va + (INIT_OFF as u64);
                        if let Ok(gp) = GpEntry::encode(
                            HostFormat::Hopper { segment_base: 0 },
                            init_va,
                            (nw * 4) as u32,
                            false,
                        ) {
                            init_gp = gp.0;
                        }
                    }
                }
                unsafe { self.ring_sibling(bar0, ch_idx, s, init_gp, 0x55aa) };
                // Spin up to 50 ms for init SET_OBJECT + WFI self-test.
                if let Some(ref mut sem) = self.channels[ch_idx].siblings[s].sem_dma {
                    let p = sem.as_mut_ptr().cast::<u64>();
                    let dl = now_us().saturating_add(50_000);
                    while unsafe { ptr::read_volatile(p) } < 0x55aa && now_us() < dl {
                        core::hint::spin_loop();
                    }
                    if unsafe { ptr::read_volatile(p) } >= 0x55aa {
                        ok_cnt += 1;
                    }
                    unsafe { ptr::write_volatile(p, 0) };
                    fence(Ordering::SeqCst);
                    self.channels[ch_idx].siblings[s]
                        .sem_cpu_va
                        .store(p as u64, Ordering::Release);
                }
            }
            s += 1;
        }
        klog::record(
            b"HwSibs",
            u64::from(ch_idx as u32),
            u64::from(num_siblings),
            u64::from(ok_cnt),
            0,
        );
    }

    /// Enqueues a slice of GPFIFO entries + WFI `SEM_RELEASE(fence_id)` on `siblings[s]` and rings doorbell.
    #[inline(never)]
    unsafe fn ring_sibling_slice(
        &mut self,
        bar0: &mut MappedBar0,
        ch_idx: usize,
        s: usize,
        entries: &[u64],
        fence_id: u32,
    ) {
        let sib = &mut self.channels[ch_idx].siblings[s];
        let (Some(ref mut gpfifo), Some(ref mut fence_pb), Some(ref mut userd)) = (
            sib.gpfifo_dma.as_mut(),
            sib.fence_pb_dma.as_mut(),
            sib.userd_dma.as_mut(),
        ) else {
            return;
        };
        let gp_ptr = gpfifo.as_mut_ptr().cast::<u64>();
        let mut put = sib.gp_put;
        for &entry in entries {
            if entry != 0 {
                unsafe { ptr::write_volatile(gp_ptr.add((put & SIB_GPFIFO_MASK) as usize), entry) };
                put = (put + 1) & SIB_GPFIFO_MASK;
            }
        }
        let slot_off = ((fence_id % 62) as usize) * 64;
        let pb_ptr = unsafe { fence_pb.as_mut_ptr().add(slot_off).cast::<u32>() };
        unsafe {
            ptr::write_volatile(pb_ptr.add(0), 0x2005_0017);
            ptr::write_volatile(pb_ptr.add(1), sib.sem_va as u32);
            ptr::write_volatile(pb_ptr.add(2), (sib.sem_va >> 32) as u32);
            ptr::write_volatile(pb_ptr.add(3), fence_id);
            ptr::write_volatile(pb_ptr.add(4), 0);
            ptr::write_volatile(pb_ptr.add(5), 0x0110_0001);
            ptr::write_volatile(pb_ptr.add(6), 0x2001_0008);
            ptr::write_volatile(pb_ptr.add(7), 0);
        }
        let pb_va = sib.fence_pb_va + (slot_off as u64);
        if let Ok(gp_fence) =
            GpEntry::encode(HostFormat::Hopper { segment_base: 0 }, pb_va, 32, false)
        {
            unsafe {
                ptr::write_volatile(gp_ptr.add((put & SIB_GPFIFO_MASK) as usize), gp_fence.0)
            };
            put = (put + 1) & SIB_GPFIFO_MASK;
        }
        sib.gp_put = put;
        fence(Ordering::SeqCst);
        unsafe {
            ptr::write_volatile(
                userd.as_mut_ptr().add(USERD_GP_PUT as usize).cast::<u32>(),
                put,
            );
        }
        fence(Ordering::SeqCst);
        bar0.write32(NV_VIRTUAL_FUNCTION_DOORBELL_BAR0, sib.work_submit_token);
    }

    #[inline(never)]
    unsafe fn ring_sibling(
        &mut self,
        bar0: &mut MappedBar0,
        ch_idx: usize,
        s: usize,
        entry: u64,
        fence_id: u32,
    ) {
        let arr = [entry];
        let slice = if entry != 0 { &arr[..] } else { &[][..] };
        unsafe { self.ring_sibling_slice(bar0, ch_idx, s, slice, fence_id) };
    }

    /// Ensures the `HwVaSpace` has a live GSP-RM `FERMI_VASPACE_A` bound to `PD4 -> PD3 -> root_pd2_pa`.
    #[inline(never)]
    pub unsafe fn bind_vaspace_live(
        &mut self,
        gsp: &mut GspRuntimeSession,
        bar0: &mut MappedBar0,
        root_pd2_pa: u64,
        root_ap: Aperture,
    ) -> Option<usize> {
        if !gsp.ready {
            return None;
        }
        // Reclaim any unreferenced HwVaSpace slots (e.g. transient DWM contexts) so the table never exhausts.
        let client_r = gsp.static_info.internal_client;
        let device_r = gsp.static_info.internal_device;
        for v in 0..MAX_HW_VASPACES {
            if !self.vaspaces[v].in_use || self.vaspaces[v].root_pd2_pa == root_pd2_pa {
                continue;
            }
            let mut has_ch = false;
            for c in 0..MAX_HW_CHANNELS {
                if self.channels[c].in_use && self.channels[c].vaspace_idx == v {
                    has_ch = true;
                    break;
                }
            }
            if !has_ch {
                if self.vaspaces[v].gsp_vaspace_handle != 0 {
                    let _ = gsp.forward_rm_free_live(
                        bar0,
                        client_r,
                        device_r,
                        self.vaspaces[v].gsp_vaspace_handle,
                    );
                    self.vaspaces[v].gsp_vaspace_handle = 0;
                }
                self.vaspaces[v].pd4_dma.take();
                self.vaspaces[v].pd3_dma.take();
                self.vaspaces[v].kmd_pd1_dma.take();
                self.vaspaces[v].kmd_pd0_dma.take();
                self.vaspaces[v].kmd_pt_dma.take();
                for pt in &mut self.vaspaces[v].kmd_gr_pts {
                    pt.take();
                }
                self.vaspaces[v].global_gr_vas = [0; GR_GLOBAL_COUNT];
                self.vaspaces[v].next_gr_va = KMD_GR_VA_BASE;
                self.vaspaces[v].root_pd2_pa = 0;
                self.vaspaces[v].in_use = false;
            }
        }
        let idx = unsafe { self.get_or_create_vaspace(root_pd2_pa)? };
        // Always refresh PD3[0] -> WDDM's root PD2
        if let Some(ref mut pd3) = self.vaspaces[idx].pd3_dma {
            if let Ok(pde3) = encode_pde_v3(root_pd2_pa, root_ap, false) {
                unsafe { ptr::write_volatile(pd3.as_mut_ptr().cast::<u64>(), pde3) };
                fence(Ordering::SeqCst);
            }
        }
        self.vaspaces[idx].root_ap = root_ap;

        let client = gsp.static_info.internal_client;
        let device = gsp.static_info.internal_device;

        // 1. Allocate externally owned FERMI_VASPACE_A (0x90f1) if not yet allocated.
        if self.vaspaces[idx].gsp_vaspace_handle == 0 {
            let va_h = self.alloc_rm_handle();
            zero_slice(&mut self.rpc_buf[..0x38]);
            // +0x00 index = 0 (GPU_NEW), +0x04 flags = 0x08 (IS_EXTERNALLY_OWNED)
            self.rpc_buf[0x04..0x08].copy_from_slice(&0x08u32.to_le_bytes());
            // +0x20 bigPageSize = 0x10000 (64 KiB)
            self.rpc_buf[0x20..0x24].copy_from_slice(&0x1_0000u32.to_le_bytes());
            let res = gsp.forward_rm_alloc_live(
                bar0,
                client,
                device,
                va_h,
                CLASS_FERMI_VASPACE_A,
                &mut self.rpc_buf[..0x38],
            );
            let st_raw = match res {
                Ok(s) => s.0,
                Err(e) => e.0,
            };
            klog::record(
                b"HwVaAl",
                u64::from(va_h),
                u64::from(st_raw),
                root_pd2_pa,
                0,
            );
            if matches!(res, Ok(NvStatus::OK)) {
                self.vaspaces[idx].gsp_vaspace_handle = va_h;
            } else {
                return None;
            }
        }

        // 2. Bind PD4 PA via NV0080_CTRL_CMD_DMA_SET_PAGE_DIRECTORY (0x0080_1813).
        if !self.vaspaces[idx].pd_bound {
            let pd4_pa = self.vaspaces[idx].pd4_dma.as_ref()?.phys_addr();
            let va_h = self.vaspaces[idx].gsp_vaspace_handle;
            zero_slice(&mut self.rpc_buf[..0x20]);
            // +0x00 physAddress = pd4_pa
            self.rpc_buf[0x00..0x08].copy_from_slice(&pd4_pa.to_le_bytes());
            // +0x08 numEntries = 2 (Ver3 PD4)
            self.rpc_buf[0x08..0x0c].copy_from_slice(&2u32.to_le_bytes());
            // +0x0c flags = SYSMEM_COH(1) | ALL_CHANNELS(8) | IGNORE_CHANNEL_BUSY(0x10)
            self.rpc_buf[0x0c..0x10].copy_from_slice(&0x19u32.to_le_bytes());
            // +0x10 hVASpace = va_h
            self.rpc_buf[0x10..0x14].copy_from_slice(&va_h.to_le_bytes());
            let res = gsp.forward_rm_control_obj_live(
                bar0,
                client,
                device,
                CTRL_DMA_SET_PAGE_DIRECTORY,
                &mut self.rpc_buf[..0x20],
            );
            let st_raw = match res {
                Ok(s) => s.0,
                Err(e) => e.0,
            };
            klog::record(b"HwVaPd", u64::from(va_h), u64::from(st_raw), pd4_pa, 0);
            if matches!(res, Ok(NvStatus::OK)) {
                self.vaspaces[idx].pd_bound = true;
            }
        }
        Some(idx)
    }

    /// Ensures WDDM context `context_handle` (`node_ordinal`) has a live scheduled Blackwell hardware channel.
    #[inline(never)]
    pub unsafe fn ensure_channel_live(
        &mut self,
        gsp: &mut GspRuntimeSession,
        bar0: &mut MappedBar0,
        context_handle: u32,
        node_ordinal: u32,
        va_idx: usize,
    ) -> Option<usize> {
        if !gsp.ready || context_handle == 0 || va_idx >= MAX_HW_VASPACES {
            return None;
        }
        for i in 0..MAX_HW_CHANNELS {
            if self.channels[i].in_use && self.channels[i].context_handle == context_handle {
                return if self.channels[i].ready {
                    Some(i)
                } else {
                    None
                };
            }
        }
        let mut slot = None;
        for i in 0..MAX_HW_CHANNELS {
            if !self.channels[i].in_use {
                slot = Some(i);
                break;
            }
        }
        let ch_idx = slot?;
        let va_h = self.vaspaces[va_idx].gsp_vaspace_handle;
        if va_h == 0 {
            return None;
        }

        let instance_dma = unsafe { DmaAllocation::alloc_coherent(0x1000, DEFAULT_DMA_MAX_PHYS)? };
        let userd_dma = unsafe { DmaAllocation::alloc_coherent(0x1000, DEFAULT_DMA_MAX_PHYS)? };
        let mthdbuf_dma = unsafe { DmaAllocation::alloc_coherent(0x1_0000, DEFAULT_DMA_MAX_PHYS)? };
        let err_notif_dma = unsafe { DmaAllocation::alloc_coherent(0x1000, DEFAULT_DMA_MAX_PHYS)? };
        let gpfifo_dma =
            unsafe { DmaAllocation::alloc_coherent(GPFIFO_RING_BYTES, DEFAULT_DMA_MAX_PHYS)? };
        let fence_pb_dma = unsafe { DmaAllocation::alloc_coherent(0x1000, DEFAULT_DMA_MAX_PHYS)? };
        let sem_dma = unsafe { DmaAllocation::alloc_coherent(0x1000, DEFAULT_DMA_MAX_PHYS)? };

        let ch_va_base = KMD_VA_BASE + (ch_idx as u64) * 0x2_0000;
        let gpfifo_va = ch_va_base;
        let fence_pb_va = ch_va_base + 0x1_0000;
        let sem_va = ch_va_base + 0x1_1000;

        self.map_kmd_pages(va_idx, gpfifo_va, gpfifo_dma.phys_addr(), 16);
        self.map_kmd_pages(va_idx, fence_pb_va, fence_pb_dma.phys_addr(), 1);
        self.map_kmd_pages(va_idx, sem_va, sem_dma.phys_addr(), 1);
        let rpd2 = self.vaspaces[va_idx].root_pd2_pa;
        if rpd2 != 0 {
            if let Some(ref kmd_pd1) = self.vaspaces[va_idx].kmd_pd1_dma {
                if let Ok(pde) = encode_pde_v3(kmd_pd1.phys_addr(), Aperture::SystemCoherent, false)
                {
                    let rp = unsafe {
                        crate::nt::MmMapIoSpaceEx(rpd2, 0x1000, crate::nt::PAGE_READWRITE)
                    };
                    if !rp.is_null() {
                        unsafe { ptr::write_volatile(rp.cast::<u64>().add(KMD_PD2_INDEX), pde) };
                        unsafe { crate::nt::MmUnmapIoSpace(rp, 0x1000) };
                        fence(Ordering::SeqCst);
                    }
                }
            }
        }

        let client = gsp.static_info.internal_client;
        let device = gsp.static_info.internal_device;
        let engine_type = if node_ordinal == 1 || node_ordinal == 2 {
            ENGINE_COPY0
        } else {
            ENGINE_GR0
        };

        // 1. Allocate TSG (KEPLER_CHANNEL_GROUP_A 0xa06c, 0x20 B).
        let tsg_h = self.alloc_rm_handle();
        zero_slice(&mut self.rpc_buf[..0x20]);
        self.rpc_buf[0x08..0x0c].copy_from_slice(&va_h.to_le_bytes());
        self.rpc_buf[0x0c..0x10].copy_from_slice(&engine_type.to_le_bytes());
        let res_tsg = gsp.forward_rm_alloc_live(
            bar0,
            client,
            device,
            tsg_h,
            CLASS_KEPLER_CHANNEL_GROUP_A,
            &mut self.rpc_buf[..0x20],
        );
        let st_tsg = match res_tsg {
            Ok(s) => s.0,
            Err(e) => e.0,
        };
        klog::record(
            b"HwTsg",
            u64::from(context_handle),
            u64::from(engine_type),
            u64::from(tsg_h),
            u64::from(st_tsg),
        );
        if !matches!(res_tsg, Ok(NvStatus::OK)) {
            return None;
        }

        // 2. Allocate Channel (BLACKWELL_CHANNEL_GPFIFO_B 0xca6f, 0x178 B) under TSG.
        let chan_h = self.alloc_rm_handle();
        zero_slice(&mut self.rpc_buf[..0x178]);
        self.rpc_buf[0x08..0x10].copy_from_slice(&gpfifo_va.to_le_bytes());
        self.rpc_buf[0x10..0x14].copy_from_slice(&GPFIFO_ENTRIES.to_le_bytes());
        self.rpc_buf[0x88..0x8c].copy_from_slice(&engine_type.to_le_bytes());
        // Physical memory descriptors for GSP-RM client mode
        write_mem_desc(&mut self.rpc_buf, 0x98, instance_dma.phys_addr(), 0x1000);
        write_mem_desc(&mut self.rpc_buf, 0xb0, userd_dma.phys_addr(), 0x200);
        write_mem_desc(&mut self.rpc_buf, 0xc8, instance_dma.phys_addr(), 0x200);
        write_mem_desc(&mut self.rpc_buf, 0xe0, mthdbuf_dma.phys_addr(), 0x1_0000);
        // internalFlags = PRIVILEGE_KERNEL(2) | ERROR_NOTIFIER_NONE(1<<2) | ECC_NONE(1<<4) = 0x16
        self.rpc_buf[0xfc..0x100].copy_from_slice(&0x16u32.to_le_bytes());

        let res_ch = gsp.forward_rm_alloc_live(
            bar0,
            client,
            tsg_h,
            chan_h,
            CLASS_BLACKWELL_CHANNEL_GPFIFO_B,
            &mut self.rpc_buf[..0x178],
        );
        let st_ch = match res_ch {
            Ok(s) => s.0,
            Err(e) => e.0,
        };
        let cid = u32::from_le_bytes(self.rpc_buf[0x8c..0x90].try_into().unwrap());
        klog::record(
            b"HwCh",
            u64::from(context_handle),
            u64::from(chan_h),
            u64::from(cid),
            u64::from(st_ch),
        );
        if !matches!(res_ch, Ok(NvStatus::OK)) {
            let _ = gsp.forward_rm_free_live(bar0, client, device, tsg_h);
            return None;
        }

        // 3. Allocate engine class objects on the channel.
        let mut compute_h = 0u32;
        let mut gr3d_h = 0u32;
        let mut i2m_h = 0u32;
        let mut twod_h = 0u32;
        let mut copy_h = 0u32;
        let mut main_ctx_dma: Option<DmaAllocation> = None;
        let mut patch_ctx_dma: Option<DmaAllocation> = None;
        let mut main_ctx_va: u64 = 0;
        let mut patch_ctx_va: u64 = 0;
        let mut num_siblings: u8 = 0;
        if node_ordinal == 0 || node_ordinal == 3 {
            let h_cmp = self.alloc_rm_handle();
            zero_slice(&mut self.rpc_buf[..0x10]);
            self.rpc_buf[0x00..0x04].copy_from_slice(&2u32.to_le_bytes()); // version = 2
            self.rpc_buf[0x08..0x0c].copy_from_slice(&16u32.to_le_bytes());
            let r_cmp = gsp.forward_rm_alloc_live(
                bar0,
                client,
                chan_h,
                h_cmp,
                CLASS_BLACKWELL_COMPUTE_B,
                &mut self.rpc_buf[..0x10],
            );
            let s_cmp = match r_cmp {
                Ok(s) => s.0,
                Err(e) => e.0,
            };
            if matches!(r_cmp, Ok(NvStatus::OK)) {
                compute_h = h_cmp;
            }

            let h_3d = self.alloc_rm_handle();
            zero_slice(&mut self.rpc_buf[..0x10]);
            self.rpc_buf[0x00..0x04].copy_from_slice(&2u32.to_le_bytes()); // version = 2
            self.rpc_buf[0x08..0x0c].copy_from_slice(&16u32.to_le_bytes());
            let r_3d = gsp.forward_rm_alloc_live(
                bar0,
                client,
                chan_h,
                h_3d,
                CLASS_BLACKWELL_B,
                &mut self.rpc_buf[..0x10],
            );
            let s_3d = match r_3d {
                Ok(s) => s.0,
                Err(e) => e.0,
            };
            if matches!(r_3d, Ok(NvStatus::OK)) {
                gr3d_h = h_3d;
            }

            let h_i2m = self.alloc_rm_handle();
            let r_i2m = gsp.forward_rm_alloc_live(
                bar0,
                client,
                chan_h,
                h_i2m,
                CLASS_KEPLER_INLINE_TO_MEMORY_B,
                &mut [],
            );
            let s_i2m = match r_i2m {
                Ok(s) => s.0,
                Err(e) => e.0,
            };
            if matches!(r_i2m, Ok(NvStatus::OK)) {
                i2m_h = h_i2m;
            }

            let h_2d = self.alloc_rm_handle();
            let r_2d =
                gsp.forward_rm_alloc_live(bar0, client, chan_h, h_2d, CLASS_FERMI_TWOD_A, &mut []);
            let s_2d = match r_2d {
                Ok(s) => s.0,
                Err(e) => e.0,
            };
            if matches!(r_2d, Ok(NvStatus::OK)) {
                twod_h = h_2d;
            }

            // Do NOT allocate ENGINE_COPY0 (async CE runlist) on a GR0 channel:
            // sending SET_OBJECT(subch 4, 0xcab5) on GR0 runlist causes Xid 32!
            klog::record(
                b"HwEng",
                u64::from(chan_h),
                (u64::from(s_cmp) << 16) | u64::from(s_3d & 0xffff),
                (u64::from(s_i2m) << 16) | u64::from(s_2d & 0xffff),
                0,
            );

            // Promote GR0 context buffers (GB202 bClientRmAllocatedCtxBuffer = NV_TRUE) before scheduling!
            let (m_dma, p_dma, m_va, p_va) = unsafe {
                self.promote_gr_channel_ctx(gsp, bar0, va_idx, ch_idx, chan_h, &instance_dma)
            };
            main_ctx_dma = m_dma;
            patch_ctx_dma = p_dma;
            main_ctx_va = m_va;
            patch_ctx_va = p_va;
            // Allocate 7 sibling GR0 channels inside the same TSG BEFORE CTRL_TSG_GPFIFO_SCHEDULE!
            num_siblings = unsafe {
                self.alloc_gr0_siblings(gsp, bar0, va_idx, ch_idx, tsg_h, main_ctx_va, patch_ctx_va)
            };
        } else {
            let h_ce = self.alloc_rm_handle();
            zero_slice(&mut self.rpc_buf[..0x08]);
            // NVB0B5_ALLOCATION_PARAMETERS: version=1, engineType=COPY0(9)
            self.rpc_buf[0x00..0x04].copy_from_slice(&1u32.to_le_bytes());
            self.rpc_buf[0x04..0x08].copy_from_slice(&ENGINE_COPY0.to_le_bytes());
            let r_ce = gsp.forward_rm_alloc_live(
                bar0,
                client,
                chan_h,
                h_ce,
                CLASS_BLACKWELL_DMA_COPY_B,
                &mut self.rpc_buf[..0x08],
            );
            let s_ce = match r_ce {
                Ok(s) => s.0,
                Err(e) => e.0,
            };
            if matches!(r_ce, Ok(NvStatus::OK)) {
                copy_h = h_ce;
            }
            klog::record(b"HwEng", u64::from(chan_h), 0, 0, u64::from(s_ce));
        }

        // 4. Schedule TSG & Channel (`bEnable = 1`).
        self.rpc_buf[0] = 1;
        self.rpc_buf[1] = 0;
        self.rpc_buf[2] = 0;
        let r_stsg = gsp.forward_rm_control_obj_live(
            bar0,
            client,
            tsg_h,
            CTRL_TSG_GPFIFO_SCHEDULE,
            &mut self.rpc_buf[..3],
        );
        self.rpc_buf[0] = 1;
        self.rpc_buf[1] = 0;
        self.rpc_buf[2] = 0;
        let r_sch = gsp.forward_rm_control_obj_live(
            bar0,
            client,
            chan_h,
            CTRL_CHAN_GPFIFO_SCHEDULE,
            &mut self.rpc_buf[..3],
        );
        let s_stsg = match r_stsg {
            Ok(s) => s.0,
            Err(e) => e.0,
        };
        let s_sch = match r_sch {
            Ok(s) => s.0,
            Err(e) => e.0,
        };

        // 5. Query work submit token (`NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN = 0xc36f_0108`).
        zero_slice(&mut self.rpc_buf[..4]);
        let r_tok = gsp.forward_rm_control_obj_live(
            bar0,
            client,
            chan_h,
            CTRL_CHAN_GET_WORK_SUBMIT_TOKEN,
            &mut self.rpc_buf[..4],
        );
        let s_tok = match r_tok {
            Ok(s) => s.0,
            Err(e) => e.0,
        };
        let work_submit_token = u32::from_le_bytes(self.rpc_buf[0..4].try_into().unwrap());
        klog::record(
            b"HwSch",
            u64::from(s_stsg),
            u64::from(s_sch),
            u64::from(s_tok),
            u64::from(work_submit_token),
        );
        // Inspect what GSP-RM wrote into instance_dma (RAMFC + NV_RAMIN_PAGE_DIR_BASE at +0x200)
        // and check BAR1 mode register (NV_PBUS_BAR1_BLOCK = 0x1704).
        let inst_p = instance_dma.as_ptr().cast::<u32>();
        let i0 = unsafe { ptr::read_volatile(inst_p.add(0x48 / 4)) };
        let i1 = unsafe { ptr::read_volatile(inst_p.add(0x4c / 4)) };
        let pdb_lo = unsafe { ptr::read_volatile(inst_p.add(0x200 / 4)) };
        let pdb_hi = unsafe { ptr::read_volatile(inst_p.add(0x204 / 4)) };
        klog::record(
            b"HwInst",
            u64::from(i0),
            u64::from(i1),
            u64::from(pdb_lo),
            u64::from(pdb_hi),
        );
        klog::record(
            b"Bar1Blk",
            u64::from(bar0.read32(0x0000_1704)),
            u64::from(bar0.read32(0x0000_1714)),
            u64::from(unsafe { ptr::read_volatile(inst_p.add(0x00)) }),
            u64::from(unsafe { ptr::read_volatile(inst_p.add(0x50 / 4)) }),
        );

        let ch = &mut self.channels[ch_idx];
        ch.in_use = true;
        ch.ready = work_submit_token != 0
            && (matches!(r_tok, Ok(NvStatus::OK)) || matches!(r_tok, Ok(NvStatus(0x40))));
        ch.context_handle = context_handle;
        ch.node_ordinal = node_ordinal;
        ch.vaspace_idx = va_idx;
        ch.tsg_handle = tsg_h;
        ch.chan_handle = chan_h;
        ch.compute_handle = compute_h;
        ch.gr3d_handle = gr3d_h;
        ch.i2m_handle = i2m_h;
        ch.twod_handle = twod_h;
        ch.copy_handle = copy_h;
        ch.work_submit_token = work_submit_token;
        ch.cid = cid;
        ch.gp_put = 0;
        ch.gpfifo_va = gpfifo_va;
        ch.fence_pb_va = fence_pb_va;
        ch.sem_va = sem_va;
        ch.main_ctx_va = main_ctx_va;
        ch.patch_ctx_va = patch_ctx_va;
        ch.pb0_ring_base = 0;
        ch.num_siblings = num_siblings;
        ch.pending_sib_mask.store(0, Ordering::Release);
        ch.instance_dma = Some(instance_dma);
        ch.userd_dma = Some(userd_dma);
        ch.mthdbuf_dma = Some(mthdbuf_dma);
        ch.err_notif_dma = Some(err_notif_dma);
        ch.gpfifo_dma = Some(gpfifo_dma);
        ch.fence_pb_dma = Some(fence_pb_dma);
        ch.sem_dma = Some(sem_dma);
        ch.main_ctx_dma = main_ctx_dma;
        ch.patch_ctx_dma = patch_ctx_dma;

        if ch.ready {
            // Pre-bind standard NVIDIA WDDM subchannels via SET_OBJECT (method 0x0000) in the
            // reserved init slot of fence_pb_dma (+0xF80, 128 B), then run the 0x55aa WFI self-test.
            // Windows nvcuda64.dll assumes subchannels are pre-bound by KMD:
            //   subch 0 = 3D (0xce97), subch 1 = COMPUTE (0xcec0), subch 2 = I2M (0xa140),
            //   subch 3 = 2D (0x902d), subch 4 = COPY (0xcab5).
            let mut init_gp = [0u64; 1];
            let mut init_cnt = 0usize;
            if let Some(ref mut fpb) = self.channels[ch_idx].fence_pb_dma {
                const INIT_OFF: usize = 0xF80;
                let p = unsafe { fpb.as_mut_ptr().add(INIT_OFF).cast::<u32>() };
                let mut nw = 0usize;
                let mut push_set_obj = |subch: u32, class_id: u32| {
                    let hdr = 0x2001_0000u32 | ((subch & 7) << 13);
                    unsafe {
                        ptr::write_volatile(p.add(nw), hdr);
                        ptr::write_volatile(p.add(nw + 1), class_id);
                    }
                    nw += 2;
                };
                if self.channels[ch_idx].gr3d_handle != 0 {
                    push_set_obj(0, CLASS_BLACKWELL_B);
                }
                if self.channels[ch_idx].compute_handle != 0 {
                    push_set_obj(1, CLASS_BLACKWELL_COMPUTE_B);
                }
                if self.channels[ch_idx].i2m_handle != 0 {
                    push_set_obj(2, CLASS_KEPLER_INLINE_TO_MEMORY_B);
                }
                if self.channels[ch_idx].twod_handle != 0 {
                    push_set_obj(3, CLASS_FERMI_TWOD_A);
                }
                if self.channels[ch_idx].copy_handle != 0 {
                    push_set_obj(4, CLASS_BLACKWELL_DMA_COPY_B);
                }
                if nw > 0 {
                    fence(Ordering::SeqCst);
                    let init_va = self.channels[ch_idx].fence_pb_va + (INIT_OFF as u64);
                    if let Ok(gp) = GpEntry::encode(
                        HostFormat::Hopper { segment_base: 0 },
                        init_va,
                        (nw * 4) as u32,
                        false,
                    ) {
                        init_gp[0] = gp.0;
                        init_cnt = 1;
                    }
                }
            }
            flush_tlb_gb202(bar0);
            let (sv, gg, el) = unsafe {
                self.submit_and_wait(bar0, ch_idx, &init_gp[..init_cnt], 0x55aa, 100_000)
            };
            klog::record(
                b"HwSelf",
                sv,
                u64::from(gg),
                el,
                u64::from(self.channels[ch_idx].gp_put),
            );
            gsp.drain_events_to_klog(bar0);
            // Reset sem_dma back to 0 so user fence_id=1 waits properly, and publish sem_cpu_va for async poller.
            if let Some(ref mut sem) = self.channels[ch_idx].sem_dma {
                let p = sem.as_mut_ptr();
                unsafe { ptr::write_volatile(p.cast::<u64>(), 0) };
                fence(Ordering::SeqCst);
                self.channels[ch_idx]
                    .submitted_fence
                    .store(0, Ordering::Release);
                self.channels[ch_idx]
                    .notified_fence
                    .store(0, Ordering::Release);
                self.channels[ch_idx]
                    .pending_sib_mask
                    .store(0, Ordering::Release);
                self.channels[ch_idx]
                    .hung_logged
                    .store(0, Ordering::Release);
                self.channels[ch_idx]
                    .sem_cpu_va
                    .store(p as u64, Ordering::Release);
            }
            if num_siblings > 0 {
                unsafe {
                    self.schedule_and_init_gr0_siblings(gsp, bar0, ch_idx, num_siblings);
                }
            }
            Some(ch_idx)
        } else {
            None
        }
    }

    /// Finds the active `HwChannel` index for `context_handle`.
    pub fn find_channel(&self, context_handle: u32) -> Option<usize> {
        for i in 0..MAX_HW_CHANNELS {
            if self.channels[i].in_use
                && self.channels[i].ready
                && self.channels[i].context_handle == context_handle
            {
                return Some(i);
            }
        }
        None
    }

    /// Enqueues pre-encoded 64-bit Blackwell GPFIFO entries onto channel `ch_idx`, appends a
    /// 64-bit WFI semaphore release + `NON_STALL_INTERRUPT`, rings BAR0 `0x00BB_0090`, and
    /// waits (up to `timeout_us`) for the RTX 5090 to write `fence_id` to `sem_dma`.
    #[inline(never)]
    pub unsafe fn submit_and_wait(
        &mut self,
        bar0: &mut MappedBar0,
        ch_idx: usize,
        entries: &[u64],
        fence_id: u32,
        timeout_us: u64,
    ) -> (u64, u32, u64) {
        let ch = &mut self.channels[ch_idx];
        let (Some(ref mut gpfifo), Some(ref mut fence_pb), Some(ref mut userd), Some(ref sem)) = (
            ch.gpfifo_dma.as_mut(),
            ch.fence_pb_dma.as_mut(),
            ch.userd_dma.as_mut(),
            ch.sem_dma.as_ref(),
        ) else {
            return (0, 0, 0);
        };

        let gp_ptr = gpfifo.as_mut_ptr().cast::<u64>();
        let mut put = ch.gp_put;
        for &e in entries {
            if e != 0 {
                unsafe { ptr::write_volatile(gp_ptr.add((put & GPFIFO_MASK) as usize), e) };
                put = (put + 1) & GPFIFO_MASK;
            }
        }

        // Write 8-dword KMD fence pushbuffer in rolling 64-byte slot inside fence_pb_dma:
        // [0] 0x2005_0017 = Increment(subch=0, method=0x5c SEM_ADDR_LO, count=5)
        // [1] sem_va_lo, [2] sem_va_hi, [3] fence_id, [4] 0, [5] 0x0110_0001 (RELEASE | WFI | 64BIT)
        // [6] 0x2001_0008 = Increment(subch=0, method=0x20 NON_STALL_INTERRUPT, count=1)
        // [7] 0
        // Use rolling 64-byte slots 0..61 (0x000..0xF80); +0xF80..0x1000 is reserved for init SET_OBJECT.
        let slot_off = ((fence_id % 62) as usize) * 64;
        let pb_ptr = unsafe { fence_pb.as_mut_ptr().add(slot_off).cast::<u32>() };
        unsafe {
            ptr::write_volatile(pb_ptr.add(0), 0x2005_0017);
            ptr::write_volatile(pb_ptr.add(1), ch.sem_va as u32);
            ptr::write_volatile(pb_ptr.add(2), (ch.sem_va >> 32) as u32);
            ptr::write_volatile(pb_ptr.add(3), fence_id);
            ptr::write_volatile(pb_ptr.add(4), 0);
            ptr::write_volatile(pb_ptr.add(5), 0x0110_0001);
            ptr::write_volatile(pb_ptr.add(6), 0x2001_0008);
            ptr::write_volatile(pb_ptr.add(7), 0);
        }

        let pb_va = ch.fence_pb_va + (slot_off as u64);
        if let Ok(gp_fence) =
            GpEntry::encode(HostFormat::Hopper { segment_base: 0 }, pb_va, 32, false)
        {
            unsafe { ptr::write_volatile(gp_ptr.add((put & GPFIFO_MASK) as usize), gp_fence.0) };
            put = (put + 1) & GPFIFO_MASK;
        }
        ch.gp_put = put;
        fence(Ordering::SeqCst);

        // Publish USERD.GPPut (+0x8c) and ring GB202 BAR0 doorbell (0x00BB_0090).
        unsafe {
            ptr::write_volatile(
                userd.as_mut_ptr().add(USERD_GP_PUT as usize).cast::<u32>(),
                put,
            );
        }
        fence(Ordering::SeqCst);
        bar0.write32(NV_VIRTUAL_FUNCTION_DOORBELL_BAR0, ch.work_submit_token);

        let start = now_us();
        let spin_dl = start.saturating_add(2_000);
        let dl = start.saturating_add(timeout_us);
        let sem_ptr = sem.as_ptr().cast::<u64>();
        let target = u64::from(fence_id);
        let mut cur_sem = unsafe { ptr::read_volatile(sem_ptr) };
        while cur_sem < target && now_us() < spin_dl {
            core::hint::spin_loop();
            cur_sem = unsafe { ptr::read_volatile(sem_ptr) };
        }
        while cur_sem < target && now_us() < dl {
            sleep_100us();
            cur_sem = unsafe { ptr::read_volatile(sem_ptr) };
        }
        let gp_get =
            unsafe { ptr::read_volatile(userd.as_ptr().add(USERD_GP_GET as usize).cast::<u32>()) };
        let gp_put_rd =
            unsafe { ptr::read_volatile(userd.as_ptr().add(USERD_GP_PUT as usize).cast::<u32>()) };
        let pb_get = unsafe { ptr::read_volatile(userd.as_ptr().add(0x44).cast::<u32>()) };
        let elapsed = now_us().saturating_sub(start);
        if cur_sem < target {
            klog::record(
                b"HwTout",
                u64::from(gp_get),
                u64::from(gp_put_rd),
                u64::from(pb_get),
                u64::from(ch.node_ordinal),
            );
            if ch.node_ordinal == 1 && self.last_ce_pb_pa != 0 && !entries.is_empty() {
                let off = (entries[0] & 0xfff) as usize;
                let p = unsafe {
                    crate::nt::MmMapIoSpaceEx(self.last_ce_pb_pa, 0x1000, crate::nt::PAGE_READWRITE)
                };
                if !p.is_null() && off + 0x50 <= 0x1000 {
                    let u = unsafe { p.cast::<u8>().add(off).cast::<u32>() };
                    let mut k = 0usize;
                    while k < 20 {
                        let w0 = unsafe { ptr::read_volatile(u.add(k)) };
                        let w1 = unsafe { ptr::read_volatile(u.add(k + 1)) };
                        let w2 = unsafe { ptr::read_volatile(u.add(k + 2)) };
                        let w3 = unsafe { ptr::read_volatile(u.add(k + 3)) };
                        klog::record(
                            b"CePb",
                            u64::from(w0),
                            u64::from(w1),
                            u64::from(w2),
                            u64::from(w3),
                        );
                        k += 4;
                    }
                    unsafe { crate::nt::MmUnmapIoSpace(p, 0x1000) };
                }
            }
        }
        (cur_sem, gp_get, elapsed)
    }

    /// Non-blocking submission with short fast-path spin (`fast_spin_us`).
    /// Returns `true` if hardware already completed `fence_id` (caller notifies immediately),
    /// or `false` if left pending for the background completion poller thread (preventing
    /// `GR0` <-> `COPY0` cross-channel scheduler deadlocks on `dxgmms2`).
    #[inline(never)]
    pub unsafe fn submit_async(
        &mut self,
        bar0: &mut MappedBar0,
        ch_idx: usize,
        entries: &[u64],
        fence_id: u32,
        engine_ordinal: u32,
        fast_spin_us: u64,
    ) -> bool {
        unsafe {
            self.submit_async_ex(
                bar0,
                ch_idx,
                entries,
                fence_id,
                engine_ordinal,
                fast_spin_us,
                true,
            )
        }
    }

    #[inline(never)]
    pub unsafe fn submit_async_ex(
        &mut self,
        bar0: &mut MappedBar0,
        ch_idx: usize,
        entries: &[u64],
        fence_id: u32,
        engine_ordinal: u32,
        fast_spin_us: u64,
        allow_subctx: bool,
    ) -> bool {
        // Group GR0 entries by their 4 MiB subcontext pushbuffer ring (relative to subctx 0 ring base)
        // so wrapped/split multi-segment entries stay ordered on their own subcontext channel while
        // distinct subcontext rings (PB0..PB7) execute concurrently on sibling TSG channels.
        let use_subctx = allow_subctx
            && self.channels[ch_idx].node_ordinal == 0
            && self.channels[ch_idx].num_siblings > 0
            && !entries.is_empty();
        if use_subctx && self.channels[ch_idx].pb0_ring_base == 0 {
            // Subcontext 0 PB ring is 2 MiB-aligned (e.g. 0x2_0060_0000), followed by 4 MiB-strided
            // subcontexts 0..7 (0x2_0060_0000, 0x2_00a0_0000, ..., 0x2_0220_0000).
            let mut min_base = u64::MAX;
            for &e in entries {
                if e != 0 {
                    let va = e & 0x0000_00ff_ffe0_0000;
                    if va < min_base {
                        min_base = va;
                    }
                }
            }
            if min_base != u64::MAX {
                self.channels[ch_idx].pb0_ring_base = min_base;
            }
        }
        let ring_base = self.channels[ch_idx].pb0_ring_base;
        let num_sibs = self.channels[ch_idx].num_siblings as usize;
        self.channels[ch_idx]
            .last_gp_count
            .store(entries.len() as u32, Ordering::Release);
        self.channels[ch_idx].last_gp0.store(
            if !entries.is_empty() { entries[0] } else { 0 },
            Ordering::Release,
        );
        self.channels[ch_idx].last_gp1.store(
            if entries.len() > 1 { entries[1] } else { 0 },
            Ordering::Release,
        );
        self.channels[ch_idx].last_gp2.store(
            if entries.len() > 2 { entries[2] } else { 0 },
            Ordering::Release,
        );

        // 1. Enqueue all slot-0 (primary) entries + WFI semaphore release and ring primary doorbell.
        {
            let ch = &mut self.channels[ch_idx];
            let (Some(ref mut gpfifo), Some(ref mut fence_pb), Some(ref mut userd)) = (
                ch.gpfifo_dma.as_mut(),
                ch.fence_pb_dma.as_mut(),
                ch.userd_dma.as_mut(),
            ) else {
                return true;
            };
            let gp_ptr = gpfifo.as_mut_ptr().cast::<u64>();
            let mut put = ch.gp_put;
            for &e in entries {
                if e == 0 {
                    continue;
                }
                let is_primary = if use_subctx && ring_base != 0 {
                    let va = e & 0x0000_00ff_ffff_fffc;
                    let slot = (va.wrapping_sub(ring_base) >> 22) as usize;
                    slot == 0 || slot > num_sibs
                } else {
                    true
                };
                if is_primary {
                    unsafe { ptr::write_volatile(gp_ptr.add((put & GPFIFO_MASK) as usize), e) };
                    put = (put + 1) & GPFIFO_MASK;
                }
            }
            let slot_off = ((fence_id % 62) as usize) * 64;
            let pb_ptr = unsafe { fence_pb.as_mut_ptr().add(slot_off).cast::<u32>() };
            unsafe {
                ptr::write_volatile(pb_ptr.add(0), 0x2005_0017);
                ptr::write_volatile(pb_ptr.add(1), ch.sem_va as u32);
                ptr::write_volatile(pb_ptr.add(2), (ch.sem_va >> 32) as u32);
                ptr::write_volatile(pb_ptr.add(3), fence_id);
                ptr::write_volatile(pb_ptr.add(4), 0);
                ptr::write_volatile(pb_ptr.add(5), 0x0110_0001);
                ptr::write_volatile(pb_ptr.add(6), 0x2001_0008);
                ptr::write_volatile(pb_ptr.add(7), 0);
            }
            let pb_va = ch.fence_pb_va + (slot_off as u64);
            if let Ok(gp_fence) =
                GpEntry::encode(HostFormat::Hopper { segment_base: 0 }, pb_va, 32, false)
            {
                unsafe {
                    ptr::write_volatile(gp_ptr.add((put & GPFIFO_MASK) as usize), gp_fence.0)
                };
                put = (put + 1) & GPFIFO_MASK;
            }
            ch.gp_put = put;
            fence(Ordering::SeqCst);
            unsafe {
                ptr::write_volatile(
                    userd.as_mut_ptr().add(USERD_GP_PUT as usize).cast::<u32>(),
                    put,
                );
            }
            fence(Ordering::SeqCst);
            bar0.write32(NV_VIRTUAL_FUNCTION_DOORBELL_BAR0, ch.work_submit_token);
        }

        // 2. Enqueue sibling subcontext entries (slot 1..=num_sibs) onto their dedicated TSG sibling channels.
        if use_subctx && ring_base != 0 {
            let mut s = 0usize;
            while s < num_sibs {
                if self.channels[ch_idx].siblings[s].ready {
                    let mut bucket = [0u64; 8];
                    let mut bcnt = 0usize;
                    for &e in entries {
                        if e == 0 {
                            continue;
                        }
                        let va = e & 0x0000_00ff_ffff_fffc;
                        let slot = (va.wrapping_sub(ring_base) >> 22) as usize;
                        if slot == s + 1 && bcnt < bucket.len() {
                            bucket[bcnt] = e;
                            bcnt += 1;
                        }
                    }
                    if bcnt > 0 {
                        self.channels[ch_idx].siblings[s]
                            .submitted_fence
                            .store(fence_id, Ordering::Release);
                        unsafe {
                            self.ring_sibling_slice(bar0, ch_idx, s, &bucket[..bcnt], fence_id);
                        }
                    }
                }
                s += 1;
            }
        }

        let start = now_us();
        let spin_dl = start.saturating_add(fast_spin_us);
        let ch = &self.channels[ch_idx];
        let sem_va = ch.sem_cpu_va.load(Ordering::Acquire);
        if sem_va == 0 {
            return true;
        }
        let all_done = || -> bool {
            let cur0 = unsafe { ptr::read_volatile(sem_va as *const u64) } as u32;
            if cur0.wrapping_sub(fence_id) >= 0x8000_0000 {
                return false;
            }
            let mut s = 0usize;
            while s < num_sibs {
                let target_s = ch.siblings[s].submitted_fence.load(Ordering::Acquire);
                if target_s != 0 {
                    let sv = ch.siblings[s].sem_cpu_va.load(Ordering::Acquire);
                    if sv != 0 {
                        let cs = unsafe { ptr::read_volatile(sv as *const u64) } as u32;
                        if cs.wrapping_sub(target_s) >= 0x8000_0000 {
                            return false;
                        }
                    }
                }
                s += 1;
            }
            true
        };
        let mut done = all_done();
        while !done && now_us() < spin_dl {
            core::hint::spin_loop();
            done = all_done();
        }
        if done {
            ch.submitted_fence.store(fence_id, Ordering::Release);
            ch.notified_fence.store(fence_id, Ordering::Release);
            ch.stall_fence.store(0, Ordering::Release);
            ch.hung_logged.store(0, Ordering::Release);
            true
        } else {
            if ch
                .stall_fence
                .compare_exchange(0, fence_id, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                ch.stall_gp_count
                    .store(entries.len() as u32, Ordering::Release);
                ch.stall_gp0.store(
                    if !entries.is_empty() { entries[0] } else { 0 },
                    Ordering::Release,
                );
                ch.stall_gp1.store(
                    if entries.len() > 1 { entries[1] } else { 0 },
                    Ordering::Release,
                );
                ch.pending_since_us.store(start, Ordering::Release);
                ch.hung_logged.store(0, Ordering::Release);
            }
            ch.engine_ordinal.store(engine_ordinal, Ordering::Release);
            ch.submitted_fence.store(fence_id, Ordering::Release);
            false
        }
    }

    /// Destroys a single channel (frees GSP objects and DMA) when a WDDM context is destroyed.
    #[inline(never)]
    pub unsafe fn destroy_channel(
        &mut self,
        mut gsp: Option<&mut GspRuntimeSession>,
        bar0: &mut MappedBar0,
        context_handle: u32,
    ) {
        for i in 0..MAX_HW_CHANNELS {
            if self.channels[i].in_use && self.channels[i].context_handle == context_handle {
                // Disarm poller thread cleanly before freeing sem_dma / GSP channel state.
                self.channels[i].sem_cpu_va.store(0, Ordering::Release);
                self.channels[i]
                    .pending_sib_mask
                    .store(0, Ordering::Release);
                for sib in &mut self.channels[i].siblings {
                    sib.sem_cpu_va.store(0, Ordering::Release);
                }
                let ep = self.poller_epoch.load(Ordering::Acquire);
                let wait_dl = now_us().saturating_add(20_000);
                while self.poller_epoch.load(Ordering::Acquire).wrapping_sub(ep) < 2
                    && now_us() < wait_dl
                {
                    sleep_100us();
                }
                if let Some(g) = gsp.as_deref_mut() {
                    if g.ready {
                        g.drain_events_to_klog(bar0);
                        let client = g.static_info.internal_client;
                        let device = g.static_info.internal_device;
                        let subdev = g.static_info.internal_subdevice;
                        // 1. Preempt/idle/unbind sibling channels + primary channel cleanly!
                        for s in 0..GR0_SIBLING_COUNT {
                            let sh = self.channels[i].siblings[s].chan_handle;
                            if sh != 0 {
                                self.rpc_buf[0] = 0;
                                let _ = g.forward_rm_control_obj_live(
                                    bar0,
                                    client,
                                    sh,
                                    CTRL_CHAN_STOP_CHANNEL,
                                    &mut self.rpc_buf[..1],
                                );
                            }
                        }
                        if self.channels[i].chan_handle != 0 {
                            self.rpc_buf[0] = 0; // bImmediate = 0
                            let _ = g.forward_rm_control_obj_live(
                                bar0,
                                client,
                                self.channels[i].chan_handle,
                                CTRL_CHAN_STOP_CHANNEL,
                                &mut self.rpc_buf[..1],
                            );
                        }
                        // 2. Evict GR0 context buffers from FECS before freeing main_ctx_dma!
                        if (self.channels[i].node_ordinal == 0
                            || self.channels[i].node_ordinal == 3)
                            && self.channels[i].chan_handle != 0
                        {
                            zero_slice(&mut self.rpc_buf[..0x14]);
                            self.rpc_buf[0x00..0x04].copy_from_slice(&ENGINE_GR0.to_le_bytes());
                            self.rpc_buf[0x04..0x08].copy_from_slice(&client.to_le_bytes());
                            self.rpc_buf[0x0c..0x10].copy_from_slice(&client.to_le_bytes());
                            self.rpc_buf[0x10..0x14]
                                .copy_from_slice(&self.channels[i].chan_handle.to_le_bytes());
                            let _ = g.forward_rm_control_obj_live(
                                bar0,
                                client,
                                subdev,
                                CTRL_GPU_EVICT_CTX,
                                &mut self.rpc_buf[..0x14],
                            );
                        }
                        if self.channels[i].compute_handle != 0 {
                            let _ = g.forward_rm_free_live(
                                bar0,
                                client,
                                self.channels[i].chan_handle,
                                self.channels[i].compute_handle,
                            );
                        }
                        if self.channels[i].gr3d_handle != 0 {
                            let _ = g.forward_rm_free_live(
                                bar0,
                                client,
                                self.channels[i].chan_handle,
                                self.channels[i].gr3d_handle,
                            );
                        }
                        if self.channels[i].i2m_handle != 0 {
                            let _ = g.forward_rm_free_live(
                                bar0,
                                client,
                                self.channels[i].chan_handle,
                                self.channels[i].i2m_handle,
                            );
                        }
                        if self.channels[i].twod_handle != 0 {
                            let _ = g.forward_rm_free_live(
                                bar0,
                                client,
                                self.channels[i].chan_handle,
                                self.channels[i].twod_handle,
                            );
                        }
                        if self.channels[i].copy_handle != 0 {
                            let _ = g.forward_rm_free_live(
                                bar0,
                                client,
                                self.channels[i].chan_handle,
                                self.channels[i].copy_handle,
                            );
                        }
                        if self.channels[i].chan_handle != 0 {
                            let _ = g.forward_rm_free_live(
                                bar0,
                                client,
                                self.channels[i].tsg_handle,
                                self.channels[i].chan_handle,
                            );
                        }
                        for s in 0..GR0_SIBLING_COUNT {
                            let sh = self.channels[i].siblings[s].chan_handle;
                            if sh != 0 {
                                let c = self.channels[i].siblings[s].compute_handle;
                                let g3 = self.channels[i].siblings[s].gr3d_handle;
                                let g2 = self.channels[i].siblings[s].twod_handle;
                                if c != 0 {
                                    let _ = g.forward_rm_free_live(bar0, client, sh, c);
                                }
                                if g3 != 0 {
                                    let _ = g.forward_rm_free_live(bar0, client, sh, g3);
                                }
                                if g2 != 0 {
                                    let _ = g.forward_rm_free_live(bar0, client, sh, g2);
                                }
                                let _ = g.forward_rm_free_live(
                                    bar0,
                                    client,
                                    self.channels[i].tsg_handle,
                                    sh,
                                );
                            }
                        }
                        if self.channels[i].tsg_handle != 0 {
                            let _ = g.forward_rm_free_live(
                                bar0,
                                client,
                                device,
                                self.channels[i].tsg_handle,
                            );
                        }
                    }
                }
                self.channels[i].instance_dma.take();
                self.channels[i].userd_dma.take();
                self.channels[i].mthdbuf_dma.take();
                self.channels[i].err_notif_dma.take();
                self.channels[i].gpfifo_dma.take();
                self.channels[i].fence_pb_dma.take();
                self.channels[i].sem_dma.take();
                self.channels[i].main_ctx_dma.take();
                self.channels[i].patch_ctx_dma.take();
                self.channels[i].num_siblings = 0;
                for sib in &mut self.channels[i].siblings {
                    sib.ready = false;
                    sib.chan_handle = 0;
                    sib.compute_handle = 0;
                    sib.gr3d_handle = 0;
                    sib.twod_handle = 0;
                    sib.instance_dma.take();
                    sib.userd_dma.take();
                    sib.mthdbuf_dma.take();
                    sib.gpfifo_dma.take();
                    sib.fence_pb_dma.take();
                    sib.sem_dma.take();
                }
                let va_idx = self.channels[i].vaspace_idx;
                self.channels[i].in_use = false;
                self.channels[i].ready = false;
                self.channels[i].context_handle = 0;
                if va_idx < MAX_HW_VASPACES && self.vaspaces[va_idx].in_use {
                    let mut still_used = false;
                    for c in 0..MAX_HW_CHANNELS {
                        if self.channels[c].in_use && self.channels[c].vaspace_idx == va_idx {
                            still_used = true;
                            break;
                        }
                    }
                    if !still_used {
                        if let Some(g) = gsp.as_deref_mut() {
                            if g.ready && self.vaspaces[va_idx].gsp_vaspace_handle != 0 {
                                let _ = g.forward_rm_free_live(
                                    bar0,
                                    g.static_info.internal_client,
                                    g.static_info.internal_device,
                                    self.vaspaces[va_idx].gsp_vaspace_handle,
                                );
                            }
                        }
                        self.vaspaces[va_idx].gsp_vaspace_handle = 0;
                        self.vaspaces[va_idx].pd4_dma.take();
                        self.vaspaces[va_idx].pd3_dma.take();
                        self.vaspaces[va_idx].kmd_pd1_dma.take();
                        self.vaspaces[va_idx].kmd_pd0_dma.take();
                        self.vaspaces[va_idx].kmd_pt_dma.take();
                        for pt in &mut self.vaspaces[va_idx].kmd_gr_pts {
                            pt.take();
                        }
                        self.vaspaces[va_idx].global_gr_vas = [0; GR_GLOBAL_COUNT];
                        self.vaspaces[va_idx].next_gr_va = KMD_GR_VA_BASE;
                        self.vaspaces[va_idx].root_pd2_pa = 0;
                        self.vaspaces[va_idx].in_use = false;
                    }
                }
                break;
            }
        }
    }

    #[inline(never)]
    pub unsafe fn read_phys_u64(pa: u64, qidx: usize) -> u64 {
        if pa == 0 || (pa & 0xfff) != 0 {
            return 0;
        }
        let p = unsafe { crate::nt::MmMapIoSpaceEx(pa, 0x1000, crate::nt::PAGE_READWRITE) };
        if p.is_null() {
            return 0;
        }
        let v = unsafe { ptr::read_volatile(p.cast::<u64>().add(qidx)) };
        unsafe { crate::nt::MmUnmapIoSpace(p, 0x1000) };
        v
    }

    #[inline(never)]
    pub unsafe fn walk_va_to_pa(
        &self,
        ch_idx: usize,
        va: u64,
        bar1_pa: u64,
        bar1_size: u64,
    ) -> Option<(u64, u64)> {
        let va_i = self.channels[ch_idx].vaspace_idx;
        if va_i >= self.vaspaces.len() || !self.vaspaces[va_i].in_use {
            return None;
        }
        let host_pa = |pa: u64, ap: u64| -> Option<u64> {
            match ap {
                2 | 3 => Some(pa),
                1 if bar1_pa != 0 && pa < bar1_size => Some(bar1_pa + pa),
                _ => None,
            }
        };
        let pd2_pa = self.vaspaces[va_i].root_pd2_pa;
        if pd2_pa == 0 {
            return None;
        }
        let pd2_idx = ((va >> 38) & 0x1ff) as usize;
        let e2 = unsafe { Self::read_phys_u64(pd2_pa, pd2_idx) };
        let ap2 = (e2 >> 1) & 3;
        let pd1_pa = host_pa(e2 & 0x000f_ffff_ffff_f000, ap2)?;

        let pd1_idx = ((va >> 29) & 0x1ff) as usize;
        let e1 = unsafe { Self::read_phys_u64(pd1_pa, pd1_idx) };
        let ap1 = (e1 >> 1) & 3;
        let pd0_pa = host_pa(e1 & 0x000f_ffff_ffff_f000, ap1)?;

        let pd0_idx = ((va >> 21) & 0xff) as usize;
        let lo = unsafe { Self::read_phys_u64(pd0_pa, pd0_idx * 2) };
        let hi = unsafe { Self::read_phys_u64(pd0_pa, pd0_idx * 2 + 1) };
        if (lo & 1) != 0 {
            let ap = (lo >> 1) & 3;
            let pa = (lo & 0x000f_ffff_ffe0_0000) | (va & 0x1f_ffff);
            return Some((pa, ap));
        }
        let hi_ap = (hi >> 1) & 3;
        if hi_ap != 0 {
            if let Some(pt_pa) = host_pa(hi & 0x000f_ffff_ffff_f000, hi_ap) {
                let pte_idx = ((va >> 12) & 0x1ff) as usize;
                let pte = unsafe { Self::read_phys_u64(pt_pa, pte_idx) };
                if (pte & 1) != 0 {
                    let ap = (pte >> 1) & 3;
                    let pa = (pte & 0x000f_ffff_ffff_f000) | (va & 0xfff);
                    return Some((pa, ap));
                }
            }
        }
        let lo_ap = (lo >> 1) & 3;
        if lo_ap != 0 {
            if let Some(pt_pa) = host_pa(lo & 0x000f_ffff_ffff_f000, lo_ap) {
                let pte_idx = ((va >> 16) & 0x1f) as usize;
                let pte = unsafe { Self::read_phys_u64(pt_pa, pte_idx) };
                if (pte & 1) != 0 {
                    let ap = (pte >> 1) & 3;
                    let pa = (pte & 0x000f_ffff_ffff_0000) | (va & 0xffff);
                    return Some((pa, ap));
                }
            }
        }
        None
    }

    /// Reads up to 256 pre-encoded 64-bit Blackwell GPFIFO entries from GPU VA `gp_va`
    /// into `self.d3d_gp_scratch`. Must be called at PASSIVE_LEVEL.
    #[inline(never)]
    pub unsafe fn read_d3d_gpfifo(
        &mut self,
        ch_idx: usize,
        gp_va: u64,
        count: u32,
        bar1_pa: u64,
        bar1_size: u64,
    ) -> usize {
        if gp_va == 0 || count == 0 {
            return 0;
        }
        let max_n = (count as usize).min(self.d3d_gp_scratch.len());
        let mut out_n = 0usize;
        let mut cur_va_page = u64::MAX;
        let mut cur_map: *mut u8 = ptr::null_mut();

        let mut i = 0usize;
        while i < max_n {
            let va = gp_va.wrapping_add((i as u64) * 8);
            let va_page = va & !0xfffu64;
            if va_page != cur_va_page {
                if !cur_map.is_null() {
                    unsafe { crate::nt::MmUnmapIoSpace(cur_map.cast(), 0x1000) };
                    cur_map = ptr::null_mut();
                }
                cur_va_page = va_page;
                if let Some((pa, ap)) =
                    unsafe { self.walk_va_to_pa(ch_idx, va_page, bar1_pa, bar1_size) }
                {
                    let hpa = match ap {
                        2 | 3 => pa & !0xfffu64,
                        0 | 1 if bar1_pa != 0 && pa < bar1_size => (bar1_pa + pa) & !0xfffu64,
                        _ => 0,
                    };
                    if hpa != 0 {
                        cur_map = unsafe {
                            crate::nt::MmMapIoSpaceEx(hpa, 0x1000, crate::nt::PAGE_READWRITE)
                                .cast::<u8>()
                        };
                    }
                }
            }
            if !cur_map.is_null() {
                let qidx = ((va & 0xfff) as usize) / 8;
                let entry = unsafe { ptr::read_volatile(cur_map.cast::<u64>().add(qidx)) };
                if entry != 0 {
                    self.d3d_gp_scratch[out_n] = entry;
                    out_n += 1;
                }
            }
            i += 1;
        }
        if !cur_map.is_null() {
            unsafe { crate::nt::MmUnmapIoSpace(cur_map.cast(), 0x1000) };
        }
        out_n
    }

    /// Reads D3D12 GPFIFO entries from GPU memory and submits them in-order to the channel.
    /// Must be called at PASSIVE_LEVEL.
    #[inline(never)]
    pub unsafe fn submit_d3d_async(
        &mut self,
        bar0: &mut MappedBar0,
        ch_idx: usize,
        gp_va: u64,
        gp_count: u32,
        sub_gp_va: u64,
        sub_gp_count: u32,
        fence_id: u32,
        engine_ordinal: u32,
        bar1_pa: u64,
        bar1_size: u64,
    ) -> bool {
        let mut sub_entries = [0u64; 8];
        let mut sub_n = 0usize;
        if sub_gp_count > 0 && sub_gp_va != 0 && self.channels[ch_idx].siblings[0].ready {
            let rn = unsafe {
                self.read_d3d_gpfifo(ch_idx, sub_gp_va, sub_gp_count.min(8), bar1_pa, bar1_size)
            };
            let mut k = 0usize;
            while k < rn && k < 8 {
                sub_entries[k] = self.d3d_gp_scratch[k];
                k += 1;
            }
            sub_n = k;
        }
        let mut n = unsafe { self.read_d3d_gpfifo(ch_idx, gp_va, gp_count, bar1_pa, bar1_size) };
        if self.channels[ch_idx].node_ordinal == 3 && n >= 1 && n < 255 {
            if let Some(ref mut fpb) = self.channels[ch_idx].fence_pb_dma {
                let slot_off = 63usize * 64;
                let pb = unsafe { fpb.as_mut_ptr().add(slot_off).cast::<u32>() };
                unsafe {
                    core::ptr::write_volatile(pb.add(0), 0x2003_20b9);
                    core::ptr::write_volatile(pb.add(1), 0);
                    core::ptr::write_volatile(pb.add(2), 0x0040_0000);
                    core::ptr::write_volatile(pb.add(3), 170);
                    core::ptr::write_volatile(pb.add(4), 0x2003_01e6);
                    core::ptr::write_volatile(pb.add(5), 0);
                    core::ptr::write_volatile(pb.add(6), 0x1000_0000);
                    core::ptr::write_volatile(pb.add(7), 0x0000_0200);
                }
                let pb_va = self.channels[ch_idx].fence_pb_va + (slot_off as u64);
                if let Ok(gp_fix) =
                    GpEntry::encode(HostFormat::Hopper { segment_base: 0 }, pb_va, 32, false)
                {
                    let ins = if n >= 4 { 3 } else { 0 };
                    let mut idx = n;
                    while idx > ins {
                        self.d3d_gp_scratch[idx] = self.d3d_gp_scratch[idx - 1];
                        idx -= 1;
                    }
                    self.d3d_gp_scratch[ins] = gp_fix.0;
                    n += 1;
                }
            }
        }
        if n > 0 || sub_n > 0 {
            flush_tlb_gb202(bar0);
        }
        let in_flight = self.channels[ch_idx]
            .submitted_fence
            .load(Ordering::Acquire)
            > self.channels[ch_idx].notified_fence.load(Ordering::Acquire);
        if n == 0 && sub_n == 0 && !in_flight {
            return true;
        }
        if sub_n > 0 && self.channels[ch_idx].siblings[0].ready {
            self.channels[ch_idx].siblings[0]
                .submitted_fence
                .store(fence_id, Ordering::Release);
            unsafe {
                self.ring_sibling_slice(bar0, ch_idx, 0, &sub_entries[..sub_n], fence_id);
            }
        }
        let ptr = self.d3d_gp_scratch.as_ptr();
        let entries = unsafe { core::slice::from_raw_parts(ptr, n) };
        unsafe { self.submit_async_ex(bar0, ch_idx, entries, fence_id, engine_ordinal, 0, false) }
    }

    /// Tears down all live channels & VASpaces and frees the `HwExecManager` pool block.
    #[inline(never)]
    pub unsafe fn teardown_and_free(
        ptr: *mut Self,
        mut gsp: Option<&mut GspRuntimeSession>,
        bar0: &mut MappedBar0,
    ) {
        if ptr.is_null() {
            return;
        }
        {
            let mgr = unsafe { &mut *ptr };
            for i in 0..MAX_HW_CHANNELS {
                if mgr.channels[i].in_use {
                    let h = mgr.channels[i].context_handle;
                    unsafe { mgr.destroy_channel(gsp.as_deref_mut(), bar0, h) };
                }
            }
            for i in 0..MAX_HW_VASPACES {
                if mgr.vaspaces[i].in_use {
                    if let Some(g) = gsp.as_deref_mut() {
                        if g.ready && mgr.vaspaces[i].gsp_vaspace_handle != 0 {
                            let _ = g.forward_rm_free_live(
                                bar0,
                                g.static_info.internal_client,
                                g.static_info.internal_device,
                                mgr.vaspaces[i].gsp_vaspace_handle,
                            );
                        }
                    }
                    mgr.vaspaces[i].pd4_dma.take();
                    mgr.vaspaces[i].pd3_dma.take();
                    mgr.vaspaces[i].kmd_pd1_dma.take();
                    mgr.vaspaces[i].kmd_pd0_dma.take();
                    mgr.vaspaces[i].kmd_pt_dma.take();
                    for pt in &mut mgr.vaspaces[i].kmd_gr_pts {
                        pt.take();
                    }
                    mgr.vaspaces[i].in_use = false;
                }
            }
            for b in &mut mgr.gr_global.bufs {
                b.take();
            }
            mgr.gr_global.queried = false;
            mgr.gr_global.initialized = false;
        }
        unsafe { ExFreePoolWithTag(ptr.cast(), NVWIN_POOL_TAG) };
    }
}
