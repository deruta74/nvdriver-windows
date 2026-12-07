//! Pure `#![no_std]`, `#![forbid(unsafe_code)]` WDDM device, allocation, context/channel,
//! paging, command submission, preemption, interrupt, child-display, and power state machine.
//!
//! Backed in-place inside `WddmAdapterContext` (NonPagedPool) in `kernel-wddm/src/dxgk.rs`
//! with zero kernel stack allocation.

use crate::channels::{GpEntry, HostFormat};
use crate::fifo;
use crate::gpu::chip_arch::ArchFamily;
use crate::gpu::rc_watchdog::RcWatchdog;
use crate::gpu::sync_timeline::SyncTimeline;
use crate::gpu::MmioAccess;
use crate::mmu::{self, Aperture, Architecture, VaSpace, K4};
use nv_win_abi::NvStatus;

pub const MAX_WDDM_DEVICES: usize = 64;
pub const MAX_WDDM_ALLOCATIONS: usize = 1024;
pub const MAX_WDDM_CONTEXTS: usize = 128;
pub const MAX_WDDM_PROCESSES: usize = 64;
pub const MAX_WDDM_HW_QUEUES: usize = 64;
pub const MAX_HOST_APERTURE_MAPS: usize = 32;
pub const MAX_PENDING_FENCES: usize = 32;

/// WDDM `DXGK_PAGING_OPERATION` values (`d3dkmddi.h`).
pub const PAGING_OP_TRANSFER: u32 = 0;
pub const PAGING_OP_FILL: u32 = 1;
pub const PAGING_OP_UPDATE_PAGE_TABLE: u32 = 11;
pub const PAGING_OP_TRANSFER_VIRTUAL: u32 = 13;
pub const PAGING_OP_FILL_VIRTUAL: u32 = 14;

/// Pending fence completion event waiting to be delivered via `DxgkCbNotifyInterrupt` / `Dpc`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PendingFenceInterrupt {
    pub valid: bool,
    pub node_ordinal: u32,
    pub fence_id: u32,
    pub monitored_value: u64,
    pub is_hw_queue: bool,
}

impl PendingFenceInterrupt {
    const fn empty() -> Self {
        Self {
            valid: false,
            node_ordinal: 0,
            fence_id: 0,
            monitored_value: 0,
            is_hw_queue: false,
        }
    }
}

/// WDDM 2.4 Hardware Queue entry (`DxgkDdiCreateHwQueue` / `SubmitCommandToHwQueue`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WddmHwQueueEntry {
    pub in_use: bool,
    pub handle: u32,
    pub context_handle: u32,
    pub progress_fence_gpu_va: u64,
    pub last_progress_fence: u64,
    pub last_gp_entry: u64,
    pub submissions: u64,
}

impl WddmHwQueueEntry {
    const fn empty() -> Self {
        Self {
            in_use: false,
            handle: 0,
            context_handle: 0,
            progress_fence_gpu_va: 0,
            last_progress_fence: 0,
            last_gp_entry: 0,
            submissions: 0,
        }
    }
}

/// WDDM 2.0 CPU host aperture page mapping (`DxgkDdiMapCpuHostAperture`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuHostApertureMap {
    pub in_use: bool,
    pub alloc_handle: u32,
    pub aperture_offset_pages: u64,
    pub page_count: u32,
}

impl CpuHostApertureMap {
    const fn empty() -> Self {
        Self {
            in_use: false,
            alloc_handle: 0,
            aperture_offset_pages: 0,
            page_count: 0,
        }
    }
}

/// WDDM segment IDs matching `fill_query_segment4_header`:
/// - Segment 1: System aperture segment
/// - Segment 2: Local VRAM segment
pub const WDDM_SEGMENT_APERTURE: u32 = 1;
pub const WDDM_SEGMENT_VRAM: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WddmDeviceEntry {
    pub in_use: bool,
    pub handle: u32,
    pub flags: u32,
}

impl WddmDeviceEntry {
    const fn empty() -> Self {
        Self {
            in_use: false,
            handle: 0,
            flags: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WddmAllocationDesc {
    pub device_handle: u32,
    pub size: u64,
    pub alignment: u32,
    pub prefer_vram: bool,
    pub width: u32,
    pub height: u32,
    pub pitch: u32,
    pub format: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WddmAllocationEntry {
    pub in_use: bool,
    pub handle: u32,
    pub device_handle: u32,
    pub size: u64,
    pub alignment: u32,
    pub segment_id: u32,
    pub width: u32,
    pub height: u32,
    pub pitch: u32,
    pub format: u32,
}

impl WddmAllocationEntry {
    const fn empty() -> Self {
        Self {
            in_use: false,
            handle: 0,
            device_handle: 0,
            size: 0,
            alignment: 0x1000,
            segment_id: WDDM_SEGMENT_VRAM,
            width: 0,
            height: 0,
            pitch: 0,
            format: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WddmContextEntry {
    pub in_use: bool,
    pub handle: u32,
    pub device_handle: u32,
    pub node_ordinal: u32,
    pub engine_affinity: u32,
    pub last_fence_id: u32,
    pub preempt_fence_id: u32,
}

impl WddmContextEntry {
    const fn empty() -> Self {
        Self {
            in_use: false,
            handle: 0,
            device_handle: 0,
            node_ordinal: 0,
            engine_affinity: 1,
            last_fence_id: 0,
            preempt_fence_id: 0,
        }
    }
}

/// Core WDDM miniport state machine owned per adapter.
pub struct WddmState {
    next_device_handle: u32,
    next_alloc_handle: u32,
    next_context_handle: u32,
    next_process_handle: u32,
    next_hw_queue_handle: u32,
    pub power_state: u32,
    pub interrupt_mask: u32,
    pub paging_ops_built: u64,
    pub page_table_updates: u64,
    pub commands_submitted: u64,
    pub virtual_commands_submitted: u64,
    pub hw_queue_submissions: u64,
    pub preemptions: u64,
    pub interrupts_notified: u64,
    pub dpcs_completed: u64,
    pub last_completed_fence: u32,
    pub last_doorbell_token: u32,
    pub watchdog: RcWatchdog,
    pub sync_timeline: SyncTimeline,
    devices: [WddmDeviceEntry; MAX_WDDM_DEVICES],
    allocations: [WddmAllocationEntry; MAX_WDDM_ALLOCATIONS],
    contexts: [WddmContextEntry; MAX_WDDM_CONTEXTS],
    processes: [VaSpace; MAX_WDDM_PROCESSES],
    hw_queues: [WddmHwQueueEntry; MAX_WDDM_HW_QUEUES],
    host_aperture_maps: [CpuHostApertureMap; MAX_HOST_APERTURE_MAPS],
    pending_fences: [PendingFenceInterrupt; MAX_PENDING_FENCES],
}

impl WddmState {
    pub const fn new() -> Self {
        Self {
            next_device_handle: 0xD000_0001,
            next_alloc_handle: 0xA000_0001,
            next_context_handle: 0xC000_0001,
            next_process_handle: 0xB000_0001,
            next_hw_queue_handle: 0xE000_0001,
            power_state: 1, // PowerDeviceD0
            interrupt_mask: 0,
            paging_ops_built: 0,
            page_table_updates: 0,
            commands_submitted: 0,
            virtual_commands_submitted: 0,
            hw_queue_submissions: 0,
            preemptions: 0,
            interrupts_notified: 0,
            dpcs_completed: 0,
            last_completed_fence: 0,
            last_doorbell_token: 0,
            watchdog: RcWatchdog::new(),
            sync_timeline: SyncTimeline::new(),
            devices: [WddmDeviceEntry::empty(); MAX_WDDM_DEVICES],
            allocations: [WddmAllocationEntry::empty(); MAX_WDDM_ALLOCATIONS],
            contexts: [WddmContextEntry::empty(); MAX_WDDM_CONTEXTS],
            processes: [VaSpace::empty(); MAX_WDDM_PROCESSES],
            hw_queues: [WddmHwQueueEntry::empty(); MAX_WDDM_HW_QUEUES],
            host_aperture_maps: [CpuHostApertureMap::empty(); MAX_HOST_APERTURE_MAPS],
            pending_fences: [PendingFenceInterrupt::empty(); MAX_PENDING_FENCES],
        }
    }

    /// Initializes a zero-filled `WddmState` in-place with zero stack allocation.
    pub fn init_zeroed(&mut self) {
        self.next_device_handle = 0xD000_0001;
        self.next_alloc_handle = 0xA000_0001;
        self.next_context_handle = 0xC000_0001;
        self.next_process_handle = 0xB000_0001;
        self.next_hw_queue_handle = 0xE000_0001;
        self.power_state = 1; // D0
        self.watchdog = RcWatchdog::new();
        self.sync_timeline = SyncTimeline::new();
    }

    #[inline(never)]
    pub fn create_device(&mut self, flags: u32) -> Result<u32, NvStatus> {
        let slot = self
            .devices
            .iter_mut()
            .find(|d| !d.in_use)
            .ok_or(NvStatus::INSUFFICIENT_RESOURCES)?;
        let handle = self.next_device_handle;
        self.next_device_handle = self.next_device_handle.wrapping_add(1);
        *slot = WddmDeviceEntry {
            in_use: true,
            handle,
            flags,
        };
        Ok(handle)
    }

    #[inline(never)]
    pub fn destroy_device(&mut self, device_handle: u32) -> NvStatus {
        let Some(dev) = self
            .devices
            .iter_mut()
            .find(|d| d.in_use && d.handle == device_handle)
        else {
            return NvStatus::OBJECT_NOT_FOUND;
        };
        *dev = WddmDeviceEntry::empty();
        for a in &mut self.allocations {
            if a.in_use && a.device_handle == device_handle {
                *a = WddmAllocationEntry::empty();
            }
        }
        for c in &mut self.contexts {
            if c.in_use && c.device_handle == device_handle {
                *c = WddmContextEntry::empty();
            }
        }
        NvStatus::OK
    }

    #[inline(never)]
    pub fn create_allocation(
        &mut self,
        desc: &WddmAllocationDesc,
    ) -> Result<WddmAllocationEntry, NvStatus> {
        if desc.device_handle != 0
            && !self
                .devices
                .iter()
                .any(|d| d.in_use && d.handle == desc.device_handle)
        {
            return Err(NvStatus::INVALID_CLIENT);
        }
        let handle = self.next_alloc_handle;
        self.next_alloc_handle = self.next_alloc_handle.wrapping_add(1);
        let align = desc.alignment.max(0x1000);
        let aligned_size =
            (desc.size.max(0x1000).saturating_add(u64::from(align) - 1)) & !(u64::from(align) - 1);
        let entry = WddmAllocationEntry {
            in_use: true,
            handle,
            device_handle: desc.device_handle,
            size: aligned_size,
            alignment: align,
            segment_id: if desc.prefer_vram {
                WDDM_SEGMENT_VRAM
            } else {
                WDDM_SEGMENT_APERTURE
            },
            width: desc.width,
            height: desc.height,
            pitch: desc.pitch,
            format: desc.format,
        };
        if let Some(slot) = self.allocations.iter_mut().find(|a| !a.in_use) {
            *slot = entry;
        }
        Ok(entry)
    }

    #[inline(never)]
    pub fn describe_allocation(&self, alloc_handle: u32) -> Option<WddmAllocationEntry> {
        self.allocations
            .iter()
            .find(|a| a.in_use && a.handle == alloc_handle)
            .copied()
    }

    #[inline(never)]
    pub fn destroy_allocation(&mut self, alloc_handle: u32) -> NvStatus {
        for a in &mut self.allocations {
            if a.in_use && a.handle == alloc_handle {
                *a = WddmAllocationEntry::empty();
                return NvStatus::OK;
            }
        }
        NvStatus::OBJECT_NOT_FOUND
    }

    #[inline(never)]
    pub fn create_context(
        &mut self,
        device_handle: u32,
        node_ordinal: u32,
        engine_affinity: u32,
    ) -> Result<u32, NvStatus> {
        if !self
            .devices
            .iter()
            .any(|d| d.in_use && d.handle == device_handle)
        {
            return Err(NvStatus::INVALID_CLIENT);
        }
        let slot = self
            .contexts
            .iter_mut()
            .find(|c| !c.in_use)
            .ok_or(NvStatus::INSUFFICIENT_RESOURCES)?;
        let handle = self.next_context_handle;
        self.next_context_handle = self.next_context_handle.wrapping_add(1);
        *slot = WddmContextEntry {
            in_use: true,
            handle,
            device_handle,
            node_ordinal,
            engine_affinity: engine_affinity.max(1),
            last_fence_id: 0,
            preempt_fence_id: 0,
        };
        Ok(handle)
    }

    #[inline(never)]
    pub fn destroy_context(&mut self, context_handle: u32) -> NvStatus {
        for c in &mut self.contexts {
            if c.in_use && c.handle == context_handle {
                *c = WddmContextEntry::empty();
                return NvStatus::OK;
            }
        }
        NvStatus::OBJECT_NOT_FOUND
    }

    /// The poller checks this while holding the adapter state lock before
    /// creating or reusing a hardware channel for an accepted packet.
    pub fn context_is_live(&self, context_handle: u32) -> bool {
        self.contexts
            .iter()
            .any(|c| c.in_use && c.handle == context_handle)
    }

    #[inline(never)]
    pub fn record_paging_op(&mut self) {
        self.paging_ops_built = self.paging_ops_built.saturating_add(1);
    }

    #[inline(never)]
    pub fn submit_command(
        &mut self,
        context_handle: u32,
        fence_id: u32,
        is_virtual: bool,
    ) -> NvStatus {
        if let Some(ctx) = self
            .contexts
            .iter_mut()
            .find(|c| c.in_use && c.handle == context_handle)
        {
            ctx.last_fence_id = fence_id;
        }
        if is_virtual {
            self.virtual_commands_submitted = self.virtual_commands_submitted.saturating_add(1);
        } else {
            self.commands_submitted = self.commands_submitted.saturating_add(1);
        }
        NvStatus::OK
    }

    #[inline(never)]
    pub fn preempt_command(&mut self, _preempt_fence_id: u32) -> NvStatus {
        self.preemptions = self.preemptions.saturating_add(1);
        NvStatus::OK
    }

    #[inline(never)]
    pub fn control_interrupt(&mut self, interrupt_type: u32, enable: bool) -> NvStatus {
        let bit = 1u32.checked_shl(interrupt_type & 31).unwrap_or(0);
        if enable {
            self.interrupt_mask |= bit;
        } else {
            self.interrupt_mask &= !bit;
        }
        NvStatus::OK
    }

    #[inline(never)]
    pub fn set_power_state(&mut self, device_power_state: u32) -> NvStatus {
        // Windows DEVICE_POWER_STATE: PowerDeviceD0=1 .. PowerDeviceD3=4
        if !(1..=4).contains(&device_power_state) {
            return NvStatus::INVALID_ARGUMENT;
        }
        self.power_state = device_power_state;
        NvStatus::OK
    }

    /// Creates a WDDM 2.0 per-process GPU `VaSpace` (`DxgkDdiCreateProcess`).
    #[inline(never)]
    pub fn create_process(&mut self, family: ArchFamily) -> Result<u32, NvStatus> {
        let slot = self
            .processes
            .iter_mut()
            .find(|p| !p.in_use)
            .ok_or(NvStatus::INSUFFICIENT_RESOURCES)?;
        let handle = self.next_process_handle;
        self.next_process_handle = self.next_process_handle.wrapping_add(1);
        *slot = VaSpace::empty();
        slot.in_use = true;
        slot.process_handle = handle;
        slot.arch = Architecture::from_arch_family(family);
        Ok(handle)
    }

    /// Destroys a WDDM 2.0 process `VaSpace` (`DxgkDdiDestroyProcess`).
    #[inline(never)]
    pub fn destroy_process(&mut self, process_handle: u32) -> NvStatus {
        for p in &mut self.processes {
            if p.in_use && p.process_handle == process_handle {
                *p = VaSpace::empty();
                return NvStatus::OK;
            }
        }
        NvStatus::OBJECT_NOT_FOUND
    }

    /// Returns root PDB byte size for `family` (`DxgkDdiGetRootPageTableSize`).
    pub const fn get_root_page_table_size(family: ArchFamily) -> u32 {
        match Architecture::from_arch_family(family).capability().format {
            1 | 2 => 0x1000,
            _ => 0x2000,
        }
    }

    /// Binds a root page directory base (`DxgkDdiSetRootPageTable`) and invalidates TLB.
    #[inline(never)]
    pub fn set_root_page_table(
        &mut self,
        process_handle: u32,
        pdb_pa: u64,
        aperture: Aperture,
        mmio: Option<&mut impl MmioAccess>,
    ) -> NvStatus {
        let Some(p) = self
            .processes
            .iter_mut()
            .find(|p| p.in_use && p.process_handle == process_handle)
        else {
            return NvStatus::OBJECT_NOT_FOUND;
        };
        if p.set_root_page_table(pdb_pa, aperture).is_err() {
            return NvStatus::INVALID_ARGUMENT;
        }
        if let Some(io) = mmio {
            mmu::invalidate_tlb(io, pdb_pa, aperture);
        }
        NvStatus::OK
    }

    /// Executes a `DxgkDdiBuildPagingBuffer` operation (`UpdatePageTable`, `TransferVirtual`, etc.),
    /// programming real GMMU PTEs into `pte_out` when mapping GPU virtual pages.
    #[inline(never)]
    pub fn build_paging_op(
        &mut self,
        op: u32,
        process_handle: u32,
        phys_base: u64,
        num_pages: usize,
        aperture: Aperture,
        pte_out: Option<&mut [u64]>,
    ) -> Result<u64, NvStatus> {
        self.paging_ops_built = self.paging_ops_built.saturating_add(1);
        if op == PAGING_OP_UPDATE_PAGE_TABLE && num_pages > 0 {
            let p = self
                .processes
                .iter_mut()
                .find(|p| p.in_use && p.process_handle == process_handle)
                .ok_or(NvStatus::OBJECT_NOT_FOUND)?;
            let va = p
                .map_range(phys_base, num_pages, K4, aperture, pte_out)
                .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
            self.page_table_updates = self.page_table_updates.saturating_add(1);
            return Ok(va);
        }
        Ok(0)
    }

    /// Maps an allocation into the CPU host aperture (`DxgkDdiMapCpuHostAperture`).
    #[inline(never)]
    pub fn map_cpu_host_aperture(
        &mut self,
        alloc_handle: u32,
        aperture_offset_pages: u64,
        page_count: u32,
    ) -> NvStatus {
        let Some(slot) = self.host_aperture_maps.iter_mut().find(|m| !m.in_use) else {
            return NvStatus::INSUFFICIENT_RESOURCES;
        };
        *slot = CpuHostApertureMap {
            in_use: true,
            alloc_handle,
            aperture_offset_pages,
            page_count,
        };
        NvStatus::OK
    }

    /// Unmaps a CPU host aperture range (`DxgkDdiUnmapCpuHostAperture`).
    #[inline(never)]
    pub fn unmap_cpu_host_aperture(&mut self, aperture_offset_pages: u64) -> NvStatus {
        for m in &mut self.host_aperture_maps {
            if m.in_use && m.aperture_offset_pages == aperture_offset_pages {
                *m = CpuHostApertureMap::empty();
                return NvStatus::OK;
            }
        }
        NvStatus::OBJECT_NOT_FOUND
    }

    /// Creates a WDDM 2.4 Hardware Queue (`DxgkDdiCreateHwQueue`).
    #[inline(never)]
    pub fn create_hw_queue(
        &mut self,
        context_handle: u32,
        progress_fence_gpu_va: u64,
    ) -> Result<u32, NvStatus> {
        let slot = self
            .hw_queues
            .iter_mut()
            .find(|q| !q.in_use)
            .ok_or(NvStatus::INSUFFICIENT_RESOURCES)?;
        let handle = self.next_hw_queue_handle;
        self.next_hw_queue_handle = self.next_hw_queue_handle.wrapping_add(1);
        *slot = WddmHwQueueEntry {
            in_use: true,
            handle,
            context_handle,
            progress_fence_gpu_va,
            last_progress_fence: 0,
            last_gp_entry: 0,
            submissions: 0,
        };
        Ok(handle)
    }

    /// Destroys a WDDM 2.4 Hardware Queue (`DxgkDdiDestroyHwQueue`).
    #[inline(never)]
    pub fn destroy_hw_queue(&mut self, hw_queue_handle: u32) -> NvStatus {
        for q in &mut self.hw_queues {
            if q.in_use && q.handle == hw_queue_handle {
                *q = WddmHwQueueEntry::empty();
                return NvStatus::OK;
            }
        }
        NvStatus::OBJECT_NOT_FOUND
    }

    fn enqueue_pending_fence(&mut self, ev: PendingFenceInterrupt) {
        if let Some(slot) = self.pending_fences.iter_mut().find(|f| !f.valid) {
            *slot = ev;
        }
    }

    /// Submits a virtual command buffer or HwQueue command buffer, encoding a real GPFIFO
    /// `GpEntry`, ringing the BAR0 channel doorbell, and queueing an interrupt fence completion.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn submit_gpfifo_work(
        &mut self,
        family: ArchFamily,
        context_or_queue: u32,
        node_ordinal: u32,
        dma_va: u64,
        dma_bytes: u32,
        fence_id: u32,
        monitored_value: u64,
        is_hw_queue: bool,
        mmio: Option<&mut impl MmioAccess>,
    ) -> Result<u64, NvStatus> {
        let seg_base = dma_va & !((1u64 << 40) - 1);
        let fmt = HostFormat::for_family(family, seg_base);
        let entry = if dma_va != 0 && dma_bytes >= 4 {
            GpEntry::encode(fmt, dma_va, dma_bytes, false)
                .map_err(|_| NvStatus::INVALID_ARGUMENT)?
        } else {
            GpEntry::NOP
        };

        if is_hw_queue {
            if let Some(q) = self
                .hw_queues
                .iter_mut()
                .find(|q| q.in_use && q.handle == context_or_queue)
            {
                q.last_gp_entry = entry.0;
                q.last_progress_fence = monitored_value;
                q.submissions = q.submissions.saturating_add(1);
            }
            self.hw_queue_submissions = self.hw_queue_submissions.saturating_add(1);
        } else {
            let _ = self.submit_command(context_or_queue, fence_id, true);
        }

        if let Some(io) = mmio {
            self.last_doorbell_token = fifo::ring_channel_doorbell(
                io,
                (node_ordinal & 0xffff) as u16,
                (context_or_queue & 0x0fff) as u16,
            );
        }

        self.enqueue_pending_fence(PendingFenceInterrupt {
            valid: true,
            node_ordinal,
            fence_id,
            monitored_value,
            is_hw_queue,
        });
        Ok(entry.0)
    }

    /// Signals a monitored fence value (`DxgkDdiSignalMonitoredFence`), advancing `SyncTimeline`.
    #[inline(never)]
    pub fn signal_monitored_fence(&mut self, value: u64) -> usize {
        let mut signaled = [0u64; 16];
        let count = self.sync_timeline.advance(value, &mut signaled);
        self.enqueue_pending_fence(PendingFenceInterrupt {
            valid: true,
            node_ordinal: 0,
            fence_id: value as u32,
            monitored_value: value,
            is_hw_queue: true,
        });
        count
    }

    /// Pops the next pending fence interrupt for `DxgkDdiInterruptRoutine` -> `DxgkCbNotifyInterrupt`.
    #[inline(never)]
    pub fn take_pending_interrupt(&mut self) -> Option<PendingFenceInterrupt> {
        for slot in &mut self.pending_fences {
            if slot.valid {
                let ev = *slot;
                *slot = PendingFenceInterrupt::empty();
                self.interrupts_notified = self.interrupts_notified.saturating_add(1);
                if ev.fence_id != 0 {
                    self.last_completed_fence = ev.fence_id;
                }
                return Some(ev);
            }
        }
        None
    }

    /// Records a `DxgkDdiDpcRoutine` -> `DxgkCbNotifyDpc` completion pass.
    #[inline(never)]
    pub fn record_dpc_completed(&mut self) {
        self.dpcs_completed = self.dpcs_completed.saturating_add(1);
    }

    /// Handles `DxgkDdiResetFromTimeout` (TDR reset): clears stalled fences and marks TDR active.
    #[inline(never)]
    pub fn reset_from_timeout(&mut self) -> NvStatus {
        self.watchdog.begin_tdr_reset();
        for f in &mut self.pending_fences {
            *f = PendingFenceInterrupt::empty();
        }
        NvStatus::OK
    }

    /// Handles `DxgkDdiRestartFromTimeout` (TDR recovery complete).
    #[inline(never)]
    pub fn restart_from_timeout(&mut self) -> NvStatus {
        self.watchdog.complete_tdr_restart();
        NvStatus::OK
    }
}

impl Default for WddmState {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preemption_request_preserves_last_completed_fence() {
        let mut st = WddmState::new();
        st.last_completed_fence = 43;

        assert_eq!(st.preempt_command(44), NvStatus::OK);
        assert_eq!(st.preemptions, 1);
        assert_eq!(st.last_completed_fence, 43);
    }

    #[test]
    fn virtual_submission_advances_fence_only_on_completion() {
        let mut st = WddmState::new();
        let device = st.create_device(0).unwrap();
        let context = st.create_context(device, 0, 1).unwrap();

        assert_eq!(st.submit_command(context, 42, true), NvStatus::OK);
        assert_eq!(st.virtual_commands_submitted, 1);
        assert_eq!(st.last_completed_fence, 0);

        st.enqueue_pending_fence(PendingFenceInterrupt {
            valid: true,
            node_ordinal: 0,
            fence_id: 42,
            monitored_value: 0,
            is_hw_queue: false,
        });
        assert_eq!(st.take_pending_interrupt().unwrap().fence_id, 42);
        assert_eq!(st.last_completed_fence, 42);
    }

    #[test]
    fn wddm_device_alloc_context_paging_submit_interrupt_lifecycle() {
        let mut st = WddmState::new();
        let dev = st.create_device(0).unwrap();
        let alloc = st
            .create_allocation(&WddmAllocationDesc {
                device_handle: dev,
                size: 0x1_2345,
                alignment: 0x10000,
                prefer_vram: true,
                width: 1920,
                height: 1080,
                pitch: 7680,
                format: 21,
            })
            .unwrap();
        assert_eq!(alloc.size, 0x2_0000);
        assert_eq!(alloc.segment_id, WDDM_SEGMENT_VRAM);
        assert_eq!(st.describe_allocation(alloc.handle), Some(alloc));

        let ctx = st.create_context(dev, 0, 1).unwrap();
        st.record_paging_op();
        assert_eq!(st.submit_command(ctx, 42, false), NvStatus::OK);
        assert_eq!(st.submit_command(ctx, 43, true), NvStatus::OK);
        assert_eq!(st.preempt_command(44), NvStatus::OK);
        assert_eq!(st.commands_submitted, 1);
        assert_eq!(st.virtual_commands_submitted, 1);
        assert_eq!(st.preemptions, 1);
        assert_eq!(st.last_completed_fence, 0);

        assert_eq!(st.control_interrupt(1, true), NvStatus::OK);
        assert_eq!(st.interrupt_mask, 1 << 1);
        assert_eq!(st.control_interrupt(1, false), NvStatus::OK);
        assert_eq!(st.interrupt_mask, 0);

        assert_eq!(st.set_power_state(4), NvStatus::OK); // D3
        assert_eq!(st.set_power_state(1), NvStatus::OK); // D0
        assert_eq!(st.set_power_state(9), NvStatus::INVALID_ARGUMENT);

        assert_eq!(st.destroy_context(ctx), NvStatus::OK);
        assert_eq!(st.destroy_allocation(alloc.handle), NvStatus::OK);
        assert_eq!(st.destroy_device(dev), NvStatus::OK);
        assert_eq!(st.describe_allocation(alloc.handle), None);
    }

    #[test]
    fn wave9_end_to_end_vaspace_gmmu_v3_paging_gpfifo_isr_dpc_and_tdr() {
        use crate::fifo::NV_USERMODE_NOTIFY_CHANNEL_PENDING;
        use crate::mmu::{decode_pte, NV_PFB_PRI_MMU_INVALIDATE, NV_PFB_PRI_MMU_INVALIDATE_PDB};

        struct MockBar0 {
            tlb_pdb: u32,
            tlb_inv: u32,
            doorbell: u32,
        }
        impl MmioAccess for MockBar0 {
            fn read32(&self, _offset: u32) -> u32 {
                0
            }
            fn write32(&mut self, offset: u32, value: u32) {
                match offset {
                    NV_PFB_PRI_MMU_INVALIDATE_PDB => self.tlb_pdb = value,
                    NV_PFB_PRI_MMU_INVALIDATE => self.tlb_inv = value,
                    NV_USERMODE_NOTIFY_CHANNEL_PENDING => self.doorbell = value,
                    _ => {}
                }
            }
        }

        let mut bar0 = MockBar0 {
            tlb_pdb: 0,
            tlb_inv: 0,
            doorbell: 0,
        };
        let mut st = WddmState::new();

        // 1. Process VASpace creation & root page table bind (GB202 Blackwell2 -> Ver3 8 KiB PDB)
        assert_eq!(
            WddmState::get_root_page_table_size(ArchFamily::Blackwell2),
            0x2000
        );
        let proc_h = st.create_process(ArchFamily::Blackwell2).unwrap();
        assert_eq!(
            st.set_root_page_table(
                proc_h,
                0x0010_0000,
                Aperture::SystemCoherent,
                Some(&mut bar0)
            ),
            NvStatus::OK
        );
        assert_ne!(bar0.tlb_pdb, 0);
        assert_ne!(bar0.tlb_inv, 0);

        // 2. Device + VRAM allocation + CPU host aperture map/unmap
        let dev = st.create_device(0).unwrap();
        let alloc = st
            .create_allocation(&WddmAllocationDesc {
                device_handle: dev,
                size: 0x4000,
                alignment: 0x1000,
                prefer_vram: true,
                width: 64,
                height: 64,
                pitch: 256,
                format: 21,
            })
            .unwrap();
        assert_eq!(
            st.map_cpu_host_aperture(alloc.handle, 0x10, 4),
            NvStatus::OK
        );

        // 3. BuildPagingBuffer(UpdatePageTable) -> GMMU Ver3 PTE programming
        let mut ptes = [0u64; 4];
        let gpu_va = st
            .build_paging_op(
                PAGING_OP_UPDATE_PAGE_TABLE,
                proc_h,
                0x0080_0000,
                4,
                Aperture::Video,
                Some(&mut ptes),
            )
            .unwrap();
        assert_eq!(gpu_va, 0x0000_0001_0000_0000);
        assert_eq!(st.page_table_updates, 1);
        for (i, &bits) in ptes.iter().enumerate() {
            let pte = decode_pte(Architecture::Blackwell, bits, K4).unwrap();
            assert_eq!(pte.address, 0x0080_0000 + (i as u64) * K4);
        }

        // 4. Context + HwQueue + SubmitCommandVirtual & SubmitCommandToHwQueue doorbell kick
        let ctx = st.create_context(dev, 1, 1).unwrap();
        let hwq = st.create_hw_queue(ctx, gpu_va).unwrap();
        let gp_virt = st
            .submit_gpfifo_work(
                ArchFamily::Blackwell2,
                ctx,
                1,
                gpu_va,
                0x100,
                77,
                0,
                false,
                Some(&mut bar0),
            )
            .unwrap();
        assert_ne!(gp_virt, 0);
        assert_eq!(bar0.doorbell, (1 << 16) | (ctx & 0x0fff));

        assert!(!st.sync_timeline.register_waiter(100, 0xBEEF).unwrap());
        let gp_hwq = st
            .submit_gpfifo_work(
                ArchFamily::Blackwell2,
                hwq,
                2,
                gpu_va,
                0x200,
                0,
                100,
                true,
                Some(&mut bar0),
            )
            .unwrap();
        assert_ne!(gp_hwq, 0);
        assert_eq!(st.signal_monitored_fence(100), 1);

        // 5. ISR/DPC fence delivery
        let ev1 = st.take_pending_interrupt().unwrap();
        assert_eq!(ev1.fence_id, 77);
        let ev2 = st.take_pending_interrupt().unwrap();
        assert!(ev2.is_hw_queue);
        assert_eq!(ev2.monitored_value, 100);
        st.record_dpc_completed();
        assert_eq!(st.dpcs_completed, 1);

        // 6. TDR ResetFromTimeout -> RestartFromTimeout
        assert_eq!(st.reset_from_timeout(), NvStatus::OK);
        assert!(st.watchdog.tdr_in_progress);
        assert_eq!(st.take_pending_interrupt(), None);
        assert_eq!(st.restart_from_timeout(), NvStatus::OK);
        assert!(!st.watchdog.tdr_in_progress);

        assert_eq!(st.unmap_cpu_host_aperture(0x10), NvStatus::OK);
        assert_eq!(st.destroy_hw_queue(hwq), NvStatus::OK);
        assert_eq!(st.destroy_process(proc_h), NvStatus::OK);
    }
}
