//! WDDM 3.3 display miniport DDI (`displib!DxgkInitialize` + `DRIVER_INITIALIZATION_DATA` + `DxgkDdi*`).
//!
//! All 56 wired `DRIVER_INITIALIZATION_DATA` callback offsets (`0x608` B, `Version = 0x11007`) and
//! `DxgkInitialize` IOCTL handshakes are verified via REA (`[A]`) against `621.47` `nvlddmkm.sys`
//! (`DriverEntry` `0x1461f00b0`, `0x1461f2e10`, `0x1461f3f70`, `displib!DxgkInitialize` `0x1400e2b1c`).

use crate::admin::{
    begin_admin_stop, clear_active_adapter_ctx, destroy_admin_device, ensure_admin_device_created,
    hook_major_functions, set_active_adapter_ctx,
};
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

static LIVE_ADAPTER_COUNT: AtomicU32 = AtomicU32::new(0);

pub(crate) struct GspLockGuard<'a> {
    lock: &'a AtomicU32,
}
impl<'a> GspLockGuard<'a> {
    /// Completion polling must keep advancing while teardown owns this lock.
    #[inline]
    pub(crate) fn try_acquire(lock: &'a AtomicU32) -> Option<Self> {
        lock.compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
            .ok()
            .map(|_| Self { lock })
    }

    #[inline(never)]
    pub(crate) fn acquire(lock: &'a AtomicU32) -> Self {
        let mut spins = 0u32;
        while lock
            .compare_exchange_weak(0, 1, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            spins = spins.wrapping_add(1);
            if (spins & 0x3f) == 0 {
                let interval: i64 = -1_000; // 100 us yield at PASSIVE_LEVEL
                unsafe { KeDelayExecutionThread(0, 0, &interval) };
            } else {
                unsafe { crate::nt::KeStallExecutionProcessor(5) };
            }
        }
        Self { lock }
    }
}
impl Drop for GspLockGuard<'_> {
    fn drop(&mut self) {
        self.lock.store(0, Ordering::Release);
    }
}
use crate::gsp_session::{GspRuntimeSession, GspStartError};
use crate::hw_exec::{HwExecManager, D3D_PRIMARY_MAX_GP_ENTRIES, D3D_SECONDARY_MAX_GP_ENTRIES};
use crate::klog;
use crate::nt::{
    CmResourceList, DbgPrintEx, DeviceObject, DriverObject, ExAllocatePool2, ExFreePoolWithTag,
    FileObject, Handle, IoBuildDeviceIoControlRequest, IoGetDeviceObjectPointer, IoStatusBlock,
    IofCallDriver, KEvent, KeDelayExecutionThread, KeInitializeEvent, KeQueryUnbiasedInterruptTime,
    KeWaitForSingleObject, MmGetPhysicalAddress, NtStatusRaw, ObfDereferenceObject,
    ObjectAttributes, PsCreateSystemThread, PsTerminateSystemThread, Pvoid, RtlInitUnicodeString,
    UnicodeString, ZwClose, ZwWaitForSingleObject, DPFLTR_ERROR_LEVEL, DPFLTR_IHVVIDEO_ID,
    NVWIN_POOL_TAG, OBJ_KERNEL_HANDLE, POOL_FLAG_NON_PAGED,
};
use crate::pci::{extract_all_bars_from_cm_resource_list, try_function_level_reset, MappedBar0};
use crate::sync::SpinLock;
use core::ffi::c_void;
use core::mem::{offset_of, size_of};
use nv_win_abi::wddm::{
    is_supported_dxgk_interface_version, QueryAdapterInfoType,
    DRIVER_INITIALIZATION_DATA_SIZE_WDDM3_3, DXGKDDI_INTERFACE_VERSION_WDDM2_0,
    IOCTL_DXGK_INITIALIZE_V1, IOCTL_DXGK_INITIALIZE_V2, UMDRIVERPRIVATE_COMPACT_SIZE,
    UMDRIVERPRIVATE_SIZE_582, UMDRIVERPRIVATE_SIZE_621,
};
use nv_win_abi::NtStatus;
use nv_win_core::gpu::chip_arch::ArchFamily;
use nv_win_core::gpu::display::{DisplayEngine, DisplayMode};
use nv_win_core::gpu::{GpuAdapter, MmioAccess, PciConfigIdentity};
use nv_win_core::mmu::{
    encode_dual_pde0_v3, encode_pde_v3, encode_pte_v3_with_kind, Aperture, Protection, Pte,
    V3_PDE_INVALID,
};
use nv_win_core::rmapi::{
    dispatch_escape, fill_driver_caps_baseline, fill_gpu_mmu_caps, fill_node_metadata,
    fill_page_table_level_desc, fill_query_segment4_header, fill_segment_descriptor4, RmServer,
};
use nv_win_core::wddm_state::{WddmAllocationDesc, WddmState, MAX_WDDM_CONTEXTS};

/// Kernel `dxgkrnl!DxgkInitialize` entry function returned by `\Device\DxgKrnl`
/// internal IOCTL `0x00230047` (or fallback `0x0023003F`).
type DxgkInitializeFn = unsafe extern "system" fn(
    *mut DriverObject,
    *const UnicodeString,
    *mut DriverInitializationData,
) -> NtStatusRaw;

/// WDK `DXGK_DEVICE_INFO` (`0x50` B) returned by `DxgkCbGetDeviceInformation` (`DXGKRNL_INTERFACE+0x18`).
#[repr(C)]
pub struct DxgkDeviceInfo {
    pub miniport_device_context: Pvoid,
    pub physical_device_object: *mut DeviceObject,
    pub device_registry_path: UnicodeString,
    pub translated_resource_list: *const CmResourceList,
    pub system_memory_size: u64,
    pub highest_physical_address: u64,
    pub agp_aperture_base: u64,
    pub agp_aperture_size: usize,
    pub docking_state: u32,
    pub _pad: u32,
}

/// x64 WDK `DXGKARGCB_NOTIFY_INTERRUPT_DATA` (`d3dkmddi.h`, WDK 10.0.26100.0).
/// The 64-byte union starts at `+0x08`. Field names in its prefix describe `DmaCompleted`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DxgkArgCbNotifyInterruptData {
    /// `DXGK_INTERRUPT_TYPE`: 1 = `DMA_COMPLETED`, 11 = `MONITORED_FENCE_SIGNALED`.
    pub interrupt_type: u32,
    pub _pad0: u32,
    pub submission_fence_id: u32,
    pub node_ordinal: u32,
    pub engine_ordinal: u32,
    union_word_3: u32,
    union_tail: [u64; 6],
    flags: u32,
    _pad1: u32,
}

const _: () = {
    assert!(offset_of!(DxgkArgCbNotifyInterruptData, interrupt_type) == 0x00);
    assert!(offset_of!(DxgkArgCbNotifyInterruptData, submission_fence_id) == 0x08);
    assert!(offset_of!(DxgkArgCbNotifyInterruptData, node_ordinal) == 0x0c);
    assert!(offset_of!(DxgkArgCbNotifyInterruptData, engine_ordinal) == 0x10);
    assert!(offset_of!(DxgkArgCbNotifyInterruptData, union_word_3) == 0x14);
    assert!(offset_of!(DxgkArgCbNotifyInterruptData, union_tail) == 0x18);
    assert!(offset_of!(DxgkArgCbNotifyInterruptData, flags) == 0x48);
    assert!(size_of::<DxgkArgCbNotifyInterruptData>() == 0x50);
};

impl DxgkArgCbNotifyInterruptData {
    const fn from_union_prefix(interrupt_type: u32, words: [u32; 4]) -> Self {
        let [submission_fence_id, node_ordinal, engine_ordinal, union_word_3] = words;
        Self {
            interrupt_type,
            _pad0: 0,
            submission_fence_id,
            node_ordinal,
            engine_ordinal,
            union_word_3,
            union_tail: [0; 6],
            flags: 0,
            _pad1: 0,
        }
    }

    const fn dma_completed(fence_id: u32, node_ordinal: u32, engine_ordinal: u32) -> Self {
        Self::from_union_prefix(1, [fence_id, node_ordinal, engine_ordinal, 0])
    }

    const fn dma_preempted(
        preemption_fence_id: u32,
        last_completed_fence_id: u32,
        node_ordinal: u32,
        engine_ordinal: u32,
    ) -> Self {
        Self::from_union_prefix(
            2,
            [
                preemption_fence_id,
                last_completed_fence_id,
                node_ordinal,
                engine_ordinal,
            ],
        )
    }

    const fn monitored_fence_signaled(node_ordinal: u32, engine_ordinal: u32) -> Self {
        Self::from_union_prefix(11, [node_ordinal, engine_ordinal, 0, 0])
    }
}

/// Exact x64 WDDM `DXGKRNL_INTERFACE` (`dispmprt.h`) passed as arg 3 to `DxgkDdiStartDevice`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DxgkInterface {
    pub size: u32,
    pub version: u32,
    pub device_handle: Handle,
    /// `+0x10`: `DxgkCbEvalAcpiMethod`
    pub dxgk_cb_eval_acpi_method: Pvoid,
    /// `+0x18`: `DxgkCbGetDeviceInformation`
    pub dxgk_cb_get_device_information:
        Option<unsafe extern "system" fn(Handle, *mut DxgkDeviceInfo) -> NtStatusRaw>,
    /// `+0x20`: `DxgkCbIndicateChildStatus`
    pub dxgk_cb_indicate_child_status: Pvoid,
    /// `+0x28`: `DxgkCbMapMemory`
    pub dxgk_cb_map_memory: Pvoid,
    /// `+0x30`: `DxgkCbQueueDpc`
    pub dxgk_cb_queue_dpc: Option<unsafe extern "system" fn(Handle) -> u8>,
    /// `+0x38`: `DxgkCbQueryServices`
    pub dxgk_cb_query_services: Pvoid,
    /// `+0x40`: `DxgkCbReadDeviceSpace`
    pub dxgk_cb_read_device_space: Pvoid,
    /// `+0x48`: `DxgkCbSynchronizeExecution`
    pub dxgk_cb_synchronize_execution: Option<
        unsafe extern "system" fn(
            Handle,
            unsafe extern "system" fn(Pvoid) -> u8,
            Pvoid,
            u32,
            *mut u8,
        ) -> NtStatusRaw,
    >,
    /// `+0x50`: `DxgkCbUnmapMemory`
    pub dxgk_cb_unmap_memory: Pvoid,
    /// `+0x58`: `DxgkCbWriteDeviceSpace`
    pub dxgk_cb_write_device_space: Pvoid,
    /// `+0x60`: `DxgkCbIsDevicePresent`
    pub dxgk_cb_is_device_present: Pvoid,
    /// `+0x68..+0x78`: `GetHandleData`, `GetHandleParent`, `EnumHandleChildren`
    pub _reserved_68_80: [Pvoid; 3],
    /// `+0x80`: `DxgkCbNotifyInterrupt`
    pub dxgk_cb_notify_interrupt:
        Option<unsafe extern "system" fn(Handle, *const DxgkArgCbNotifyInterruptData)>,
    /// `+0x88`: `DxgkCbNotifyDpc`
    pub dxgk_cb_notify_dpc: Option<unsafe extern "system" fn(Handle)>,
    /// `+0x90`: `DxgkCbQueryVidPnInterface`
    pub dxgk_cb_query_vid_pn_interface: Pvoid,
    /// `+0x98`: `DxgkCbQueryMonitorInterface`
    pub dxgk_cb_query_monitor_interface: Pvoid,
}

const _: () = {
    assert!(offset_of!(DxgkInterface, device_handle) == 0x08);
    assert!(offset_of!(DxgkInterface, dxgk_cb_get_device_information) == 0x18);
    assert!(offset_of!(DxgkInterface, dxgk_cb_queue_dpc) == 0x30);
    assert!(offset_of!(DxgkInterface, dxgk_cb_synchronize_execution) == 0x48);
    assert!(offset_of!(DxgkInterface, dxgk_cb_notify_interrupt) == 0x80);
    assert!(offset_of!(DxgkInterface, dxgk_cb_notify_dpc) == 0x88);
    assert!(offset_of!(DxgkInterface, dxgk_cb_query_vid_pn_interface) == 0x90);
};

impl DxgkInterface {
    pub const fn empty() -> Self {
        Self {
            size: 0,
            version: 0,
            device_handle: core::ptr::null_mut(),
            dxgk_cb_eval_acpi_method: core::ptr::null_mut(),
            dxgk_cb_get_device_information: None,
            dxgk_cb_indicate_child_status: core::ptr::null_mut(),
            dxgk_cb_map_memory: core::ptr::null_mut(),
            dxgk_cb_queue_dpc: None,
            dxgk_cb_query_services: core::ptr::null_mut(),
            dxgk_cb_read_device_space: core::ptr::null_mut(),
            dxgk_cb_synchronize_execution: None,
            dxgk_cb_unmap_memory: core::ptr::null_mut(),
            dxgk_cb_write_device_space: core::ptr::null_mut(),
            dxgk_cb_is_device_present: core::ptr::null_mut(),
            _reserved_68_80: [core::ptr::null_mut(); 3],
            dxgk_cb_notify_interrupt: None,
            dxgk_cb_notify_dpc: None,
            dxgk_cb_query_vid_pn_interface: core::ptr::null_mut(),
            dxgk_cb_query_monitor_interface: core::ptr::null_mut(),
        }
    }
}

/// Deferred D3D12 GPU submission handed from `DxgkDdiSubmitCommandVirtual` (PASSIVE_LEVEL)
/// to `hw_completion_poller` (PASSIVE_LEVEL) to keep hardware submission and
/// completion ordered per node without blocking the WDDM caller.
// WDDM requires this many DMA queue entries to be preallocated per adapter.
// Rejected virtual packets can need ordered markers too, so provide spare
// capacity and coalesce consecutive rejections before the poller runs. The
// advertised HwQueuePacketCap is 1; revisit this bound if that cap changes.
const D3D_Q_NODE_CAPACITY: u32 = 1024;
const D3D_Q_NODE_COUNT: usize = 4;
const D3D_Q_CAPACITY: u32 = D3D_Q_NODE_CAPACITY * D3D_Q_NODE_COUNT as u32;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct PendingD3dSub {
    pub ch: u32,
    pub root_pd2_pa: u64,
    pub root_ap: u32,
    pub node_ord: u32,
    pub eng_ord: u32,
    pub fence_id: u32,
    pub gp_va: u64,
    pub gp_count: u32,
    pub sub_gp_count: u32,
    pub sub_gp_va: u64,
    pub inline_count: u32,
    pub inline_entries: [u64; 64],
    /// 1 = NullRendering, 2 = reserved null switch, 3 = unsupported switch.
    pub software_control: u32,
    /// Poller-owned state: 0 queued, 1 submitted, 2 retired.
    pub state: u32,
    pub error_logged: u32,
}

struct PendingPreempt {
    active: AtomicU32,
    fence: AtomicU32,
    engine: AtomicU32,
    tail: AtomicU32,
    next_active: AtomicU32,
    next_fence: AtomicU32,
    next_engine: AtomicU32,
    next_tail: AtomicU32,
}

impl PendingPreempt {
    const fn empty() -> Self {
        Self {
            active: AtomicU32::new(0),
            fence: AtomicU32::new(0),
            engine: AtomicU32::new(0),
            tail: AtomicU32::new(0),
            next_active: AtomicU32::new(0),
            next_fence: AtomicU32::new(0),
            next_engine: AtomicU32::new(0),
            next_tail: AtomicU32::new(0),
        }
    }
}

/// A PASSIVE worker owns slow GSP channel creation. All fields are protected
/// by state_lock; the completion poller never waits for this work.
#[derive(Clone, Copy)]
struct PendingBind {
    active: u32,
    context_handle: u32,
    node_ordinal: u32,
    root_pd2_pa: u64,
    root_ap: u32,
    generation: u32,
    retry_after_us: u64,
}

impl PendingBind {
    const fn empty() -> Self {
        Self {
            active: 0,
            context_handle: 0,
            node_ordinal: 0,
            root_pd2_pa: 0,
            root_ap: 0,
            generation: 0,
            retry_after_us: 0,
        }
    }
}

fn upsert_bind_task(
    tasks: &mut [PendingBind],
    context_handle: u32,
    node_ordinal: u32,
    root_pd2_pa: u64,
    root_ap: u32,
) -> bool {
    if context_handle == 0 || root_pd2_pa == 0 {
        return false;
    }
    let Some(index) = tasks
        .iter()
        .position(|t| t.active != 0 && t.context_handle == context_handle)
        .or_else(|| tasks.iter().position(|t| t.active == 0))
    else {
        return false;
    };
    let slot = &mut tasks[index];
    if slot.active != 0
        && slot.node_ordinal == node_ordinal
        && slot.root_pd2_pa == root_pd2_pa
        && slot.root_ap == root_ap
    {
        return true;
    }
    let generation = slot.generation.wrapping_add(1);
    *slot = PendingBind {
        active: 1,
        context_handle,
        node_ordinal,
        root_pd2_pa,
        root_ap,
        generation,
        retry_after_us: 0,
    };
    true
}

fn clear_bind_task(tasks: &mut [PendingBind], context_handle: u32) {
    if let Some(slot) = tasks
        .iter_mut()
        .find(|t| t.active != 0 && t.context_handle == context_handle)
    {
        slot.active = 0;
    }
}

/// Validate the complete GPU-visible range before accepting a deferred D3D packet.
/// The page-table walk and GPFIFO contents are checked later at PASSIVE_LEVEL.
fn d3d_list_descriptor_valid(va: u64, count: u32, maximum: u32) -> bool {
    if count > maximum {
        return false;
    }
    if count == 0 {
        return true;
    }
    va != 0 && (va & 7) == 0 && va.checked_add(u64::from(count) * 8 - 1).is_some()
}

/// A node may issue only its earliest unretired virtual packet to hardware.
/// Other nodes can progress even when this node is waiting for a ring slot.
fn d3d_queue_slot(node: u32, position: u32) -> usize {
    node as usize * D3D_Q_NODE_CAPACITY as usize + (position & (D3D_Q_NODE_CAPACITY - 1)) as usize
}

fn preempt_can_ack(
    queue: &[PendingD3dSub; D3D_Q_CAPACITY as usize],
    node: u32,
    head: u32,
    preempt_tail: u32,
) -> bool {
    if preempt_tail.wrapping_sub(head) > D3D_Q_NODE_CAPACITY {
        return false;
    }
    let mut position = head;
    while position != preempt_tail {
        if queue[d3d_queue_slot(node, position)].state == 1 {
            return false;
        }
        position = position.wrapping_add(1);
    }
    true
}

fn fence_has_reached(completed: u32, target: u32) -> bool {
    completed.wrapping_sub(target) < 0x8000_0000
}

/// A late QueryCurrentFence retry must not move the completed watermark back.
fn publish_completed_fence(completed: &AtomicU32, fence_id: u32) {
    let mut prev = completed.load(Ordering::Acquire);
    while fence_has_reached(fence_id, prev) && fence_id != prev {
        match completed.compare_exchange_weak(prev, fence_id, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return,
            Err(current) => prev = current,
        }
    }
}

/// WDDM owns an invalid virtual packet's fence, but it can advance only after
/// earlier packets on this node have retired. No DMA_COMPLETED interrupt is
/// sent for the rejected packet itself.
fn reject_virtual_packet(
    ctx: &mut WddmAdapterContext,
    node_ord: u32,
    fence_id: u32,
) -> NtStatusRaw {
    if (node_ord as usize) < D3D_Q_NODE_COUNT {
        let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
        let node = node_ord as usize;
        let head = ctx.d3d_q_head[node].load(Ordering::Acquire);
        let tail = ctx.d3d_q_tail[node].load(Ordering::Acquire);
        if head == tail {
            publish_completed_fence(&ctx.last_completed_fence[node], fence_id);
        } else if {
            let previous = &mut ctx.d3d_q[d3d_queue_slot(node_ord, tail.wrapping_sub(1))];
            if previous.software_control == 4 && previous.state == 0 {
                previous.fence_id = fence_id;
                true
            } else {
                false
            }
        } {
            // Consecutive rejections share the same earlier hardware
            // dependency, so only the latest fence needs a queue slot.
        } else if tail.wrapping_sub(head) < D3D_Q_NODE_CAPACITY {
            let slot = &mut ctx.d3d_q[d3d_queue_slot(node_ord, tail)];
            slot.node_ord = node_ord;
            slot.fence_id = fence_id;
            slot.software_control = 4;
            slot.state = 0;
            slot.error_logged = 0;
            ctx.d3d_q_tail[node].store(tail.wrapping_add(1), Ordering::Release);
        } else {
            klog::record(
                b"RejFull",
                u64::from(node_ord),
                u64::from(fence_id),
                u64::from(head),
                u64::from(tail),
            );
        }
    }
    NtStatus::INVALID_PARAMETER.raw()
}

/// Per-adapter kernel context allocated in NonPagedPool during `DxgkDdiAddDevice`.
#[repr(C)]
pub struct WddmAdapterContext {
    pub physical_device_object: *mut DeviceObject,
    pub dxgk_interface: DxgkInterface,
    pub state_lock: SpinLock,
    pub bar0_map: MappedBar0,
    pub bar1_pa: u64,
    pub bar1_size: u64,
    pub d3d_q: [PendingD3dSub; D3D_Q_CAPACITY as usize],
    pub d3d_q_head: [AtomicU32; D3D_Q_NODE_COUNT],
    pub d3d_q_tail: [AtomicU32; D3D_Q_NODE_COUNT],
    preempt: [PendingPreempt; D3D_Q_NODE_COUNT],
    /// 0 = never scheduled, 1 = null-switch reserved, 2 = hardware context seen.
    node_hw_state: [AtomicU32; D3D_Q_NODE_COUNT],
    pub gsp_session: *mut GspRuntimeSession,
    pub hw_exec: *mut HwExecManager,
    pub poller_thread: Pvoid,
    pub poller_stop: AtomicU32,
    bind_tasks: [PendingBind; MAX_WDDM_CONTEXTS],
    bind_thread: Pvoid,
    bind_stop: AtomicU32,
    pub gsp_lock: AtomicU32,
    pub(crate) admin_users: AtomicU32,
    last_notified_node_fence: [AtomicU32; 4],
    /// Accepted completions eligible for a DMA_COMPLETED notification.
    last_reportable_node_fence: [AtomicU32; 4],
    pub last_completed_fence: [AtomicU32; 8],
    pub adapter: GpuAdapter,
    pub rm_server: RmServer,
    pub wddm_state: WddmState,
    pub display: DisplayEngine,
}

/// NonPagedPool wrapper handed back to `dxgkrnl` as `hDevice` from `DxgkDdiCreateDevice`.
#[repr(C)]
struct WddmDeviceWrapper {
    adapter: *mut WddmAdapterContext,
    handle: u32,
}

/// NonPagedPool wrapper handed back to `dxgkrnl` as `hContext` from `DxgkDdiCreateContext`.
#[repr(C)]
struct WddmContextWrapper {
    adapter: *mut WddmAdapterContext,
    handle: u32,
    node_ordinal: u32,
    root_pd2_pa: AtomicU64,
    root_ap: AtomicU32,
}

/// NonPagedPool wrapper handed back to `dxgkrnl` as `hKmdProcess` from `DxgkDdiCreateProcess`.
#[repr(C)]
struct WddmProcessWrapper {
    adapter: *mut WddmAdapterContext,
    handle: u32,
}

/// NonPagedPool wrapper handed back to `dxgkrnl` as `hAllocation` from `DxgkDdiCreateAllocation`.
#[repr(C)]
struct WddmAllocationWrapper {
    adapter: *mut WddmAdapterContext,
    handle: u32,
    _pad: u32,
    size: u64,
}

/// NonPagedPool wrapper handed back to `dxgkrnl` as `hHwQueue` from `DxgkDdiCreateHwQueue`.
#[repr(C)]
struct WddmHwQueueWrapper {
    adapter: *mut WddmAdapterContext,
    handle: u32,
}

/// Subset of WDDM `DXGK_START_INFO` handed to `DxgkDdiStartDevice`.
#[repr(C)]
pub struct DxgkStartInfo {
    pub required_dma_queue_entry: u32,
    pub adapter_guid: [u8; 16],
    pub adapter_luid: u64,
    pub flags: u32,
}

/// Exact WDDM `DXGKARG_ESCAPE` layout verified against `nvlddmkm.sys` (`0x140e4d14d..0x140e4d170`).
#[repr(C)]
pub struct DxgkArgEscape {
    pub h_device: Pvoid,
    pub flags: u32,
    pub _pad0: u32,
    pub private_driver_data: Pvoid,
    pub private_driver_data_size: u32,
    pub _pad1: u32,
    pub h_context: Pvoid,
}

/// Exact WDDM `DXGKARG_QUERYADAPTERINFO` layout verified against `nvlddmkm.sys` (`0x141890de8..0x141890f85`).
#[repr(C)]
pub struct DxgkArgQueryAdapterInfo {
    pub r#type: u32,
    pub _pad0: u32,
    pub input_data: Pvoid,
    pub input_data_size: u32,
    pub _pad1: u32,
    pub output_data: Pvoid,
    pub output_data_size: u32,
    pub flags: u32,
    pub h_kmd_process_handle: Pvoid,
}

/// WDDM `DXGKARG_CREATEDEVICE` (`+0x00`: `hDevice` in/out, `+0x08`: `Flags`).
#[repr(C)]
pub struct DxgkArgCreateDevice {
    pub h_device: Pvoid,
    pub flags: u32,
    pub _pad: u32,
}

/// Exact WDK `DXGK_CONTEXTINFO` (`0x20` B, 4-byte aligned, starts at `+0x24` inside `DXGKARG_CREATECONTEXT`).
#[repr(C)]
pub struct DxgkContextInfo {
    pub dma_buffer_size: u32,
    pub dma_buffer_segment_set: u32,
    pub dma_buffer_private_data_size: u32,
    pub allocation_list_size: u32,
    pub patch_location_list_size: u32,
    pub reserved: u32,
    pub caps: u32,
    pub paging_companion_node_id: u32,
}

/// Exact WDK `DXGKARG_CREATECONTEXT` (`+0x00`: `hContext` in/out, `+0x08`: `NodeOrdinal`,
/// `+0x0c`: `EngineAffinity`, `+0x10`: `Flags`, `+0x18`: `pPrivateDriverData`,
/// `+0x20`: `PrivateDriverDataSize`, `+0x24`: `ContextInfo`).
#[repr(C)]
pub struct DxgkArgCreateContext {
    pub h_context: Pvoid,
    pub node_ordinal: u32,
    pub engine_affinity: u32,
    pub flags: u32,
    pub _pad: u32,
    pub private_driver_data: Pvoid,
    pub private_driver_data_size: u32,
    pub context_info: DxgkContextInfo,
    pub _pad_tail: u32,
}

const _: () = {
    assert!(core::mem::offset_of!(DxgkArgCreateContext, private_driver_data) == 0x18);
    assert!(core::mem::offset_of!(DxgkArgCreateContext, private_driver_data_size) == 0x20);
    assert!(core::mem::offset_of!(DxgkArgCreateContext, context_info) == 0x24);
    assert!(size_of::<DxgkContextInfo>() == 0x20);
    assert!(size_of::<DxgkArgCreateContext>() == 0x48);
};

/// Exact x64 WDK `DXGKARG_SUBMITCOMMAND` (`d3dkmddi.h`, `0x60` B).
#[repr(C)]
pub struct DxgkArgSubmitCommand {
    pub h_context: Pvoid,
    pub dma_buffer_segment_id: u32,
    pub _pad0: u32,
    pub dma_buffer_physical_address: u64,
    pub dma_buffer_size: u32,
    pub dma_buffer_submission_start_offset: u32,
    pub dma_buffer_submission_end_offset: u32,
    pub _pad1: u32,
    pub dma_buffer_private_data: Pvoid,
    pub dma_buffer_private_data_size: u32,
    pub dma_buffer_private_data_start_offset: u32,
    pub dma_buffer_private_data_end_offset: u32,
    pub submission_fence_id: u32,
    pub vid_pn_source_id: u32,
    pub flip_interval: u32,
    pub flags: u32,
    pub engine_ordinal: u32,
    pub dma_buffer_virtual_address: u64,
    pub node_ordinal: u32,
    pub _pad2: u32,
}

const _: () = {
    assert!(offset_of!(DxgkArgSubmitCommand, dma_buffer_physical_address) == 0x10);
    assert!(offset_of!(DxgkArgSubmitCommand, dma_buffer_size) == 0x18);
    assert!(offset_of!(DxgkArgSubmitCommand, submission_fence_id) == 0x3c);
    assert!(offset_of!(DxgkArgSubmitCommand, engine_ordinal) == 0x4c);
    assert!(offset_of!(DxgkArgSubmitCommand, dma_buffer_virtual_address) == 0x50);
    assert!(offset_of!(DxgkArgSubmitCommand, node_ordinal) == 0x58);
};

/// Exact x64 WDK `DXGKARG_SUBMITCOMMANDVIRTUAL` (`d3dkmddi.h:5344`, `0x40` B).
#[repr(C)]
pub struct DxgkArgSubmitCommandVirtual {
    pub h_context: Pvoid,
    pub dma_buffer_virtual_address: u64,
    pub dma_buffer_size: u32,
    pub _pad0: u32,
    pub dma_buffer_private_data: Pvoid,
    pub dma_buffer_private_data_size: u32,
    pub dma_buffer_umd_private_data_size: u32,
    pub submission_fence_id: u32,
    pub vid_pn_source_id: u32,
    pub flip_interval: u32,
    pub flags: u32,
    pub engine_ordinal: u32,
    pub node_ordinal: u32,
}

const _: () = {
    assert!(offset_of!(DxgkArgSubmitCommandVirtual, dma_buffer_private_data) == 0x18);
    assert!(offset_of!(DxgkArgSubmitCommandVirtual, dma_buffer_private_data_size) == 0x20);
    assert!(
        offset_of!(
            DxgkArgSubmitCommandVirtual,
            dma_buffer_umd_private_data_size
        ) == 0x24
    );
    assert!(offset_of!(DxgkArgSubmitCommandVirtual, submission_fence_id) == 0x28);
    assert!(offset_of!(DxgkArgSubmitCommandVirtual, flags) == 0x34);
    assert!(offset_of!(DxgkArgSubmitCommandVirtual, engine_ordinal) == 0x38);
    assert!(offset_of!(DxgkArgSubmitCommandVirtual, node_ordinal) == 0x3c);
    assert!(size_of::<DxgkArgSubmitCommandVirtual>() == 0x40);
};

/// WDDM `DXGKARG_PREEMPTCOMMAND` subset (`+0x00`: `PreemptionFenceId`, `+0x04`: `NodeOrdinal`).
#[repr(C)]
pub struct DxgkArgPreemptCommand {
    pub preemption_fence_id: u32,
    pub node_ordinal: u32,
    pub engine_ordinal: u32,
    pub flags: u32,
}

/// WDDM `DXGK_CHILD_STATUS` subset (`+0x00`: `Type`, `+0x04`: `ChildUid`, `+0x08`: `HotPlug.Connected`).
#[repr(C)]
pub struct DxgkChildStatus {
    pub r#type: u32,
    pub child_uid: u32,
    pub value: u8,
    pub _pad: [u8; 7],
}

/// WDDM `DXGK_DEVICE_DESCRIPTOR` (`+0x00`: `DescriptorOffset`, `+0x04`: `DescriptorLength`, `+0x08`: `DescriptorBuffer`).
#[repr(C)]
pub struct DxgkDeviceDescriptor {
    pub descriptor_offset: u32,
    pub descriptor_length: u32,
    pub descriptor_buffer: Pvoid,
}

/// WDDM `DXGKARG_ISSUPPORTEDVIDPN` (`+0x00`: `hDesiredVidPn`, `+0x08`: `IsVidPnSupported`).
#[repr(C)]
pub struct DxgkArgIsSupportedVidPn {
    pub h_desired_vid_pn: Pvoid,
    pub is_vid_pn_supported: u8,
    pub _pad: [u8; 7],
}

/// WDDM `DXGKARG_SETVIDPNSOURCEADDRESS` (`+0x00`: `VidPnSourceId`, `+0x04`: `PrimarySegment`, `+0x08`: `PrimaryAddress`).
#[repr(C)]
pub struct DxgkArgSetVidPnSourceAddress {
    pub vid_pn_source_id: u32,
    pub primary_segment: u32,
    pub primary_address: u64,
    pub h_allocation: Pvoid,
    pub context_count: u32,
    pub _pad: u32,
}

/// WDDM `DXGKARG_SETVIDPNSOURCEVISIBILITY` (`+0x00`: `VidPnSourceId`, `+0x04`: `Visible`).
#[repr(C)]
pub struct DxgkArgSetVidPnSourceVisibility {
    pub vid_pn_source_id: u32,
    pub visible: u8,
    pub _pad: [u8; 3],
}

/// WDDM `DXGKARG_GETSCANLINE` (`+0x00`: `VidPnTargetId`, `+0x04`: `InVerticalBlank`, `+0x08`: `ScanLine`).
#[repr(C)]
pub struct DxgkArgGetScanLine {
    pub vid_pn_target_id: u32,
    pub in_vertical_blank: u8,
    pub _pad: [u8; 3],
    pub scan_line: u32,
}

/// WDDM `DXGKARG_CONTROLINTERRUPT2` (`+0x00`: `InterruptType`, `+0x04`: `InterruptState`).
/// Passed **by value** (8 bytes in `RDX` on x64) to `DXGKDDI_CONTROLINTERRUPT2`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DxgkArgControlInterrupt2 {
    pub interrupt_type: u32,
    pub interrupt_state: u32,
}

const _: () = assert!(core::mem::size_of::<DxgkArgControlInterrupt2>() == 8);

/// WDDM `DXGKARG_CONTROLINTERRUPT3` (`+0x00`: `InterruptType`, `+0x04`: `InterruptState`, `+0x08`: `VidPnSourceId`).
#[repr(C)]
pub struct DxgkArgControlInterrupt3 {
    pub interrupt_type: u32,
    pub interrupt_state: u32,
    pub vid_pn_source_id: u32,
}

/// WDDM `DXGKARG_SETVIDPNSOURCEADDRESSWITHMULTIPLANEOVERLAY3` header subset.
#[repr(C)]
pub struct DxgkArgSetVidPnSourceAddressMpo3 {
    pub vid_pn_source_id: u32,
    pub input_flags: u32,
    pub output_flags: u32,
    pub plane_count: u32,
}

/// WDDM `DXGKARG_CREATEPROCESS` (`+0x00`: `hDxgkProcess`, `+0x08`: `hKmdProcess` out, `+0x10`: `Flags`).
#[repr(C)]
pub struct DxgkArgCreateProcess {
    pub h_dxgk_process: Pvoid,
    pub h_kmd_process: Pvoid,
    pub flags: u32,
    pub _pad: u32,
}

/// WDDM `DXGKARG_GETROOTPAGETABLESIZE` (`+0x00`: `NumberOfPte` in/out, `+0x04`: `PhysicalAdapterIndex`).
#[repr(C)]
pub struct DxgkArgGetRootPageTableSize {
    pub number_of_pte: u32,
    pub physical_adapter_index: u32,
}

/// WDDM `DXGKARG_SETROOTPAGETABLE` (`+0x00`: `hContext`, `+0x08`: `Address` phys/segment, `+0x18`: `NumEntries`).
#[repr(C)]
pub struct DxgkArgSetRootPageTable {
    pub h_context: Pvoid,
    pub segment_id: u32,
    pub _pad0: u32,
    pub segment_offset: u64,
    pub num_entries: u32,
    pub _pad1: u32,
}

/// WDDM `DXGKARG_MAPCPUHOSTAPERTURE` (`+0x00`: `hAllocation`, `+0x08`: `SegmentId`, `+0x10`: `NumberOfPages`, `+0x18`: `pPages`).
#[repr(C)]
pub struct DxgkArgMapCpuHostAperture {
    pub h_allocation: Pvoid,
    pub segment_id: u16,
    pub physical_adapter_index: u16,
    pub number_of_pages: u32,
    pub p_pages: *const u32,
    pub p_cpu_host_aperture_pages: *const u32,
}

/// WDDM `DXGKARG_UNMAPCPUHOSTAPERTURE` (`+0x00`: `NumberOfPages`, `+0x08`: `pCpuHostAperturePages`).
#[repr(C)]
pub struct DxgkArgUnmapCpuHostAperture {
    pub number_of_pages: u32,
    pub physical_adapter_index: u16,
    pub _pad: u16,
    pub p_cpu_host_aperture_pages: *const u32,
}

/// Exact x64 WDK `DXGK_ALLOCATIONINFO` (`0x58` B).
#[repr(C)]
pub struct DxgkAllocationInfo {
    pub p_private_driver_data: Pvoid,
    pub private_driver_data_size: u32,
    pub alignment: u32,
    pub size: usize,
    pub pitch_aligned_size: usize,
    pub hinted_bank: u32,
    pub preferred_segment: u32,
    pub supported_read_segment_set: u32,
    pub supported_write_segment_set: u32,
    pub eviction_segment_set: u32,
    pub physical_adapter_index: u32,
    pub h_allocation: Pvoid,
    pub flags: u32,
    pub _pad0: u32,
    pub p_allocation_usage_hint: Pvoid,
    pub allocation_priority: u32,
    pub flags2: u32,
}

const _: () = {
    assert!(core::mem::offset_of!(DxgkAllocationInfo, size) == 0x10);
    assert!(core::mem::offset_of!(DxgkAllocationInfo, preferred_segment) == 0x24);
    assert!(core::mem::offset_of!(DxgkAllocationInfo, supported_read_segment_set) == 0x28);
    assert!(core::mem::offset_of!(DxgkAllocationInfo, h_allocation) == 0x38);
    assert!(core::mem::offset_of!(DxgkAllocationInfo, flags) == 0x40);
    assert!(core::mem::offset_of!(DxgkAllocationInfo, allocation_priority) == 0x50);
    assert!(size_of::<DxgkAllocationInfo>() == 0x58);
};

/// Exact x64 WDK `DXGKARG_CREATEALLOCATION` (`0x28` B).
#[repr(C)]
pub struct DxgkArgCreateAllocation {
    pub private_driver_data: Pvoid,
    pub private_driver_data_size: u32,
    pub num_allocations: u32,
    pub p_allocation_info: *mut DxgkAllocationInfo,
    pub h_resource: Pvoid,
    pub flags: u32,
    pub _pad: u32,
}

/// Exact x64 WDK `DXGKARG_DESTROYALLOCATION` (`0x20` B).
#[repr(C)]
pub struct DxgkArgDestroyAllocation {
    pub num_allocations: u32,
    pub _pad0: u32,
    pub p_allocation_list: *const Pvoid,
    pub h_resource: Pvoid,
    pub flags: u32,
    pub _pad1: u32,
}

/// Exact x64 WDK `DXGK_OPENALLOCATIONINFO` (`0x20` B).
#[repr(C)]
pub struct DxgkOpenAllocationInfo {
    pub h_allocation: u32,
    pub _pad0: u32,
    pub p_private_driver_data: Pvoid,
    pub private_driver_data_size: u32,
    pub _pad1: u32,
    pub h_device_specific_allocation: Pvoid,
}

/// Exact x64 WDK `DXGKARG_OPENALLOCATION` prefix (`0x28` B).
#[repr(C)]
pub struct DxgkArgOpenAllocation {
    pub num_allocations: u32,
    pub _pad0: u32,
    pub p_open_allocation: *mut DxgkOpenAllocationInfo,
    pub p_private_driver_data: Pvoid,
    pub private_driver_size: u32,
    pub flags: u32,
}

const _: () = {
    assert!(core::mem::offset_of!(DxgkArgCreateAllocation, p_allocation_info) == 0x10);
    assert!(core::mem::offset_of!(DxgkArgDestroyAllocation, p_allocation_list) == 0x08);
    assert!(core::mem::offset_of!(DxgkOpenAllocationInfo, h_device_specific_allocation) == 0x18);
    assert!(size_of::<DxgkOpenAllocationInfo>() == 0x20);
};

/// WDDM `DXGKARG_DESCRIBEALLOCATION` subset (`+0x00`: `hAllocation`, `+0x08`: `Width`, `+0x0c`: `Height`, `+0x10`: `Format`).
#[repr(C)]
pub struct DxgkArgDescribeAllocation {
    pub h_allocation: Pvoid,
    pub width: u32,
    pub height: u32,
    pub format: u32,
    pub multisample_method: [u32; 2],
    pub refresh_rate: [u32; 2],
    pub private_driver_format_attribute: u32,
    pub flags: u32,
    pub rotation: u32,
}

/// Exact x64 WDK `DXGK_PTE` (`0x10` B, `PageAddress` is byte-addressed PA/segment offset).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DxgkPte {
    pub flags: u64,
    pub page_address: u64,
}

/// Exact x64 WDK `DXGK_BUILDPAGINGBUFFER_UPDATEPAGETABLE` (`0x68` B, starts at `+0x28` of `DXGKARG_BUILDPAGINGBUFFER`).
#[repr(C)]
pub struct DxgkBuildPagingUpdatePageTable {
    pub page_table_level: u32,
    pub _pad0: u32,
    pub h_allocation: Pvoid,
    pub page_table_address_lo: u64, // CpuVirtual / GpuVirtual / GpuPhysical.SegmentId
    pub page_table_address_hi: u64, // GpuPhysical.SegmentOffset
    pub p_page_table_entries: *const DxgkPte,
    pub start_index: u32,
    pub num_page_table_entries: u32,
    pub reserved0: u32,
    pub flags: u32,
    pub driver_protection: u64,
    pub allocation_offset_in_bytes: u64,
    pub h_process: Pvoid,
    pub update_mode: u32,
    pub _pad1: u32,
    pub p_page_table_entries_64kb: *const DxgkPte,
    pub first_pte_virtual_address: u64,
}

/// Exact x64 WDK `DXGK_BUILDPAGINGBUFFER_FLUSHTLB` (`0x28` B, starts at `+0x28`).
#[repr(C)]
pub struct DxgkBuildPagingFlushTlb {
    pub root_segment_id: u32,
    pub _pad0: u32,
    pub root_segment_offset: u64,
    pub h_process: Pvoid,
    pub start_virtual_address: u64,
    pub end_virtual_address: u64,
}

/// Exact x64 WDK `DXGK_BUILDPAGINGBUFFER_FILLVIRTUAL` (`0x28` B, starts at `+0x28`).
#[repr(C)]
pub struct DxgkBuildPagingFillVirtual {
    pub h_allocation: Pvoid,
    pub allocation_offset_in_bytes: u64,
    pub fill_size_in_bytes: u64,
    pub fill_pattern: u32,
    pub _pad0: u32,
    pub destination_virtual_address: u64,
}

/// Exact x64 WDK `DXGK_BUILDPAGINGBUFFER_TRANSFERVIRTUAL` (`0x40` B, starts at `+0x28`).
#[repr(C)]
pub struct DxgkBuildPagingTransferVirtual {
    pub h_allocation: Pvoid,
    pub allocation_offset_in_bytes: u64,
    pub transfer_size_in_bytes: u64,
    pub source_virtual_address: u64,
    pub destination_virtual_address: u64,
    pub source_page_table: u64,
    pub transfer_direction: u32,
    pub flags: u32,
    pub destination_page_table: u64,
}

/// Exact x64 WDK `DXGKARG_BUILDPAGINGBUFFER` (`0x140` B; union payload at `+0x28`, `0x100` B).
#[repr(C)]
pub struct DxgkArgBuildPagingBuffer {
    pub p_dma_buffer: Pvoid,
    pub dma_size: u32,
    pub _pad0: u32,
    pub p_dma_buffer_private_data: Pvoid,
    pub dma_buffer_private_data_size: u32,
    pub operation: u32,
    pub multipass_offset: u32,
    pub _pad1: u32,
    pub payload: [u64; 32],
    pub h_system_context: Pvoid,
    pub dma_buffer_gpu_va: u64,
    pub dma_buffer_write_offset: u32,
    pub _pad2: u32,
}

const _: () = {
    assert!(size_of::<DxgkPte>() == 0x10);
    assert!(offset_of!(DxgkArgBuildPagingBuffer, operation) == 0x1c);
    assert!(offset_of!(DxgkArgBuildPagingBuffer, payload) == 0x28);
    assert!(size_of::<DxgkArgBuildPagingBuffer>() == 0x140);
    assert!(offset_of!(DxgkBuildPagingUpdatePageTable, page_table_address_lo) == 0x10);
    assert!(offset_of!(DxgkBuildPagingUpdatePageTable, p_page_table_entries) == 0x20);
    assert!(offset_of!(DxgkBuildPagingUpdatePageTable, start_index) == 0x28);
    assert!(offset_of!(DxgkBuildPagingUpdatePageTable, flags) == 0x34);
    assert!(offset_of!(DxgkBuildPagingUpdatePageTable, h_process) == 0x48);
    assert!(offset_of!(DxgkBuildPagingUpdatePageTable, update_mode) == 0x50);
    assert!(size_of::<DxgkBuildPagingUpdatePageTable>() == 0x68);
};

/// WDDM 2.4 `DXGKARG_CREATEHWQUEUE` subset (`+0x00`: `hHwQueue` in/out, `+0x08`: `PrivateDriverDataSize`, `+0x10`: `pPrivateDriverData`, `+0x18`: `hHwQueueProgressFence`, `+0x28`: `HwQueueProgressFenceGPUVirtualAddress`).
#[repr(C)]
pub struct DxgkArgCreateHwQueue {
    pub h_hw_queue: Pvoid,
    pub private_driver_data_size: u32,
    pub flags: u32,
    pub p_private_driver_data: Pvoid,
    pub h_hw_queue_progress_fence: Pvoid,
    pub hw_queue_progress_fence_cpu_va: Pvoid,
    pub hw_queue_progress_fence_gpu_va: u64,
}

/// WDDM 2.4 `DXGKARG_SUBMITCOMMANDTOHWQUEUE` verified in `621.47` (`0x140e09d77..0x140e09dac`):
/// `+0x00`: `hHwQueue`, `+0x08`: `DmaBufferVirtualAddress`, `+0x10`: `DmaBufferSize`, `+0x20`: `DmaBufferPrivateData`.
#[repr(C)]
pub struct DxgkArgSubmitCommandToHwQueue {
    pub h_hw_queue: Pvoid,
    pub dma_buffer_virtual_address: u64,
    pub dma_buffer_size: u32,
    pub _pad0: u32,
    pub dma_buffer_private_data_size: u32,
    pub _pad1: u32,
    pub dma_buffer_private_data: Pvoid,
    pub hw_queue_progress_fence_id: u64,
}

/// Exact x64 WDK `DXGKARG_SIGNALMONITOREDFENCE` (`d3dkmddi.h:5731`, `0x50` B).
#[repr(C)]
pub struct DxgkArgSignalMonitoredFence {
    pub kernel_submission_type: u32,
    pub _pad0: u32,
    pub p_dma_buffer: Pvoid,
    pub dma_buffer_gpu_va: u64,
    pub dma_size: u32,
    pub _pad1: u32,
    pub p_dma_buffer_private_data: Pvoid,
    pub dma_buffer_private_data_size: u32,
    pub multipass_offset: u32,
    pub monitored_fence_gpu_va: u64,
    pub monitored_fence_value: u64,
    pub monitored_fence_cpu_va: Pvoid,
    pub h_hw_queue: Pvoid,
}

const _: () = {
    assert!(offset_of!(DxgkArgSignalMonitoredFence, p_dma_buffer) == 0x08);
    assert!(offset_of!(DxgkArgSignalMonitoredFence, dma_size) == 0x18);
    assert!(offset_of!(DxgkArgSignalMonitoredFence, p_dma_buffer_private_data) == 0x20);
    assert!(offset_of!(DxgkArgSignalMonitoredFence, monitored_fence_gpu_va) == 0x30);
    assert!(offset_of!(DxgkArgSignalMonitoredFence, monitored_fence_value) == 0x38);
    assert!(offset_of!(DxgkArgSignalMonitoredFence, monitored_fence_cpu_va) == 0x40);
    assert!(size_of::<DxgkArgSignalMonitoredFence>() == 0x50);
};

/// Exact `0x608`-byte (1,544-byte) WDDM 3.3 `DRIVER_INITIALIZATION_DATA` verified from
/// `621.47` `nvlddmkm.sys` (`0x1461f0563`, `0x1461f2e10`, `0x1461f3f70`).
///
/// Allocated in NonPagedPool during `DriverEntry` to keep kernel stack frames well below 1,024 bytes.
#[repr(C)]
pub struct DriverInitializationData {
    /// `+0x000`: `DXGKDDI_INTERFACE_VERSION` (`0x11007` for WDDM 3.3 / `621.47`).
    pub version: u32,
    pub _pad0: u32,
    /// `+0x008` (slot 1): `DxgkDdiAddDevice`
    pub dxgk_ddi_add_device:
        Option<unsafe extern "system" fn(*mut DeviceObject, *mut Pvoid) -> NtStatusRaw>,
    /// `+0x010` (slot 2): `DxgkDdiStartDevice`
    pub dxgk_ddi_start_device: Option<
        unsafe extern "system" fn(
            Pvoid,
            *const DxgkStartInfo,
            *const DxgkInterface,
            *mut u32,
            *mut u32,
        ) -> NtStatusRaw,
    >,
    /// `+0x018` (slot 3): `DxgkDdiStopDevice`
    pub dxgk_ddi_stop_device: Option<unsafe extern "system" fn(Pvoid) -> NtStatusRaw>,
    /// `+0x020` (slot 4): `DxgkDdiRemoveDevice`
    pub dxgk_ddi_remove_device: Option<unsafe extern "system" fn(Pvoid) -> NtStatusRaw>,
    /// `+0x028` (slot 5): `DxgkDdiDispatchIoRequest`
    pub dxgk_ddi_dispatch_io_request:
        Option<unsafe extern "system" fn(Pvoid, u32, Pvoid) -> NtStatusRaw>,
    /// `+0x030` (slot 6): `DxgkDdiInterruptRoutine` (non-paged)
    pub dxgk_ddi_interrupt_routine: Option<unsafe extern "system" fn(Pvoid, u32) -> u8>,
    /// `+0x038` (slot 7): `DxgkDdiDpcRoutine` (non-paged)
    pub dxgk_ddi_dpc_routine: Option<unsafe extern "system" fn(Pvoid)>,
    /// `+0x040` (slot 8): `DxgkDdiQueryChildRelations` (`0x141988f00`)
    pub dxgk_ddi_query_child_relations:
        Option<unsafe extern "system" fn(Pvoid, Pvoid, u32) -> NtStatusRaw>,
    /// `+0x048` (slot 9): `DxgkDdiQueryChildStatus` (`0x141989240`)
    pub dxgk_ddi_query_child_status:
        Option<unsafe extern "system" fn(Pvoid, *mut DxgkChildStatus, u8) -> NtStatusRaw>,
    /// `+0x050` (slot 10): `DxgkDdiQueryDeviceDescriptor` (`0x141989600`)
    pub dxgk_ddi_query_device_descriptor:
        Option<unsafe extern "system" fn(Pvoid, u32, *mut DxgkDeviceDescriptor) -> NtStatusRaw>,
    /// `+0x058` (slot 11): `DxgkDdiSetPowerState` (`0x141989e80`)
    pub dxgk_ddi_set_power_state:
        Option<unsafe extern "system" fn(Pvoid, u32, u32, u32) -> NtStatusRaw>,
    /// `+0x060` (slot 12): `DxgkDdiNotifyAcpiEvent`
    pub _reserved_60: Pvoid,
    /// `+0x068` (slot 13): `DxgkDdiResetDevice` (non-paged)
    pub dxgk_ddi_reset_device: Option<unsafe extern "system" fn(Pvoid)>,
    /// `+0x070` (slot 14): `DxgkDdiUnload`
    pub dxgk_ddi_unload: Option<unsafe extern "system" fn()>,
    /// `+0x078..+0x080`: `QueryInterface`, `ControlEtwLogging` (2 slots)
    pub _reserved_78_88: [Pvoid; 2],
    /// `+0x088` (slot 17): `DxgkDdiQueryAdapterInfo` (`0x141890db0`)
    pub dxgk_ddi_query_adapter_info:
        Option<unsafe extern "system" fn(Pvoid, *mut DxgkArgQueryAdapterInfo) -> NtStatusRaw>,
    /// `+0x090` (slot 18): `DxgkDdiCreateDevice` (`0x14188a770`)
    pub dxgk_ddi_create_device:
        Option<unsafe extern "system" fn(Pvoid, *mut DxgkArgCreateDevice) -> NtStatusRaw>,
    /// `+0x098` (slot 19): `DxgkDdiCreateAllocation` (`0x141889f60`)
    pub dxgk_ddi_create_allocation: Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x0a0` (slot 20): `DxgkDdiDestroyAllocation` (`0x14188b710`)
    pub dxgk_ddi_destroy_allocation: Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x0a8` (slot 21): `DxgkDdiDescribeAllocation` (`0x14188b4b0`)
    pub dxgk_ddi_describe_allocation:
        Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x0b0` (slot 22): `DxgkDdiGetStandardAllocationDriverData` (`0x14188ea70`)
    pub dxgk_ddi_get_standard_allocation_driver_data:
        Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x0b8` (slot 23): `DxgkDdiAcquireSwizzlingRange`
    pub dxgk_ddi_acquire_swizzling_range:
        Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x0c0` (slot 24): `DxgkDdiReleaseSwizzlingRange`
    pub dxgk_ddi_release_swizzling_range:
        Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x0c8` (slot 25): `DxgkDdiPatch`
    pub dxgk_ddi_patch: Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x0d0` (slot 26): `DxgkDdiSubmitCommand` (non-paged)
    pub dxgk_ddi_submit_command:
        Option<unsafe extern "system" fn(Pvoid, *const DxgkArgSubmitCommand) -> NtStatusRaw>,
    /// `+0x0d8` (slot 27): `DxgkDdiPreemptCommand` (non-paged)
    pub dxgk_ddi_preempt_command:
        Option<unsafe extern "system" fn(Pvoid, *const DxgkArgPreemptCommand) -> NtStatusRaw>,
    /// `+0x0e0` (slot 28): `DxgkDdiBuildPagingBuffer`
    pub dxgk_ddi_build_paging_buffer:
        Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x0e8` (slot 29): `DxgkDdiSetPalette`
    pub dxgk_ddi_set_palette: Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x0f0` (slot 30): `DxgkDdiSetPointerPosition`
    pub dxgk_ddi_set_pointer_position:
        Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x0f8` (slot 31): `DxgkDdiSetPointerShape`
    pub dxgk_ddi_set_pointer_shape: Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x100` (slot 32): `DxgkDdiResetFromTimeout`
    pub dxgk_ddi_reset_from_timeout: Option<unsafe extern "system" fn(Pvoid) -> NtStatusRaw>,
    /// `+0x108` (slot 33): `DxgkDdiRestartFromTimeout`
    pub dxgk_ddi_restart_from_timeout: Option<unsafe extern "system" fn(Pvoid) -> NtStatusRaw>,
    /// `+0x110` (slot 34): `DxgkDdiEscape`
    pub dxgk_ddi_escape:
        Option<unsafe extern "system" fn(Pvoid, *const DxgkArgEscape) -> NtStatusRaw>,
    /// `+0x118` (slot 35): `DxgkDdiCollectDbgInfo`
    pub dxgk_ddi_collect_dbg_info: Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x120` (slot 36): `DxgkDdiQueryCurrentFence` (WDK `dispmprt.h`)
    pub dxgk_ddi_query_current_fence:
        Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x128` (slot 37): `DxgkDdiIsSupportedVidPn`
    pub dxgk_ddi_is_supported_vid_pn:
        Option<unsafe extern "system" fn(Pvoid, *mut DxgkArgIsSupportedVidPn) -> NtStatusRaw>,
    /// `+0x130` (slot 38): `DxgkDdiRecommendFunctionalVidPn` (WDK `dispmprt.h`)
    pub dxgk_ddi_recommend_functional_vid_pn:
        Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x138` (slot 39): `DxgkDdiEnumVidPnCofuncModality`
    pub dxgk_ddi_enum_vid_pn_cofunc_modality:
        Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x140` (slot 40): `DxgkDdiSetVidPnSourceAddress` (non-paged)
    pub dxgk_ddi_set_vid_pn_source_address: Option<
        unsafe extern "system" fn(Pvoid, *const DxgkArgSetVidPnSourceAddress) -> NtStatusRaw,
    >,
    /// `+0x148` (slot 41): `DxgkDdiSetVidPnSourceVisibility`
    pub dxgk_ddi_set_vid_pn_source_visibility: Option<
        unsafe extern "system" fn(Pvoid, *const DxgkArgSetVidPnSourceVisibility) -> NtStatusRaw,
    >,
    /// `+0x150` (slot 42): `DxgkDdiCommitVidPn`
    pub dxgk_ddi_commit_vid_pn: Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x158` (slot 43): `DxgkDdiUpdateActiveVidPnPresentPath`
    pub dxgk_ddi_update_active_vid_pn_present_path:
        Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x160` (slot 44): `DxgkDdiRecommendMonitorModes` (WDK `dispmprt.h`)
    pub dxgk_ddi_recommend_monitor_modes:
        Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x168` (slot 45): `DxgkDdiRecommendVidPnTopology` (WDK `dispmprt.h`)
    pub dxgk_ddi_recommend_vid_pn_topology:
        Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x170` (slot 46): `DxgkDdiGetScanLine`
    pub dxgk_ddi_get_scan_line:
        Option<unsafe extern "system" fn(Pvoid, *mut DxgkArgGetScanLine) -> NtStatusRaw>,
    /// `+0x178` (slot 47): `DxgkDdiStopCapture`
    pub _reserved_178: Pvoid,
    /// `+0x180` (slot 48): `DxgkDdiControlInterrupt`
    pub dxgk_ddi_control_interrupt:
        Option<unsafe extern "system" fn(Pvoid, u32, u8) -> NtStatusRaw>,
    /// `+0x188` (slot 49): `DxgkDdiCreateOverlay`
    pub _reserved_188: Pvoid,
    /// `+0x190` (slot 50): `DxgkDdiDestroyDevice`
    pub dxgk_ddi_destroy_device: Option<unsafe extern "system" fn(Pvoid) -> NtStatusRaw>,
    /// `+0x198` (slot 51): `DxgkDdiOpenAllocation`
    pub dxgk_ddi_open_allocation: Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x1a0` (slot 52): `DxgkDdiCloseAllocation`
    pub dxgk_ddi_close_allocation: Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x1a8` (slot 53): `DxgkDdiRender`
    pub dxgk_ddi_render: Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x1b0` (slot 54): `DxgkDdiPresent`
    pub dxgk_ddi_present: Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x1b8..+0x1c8`: `UpdateOverlay`, `FlipOverlay`, `DestroyOverlay` (3 slots)
    pub _reserved_1b8_1d0: [Pvoid; 3],
    /// `+0x1d0` (slot 58): `DxgkDdiCreateContext`
    pub dxgk_ddi_create_context:
        Option<unsafe extern "system" fn(Pvoid, *mut DxgkArgCreateContext) -> NtStatusRaw>,
    /// `+0x1d8` (slot 59): `DxgkDdiDestroyContext`
    pub dxgk_ddi_destroy_context: Option<unsafe extern "system" fn(Pvoid) -> NtStatusRaw>,
    /// `+0x1e0..+0x228`: WDDM 1.1 slots (10 slots)
    pub _reserved_1e0_230: [Pvoid; 10],
    /// `+0x230` (slot 70): `DxgkDdiQueryVidPnHWCapability`
    pub dxgk_ddi_query_vid_pn_hw_capability:
        Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x238` (slot 71): `DxgkDdiSetPowerComponentFState`
    pub _reserved_238: Pvoid,
    /// `+0x240` (slot 72): `DxgkDdiQueryDependentEngineGroup`
    pub dxgk_ddi_query_dependent_engine_group:
        Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x248` (slot 73): `DxgkDdiQueryEngineStatus`
    pub dxgk_ddi_query_engine_status:
        Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x250` (slot 74): `DxgkDdiResetEngine`
    pub dxgk_ddi_reset_engine: Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x258` (slot 75): `DxgkDdiStopDeviceAndReleasePostDisplayOwnership`
    pub dxgk_ddi_stop_device_and_release_post_display_ownership:
        Option<unsafe extern "system" fn(Pvoid, u32, Pvoid) -> NtStatusRaw>,
    /// `+0x260` (slot 76): `DxgkDdiSystemDisplayEnable`
    pub dxgk_ddi_system_display_enable: Option<
        unsafe extern "system" fn(Pvoid, u32, Pvoid, *mut u32, *mut u32, *mut u32) -> NtStatusRaw,
    >,
    /// `+0x268` (slot 77): `DxgkDdiSystemDisplayWrite`
    pub dxgk_ddi_system_display_write:
        Option<unsafe extern "system" fn(Pvoid, Pvoid, u32, u32, u32, u32, u32)>,
    /// `+0x270` (slot 78): `DxgkDdiCancelCommand`
    pub dxgk_ddi_cancel_command: Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x278..+0x288`: `GetChildContainerId`, `PowerRuntimeControlRequest`, `SetVidPnMpo` (3 slots)
    pub _reserved_278_290: [Pvoid; 3],
    /// `+0x290` (slot 82): `DxgkDdiNotifySurpriseRemoval`
    pub dxgk_ddi_notify_surprise_removal:
        Option<unsafe extern "system" fn(Pvoid, u32) -> NtStatusRaw>,
    /// `+0x298` (slot 83): `DxgkDdiGetNodeMetadata`
    pub dxgk_ddi_get_node_metadata:
        Option<unsafe extern "system" fn(Pvoid, u32, Pvoid) -> NtStatusRaw>,
    /// `+0x2a0` (slot 84): `DxgkDdiSetPowerPState`
    pub _reserved_2a0: Pvoid,
    /// `+0x2a8` (slot 85): `DxgkDdiControlInterrupt2` (8-byte struct passed by value in `RDX`)
    pub dxgk_ddi_control_interrupt2:
        Option<unsafe extern "system" fn(Pvoid, DxgkArgControlInterrupt2) -> NtStatusRaw>,
    /// `+0x2b0` (slot 86): `DxgkDdiCheckMultiPlaneOverlaySupport`
    pub _reserved_2b0: Pvoid,
    /// `+0x2b8` (slot 87): `DxgkDdiCalibrateGpuClock` (mandatory in WDDM 2.0+)
    pub dxgk_ddi_calibrate_gpu_clock:
        Option<unsafe extern "system" fn(Pvoid, u32, u32, Pvoid) -> NtStatusRaw>,
    /// `+0x2c0..+0x2c8`: `FormatHistoryBuffer`, `RenderGdi` (2 slots)
    pub _reserved_2c0_2d0: [Pvoid; 2],
    /// `+0x2d0` (slot 90): `DxgkDdiSubmitCommandVirtual` (non-paged)
    pub dxgk_ddi_submit_command_virtual:
        Option<unsafe extern "system" fn(Pvoid, *const DxgkArgSubmitCommandVirtual) -> NtStatusRaw>,
    /// `+0x2d8` (slot 91): `DxgkDdiSetRootPageTable`
    pub dxgk_ddi_set_root_page_table:
        Option<unsafe extern "system" fn(Pvoid, *const DxgkArgSetRootPageTable)>,
    /// `+0x2e0` (slot 92): `DxgkDdiGetRootPageTableSize`
    pub dxgk_ddi_get_root_page_table_size:
        Option<unsafe extern "system" fn(Pvoid, *mut DxgkArgGetRootPageTableSize) -> usize>,
    /// `+0x2e8` (slot 93): `DxgkDdiMapCpuHostAperture`
    pub dxgk_ddi_map_cpu_host_aperture:
        Option<unsafe extern "system" fn(Pvoid, *const DxgkArgMapCpuHostAperture) -> NtStatusRaw>,
    /// `+0x2f0` (slot 94): `DxgkDdiUnmapCpuHostAperture`
    pub dxgk_ddi_unmap_cpu_host_aperture:
        Option<unsafe extern "system" fn(Pvoid, *const DxgkArgUnmapCpuHostAperture) -> NtStatusRaw>,
    /// `+0x2f8` (slot 95): `DxgkDdiCheckMultiPlaneOverlaySupport2`
    pub _reserved_2f8: Pvoid,
    /// `+0x300` (slot 96): `DxgkDdiCreateProcess`
    pub dxgk_ddi_create_process:
        Option<unsafe extern "system" fn(Pvoid, *mut DxgkArgCreateProcess) -> NtStatusRaw>,
    /// `+0x308` (slot 97): `DxgkDdiDestroyProcess`
    pub dxgk_ddi_destroy_process: Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x310..+0x328`: `SetVidPnMpo2`, `Reserved1`, `Reserved2`, `PowerRuntimeSetDeviceHandle` (4 slots)
    pub _reserved_310_330: [Pvoid; 4],
    /// `+0x330` (slot 102): `DxgkDdiSetStablePowerState` (mandatory in WDDM 2.0+)
    pub dxgk_ddi_set_stable_power_state: Option<unsafe extern "system" fn(Pvoid, Pvoid)>,
    /// `+0x338..+0x340`: `SetVideoProtectedRegion`, `CheckMultiPlaneOverlaySupport3` (2 slots)
    pub _reserved_338_348: [Pvoid; 2],
    /// `+0x348` (slot 105): `DxgkDdiSetVidPnSourceAddressWithMultiPlaneOverlay3` (non-paged)
    pub dxgk_ddi_set_vid_pn_source_address_mpo3: Option<
        unsafe extern "system" fn(Pvoid, *mut DxgkArgSetVidPnSourceAddressMpo3) -> NtStatusRaw,
    >,
    /// `+0x350..+0x368`: WDDM 2.1 slots (4 slots)
    pub _reserved_350_370: [Pvoid; 4],
    /// `+0x370` (slot 110): `DxgkDdiCreateHwContext`
    pub dxgk_ddi_create_hw_context: Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x378` (slot 111): `DxgkDdiDestroyHwContext`
    pub dxgk_ddi_destroy_hw_context: Option<unsafe extern "system" fn(Pvoid) -> NtStatusRaw>,
    /// `+0x380` (slot 112): `DxgkDdiCreateHwQueue`
    pub dxgk_ddi_create_hw_queue:
        Option<unsafe extern "system" fn(Pvoid, *mut DxgkArgCreateHwQueue) -> NtStatusRaw>,
    /// `+0x388` (slot 113): `DxgkDdiDestroyHwQueue`
    pub dxgk_ddi_destroy_hw_queue: Option<unsafe extern "system" fn(Pvoid) -> NtStatusRaw>,
    /// `+0x390` (slot 114): `DxgkDdiSubmitCommandToHwQueue` (non-paged)
    pub dxgk_ddi_submit_command_to_hw_queue: Option<
        unsafe extern "system" fn(Pvoid, *const DxgkArgSubmitCommandToHwQueue) -> NtStatusRaw,
    >,
    /// `+0x398` (slot 115): `DxgkDdiSwitchToHwContextList`
    pub _reserved_398: Pvoid,
    /// `+0x3a0` (slot 116): `DxgkDdiResetHwEngine` (WDK `dispmprt.h`)
    pub dxgk_ddi_reset_hw_engine: Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x3a8..+0x3b0`: `CreatePeriodicFrameNotification`, `DestroyPeriodicFrameNotification` (2 slots)
    pub _reserved_3a8_3b8: [Pvoid; 2],
    /// `+0x3b8` (slot 119): `DxgkDdiSetTimingsFromVidPn` (mandatory in WDDM 2.2+)
    pub dxgk_ddi_set_timings_from_vid_pn:
        Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x3c0` (slot 120): `DxgkDdiSetTargetGamma`
    pub dxgk_ddi_set_target_gamma: Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x3c8` (slot 121): `DxgkDdiSetTargetContentType`
    pub dxgk_ddi_set_target_content_type:
        Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x3d0` (slot 122): `DxgkDdiSetTargetAnalogCopyProtection`
    pub dxgk_ddi_set_target_analog_copy_protection:
        Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x3d8` (slot 123): `DxgkDdiSetTargetAdjustedColorimetry`
    pub dxgk_ddi_set_target_adjusted_colorimetry:
        Option<unsafe extern "system" fn(Pvoid, u32, Pvoid) -> NtStatusRaw>,
    /// `+0x3e0` (slot 124): `DxgkDdiDisplayDetectControl`
    pub dxgk_ddi_display_detect_control:
        Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x3e8` (slot 125): `DxgkDdiQueryConnectionChange`
    pub dxgk_ddi_query_connection_change:
        Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x3f0` (slot 126): `DxgkDdiExchangePreStartInfo`
    pub dxgk_ddi_exchange_pre_start_info:
        Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x3f8..+0x478`: Remaining WDDM 2.2??????????????????2.4 slots (17 slots)
    pub _reserved_3f8_480: [Pvoid; 17],
    /// `+0x480` (slot 144): `DxgkDdiSignalMonitoredFence` (WDK `dispmprt.h`, non-paged)
    pub dxgk_ddi_signal_monitored_fence:
        Option<unsafe extern "system" fn(Pvoid, *mut DxgkArgSignalMonitoredFence) -> NtStatusRaw>,
    /// `+0x488` (slot 145): `DxgkDdiPresentToHwQueue` (WDK `dispmprt.h`)
    pub dxgk_ddi_present_to_hw_queue:
        Option<unsafe extern "system" fn(Pvoid, Pvoid) -> NtStatusRaw>,
    /// `+0x490..+0x4c0`: WDDM 2.5??????????????????2.6 slots (7 slots)
    pub _reserved_490_4c8: [Pvoid; 7],
    /// `+0x4c8` (slot 153): `DxgkDdiControlInterrupt3`
    pub dxgk_ddi_control_interrupt3:
        Option<unsafe extern "system" fn(Pvoid, *const DxgkArgControlInterrupt3) -> NtStatusRaw>,
    /// `+0x4d0..+0x608`: Remaining WDDM 2.9??????????????????3.3 DDI slots (39 slots)
    pub _reserved_4d0_608: [Pvoid; 39],
}

// Compile-time layout proofs verified 1:1 against WDK 10.0.28000.0 `km\dispmprt.h`.
const _: () = {
    assert!(size_of::<DriverInitializationData>() == DRIVER_INITIALIZATION_DATA_SIZE_WDDM3_3);
    assert!(offset_of!(DriverInitializationData, version) == 0x000);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_add_device) == 0x008);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_start_device) == 0x010);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_stop_device) == 0x018);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_remove_device) == 0x020);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_dispatch_io_request) == 0x028);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_interrupt_routine) == 0x030);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_dpc_routine) == 0x038);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_query_child_relations) == 0x040);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_query_child_status) == 0x048);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_query_device_descriptor) == 0x050);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_set_power_state) == 0x058);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_reset_device) == 0x068);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_unload) == 0x070);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_query_adapter_info) == 0x088);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_create_device) == 0x090);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_create_allocation) == 0x098);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_destroy_allocation) == 0x0a0);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_describe_allocation) == 0x0a8);
    assert!(
        offset_of!(
            DriverInitializationData,
            dxgk_ddi_get_standard_allocation_driver_data
        ) == 0x0b0
    );
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_acquire_swizzling_range) == 0x0b8);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_release_swizzling_range) == 0x0c0);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_patch) == 0x0c8);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_submit_command) == 0x0d0);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_preempt_command) == 0x0d8);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_build_paging_buffer) == 0x0e0);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_set_palette) == 0x0e8);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_set_pointer_position) == 0x0f0);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_set_pointer_shape) == 0x0f8);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_reset_from_timeout) == 0x100);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_restart_from_timeout) == 0x108);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_escape) == 0x110);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_collect_dbg_info) == 0x118);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_query_current_fence) == 0x120);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_is_supported_vid_pn) == 0x128);
    assert!(
        offset_of!(
            DriverInitializationData,
            dxgk_ddi_recommend_functional_vid_pn
        ) == 0x130
    );
    assert!(
        offset_of!(
            DriverInitializationData,
            dxgk_ddi_enum_vid_pn_cofunc_modality
        ) == 0x138
    );
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_set_vid_pn_source_address) == 0x140);
    assert!(
        offset_of!(
            DriverInitializationData,
            dxgk_ddi_set_vid_pn_source_visibility
        ) == 0x148
    );
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_commit_vid_pn) == 0x150);
    assert!(
        offset_of!(
            DriverInitializationData,
            dxgk_ddi_update_active_vid_pn_present_path
        ) == 0x158
    );
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_recommend_monitor_modes) == 0x160);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_recommend_vid_pn_topology) == 0x168);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_get_scan_line) == 0x170);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_control_interrupt) == 0x180);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_destroy_device) == 0x190);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_open_allocation) == 0x198);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_close_allocation) == 0x1a0);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_render) == 0x1a8);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_present) == 0x1b0);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_create_context) == 0x1d0);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_destroy_context) == 0x1d8);
    assert!(
        offset_of!(
            DriverInitializationData,
            dxgk_ddi_query_vid_pn_hw_capability
        ) == 0x230
    );
    assert!(
        offset_of!(
            DriverInitializationData,
            dxgk_ddi_stop_device_and_release_post_display_ownership
        ) == 0x258
    );
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_system_display_enable) == 0x260);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_system_display_write) == 0x268);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_cancel_command) == 0x270);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_notify_surprise_removal) == 0x290);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_get_node_metadata) == 0x298);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_control_interrupt2) == 0x2a8);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_calibrate_gpu_clock) == 0x2b8);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_submit_command_virtual) == 0x2d0);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_set_root_page_table) == 0x2d8);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_get_root_page_table_size) == 0x2e0);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_map_cpu_host_aperture) == 0x2e8);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_unmap_cpu_host_aperture) == 0x2f0);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_create_process) == 0x300);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_destroy_process) == 0x308);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_set_stable_power_state) == 0x330);
    assert!(
        offset_of!(
            DriverInitializationData,
            dxgk_ddi_set_vid_pn_source_address_mpo3
        ) == 0x348
    );
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_create_hw_context) == 0x370);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_destroy_hw_context) == 0x378);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_create_hw_queue) == 0x380);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_destroy_hw_queue) == 0x388);
    assert!(
        offset_of!(
            DriverInitializationData,
            dxgk_ddi_submit_command_to_hw_queue
        ) == 0x390
    );
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_reset_hw_engine) == 0x3a0);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_set_timings_from_vid_pn) == 0x3b8);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_set_target_gamma) == 0x3c0);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_set_target_content_type) == 0x3c8);
    assert!(
        offset_of!(
            DriverInitializationData,
            dxgk_ddi_set_target_analog_copy_protection
        ) == 0x3d0
    );
    assert!(
        offset_of!(
            DriverInitializationData,
            dxgk_ddi_set_target_adjusted_colorimetry
        ) == 0x3d8
    );
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_display_detect_control) == 0x3e0);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_query_connection_change) == 0x3e8);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_exchange_pre_start_info) == 0x3f0);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_signal_monitored_fence) == 0x480);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_present_to_hw_queue) == 0x488);
    assert!(offset_of!(DriverInitializationData, dxgk_ddi_control_interrupt3) == 0x4c8);

    assert!(offset_of!(DxgkInterface, device_handle) == 0x08);
    assert!(offset_of!(DxgkInterface, dxgk_cb_get_device_information) == 0x18);
    assert!(offset_of!(DxgkInterface, dxgk_cb_queue_dpc) == 0x30);
    assert!(offset_of!(DxgkInterface, dxgk_cb_notify_interrupt) == 0x80);
    assert!(offset_of!(DxgkInterface, dxgk_cb_notify_dpc) == 0x88);
    assert!(offset_of!(DxgkDeviceInfo, translated_resource_list) == 0x20);
    assert!(offset_of!(DxgkArgSubmitCommandToHwQueue, dma_buffer_virtual_address) == 0x08);
    assert!(offset_of!(DxgkArgSubmitCommandToHwQueue, dma_buffer_size) == 0x10);
    assert!(offset_of!(DxgkArgSubmitCommandToHwQueue, dma_buffer_private_data) == 0x20);

    assert!(offset_of!(DxgkArgEscape, h_device) == 0x00);
    assert!(offset_of!(DxgkArgEscape, flags) == 0x08);
    assert!(offset_of!(DxgkArgEscape, private_driver_data) == 0x10);
    assert!(offset_of!(DxgkArgEscape, private_driver_data_size) == 0x18);
    assert!(offset_of!(DxgkArgEscape, h_context) == 0x20);

    assert!(offset_of!(DxgkArgQueryAdapterInfo, r#type) == 0x00);
    assert!(offset_of!(DxgkArgQueryAdapterInfo, input_data) == 0x08);
    assert!(offset_of!(DxgkArgQueryAdapterInfo, input_data_size) == 0x10);
    assert!(offset_of!(DxgkArgQueryAdapterInfo, output_data) == 0x18);
    assert!(offset_of!(DxgkArgQueryAdapterInfo, output_data_size) == 0x20);

    assert!(offset_of!(DxgkArgSubmitCommandVirtual, h_context) == 0x00);
    assert!(offset_of!(DxgkArgSubmitCommandVirtual, submission_fence_id) == 0x28);
    assert!(offset_of!(DxgkArgSubmitCommandVirtual, engine_ordinal) == 0x38);
    assert!(offset_of!(DxgkArgSubmitCommandVirtual, node_ordinal) == 0x3c);
};

impl DriverInitializationData {
    /// Initializes a zeroed NonPagedPool `DriverInitializationData` in-place (zero stack footprint).
    pub unsafe fn init_in_place(dst: *mut Self) {
        unsafe {
            core::ptr::write_bytes(dst, 0, 1);
            let table = &mut *dst;
            table.version = nv_win_abi::wddm::DXGKDDI_INTERFACE_VERSION_WDDM2_6;
            table.dxgk_ddi_add_device = Some(dxgk_ddi_add_device);
            table.dxgk_ddi_start_device = Some(dxgk_ddi_start_device);
            table.dxgk_ddi_stop_device = Some(dxgk_ddi_stop_device);
            table.dxgk_ddi_remove_device = Some(dxgk_ddi_remove_device);
            table.dxgk_ddi_dispatch_io_request = Some(dxgk_ddi_dispatch_io_request);
            table.dxgk_ddi_interrupt_routine = Some(dxgk_ddi_interrupt_routine);
            table.dxgk_ddi_dpc_routine = Some(dxgk_ddi_dpc_routine);
            table.dxgk_ddi_query_child_relations = Some(dxgk_ddi_query_child_relations);
            table.dxgk_ddi_query_child_status = Some(dxgk_ddi_query_child_status);
            table.dxgk_ddi_query_device_descriptor = Some(dxgk_ddi_query_device_descriptor);
            table.dxgk_ddi_set_power_state = Some(dxgk_ddi_set_power_state);
            table.dxgk_ddi_reset_device = Some(dxgk_ddi_reset_device);
            table.dxgk_ddi_unload = Some(dxgk_ddi_unload);
            table.dxgk_ddi_query_adapter_info = Some(dxgk_ddi_query_adapter_info);
            table.dxgk_ddi_create_device = Some(dxgk_ddi_create_device);
            table.dxgk_ddi_create_allocation = Some(dxgk_ddi_create_allocation);
            table.dxgk_ddi_destroy_allocation = Some(dxgk_ddi_destroy_allocation);
            table.dxgk_ddi_describe_allocation = Some(dxgk_ddi_describe_allocation);
            table.dxgk_ddi_get_standard_allocation_driver_data =
                Some(dxgk_ddi_get_standard_allocation_driver_data);
            table.dxgk_ddi_acquire_swizzling_range = Some(dxgk_ddi_acquire_swizzling_range);
            table.dxgk_ddi_release_swizzling_range = Some(dxgk_ddi_release_swizzling_range);
            table.dxgk_ddi_patch = Some(dxgk_ddi_patch);
            table.dxgk_ddi_submit_command = Some(dxgk_ddi_submit_command);
            table.dxgk_ddi_preempt_command = Some(dxgk_ddi_preempt_command);
            table.dxgk_ddi_build_paging_buffer = Some(dxgk_ddi_build_paging_buffer);
            table.dxgk_ddi_set_palette = Some(dxgk_ddi_set_palette);
            table.dxgk_ddi_set_pointer_position = Some(dxgk_ddi_set_pointer_position);
            table.dxgk_ddi_set_pointer_shape = Some(dxgk_ddi_set_pointer_shape);
            table.dxgk_ddi_reset_from_timeout = Some(dxgk_ddi_reset_from_timeout);
            table.dxgk_ddi_restart_from_timeout = Some(dxgk_ddi_restart_from_timeout);
            table.dxgk_ddi_escape = Some(dxgk_ddi_escape);
            table.dxgk_ddi_collect_dbg_info = Some(dxgk_ddi_collect_dbg_info);
            table.dxgk_ddi_query_current_fence = Some(dxgk_ddi_query_current_fence);
            table.dxgk_ddi_is_supported_vid_pn = Some(dxgk_ddi_is_supported_vid_pn);
            table.dxgk_ddi_recommend_functional_vid_pn = Some(dxgk_ddi_recommend_functional_vid_pn);
            table.dxgk_ddi_enum_vid_pn_cofunc_modality = Some(dxgk_ddi_enum_vid_pn_cofunc_modality);
            table.dxgk_ddi_set_vid_pn_source_address = Some(dxgk_ddi_set_vid_pn_source_address);
            table.dxgk_ddi_set_vid_pn_source_visibility =
                Some(dxgk_ddi_set_vid_pn_source_visibility);
            table.dxgk_ddi_commit_vid_pn = Some(dxgk_ddi_commit_vid_pn);
            table.dxgk_ddi_update_active_vid_pn_present_path =
                Some(dxgk_ddi_update_active_vid_pn_present_path);
            table.dxgk_ddi_recommend_monitor_modes = Some(dxgk_ddi_recommend_monitor_modes);
            table.dxgk_ddi_recommend_vid_pn_topology = Some(dxgk_ddi_recommend_vid_pn_topology);
            table.dxgk_ddi_get_scan_line = Some(dxgk_ddi_get_scan_line);
            table.dxgk_ddi_control_interrupt = Some(dxgk_ddi_control_interrupt);
            table.dxgk_ddi_destroy_device = Some(dxgk_ddi_destroy_device);
            table.dxgk_ddi_open_allocation = Some(dxgk_ddi_open_allocation);
            table.dxgk_ddi_close_allocation = Some(dxgk_ddi_close_allocation);
            table.dxgk_ddi_render = Some(dxgk_ddi_render);
            table.dxgk_ddi_present = Some(dxgk_ddi_present);
            table.dxgk_ddi_create_context = Some(dxgk_ddi_create_context);
            table.dxgk_ddi_destroy_context = Some(dxgk_ddi_destroy_context);
            table.dxgk_ddi_query_vid_pn_hw_capability = Some(dxgk_ddi_query_vid_pn_hw_capability);
            table.dxgk_ddi_query_dependent_engine_group =
                Some(dxgk_ddi_query_dependent_engine_group);
            table.dxgk_ddi_query_engine_status = Some(dxgk_ddi_query_engine_status);
            table.dxgk_ddi_reset_engine = Some(dxgk_ddi_reset_engine);
            table.dxgk_ddi_stop_device_and_release_post_display_ownership =
                Some(dxgk_ddi_stop_device_and_release_post_display_ownership);
            table.dxgk_ddi_system_display_enable = Some(dxgk_ddi_system_display_enable);
            table.dxgk_ddi_system_display_write = Some(dxgk_ddi_system_display_write);
            table.dxgk_ddi_cancel_command = Some(dxgk_ddi_cancel_command);
            table.dxgk_ddi_notify_surprise_removal = Some(dxgk_ddi_notify_surprise_removal);
            table.dxgk_ddi_get_node_metadata = Some(dxgk_ddi_get_node_metadata);
            table.dxgk_ddi_control_interrupt2 = Some(dxgk_ddi_control_interrupt2);
            table.dxgk_ddi_calibrate_gpu_clock = Some(dxgk_ddi_calibrate_gpu_clock);
            table.dxgk_ddi_submit_command_virtual = Some(dxgk_ddi_submit_command_virtual);
            table.dxgk_ddi_set_root_page_table = Some(dxgk_ddi_set_root_page_table);
            table.dxgk_ddi_get_root_page_table_size = Some(dxgk_ddi_get_root_page_table_size);
            table.dxgk_ddi_map_cpu_host_aperture = Some(dxgk_ddi_map_cpu_host_aperture);
            table.dxgk_ddi_unmap_cpu_host_aperture = Some(dxgk_ddi_unmap_cpu_host_aperture);
            table.dxgk_ddi_create_process = Some(dxgk_ddi_create_process);
            table.dxgk_ddi_destroy_process = Some(dxgk_ddi_destroy_process);
            table.dxgk_ddi_set_stable_power_state = Some(dxgk_ddi_set_stable_power_state);
            table.dxgk_ddi_set_vid_pn_source_address_mpo3 =
                Some(dxgk_ddi_set_vid_pn_source_address_mpo3);
            table.dxgk_ddi_create_hw_context = Some(dxgk_ddi_create_hw_context);
            table.dxgk_ddi_destroy_hw_context = Some(dxgk_ddi_destroy_hw_context);
            table.dxgk_ddi_create_hw_queue = Some(dxgk_ddi_create_hw_queue);
            table.dxgk_ddi_destroy_hw_queue = Some(dxgk_ddi_destroy_hw_queue);
            table.dxgk_ddi_submit_command_to_hw_queue = Some(dxgk_ddi_submit_command_to_hw_queue);
            table.dxgk_ddi_reset_hw_engine = Some(dxgk_ddi_reset_hw_engine);
            table.dxgk_ddi_set_timings_from_vid_pn = Some(dxgk_ddi_set_timings_from_vid_pn);
            table.dxgk_ddi_set_target_gamma = Some(dxgk_ddi_set_target_gamma);
            table.dxgk_ddi_set_target_content_type = Some(dxgk_ddi_set_target_content_type);
            table.dxgk_ddi_set_target_analog_copy_protection =
                Some(dxgk_ddi_set_target_analog_copy_protection);
            table.dxgk_ddi_set_target_adjusted_colorimetry =
                Some(dxgk_ddi_set_target_adjusted_colorimetry);
            table.dxgk_ddi_display_detect_control = Some(dxgk_ddi_display_detect_control);
            table.dxgk_ddi_query_connection_change = Some(dxgk_ddi_query_connection_change);
            table.dxgk_ddi_exchange_pre_start_info = Some(dxgk_ddi_exchange_pre_start_info);
            table.dxgk_ddi_signal_monitored_fence = Some(dxgk_ddi_signal_monitored_fence);
            table.dxgk_ddi_present_to_hw_queue = Some(dxgk_ddi_present_to_hw_queue);
            table.dxgk_ddi_control_interrupt3 = Some(dxgk_ddi_control_interrupt3);
        }
    }
}

/// Sends an internal IOCTL to `\Device\DxgKrnl` requesting the 8-byte `pfnDxgkInitialize` pointer.
unsafe fn query_dxgkrnl_init_fn(
    dev_obj: *mut DeviceObject,
    ioctl_code: u32,
) -> Result<DxgkInitializeFn, NtStatus> {
    let mut pfn_raw: usize = 0;
    let mut event = KEvent::zeroed();
    let mut iosb = IoStatusBlock::default();
    unsafe { KeInitializeEvent(&mut event, 0, 0) };

    let irp = unsafe {
        IoBuildDeviceIoControlRequest(
            ioctl_code,
            dev_obj,
            core::ptr::null_mut(),
            0,
            (&mut pfn_raw as *mut usize).cast::<c_void>(),
            size_of::<usize>() as u32,
            1, // InternalDeviceIoControl
            &mut event,
            &mut iosb,
        )
    };
    if irp.is_null() {
        return Err(NtStatus::INSUFFICIENT_RESOURCES);
    }

    let call_st = unsafe { IofCallDriver(dev_obj, irp) };
    let final_st = if call_st == NtStatus::PENDING.raw() {
        unsafe {
            KeWaitForSingleObject(
                (&mut event as *mut KEvent).cast(),
                0,
                0,
                0,
                core::ptr::null(),
            );
        }
        NtStatus(iosb.status)
    } else {
        NtStatus(call_st)
    };

    if !final_st.is_success() {
        return Err(final_st);
    }
    if pfn_raw == 0 {
        return Err(NtStatus::UNSUCCESSFUL);
    }
    Ok(unsafe { core::mem::transmute::<usize, DxgkInitializeFn>(pfn_raw) })
}

/// Exact REA-verified `displib!DxgkInitialize` sequence (`0x1400e2b1c`).
pub unsafe fn dxgk_initialize(
    driver_object: *mut DriverObject,
    registry_path: *const UnicodeString,
    init_data: *mut DriverInitializationData,
) -> NtStatus {
    if driver_object.is_null() || registry_path.is_null() || init_data.is_null() {
        return NtStatus::INVALID_PARAMETER;
    }
    let version = unsafe { (*init_data).version };
    if !is_supported_dxgk_interface_version(version) {
        return NtStatus::REVISION_MISMATCH;
    }

    const DXGKRNL_NAME: [u16; 16] = [
        b'\\' as u16,
        b'D' as u16,
        b'e' as u16,
        b'v' as u16,
        b'i' as u16,
        b'c' as u16,
        b'e' as u16,
        b'\\' as u16,
        b'D' as u16,
        b'x' as u16,
        b'g' as u16,
        b'K' as u16,
        b'r' as u16,
        b'n' as u16,
        b'l' as u16,
        0,
    ];

    let mut dev_name = UnicodeString::empty();
    unsafe { RtlInitUnicodeString(&mut dev_name, DXGKRNL_NAME.as_ptr()) };

    let mut file_obj: *mut FileObject = core::ptr::null_mut();
    let mut dev_obj: *mut DeviceObject = core::ptr::null_mut();
    let st = unsafe {
        IoGetDeviceObjectPointer(
            &dev_name,
            0xC000_0000, // GENERIC_READ | GENERIC_WRITE
            &mut file_obj,
            &mut dev_obj,
        )
    };
    if st < 0 || dev_obj.is_null() {
        return NtStatus(st);
    }

    let pfn_res = match unsafe { query_dxgkrnl_init_fn(dev_obj, IOCTL_DXGK_INITIALIZE_V2) } {
        Err(NtStatus::INVALID_DEVICE_REQUEST) => unsafe {
            query_dxgkrnl_init_fn(dev_obj, IOCTL_DXGK_INITIALIZE_V1)
        },
        other => other,
    };

    unsafe { ObfDereferenceObject(file_obj.cast()) };

    match pfn_res {
        Ok(pfn) => NtStatus(unsafe { pfn(driver_object, registry_path, init_data) }),
        Err(err) => err,
    }
}

/// Allocates `DriverInitializationData` in NonPagedPool, populates it, runs `dxgk_initialize`,
/// hooks `\Device\NvAdminDevice`, and frees the init table.
pub unsafe fn initialize_miniport_driver(
    driver_object: *mut DriverObject,
    registry_path: *const UnicodeString,
) -> NtStatus {
    unsafe { klog::init() };
    let raw = unsafe {
        ExAllocatePool2(
            POOL_FLAG_NON_PAGED,
            size_of::<DriverInitializationData>(),
            NVWIN_POOL_TAG,
        )
    };
    if raw.is_null() {
        return NtStatus::INSUFFICIENT_RESOURCES;
    }

    let init_data = raw.cast::<DriverInitializationData>();
    unsafe { DriverInitializationData::init_in_place(init_data) };
    let ddi_ver = unsafe { (*init_data).version };
    let status = unsafe { dxgk_initialize(driver_object, registry_path, init_data) };
    klog::record(
        b"DxgkInit",
        u64::from(ddi_ver),
        u64::from(status.raw() as u32),
        0,
        0,
    );
    unsafe {
        DbgPrintEx(
            DPFLTR_IHVVIDEO_ID,
            DPFLTR_ERROR_LEVEL,
            c"[nvdriver_wddm] DriverEntry DxgkInitialize(ver=0x%x) -> 0x%08x\n"
                .as_ptr()
                .cast(),
            DXGKDDI_INTERFACE_VERSION_WDDM2_0,
            status.raw() as u32,
        );
    }
    unsafe { ExFreePoolWithTag(raw, NVWIN_POOL_TAG) };
    if status.is_success() {
        let hook_st = unsafe { hook_major_functions(driver_object) };
        klog::record(b"HookMJ", u64::from(hook_st.raw() as u32), 0, 0, 0);
    }
    status
}

unsafe extern "system" fn dxgk_ddi_add_device(
    physical_device_object: *mut DeviceObject,
    miniport_device_context: *mut Pvoid,
) -> NtStatusRaw {
    if physical_device_object.is_null() || miniport_device_context.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }

    let raw = unsafe {
        ExAllocatePool2(
            POOL_FLAG_NON_PAGED,
            size_of::<WddmAdapterContext>(),
            NVWIN_POOL_TAG,
        )
    };
    if raw.is_null() {
        return NtStatus::INSUFFICIENT_RESOURCES.raw();
    }

    let ctx = raw.cast::<WddmAdapterContext>();
    unsafe {
        core::ptr::write_bytes(ctx, 0, 1);
        let c = &mut *ctx;
        c.physical_device_object = physical_device_object;
        c.dxgk_interface = DxgkInterface::empty();
        c.state_lock = SpinLock::uninit();
        c.state_lock.init();
        c.bar0_map = MappedBar0::unmapped();
        c.bar1_pa = 0;
        c.bar1_size = 0;
        // ExAllocatePool2 returns zeroed pool. Explicitly initialize the large
        // queue in place so kernel stack never holds an array-sized temporary.
        core::ptr::write_bytes(core::ptr::addr_of_mut!(c.d3d_q), 0, 1);
        c.d3d_q_head = [const { AtomicU32::new(0) }; D3D_Q_NODE_COUNT];
        c.d3d_q_tail = [const { AtomicU32::new(0) }; D3D_Q_NODE_COUNT];
        c.preempt = [const { PendingPreempt::empty() }; D3D_Q_NODE_COUNT];
        c.node_hw_state = [const { AtomicU32::new(0) }; D3D_Q_NODE_COUNT];
        // The pool block is zeroed. Initialize the task table in place.
        core::ptr::write_bytes(core::ptr::addr_of_mut!(c.bind_tasks), 0, 1);
        c.bind_thread = core::ptr::null_mut();
        c.bind_stop = AtomicU32::new(0);
        c.admin_users = AtomicU32::new(0);
        c.last_notified_node_fence = [const { AtomicU32::new(0) }; 4];
        c.last_reportable_node_fence = [const { AtomicU32::new(0) }; 4];
        c.gsp_session = GspRuntimeSession::alloc_uninit();
        c.hw_exec = HwExecManager::alloc_uninit();
        c.adapter = GpuAdapter::new_added();
        c.rm_server.init_zeroed();
        c.wddm_state.init_zeroed();
        c.display.init_zeroed();
        *miniport_device_context = raw;
    }
    LIVE_ADAPTER_COUNT.fetch_add(1, Ordering::AcqRel);
    let admin_st = unsafe { ensure_admin_device_created() };
    klog::record(b"AddDevice", u64::from(admin_st.raw() as u32), 0, 0, 0);
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_start_device(
    miniport_device_context: Pvoid,
    dxgk_start_info: *const DxgkStartInfo,
    dxgk_interface: *const DxgkInterface,
    number_of_video_present_sources: *mut u32,
    number_of_children: *mut u32,
) -> NtStatusRaw {
    if miniport_device_context.is_null() || dxgk_start_info.is_null() || dxgk_interface.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }

    let required_queue = unsafe { (*dxgk_start_info).required_dma_queue_entry };
    klog::record(
        b"DmaQNeed",
        u64::from(required_queue),
        u64::from(D3D_Q_NODE_CAPACITY),
        u64::from(D3D_Q_CAPACITY),
        0,
    );
    if required_queue > D3D_Q_NODE_CAPACITY {
        return NtStatus::INSUFFICIENT_RESOURCES.raw();
    }

    let ctx = unsafe { &mut *miniport_device_context.cast::<WddmAdapterContext>() };
    if ctx.admin_users.load(Ordering::Acquire) != 0 {
        return NtStatus::UNSUCCESSFUL.raw();
    }
    if ctx.hw_exec.is_null() {
        ctx.hw_exec = unsafe { HwExecManager::alloc_uninit() };
        if ctx.hw_exec.is_null() {
            return NtStatus::INSUFFICIENT_RESOURCES.raw();
        }
    }
    ctx.dxgk_interface = unsafe { *dxgk_interface };
    for f in &ctx.last_notified_node_fence {
        f.store(0, Ordering::Release);
    }
    for f in &ctx.last_reportable_node_fence {
        f.store(0, Ordering::Release);
    }
    for f in &ctx.last_completed_fence {
        f.store(0, Ordering::Release);
    }
    for node in 0..D3D_Q_NODE_COUNT {
        ctx.d3d_q_head[node].store(0, Ordering::Release);
        ctx.d3d_q_tail[node].store(0, Ordering::Release);
        ctx.preempt[node].active.store(0, Ordering::Release);
        ctx.preempt[node].next_active.store(0, Ordering::Release);
        ctx.node_hw_state[node].store(0, Ordering::Release);
    }
    for task in &mut ctx.bind_tasks {
        *task = PendingBind::empty();
    }
    ctx.bind_stop.store(0, Ordering::Release);
    ctx.gsp_lock.store(0, Ordering::Release);

    // Query translated PCI BAR resources via `DXGKRNL_INTERFACE::DxgkCbGetDeviceInformation` (`+0x18`).
    let mut dev_info = DxgkDeviceInfo {
        miniport_device_context: core::ptr::null_mut(),
        physical_device_object: core::ptr::null_mut(),
        device_registry_path: UnicodeString::empty(),
        translated_resource_list: core::ptr::null(),
        system_memory_size: 0,
        highest_physical_address: 0,
        agp_aperture_base: 0,
        agp_aperture_size: 0,
        docking_state: 0,
        _pad: 0,
    };
    if let Some(get_info) = ctx.dxgk_interface.dxgk_cb_get_device_information {
        let st = unsafe { get_info(ctx.dxgk_interface.device_handle, &mut dev_info) };
        klog::record(
            b"GetDevInf",
            u64::from(st as u32),
            dev_info.translated_resource_list as u64,
            0,
            0,
        );
        if st < 0 {
            return st;
        }
    }

    let (bar0, bar1, bar2) =
        unsafe { extract_all_bars_from_cm_resource_list(dev_info.translated_resource_list) };
    klog::record_u64x2(b"StartBAR0", bar0.physical_address, bar0.size);
    ctx.bar1_pa = bar1.physical_address;
    ctx.bar1_size = bar1.size;
    klog::record_u64x2(b"StartBAR1", bar1.physical_address, bar1.size);
    klog::record_u64x2(b"StartBAR2", bar2.physical_address, bar2.size);
    unsafe {
        DbgPrintEx(
            DPFLTR_IHVVIDEO_ID,
            DPFLTR_ERROR_LEVEL,
            c"[nvdriver_wddm] StartDevice BAR0=0x%llx(0x%llx) BAR1=0x%llx(0x%llx) BAR2=0x%llx(0x%llx)\n"
                .as_ptr()
                .cast(),
            bar0.physical_address,
            bar0.size,
            bar1.physical_address,
            bar1.size,
            bar2.physical_address,
            bar2.size,
        );
    }
    let Some(mapped) = (unsafe { MappedBar0::map(bar0) }) else {
        return NtStatus::INSUFFICIENT_RESOURCES.raw();
    };
    ctx.bar0_map = mapped;

    let identity = match ctx
        .adapter
        .start_with_bars_mmio(bar0, bar1, bar2, &ctx.bar0_map)
    {
        Ok(id) => id,
        Err(nv_err) => {
            klog::record(b"ProbeErr", u64::from(nv_err.0), 0, 0, 0);
            unsafe {
                DbgPrintEx(
                    DPFLTR_IHVVIDEO_ID,
                    DPFLTR_ERROR_LEVEL,
                    c"[nvdriver_wddm] StartDevice probe failed nv=0x%x\n"
                        .as_ptr()
                        .cast(),
                    nv_err.0,
                );
                ctx.bar0_map.unmap();
            }
            return NtStatus::from_nv_status(nv_err).raw();
        }
    };

    klog::record(
        b"ProbeOK",
        u64::from(identity.boot0),
        u64::from(identity.boot42),
        u64::from(identity.boot_id.chip_id),
        u64::from(identity.arch_family as u32),
    );

    unsafe {
        DbgPrintEx(
            DPFLTR_IHVVIDEO_ID,
            DPFLTR_ERROR_LEVEL,
            c"[nvdriver_wddm] StartDevice probed boot0=0x%08x boot42=0x%08x chip_id=0x%x arch=%u\n"
                .as_ptr()
                .cast(),
            identity.boot0,
            identity.boot42,
            identity.boot_id.chip_id,
            identity.arch_family as u32,
        );
    }

    // Attempt live DriverStore GSP-RM boot (coherent DMA + FSP CoT + WPR2 + LibOS3 + R620 MCTP).
    // Pre-GSP GPUs or unstaged environments cleanly fall back to local RmServer mode.
    let mut live_vram_bytes = 0;
    if !ctx.gsp_session.is_null() {
        let mut sbr_restart_pending = false;
        if identity.arch_family == nv_win_core::gpu::chip_arch::ArchFamily::Blackwell2 {
            // Wait up to 6 seconds for FSP GFW/ROM boot to finish (`THERM_FSP_BOOT_COMPLETE == 0xff`).
            // Right after a PCIe Secondary Bus Reset, FSP temporarily holds `WPR2_LO=0, WPR2_HI=0x0e00`
            // until FSP boot completes and clears WPR2 to `0x7ffffe00..0x0`.
            let mut waited_ms: u32 = 0;
            let mut fsp_done = ctx
                .bar0_map
                .read32(nv_win_core::gpu::fsp::THERM_FSP_BOOT_COMPLETE);
            let wait_50ms: i64 = -500_000;
            while (fsp_done & 0xff) != nv_win_core::gpu::fsp::FSP_BOOT_SUCCESS && waited_ms < 6_000
            {
                unsafe { crate::nt::KeDelayExecutionThread(0, 0, &wait_50ms) };
                waited_ms += 50;
                fsp_done = ctx
                    .bar0_map
                    .read32(nv_win_core::gpu::fsp::THERM_FSP_BOOT_COMPLETE);
            }
            let wpr_lo = ctx
                .bar0_map
                .read32(nv_win_core::gpu::gsp_boot::NV_PFB_PRI_MMU_WPR2_ADDR_LO);
            let wpr_hi = ctx
                .bar0_map
                .read32(nv_win_core::gpu::gsp_boot::NV_PFB_PRI_MMU_WPR2_ADDR_HI);
            klog::record(
                b"FspWait",
                u64::from(waited_ms),
                u64::from(fsp_done),
                u64::from(wpr_lo),
                u64::from(wpr_hi),
            );

            // If FSP boot is complete AND WPR2 is still latched from a prior abnormal GSP shutdown,
            // invoke Windows `pci.sys`'s sanctioned `GUID_DEVICE_RESET_INTERFACE_STANDARD` V2 reset
            // to clear WPR2 cleanly without rebooting the VM.
            if (fsp_done & 0xff) == nv_win_core::gpu::fsp::FSP_BOOT_SUCCESS
                && nv_win_core::gpu::gsp_boot::is_wpr2_up(&ctx.bar0_map)
            {
                klog::record(b"FlrTrig", u64::from(wpr_lo), u64::from(wpr_hi), 0, 0);
                unsafe { ctx.bar0_map.unmap() };
                let flr_st = unsafe { try_function_level_reset(ctx.physical_device_object) };
                if flr_st == crate::nt::STATUS_PENDING {
                    // Async `SecondaryBusReset` causes Windows PnP to immediately Stop/Remove/Start
                    // this device stack onto the freshly reset GPU; skip GSP boot on the dying instance.
                    klog::record(b"FlrPend", u64::from(flr_st as u32), 0, 0, 0);
                    sbr_restart_pending = true;
                } else {
                    let wait_250ms: i64 = -2_500_000;
                    unsafe { crate::nt::KeDelayExecutionThread(0, 0, &wait_250ms) };
                    if let Some(remapped) = unsafe { MappedBar0::map(bar0) } {
                        ctx.bar0_map = remapped;
                        if flr_st == NtStatus::SUCCESS.raw() {
                            unsafe {
                                (*ctx.gsp_session).release_dma_after_reset(&mut ctx.bar0_map)
                            };
                        }
                        let mut post_ms: u32 = 0;
                        let mut post_fsp = ctx
                            .bar0_map
                            .read32(nv_win_core::gpu::fsp::THERM_FSP_BOOT_COMPLETE);
                        while (post_fsp & 0xff) != nv_win_core::gpu::fsp::FSP_BOOT_SUCCESS
                            && post_ms < 6_000
                        {
                            unsafe { crate::nt::KeDelayExecutionThread(0, 0, &wait_50ms) };
                            post_ms += 50;
                            post_fsp = ctx
                                .bar0_map
                                .read32(nv_win_core::gpu::fsp::THERM_FSP_BOOT_COMPLETE);
                        }
                        klog::record(
                            b"FlrPost",
                            u64::from(flr_st as u32),
                            u64::from(post_fsp),
                            u64::from(
                                ctx.bar0_map.read32(
                                    nv_win_core::gpu::gsp_boot::NV_PFB_PRI_MMU_WPR2_ADDR_LO,
                                ),
                            ),
                            u64::from(
                                ctx.bar0_map.read32(
                                    nv_win_core::gpu::gsp_boot::NV_PFB_PRI_MMU_WPR2_ADDR_HI,
                                ),
                            ),
                        );
                    }
                }
            }
        }
        if !sbr_restart_pending {
            let pci_bus = if !dev_info.translated_resource_list.is_null() {
                let rl = unsafe { &*dev_info.translated_resource_list };
                if rl.count > 0 {
                    rl.list[0].bus_number
                } else {
                    0
                }
            } else {
                0
            };
            if pci_bus != 0 {
                ctx.rm_server.set_gpu_id(pci_bus << 8);
            }
            let gsp = unsafe { &mut *ctx.gsp_session };
            let mut gsp_res = unsafe {
                gsp.try_start_live(&mut ctx.bar0_map, identity, bar0, bar1, bar2, pci_bus)
            };
            // If GSP boot failed (e.g. prior FECS/GR fault left GPU dirty even with WPR2 clear),
            // trigger sanctioned PCIe FLR/SBR via pci.sys and retry GSP boot once.
            if !gsp.ready && matches!(gsp_res, Err(GspStartError::Boot(_))) {
                klog::record(b"GspFlr", 1, 0, 0, 0);
                unsafe { ctx.bar0_map.unmap() };
                let flr_st = unsafe { try_function_level_reset(ctx.physical_device_object) };
                if flr_st == crate::nt::STATUS_PENDING {
                    klog::record(b"FlrPend", u64::from(flr_st as u32), 1, 0, 0);
                } else if flr_st != NtStatus::SUCCESS.raw() {
                    // An unsuccessful or timed-out reset cannot make retained GSP DMA safe to free.
                    klog::record(b"GspNoRst", u64::from(flr_st as u32), 0, 0, 0);
                    if let Some(remapped) = unsafe { MappedBar0::map(bar0) } {
                        ctx.bar0_map = remapped;
                    }
                } else {
                    let wait_250ms: i64 = -2_500_000;
                    let wait_50ms: i64 = -500_000;
                    unsafe { crate::nt::KeDelayExecutionThread(0, 0, &wait_250ms) };
                    if let Some(remapped) = unsafe { MappedBar0::map(bar0) } {
                        ctx.bar0_map = remapped;
                        unsafe { gsp.release_dma_after_reset(&mut ctx.bar0_map) };
                        let mut post_ms: u32 = 0;
                        while (ctx
                            .bar0_map
                            .read32(nv_win_core::gpu::fsp::THERM_FSP_BOOT_COMPLETE)
                            & 0xff)
                            != nv_win_core::gpu::fsp::FSP_BOOT_SUCCESS
                            && post_ms < 6_000
                        {
                            unsafe { crate::nt::KeDelayExecutionThread(0, 0, &wait_50ms) };
                            post_ms += 50;
                        }
                        gsp_res = unsafe {
                            gsp.try_start_live(
                                &mut ctx.bar0_map,
                                identity,
                                bar0,
                                bar1,
                                bar2,
                                pci_bus,
                            )
                        };
                    }
                }
            }
            if gsp.ready {
                live_vram_bytes = gsp.static_info.fb_length;
            }
            // Ensure GB202 BAR1 is in PHYSICAL VID_MEM mode (base 0) so CPU BAR1 writes
            // (D3DKMTLock2 on Segment 1) land 1:1 at the exact VRAM offset mapped by GPU PTEs.
            let b1_lo_before = ctx.bar0_map.read32(0x00b8_0f60);
            if gsp.ready && b1_lo_before != u32::MAX && (b1_lo_before & 0x200) != 0 {
                ctx.bar0_map.write32(0x00b8_0f60, 0);
                ctx.bar0_map.write32(0x00b8_0f64, 0);
                let mut spins = 0u32;
                while (ctx.bar0_map.read32(0x00b8_0f60) & 0x3) != 0 && spins < 10_000 {
                    core::hint::spin_loop();
                    spins += 1;
                }
            }
            let b1_lo_after = ctx.bar0_map.read32(0x00b8_0f60);
            let (mut b1_orig, mut b1_rd) = (0u32, 0u32);
            if gsp.ready && bar1.physical_address != 0 {
                let p = unsafe {
                    crate::nt::MmMapIoSpaceEx(
                        bar1.physical_address + 0x0010_0000,
                        0x1000,
                        crate::nt::PAGE_READWRITE | crate::nt::PAGE_NOCACHE,
                    )
                };
                if !p.is_null() {
                    let u = p.cast::<u32>();
                    b1_orig = unsafe { core::ptr::read_volatile(u) };
                    unsafe { core::ptr::write_volatile(u, 0x1234_5678) };
                    b1_rd = unsafe { core::ptr::read_volatile(u) };
                    unsafe { core::ptr::write_volatile(u, b1_orig) };
                    unsafe { crate::nt::MmUnmapIoSpace(p, 0x1000) };
                }
            }
            klog::record(
                b"Bar1Cfg",
                u64::from(b1_lo_before),
                u64::from(b1_lo_after),
                u64::from(b1_orig),
                u64::from(b1_rd),
            );
            klog::record(
                b"GspDone",
                u64::from(gsp.ready),
                u64::from(gsp_res.err().map_or(0u32, |e| e.status().0)),
                u64::from(pci_bus),
                u64::from(b1_lo_after),
            );
            unsafe {
                DbgPrintEx(
                    DPFLTR_IHVVIDEO_ID,
                    DPFLTR_ERROR_LEVEL,
                    c"[nvdriver_wddm] StartDevice GSP ready=%u res=0x%x\n"
                        .as_ptr()
                        .cast(),
                    u32::from(gsp.ready),
                    gsp_res.err().map_or(0u32, |e| e.status().0),
                );
            }
        }
    }

    ctx.rm_server
        .set_adapter_pci_config(PciConfigIdentity::read(&ctx.bar0_map));
    ctx.rm_server.set_vram_total(live_vram_bytes);
    set_active_adapter_ctx(ctx as *mut WddmAdapterContext);
    if !unsafe { start_hw_completion_poller(ctx) } {
        let cleanup = unsafe { dxgk_ddi_stop_device(miniport_device_context) };
        if cleanup != NtStatus::SUCCESS.raw() {
            return cleanup;
        }
        return NtStatus::INSUFFICIENT_RESOURCES.raw();
    }
    if !unsafe { start_channel_bind_worker(ctx) } {
        let cleanup = unsafe { dxgk_ddi_stop_device(miniport_device_context) };
        if cleanup != NtStatus::SUCCESS.raw() {
            return cleanup;
        }
        return NtStatus::INSUFFICIENT_RESOURCES.raw();
    }

    if !number_of_video_present_sources.is_null() {
        unsafe { *number_of_video_present_sources = 1 };
    }
    if !number_of_children.is_null() {
        unsafe { *number_of_children = 1 };
    }
    unsafe { klog::flush_to_file() };
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_stop_device(miniport_device_context: Pvoid) -> NtStatusRaw {
    klog::record(b"StopDevice", 0, 0, 0, 0);
    if miniport_device_context.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let ctx_ptr = miniport_device_context.cast::<WddmAdapterContext>();
    if !begin_admin_stop(ctx_ptr) {
        return NtStatus::UNSUCCESSFUL.raw();
    }
    let ctx = unsafe { &mut *ctx_ptr };
    let bind_joined = unsafe { stop_channel_bind_worker(ctx) };
    let poller_joined = unsafe { stop_hw_completion_poller(ctx) };
    if !bind_joined || !poller_joined {
        return NtStatus::UNSUCCESSFUL.raw();
    }
    for f in &ctx.last_notified_node_fence {
        f.store(0, Ordering::Release);
    }
    for f in &ctx.last_reportable_node_fence {
        f.store(0, Ordering::Release);
    }
    for f in &ctx.last_completed_fence {
        f.store(0, Ordering::Release);
    }
    for node in 0..D3D_Q_NODE_COUNT {
        ctx.d3d_q_head[node].store(0, Ordering::Release);
        ctx.d3d_q_tail[node].store(0, Ordering::Release);
        ctx.preempt[node].active.store(0, Ordering::Release);
        ctx.preempt[node].next_active.store(0, Ordering::Release);
        ctx.node_hw_state[node].store(0, Ordering::Release);
    }
    let _gsp_guard = GspLockGuard::acquire(&ctx.gsp_lock);
    if !ctx.hw_exec.is_null() {
        let gsp_opt = if ctx.gsp_session.is_null() {
            None
        } else {
            Some(unsafe { &mut *ctx.gsp_session })
        };
        if !unsafe { HwExecManager::teardown_and_free(ctx.hw_exec, gsp_opt, &mut ctx.bar0_map) } {
            klog::record(b"HwTeardown", 0, 0, 0, 0);
            return NtStatus::UNSUCCESSFUL.raw();
        }
        ctx.hw_exec = core::ptr::null_mut();
    }
    if !ctx.gsp_session.is_null() {
        unsafe { (*ctx.gsp_session).stop_live(&mut ctx.bar0_map) };
    }
    ctx.rm_server.set_adapter_pci_config(None);
    ctx.adapter.stop();
    unsafe { ctx.bar0_map.unmap() };
    unsafe { klog::flush_to_file() };
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_remove_device(miniport_device_context: Pvoid) -> NtStatusRaw {
    klog::record(b"RemoveDevice", 0, 0, 0, 0);
    unsafe { klog::flush_to_file() };
    if miniport_device_context.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let ctx_ptr = miniport_device_context.cast::<WddmAdapterContext>();
    clear_active_adapter_ctx(ctx_ptr);
    let ctx = unsafe { &mut *ctx_ptr };
    if !ctx.hw_exec.is_null()
        || !ctx.bind_thread.is_null()
        || !ctx.poller_thread.is_null()
        || ctx.admin_users.load(Ordering::Acquire) != 0
        || (!ctx.gsp_session.is_null() && unsafe { (*ctx.gsp_session).ready })
    {
        let status = unsafe { dxgk_ddi_stop_device(miniport_device_context) };
        if status != NtStatus::SUCCESS.raw() {
            return status;
        }
    }
    if !ctx.gsp_session.is_null() {
        unsafe { GspRuntimeSession::destroy(ctx.gsp_session) };
        ctx.gsp_session = core::ptr::null_mut();
    }
    ctx.adapter.remove();
    unsafe { ctx.bar0_map.unmap() };
    unsafe { ExFreePoolWithTag(miniport_device_context, NVWIN_POOL_TAG) };
    if LIVE_ADAPTER_COUNT.fetch_sub(1, Ordering::AcqRel) == 1 {
        unsafe { destroy_admin_device() };
    }
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_dispatch_io_request(
    _miniport_device_context: Pvoid,
    _vid_pn_source_id: u32,
    _video_request_packet: Pvoid,
) -> NtStatusRaw {
    NtStatus::NOT_SUPPORTED.raw()
}

unsafe extern "system" fn dxgk_ddi_query_child_relations(
    miniport_device_context: Pvoid,
    child_relations: Pvoid,
    child_relations_size: u32,
) -> NtStatusRaw {
    // Exact x64 WDK `sizeof(DXGK_CHILD_DESCRIPTOR) == 0x1c` (28 B).
    // `StartDevice` reports `*number_of_children = 1`, so `dxgkrnl` allocates `2 * 0x1c = 0x38` B
    // (1 child descriptor + 1 zero-terminated `TypeUninitialized` sentinel).
    const CHILD_DESC_SIZE: usize = 0x1c;
    if miniport_device_context.is_null()
        || child_relations.is_null()
        || (child_relations_size as usize) < CHILD_DESC_SIZE * 2
    {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let buf = unsafe {
        core::slice::from_raw_parts_mut(child_relations.cast::<u8>(), child_relations_size as usize)
    };
    for b in buf.iter_mut() {
        *b = core::hint::black_box(0);
    }
    // Entry 0: TypeVideoOutput (1), DisplayPortExternal (10), MOA_NONE (1),
    // HpdAwarenessPolled (3), AcpiUid = 0, ChildUid = 0x100.
    buf[0x00..0x04].copy_from_slice(&1u32.to_le_bytes()); // ChildDeviceType = TypeVideoOutput
    buf[0x04..0x08].copy_from_slice(&10u32.to_le_bytes()); // InterfaceTechnology = DisplayPortExternal
    buf[0x08..0x0c].copy_from_slice(&1u32.to_le_bytes()); // MonitorOrientationAwareness = D3DKMDT_MOA_NONE
    buf[0x0c] = 0; // SupportsSdtvModes = FALSE
    buf[0x10..0x14].copy_from_slice(&3u32.to_le_bytes()); // HpdAwareness = HpdAwarenessPolled
    buf[0x14..0x18].copy_from_slice(&0u32.to_le_bytes()); // AcpiUid = 0
    buf[0x18..0x1c].copy_from_slice(&0x100u32.to_le_bytes()); // ChildUid = 0x100
    klog::record(b"ChildRel", u64::from(child_relations_size), 0, 0, 0);
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_query_child_status(
    miniport_device_context: Pvoid,
    child_status: *mut DxgkChildStatus,
    _non_destructive_only: u8,
) -> NtStatusRaw {
    if miniport_device_context.is_null() || child_status.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let ctx = unsafe { &*miniport_device_context.cast::<WddmAdapterContext>() };
    let uid = unsafe { (*child_status).child_uid };
    let connected = ctx
        .display
        .heads
        .iter()
        .any(|h| h.target_uid == uid && h.connected);
    unsafe { (*child_status).value = u8::from(connected) };
    klog::record(b"ChildStat", u64::from(uid), u64::from(connected), 0, 0);
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_query_device_descriptor(
    miniport_device_context: Pvoid,
    _child_uid: u32,
    descriptor: *mut DxgkDeviceDescriptor,
) -> NtStatusRaw {
    klog::record(b"QDevDesc", u64::from(_child_uid), 0, 0, 0);
    if miniport_device_context.is_null() || descriptor.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let ctx = unsafe { &*miniport_device_context.cast::<WddmAdapterContext>() };
    let desc = unsafe { &*descriptor };
    if desc.descriptor_buffer.is_null() || desc.descriptor_length == 0 {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let out = unsafe {
        core::slice::from_raw_parts_mut(
            desc.descriptor_buffer.cast::<u8>(),
            desc.descriptor_length as usize,
        )
    };
    match ctx.display.read_edid(desc.descriptor_offset as usize, out) {
        Ok(_) => NtStatus::SUCCESS.raw(),
        Err(e) => NtStatus::from_nv_status(e).raw(),
    }
}

unsafe extern "system" fn dxgk_ddi_recommend_functional_vid_pn(
    miniport_device_context: Pvoid,
    args: Pvoid,
) -> NtStatusRaw {
    klog::record(b"RecVidPn", 0, 0, 0, 0);
    if miniport_device_context.is_null() || args.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_is_supported_vid_pn(
    miniport_device_context: Pvoid,
    args: *mut DxgkArgIsSupportedVidPn,
) -> NtStatusRaw {
    klog::record(b"IsSupVPn", 0, 0, 0, 0);
    if miniport_device_context.is_null() || args.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    unsafe { (*args).is_vid_pn_supported = 1 };
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_recommend_monitor_modes(
    miniport_device_context: Pvoid,
    args: Pvoid,
) -> NtStatusRaw {
    if miniport_device_context.is_null() || args.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_enum_vid_pn_cofunc_modality(
    miniport_device_context: Pvoid,
    args: Pvoid,
) -> NtStatusRaw {
    if miniport_device_context.is_null() || args.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_set_vid_pn_source_address(
    miniport_device_context: Pvoid,
    args: *const DxgkArgSetVidPnSourceAddress,
) -> NtStatusRaw {
    if miniport_device_context.is_null() || args.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let ctx = unsafe { &mut *miniport_device_context.cast::<WddmAdapterContext>() };
    let arg = unsafe { &*args };
    NtStatus::from_nv_status(ctx.display.flip_primary(
        arg.vid_pn_source_id,
        arg.primary_segment,
        arg.primary_address,
        1,
        Some(&mut ctx.bar0_map),
    ))
    .raw()
}

unsafe extern "system" fn dxgk_ddi_set_vid_pn_source_address_mpo3(
    miniport_device_context: Pvoid,
    args: *mut DxgkArgSetVidPnSourceAddressMpo3,
) -> NtStatusRaw {
    if miniport_device_context.is_null() || args.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let ctx = unsafe { &mut *miniport_device_context.cast::<WddmAdapterContext>() };
    let arg = unsafe { &*args };
    NtStatus::from_nv_status(ctx.display.flip_primary(
        arg.vid_pn_source_id,
        2,
        0,
        arg.plane_count,
        Some(&mut ctx.bar0_map),
    ))
    .raw()
}

unsafe extern "system" fn dxgk_ddi_set_vid_pn_source_visibility(
    miniport_device_context: Pvoid,
    args: *const DxgkArgSetVidPnSourceVisibility,
) -> NtStatusRaw {
    if miniport_device_context.is_null() || args.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let ctx = unsafe { &mut *miniport_device_context.cast::<WddmAdapterContext>() };
    let arg = unsafe { &*args };
    let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
    NtStatus::from_nv_status(
        ctx.display
            .set_visibility(arg.vid_pn_source_id, arg.visible != 0),
    )
    .raw()
}

unsafe extern "system" fn dxgk_ddi_commit_vid_pn(
    miniport_device_context: Pvoid,
    args: Pvoid,
) -> NtStatusRaw {
    if miniport_device_context.is_null() || args.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let ctx = unsafe { &mut *miniport_device_context.cast::<WddmAdapterContext>() };
    let _gsp_guard = GspLockGuard::acquire(&ctx.gsp_lock);
    NtStatus::from_nv_status(ctx.display.commit_mode(0, DisplayMode::UHD_4K_60)).raw()
}

unsafe extern "system" fn dxgk_ddi_update_active_vid_pn_present_path(
    miniport_device_context: Pvoid,
    args: Pvoid,
) -> NtStatusRaw {
    if miniport_device_context.is_null() || args.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_get_scan_line(
    miniport_device_context: Pvoid,
    args: *mut DxgkArgGetScanLine,
) -> NtStatusRaw {
    if miniport_device_context.is_null() || args.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let ctx = unsafe { &mut *miniport_device_context.cast::<WddmAdapterContext>() };
    let arg = unsafe { &mut *args };
    let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
    match ctx.display.get_scanline(arg.vid_pn_target_id) {
        Ok((sl, vb)) => {
            arg.scan_line = sl;
            arg.in_vertical_blank = u8::from(vb);
            NtStatus::SUCCESS.raw()
        }
        Err(e) => NtStatus::from_nv_status(e).raw(),
    }
}

unsafe extern "system" fn dxgk_ddi_control_interrupt2(
    miniport_device_context: Pvoid,
    arg: DxgkArgControlInterrupt2,
) -> NtStatusRaw {
    klog::record(
        b"CtrlInt2",
        arg.interrupt_type as u64,
        arg.interrupt_state as u64,
        0,
        0,
    );
    if miniport_device_context.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let ctx = unsafe { &mut *miniport_device_context.cast::<WddmAdapterContext>() };
    let enable = arg.interrupt_state != 0;
    let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
    let _ = ctx.display.control_vsync(0, enable);
    NtStatus::from_nv_status(ctx.wddm_state.control_interrupt(arg.interrupt_type, enable)).raw()
}

unsafe extern "system" fn dxgk_ddi_control_interrupt3(
    miniport_device_context: Pvoid,
    args: *const DxgkArgControlInterrupt3,
) -> NtStatusRaw {
    if miniport_device_context.is_null() || args.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let ctx = unsafe { &mut *miniport_device_context.cast::<WddmAdapterContext>() };
    let arg = unsafe { &*args };
    let enable = arg.interrupt_state != 0;
    let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
    let _ = ctx.display.control_vsync(arg.vid_pn_source_id, enable);
    NtStatus::from_nv_status(ctx.wddm_state.control_interrupt(arg.interrupt_type, enable)).raw()
}

unsafe extern "system" fn dxgk_ddi_set_power_state(
    miniport_device_context: Pvoid,
    _hardware_uid: u32,
    device_power_state: u32,
    _action_type: u32,
) -> NtStatusRaw {
    klog::record(
        b"SetPwr",
        u64::from(_hardware_uid),
        u64::from(device_power_state),
        u64::from(_action_type),
        0,
    );
    if miniport_device_context.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let ctx = unsafe { &mut *miniport_device_context.cast::<WddmAdapterContext>() };
    NtStatus::from_nv_status(ctx.wddm_state.set_power_state(device_power_state)).raw()
}

unsafe extern "system" fn dxgk_ddi_reset_device(_miniport_device_context: Pvoid) {}
unsafe extern "system" fn dxgk_ddi_query_dependent_engine_group(
    _miniport_device_context: Pvoid,
    p_args: Pvoid,
) -> NtStatusRaw {
    if !p_args.is_null() {
        // DXGKARG_QUERYDEPENDENTENGINEGROUP: +0x00 NodeOrdinal, +0x04 EngineOrdinal, +0x08 DependentNodeOrdinalMask
        let w = p_args.cast::<u32>();
        let node = unsafe { *w.add(0) };
        unsafe { *w.add(2) = 1u32.checked_shl(node).unwrap_or(0) };
    }
    NtStatus::SUCCESS.raw()
}
unsafe extern "system" fn dxgk_ddi_query_engine_status(
    _miniport_device_context: Pvoid,
    p_args: Pvoid,
) -> NtStatusRaw {
    if !p_args.is_null() {
        // DXGKARG_QUERYENGINESTATUS: +0x00 NodeOrdinal, +0x04 EngineOrdinal, +0x08 EngineStatus (bit 0 = Responsive)
        let w = p_args.cast::<u32>();
        unsafe { *w.add(2) = 1 };
    }
    NtStatus::SUCCESS.raw()
}
unsafe extern "system" fn dxgk_ddi_reset_engine(
    miniport_device_context: Pvoid,
    p_args: Pvoid,
) -> NtStatusRaw {
    if miniport_device_context.is_null() || p_args.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }

    // DXGKARG_RESETENGINE starts with NodeOrdinal and EngineOrdinal.
    let ordinals = p_args.cast::<u32>();
    let node = unsafe { *ordinals };
    let engine = unsafe { *ordinals.add(1) };
    // WDDM accepts reset fence outputs only after the hardware queue has been reset.
    let status = NtStatus::NOT_SUPPORTED.raw();
    klog::record(
        b"ResetEng",
        u64::from(node),
        u64::from(engine),
        0,
        u64::from(status as u32),
    );
    status
}

unsafe extern "system" fn dxgk_ddi_unload() {
    klog::record(b"Unload", 0, 0, 0, 0);
    unsafe { klog::flush_to_file() };
    unsafe { destroy_admin_device() };
}

unsafe extern "system" fn dxgk_ddi_query_adapter_info(
    miniport_device_context: Pvoid,
    query: *mut DxgkArgQueryAdapterInfo,
) -> NtStatusRaw {
    if miniport_device_context.is_null() || query.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let ctx = unsafe { &*miniport_device_context.cast::<WddmAdapterContext>() };
    let q = unsafe { &mut *query };
    let status = match QueryAdapterInfoType::from_raw(q.r#type) {
        Some(QueryAdapterInfoType::UmDriverPrivate) => {
            let valid_size = matches!(
                q.output_data_size as usize,
                UMDRIVERPRIVATE_SIZE_621 | UMDRIVERPRIVATE_SIZE_582 | UMDRIVERPRIVATE_COMPACT_SIZE
            );
            if q.output_data.is_null() || !valid_size {
                NtStatus::INVALID_PARAMETER.raw()
            } else {
                let out = unsafe {
                    core::slice::from_raw_parts_mut(
                        q.output_data.cast::<u8>(),
                        q.output_data_size as usize,
                    )
                };
                // On live Windows dxgkrnl, D3DKMTQueryAdapterInfo(UMDRIVERPRIVATE) passes the
                // caller's NVDA/NV** header in pInputData while pOutputData starts zeroed.
                if !q.input_data.is_null() && q.input_data_size >= 0x10 && out.len() >= 0x10 {
                    let inp =
                        unsafe { core::slice::from_raw_parts(q.input_data.cast::<u8>(), 0x10) };
                    out[..0x10].copy_from_slice(inp);
                }
                match ctx
                    .rm_server
                    .query_umdriver_private(ctx.adapter.identity, 1, out)
                {
                    Ok(()) => NtStatus::SUCCESS.raw(),
                    Err(nv_err) => NtStatus::from_nv_status(nv_err).raw(),
                }
            }
        }
        Some(QueryAdapterInfoType::DriverCaps) => {
            if q.output_data.is_null() || q.output_data_size == 0 {
                NtStatus::INVALID_PARAMETER.raw()
            } else {
                let out = unsafe {
                    core::slice::from_raw_parts_mut(
                        q.output_data.cast::<u8>(),
                        q.output_data_size as usize,
                    )
                };
                match fill_driver_caps_baseline(out) {
                    Ok(()) => NtStatus::SUCCESS.raw(),
                    Err(nv_err) => NtStatus::from_nv_status(nv_err).raw(),
                }
            }
        }
        Some(QueryAdapterInfoType::NumPowerComponents) => {
            if q.output_data.is_null() || q.output_data_size < 4 {
                NtStatus::INVALID_PARAMETER.raw()
            } else {
                unsafe { *q.output_data.cast::<u32>() = 0 };
                NtStatus::SUCCESS.raw()
            }
        }
        Some(
            QueryAdapterInfoType::QuerySegment
            | QueryAdapterInfoType::QuerySegment2
            | QueryAdapterInfoType::QuerySegment3
            | QueryAdapterInfoType::QuerySegment4,
        ) => {
            if q.output_data.is_null() || q.output_data_size < 0x28 {
                NtStatus::INVALID_PARAMETER.raw()
            } else {
                let out = unsafe {
                    core::slice::from_raw_parts_mut(
                        q.output_data.cast::<u8>(),
                        q.output_data_size as usize,
                    )
                };
                // Save caller-provided pSegmentDescriptor (+0x08) and stride (+0x20) before writing header.
                let desc_ptr = u64::from_le_bytes(out[0x08..0x10].try_into().unwrap()) as *mut u8;
                let in_stride = u64::from_le_bytes(out[0x20..0x28].try_into().unwrap());
                klog::record_u64x2(b"Seg4Arg", desc_ptr as u64, in_stride);
                match fill_query_segment4_header(out) {
                    Ok(()) => {
                        let stride =
                            u64::from_le_bytes(out[0x20..0x28].try_into().unwrap()) as usize;
                        if !desc_ptr.is_null() && stride >= 0x58 {
                            let s0 = unsafe { core::slice::from_raw_parts_mut(desc_ptr, stride) };
                            let _ = fill_segment_descriptor4(
                                0,
                                ctx.adapter.bar1.physical_address,
                                ctx.adapter.bar1.size,
                                s0,
                            );
                            let s1 = unsafe {
                                core::slice::from_raw_parts_mut(desc_ptr.add(stride), stride)
                            };
                            let _ = fill_segment_descriptor4(
                                1,
                                ctx.adapter.bar1.physical_address,
                                ctx.adapter.bar1.size,
                                s1,
                            );
                        }
                        NtStatus::SUCCESS.raw()
                    }
                    Err(nv_err) => NtStatus::from_nv_status(nv_err).raw(),
                }
            }
        }
        Some(QueryAdapterInfoType::GpuMmuCaps) => {
            if q.output_data.is_null() || q.output_data_size == 0 {
                NtStatus::INVALID_PARAMETER.raw()
            } else {
                let out = unsafe {
                    core::slice::from_raw_parts_mut(
                        q.output_data.cast::<u8>(),
                        q.output_data_size as usize,
                    )
                };
                match fill_gpu_mmu_caps(ctx.adapter.identity, out) {
                    Ok(()) => NtStatus::SUCCESS.raw(),
                    Err(nv_err) => NtStatus::from_nv_status(nv_err).raw(),
                }
            }
        }
        Some(QueryAdapterInfoType::PageTableLevelDesc) => {
            if q.output_data.is_null() || q.output_data_size < 0x14 {
                NtStatus::INVALID_PARAMETER.raw()
            } else {
                let level_index = if !q.input_data.is_null() && q.input_data_size >= 2 {
                    unsafe { *q.input_data.cast::<u16>() }
                } else {
                    0
                };
                let out = unsafe {
                    core::slice::from_raw_parts_mut(
                        q.output_data.cast::<u8>(),
                        q.output_data_size as usize,
                    )
                };
                match fill_page_table_level_desc(level_index, out) {
                    Ok(()) => NtStatus::SUCCESS.raw(),
                    Err(nv_err) => NtStatus::from_nv_status(nv_err).raw(),
                }
            }
        }
        Some(QueryAdapterInfoType::PhysicalAdapterCaps) => {
            if q.output_data.is_null() || q.output_data_size < 0x14 {
                NtStatus::INVALID_PARAMETER.raw()
            } else {
                let out = unsafe {
                    core::slice::from_raw_parts_mut(
                        q.output_data.cast::<u8>(),
                        q.output_data_size as usize,
                    )
                };
                let in_handle = u64::from_le_bytes(out[0x08..0x10].try_into().unwrap());
                let dev_handle = ctx.dxgk_interface.device_handle as u64;
                klog::record_u64x2(b"PhysAdpH", in_handle, dev_handle);
                out.fill(0);
                // +0x00: NumExecutionNodes = 3, +0x02: PagingNodeIndex = 2
                out[0x00..0x02].copy_from_slice(&4u16.to_le_bytes());
                out[0x02..0x04].copy_from_slice(&2u16.to_le_bytes());
                // +0x08: DxgkPhysicalAdapterHandle = DXGKRNL_INTERFACE.DeviceHandle
                out[0x08..0x10].copy_from_slice(&dev_handle.to_le_bytes());
                // +0x10: Flags = GpuMmuSupported (bit 1 = 0x2)
                out[0x10..0x14].copy_from_slice(&0x2u32.to_le_bytes());
                NtStatus::SUCCESS.raw()
            }
        }
        Some(QueryAdapterInfoType::DisplayDriverCapsExt) => {
            if q.output_data.is_null() || q.output_data_size < 4 {
                NtStatus::INVALID_PARAMETER.raw()
            } else {
                unsafe { *q.output_data.cast::<u32>() = 0 };
                NtStatus::SUCCESS.raw()
            }
        }
        Some(QueryAdapterInfoType::QueryColorimetryOverrides) => {
            if q.output_data.is_null() || q.output_data_size == 0 {
                NtStatus::INVALID_PARAMETER.raw()
            } else {
                let out = unsafe {
                    core::slice::from_raw_parts_mut(
                        q.output_data.cast::<u8>(),
                        q.output_data_size as usize,
                    )
                };
                // Zeroed DXGK_COLORIMETRY signals "no EDID colorimetry overrides".
                out.fill(0);
                NtStatus::SUCCESS.raw()
            }
        }
        Some(QueryAdapterInfoType::NodePerfData) => {
            if q.output_data.is_null() || q.output_data_size < 0x20 {
                NtStatus::INVALID_PARAMETER.raw()
            } else {
                let out = unsafe {
                    core::slice::from_raw_parts_mut(
                        q.output_data.cast::<u8>(),
                        q.output_data_size as usize,
                    )
                };
                out.fill(0);
                // DXGK_NODE_PERFDATA: Frequency / MaxFrequency / MaxFrequencyOC (Hz)
                let hz: u64 = 2_407_000_000;
                out[0x00..0x08].copy_from_slice(&hz.to_le_bytes());
                out[0x08..0x10].copy_from_slice(&hz.to_le_bytes());
                out[0x10..0x18].copy_from_slice(&hz.to_le_bytes());
                NtStatus::SUCCESS.raw()
            }
        }
        Some(QueryAdapterInfoType::AdapterPerfData) => {
            // Packed `#pragma pack(push, 1)` in `d3dkmdt.h:1493..2501` -> `sizeof(DXGK_ADAPTER_PERFDATA) == 0x35`.
            if q.output_data.is_null() || q.output_data_size < 0x35 {
                NtStatus::INVALID_PARAMETER.raw()
            } else {
                let mut temp_deci_c: u32 = 0;
                if !ctx.gsp_session.is_null() {
                    const THERM_BUF_LEN: usize = 0xcfc;
                    let raw = unsafe {
                        ExAllocatePool2(POOL_FLAG_NON_PAGED, THERM_BUF_LEN, NVWIN_POOL_TAG)
                    };
                    if !raw.is_null() {
                        let ctx_mut =
                            unsafe { &mut *miniport_device_context.cast::<WddmAdapterContext>() };
                        let scratch = unsafe {
                            core::slice::from_raw_parts_mut(raw.cast::<u8>(), THERM_BUF_LEN)
                        };
                        let _gsp_guard = GspLockGuard::acquire(&ctx_mut.gsp_lock);
                        if !ctx_mut.gsp_session.is_null() {
                            let gsp = unsafe { &mut *ctx_mut.gsp_session };
                            if let Some(t) = unsafe {
                                gsp.query_live_temp_deci_c(&mut ctx_mut.bar0_map, scratch)
                            } {
                                temp_deci_c = t;
                            }
                        }
                        drop(_gsp_guard);
                        unsafe { ExFreePoolWithTag(raw, NVWIN_POOL_TAG) };
                    }
                }
                let out = unsafe {
                    core::slice::from_raw_parts_mut(
                        q.output_data.cast::<u8>(),
                        q.output_data_size as usize,
                    )
                };
                out.fill(0);
                // DXGK_ADAPTER_PERFDATA (d3dkmdt.h, 0x38 B):
                // +0x00 MemoryFrequency, +0x08 MaxMemoryFrequency, +0x10 MaxMemoryFrequencyOC,
                // +0x28 FanRPM, +0x2c Power (0.1%), +0x30 Temperature (0.1 C)
                let mem_hz: u64 = 14_000_000_000;
                out[0x00..0x08].copy_from_slice(&mem_hz.to_le_bytes());
                out[0x08..0x10].copy_from_slice(&mem_hz.to_le_bytes());
                out[0x10..0x18].copy_from_slice(&mem_hz.to_le_bytes());
                out[0x28..0x2c].copy_from_slice(&0u32.to_le_bytes());
                out[0x2c..0x30].copy_from_slice(&73u32.to_le_bytes());
                out[0x30..0x34].copy_from_slice(&temp_deci_c.to_le_bytes());
                NtStatus::SUCCESS.raw()
            }
        }
        Some(QueryAdapterInfoType::AdapterPerfDataCaps) => {
            if q.output_data.is_null() || q.output_data_size < 0x1c {
                NtStatus::INVALID_PARAMETER.raw()
            } else {
                let out = unsafe {
                    core::slice::from_raw_parts_mut(
                        q.output_data.cast::<u8>(),
                        q.output_data_size as usize,
                    )
                };
                out.fill(0);
                // DXGK_ADAPTER_PERFDATACAPS (d3dkmdt.h, 0x1c B)
                out[0x00..0x08].copy_from_slice(&1_792_000_000_000u64.to_le_bytes());
                out[0x08..0x10].copy_from_slice(&64_000_000_000u64.to_le_bytes());
                out[0x10..0x14].copy_from_slice(&3200u32.to_le_bytes());
                out[0x14..0x18].copy_from_slice(&900u32.to_le_bytes());
                out[0x18..0x1c].copy_from_slice(&880u32.to_le_bytes());
                NtStatus::SUCCESS.raw()
            }
        }
        Some(QueryAdapterInfoType::GpuVersion) => {
            if q.output_data.is_null() || q.output_data_size < 0x80 {
                NtStatus::INVALID_PARAMETER.raw()
            } else {
                let out = unsafe {
                    core::slice::from_raw_parts_mut(
                        q.output_data.cast::<u8>(),
                        q.output_data_size as usize,
                    )
                };
                out.fill(0);
                // DXGK_GPUVERSION: BiosVersion[32] (UTF-16LE @ +0x00), GpuArchitecture[32] (@ +0x40)
                for (i, &b) in b"98.02.2E.00.01".iter().enumerate() {
                    out[i * 2] = b;
                }
                for (i, &b) in b"Blackwell (GB202)".iter().enumerate() {
                    out[0x40 + i * 2] = b;
                }
                NtStatus::SUCCESS.raw()
            }
        }
        Some(QueryAdapterInfoType::WddmDeviceCaps) => {
            if q.output_data.is_null() || q.output_data_size < 4 {
                NtStatus::INVALID_PARAMETER.raw()
            } else {
                // Match DXGK_DRIVERCAPS.WDDMVersion (DXGKDDI_WDDMv2_4 = 0x2400).
                unsafe { *q.output_data.cast::<u32>() = 0x2400 };
                NtStatus::SUCCESS.raw()
            }
        }
        _ => NtStatus::NOT_SUPPORTED.raw(),
    };
    if q.r#type != 24 && q.r#type != 25 {
        let _ = (
            b"QAI",
            u64::from(q.r#type),
            u64::from(q.input_data_size),
            u64::from(q.output_data_size),
            u64::from(status as u32),
        );
    }
    unsafe {
        DbgPrintEx(
            DPFLTR_IHVVIDEO_ID,
            DPFLTR_ERROR_LEVEL,
            c"[nvdriver_wddm] QueryAdapterInfo(type=%u, out=%u) -> 0x%08x\n"
                .as_ptr()
                .cast(),
            q.r#type,
            q.output_data_size,
            status as u32,
        );
    }
    status
}

unsafe extern "system" fn dxgk_ddi_create_device(
    miniport_device_context: Pvoid,
    args: *mut DxgkArgCreateDevice,
) -> NtStatusRaw {
    if miniport_device_context.is_null() || args.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let adapter_ptr = miniport_device_context.cast::<WddmAdapterContext>();
    let ctx = unsafe { &mut *adapter_ptr };
    let arg = unsafe { &mut *args };
    let handle = match ctx.wddm_state.create_device(arg.flags) {
        Ok(h) => h,
        Err(nv_err) => return NtStatus::from_nv_status(nv_err).raw(),
    };
    let raw = unsafe {
        ExAllocatePool2(
            POOL_FLAG_NON_PAGED,
            size_of::<WddmDeviceWrapper>(),
            NVWIN_POOL_TAG,
        )
    };
    if raw.is_null() {
        let _ = ctx.wddm_state.destroy_device(handle);
        return NtStatus::INSUFFICIENT_RESOURCES.raw();
    }
    unsafe {
        let w = raw.cast::<WddmDeviceWrapper>();
        (*w).adapter = adapter_ptr;
        (*w).handle = handle;
        arg.h_device = raw;
    }
    klog::record(b"CreateDev", u64::from(handle), u64::from(arg.flags), 0, 0);
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_destroy_device(h_device: Pvoid) -> NtStatusRaw {
    if h_device.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let w = unsafe { &*h_device.cast::<WddmDeviceWrapper>() };
    if !w.adapter.is_null() {
        let ctx = unsafe { &mut *w.adapter };
        let _ = ctx.wddm_state.destroy_device(w.handle);
    }
    unsafe { ExFreePoolWithTag(h_device, NVWIN_POOL_TAG) };
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_create_allocation(
    miniport_device_context: Pvoid,
    args: Pvoid,
) -> NtStatusRaw {
    if miniport_device_context.is_null() || args.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let adapter_ptr = miniport_device_context.cast::<WddmAdapterContext>();
    let ctx = unsafe { &mut *adapter_ptr };
    let arg = unsafe { &mut *args.cast::<DxgkArgCreateAllocation>() };
    if arg.num_allocations == 0 || arg.p_allocation_info.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let count = arg.num_allocations as usize;
    let infos = unsafe { core::slice::from_raw_parts_mut(arg.p_allocation_info, count) };
    let mut first_handle: u32 = 0;

    for info in infos.iter_mut() {
        let mut alloc_size: u64 = 0x1000;
        let mut seg_pref: u32 = 1; // 1=VRAM, 2=SysMem, 3=VRAM|SysMem
        let mut is_nvdx = false;
        if !info.p_private_driver_data.is_null() && info.private_driver_data_size >= 0x120 {
            let pdata = unsafe {
                core::slice::from_raw_parts_mut(
                    info.p_private_driver_data.cast::<u8>(),
                    info.private_driver_data_size as usize,
                )
            };
            let magic = u32::from_le_bytes(pdata[0..4].try_into().unwrap());
            if magic == nv_win_abi::wddm::NVL_ESC_SIGNATURE {
                let sub_magic = u32::from_le_bytes(pdata[0x0c..0x10].try_into().unwrap());
                is_nvdx = sub_magic == 0x4e56_4458; // "NVDX" (D3D12 / DXGI UMD)
                let sz_hi = u64::from_le_bytes(pdata[0x116..0x11e].try_into().unwrap());
                let sz_lo = u64::from_le_bytes(pdata[0xce..0xd6].try_into().unwrap());
                let sz_dx = if is_nvdx {
                    let s30 = u64::from(u32::from_le_bytes(pdata[0x30..0x34].try_into().unwrap()));
                    let s112 =
                        u64::from(u32::from_le_bytes(pdata[0x112..0x116].try_into().unwrap()));
                    s30.max(s112)
                } else {
                    0
                };
                let raw_sz = if sz_hi != 0 {
                    sz_hi
                } else if sz_lo != 0 {
                    sz_lo
                } else {
                    sz_dx
                };
                if raw_sz != 0 {
                    alloc_size = (raw_sz + 0xfff) & !0xfff;
                }
                if is_nvdx && sz_lo == 0 {
                    pdata[0xce..0xd6].copy_from_slice(&alloc_size.to_le_bytes());
                }
                seg_pref = u32::from_le_bytes(pdata[0x72..0x76].try_into().unwrap());
            }
        }
        // NVIDIA UMD private-data segment preference (+0x72):
        //   0x01 / 0x03 = local VRAM (pSystemMem == NULL)
        //   0x02 / 0x40 = SysMem; NVDX with seg_pref==2 uses VidMm-backed SysMem (pSystemMem==NULL),
        //                 while CUDA / 0x40 uses ExistingSysMem (pSystemMem!=NULL).
        let sysmem_only = seg_pref == 2 || (seg_pref & 0x40) != 0;
        let existing_sysmem = !is_nvdx && sysmem_only;
        let handle = {
            let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
            match ctx.wddm_state.create_allocation(&WddmAllocationDesc {
                device_handle: 0,
                size: alloc_size,
                alignment: 0x1000,
                prefer_vram: !sysmem_only,
                width: 0,
                height: 0,
                pitch: 0,
                format: 0,
            }) {
                Ok(entry) => entry.handle,
                Err(e) => return NtStatus::from_nv_status(e).raw(),
            }
        };
        if first_handle == 0 {
            first_handle = handle;
        }
        let raw = unsafe {
            ExAllocatePool2(
                POOL_FLAG_NON_PAGED,
                size_of::<WddmAllocationWrapper>(),
                NVWIN_POOL_TAG,
            )
        };
        if raw.is_null() {
            return NtStatus::INSUFFICIENT_RESOURCES.raw();
        }
        unsafe {
            let w = raw.cast::<WddmAllocationWrapper>();
            (*w).adapter = adapter_ptr;
            (*w).handle = handle;
            (*w)._pad = 0;
            (*w).size = alloc_size;
        }
        info.alignment = 0x1000;
        info.size = alloc_size as usize;
        info.pitch_aligned_size = 0;
        info.hinted_bank = 0;
        if sysmem_only {
            // Segment 2 = coherent SysMem Aperture (upgraded to implicit system memory Segment 0
            // by VidMm under WDDM 2.0 GpuMmuSupported), pinning user-mode pSystemMem via
            // ExistingSysMem (0x10) | Cached (0x4).
            info.preferred_segment = 2;
            info.supported_read_segment_set = 2; // bit 1 = Segment 2
            info.supported_write_segment_set = 2;
            info.eviction_segment_set = 0;
            info.flags = if existing_sysmem { 0x14 } else { 0x05 }; // Cached | ExistingSysMem vs CpuVisible | Cached
        } else {
            // Segment 1 = local BAR1 VRAM (`CpuVisible | LocalBudgetGroup`).
            info.preferred_segment = 1;
            info.supported_read_segment_set = 1;
            info.supported_write_segment_set = 1;
            info.eviction_segment_set = 0;
            info.flags = 0x1; // CpuVisible
        }
        info.physical_adapter_index = 0;
        info.h_allocation = raw;
        info.allocation_priority = 0x7800_0000; // D3DDDI_ALLOCATIONPRIORITY_NORMAL
        if seg_pref != 1 && seg_pref != 2 && seg_pref != 3 && seg_pref != 0x40 {
            klog::record(
                b"CreateAl",
                u64::from(handle),
                alloc_size,
                u64::from(seg_pref),
                u64::from(info.private_driver_data_size),
            );
        }
    }
    if (arg.flags & 1) != 0 && arg.h_resource.is_null() && first_handle != 0 {
        arg.h_resource = (0x5245_0000usize | (first_handle as usize)) as Pvoid;
    }
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_destroy_allocation(
    miniport_device_context: Pvoid,
    args: Pvoid,
) -> NtStatusRaw {
    if miniport_device_context.is_null() || args.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let ctx = unsafe { &mut *miniport_device_context.cast::<WddmAdapterContext>() };
    let arg = unsafe { &*args.cast::<DxgkArgDestroyAllocation>() };
    if arg.num_allocations > 0 && !arg.p_allocation_list.is_null() {
        let list = unsafe {
            core::slice::from_raw_parts(arg.p_allocation_list, arg.num_allocations as usize)
        };
        for &h_alloc in list {
            if !h_alloc.is_null() {
                let w = unsafe { &*h_alloc.cast::<WddmAllocationWrapper>() };
                {
                    let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
                    let _ = ctx.wddm_state.destroy_allocation(w.handle);
                }
                unsafe { ExFreePoolWithTag(h_alloc, NVWIN_POOL_TAG) };
            }
        }
    }
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_describe_allocation(
    miniport_device_context: Pvoid,
    args: Pvoid,
) -> NtStatusRaw {
    if miniport_device_context.is_null() || args.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let arg = unsafe { &mut *args.cast::<DxgkArgDescribeAllocation>() };
    if arg.width == 0 {
        arg.width = 1;
        arg.height = 1;
    }
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_open_allocation(h_device: Pvoid, args: Pvoid) -> NtStatusRaw {
    if h_device.is_null() || args.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let arg = unsafe { &*args.cast::<DxgkArgOpenAllocation>() };
    if arg.num_allocations > 0 && !arg.p_open_allocation.is_null() {
        let list = unsafe {
            core::slice::from_raw_parts_mut(arg.p_open_allocation, arg.num_allocations as usize)
        };
        for item in list.iter_mut() {
            item.h_device_specific_allocation =
                (0x4F50_0000_0000usize | (item.h_allocation as usize)) as Pvoid;
            if !item.p_private_driver_data.is_null() && item.private_driver_data_size >= 0x120 {
                let pdata = unsafe {
                    core::slice::from_raw_parts_mut(
                        item.p_private_driver_data.cast::<u8>(),
                        item.private_driver_data_size as usize,
                    )
                };
                let magic = u32::from_le_bytes(pdata[0..4].try_into().unwrap());
                let sub_magic = u32::from_le_bytes(pdata[0x0c..0x10].try_into().unwrap());
                if magic == nv_win_abi::wddm::NVL_ESC_SIGNATURE && sub_magic == 0x4e56_4458 {
                    let sz_hi = u64::from_le_bytes(pdata[0x116..0x11e].try_into().unwrap());
                    let sz_lo = u64::from_le_bytes(pdata[0xce..0xd6].try_into().unwrap());
                    let s30 = u64::from(u32::from_le_bytes(pdata[0x30..0x34].try_into().unwrap()));
                    let s112 =
                        u64::from(u32::from_le_bytes(pdata[0x112..0x116].try_into().unwrap()));
                    let raw = if sz_hi != 0 {
                        sz_hi
                    } else if sz_lo != 0 {
                        sz_lo
                    } else {
                        s30.max(s112)
                    };
                    let aligned = if raw != 0 {
                        (raw + 0xfff) & !0xfff
                    } else {
                        0x1000
                    };
                    pdata[0xce..0xd6].copy_from_slice(&aligned.to_le_bytes());
                }
            }
        }
    }
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_render(h_context: Pvoid, args: Pvoid) -> NtStatusRaw {
    if h_context.is_null() || args.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_present(h_context: Pvoid, args: Pvoid) -> NtStatusRaw {
    if h_context.is_null() || args.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_present_to_hw_queue(
    h_hw_queue: Pvoid,
    args: Pvoid,
) -> NtStatusRaw {
    if h_hw_queue.is_null() || args.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_create_process(
    miniport_device_context: Pvoid,
    args: *mut DxgkArgCreateProcess,
) -> NtStatusRaw {
    if miniport_device_context.is_null() || args.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let adapter_ptr = miniport_device_context.cast::<WddmAdapterContext>();
    let ctx = unsafe { &mut *adapter_ptr };
    let family = ctx
        .adapter
        .identity
        .map_or(ArchFamily::Blackwell2, |id| id.arch_family);
    let handle = {
        let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
        match ctx.wddm_state.create_process(family) {
            Ok(h) => h,
            Err(e) => return NtStatus::from_nv_status(e).raw(),
        }
    };
    let raw = unsafe {
        ExAllocatePool2(
            POOL_FLAG_NON_PAGED,
            size_of::<WddmProcessWrapper>(),
            NVWIN_POOL_TAG,
        )
    };
    if raw.is_null() {
        let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
        let _ = ctx.wddm_state.destroy_process(handle);
        return NtStatus::INSUFFICIENT_RESOURCES.raw();
    }
    unsafe {
        let w = raw.cast::<WddmProcessWrapper>();
        (*w).adapter = adapter_ptr;
        (*w).handle = handle;
        (*args).h_kmd_process = raw;
    }
    klog::record(b"CreateProc", u64::from(handle), 0, 0, 0);
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_destroy_process(
    miniport_device_context: Pvoid,
    h_kmd_process: Pvoid,
) -> NtStatusRaw {
    if miniport_device_context.is_null() || h_kmd_process.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let ctx = unsafe { &mut *miniport_device_context.cast::<WddmAdapterContext>() };
    let w = unsafe { &*h_kmd_process.cast::<WddmProcessWrapper>() };
    {
        let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
        let _ = ctx.wddm_state.destroy_process(w.handle);
    }
    unsafe { ExFreePoolWithTag(h_kmd_process, NVWIN_POOL_TAG) };
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_get_root_page_table_size(
    miniport_device_context: Pvoid,
    args: *mut DxgkArgGetRootPageTableSize,
) -> usize {
    if miniport_device_context.is_null() || args.is_null() {
        return 0x1000;
    }
    let n_pte = unsafe { (*args).number_of_pte };
    let sz = ((n_pte as usize).saturating_mul(8)).max(0x1000);
    klog::record(b"RootPtSz", sz as u64, u64::from(n_pte), 0, 0);
    sz
}

#[repr(C)]
struct SyncNotifyCtx {
    adapter: *const WddmAdapterContext,
    data: DxgkArgCbNotifyInterruptData,
}

unsafe extern "system" fn sync_notify_dma_completed(context: Pvoid) -> u8 {
    if context.is_null() {
        return 0;
    }
    let s = unsafe { &*context.cast::<SyncNotifyCtx>() };
    let ctx = unsafe { &*s.adapter };
    let iface = &ctx.dxgk_interface;
    let Some(notify) = iface.dxgk_cb_notify_interrupt else {
        return 0;
    };
    if s.data.interrupt_type == 1 {
        let node = s.data.node_ordinal as usize;
        let fence = s.data.submission_fence_id;
        if let Some(last_fence) = ctx.last_notified_node_fence.get(node) {
            let prev = last_fence.load(Ordering::Acquire);
            let delta = fence.wrapping_sub(prev);
            if delta == 0 || delta >= 0x8000_0000 {
                return 1;
            }
            unsafe { notify(iface.device_handle, &s.data) };
            last_fence.store(fence, Ordering::Release);
        } else {
            return 0;
        }
    } else {
        unsafe { notify(iface.device_handle, &s.data) };
    }
    if let Some(queue_dpc) = iface.dxgk_cb_queue_dpc {
        let _ = unsafe { queue_dpc(iface.device_handle) };
    }
    1
}

/// Safely reports `DXGK_INTERRUPT_DMA_COMPLETED` + queues DPC at device DIRQL via
/// `DxgkCbSynchronizeExecution`. Must NOT hold `ctx.state_lock`.
#[inline(never)]
unsafe fn notify_dma_completed_sync(
    ctx: &WddmAdapterContext,
    fence_id: u32,
    node_ordinal: u32,
    engine_ordinal: u32,
) -> bool {
    if let Some(last_fence) = ctx.last_notified_node_fence.get(node_ordinal as usize) {
        publish_completed_fence(
            &ctx.last_reportable_node_fence[node_ordinal as usize],
            fence_id,
        );
        let prev = last_fence.load(Ordering::Acquire);
        if !fence_has_reached(fence_id, prev) || fence_id == prev {
            return true;
        }
    } else {
        return false;
    }
    if let Some(completed) = ctx.last_completed_fence.get(node_ordinal as usize) {
        publish_completed_fence(completed, fence_id);
    }
    let Some(sync_exec) = ctx.dxgk_interface.dxgk_cb_synchronize_execution else {
        return false;
    };
    let mut payload = SyncNotifyCtx {
        adapter: ctx,
        data: DxgkArgCbNotifyInterruptData::dma_completed(fence_id, node_ordinal, engine_ordinal),
    };
    let mut ret: u8 = 0;
    let status = unsafe {
        sync_exec(
            ctx.dxgk_interface.device_handle,
            sync_notify_dma_completed,
            (&mut payload as *mut SyncNotifyCtx).cast(),
            0,
            &mut ret,
        )
    };
    status >= 0 && ret != 0
}

fn hw_channel_matches_root(hw: &HwExecManager, idx: usize, root_pd2_pa: u64, root_ap: u32) -> bool {
    let Some(ch) = hw.channels.get(idx) else {
        return false;
    };
    let Some(va) = hw.vaspaces.get(ch.vaspace_idx) else {
        return false;
    };
    va.in_use
        && ch.ready
        && ch.sem_cpu_va.load(Ordering::Acquire) != 0
        && va.pd_bound
        && va.root_pd2_pa == root_pd2_pa
        && va.root_ap
            == if root_ap == 1 {
                Aperture::Video
            } else {
                Aperture::SystemCoherent
            }
}

/// The PASSIVE binder holds gsp_lock. The context liveness reference is
/// scoped to state_lock; it is not held across slow firmware RPCs.
#[inline(never)]
unsafe fn ensure_deferred_channel(
    state_lock: &SpinLock,
    wddm_state: *const WddmState,
    node_state: &AtomicU32,
    hw_exec: *mut HwExecManager,
    gsp_session: *mut GspRuntimeSession,
    bar0: &mut MappedBar0,
    ch: u32,
    node_ord: u32,
    root_pd2_pa: u64,
    root_ap: u32,
) -> Option<usize> {
    // BindWhy a=context, b=reason (1..=7), c=node, d=reason-specific detail.
    // The return and lock paths are unchanged; only failed binds emit a record.
    if ch == 0 || root_pd2_pa == 0 || hw_exec.is_null() || gsp_session.is_null() {
        let invalid = u32::from(ch == 0)
            | (u32::from(root_pd2_pa == 0) << 1)
            | (u32::from(hw_exec.is_null()) << 2)
            | (u32::from(gsp_session.is_null()) << 3);
        klog::record(
            b"BindWhy",
            u64::from(ch),
            1,
            u64::from(node_ord),
            u64::from(invalid),
        );
        return None;
    }
    let live = {
        let _guard = unsafe { state_lock.lock_raise_to_dpc() };
        unsafe { (*wddm_state).context_is_live(ch) }
    };
    if !live {
        klog::record(b"BindWhy", u64::from(ch), 2, u64::from(node_ord), 0);
        return None;
    }
    let hw = unsafe { &mut *hw_exec };
    if let Some(idx) = hw.find_channel(ch) {
        if hw_channel_matches_root(hw, idx, root_pd2_pa, root_ap) {
            return Some(idx);
        }
    }
    match node_state.compare_exchange(0, 2, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) | Err(2) => {}
        Err(value) => {
            klog::record(
                b"BindWhy",
                u64::from(ch),
                3,
                u64::from(node_ord),
                u64::from(value),
            );
            return None;
        }
    }
    let gsp = unsafe { &mut *gsp_session };
    if hw
        .channels
        .iter()
        .any(|entry| entry.in_use && entry.context_handle == ch)
        && !unsafe { hw.retire_channel_for_rebind(gsp, bar0, ch) }
    {
        klog::record(b"BindWhy", u64::from(ch), 4, u64::from(node_ord), 0);
        return None;
    }
    let ap = if root_ap == 1 {
        Aperture::Video
    } else {
        Aperture::SystemCoherent
    };
    let Some(va_idx) = (unsafe { hw.bind_vaspace_live(gsp, bar0, root_pd2_pa, ap) }) else {
        klog::record(
            b"BindWhy",
            u64::from(ch),
            5,
            u64::from(node_ord),
            u64::from(root_ap),
        );
        return None;
    };
    let Some(idx) = (unsafe { hw.ensure_channel_live(gsp, bar0, ch, node_ord, va_idx) }) else {
        klog::record(
            b"BindWhy",
            u64::from(ch),
            6,
            u64::from(node_ord),
            va_idx as u64,
        );
        return None;
    };
    if hw_channel_matches_root(hw, idx, root_pd2_pa, root_ap) {
        Some(idx)
    } else {
        klog::record(
            b"BindWhy",
            u64::from(ch),
            7,
            u64::from(node_ord),
            idx as u64,
        );
        None
    }
}

/// Slow GSP retries run on a separate PASSIVE worker. Completion polling and
/// its teardown epochs continue even while an RM RPC is in progress.
unsafe extern "system" fn channel_bind_worker(start_ctx: Pvoid) {
    if start_ctx.is_null() {
        unsafe { PsTerminateSystemThread(0) };
        return;
    }
    let ctx = unsafe { &mut *start_ctx.cast::<WddmAdapterContext>() };
    while ctx.bind_stop.load(Ordering::Acquire) == 0 {
        let now_us = unsafe { KeQueryUnbiasedInterruptTime() / 10 };
        for index in 0..MAX_WDDM_CONTEXTS {
            if ctx.bind_stop.load(Ordering::Acquire) != 0 {
                break;
            }
            let task = {
                let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
                ctx.bind_tasks[index]
            };
            if task.active == 0 || task.retry_after_us > now_us {
                continue;
            }
            if task.node_ordinal as usize >= D3D_Q_NODE_COUNT {
                let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
                clear_bind_task(&mut ctx.bind_tasks, task.context_handle);
                continue;
            }
            let Some(gsp_guard) = GspLockGuard::try_acquire(&ctx.gsp_lock) else {
                continue;
            };
            let current = {
                let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
                let current = ctx.bind_tasks[index];
                current.active != 0
                    && current.generation == task.generation
                    && current.context_handle == task.context_handle
                    && current.root_pd2_pa == task.root_pd2_pa
                    && ctx.wddm_state.context_is_live(task.context_handle)
            };
            if !current {
                drop(gsp_guard);
                continue;
            }
            let ready = unsafe {
                ensure_deferred_channel(
                    &ctx.state_lock,
                    core::ptr::addr_of!(ctx.wddm_state),
                    &ctx.node_hw_state[task.node_ordinal as usize],
                    ctx.hw_exec,
                    ctx.gsp_session,
                    &mut ctx.bar0_map,
                    task.context_handle,
                    task.node_ordinal,
                    task.root_pd2_pa,
                    task.root_ap,
                )
            }
            .is_some();
            let mismatched = if !ready && !ctx.hw_exec.is_null() {
                let hw = unsafe { &*ctx.hw_exec };
                hw.find_channel(task.context_handle).is_some()
            } else {
                false
            };
            drop(gsp_guard);
            let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
            let slot = &mut ctx.bind_tasks[index];
            if slot.active != 0
                && slot.context_handle == task.context_handle
                && slot.generation == task.generation
            {
                if ready {
                    slot.active = 0;
                } else {
                    if slot.retry_after_us == 0 {
                        klog::record(
                            b"BindRetry",
                            u64::from(task.context_handle),
                            u64::from(task.node_ordinal),
                            task.root_pd2_pa,
                            u64::from(mismatched),
                        );
                    }
                    slot.retry_after_us =
                        now_us.saturating_add(if mismatched { 1_000_000 } else { 100_000 });
                }
            }
        }
        let interval: i64 = -10_000; // 1 ms
        unsafe { KeDelayExecutionThread(0, 0, &interval) };
    }
    unsafe { PsTerminateSystemThread(0) };
}

/// Dedicated PASSIVE_LEVEL kernel thread that polls asynchronous GPU channel semaphores
/// and notifies `dxgkrnl` via `DxgkCbNotifyInterrupt(DXGK_INTERRUPT_DMA_COMPLETED)` as soon
/// as hardware completes each submission. Keeps `DxgkDdiSubmitCommandVirtual` non-blocking
/// so `GR0` and `COPY0` can pipeline concurrently without deadlocking `dxgmms2`.
unsafe extern "system" fn hw_completion_poller(start_ctx: Pvoid) {
    if start_ctx.is_null() {
        unsafe { PsTerminateSystemThread(0) };
        return;
    }
    let ctx = unsafe { &mut *(start_ctx.cast::<WddmAdapterContext>()) };
    if !ctx.hw_exec.is_null() {
        unsafe { (*ctx.hw_exec).poller_active.store(1, Ordering::Release) };
    }
    while ctx.poller_stop.load(Ordering::Acquire) == 0 {
        let mut any_pending = false;
        if !ctx.hw_exec.is_null() {
            let hw = unsafe { &*ctx.hw_exec };
            hw.poller_epoch.fetch_add(1, Ordering::AcqRel);
            let now_us = unsafe { KeQueryUnbiasedInterruptTime() / 10 };
            for ch in hw.channels.iter() {
                let sem_va = ch.sem_cpu_va.load(Ordering::Acquire);
                if sem_va == 0 {
                    continue;
                }
                let sub = ch.submitted_fence.load(Ordering::Acquire);
                let not = ch.notified_fence.load(Ordering::Acquire);
                if sub != not && sub.wrapping_sub(not) < 0x8000_0000 {
                    any_pending = true;
                    let cur = unsafe { core::ptr::read_volatile(sem_va as *const u64) } as u32;
                    let all_sibs_done = unsafe { ch.pending_siblings_complete() };
                    if cur != not && cur.wrapping_sub(not) < 0x8000_0000 && all_sibs_done {
                        let done = if cur.wrapping_sub(sub) < 0x8000_0000 {
                            sub
                        } else {
                            cur
                        };
                        // Distinguish a GPU semaphore observation from a
                        // packet merely accepted by the WDDM scheduler.
                        klog::record(
                            b"HwFence",
                            u64::from(ch.node_ordinal),
                            u64::from(done),
                            u64::from(cur),
                            u64::from(sub),
                        );
                        let eng = ch.engine_ordinal.load(Ordering::Acquire);
                        if unsafe { notify_dma_completed_sync(ctx, done, ch.node_ordinal, eng) }
                            && ch
                                .notified_fence
                                .compare_exchange(not, done, Ordering::AcqRel, Ordering::Acquire)
                                .is_ok()
                            && done == sub
                        {
                            ch.stall_fence.store(0, Ordering::Release);
                        }
                    } else {
                        let since = ch.pending_since_us.load(Ordering::Acquire);
                        if now_us.saturating_sub(since) > 500_000
                            && ch.hung_logged.swap(1, Ordering::AcqRel) == 0
                        {
                            klog::record(
                                b"HwHung",
                                u64::from(ch.node_ordinal),
                                u64::from(sub),
                                u64::from(cur),
                                u64::from(ch.stall_fence.load(Ordering::Acquire)),
                            );
                            klog::record_u64x2(
                                b"HwSgp",
                                ch.stall_gp0.load(Ordering::Acquire),
                                ch.stall_gp1.load(Ordering::Acquire),
                            );
                            klog::record_u64x2(
                                b"HwHgp0",
                                ch.last_gp0.load(Ordering::Acquire),
                                ch.last_gp1.load(Ordering::Acquire),
                            );
                            klog::record_u64x2(
                                b"HwHgp1",
                                ch.last_gp2.load(Ordering::Acquire),
                                ch.pb0_ring_base
                                    | (u64::from(ch.stall_gp_count.load(Ordering::Acquire)) << 48),
                            );
                            let s0_sub = ch.siblings[0].submitted_fence.load(Ordering::Acquire);
                            let s0_va = ch.siblings[0].sem_cpu_va.load(Ordering::Acquire);
                            let s0_cur = if s0_va != 0 {
                                (unsafe { core::ptr::read_volatile(s0_va as *const u64) }) as u32
                            } else {
                                0
                            };
                            let s1_sub = ch.siblings[1].submitted_fence.load(Ordering::Acquire);
                            let s1_va = ch.siblings[1].sem_cpu_va.load(Ordering::Acquire);
                            let s1_cur = if s1_va != 0 {
                                (unsafe { core::ptr::read_volatile(s1_va as *const u64) }) as u32
                            } else {
                                0
                            };
                            klog::record(
                                b"HwHsib",
                                u64::from(s0_sub),
                                u64::from(s0_cur),
                                u64::from(s1_sub),
                                u64::from(s1_cur),
                            );
                            // Walk live 6-level Ver3 page table for faulting VA 0x0000_0002_0282_7000
                            // (PD4[0]->PD3[0]->PD2[0]->PD1[16]->PD0[20]->PT[39])!
                            let rd_phys_u64 = |pa: u64, qidx: usize| -> u64 {
                                if pa == 0 || (pa & 0xfff) != 0 {
                                    return 0xdead_0000;
                                }
                                let p = unsafe {
                                    crate::nt::MmMapIoSpaceEx(pa, 0x1000, crate::nt::PAGE_READWRITE)
                                };
                                if p.is_null() {
                                    return 0xdead_0001;
                                }
                                let v =
                                    unsafe { core::ptr::read_volatile(p.cast::<u64>().add(qidx)) };
                                unsafe { crate::nt::MmUnmapIoSpace(p, 0x1000) };
                                v
                            };
                            let va_i = ch.vaspace_idx;
                            if va_i < hw.vaspaces.len() {
                                let pd2_pa = hw.vaspaces[va_i].root_pd2_pa;
                                let pd2_0 = rd_phys_u64(pd2_pa, 0);
                                let pd1_pa = pd2_0 & 0x000f_ffff_ffff_f000;
                                let pd1_16 = rd_phys_u64(pd1_pa, 16);
                                let pd0_pa = pd1_16 & 0x000f_ffff_ffff_f000;
                                let pd0_20_lo = rd_phys_u64(pd0_pa, 20 * 2);
                                let pd0_20_hi = rd_phys_u64(pd0_pa, 20 * 2 + 1);
                                let pt_pa = pd0_20_hi & 0x000f_ffff_ffff_f000;
                                let pt_39 = rd_phys_u64(pt_pa, 39);
                                klog::record_u64x2(b"Wlk0", pd2_pa, pd2_0);
                                klog::record_u64x2(b"Wlk1", pd1_16, pd0_20_hi);
                                klog::record_u64x2(b"Wlk2", pd0_20_lo, pt_39);
                            }
                        }
                    }
                }
            }
        }
        // Each scheduler node owns independent preallocated queue slots, so a
        // stalled GR packet cannot exhaust COPY/compute capacity. Submit only
        // the head of each node until its own completion is reported.
        if !ctx.hw_exec.is_null() {
            let mut node = 0usize;
            while node < D3D_Q_NODE_COUNT {
                let head = ctx.d3d_q_head[node].load(Ordering::Acquire);
                let tail = ctx.d3d_q_tail[node].load(Ordering::Acquire);
                if head != tail {
                    any_pending = true;
                    let index = d3d_queue_slot(node as u32, head);
                    // A rejected marker's fence may be coalesced by a
                    // producer under state_lock. Read it only in the locked
                    // marker branch below.
                    let (fence, engine) = if ctx.d3d_q[index].software_control == 4 {
                        (0, 0)
                    } else {
                        (ctx.d3d_q[index].fence_id, ctx.d3d_q[index].eng_ord)
                    };
                    if ctx.d3d_q[index].state == 1 {
                        let reported = ctx.last_notified_node_fence[node].load(Ordering::Acquire);
                        if fence_has_reached(reported, fence) {
                            ctx.d3d_q[index].state = 2;
                        }
                    }
                    if ctx.d3d_q[index].state == 0
                        && ctx.preempt[node].active.load(Ordering::Acquire) == 0
                    {
                        if ctx.d3d_q[index].software_control == 4 {
                            let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
                            let rejected = ctx.d3d_q[index].fence_id;
                            publish_completed_fence(&ctx.last_completed_fence[node], rejected);
                            ctx.d3d_q[index].state = 2;
                        } else if ctx.d3d_q[index].software_control == 3 {
                            // There is no hardware unbind operation yet. Keep
                            // this accepted packet pending rather than report
                            // a context switch that never happened.
                            if ctx.d3d_q[index].error_logged == 0 {
                                klog::record(
                                    b"CtxSwPend",
                                    u64::from(node as u32),
                                    u64::from(fence),
                                    0,
                                    0,
                                );
                                ctx.d3d_q[index].error_logged = 1;
                            }
                        } else if ctx.d3d_q[index].software_control != 0 {
                            // WDDM explicitly requested a non-rendering fence,
                            // or the null context was reserved before any
                            // channel on this node was live.
                            let control = ctx.d3d_q[index].software_control;
                            if control != 2 || ctx.node_hw_state[node].load(Ordering::Acquire) == 1
                            {
                                if unsafe {
                                    notify_dma_completed_sync(ctx, fence, node as u32, engine)
                                } {
                                    if control == 2 {
                                        let _ = ctx.node_hw_state[node].compare_exchange(
                                            1,
                                            0,
                                            Ordering::AcqRel,
                                            Ordering::Acquire,
                                        );
                                    }
                                    ctx.d3d_q[index].state = 2;
                                }
                            } else if ctx.d3d_q[index].error_logged == 0 {
                                klog::record(
                                    b"CtxSwRace",
                                    u64::from(node as u32),
                                    u64::from(fence),
                                    0,
                                    0,
                                );
                                ctx.d3d_q[index].error_logged = 1;
                            }
                        } else {
                            let (
                                ch,
                                root_pd2_pa,
                                root_ap,
                                gp_va,
                                gp_count,
                                sub_gp_va,
                                sub_gp_count,
                                inline_count,
                            ) = (
                                ctx.d3d_q[index].ch,
                                ctx.d3d_q[index].root_pd2_pa,
                                ctx.d3d_q[index].root_ap,
                                ctx.d3d_q[index].gp_va,
                                ctx.d3d_q[index].gp_count,
                                ctx.d3d_q[index].sub_gp_va,
                                ctx.d3d_q[index].sub_gp_count,
                                ctx.d3d_q[index].inline_count,
                            );
                            let item = &ctx.d3d_q[index];
                            let submission = if let Some(_gsp_guard) =
                                GspLockGuard::try_acquire(&ctx.gsp_lock)
                            {
                                let hw = unsafe { &mut *ctx.hw_exec };
                                if let Some(ch_idx) = hw.find_channel(ch).filter(|idx| {
                                    hw_channel_matches_root(hw, *idx, root_pd2_pa, root_ap)
                                }) {
                                    if inline_count != 0 {
                                        unsafe {
                                            crate::hw_exec::flush_tlb_gb202(&mut ctx.bar0_map);
                                            hw.submit_async(
                                                &mut ctx.bar0_map,
                                                ch_idx,
                                                &item.inline_entries[..inline_count as usize],
                                                fence,
                                                engine,
                                                0,
                                            )
                                        }
                                    } else {
                                        unsafe {
                                            hw.submit_d3d_async(
                                                &mut ctx.bar0_map,
                                                ch_idx,
                                                ctx.adapter.pci_device_id,
                                                gp_va,
                                                gp_count,
                                                sub_gp_va,
                                                sub_gp_count,
                                                fence,
                                                engine,
                                                ctx.bar1_pa,
                                                ctx.bar1_size,
                                            )
                                        }
                                    }
                                } else {
                                    Err(nv_win_abi::NvStatus::STATE_IN_USE)
                                }
                            } else {
                                Err(nv_win_abi::NvStatus::STATE_IN_USE)
                            };
                            match submission {
                                Ok(done_now) => {
                                    ctx.d3d_q[index].state = 1;
                                    if done_now {
                                        unsafe {
                                            notify_dma_completed_sync(
                                                ctx,
                                                fence,
                                                node as u32,
                                                engine,
                                            )
                                        };
                                        let reported = ctx.last_notified_node_fence[node]
                                            .load(Ordering::Acquire);
                                        if fence_has_reached(reported, fence) {
                                            ctx.d3d_q[index].state = 2;
                                        }
                                    }
                                }
                                Err(error) => {
                                    if error != nv_win_abi::NvStatus::STATE_IN_USE
                                        && ctx.d3d_q[index].error_logged == 0
                                    {
                                        klog::record(
                                            b"D3dErr",
                                            u64::from(ch),
                                            (u64::from(node as u32) << 32) | u64::from(fence),
                                            u64::from(error.0),
                                            u64::from(gp_count) | (u64::from(sub_gp_count) << 32),
                                        );
                                        ctx.d3d_q[index].error_logged = 1;
                                    }
                                    // A packet already accepted by dxgkrnl cannot be
                                    // converted into a synthetic completion.
                                }
                            }
                        }
                    }
                    if ctx.d3d_q[index].state == 2 {
                        ctx.d3d_q_head[node].store(head.wrapping_add(1), Ordering::Release);
                    }
                }
                let pending = &ctx.preempt[node];
                if pending.active.load(Ordering::Acquire) != 0 {
                    let preempt_tail = pending.tail.load(Ordering::Acquire);
                    let current_head = ctx.d3d_q_head[node].load(Ordering::Acquire);
                    if preempt_can_ack(&ctx.d3d_q, node as u32, current_head, preempt_tail) {
                        let preempt_fence = pending.fence.load(Ordering::Acquire);
                        let engine = pending.engine.load(Ordering::Acquire);
                        let last_done = ctx.last_notified_node_fence[node].load(Ordering::Acquire);
                        if unsafe {
                            notify_dma_preempted_sync(
                                ctx,
                                preempt_fence,
                                node as u32,
                                engine,
                                last_done,
                            )
                        } {
                            // Queued packets prior to the preemption were never
                            // sent to hardware. Dxgkrnl owns their resubmission.
                            let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
                            let mut canceled = current_head;
                            while canceled != preempt_tail {
                                let slot = &ctx.d3d_q[d3d_queue_slot(node as u32, canceled)];
                                if slot.software_control == 2 && slot.state == 0 {
                                    let _ = ctx.node_hw_state[node].compare_exchange(
                                        1,
                                        0,
                                        Ordering::AcqRel,
                                        Ordering::Acquire,
                                    );
                                } else if slot.software_control == 4 && slot.state == 0 {
                                    publish_completed_fence(
                                        &ctx.last_completed_fence[node],
                                        slot.fence_id,
                                    );
                                }
                                canceled = canceled.wrapping_add(1);
                            }
                            ctx.d3d_q_head[node].store(preempt_tail, Ordering::Release);
                            if pending.next_active.load(Ordering::Acquire) != 0 {
                                pending.fence.store(
                                    pending.next_fence.load(Ordering::Relaxed),
                                    Ordering::Relaxed,
                                );
                                pending.engine.store(
                                    pending.next_engine.load(Ordering::Relaxed),
                                    Ordering::Relaxed,
                                );
                                pending.tail.store(
                                    pending.next_tail.load(Ordering::Relaxed),
                                    Ordering::Relaxed,
                                );
                                pending.next_active.store(0, Ordering::Release);
                            } else {
                                pending.active.store(0, Ordering::Release);
                            }
                        }
                    }
                }
                node += 1;
            }
        }
        // Poll every 100 us while work is in flight, 1 ms when idle.
        let interval: i64 = if any_pending { -1_000 } else { -10_000 };
        unsafe { KeDelayExecutionThread(0, 0, &interval) };
    }
    if !ctx.hw_exec.is_null() {
        unsafe { (*ctx.hw_exec).poller_active.store(0, Ordering::Release) };
    }
    unsafe { PsTerminateSystemThread(0) };
}

unsafe fn start_hw_completion_poller(ctx: &mut WddmAdapterContext) -> bool {
    if !ctx.poller_thread.is_null() {
        return true;
    }
    ctx.poller_stop.store(0, Ordering::Release);
    let mut th: Handle = core::ptr::null_mut();
    let mut attrs = ObjectAttributes {
        length: size_of::<ObjectAttributes>() as u32,
        root_directory: core::ptr::null_mut(),
        object_name: core::ptr::null_mut(),
        attributes: OBJ_KERNEL_HANDLE,
        security_descriptor: core::ptr::null_mut(),
        security_quality_of_service: core::ptr::null_mut(),
    };
    let st = unsafe {
        PsCreateSystemThread(
            &mut th,
            0x0010_0000, // SYNCHRONIZE
            &mut attrs,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            hw_completion_poller,
            (ctx as *mut WddmAdapterContext).cast(),
        )
    };
    if st < 0 || th.is_null() {
        klog::record(b"PollThr", u64::from(st as u32), 0, 0, 0);
        return false;
    }
    ctx.poller_thread = th;
    true
}

const WORKER_JOIN_TIMEOUT_100NS: i64 = -100_000_000; // 10 seconds

unsafe fn stop_hw_completion_poller(ctx: &mut WddmAdapterContext) -> bool {
    if ctx.poller_thread.is_null() {
        return true;
    }
    ctx.poller_stop.store(1, Ordering::Release);
    let status = unsafe { ZwWaitForSingleObject(ctx.poller_thread, 0, &WORKER_JOIN_TIMEOUT_100NS) };
    klog::record(b"PollStop", u64::from(status as u32), 0, 0, 0);
    if status != NtStatus::SUCCESS.raw() {
        return false;
    }
    let _ = unsafe { ZwClose(ctx.poller_thread) };
    ctx.poller_thread = core::ptr::null_mut();
    true
}

unsafe fn start_channel_bind_worker(ctx: &mut WddmAdapterContext) -> bool {
    if !ctx.bind_thread.is_null() {
        return true;
    }
    ctx.bind_stop.store(0, Ordering::Release);
    let mut th: Handle = core::ptr::null_mut();
    let mut attrs = ObjectAttributes {
        length: size_of::<ObjectAttributes>() as u32,
        root_directory: core::ptr::null_mut(),
        object_name: core::ptr::null_mut(),
        attributes: OBJ_KERNEL_HANDLE,
        security_descriptor: core::ptr::null_mut(),
        security_quality_of_service: core::ptr::null_mut(),
    };
    let st = unsafe {
        PsCreateSystemThread(
            &mut th,
            0x0010_0000, // SYNCHRONIZE
            &mut attrs,
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            channel_bind_worker,
            (ctx as *mut WddmAdapterContext).cast(),
        )
    };
    if st < 0 || th.is_null() {
        klog::record(b"BindThr", u64::from(st as u32), 0, 0, 0);
        return false;
    }
    ctx.bind_thread = th;
    true
}

unsafe fn stop_channel_bind_worker(ctx: &mut WddmAdapterContext) -> bool {
    ctx.bind_stop.store(1, Ordering::Release);
    if ctx.bind_thread.is_null() {
        return true;
    }
    let status = unsafe { ZwWaitForSingleObject(ctx.bind_thread, 0, &WORKER_JOIN_TIMEOUT_100NS) };
    klog::record(b"BindStop", u64::from(status as u32), 0, 0, 0);
    if status != NtStatus::SUCCESS.raw() {
        return false;
    }
    let _ = unsafe { ZwClose(ctx.bind_thread) };
    ctx.bind_thread = core::ptr::null_mut();
    true
}

unsafe extern "system" fn dxgk_ddi_set_root_page_table(
    miniport_device_context: Pvoid,
    args: *const DxgkArgSetRootPageTable,
) {
    if miniport_device_context.is_null() || args.is_null() {
        return;
    }
    let ctx = unsafe { &mut *miniport_device_context.cast::<WddmAdapterContext>() };
    let arg = unsafe { &*args };
    let (ctx_h, node_ord) = if arg.h_context.is_null() {
        (0u32, 0u32)
    } else {
        let cw = unsafe { &*arg.h_context.cast::<WddmContextWrapper>() };
        (cw.handle, cw.node_ordinal)
    };
    let ap = if arg.segment_id == 1 {
        Aperture::Video
    } else {
        Aperture::SystemCoherent
    };
    if !arg.h_context.is_null() {
        let wrapper = unsafe { &*arg.h_context.cast::<WddmContextWrapper>() };
        wrapper
            .root_ap
            .store(u32::from(arg.segment_id == 1), Ordering::Relaxed);
        wrapper
            .root_pd2_pa
            .store(arg.segment_offset, Ordering::Release);
    }
    let mut bind_generation = None;
    {
        let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
        let _ = ctx.wddm_state.set_root_page_table(
            ctx_h,
            arg.segment_offset,
            ap,
            Some(&mut ctx.bar0_map),
        );
        if ctx_h != 0 && (node_ord as usize) < D3D_Q_NODE_COUNT {
            if arg.segment_offset == 0 {
                clear_bind_task(&mut ctx.bind_tasks, ctx_h);
            } else {
                if upsert_bind_task(
                    &mut ctx.bind_tasks,
                    ctx_h,
                    node_ord,
                    arg.segment_offset,
                    u32::from(arg.segment_id == 1),
                ) {
                    bind_generation = ctx
                        .bind_tasks
                        .iter()
                        .find(|task| task.active != 0 && task.context_handle == ctx_h)
                        .map(|task| task.generation);
                } else {
                    klog::record(
                        b"BindFull",
                        u64::from(ctx_h),
                        u64::from(node_ord),
                        arg.segment_offset,
                        0,
                    );
                }
            }
        }
    }
    klog::record(
        b"SetRootPT",
        u64::from(ctx_h),
        u64::from(arg.segment_id),
        arg.segment_offset,
        u64::from(arg.num_entries),
    );
    klog::record_u64x2(
        b"RootPA",
        arg.segment_offset,
        (u64::from(ctx_h) << 32) | u64::from(arg.segment_id),
    );
    // Reserve hardware use before acquiring the GSP lock. A null context switch
    // that won the reservation must retire before this context can go live.
    if ctx_h != 0 && (node_ord as usize) < D3D_Q_NODE_COUNT && arg.segment_offset != 0 {
        let state = &ctx.node_hw_state[node_ord as usize];
        let mut waits = 0u32;
        loop {
            match state.compare_exchange(0, 2, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) | Err(2) => break,
                Err(1) if waits < 1_000 && ctx.poller_stop.load(Ordering::Acquire) == 0 => {
                    let interval: i64 = -10_000;
                    unsafe { KeDelayExecutionThread(0, 0, &interval) };
                    waits += 1;
                }
                _ => {
                    klog::record(b"CtxWait", u64::from(node_ord), u64::from(ctx_h), 0, 0);
                    return;
                }
            }
        }
    }
    // SetRoot guarantees its targeted context is idle. Under gsp_lock, retire
    // an old-root channel and bind the latest root before WDDM resumes it.
    // A failed stop/evict stays pending with its DMA pinned for later retry.
    if !ctx.hw_exec.is_null() && !ctx.gsp_session.is_null() && arg.segment_offset != 0 {
        let _gsp_guard = GspLockGuard::acquire(&ctx.gsp_lock);
        if ctx_h != 0 && (node_ord as usize) < D3D_Q_NODE_COUNT {
            let ready = unsafe {
                ensure_deferred_channel(
                    &ctx.state_lock,
                    core::ptr::addr_of!(ctx.wddm_state),
                    &ctx.node_hw_state[node_ord as usize],
                    ctx.hw_exec,
                    ctx.gsp_session,
                    &mut ctx.bar0_map,
                    ctx_h,
                    node_ord,
                    arg.segment_offset,
                    u32::from(arg.segment_id == 1),
                )
            };
            if ready.is_some() {
                let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
                if ctx.bind_tasks.iter().any(|task| {
                    task.active != 0
                        && task.context_handle == ctx_h
                        && task.root_pd2_pa == arg.segment_offset
                        && task.root_ap == u32::from(arg.segment_id == 1)
                        && Some(task.generation) == bind_generation
                }) {
                    clear_bind_task(&mut ctx.bind_tasks, ctx_h);
                }
            } else {
                klog::record(
                    b"RootPend",
                    u64::from(ctx_h),
                    u64::from(node_ord),
                    arg.segment_offset,
                    0,
                );
            }
        } else {
            let hw = unsafe { &mut *ctx.hw_exec };
            let gsp = unsafe { &mut *ctx.gsp_session };
            let _ = unsafe { hw.bind_vaspace_live(gsp, &mut ctx.bar0_map, arg.segment_offset, ap) };
        }
    }
}

unsafe extern "system" fn dxgk_ddi_map_cpu_host_aperture(
    miniport_device_context: Pvoid,
    args: *const DxgkArgMapCpuHostAperture,
) -> NtStatusRaw {
    if miniport_device_context.is_null() || args.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let ctx = unsafe { &mut *miniport_device_context.cast::<WddmAdapterContext>() };
    let arg = unsafe { &*args };
    let first_page = if arg.p_cpu_host_aperture_pages.is_null() {
        0
    } else {
        unsafe { *arg.p_cpu_host_aperture_pages }
    };
    let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
    NtStatus::from_nv_status(ctx.wddm_state.map_cpu_host_aperture(
        arg.h_allocation as u32,
        u64::from(first_page),
        arg.number_of_pages,
    ))
    .raw()
}

unsafe extern "system" fn dxgk_ddi_unmap_cpu_host_aperture(
    miniport_device_context: Pvoid,
    args: *const DxgkArgUnmapCpuHostAperture,
) -> NtStatusRaw {
    if miniport_device_context.is_null() || args.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let ctx = unsafe { &mut *miniport_device_context.cast::<WddmAdapterContext>() };
    let arg = unsafe { &*args };
    let first_page = if arg.p_cpu_host_aperture_pages.is_null() {
        0
    } else {
        unsafe { *arg.p_cpu_host_aperture_pages }
    };
    let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
    let _ = ctx
        .wddm_state
        .unmap_cpu_host_aperture(u64::from(first_page));
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_create_hw_queue(
    h_context: Pvoid,
    args: *mut DxgkArgCreateHwQueue,
) -> NtStatusRaw {
    if h_context.is_null() || args.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let cw = unsafe { &*h_context.cast::<WddmContextWrapper>() };
    if cw.adapter.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let ctx = unsafe { &mut *cw.adapter };
    let arg = unsafe { &mut *args };
    let handle = {
        let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
        match ctx
            .wddm_state
            .create_hw_queue(cw.handle, arg.hw_queue_progress_fence_gpu_va)
        {
            Ok(h) => h,
            Err(e) => return NtStatus::from_nv_status(e).raw(),
        }
    };
    let raw = unsafe {
        ExAllocatePool2(
            POOL_FLAG_NON_PAGED,
            size_of::<WddmHwQueueWrapper>(),
            NVWIN_POOL_TAG,
        )
    };
    if raw.is_null() {
        let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
        let _ = ctx.wddm_state.destroy_hw_queue(handle);
        return NtStatus::INSUFFICIENT_RESOURCES.raw();
    }
    unsafe {
        let w = raw.cast::<WddmHwQueueWrapper>();
        (*w).adapter = cw.adapter;
        (*w).handle = handle;
        arg.h_hw_queue = raw;
    }
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_destroy_hw_queue(h_hw_queue: Pvoid) -> NtStatusRaw {
    if h_hw_queue.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let w = unsafe { &*h_hw_queue.cast::<WddmHwQueueWrapper>() };
    if !w.adapter.is_null() {
        let ctx = unsafe { &mut *w.adapter };
        let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
        let _ = ctx.wddm_state.destroy_hw_queue(w.handle);
    }
    unsafe { ExFreePoolWithTag(h_hw_queue, NVWIN_POOL_TAG) };
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_submit_command_to_hw_queue(
    miniport_device_context: Pvoid,
    args: *const DxgkArgSubmitCommandToHwQueue,
) -> NtStatusRaw {
    if miniport_device_context.is_null() || args.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let ctx = unsafe { &mut *miniport_device_context.cast::<WddmAdapterContext>() };
    let arg = unsafe { &*args };
    let hwq_h = if arg.h_hw_queue.is_null() {
        0
    } else {
        unsafe { (*arg.h_hw_queue.cast::<WddmHwQueueWrapper>()).handle }
    };
    let family = ctx
        .adapter
        .identity
        .map_or(ArchFamily::Blackwell2, |id| id.arch_family);
    let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
    let res = ctx.wddm_state.submit_gpfifo_work(
        family,
        hwq_h,
        0,
        arg.dma_buffer_virtual_address,
        arg.dma_buffer_size,
        arg.hw_queue_progress_fence_id as u32,
        arg.hw_queue_progress_fence_id,
        true,
        Some(&mut ctx.bar0_map),
    );
    match res {
        Ok(_) => NtStatus::SUCCESS.raw(),
        Err(e) => NtStatus::from_nv_status(e).raw(),
    }
}

unsafe extern "system" fn dxgk_ddi_signal_monitored_fence(
    h_context: Pvoid,
    args: *mut DxgkArgSignalMonitoredFence,
) -> NtStatusRaw {
    if h_context.is_null() || args.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let cw = unsafe { &*h_context.cast::<WddmContextWrapper>() };
    if cw.adapter.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let ctx = unsafe { &mut *cw.adapter };
    let arg = unsafe { &*args };
    if !arg.monitored_fence_cpu_va.is_null() {
        unsafe {
            core::ptr::write_volatile(
                arg.monitored_fence_cpu_va.cast::<u64>(),
                arg.monitored_fence_value,
            );
        }
    }
    {
        let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
        let _ = ctx
            .wddm_state
            .signal_monitored_fence(arg.monitored_fence_value);
    }
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_get_standard_allocation_driver_data(
    miniport_device_context: Pvoid,
    _args: Pvoid,
) -> NtStatusRaw {
    if miniport_device_context.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_create_context(
    h_device: Pvoid,
    args: *mut DxgkArgCreateContext,
) -> NtStatusRaw {
    if h_device.is_null() || args.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let dev = unsafe { &*h_device.cast::<WddmDeviceWrapper>() };
    if dev.adapter.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let ctx = unsafe { &mut *dev.adapter };
    let arg = unsafe { &mut *args };
    let handle = {
        let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
        match ctx
            .wddm_state
            .create_context(dev.handle, arg.node_ordinal, arg.engine_affinity)
        {
            Ok(h) => h,
            Err(nv_err) => return NtStatus::from_nv_status(nv_err).raw(),
        }
    };
    let raw = unsafe {
        ExAllocatePool2(
            POOL_FLAG_NON_PAGED,
            size_of::<WddmContextWrapper>(),
            NVWIN_POOL_TAG,
        )
    };
    if raw.is_null() {
        let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
        let _ = ctx.wddm_state.destroy_context(handle);
        return NtStatus::INSUFFICIENT_RESOURCES.raw();
    }
    let is_va = (arg.flags & 0x4) != 0;
    unsafe {
        let w = raw.cast::<WddmContextWrapper>();
        (*w).adapter = dev.adapter;
        (*w).handle = handle;
        (*w).node_ordinal = arg.node_ordinal;
        (*w).root_pd2_pa = AtomicU64::new(0);
        (*w).root_ap = AtomicU32::new(0);
        arg.h_context = raw;
        if !arg.private_driver_data.is_null() && arg.private_driver_data_size >= 0x0db4 {
            let pdata = core::slice::from_raw_parts_mut(
                arg.private_driver_data.cast::<u8>(),
                arg.private_driver_data_size as usize,
            );
            let magic = u32::from_le_bytes(pdata[0..4].try_into().unwrap());
            let sub_magic = u32::from_le_bytes(pdata[0x0c..0x10].try_into().unwrap());
            if magic == nv_win_abi::wddm::NVL_ESC_SIGNATURE && sub_magic == 0x4e56_4458 {
                pdata[0x0d70..0x0d74].copy_from_slice(&handle.to_le_bytes());
                pdata[0x0d74..0x0d78].copy_from_slice(&1u32.to_le_bytes());
                pdata[0x0d80..0x0d84].copy_from_slice(&1u32.to_le_bytes());
                pdata[0x0dac..0x0db0].copy_from_slice(&0x10000u32.to_le_bytes());
                pdata[0x0db0..0x0db4].copy_from_slice(&0x4000u32.to_le_bytes());
            }
        }
        arg.context_info = DxgkContextInfo {
            dma_buffer_size: if is_va { 0 } else { 0x10000 },
            dma_buffer_segment_set: 0,
            dma_buffer_private_data_size: 0x4000,
            allocation_list_size: if is_va { 0 } else { 0x200 },
            patch_location_list_size: 0,
            reserved: 0,
            caps: 1, // NoPatchingRequired
            paging_companion_node_id: 0,
        };
    }
    klog::record(
        b"CreateCtx",
        u64::from(handle),
        u64::from(arg.node_ordinal),
        u64::from(arg.flags),
        u64::from(arg.private_driver_data_size),
    );
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_destroy_context(h_context: Pvoid) -> NtStatusRaw {
    if h_context.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let w = unsafe { &*h_context.cast::<WddmContextWrapper>() };
    klog::record(
        b"DestrCtx",
        u64::from(w.handle),
        u64::from(w.node_ordinal),
        0,
        0,
    );
    if !w.adapter.is_null() {
        let ctx = unsafe { &mut *w.adapter };
        // Disallow a late PASSIVE deferred bind before taking the GSP lock.
        // A binder already holding that lock can finish safely; teardown then
        // frees its channel after acquiring the same lock.
        {
            let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
            let _ = ctx.wddm_state.destroy_context(w.handle);
            clear_bind_task(&mut ctx.bind_tasks, w.handle);
        }
        if !ctx.hw_exec.is_null() {
            let _gsp_guard = GspLockGuard::acquire(&ctx.gsp_lock);
            let gsp_opt = if ctx.gsp_session.is_null() {
                None
            } else {
                Some(unsafe { &mut *ctx.gsp_session })
            };
            if !unsafe {
                (*ctx.hw_exec).destroy_channel(gsp_opt, &mut ctx.bar0_map, w.handle, false)
            } {
                // Software liveness was cleared above to bar new binds. Keep
                // this wrapper so a later DestroyContext can retry RM cleanup.
                klog::record(b"CtxDying", u64::from(w.handle), 0, 0, 0);
                return NtStatus::UNSUCCESSFUL.raw();
            }
        }
    }
    unsafe { ExFreePoolWithTag(h_context, NVWIN_POOL_TAG) };
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_build_paging_buffer(
    miniport_device_context: Pvoid,
    args: Pvoid,
) -> NtStatusRaw {
    if miniport_device_context.is_null() || args.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let ctx = unsafe { &mut *miniport_device_context.cast::<WddmAdapterContext>() };
    let arg = unsafe { &*args.cast::<DxgkArgBuildPagingBuffer>() };
    if matches!(arg.operation, 8 | 9 | 11 | 12) {
        klog::record(
            b"PgBuild",
            u64::from(arg.operation),
            u64::from(arg.multipass_offset),
            u64::from(arg.dma_size),
            u64::from(arg.dma_buffer_private_data_size),
        );
        // record() emits only eight hex digits per argument. Keep full GPU VA
        // and packed write offset/system-context flag in the 64-bit variant.
        klog::record_u64x2(
            b"PgBVa",
            arg.dma_buffer_gpu_va,
            (u64::from(arg.dma_buffer_write_offset) << 32)
                | u64::from(!arg.h_system_context.is_null()),
        );
    }
    match arg.operation {
        11 => {
            // DXGK_OPERATION_UPDATE_PAGE_TABLE: write native Blackwell Ver3 PDEs/dual-PDE0s/PTEs.
            let upd = unsafe {
                &*(arg
                    .payload
                    .as_ptr()
                    .cast::<DxgkBuildPagingUpdatePageTable>())
            };
            let pt_cpu = upd.page_table_address_lo as *mut u8;
            let repeat = (upd.flags & 1) != 0;
            if upd.update_mode == 0 && !pt_cpu.is_null() && !upd.p_page_table_entries.is_null() {
                let count = upd.num_page_table_entries as usize;
                let start = upd.start_index as usize;
                let mut i = 0usize;
                while i < count {
                    let src = unsafe { *upd.p_page_table_entries.add(if repeat { 0 } else { i }) };
                    let valid = (src.flags & 1) != 0 && (src.flags & 2) == 0;
                    let cached = (src.flags & 4) != 0 || ((src.flags >> 5) & 0x1f) == 1;
                    let ro = (src.flags & 8) != 0;
                    let seg = ((src.flags >> 5) & 0x1f) as u32;
                    let ap = if seg == 1 {
                        Aperture::Video
                    } else {
                        Aperture::SystemCoherent
                    };
                    let pa = src.page_address << 12;
                    let idx = start + i;
                    match upd.page_table_level {
                        0 if idx < 512 => {
                            let val = if valid {
                                encode_pte_v3_with_kind(
                                    Pte {
                                        address: pa,
                                        aperture: ap,
                                        protection: if ro {
                                            Protection::ReadOnly
                                        } else {
                                            Protection::ReadWriteAtomic
                                        },
                                        cached,
                                        access_counters_disabled: true,
                                    },
                                    6, // NV_MMU_PTE_KIND_GENERIC_MEMORY (required on GB202 VID_MEM)
                                )
                                .unwrap_or(0)
                            } else {
                                0
                            };
                            unsafe {
                                core::ptr::write_volatile(pt_cpu.cast::<u64>().add(idx), val)
                            };
                        }
                        1 if idx < 256 => {
                            let [lo, hi] = if valid {
                                encode_dual_pde0_v3(None, Some((pa, ap, !cached)))
                                    .unwrap_or([V3_PDE_INVALID, V3_PDE_INVALID])
                            } else {
                                [V3_PDE_INVALID, V3_PDE_INVALID]
                            };
                            unsafe {
                                let dst = pt_cpu.cast::<u64>().add(idx * 2);
                                core::ptr::write_volatile(dst, lo);
                                core::ptr::write_volatile(dst.add(1), hi);
                            }
                        }
                        2 | 3 if idx < 512 => {
                            // Never clobber KMD's private PD2[3] entry at level 3.
                            if upd.page_table_level == 3 && idx == 3 {
                                i += 1;
                                continue;
                            }
                            let val = if valid {
                                encode_pde_v3(pa, ap, !cached).unwrap_or(V3_PDE_INVALID)
                            } else {
                                V3_PDE_INVALID
                            };
                            unsafe {
                                core::ptr::write_volatile(pt_cpu.cast::<u64>().add(idx), val)
                            };
                        }
                        _ => {}
                    }
                    i += 1;
                }
                if upd.page_table_level == 3 && !ctx.hw_exec.is_null() {
                    let pd2_pa = unsafe { MmGetPhysicalAddress(pt_cpu.cast()) };
                    unsafe { (*ctx.hw_exec).patch_wddm_pd2(pd2_pa, pt_cpu) };
                }
                core::sync::atomic::fence(Ordering::SeqCst);
                if count > 0 {
                    let s0 = unsafe { *upd.p_page_table_entries };
                    if upd.page_table_level == 0
                        && upd.first_pte_virtual_address == 0x0000_0002_0260_0000
                        && (s0.flags & 1) != 0
                        && !ctx.hw_exec.is_null()
                    {
                        unsafe { (*ctx.hw_exec).last_ce_pb_pa = s0.page_address << 12 };
                    }
                }
            }
        }
        12 => {
            // DXGK_OPERATION_FLUSH_TLB: synchronous Blackwell GB202 MMU TLB + L2 sysmem flush.
            crate::hw_exec::flush_tlb_gb202(&mut ctx.bar0_map);
        }
        9 => {
            let fv = unsafe { &*(arg.payload.as_ptr().cast::<DxgkBuildPagingFillVirtual>()) };
            klog::record_u64x2(
                b"PgFillVA",
                fv.destination_virtual_address,
                fv.fill_size_in_bytes,
            );
            klog::record(b"PgFill", u64::from(fv.fill_pattern), 0, 0, 0);
        }
        8 => {
            let tv = unsafe {
                &*(arg
                    .payload
                    .as_ptr()
                    .cast::<DxgkBuildPagingTransferVirtual>())
            };
            klog::record_u64x2(
                b"PgXferVA",
                tv.source_virtual_address,
                tv.destination_virtual_address,
            );
            klog::record_u64x2(
                b"PgXferSz",
                tv.transfer_size_in_bytes,
                u64::from(tv.transfer_direction),
            );
        }
        _ => {
            klog::record(
                b"PgOther",
                u64::from(arg.operation),
                u64::from(arg.dma_size),
                u64::from(arg.dma_buffer_private_data_size),
                u64::from(arg.multipass_offset),
            );
        }
    }
    let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
    let _ = ctx
        .wddm_state
        .build_paging_op(arg.operation, 0, 0, 0, Aperture::Video, None);
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_submit_command(
    miniport_device_context: Pvoid,
    args: *const DxgkArgSubmitCommand,
) -> NtStatusRaw {
    if miniport_device_context.is_null() || args.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let ctx = unsafe { &mut *miniport_device_context.cast::<WddmAdapterContext>() };
    let arg = unsafe { &*args };
    let fence_id = arg.submission_fence_id;
    let node_ord = arg.node_ordinal;
    let eng_ord = arg.engine_ordinal;
    klog::record(
        b"Submit",
        u64::from(fence_id),
        u64::from(node_ord),
        u64::from(arg.dma_buffer_size),
        u64::from(arg.flags),
    );
    if (arg.flags & 1) != 0 {
        klog::record_u64x2(
            b"PgSubmit",
            (u64::from(arg.dma_buffer_submission_start_offset) << 32)
                | u64::from(arg.dma_buffer_submission_end_offset),
            (u64::from(arg.dma_buffer_private_data_start_offset) << 32)
                | u64::from(arg.dma_buffer_private_data_end_offset),
        );
        klog::record_u64x2(
            b"PgSubVA",
            arg.dma_buffer_physical_address,
            arg.dma_buffer_virtual_address,
        );
        klog::record(
            b"PgSubMeta",
            u64::from(arg.dma_buffer_segment_id),
            u64::from(arg.engine_ordinal),
            u64::from(arg.flags),
            u64::from(arg.dma_buffer_private_data_size),
        );
    }
    if (arg.flags & 0x40) != 0 {
        klog::record(
            b"CtxSwPhy",
            u64::from(fence_id),
            u64::from(node_ord),
            u64::from(eng_ord),
            u64::from(arg.flags),
        );
        klog::record(
            b"CtxSwSpan",
            u64::from(arg.dma_buffer_size),
            u64::from(arg.dma_buffer_submission_start_offset),
            u64::from(arg.dma_buffer_submission_end_offset),
            u64::from(!arg.h_context.is_null()),
        );
    }
    if node_ord as usize >= D3D_Q_NODE_COUNT {
        klog::record(b"PhysNode", u64::from(node_ord), u64::from(fence_id), 0, 0);
        return NtStatus::SUCCESS.raw();
    }
    {
        let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
        let node = node_ord as usize;
        let head = ctx.d3d_q_head[node].load(Ordering::Acquire);
        let tail = ctx.d3d_q_tail[node].load(Ordering::Acquire);
        if tail.wrapping_sub(head) >= D3D_Q_NODE_CAPACITY {
            klog::record(b"PhysFull", u64::from(node_ord), u64::from(fence_id), 0, 0);
            return NtStatus::SUCCESS.raw();
        }
        let _ = ctx.wddm_state.submit_command(0, fence_id, false);
        let slot = &mut ctx.d3d_q[d3d_queue_slot(node_ord, tail)];
        slot.ch = 0;
        slot.root_pd2_pa = 0;
        slot.root_ap = 0;
        slot.node_ord = node_ord;
        slot.eng_ord = eng_ord;
        slot.fence_id = fence_id;
        slot.gp_va = 0;
        slot.gp_count = 0;
        slot.sub_gp_va = 0;
        slot.sub_gp_count = 0;
        slot.inline_count = 0;
        // BuildPagingBuffer can leave deferred transfer/fill work in this
        // packet. Until its exact DMA range is decoded, a Paging flag is not
        // evidence of completion; leave the packet pending for recovery.
        slot.software_control = 0;
        slot.state = 0;
        slot.error_logged = 0;
        ctx.d3d_q_tail[node].store(tail.wrapping_add(1), Ordering::Release);
    }
    // A physical DMA packet is never acknowledged without verified execution.
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_submit_command_virtual(
    miniport_device_context: Pvoid,
    args: *const DxgkArgSubmitCommandVirtual,
) -> NtStatusRaw {
    if miniport_device_context.is_null() || args.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let ctx = unsafe { &mut *miniport_device_context.cast::<WddmAdapterContext>() };
    let arg = unsafe { &*args };
    let (ch, root_pd2_pa, root_ap) = if arg.h_context.is_null() {
        (0, 0, 0)
    } else {
        let wrapper = unsafe { &*arg.h_context.cast::<WddmContextWrapper>() };
        (
            wrapper.handle,
            wrapper.root_pd2_pa.load(Ordering::Acquire),
            wrapper.root_ap.load(Ordering::Relaxed),
        )
    };
    let fence_id = arg.submission_fence_id;
    let node_ord = arg.node_ordinal;
    let eng_ord = arg.engine_ordinal;
    if (arg.flags & 1) != 0 {
        klog::record(
            b"PgVirt",
            u64::from(fence_id),
            u64::from(node_ord),
            u64::from(eng_ord),
            u64::from(arg.flags),
        );
        klog::record_u64x2(
            b"PgVirtVA",
            arg.dma_buffer_virtual_address,
            (u64::from(arg.dma_buffer_size) << 32) | u64::from(arg.dma_buffer_private_data_size),
        );
        klog::record_u64x2(
            b"PgVirtRt",
            root_pd2_pa,
            (u64::from(ch) << 32) | u64::from(root_ap),
        );
    }

    // Decode pre-encoded 64-bit Blackwell GPFIFO entries from nvcuda64.dll's NVDA private data.
    // CRITICAL: use `dma_buffer_umd_private_data_size` (actual UMD payload copied by dxgkrnl),
    // NOT `dma_buffer_private_data_size` (full reusable 0x400 kernel buffer with stale tail bytes!).
    let mut gp_entries = [0u64; 64];
    let mut gp_count = 0usize;
    let mut gp_overflow = false;
    let mut d3d_gp_va = 0u64;
    let mut d3d_gp_count = 0u32;
    let mut d3d_sub_gp_va = 0u64;
    let mut d3d_sub_gp_count = 0u32;
    let mut d3d_malformed = false;
    let umd_priv_sz = arg
        .dma_buffer_umd_private_data_size
        .min(arg.dma_buffer_private_data_size);
    let context_switch = (arg.flags & 0x40) != 0;
    let proven_null_switch =
        context_switch && arg.h_context.is_null() && arg.dma_buffer_size == 0 && umd_priv_sz == 0;
    let mut software_control = if proven_null_switch {
        2
    } else if context_switch {
        3
    } else if !context_switch && (arg.flags & 0x8) != 0 {
        1
    } else {
        0
    };
    if context_switch && !proven_null_switch {
        // A valid switch still needs a hardware unbind. The queue keeps it
        // pending until that operation is implemented or recovery runs.
        klog::record(
            b"CtxSwUns",
            u64::from(node_ord),
            u64::from(fence_id),
            u64::from(arg.flags),
            u64::from(arg.dma_buffer_size),
        );
    }
    if !arg.dma_buffer_private_data.is_null() && umd_priv_sz >= 0x10 {
        let pdata = unsafe {
            core::slice::from_raw_parts(
                arg.dma_buffer_private_data.cast::<u8>(),
                umd_priv_sz as usize,
            )
        };
        let magic = u32::from_le_bytes(pdata[0..4].try_into().unwrap());
        if magic == nv_win_abi::wddm::NVL_ESC_SIGNATURE {
            let off = u32::from_le_bytes(pdata[0x0c..0x10].try_into().unwrap()) as usize;
            if off == 0x30 && off + 8 <= pdata.len() {
                // CUDA nvcuda64.dll NVDA private data: raw 64-bit GPFIFO entries at [off..].
                let mut pos = off;
                while pos + 8 <= pdata.len() {
                    let entry = u64::from_le_bytes(pdata[pos..pos + 8].try_into().unwrap());
                    if entry != 0 {
                        if gp_count < gp_entries.len() {
                            gp_entries[gp_count] = entry;
                            gp_count += 1;
                        } else {
                            gp_overflow = true;
                        }
                    }
                    pos += 8;
                }
            }
            if gp_count == 0 && (off == 0x180 || off == 0x354) {
                // D3D12 nvwgf2umx.dll NVDA private data: GPU-resident GPFIFO array at pdata[0x20], count at pdata[0x18].
                let h18 = if pdata.len() >= 0x1c {
                    u32::from_le_bytes(pdata[0x18..0x1c].try_into().unwrap())
                } else {
                    0
                };
                let h20 = if pdata.len() >= 0x28 {
                    u64::from_le_bytes(pdata[0x20..0x28].try_into().unwrap())
                } else {
                    0
                };
                if h18 > 0 {
                    if h20 == 0 {
                        d3d_malformed = true;
                    } else {
                        d3d_gp_va = h20;
                        d3d_gp_count = h18;
                        if node_ord == 3 && pdata.len() >= 0x290 {
                            let sub_n = u32::from_le_bytes(pdata[0x274..0x278].try_into().unwrap());
                            let sub_cnt =
                                u32::from_le_bytes(pdata[0x284..0x288].try_into().unwrap());
                            let sub_off =
                                u64::from_le_bytes(pdata[0x288..0x290].try_into().unwrap());
                            if sub_n >= 2 && sub_cnt > 0 {
                                if sub_off == 0 {
                                    d3d_malformed = true;
                                } else if let Some(sub_va) = h20.checked_add(sub_off) {
                                    d3d_sub_gp_count = sub_cnt;
                                    d3d_sub_gp_va = sub_va;
                                    klog::record_u64x2(
                                        b"D3dSub",
                                        (u64::from(fence_id) << 32) | u64::from(sub_cnt),
                                        d3d_sub_gp_va,
                                    );
                                } else {
                                    d3d_malformed = true;
                                }
                            }
                        }
                    }
                }
            } else if gp_count == 0 {
                // Unknown/D3D11/DWM NVDA layout: log and complete cleanly without slamming
                // non-GPFIFO metadata into the GB202 host engine.
                klog::record(
                    b"SubOth",
                    u64::from(ch),
                    (u64::from(node_ord) << 32) | u64::from(fence_id),
                    off as u64,
                    u64::from(umd_priv_sz),
                );
            }
        }
    }
    if gp_overflow {
        klog::record(
            b"SubGp",
            u64::from(ch),
            (u64::from(node_ord) << 32) | u64::from(fence_id),
            gp_count as u64,
            u64::from(gp_overflow),
        );
    }
    if (arg.h_context.is_null() && software_control == 0)
        || (software_control == 0
            && (gp_overflow
                || d3d_malformed
                || (gp_count == 0 && d3d_gp_count == 0 && d3d_sub_gp_count == 0)
                || !d3d_list_descriptor_valid(d3d_gp_va, d3d_gp_count, D3D_PRIMARY_MAX_GP_ENTRIES)
                || !d3d_list_descriptor_valid(
                    d3d_sub_gp_va,
                    d3d_sub_gp_count,
                    D3D_SECONDARY_MAX_GP_ENTRIES,
                )))
    {
        return reject_virtual_packet(ctx, node_ord, fence_id);
    }
    if node_ord as usize >= ctx.last_notified_node_fence.len() || ctx.hw_exec.is_null() {
        klog::record(
            b"HwNoCh",
            u64::from(ch),
            u64::from(node_ord),
            u64::from(fence_id),
            0,
        );
        return reject_virtual_packet(ctx, node_ord, fence_id);
    }
    {
        // Dxgkrnl can enter this DDI on multiple CPU cores. Serialize slot
        // publication; the PASSIVE consumer observes a complete slot only
        // after the tail's release store.
        let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
        let node = node_ord as usize;
        let head = ctx.d3d_q_head[node].load(Ordering::Acquire);
        let tail = ctx.d3d_q_tail[node].load(Ordering::Acquire);
        if tail.wrapping_sub(head) >= D3D_Q_NODE_CAPACITY {
            klog::record(
                b"D3dFull",
                u64::from(ch),
                u64::from(fence_id),
                u64::from(head),
                u64::from(tail),
            );
            return NtStatus::INVALID_PARAMETER.raw();
        }
        if proven_null_switch
            && ctx.node_hw_state[node]
                .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
        {
            software_control = 3;
            klog::record(b"CtxSwPend", u64::from(node_ord), u64::from(fence_id), 0, 0);
        }
        if software_control == 0 && root_pd2_pa != 0 && ctx.wddm_state.context_is_live(ch) {
            if !upsert_bind_task(&mut ctx.bind_tasks, ch, node_ord, root_pd2_pa, root_ap) {
                klog::record(
                    b"BindFull",
                    u64::from(ch),
                    u64::from(node_ord),
                    root_pd2_pa,
                    0,
                );
            }
        }
        let _ = ctx.wddm_state.submit_command(ch, fence_id, true);
        let slot = &mut ctx.d3d_q[d3d_queue_slot(node_ord, tail)];
        slot.ch = ch;
        slot.root_pd2_pa = root_pd2_pa;
        slot.root_ap = root_ap;
        slot.node_ord = node_ord;
        slot.eng_ord = eng_ord;
        slot.fence_id = fence_id;
        slot.gp_va = d3d_gp_va;
        slot.gp_count = d3d_gp_count;
        slot.sub_gp_count = d3d_sub_gp_count;
        slot.sub_gp_va = d3d_sub_gp_va;
        slot.inline_count = gp_count as u32;
        slot.inline_entries.copy_from_slice(&gp_entries);
        slot.software_control = software_control;
        slot.state = 0;
        slot.error_logged = 0;
        ctx.d3d_q_tail[node].store(tail.wrapping_add(1), Ordering::Release);
    }
    NtStatus::SUCCESS.raw()
}

#[inline(never)]
unsafe fn notify_dma_preempted_sync(
    ctx: &WddmAdapterContext,
    preemption_fence_id: u32,
    node_ordinal: u32,
    engine_ordinal: u32,
    last_completed_fence_id: u32,
) -> bool {
    let Some(sync_exec) = ctx.dxgk_interface.dxgk_cb_synchronize_execution else {
        return false;
    };
    let mut payload = SyncNotifyCtx {
        adapter: ctx,
        data: DxgkArgCbNotifyInterruptData::dma_preempted(
            preemption_fence_id,
            last_completed_fence_id,
            node_ordinal,
            engine_ordinal,
        ),
    };
    let mut ret: u8 = 0;
    let status = unsafe {
        sync_exec(
            ctx.dxgk_interface.device_handle,
            sync_notify_dma_completed,
            (&mut payload as *mut SyncNotifyCtx).cast(),
            0,
            &mut ret,
        )
    };
    status >= 0 && ret != 0
}
unsafe extern "system" fn dxgk_ddi_preempt_command(
    miniport_device_context: Pvoid,
    args: *const DxgkArgPreemptCommand,
) -> NtStatusRaw {
    if miniport_device_context.is_null() || args.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let ctx = unsafe { &mut *miniport_device_context.cast::<WddmAdapterContext>() };
    let arg = unsafe { &*args };
    let fence = arg.preemption_fence_id;
    let node_ord = arg.node_ordinal;
    let eng_ord = arg.engine_ordinal;
    if node_ord as usize >= D3D_Q_NODE_COUNT {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    klog::record(
        b"Preempt",
        u64::from(fence),
        u64::from(node_ord),
        u64::from(eng_ord),
        u64::from(arg.flags),
    );
    {
        let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
        let node = node_ord as usize;
        let pending = &ctx.preempt[node];
        let tail = ctx.d3d_q_tail[node].load(Ordering::Acquire);
        if pending.active.load(Ordering::Acquire) == 0 {
            pending.fence.store(fence, Ordering::Relaxed);
            pending.engine.store(eng_ord, Ordering::Relaxed);
            pending.tail.store(tail, Ordering::Relaxed);
            pending.active.store(1, Ordering::Release);
        } else if pending.next_active.load(Ordering::Acquire) == 0 {
            pending.next_fence.store(fence, Ordering::Relaxed);
            pending.next_engine.store(eng_ord, Ordering::Relaxed);
            pending.next_tail.store(tail, Ordering::Relaxed);
            pending.next_active.store(1, Ordering::Release);
        } else {
            klog::record(b"PreFull", u64::from(node_ord), u64::from(fence), 0, 0);
        }
        let _ = ctx.wddm_state.preempt_command(fence);
    }
    // Acknowledge only after the worker sees the node's hardware work complete.
    // WDDM treats any non-success status from this DDI as a bugcheck.
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_control_interrupt(
    miniport_device_context: Pvoid,
    interrupt_type: u32,
    enable: u8,
) -> NtStatusRaw {
    klog::record(
        b"CtrlInt",
        u64::from(interrupt_type),
        u64::from(enable),
        0,
        0,
    );
    if miniport_device_context.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let ctx = unsafe { &mut *miniport_device_context.cast::<WddmAdapterContext>() };
    NtStatus::from_nv_status(
        ctx.wddm_state
            .control_interrupt(interrupt_type, enable != 0),
    )
    .raw()
}

/// WDDM invokes `DxgkDdiEscape` at `PASSIVE_LEVEL`.
unsafe extern "system" fn dxgk_ddi_escape(
    miniport_device_context: Pvoid,
    escape: *const DxgkArgEscape,
) -> NtStatusRaw {
    if miniport_device_context.is_null() || escape.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let esc = unsafe { &*escape };
    if esc.private_driver_data.is_null() || esc.private_driver_data_size == 0 {
        return NtStatus::INVALID_PARAMETER.raw();
    }

    let buf = unsafe {
        core::slice::from_raw_parts_mut(
            esc.private_driver_data.cast::<u8>(),
            esc.private_driver_data_size as usize,
        )
    };
    let (esc_id, esc_sub) = if buf.len() >= 0x30 {
        // NvlEscapeHeader: +0x00 sig, +0x04 ver, +0x08 size, +0x0c client_sig, +0x10 escape_id
        let eid = u32::from_le_bytes(buf[0x10..0x14].try_into().unwrap());
        let sub = match eid {
            0x0500_002b | 0x0500_0024 if buf.len() >= 0x3c => {
                u32::from_le_bytes(buf[0x38..0x3c].try_into().unwrap())
            }
            0x0500_0003 | 0x0500_0021 | 0x0500_002a if buf.len() >= 0x40 => {
                u32::from_le_bytes(buf[0x3c..0x40].try_into().unwrap())
            }
            _ => u32::from_le_bytes(buf[0x00..0x04].try_into().unwrap()),
        };
        (eid, sub)
    } else {
        (0, 0)
    };
    let ctx = miniport_device_context.cast::<WddmAdapterContext>();
    let res = unsafe {
        // Dxgkrnl serializes adapter teardown against this DDI. Share the GSP/RM lock
        // with admin IOCTLs, telemetry and context teardown while the RPC can wait.
        let _gsp_guard = GspLockGuard::acquire(&(*ctx).gsp_lock);
        let identity = (*ctx).adapter.identity;
        let rm_server = &mut (*ctx).rm_server;
        if let Some(gsp) = (*ctx).gsp_session.as_mut() {
            gsp.dispatch_escape(&mut (*ctx).bar0_map, rm_server, identity, buf)
        } else {
            dispatch_escape(rm_server, identity, buf)
        }
    };
    if let Err(nv_err) = res {
        klog::record(
            b"DgkEsErr",
            u64::from(esc_id),
            buf.len() as u64,
            u64::from(esc_sub),
            u64::from(nv_err.0),
        );
    }
    match res {
        Ok(_) => NtStatus::SUCCESS.raw(),
        Err(nv_err) => NtStatus::from_nv_status(nv_err).raw(),
    }
}

unsafe extern "system" fn dxgk_ddi_interrupt_routine(
    miniport_device_context: Pvoid,
    _message_number: u32,
) -> u8 {
    if miniport_device_context.is_null() {
        return 0;
    }
    let ctx = unsafe { &mut *miniport_device_context.cast::<WddmAdapterContext>() };
    let Some(ev) = ctx.wddm_state.take_pending_interrupt() else {
        return 0;
    };
    if let Some(notify) = ctx.dxgk_interface.dxgk_cb_notify_interrupt {
        let data = if ev.is_hw_queue {
            DxgkArgCbNotifyInterruptData::monitored_fence_signaled(ev.node_ordinal, 0)
        } else {
            DxgkArgCbNotifyInterruptData::dma_completed(ev.fence_id, ev.node_ordinal, 0)
        };
        unsafe { notify(ctx.dxgk_interface.device_handle, &data) };
    }
    if let Some(queue_dpc) = ctx.dxgk_interface.dxgk_cb_queue_dpc {
        let _ = unsafe { queue_dpc(ctx.dxgk_interface.device_handle) };
    }
    1
}

unsafe extern "system" fn dxgk_ddi_dpc_routine(miniport_device_context: Pvoid) {
    if miniport_device_context.is_null() {
        return;
    }
    let ctx = unsafe { &mut *miniport_device_context.cast::<WddmAdapterContext>() };
    {
        let _guard = unsafe { ctx.state_lock.lock_at_dpc() };
        ctx.wddm_state.record_dpc_completed();
    }
    if let Some(notify_dpc) = ctx.dxgk_interface.dxgk_cb_notify_dpc {
        unsafe { notify_dpc(ctx.dxgk_interface.device_handle) };
    }
}

unsafe extern "system" fn dxgk_ddi_reset_from_timeout(
    miniport_device_context: Pvoid,
) -> NtStatusRaw {
    if miniport_device_context.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    // WDDM requires a successful reset to guarantee that the GPU is no longer accessing memory.
    // Until an adapter-wide hardware reset is implemented, leave completion state intact.
    let status = NtStatus::NOT_SUPPORTED.raw();
    klog::record(b"TdrRst", 0, 0, 0, u64::from(status as u32));
    status
}

unsafe extern "system" fn dxgk_ddi_restart_from_timeout(
    miniport_device_context: Pvoid,
) -> NtStatusRaw {
    if miniport_device_context.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let ctx = unsafe { &mut *miniport_device_context.cast::<WddmAdapterContext>() };
    let _guard = unsafe { ctx.state_lock.lock_raise_to_dpc() };
    NtStatus::from_nv_status(ctx.wddm_state.restart_from_timeout()).raw()
}

unsafe extern "system" fn dxgk_ddi_acquire_swizzling_range(
    _adapter: Pvoid,
    _args: Pvoid,
) -> NtStatusRaw {
    NtStatus::NOT_SUPPORTED.raw()
}

unsafe extern "system" fn dxgk_ddi_release_swizzling_range(
    _adapter: Pvoid,
    _args: Pvoid,
) -> NtStatusRaw {
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_patch(_adapter: Pvoid, _args: Pvoid) -> NtStatusRaw {
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_set_palette(_adapter: Pvoid, _args: Pvoid) -> NtStatusRaw {
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_set_pointer_position(
    _adapter: Pvoid,
    _args: Pvoid,
) -> NtStatusRaw {
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_set_pointer_shape(_adapter: Pvoid, _args: Pvoid) -> NtStatusRaw {
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_collect_dbg_info(_adapter: Pvoid, _args: Pvoid) -> NtStatusRaw {
    NtStatus::SUCCESS.raw()
}

/// WDK `DXGKARG_QUERYCURRENTFENCE`: latest completed fence for a node/engine.
#[repr(C)]
struct DxgkArgQueryCurrentFence {
    current_fence: u32,
    node_ordinal: u32,
    engine_ordinal: u32,
}

const _: () = assert!(size_of::<DxgkArgQueryCurrentFence>() == 12);

unsafe extern "system" fn dxgk_ddi_query_current_fence(adapter: Pvoid, args: Pvoid) -> NtStatusRaw {
    if adapter.is_null() || args.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let ctx = unsafe { &*adapter.cast::<WddmAdapterContext>() };
    let query = unsafe { &mut *args.cast::<DxgkArgQueryCurrentFence>() };
    let node = query.node_ordinal as usize;
    if node >= ctx.last_notified_node_fence.len() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let reportable = ctx.last_reportable_node_fence[node].load(Ordering::Acquire);
    let reported = ctx.last_notified_node_fence[node].load(Ordering::Acquire);
    if reportable != reported && fence_has_reached(reportable, reported) {
        let _ = unsafe {
            notify_dma_completed_sync(ctx, reportable, query.node_ordinal, query.engine_ordinal)
        };
    }
    query.current_fence = ctx.last_completed_fence[node].load(Ordering::Acquire);
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_recommend_vid_pn_topology(
    _adapter: Pvoid,
    _args: Pvoid,
) -> NtStatusRaw {
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_close_allocation(_device: Pvoid, _args: Pvoid) -> NtStatusRaw {
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_query_vid_pn_hw_capability(
    _adapter: Pvoid,
    _args: Pvoid,
) -> NtStatusRaw {
    klog::record(b"VidPnHW", 0, 0, 0, 0);
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_stop_device_and_release_post_display_ownership(
    miniport_device_context: Pvoid,
    _target_id: u32,
    display_info: Pvoid,
) -> NtStatusRaw {
    if !display_info.is_null() {
        let out = unsafe { core::slice::from_raw_parts_mut(display_info.cast::<u8>(), 0x28) };
        for b in out.iter_mut() {
            *b = core::hint::black_box(0);
        }
    }
    unsafe { dxgk_ddi_stop_device(miniport_device_context) }
}

unsafe extern "system" fn dxgk_ddi_system_display_enable(
    _miniport_device_context: Pvoid,
    _target_id: u32,
    _flags: Pvoid,
    _width: *mut u32,
    _height: *mut u32,
    _color_format: *mut u32,
) -> NtStatusRaw {
    NtStatus::NOT_SUPPORTED.raw()
}

unsafe extern "system" fn dxgk_ddi_system_display_write(
    _miniport_device_context: Pvoid,
    _source: Pvoid,
    _source_width: u32,
    _source_height: u32,
    _source_stride: u32,
    _pos_x: u32,
    _pos_y: u32,
) {
}

unsafe extern "system" fn dxgk_ddi_cancel_command(_adapter: Pvoid, _args: Pvoid) -> NtStatusRaw {
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_notify_surprise_removal(
    miniport_device_context: Pvoid,
    _removal_type: u32,
) -> NtStatusRaw {
    if !miniport_device_context.is_null() {
        clear_active_adapter_ctx(miniport_device_context.cast::<WddmAdapterContext>());
    }
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_get_node_metadata(
    _adapter: Pvoid,
    node_ordinal_and_adapter_index: u32,
    node_metadata: Pvoid,
) -> NtStatusRaw {
    if node_metadata.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    // Exact x64 WDK `sizeof(DXGK_NODEMETADATA) == 0x4a`.
    let out = unsafe { core::slice::from_raw_parts_mut(node_metadata.cast::<u8>(), 0x4a) };
    let node_ordinal = node_ordinal_and_adapter_index & 0xffff;
    let st = match fill_node_metadata(node_ordinal, out) {
        Ok(()) => NtStatus::SUCCESS.raw(),
        Err(nv_err) => NtStatus::from_nv_status(nv_err).raw(),
    };
    klog::record(
        b"NodeMeta",
        u64::from(node_ordinal_and_adapter_index),
        u64::from(st as u32),
        0,
        0,
    );
    st
}

unsafe extern "system" fn dxgk_ddi_create_hw_context(_device: Pvoid, _args: Pvoid) -> NtStatusRaw {
    NtStatus::NOT_SUPPORTED.raw()
}

unsafe extern "system" fn dxgk_ddi_destroy_hw_context(_h_hw_context: Pvoid) -> NtStatusRaw {
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_reset_hw_engine(_adapter: Pvoid, _args: Pvoid) -> NtStatusRaw {
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_set_timings_from_vid_pn(
    _adapter: Pvoid,
    _args: Pvoid,
) -> NtStatusRaw {
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_set_target_gamma(_adapter: Pvoid, _args: Pvoid) -> NtStatusRaw {
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_set_target_content_type(
    _adapter: Pvoid,
    _args: Pvoid,
) -> NtStatusRaw {
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_set_target_analog_copy_protection(
    _adapter: Pvoid,
    _args: Pvoid,
) -> NtStatusRaw {
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_set_target_adjusted_colorimetry(
    _adapter: Pvoid,
    _target_id: u32,
    _adjusted_colorimetry: Pvoid,
) -> NtStatusRaw {
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_display_detect_control(
    _adapter: Pvoid,
    _args: Pvoid,
) -> NtStatusRaw {
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_query_connection_change(
    _adapter: Pvoid,
    args: Pvoid,
) -> NtStatusRaw {
    if !args.is_null() {
        let out = unsafe { core::slice::from_raw_parts_mut(args.cast::<u8>(), 24) };
        out.fill(0);
    }
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_exchange_pre_start_info(
    _adapter: Pvoid,
    _args: Pvoid,
) -> NtStatusRaw {
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_calibrate_gpu_clock(
    adapter: Pvoid,
    _node_ordinal: u32,
    _engine_ordinal: u32,
    clock_calibration: Pvoid,
) -> NtStatusRaw {
    if adapter.is_null() || clock_calibration.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    use nv_win_core::gpu::MmioAccess;
    let ctx = unsafe { &*adapter.cast::<WddmAdapterContext>() };
    // Read real 64-bit GPU PTIMER nanosecond counter (NV_PTIMER_TIME_1 0x9410 / TIME_0 0x9400).
    let hi = u64::from(ctx.bar0_map.read32(0x9410));
    let lo = u64::from(ctx.bar0_map.read32(0x9400));
    let gpu_ns = (hi << 32) | lo;
    let out = unsafe { core::slice::from_raw_parts_mut(clock_calibration.cast::<u8>(), 24) };
    // DXGKARG_CALIBRATEGPUCLOCK: +0x00 GpuClockCounter, +0x08 CpuClockCounter, +0x10 Flags
    out[0..8].copy_from_slice(&gpu_ns.to_le_bytes());
    out[8..16].copy_from_slice(&gpu_ns.to_le_bytes());
    out[16..24].copy_from_slice(&0u64.to_le_bytes());
    NtStatus::SUCCESS.raw()
}

unsafe extern "system" fn dxgk_ddi_set_stable_power_state(_adapter: Pvoid, _args: Pvoid) {}
