//! `\Device\NvAdminDevice` / `\DosDevices\NvAdminDevice` control device and
//! `DriverObject->MajorFunction` hook-and-chain IRP dispatcher.
//!
//! REA `[A]`: `621.47` `nvlddmkm.sys` (`0x1461f05bd..0x1461f0a15`, `0x141996c70`, `0x141997ed0`):
//! - Creates `\Device\NvAdminDevice` (`DeviceType = 0x90DE`) and `\DosDevices\NvAdminDevice`.
//! - Saves `dxgkrnl`'s 28 `MajorFunction` pointers after `DxgkInitialize` and installs a
//!   multiplexer that inspects `DeviceObject->DeviceType` (`+0x48`):
//!   - `0x90DE` -> handles `IRP_MJ_CREATE`, `IRP_MJ_CLOSE`, and `IRP_MJ_DEVICE_CONTROL(0x08DE0008)`.
//!   - All other devices -> chains directly to `dxgkrnl`'s saved `MajorFunction[mj]`.

use crate::dxgk::WddmAdapterContext;
use crate::klog::{self, IOCTL_NV_ADMIN_CLEAR_KLOG, IOCTL_NV_ADMIN_READ_KLOG};
use crate::nt::{
    copy_from_user, copy_to_user, DeviceObject, DriverDispatchFn, DriverObject, ExAllocatePool2,
    ExFreePoolWithTag, IoCreateDevice, IoCreateSymbolicLink, IoDeleteDevice, IoDeleteSymbolicLink,
    IofCompleteRequest, Irp, KeDelayExecutionThread, KeQueryUnbiasedInterruptTime, NtStatusRaw,
    RtlInitUnicodeString, UnicodeString, DO_DEVICE_INITIALIZING, IO_NO_INCREMENT, IRP_MJ_CLOSE,
    IRP_MJ_COUNT, IRP_MJ_CREATE, IRP_MJ_DEVICE_CONTROL, NVWIN_POOL_TAG, POOL_FLAG_NON_PAGED,
};
use crate::sync::SpinLock;
use core::mem::size_of;
use core::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};
use nv_win_abi::wddm::{
    esc_id, NvAdminIoctlHeader, NvlEscapeHeader, IOCTL_NV_ADMIN_ENUM_ADAPTERS,
    IOCTL_NV_ADMIN_ESCAPE, NVL_ESC_HEADER_BYTES, NVL_ESC_STATUS_SUCCESS,
};
use nv_win_abi::{NtStatus, NvStatus, RmControl, Wire};
use nv_win_core::rmapi::{rm_class, RmServer};

/// Verified `DeviceType` passed to `IoCreateDeviceSecure` in `nvlddmkm.sys` (`0x141996a55`).
pub const NV_ADMIN_DEVICE_TYPE: u32 = 0x90DE;
pub const FILE_DEVICE_SECURE_OPEN: u32 = 0x0000_0100;

static ADMIN_DEVICE_OBJ: AtomicPtr<DeviceObject> = AtomicPtr::new(core::ptr::null_mut());
static ADMIN_RM_SERVER: AtomicPtr<RmServer> = AtomicPtr::new(core::ptr::null_mut());
static ADMIN_DRIVER_OBJ: AtomicPtr<DriverObject> = AtomicPtr::new(core::ptr::null_mut());
static ADMIN_USE_FALLBACK_NAME: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);
static ACTIVE_ADAPTER_CTX: AtomicPtr<WddmAdapterContext> = AtomicPtr::new(core::ptr::null_mut());
static ADMIN_LOCK: SpinLock = SpinLock::uninit();
static ACTIVE_ADAPTER_LOCK: SpinLock = SpinLock::uninit();
static SAVED_DXGK_MAJOR: [AtomicUsize; IRP_MJ_COUNT] =
    [const { AtomicUsize::new(0) }; IRP_MJ_COUNT];

/// Publishes the active started `WddmAdapterContext` so `\\.\NvAdminDevice` reports live silicon identity.
pub fn set_active_adapter_ctx(ctx: *mut WddmAdapterContext) {
    let _guard = unsafe { ACTIVE_ADAPTER_LOCK.lock_raise_to_dpc() };
    ACTIVE_ADAPTER_CTX.store(ctx, Ordering::Release);
}

/// Clears the active `WddmAdapterContext` if it matches `ctx` (called during `StopDevice`/`RemoveDevice`).
pub fn clear_active_adapter_ctx(ctx: *mut WddmAdapterContext) {
    let _guard = unsafe { ACTIVE_ADAPTER_LOCK.lock_raise_to_dpc() };
    let _ = ACTIVE_ADAPTER_CTX.compare_exchange(
        ctx,
        core::ptr::null_mut(),
        Ordering::AcqRel,
        Ordering::Acquire,
    );
}

/// A lease is taken under the same lock as pointer unpublish. StopDevice
/// waits for all leases before freeing the adapter or its GSP session.
struct ActiveAdapterLease {
    ctx: *mut WddmAdapterContext,
}

impl ActiveAdapterLease {
    fn acquire() -> Option<Self> {
        let _guard = unsafe { ACTIVE_ADAPTER_LOCK.lock_raise_to_dpc() };
        let ctx = ACTIVE_ADAPTER_CTX.load(Ordering::Acquire);
        if ctx.is_null() {
            return None;
        }
        unsafe { (*ctx).admin_users.fetch_add(1, Ordering::AcqRel) };
        Some(Self { ctx })
    }

    fn as_ptr(&self) -> *mut WddmAdapterContext {
        self.ctx
    }
}

impl Drop for ActiveAdapterLease {
    fn drop(&mut self) {
        unsafe { (*self.ctx).admin_users.fetch_sub(1, Ordering::AcqRel) };
    }
}

/// Prevent new admin leases and wait a bounded time for existing NvAdminDevice
/// IRPs to finish before PnP tears down GSP, BAR mappings, or the adapter.
pub fn begin_admin_stop(ctx: *mut WddmAdapterContext) -> bool {
    if ctx.is_null() {
        return true;
    }
    clear_active_adapter_ctx(ctx);
    let deadline = unsafe { KeQueryUnbiasedInterruptTime() / 10 }.saturating_add(10_000_000);
    while unsafe { (*ctx).admin_users.load(Ordering::Acquire) } != 0 {
        if unsafe { KeQueryUnbiasedInterruptTime() / 10 } >= deadline {
            klog::record(
                b"AdminDrain",
                u64::from(unsafe { (*ctx).admin_users.load(Ordering::Acquire) }),
                0,
                0,
                0,
            );
            return false;
        }
        let interval: i64 = -10_000;
        unsafe { KeDelayExecutionThread(0, 0, &interval) };
    }
    true
}

fn admin_product_name(ctx_ptr: *mut WddmAdapterContext) -> &'static [u8] {
    let device_id = if ctx_ptr.is_null() {
        0
    } else {
        unsafe { (*ctx_ptr).adapter.pci_device_id }
    };
    nv_win_core::hardware::admit_pci_device(0x10de, device_id)
        .map_or(b"NVIDIA GPU".as_slice(), |product| product.name.as_bytes())
}

// UTF-16LE "\Device\NvAdminDevice"
const DEV_NAME_UTF16: [u16; 22] = [
    b'\\' as u16,
    b'D' as u16,
    b'e' as u16,
    b'v' as u16,
    b'i' as u16,
    b'c' as u16,
    b'e' as u16,
    b'\\' as u16,
    b'N' as u16,
    b'v' as u16,
    b'A' as u16,
    b'd' as u16,
    b'm' as u16,
    b'i' as u16,
    b'n' as u16,
    b'D' as u16,
    b'e' as u16,
    b'v' as u16,
    b'i' as u16,
    b'c' as u16,
    b'e' as u16,
    0,
];

// UTF-16LE "\DosDevices\NvAdminDevice"
const LINK_NAME_UTF16: [u16; 26] = [
    b'\\' as u16,
    b'D' as u16,
    b'o' as u16,
    b's' as u16,
    b'D' as u16,
    b'e' as u16,
    b'v' as u16,
    b'i' as u16,
    b'c' as u16,
    b'e' as u16,
    b's' as u16,
    b'\\' as u16,
    b'N' as u16,
    b'v' as u16,
    b'A' as u16,
    b'd' as u16,
    b'm' as u16,
    b'i' as u16,
    b'n' as u16,
    b'D' as u16,
    b'e' as u16,
    b'v' as u16,
    b'i' as u16,
    b'c' as u16,
    b'e' as u16,
    0,
];

// Fallback UTF-16LE "\Device\NvAdminDeviceDiag" when another loaded driver holds "\Device\NvAdminDevice"
const FALLBACK_DEV_NAME_UTF16: [u16; 26] = [
    b'\\' as u16,
    b'D' as u16,
    b'e' as u16,
    b'v' as u16,
    b'i' as u16,
    b'c' as u16,
    b'e' as u16,
    b'\\' as u16,
    b'N' as u16,
    b'v' as u16,
    b'A' as u16,
    b'd' as u16,
    b'm' as u16,
    b'i' as u16,
    b'n' as u16,
    b'D' as u16,
    b'e' as u16,
    b'v' as u16,
    b'i' as u16,
    b'c' as u16,
    b'e' as u16,
    b'D' as u16,
    b'i' as u16,
    b'a' as u16,
    b'g' as u16,
    0,
];

// Fallback UTF-16LE "\DosDevices\NvAdminDeviceDiag"
const FALLBACK_LINK_NAME_UTF16: [u16; 30] = [
    b'\\' as u16,
    b'D' as u16,
    b'o' as u16,
    b's' as u16,
    b'D' as u16,
    b'e' as u16,
    b'v' as u16,
    b'i' as u16,
    b'c' as u16,
    b'e' as u16,
    b's' as u16,
    b'\\' as u16,
    b'N' as u16,
    b'v' as u16,
    b'A' as u16,
    b'd' as u16,
    b'm' as u16,
    b'i' as u16,
    b'n' as u16,
    b'D' as u16,
    b'e' as u16,
    b'v' as u16,
    b'i' as u16,
    b'c' as u16,
    b'e' as u16,
    b'D' as u16,
    b'i' as u16,
    b'a' as u16,
    b'g' as u16,
    0,
];

unsafe fn complete_irp(irp: *mut Irp, status: NtStatus, info: usize) -> NtStatusRaw {
    unsafe {
        (*irp).io_status.status = status.raw();
        (*irp).io_status.information = info;
        IofCompleteRequest(irp, IO_NO_INCREMENT);
    }
    status.raw()
}

/// Marshals `NVOS54_PARAMETERS` (`RM_CONTROL = 0x05000024`) over `\\.\NvAdminDevice` at
/// `PASSIVE_LEVEL`, safely copying user-mode `params` in/out via `MmCopyVirtualMemory` outside
/// any spinlock so `nvml.dll` / `nvidia-smi` controls execute without IRQL or SEH hazards.
#[inline(never)]
unsafe fn handle_admin_rm_control_nvos54(
    ctx_ptr: *mut WddmAdapterContext,
    buf: &mut [u8],
) -> Result<usize, NvStatus> {
    let prefix = NvAdminIoctlHeader::decode(&buf[..NvAdminIoctlHeader::SIZE])
        .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
    let esc_len = prefix.escape_size as usize;
    let total = NvAdminIoctlHeader::SIZE
        .checked_add(esc_len)
        .ok_or(NvStatus::INVALID_ARGUMENT)?;
    if esc_len < NVL_ESC_HEADER_BYTES + RmControl::SIZE || total > buf.len() {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    let hdr = NvlEscapeHeader::decode(
        &buf[NvAdminIoctlHeader::SIZE..NvAdminIoctlHeader::SIZE + NVL_ESC_HEADER_BYTES],
    )
    .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
    if !hdr.is_valid_signature() {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    let payload_off = NvAdminIoctlHeader::SIZE + NVL_ESC_HEADER_BYTES;
    let mut req = RmControl::decode(&buf[payload_off..payload_off + RmControl::SIZE])
        .map_err(|_| NvStatus::INVALID_ARGUMENT)?;

    let psize = req.params_size as usize;
    if psize > 130_000 {
        klog::record(
            b"AdmBig",
            u64::from(req.cmd),
            psize as u64,
            u64::from(req.h_object),
            0,
        );
        req.status = NvStatus::INVALID_ARGUMENT.0;
        let _ = req.encode(&mut buf[payload_off..payload_off + RmControl::SIZE]);
        buf[NvAdminIoctlHeader::SIZE + 0x2c..NvAdminIoctlHeader::SIZE + 0x30]
            .copy_from_slice(&NVL_ESC_STATUS_SUCCESS.to_le_bytes());
        return Ok(total);
    }

    let bounce_raw = if psize > 0 && req.params != 0 {
        let p = unsafe { ExAllocatePool2(POOL_FLAG_NON_PAGED, psize, NVWIN_POOL_TAG) };
        if p.is_null() {
            req.status = NvStatus::INSUFFICIENT_RESOURCES.0;
            let _ = req.encode(&mut buf[payload_off..payload_off + RmControl::SIZE]);
            buf[NvAdminIoctlHeader::SIZE + 0x2c..NvAdminIoctlHeader::SIZE + 0x30]
                .copy_from_slice(&NVL_ESC_STATUS_SUCCESS.to_le_bytes());
            return Ok(total);
        }
        let slice = unsafe { core::slice::from_raw_parts_mut(p.cast::<u8>(), psize) };
        if !unsafe { copy_from_user(req.params, slice) } {
            unsafe { ExFreePoolWithTag(p, NVWIN_POOL_TAG) };
            req.status = NvStatus::INVALID_ARGUMENT.0;
            let _ = req.encode(&mut buf[payload_off..payload_off + RmControl::SIZE]);
            buf[NvAdminIoctlHeader::SIZE + 0x2c..NvAdminIoctlHeader::SIZE + 0x30]
                .copy_from_slice(&NVL_ESC_STATUS_SUCCESS.to_le_bytes());
            return Ok(total);
        }
        p
    } else {
        core::ptr::null_mut()
    };

    // Marshal pointer-bearing `NV2080_CTRL_CMD_BUS_GET_INFO` (`0x2080_1802`, 16B:
    // `+0x00 busInfoListSize`, `+0x08 NvP64 busInfoList`) into fixed 404-byte (`0x194` B)
    // `NV2080_CTRL_BUS_GET_INFO_V2_PARAMS` (`0x2080_1823`, max 50 entries) at PASSIVE_LEVEL.
    let mut bus_info_user_ptr: u64 = 0;
    let mut bus_info_count: usize = 0;
    let mut bus_v2_raw: *mut core::ffi::c_void = core::ptr::null_mut();
    let mut bus_v2_len: usize = 0;
    if req.cmd == 0x2080_1802 && !bounce_raw.is_null() && psize >= 16 {
        let bslice = unsafe { core::slice::from_raw_parts(bounce_raw.cast::<u8>(), psize) };
        let cnt = u32::from_le_bytes(bslice[0x00..0x04].try_into().unwrap()) as usize;
        let ptr = u64::from_le_bytes(bslice[0x08..0x10].try_into().unwrap());
        if cnt > 0 && cnt <= 52 && ptr != 0 {
            // Verified in `621.01` `nvlddmkm.sys` (`0x14015eaf7`): `NV2080_CTRL_BUS_GET_INFO_V2_PARAMS`
            // is 0x1a4 = 420 bytes (4B listSize + 52 * 8B entries).
            const BUS_GET_INFO_V2_SIZE: usize = 4 + 52 * 8; // 420 bytes (0x1a4)
            let vp = unsafe {
                ExAllocatePool2(POOL_FLAG_NON_PAGED, BUS_GET_INFO_V2_SIZE, NVWIN_POOL_TAG)
            };
            if !vp.is_null() {
                let vslice = unsafe {
                    core::slice::from_raw_parts_mut(vp.cast::<u8>(), BUS_GET_INFO_V2_SIZE)
                };
                vslice.fill(0);
                vslice[0..4].copy_from_slice(&(cnt as u32).to_le_bytes());
                if unsafe { copy_from_user(ptr, &mut vslice[4..4 + cnt * 8]) } {
                    bus_info_user_ptr = ptr;
                    bus_info_count = cnt;
                    bus_v2_raw = vp;
                    bus_v2_len = BUS_GET_INFO_V2_SIZE;
                } else {
                    unsafe { ExFreePoolWithTag(vp, NVWIN_POOL_TAG) };
                }
            }
        }
    }

    let mut dummy = [0u8; 0];
    let params_slice: &mut [u8] = if !bounce_raw.is_null() {
        unsafe { core::slice::from_raw_parts_mut(bounce_raw.cast::<u8>(), psize) }
    } else {
        &mut dummy
    };

    let rm_st = if !ctx_ptr.is_null() {
        let ctx = unsafe { &mut *ctx_ptr };
        let identity = ctx.adapter.identity;
        let _gsp_guard = crate::dxgk::GspLockGuard::acquire(&ctx.gsp_lock);
        if !bus_v2_raw.is_null() && !ctx.gsp_session.is_null() {
            let vslice =
                unsafe { core::slice::from_raw_parts_mut(bus_v2_raw.cast::<u8>(), bus_v2_len) };
            let gsp = unsafe { &mut *ctx.gsp_session };
            match gsp.forward_rm_control_live(&mut ctx.bar0_map, 0x2080_1823, vslice) {
                Ok(s) => s,
                Err(_) => NvStatus::NOT_SUPPORTED,
            }
        } else {
            // When live Blackwell GSP-RM is online, prefer live silicon GSP-RM for all flat
            // `NV0080`/`NV2080` telemetry & hardware controls while preserving CPU-local controls
            // (`0x2080_0406` timer correlation, `0x2080_0142` GPU ID, `0x2080_014a` RUSD probe)
            // and explicit `nvdriver` unlock controls (`0x0080_0289` virtualization mode).
            let keep_local_first = matches!(req.cmd, 0x2080_0406 | 0x0080_0289 | 0x2080_0142);
            let can_gsp = !keep_local_first
                && !ctx.gsp_session.is_null()
                && matches!(req.cmd >> 16, 0x0080 | 0x2080)
                && nv_win_core::gpu::gsp_pointer_controls::forwards_flat(
                    nv_win_core::gpu::gsp_rpc::GspAbiVersion::R620,
                    req.cmd,
                );
            if can_gsp {
                let gsp = unsafe { &mut *ctx.gsp_session };
                if gsp.ready {
                    match gsp.forward_rm_control_live(&mut ctx.bar0_map, req.cmd, params_slice) {
                        Ok(gsp_st) => gsp_st,
                        Err(_) => ctx.rm_server.dispatch_control_params(
                            identity,
                            req.h_client,
                            req.h_object,
                            req.cmd,
                            params_slice,
                        ),
                    }
                } else {
                    ctx.rm_server.dispatch_control_params(
                        identity,
                        req.h_client,
                        req.h_object,
                        req.cmd,
                        params_slice,
                    )
                }
            } else {
                ctx.rm_server.dispatch_control_params(
                    identity,
                    req.h_client,
                    req.h_object,
                    req.cmd,
                    params_slice,
                )
            }
        }
    } else {
        let _guard = unsafe { ADMIN_LOCK.lock_raise_to_dpc() };
        let srv_ptr = ADMIN_RM_SERVER.load(Ordering::Acquire);
        if srv_ptr.is_null() {
            NvStatus::INVALID_CLIENT
        } else {
            let srv = unsafe { &mut *srv_ptr };
            srv.dispatch_control_params(None, req.h_client, req.h_object, req.cmd, params_slice)
        }
    };

    if !bus_v2_raw.is_null() {
        if rm_st == NvStatus::OK && bus_info_user_ptr != 0 && bus_info_count > 0 {
            let vslice =
                unsafe { core::slice::from_raw_parts(bus_v2_raw.cast::<u8>(), bus_v2_len) };
            let copy_bytes = bus_info_count * 8;
            let _ = unsafe { copy_to_user(bus_info_user_ptr, &vslice[4..4 + copy_bytes]) };
        }
        unsafe { ExFreePoolWithTag(bus_v2_raw, NVWIN_POOL_TAG) };
    }

    if !bounce_raw.is_null() {
        if rm_st == NvStatus::OK {
            let slice = unsafe { core::slice::from_raw_parts(bounce_raw.cast::<u8>(), psize) };
            // Populate nested user-mode output string buffers for pointer-bearing NV0000 controls
            // at PASSIVE_LEVEL (safely via `MmCopyVirtualMemory`).
            if req.cmd == 0x0000_0101 && psize >= 0x20 {
                let p_drv = u64::from_le_bytes(slice[0x08..0x10].try_into().unwrap());
                let p_ver = u64::from_le_bytes(slice[0x10..0x18].try_into().unwrap());
                let p_tit = u64::from_le_bytes(slice[0x18..0x20].try_into().unwrap());
                if p_drv != 0 {
                    let _ = unsafe { copy_to_user(p_drv, b"621.01\0") };
                }
                if p_ver != 0 {
                    let _ = unsafe { copy_to_user(p_ver, b"r620_97-3\0") };
                }
                if p_tit != 0 {
                    let _ = unsafe { copy_to_user(p_tit, b"nvdriver-windows\0") };
                }
            } else if req.cmd == 0x0000_0202 && psize >= 0x28 {
                let p_name = u64::from_le_bytes(slice[0x10..0x18].try_into().unwrap());
                if p_name != 0 {
                    let name = admin_product_name(ctx_ptr);
                    let len = name.len().min(63);
                    let mut nul_name = [0u8; 64];
                    nul_name[..len].copy_from_slice(&name[..len]);
                    let _ = unsafe { copy_to_user(p_name, &nul_name[..len + 1]) };
                }
            }
            let _ = unsafe { copy_to_user(req.params, slice) };
        }
        unsafe { ExFreePoolWithTag(bounce_raw, NVWIN_POOL_TAG) };
    }

    req.status = rm_st.0;
    let _ = req.encode(&mut buf[payload_off..payload_off + RmControl::SIZE]);
    buf[NvAdminIoctlHeader::SIZE + 0x2c..NvAdminIoctlHeader::SIZE + 0x30]
        .copy_from_slice(&NVL_ESC_STATUS_SUCCESS.to_le_bytes());
    Ok(total)
}

unsafe fn handle_admin_device_control(irp: *mut Irp) -> NtStatusRaw {
    let stack = unsafe { (*irp).current_stack_location };
    if stack.is_null() {
        return unsafe { complete_irp(irp, NtStatus::INVALID_PARAMETER, 0) };
    }
    let ioctl = unsafe { (*stack).io_control_code };
    let in_len = unsafe { (*stack).input_buffer_length } as usize;
    let out_len = unsafe { (*stack).output_buffer_length } as usize;
    // Enforce METHOD_BUFFERED (low 2 bits == 0) matching nvlddmkm.sys 0x141997f28.
    let supported_ioctl = ioctl == IOCTL_NV_ADMIN_ESCAPE
        || ioctl == IOCTL_NV_ADMIN_ENUM_ADAPTERS
        || ioctl == IOCTL_NV_ADMIN_READ_KLOG
        || ioctl == IOCTL_NV_ADMIN_CLEAR_KLOG;
    if (ioctl & 0x3) != 0 || !supported_ioctl {
        klog::record(b"AdmUn", u64::from(ioctl), in_len as u64, out_len as u64, 0);
        return unsafe { complete_irp(irp, NtStatus::INVALID_DEVICE_REQUEST, 0) };
    }

    let sys_buf = unsafe { (*irp).system_buffer };
    if ioctl == IOCTL_NV_ADMIN_CLEAR_KLOG {
        klog::clear();
        return unsafe { complete_irp(irp, NtStatus::SUCCESS, 0) };
    }
    if ioctl == IOCTL_NV_ADMIN_READ_KLOG {
        if sys_buf.is_null() || out_len == 0 {
            return unsafe { complete_irp(irp, NtStatus::INVALID_PARAMETER, 0) };
        }
        let out = unsafe { core::slice::from_raw_parts_mut(sys_buf.cast::<u8>(), out_len) };
        let written = klog::read_into(out);
        return unsafe { complete_irp(irp, NtStatus::SUCCESS, written) };
    }
    let buf_len = in_len.min(out_len);
    if sys_buf.is_null() || buf_len == 0 {
        klog::record(
            b"AdmBad",
            u64::from(ioctl),
            in_len as u64,
            out_len as u64,
            0,
        );
        return unsafe { complete_irp(irp, NtStatus::INVALID_PARAMETER, 0) };
    }

    let buf = unsafe { core::slice::from_raw_parts_mut(sys_buf.cast::<u8>(), buf_len) };
    let active_lease = ActiveAdapterLease::acquire();
    let ctx_ptr = active_lease
        .as_ref()
        .map_or(core::ptr::null_mut(), |lease| lease.as_ptr());
    let (esc_id, esc_sub) = if ioctl == IOCTL_NV_ADMIN_ESCAPE && buf.len() >= 0x3c {
        // NvAdminIoctlHeader is 12 bytes (0x00..0x0c); NvlEscapeHeader starts at +0x0c:
        // +0x0c: sig, +0x10: ver, +0x14: size, +0x18: client_sig, +0x1c: escape_id, +0x3c: payload
        let eid = u32::from_le_bytes(buf[0x1c..0x20].try_into().unwrap());
        let sub = match eid {
            0x0500_002b | 0x0500_0024 if buf.len() >= 0x48 => {
                u32::from_le_bytes(buf[0x44..0x48].try_into().unwrap())
            }
            0x0500_0003 | 0x0500_0021 | 0x0500_002a if buf.len() >= 0x4c => {
                u32::from_le_bytes(buf[0x48..0x4c].try_into().unwrap())
            }
            _ => u32::from_le_bytes(buf[0x0c..0x10].try_into().unwrap()),
        };
        (eid, sub)
    } else {
        (0, 0)
    };
    let res = if ioctl == IOCTL_NV_ADMIN_ESCAPE && esc_id == esc_id::RM_CONTROL {
        unsafe { handle_admin_rm_control_nvos54(ctx_ptr, buf) }
    } else if !ctx_ptr.is_null() {
        let ctx = unsafe { &mut *ctx_ptr };
        let identity = ctx.adapter.identity;
        let _gsp_guard = crate::dxgk::GspLockGuard::acquire(&ctx.gsp_lock);
        if ioctl == IOCTL_NV_ADMIN_ENUM_ADAPTERS {
            ctx.rm_server.dispatch_admin_enum_adapters(buf)
        } else {
            ctx.rm_server.dispatch_admin_ioctl(identity, buf)
        }
    } else {
        let _guard = unsafe { ADMIN_LOCK.lock_raise_to_dpc() };
        let srv_ptr = ADMIN_RM_SERVER.load(Ordering::Acquire);
        if srv_ptr.is_null() {
            drop(_guard);
            return unsafe { complete_irp(irp, NtStatus::NO_SUCH_DEVICE, 0) };
        }
        let srv = unsafe { &mut *srv_ptr };
        if ioctl == IOCTL_NV_ADMIN_ENUM_ADAPTERS {
            srv.dispatch_admin_enum_adapters(buf)
        } else {
            srv.dispatch_admin_ioctl(None, buf)
        }
    };

    // For pointer-based root client allocation (`0x05000003` / `0x05000021`), write the allocated
    // `h_client` into `*pAllocParms` back at PASSIVE_LEVEL so `nvml.dll` / `nvcuda64.dll` receive it.
    if res.is_ok()
        && ioctl == IOCTL_NV_ADMIN_ESCAPE
        && (esc_id == esc_id::RM_ALLOC_NVOS21 || esc_id == esc_id::RM_ALLOC_WITH_RIGHTS)
        && buf.len() >= 0x5c
    {
        let class_id = u32::from_le_bytes(buf[0x48..0x4c].try_into().unwrap());
        let h_new = u32::from_le_bytes(buf[0x44..0x48].try_into().unwrap());
        let p_alloc = u64::from_le_bytes(buf[0x4c..0x54].try_into().unwrap());
        if matches!(
            class_id,
            rm_class::NV01_ROOT | rm_class::NV01_ROOT_NON_PRIV | rm_class::NV01_ROOT_CLIENT
        ) && h_new != 0
            && p_alloc != 0
        {
            let _ = unsafe { copy_to_user(p_alloc, &h_new.to_le_bytes()) };
        }
    }

    drop(active_lease);

    if let Err(nv_err) = res {
        klog::record(
            b"AdmErr",
            u64::from(ioctl),
            u64::from(esc_id),
            u64::from(esc_sub),
            u64::from(nv_err.0),
        );
    }

    match res {
        Ok(written) => unsafe { complete_irp(irp, NtStatus::SUCCESS, written) },
        Err(nv_err) => unsafe { complete_irp(irp, NtStatus::from_nv_status(nv_err), 0) },
    }
}

/// Multiplexer matching `nvlddmkm.sys` `0x141996c70`: intercepts `0x90DE` (`NvAdminDevice`)
/// IRPs and forwards all WDDM device IRPs directly to `dxgkrnl`'s saved `MajorFunction[mj]`.
unsafe extern "system" fn nvwin_major_dispatch(
    device_object: *mut DeviceObject,
    irp: *mut Irp,
) -> NtStatusRaw {
    if device_object.is_null() || irp.is_null() {
        return NtStatus::INVALID_PARAMETER.raw();
    }
    let stack = unsafe { (*irp).current_stack_location };
    if stack.is_null() {
        return unsafe { complete_irp(irp, NtStatus::INVALID_PARAMETER, 0) };
    }
    let mj = unsafe { (*stack).major_function } as usize;
    let dev_type = unsafe { (*device_object).device_type };

    if dev_type == NV_ADMIN_DEVICE_TYPE {
        return match mj as u8 {
            IRP_MJ_CREATE | IRP_MJ_CLOSE => unsafe { complete_irp(irp, NtStatus::SUCCESS, 0) },
            IRP_MJ_DEVICE_CONTROL => unsafe { handle_admin_device_control(irp) },
            _ => unsafe { complete_irp(irp, NtStatus::INVALID_DEVICE_REQUEST, 0) },
        };
    }

    if mj < IRP_MJ_COUNT {
        let saved = SAVED_DXGK_MAJOR[mj].load(Ordering::Acquire);
        if saved != 0 {
            let orig: DriverDispatchFn = unsafe { core::mem::transmute(saved) };
            return unsafe { orig(device_object, irp) };
        }
    }
    unsafe { complete_irp(irp, NtStatus::INVALID_DEVICE_REQUEST, 0) }
}

/// Hooks `DriverObject->MajorFunction` after `DxgkInitialize` (matching `0x1461f05bd..0x1461f0a15`)
/// and saves `driver_object` so `\Device\NvAdminDevice` can be created in `DxgkDdiAddDevice` and
/// deleted in `DxgkDdiRemoveDevice` for clean zero-reboot driver unloads.
pub unsafe fn hook_major_functions(driver_object: *mut DriverObject) -> NtStatus {
    if driver_object.is_null() {
        return NtStatus::INVALID_PARAMETER;
    }
    unsafe { ADMIN_LOCK.init() };
    unsafe { ACTIVE_ADAPTER_LOCK.init() };
    ADMIN_DRIVER_OBJ.store(driver_object, Ordering::Release);

    // Save dxgkrnl's MajorFunction pointers and install our DeviceType multiplexer.
    let major_table = unsafe { &mut (*driver_object).major_function };
    for (i, slot) in major_table.iter_mut().enumerate() {
        let orig = slot.map_or(0usize, |f| f as usize);
        SAVED_DXGK_MAJOR[i].store(orig, Ordering::Release);
        *slot = Some(nvwin_major_dispatch);
    }
    NtStatus::SUCCESS
}

/// Ensures `\Device\NvAdminDevice` (or fallback `\Device\NvAdminDeviceDiag` on name collision)
/// and its NonPagedPool `RmServer` exist for active adapters.
pub unsafe fn ensure_admin_device_created() -> NtStatus {
    if !ADMIN_DEVICE_OBJ.load(Ordering::Acquire).is_null() {
        return NtStatus::SUCCESS;
    }
    let driver_object = ADMIN_DRIVER_OBJ.load(Ordering::Acquire);
    if driver_object.is_null() {
        return NtStatus::INVALID_PARAMETER;
    }

    let srv_raw =
        unsafe { ExAllocatePool2(POOL_FLAG_NON_PAGED, size_of::<RmServer>(), NVWIN_POOL_TAG) };
    if srv_raw.is_null() {
        return NtStatus::INSUFFICIENT_RESOURCES;
    }
    let srv_ptr = srv_raw.cast::<RmServer>();
    unsafe {
        core::ptr::write_bytes(srv_ptr, 0, 1);
        (*srv_ptr).init_zeroed();
    }

    let mut dev_name = UnicodeString::empty();
    let mut link_name = UnicodeString::empty();
    unsafe {
        RtlInitUnicodeString(&mut dev_name, DEV_NAME_UTF16.as_ptr());
        RtlInitUnicodeString(&mut link_name, LINK_NAME_UTF16.as_ptr());
    }

    let mut dev_obj: *mut DeviceObject = core::ptr::null_mut();
    let mut use_fallback = false;
    let mut st = unsafe {
        IoCreateDevice(
            driver_object,
            0,
            &dev_name,
            NV_ADMIN_DEVICE_TYPE,
            FILE_DEVICE_SECURE_OPEN,
            0,
            &mut dev_obj,
        )
    };
    if st < 0 || dev_obj.is_null() {
        // Retry with diagnostic fallback name if another driver still holds \Device\NvAdminDevice.
        unsafe {
            RtlInitUnicodeString(&mut dev_name, FALLBACK_DEV_NAME_UTF16.as_ptr());
            RtlInitUnicodeString(&mut link_name, FALLBACK_LINK_NAME_UTF16.as_ptr());
        }
        dev_obj = core::ptr::null_mut();
        st = unsafe {
            IoCreateDevice(
                driver_object,
                0,
                &dev_name,
                NV_ADMIN_DEVICE_TYPE,
                FILE_DEVICE_SECURE_OPEN,
                0,
                &mut dev_obj,
            )
        };
        if st < 0 || dev_obj.is_null() {
            unsafe { ExFreePoolWithTag(srv_raw, NVWIN_POOL_TAG) };
            return NtStatus(st);
        }
        use_fallback = true;
    }

    let link_st = unsafe { IoCreateSymbolicLink(&link_name, &dev_name) };
    if link_st < 0 {
        unsafe {
            IoDeleteDevice(dev_obj);
            ExFreePoolWithTag(srv_raw, NVWIN_POOL_TAG);
        }
        return NtStatus(link_st);
    }

    ADMIN_USE_FALLBACK_NAME.store(use_fallback, Ordering::Release);
    ADMIN_RM_SERVER.store(srv_ptr, Ordering::Release);
    ADMIN_DEVICE_OBJ.store(dev_obj, Ordering::Release);
    // Devices created outside `DriverEntry` (inside `DxgkDdiAddDevice`) MUST clear
    // `DO_DEVICE_INITIALIZING` (`0x80`) or `CreateFileW(\\.\NvAdminDevice)` fails with
    // `STATUS_NO_SUCH_DEVICE` (`ERROR_NO_SUCH_DEVICE = 433`).
    unsafe {
        (*dev_obj).flags &= !DO_DEVICE_INITIALIZING;
    }
    NtStatus::SUCCESS
}

/// Tears down `\DosDevices\NvAdminDevice`, `\Device\NvAdminDevice`, and the global `RmServer`.
/// Calling this when the last adapter is removed allows Windows to unload the `.sys` cleanly without reboot.
pub unsafe fn destroy_admin_device() {
    let dev_obj = ADMIN_DEVICE_OBJ.swap(core::ptr::null_mut(), Ordering::AcqRel);
    if !dev_obj.is_null() {
        let mut link_name = UnicodeString::empty();
        let ptr = if ADMIN_USE_FALLBACK_NAME.load(Ordering::Acquire) {
            FALLBACK_LINK_NAME_UTF16.as_ptr()
        } else {
            LINK_NAME_UTF16.as_ptr()
        };
        unsafe {
            RtlInitUnicodeString(&mut link_name, ptr);
            IoDeleteSymbolicLink(&link_name);
            IoDeleteDevice(dev_obj);
        }
    }
    let srv_ptr = {
        let _guard = unsafe { ADMIN_LOCK.lock_raise_to_dpc() };
        ADMIN_RM_SERVER.swap(core::ptr::null_mut(), Ordering::AcqRel)
    };
    if !srv_ptr.is_null() {
        unsafe { ExFreePoolWithTag(srv_ptr.cast(), NVWIN_POOL_TAG) };
    }
}
