//! Clean-room NT kernel FFI declarations (`ntoskrnl.exe` and `HAL.dll`) and
//! REA-verified x64 `DRIVER_OBJECT`/`DEVICE_OBJECT`/`IRP`/`IO_STACK_LOCATION` layouts.
//!
//! Structural offsets verified against `621.47` `nvlddmkm.sys` (`0x141996c70`, `0x141997ed0`, `0x1461f05bd`).

use core::ffi::c_void;
use core::mem::offset_of;

pub type NtStatusRaw = i32;
pub type Handle = *mut c_void;
pub type Pvoid = *mut c_void;
pub type KSpinLock = usize;
pub type Kirql = u8;

pub const PASSIVE_LEVEL: Kirql = 0;
pub const APC_LEVEL: Kirql = 1;
pub const DISPATCH_LEVEL: Kirql = 2;

pub const POOL_FLAG_NON_PAGED: u64 = 0x0000_0000_0000_0040;
pub const PAGE_READWRITE: u32 = 0x04;
pub const PAGE_NOCACHE: u32 = 0x200;

/// Windows `MEMORY_CACHING_TYPE` enum values for `MmAllocateContiguousMemorySpecifyCache`.
pub const MM_NON_CACHED: u32 = 0;
pub const MM_CACHED: u32 = 1;
pub const MM_WRITE_COMBINED: u32 = 2;

pub const OBJ_CASE_INSENSITIVE: u32 = 0x0000_0040;
pub const OBJ_KERNEL_HANDLE: u32 = 0x0000_0200;
pub const GENERIC_READ: u32 = 0x8000_0000;
pub const GENERIC_WRITE: u32 = 0x4000_0000;
pub const FILE_SHARE_READ: u32 = 0x0000_0001;
pub const FILE_OPEN: u32 = 0x0000_0001;
pub const FILE_OVERWRITE_IF: u32 = 0x0000_0005;
pub const FILE_SYNCHRONOUS_IO_NONALERT: u32 = 0x0000_0020;
pub const FILE_NON_DIRECTORY_FILE: u32 = 0x0000_0040;
pub const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;
pub const FILE_STANDARD_INFORMATION_CLASS: u32 = 5;

pub const IRP_MJ_CREATE: u8 = 0x00;
pub const IRP_MJ_CLOSE: u8 = 0x02;
pub const IRP_MJ_DEVICE_CONTROL: u8 = 0x0E;
pub const IRP_MJ_PNP: u8 = 0x1B;
pub const IRP_MJ_COUNT: usize = 28;

pub const IRP_MN_QUERY_INTERFACE: u8 = 0x08;

pub const SL_INVOKE_ON_CANCEL: u8 = 0x20;
pub const SL_INVOKE_ON_SUCCESS: u8 = 0x40;
pub const SL_INVOKE_ON_ERROR: u8 = 0x80;

pub const STATUS_PENDING: NtStatusRaw = 0x0000_0103;
pub const STATUS_MORE_PROCESSING_REQUIRED: NtStatusRaw = 0xC000_0016u32 as NtStatusRaw;
pub const STATUS_NOT_SUPPORTED_RAW: NtStatusRaw = 0xC000_00BBu32 as NtStatusRaw;

/// `GUID_DEVICE_RESET_INTERFACE_STANDARD` (`{649fdf26-3bc0-4813-ad24-7e0c1eda3fa3}`, WDK `wdmguid.h`,
/// verified present in Windows 11 `pci.sys`).
pub const GUID_DEVICE_RESET_INTERFACE_STANDARD: [u8; 16] = [
    0x26, 0xdf, 0x9f, 0x64, 0xc0, 0x3b, 0x13, 0x48, 0xad, 0x24, 0x7e, 0x0c, 0x1e, 0xda, 0x3f, 0xa3,
];

pub const IO_NO_INCREMENT: i8 = 0;

/// `DbgPrintEx` component ID for IHV video drivers (`DPFLTR_IHVVIDEO_ID = 101`).
pub const DPFLTR_IHVVIDEO_ID: u32 = 101;
/// `DbgPrintEx` error level (`0`, always emitted to kernel debugger / DebugView).
pub const DPFLTR_ERROR_LEVEL: u32 = 0;

/// `nvdriver-windows` pool allocation tag (`'NVWN'`).
pub const NVWIN_POOL_TAG: u32 = u32::from_le_bytes(*b"NVWN");

/// `nvdriver-windows` bugcheck code for unrecoverable Rust panic in kernel mode.
pub const NVWIN_PANIC_BUGCHECK: u32 = 0xDEAD_4E56;

/// NT `PDRIVER_DISPATCH` signature.
pub type DriverDispatchFn = unsafe extern "system" fn(*mut DeviceObject, *mut Irp) -> NtStatusRaw;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct UnicodeString {
    pub length: u16,
    pub maximum_length: u16,
    pub buffer: *mut u16,
}

impl UnicodeString {
    pub const fn empty() -> Self {
        Self {
            length: 0,
            maximum_length: 0,
            buffer: core::ptr::null_mut(),
        }
    }
}

#[repr(C)]
pub struct ObjectAttributes {
    pub length: u32,
    pub root_directory: Handle,
    pub object_name: *mut UnicodeString,
    pub attributes: u32,
    pub security_descriptor: Pvoid,
    pub security_quality_of_service: Pvoid,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct IoStatusBlock {
    pub status: NtStatusRaw,
    pub information: usize,
}

#[repr(C)]
pub struct FileStandardInformation {
    pub allocation_size: i64,
    pub end_of_file: i64,
    pub number_of_links: u32,
    pub delete_pending: u8,
    pub directory: u8,
    pub _pad: [u8; 2],
}

#[repr(C)]
pub struct KEvent {
    pub opaque: [u64; 3],
}

impl KEvent {
    pub const fn zeroed() -> Self {
        Self { opaque: [0; 3] }
    }
}

/// Windows x64 `DRIVER_OBJECT` subset with exact `MajorFunction` table at `+0x70`
/// (verified in `nvlddmkm.sys` `0x1461f05bd..0x1461f064e`).
#[repr(C)]
pub struct DriverObject {
    pub _header_00_70: [u8; 0x70],
    pub major_function: [Option<DriverDispatchFn>; IRP_MJ_COUNT],
}

/// Windows x64 `DEVICE_OBJECT` subset with exact `Flags` (`+0x30`), `DeviceType` (`+0x48`),
/// and `StackSize` (`+0x4C`) (verified against WDK `wdm.h` lines 33171–33185 and `nvlddmkm.sys` `0x141996c96`).
pub const DO_DEVICE_INITIALIZING: u32 = 0x0000_0080;

#[repr(C)]
pub struct DeviceObject {
    pub _header_00_30: [u8; 0x30],
    pub flags: u32,
    pub _mid_34_48: [u8; 0x14],
    pub device_type: u32,
    pub stack_size: i8,
    pub _tail: [u8; 3],
}

/// NT `PIO_COMPLETION_ROUTINE` signature.
pub type IoCompletionFn =
    unsafe extern "system" fn(*mut DeviceObject, *mut Irp, Pvoid) -> NtStatusRaw;

/// Windows x64 `IO_STACK_LOCATION` (`0x48` bytes, WDK `wdm.h` line 34670) for `IRP_MJ_DEVICE_CONTROL`.
#[repr(C)]
pub struct IoStackLocation {
    pub major_function: u8,
    pub minor_function: u8,
    pub flags: u8,
    pub control: u8,
    pub _pad0: u32,
    pub output_buffer_length: u32,
    pub _pad1: u32,
    pub input_buffer_length: u32,
    pub _pad2: u32,
    pub io_control_code: u32,
    pub _pad3: u32,
    pub _param4: u64,
    pub device_object: *mut DeviceObject,
    pub file_object: *mut FileObject,
    pub completion_routine: Option<IoCompletionFn>,
    pub context: Pvoid,
}

/// Windows x64 `IO_STACK_LOCATION` (`0x48` bytes) overlay for `IRP_MJ_PNP` / `IRP_MN_QUERY_INTERFACE`.
#[repr(C)]
pub struct IoStackLocationQueryInterface {
    pub major_function: u8,
    pub minor_function: u8,
    pub flags: u8,
    pub control: u8,
    pub _pad0: u32,
    pub interface_type: *const [u8; 16],
    pub size: u16,
    pub version: u16,
    pub _pad1: u32,
    pub interface: Pvoid,
    pub interface_specific_data: Pvoid,
    pub device_object: *mut DeviceObject,
    pub file_object: *mut FileObject,
    pub completion_routine: Option<IoCompletionFn>,
    pub context: Pvoid,
}

/// WDK `DEVICE_BUS_SPECIFIC_RESET_INFO` (`wdm.h` line 40451, `24` bytes on x64).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DeviceBusSpecificResetInfo {
    pub bus_type_guid: [u8; 16],
    pub reset_type_supported: u64,
}

/// WDK `DEVICE_RESET_INTERFACE_STANDARD` Version 2 (`wdm.h` line 40529, `72` bytes on x64).
#[repr(C)]
pub struct DeviceResetInterfaceStandardV2 {
    pub size: u16,
    pub version: u16,
    pub _pad0: u32,
    pub context: Pvoid,
    pub interface_reference: Option<unsafe extern "system" fn(Pvoid)>,
    pub interface_dereference: Option<unsafe extern "system" fn(Pvoid)>,
    pub device_reset: Option<unsafe extern "system" fn(Pvoid, u32, u32, Pvoid) -> NtStatusRaw>,
    pub supported_reset_types: u32,
    pub _pad1: u32,
    pub reserved: Pvoid,
    pub query_bus_specific_reset_info: Option<
        unsafe extern "system" fn(Pvoid, *mut u32, *mut DeviceBusSpecificResetInfo) -> NtStatusRaw,
    >,
    pub device_bus_specific_reset: Option<
        unsafe extern "system" fn(Pvoid, *const [u8; 16], u64, *mut u64, Pvoid) -> NtStatusRaw,
    >,
}

/// WDK `FUNCTION_LEVEL_DEVICE_RESET_PARAMETERS` (`wdm.h` line 40429, `24` bytes on x64).
#[repr(C)]
pub struct FunctionLevelDeviceResetParameters {
    pub size: u32,
    pub _pad: u32,
    pub device_reset_completion: Option<unsafe extern "system" fn(NtStatusRaw, Pvoid)>,
    pub completion_context: Pvoid,
}

/// Windows x64 `IRP` subset with exact `SystemBuffer` (`+0x18`), `IoStatus` (`+0x30`),
/// and `CurrentStackLocation` (`+0xb8`, verified in `nvlddmkm.sys` `0x141996c7f`, `0x141997f72`).
#[repr(C)]
pub struct Irp {
    pub _header_00_18: [u8; 0x18],
    pub system_buffer: Pvoid,
    pub _mid_20_30: [u8; 0x10],
    pub io_status: IoStatusBlock,
    pub _mid_40_b8: [u8; 0x78],
    pub current_stack_location: *mut IoStackLocation,
}

const _: () = {
    assert!(offset_of!(DriverObject, major_function) == 0x70);
    assert!(offset_of!(DeviceObject, flags) == 0x30);
    assert!(offset_of!(DeviceObject, device_type) == 0x48);
    assert!(offset_of!(DeviceObject, stack_size) == 0x4C);
    assert!(core::mem::size_of::<IoStackLocation>() == 0x48);
    assert!(core::mem::size_of::<IoStackLocationQueryInterface>() == 0x48);
    assert!(offset_of!(IoStackLocation, major_function) == 0x00);
    assert!(offset_of!(IoStackLocation, output_buffer_length) == 0x08);
    assert!(offset_of!(IoStackLocation, input_buffer_length) == 0x10);
    assert!(offset_of!(IoStackLocation, io_control_code) == 0x18);
    assert!(offset_of!(IoStackLocation, completion_routine) == 0x38);
    assert!(offset_of!(IoStackLocationQueryInterface, interface_type) == 0x08);
    assert!(offset_of!(IoStackLocationQueryInterface, interface) == 0x18);
    assert!(offset_of!(IoStackLocationQueryInterface, completion_routine) == 0x38);
    assert!(core::mem::size_of::<DeviceBusSpecificResetInfo>() == 0x18);
    assert!(core::mem::size_of::<DeviceResetInterfaceStandardV2>() == 0x48);
    assert!(core::mem::size_of::<FunctionLevelDeviceResetParameters>() == 0x18);
    assert!(offset_of!(Irp, system_buffer) == 0x18);
    assert!(offset_of!(Irp, io_status) == 0x30);
    assert!(offset_of!(Irp, current_stack_location) == 0xB8);
};

/// Opaque NT `FILE_OBJECT`.
#[repr(C)]
pub struct FileObject {
    _opaque: [u8; 0],
}

/// Windows PnP `CM_PARTIAL_RESOURCE_DESCRIPTOR` (20 bytes packed in WDK `pshpack4.h`).
pub const CM_RESOURCE_TYPE_MEMORY: u8 = 3;
pub const CM_RESOURCE_TYPE_MEMORY_LARGE: u8 = 7;

#[repr(C, packed(4))]
#[derive(Clone, Copy)]
pub struct CmPartialResourceDescriptor {
    pub r#type: u8,
    pub share_disposition: u8,
    pub flags: u16,
    pub start: u64,
    pub length: u32,
    pub _reserved: u32,
}

#[repr(C)]
pub struct CmPartialResourceList {
    pub version: u16,
    pub revision: u16,
    pub count: u32,
    pub partial_descriptors: [CmPartialResourceDescriptor; 1],
}

#[repr(C)]
pub struct CmFullResourceDescriptor {
    pub interface_type: u32,
    pub bus_number: u32,
    pub partial_resource_list: CmPartialResourceList,
}

#[repr(C)]
pub struct CmResourceList {
    pub count: u32,
    pub list: [CmFullResourceDescriptor; 1],
}

const _: () = {
    assert!(core::mem::size_of::<CmPartialResourceDescriptor>() == 0x14);
    assert!(offset_of!(CmPartialResourceDescriptor, start) == 0x04);
    assert!(offset_of!(CmPartialResourceDescriptor, length) == 0x0C);
    assert!(core::mem::size_of::<CmPartialResourceList>() == 0x1C);
    assert!(offset_of!(CmPartialResourceList, partial_descriptors) == 0x08);
    assert!(core::mem::size_of::<CmFullResourceDescriptor>() == 0x24);
    assert!(offset_of!(CmFullResourceDescriptor, partial_resource_list) == 0x08);
    assert!(core::mem::size_of::<CmResourceList>() == 0x28);
    assert!(offset_of!(CmResourceList, list) == 0x04);
};

#[link(name = "ntoskrnl")]
unsafe extern "system" {
    pub fn ExAllocatePool2(flags: u64, number_of_bytes: usize, tag: u32) -> Pvoid;
    pub fn ExFreePoolWithTag(p: Pvoid, tag: u32);

    pub fn MmMapIoSpaceEx(physical_address: u64, number_of_bytes: usize, protect: u32) -> Pvoid;
    pub fn MmUnmapIoSpace(base_address: Pvoid, number_of_bytes: usize);

    pub fn MmAllocateContiguousMemorySpecifyCache(
        number_of_bytes: usize,
        lowest_acceptable_address: u64,
        highest_acceptable_address: u64,
        boundary_address_multiple: u64,
        cache_type: u32,
    ) -> Pvoid;
    pub fn MmFreeContiguousMemory(base_address: Pvoid);
    pub fn MmFreeContiguousMemorySpecifyCache(
        base_address: Pvoid,
        number_of_bytes: usize,
        cache_type: u32,
    );
    pub fn MmGetPhysicalAddress(base_address: Pvoid) -> u64;

    pub fn IoGetDeviceObjectPointer(
        object_name: *const UnicodeString,
        desired_access: u32,
        file_object: *mut *mut FileObject,
        device_object: *mut *mut DeviceObject,
    ) -> NtStatusRaw;

    pub fn IoBuildDeviceIoControlRequest(
        io_control_code: u32,
        device_object: *mut DeviceObject,
        input_buffer: Pvoid,
        input_buffer_length: u32,
        output_buffer: Pvoid,
        output_buffer_length: u32,
        internal_device_io_control: u8,
        event: *mut KEvent,
        io_status_block: *mut IoStatusBlock,
    ) -> *mut Irp;

    pub fn IoAllocateIrp(stack_size: i8, charge_quota: u8) -> *mut Irp;
    pub fn IoFreeIrp(irp: *mut Irp);
    pub fn IoGetCurrentProcess() -> Pvoid;
    pub fn IofCallDriver(device_object: *mut DeviceObject, irp: *mut Irp) -> NtStatusRaw;
    pub fn IofCompleteRequest(irp: *mut Irp, priority_boost: i8);
    pub fn ObfDereferenceObject(object: Pvoid);

    pub fn MmCopyVirtualMemory(
        source_process: Pvoid,
        source_address: *const u8,
        target_process: Pvoid,
        target_address: *mut u8,
        buffer_size: usize,
        previous_mode: u8,
        return_size: *mut usize,
    ) -> NtStatusRaw;

    pub fn IoCreateDevice(
        driver_object: *mut DriverObject,
        device_extension_size: u32,
        device_name: *const UnicodeString,
        device_type: u32,
        device_characteristics: u32,
        exclusive: u8,
        device_object: *mut *mut DeviceObject,
    ) -> NtStatusRaw;

    pub fn IoDeleteDevice(device_object: *mut DeviceObject);

    pub fn IoCreateSymbolicLink(
        symbolic_link_name: *const UnicodeString,
        device_name: *const UnicodeString,
    ) -> NtStatusRaw;

    pub fn IoDeleteSymbolicLink(symbolic_link_name: *const UnicodeString) -> NtStatusRaw;

    pub fn KeInitializeSpinLock(spin_lock: *mut KSpinLock);
    pub fn KeAcquireSpinLockRaiseToDpc(spin_lock: *mut KSpinLock) -> Kirql;
    pub fn KeReleaseSpinLock(spin_lock: *mut KSpinLock, new_irql: Kirql);
    pub fn KeAcquireSpinLockAtDpcLevel(spin_lock: *mut KSpinLock);
    pub fn KeReleaseSpinLockFromDpcLevel(spin_lock: *mut KSpinLock);
    pub fn KeGetCurrentIrql() -> Kirql;

    pub fn KeInitializeEvent(event: *mut KEvent, event_type: u32, state: u8);
    pub fn KeSetEvent(event: *mut KEvent, increment: i32, wait: u8) -> i32;
    pub fn KeWaitForSingleObject(
        object: Pvoid,
        wait_reason: u32,
        wait_mode: i8,
        alertable: u8,
        timeout: *const i64,
    ) -> NtStatusRaw;
    pub fn KeDelayExecutionThread(
        wait_mode: i8,
        alertable: u8,
        interval: *const i64,
    ) -> NtStatusRaw;
    pub fn KeQueryUnbiasedInterruptTime() -> u64;

    pub fn KeBugCheckEx(
        bug_check_code: u32,
        param1: usize,
        param2: usize,
        param3: usize,
        param4: usize,
    ) -> !;

    pub fn RtlInitUnicodeString(dest: *mut UnicodeString, source: *const u16);

    pub fn ZwCreateFile(
        file_handle: *mut Handle,
        desired_access: u32,
        object_attributes: *mut ObjectAttributes,
        io_status_block: *mut IoStatusBlock,
        allocation_size: *const i64,
        file_attributes: u32,
        share_access: u32,
        create_disposition: u32,
        create_options: u32,
        ea_buffer: Pvoid,
        ea_length: u32,
    ) -> NtStatusRaw;

    pub fn ZwQueryInformationFile(
        file_handle: Handle,
        io_status_block: *mut IoStatusBlock,
        file_information: Pvoid,
        length: u32,
        file_information_class: u32,
    ) -> NtStatusRaw;

    pub fn ZwReadFile(
        file_handle: Handle,
        event: Handle,
        apc_routine: Pvoid,
        apc_context: Pvoid,
        io_status_block: *mut IoStatusBlock,
        buffer: Pvoid,
        length: u32,
        byte_offset: *const i64,
        key: *const u32,
    ) -> NtStatusRaw;

    pub fn ZwWriteFile(
        file_handle: Handle,
        event: Handle,
        apc_routine: Pvoid,
        apc_context: Pvoid,
        io_status_block: *mut IoStatusBlock,
        buffer: Pvoid,
        length: u32,
        byte_offset: *const i64,
        key: *const u32,
    ) -> NtStatusRaw;

    pub fn ZwClose(handle: Handle) -> NtStatusRaw;
    pub fn ZwWaitForSingleObject(handle: Handle, alertable: u8, timeout: *const i64)
        -> NtStatusRaw;

    pub fn PsCreateSystemThread(
        thread_handle: *mut Handle,
        desired_access: u32,
        object_attributes: *mut ObjectAttributes,
        process_handle: Handle,
        client_id: Pvoid,
        start_routine: unsafe extern "system" fn(Pvoid),
        start_context: Pvoid,
    ) -> NtStatusRaw;

    pub fn PsTerminateSystemThread(exit_status: NtStatusRaw) -> NtStatusRaw;

    pub fn ObReferenceObjectByHandle(
        handle: Handle,
        desired_access: u32,
        object_type: Pvoid,
        access_mode: i8,
        object: *mut Pvoid,
        handle_information: Pvoid,
    ) -> NtStatusRaw;
}

#[link(name = "ntoskrnl")]
unsafe extern "C" {
    pub fn DbgPrintEx(component_id: u32, level: u32, format: *const u8, ...) -> NtStatusRaw;
}

const USER_VA_MIN: u64 = 0x0000_0000_0001_0000;
const USER_VA_MAX: u64 = 0x0000_7FFF_FFFF_0000;

/// Checks whether `[user_va, user_va + len)` lies strictly inside canonical x64 user space.
#[inline]
pub fn is_valid_user_range(user_va: u64, len: usize) -> bool {
    if len == 0 || user_va < USER_VA_MIN {
        return false;
    }
    match user_va.checked_add(len as u64) {
        Some(end) => end <= USER_VA_MAX,
        None => false,
    }
}

/// Safely copies `dst.len()` bytes from the current process's user-mode address `user_va` into
/// kernel memory using `ntoskrnl!MmCopyVirtualMemory` (internal SEH, zero BSOD risk).
/// Must be called at `PASSIVE_LEVEL`.
#[inline(never)]
pub unsafe fn copy_from_user(user_va: u64, dst: &mut [u8]) -> bool {
    if dst.is_empty() {
        return true;
    }
    if unsafe { KeGetCurrentIrql() } != 0 || !is_valid_user_range(user_va, dst.len()) {
        return false;
    }
    let proc_ptr = unsafe { IoGetCurrentProcess() };
    if proc_ptr.is_null() {
        return false;
    }
    let mut copied: usize = 0;
    let st = unsafe {
        MmCopyVirtualMemory(
            proc_ptr,
            user_va as *const u8,
            proc_ptr,
            dst.as_mut_ptr(),
            dst.len(),
            0, // KernelMode (bounds already enforced above; internal SEH guards user VA)
            &mut copied,
        )
    };
    st >= 0 && copied == dst.len()
}

/// Safely copies `src.len()` bytes from kernel memory into the current process's user-mode
/// address `user_va` using `ntoskrnl!MmCopyVirtualMemory` (internal SEH, zero BSOD risk).
/// Must be called at `PASSIVE_LEVEL`.
#[inline(never)]
pub unsafe fn copy_to_user(user_va: u64, src: &[u8]) -> bool {
    if src.is_empty() {
        return true;
    }
    if unsafe { KeGetCurrentIrql() } != 0 || !is_valid_user_range(user_va, src.len()) {
        return false;
    }
    let proc_ptr = unsafe { IoGetCurrentProcess() };
    if proc_ptr.is_null() {
        return false;
    }
    let mut copied: usize = 0;
    let st = unsafe {
        MmCopyVirtualMemory(
            proc_ptr,
            src.as_ptr(),
            proc_ptr,
            user_va as *mut u8,
            src.len(),
            0,
            &mut copied,
        )
    };
    st >= 0 && copied == src.len()
}

#[link(name = "hal")]
unsafe extern "system" {
    pub fn KeStallExecutionProcessor(microseconds: u32);
    pub fn KeQueryPerformanceCounter(performance_frequency: *mut i64) -> i64;
}
