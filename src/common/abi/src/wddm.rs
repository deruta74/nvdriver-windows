//! Clean-room Windows WDDM DDI constants and REA-verified NVIDIA Windows escape envelopes.
//!
//! Provenance `[A]`:
//! - `DXGKDDI_INTERFACE_VERSION_*` whitelist and `IOCTL_DXGK_INITIALIZE_{V1,V2}` verified
//!   from `621.47` `nvlddmkm.sys` `displib!DxgkInitialize` (`0x1400e2b1c`) & `DriverEntry` (`0x1461f00b0`).
//! - `NvlEscapeHeader` (`0x30` bytes) and `NvAdminIoctlHeader` (`0x0c` bytes, `0x08DE0008`)
//!   verified from `621.47` `nvlddmkm.sys` (`0x140e4d0f0`) and `nvcuda64.dll` (`0x180283f40`, `0x18028511b`, `0x18041260c`).

use crate::{check, Wire, WireError};

/// REA-verified `DXGKDDI_INTERFACE_VERSION_*` constants accepted by `displib!DxgkInitialize`.
pub const DXGKDDI_INTERFACE_VERSION_WDDM2_0: u32 = 0x5023;
pub const DXGKDDI_INTERFACE_VERSION_WDDM2_4: u32 = 0x9006;
pub const DXGKDDI_INTERFACE_VERSION_WDDM2_5: u32 = 0xA00B;
pub const DXGKDDI_INTERFACE_VERSION_WDDM2_6: u32 = 0xB004;
pub const DXGKDDI_INTERFACE_VERSION_WDDM2_7: u32 = 0xB004;
pub const DXGKDDI_INTERFACE_VERSION_WDDM3_0: u32 = 0xE003;
pub const DXGKDDI_INTERFACE_VERSION_WDDM3_1: u32 = 0xF003;
pub const DXGKDDI_INTERFACE_VERSION_WDDM3_2: u32 = 0x10004;
pub const DXGKDDI_INTERFACE_VERSION_WDDM3_3: u32 = 0x11007;

/// Exact `sizeof(DRIVER_INITIALIZATION_DATA)` zeroed and passed by `621.47` `nvlddmkm.sys`.
pub const DRIVER_INITIALIZATION_DATA_SIZE_WDDM3_3: usize = 0x608;

/// Internal IOCTLs sent to `\Device\DxgKrnl` by `displib!DxgkInitialize` (`0x1400e285c`/`0x1400e2c5e`)
/// to retrieve the 8-byte `pfnDxgkInitialize` kernel function pointer.
pub const IOCTL_DXGK_INITIALIZE_V1: u32 = 0x0023_003F;
pub const IOCTL_DXGK_INITIALIZE_V2: u32 = 0x0023_0047;

/// Checks `version` against the exact whitelist verified in `displib!DxgkInitialize` (`0x1400e2b6c..0x1400e2c14`).
pub const fn is_supported_dxgk_interface_version(version: u32) -> bool {
    matches!(
        version,
        0x1052
            | 0x1053
            | 0x2005
            | 0x300E
            | 0x4002
            | 0x4003
            | 0x5023
            | 0x6003
            | 0x6010
            | 0x6011
            | 0x700A
            | 0x8001
            | 0x9006
            | 0xA00B
            | 0xB004
            | 0xC004
            | 0xD001
            | 0xE003
            | 0xF003
            | 0x10004
    ) || version >= 0x11007
}

/// Documented kernel-mode `DXGK_QUERYADAPTERINFOTYPE` values (`d3dkmddi.h`) passed to
/// `DxgkDdiQueryAdapterInfo` (`DXGKARG_QUERYADAPTERINFO.Type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum QueryAdapterInfoType {
    UmDriverPrivate = 0,
    DriverCaps = 1,
    QuerySegment = 2,
    QuerySegment2 = 4,
    QuerySegment3 = 5,
    NumPowerComponents = 6,
    QuerySegment4 = 11,
    SegmentMemoryState = 12,
    GpuMmuCaps = 13,
    PageTableLevelDesc = 14,
    PhysicalAdapterCaps = 15,
    DisplayDriverCapsExt = 16,
    QueryColorimetryOverrides = 19,
    NodePerfData = 24,
    AdapterPerfData = 25,
    AdapterPerfDataCaps = 26,
    GpuVersion = 27,
    DeviceTypeCaps = 28,
    WddmDeviceCaps = 29,
}

impl QueryAdapterInfoType {
    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::UmDriverPrivate),
            1 => Some(Self::DriverCaps),
            2 => Some(Self::QuerySegment),
            4 => Some(Self::QuerySegment2),
            5 => Some(Self::QuerySegment3),
            6 => Some(Self::NumPowerComponents),
            11 => Some(Self::QuerySegment4),
            12 => Some(Self::SegmentMemoryState),
            13 => Some(Self::GpuMmuCaps),
            14 => Some(Self::PageTableLevelDesc),
            15 => Some(Self::PhysicalAdapterCaps),
            16 => Some(Self::DisplayDriverCapsExt),
            19 => Some(Self::QueryColorimetryOverrides),
            24 => Some(Self::NodePerfData),
            25 => Some(Self::AdapterPerfData),
            26 => Some(Self::AdapterPerfDataCaps),
            27 => Some(Self::GpuVersion),
            28 => Some(Self::DeviceTypeCaps),
            29 => Some(Self::WddmDeviceCaps),
            _ => None,
        }
    }
}

/// Translated PCI memory/register BAR descriptor handed from WDDM `DxgkDdiStartDevice`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(C)]
pub struct PciResourceBar {
    pub bar_index: u32,
    pub flags: u32,
    pub physical_address: u64,
    pub size: u64,
}

impl Wire for PciResourceBar {
    const SIZE: usize = 24;

    fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        check(bytes, Self::SIZE)?;
        Ok(Self {
            bar_index: u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
            flags: u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
            physical_address: u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
            size: u64::from_le_bytes(bytes[16..24].try_into().unwrap()),
        })
    }

    fn encode(&self, bytes: &mut [u8]) -> Result<(), WireError> {
        check(bytes, Self::SIZE)?;
        bytes.fill(0);
        bytes[0..4].copy_from_slice(&self.bar_index.to_le_bytes());
        bytes[4..8].copy_from_slice(&self.flags.to_le_bytes());
        bytes[8..16].copy_from_slice(&self.physical_address.to_le_bytes());
        bytes[16..24].copy_from_slice(&self.size.to_le_bytes());
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// REA-verified NVIDIA Windows Escape & NvAdminDevice Wire Envelopes (621.47)
// ---------------------------------------------------------------------------

/// Primary signature at `+0x00` of NVIDIA Windows private escape packets (`"NVDA"`).
pub const NVL_ESC_SIGNATURE: u32 = 0x4E56_4441;
/// Header version at `+0x04` observed across all 128 escape builders in `621.47` `nvcuda64.dll`.
pub const NVL_ESC_VERSION_1_2: u32 = 0x0001_0002;
/// Client signature at `+0x0c` (`"NV**"`) checked by `nvlddmkm.sys` `0x140e4d178`.
pub const NVL_ESC_CLIENT_SIGNATURE: u32 = 0x4E56_2A2A;
/// KMD reply signature written at `+0x0c` (`"NVKM"`) in `UMDRIVERPRIVATE` responses
/// (live-verified `[O]` on RTX 5090 stock `621.01`).
pub const NVL_ESC_KMD_SIGNATURE: u32 = 0x4E56_4B4D;
/// Minimum `D3DKMTEscape` private data size (`0x30` = 48 bytes) checked by `nvlddmkm.sys` `0x140e4d16c`.
pub const NVL_ESC_HEADER_BYTES: usize = 0x30;
/// Completion status written into `NvlEscapeHeader.reserved1[2]` (`+0x2c`) on success
/// (verified checked as `>= 1` in `621.47` `nvcuda64.dll` `0x1802857af`, `0x1802862ce` and live `[O]` `621.01`).
pub const NVL_ESC_STATUS_SUCCESS: u32 = 1;

/// `DeviceIoControl` code sent by `nvcuda64.dll` (`0x1802830da`, live `[O]` `621.01`) to
/// `\\.\NvAdminDevice` to enumerate WDDM (`mode=1`) / TCC (`mode=2`) adapter IDs (`0x88` B).
pub const IOCTL_NV_ADMIN_ENUM_ADAPTERS: u32 = 0x08DE_0004;
/// `DeviceIoControl` code sent by `nvcuda64.dll` (`0x18028517b`, live `[O]` `621.01`) to `\\.\NvAdminDevice`.
pub const IOCTL_NV_ADMIN_ESCAPE: u32 = 0x08DE_0008;

/// REA + live-verified `[O]` `KMTQAITYPE_UMDRIVERPRIVATE` (`Type = 0`) layout constants (`621.01`/`621.47` R620 & `582.78` R580).
pub const UMDRIVERPRIVATE_SIZE_621: usize = 0xCDF8;
pub const UMDRIVERPRIVATE_SIZE_582: usize = 0xC115;
pub const UMDRIVERPRIVATE_COMPACT_SIZE: usize = 0x040D;
pub const UMDRIVERPRIVATE_VERSION_1_4: u32 = 0x0001_0004;
pub const UMDRIVERPRIVATE_OFF_STATUS: usize = 0x0010;
pub const UMDRIVERPRIVATE_OFF_ADAPTER_ID: usize = 0x001C;
pub const UMDRIVERPRIVATE_OFF_PCI_DEV_ID: usize = 0x0030;
pub const UMDRIVERPRIVATE_OFF_PCI_SUBSYS_ID: usize = 0x0034;
pub const UMDRIVERPRIVATE_OFF_PCI_REV_ID: usize = 0x0038;
pub const UMDRIVERPRIVATE_OFF_PCI_VEN_DEV_ID: usize = 0x003C;
pub const UMDRIVERPRIVATE_OFF_ARCH_ID: usize = 0x00EC;
pub const UMDRIVERPRIVATE_OFF_GPU_COUNT: usize = 0x3DF8;
pub const UMDRIVERPRIVATE_OFF_GPU_COUNT_621: usize = 0x3DFC;
pub const UMDRIVERPRIVATE_OFF_GPU_IDS: usize = 0x3E04;
pub const UMDRIVERPRIVATE_OFF_BOARD_ID_A: usize = 0x3E24;
pub const UMDRIVERPRIVATE_OFF_BOARD_ID_B: usize = 0x3E44;
pub const UMDRIVERPRIVATE_OFF_DRV_VER_621: usize = 0xBCC0;

/// REA-verified `escape_id` constants observed in `621.47` `nvcuda64.dll`, `nvml.dll`, `nvapi64_impl.dll`.
pub mod esc_id {
    /// KMD adapter info escape (`0xc0` bytes, live `[O]` `621.01`: version num + branch + adapter name).
    pub const KMD_ADAPTER_INFO: u32 = 0x0100_0001;
    /// KMD registry / setting query escape (`>= 0x140` bytes, `0x240` B in `nvoglv64.dll`).
    pub const KMD_QUERY_REGISTRY: u32 = 0x0100_0003;
    /// KMD VRAM memory info escape (`0x54` bytes, live `[O]` `621.01`: total/usable/free VRAM & shared sysmem in KiB).
    pub const KMD_GET_VRAM_MEMORY_INFO: u32 = 0x0100_0012;
    /// Backwards-compatible alias for `0x0100_0012`.
    pub const KMD_GET_DRIVER_VERSION: u32 = KMD_GET_VRAM_MEMORY_INFO;
    /// KMD PCI location / bus topology query (`0x54` bytes, `nvcuda64.dll` `0x180493640`).
    pub const KMD_GET_PCI_LOCATION: u32 = 0x0100_002b;
    /// KMD feature mask query (`0x3c` bytes, `nvapi64_impl.dll` `0x180041c50`).
    pub const KMD_QUERY_FEATURE_MASK: u32 = 0x0100_0046;
    /// KMD OpenGL/Vulkan device context cookie query (`0x38` bytes, `nvoglv64.dll` `0x180a6755f`).
    pub const KMD_GET_DEVICE_CONTEXT_HANDLE: u32 = 0x0100_0057;
    /// KMD Vulkan/OpenGL adapter capability query (`0x40` bytes, `nvoglv64.dll`).
    pub const KMD_QUERY_CAPS_69: u32 = 0x0100_0069;
    pub const KMD_QUERY_GL_CAPS_A7: u32 = 0x0100_00a7;
    pub const KMD_QUERY_GL_CAPS_124: u32 = 0x0100_0124;
    /// KMD OpenGL/Vulkan feature flag query (`0xa8` bytes, `"NVGL"`, `nvoglv64.dll` `0x180a6a8c3`).
    pub const KMD_QUERY_GL_FEATURE: u32 = 0x0100_0107;
    /// KMD registry / feature dword query (`0x3c` bytes, `nvcuda64.dll` `0x1804c11b3`).
    pub const KMD_GET_REGISTRY_DWORD: u32 = 0x0100_0077;
    /// KMD Resizable BAR state query (`0x34` bytes, `nvapi64_impl.dll` `0x180041e98`).
    pub const KMD_QUERY_REBAR_STATE: u32 = 0x0100_0080;
    /// KMD D3D12 context/channel property escape (0x3c bytes, nvwgf2umx+0x1ed277).
    pub const KMD_D3D_SET_CTX_PROP: u32 = 0x0100_0090;
    /// KMD D3D12 adapter feature query escape (0x3e bytes, nvwgf2umx).
    pub const KMD_D3D_QUERY_152: u32 = 0x0100_0152;
    /// KMD D3D12 process feature query escape (0x268 bytes, nvwgf2umx+0x271180).
    pub const KMD_D3D_QUERY_06B: u32 = 0x0100_006b;
    /// KMD NVENC session caps (`0x34` bytes, `nvapi64_impl.dll` `0x18004c217`).
    pub const KMD_QUERY_NVENC_CAPS: u32 = 0x0100_010e;
    /// CUDA KMD unified virtual address (UVA) range query (`0x45` bytes, `nvcuda64.dll` `0x1804c5b75`).
    pub const KMD_CUDA_QUERY_UVA_RANGE: u32 = 0x0100_0113;
    /// KMD WDDM caps query (`0x34` bytes, `nvcuda64.dll` `0x1804c74bf`).
    pub const KMD_QUERY_WDDM_CAPS: u32 = 0x0100_013e;
    /// KMD TCC mode query (`0x36` bytes, `nvcuda64.dll` `0x1804c730b`).
    pub const KMD_QUERY_TCC_MODE: u32 = 0x0100_0140;
    /// CUDA KMD adapter init (`0x3c` bytes, `nvcuda64.dll` `0x1803f357e`).
    pub const KMD_CUDA_INIT_ADAPTER: u32 = 0x0100_0144;
    /// CUDA KMD GPU VA caps (`0x38` bytes, `nvcuda64.dll` `0x1803f379b`).
    pub const KMD_CUDA_QUERY_GPU_VA_CAPS: u32 = 0x0100_0145;
    /// CUDA KMD sync object alloc (`0x48` bytes, `nvcuda64.dll` `0x1803f3b57`).
    pub const KMD_CUDA_ALLOC_SYNC_OBJ: u32 = 0x0100_0146;
    /// CUDA KMD sync object free (`0x38` bytes, `nvcuda64.dll` `0x1803f3d9b`).
    pub const KMD_CUDA_FREE_SYNC_OBJ: u32 = 0x0100_0147;
    /// CUDA KMD set context attr (`0x38` bytes, `nvcuda64.dll` `0x1803f4063`).
    pub const KMD_CUDA_SET_CONTEXT_ATTR: u32 = 0x0100_0149;
    /// CUDA KMD query engine caps (`0xcc8` bytes, `nvcuda64.dll` `0x1803f41b7`).
    pub const KMD_CUDA_QUERY_ENGINE_CAPS: u32 = 0x0100_014a;
    /// CUDA KMD reserve VA (`0x3c` bytes, `nvcuda64.dll` `0x1803f4c8a`).
    pub const KMD_CUDA_RESERVE_VA: u32 = 0x0100_014d;
    /// CUDA KMD batch map op (`0x1308` bytes, `nvcuda64.dll` `0x1803f4e7c`).
    pub const KMD_CUDA_BATCH_MAP_OP: u32 = 0x0100_014e;
    /// CUDA KMD API version (`0x34` bytes, `nvcuda64.dll` `0x1803f32f3`).
    pub const KMD_CUDA_GET_API_VERSION: u32 = 0x0100_0150;
    /// CUDA KMD GPU VA query / reservation (`0x50` bytes, `nvcuda64.dll` `0x1804c70a3`).
    pub const KMD_CUDA_QUERY_VA_162: u32 = 0x0100_0162;
    /// CUDA KMD static topology (`0x404d` bytes, `nvcuda64.dll` `0x1803f54d7`).
    pub const KMD_CUDA_GET_STATIC_TOPOLOGY: u32 = 0x0100_0164;
    /// CUDA KMD register resource (`0x44` bytes, `nvcuda64.dll` `0x1804c1ef3`).
    pub const KMD_CUDA_REGISTER_RESOURCE: u32 = 0x0100_0165;
    /// CUDA KMD unregister resource (`0x44` bytes, `nvcuda64.dll` `0x1804c2039`).
    pub const KMD_CUDA_UNREGISTER_RESOURCE: u32 = 0x0100_0166;
    /// CUDA KMD P2P caps (`0x38` bytes, `nvcuda64.dll` `0x1804c1b2f`).
    pub const KMD_CUDA_GET_P2P_CAPS: u32 = 0x0100_016b;
    /// CUDA KMD acquire context (`0x38` bytes, `nvcuda64.dll` `0x1804c18af`).
    pub const KMD_CUDA_ACQUIRE_CONTEXT: u32 = 0x0100_016c;
    /// CUDA KMD release context (`0x38` bytes, `nvcuda64.dll` `0x1804c19ef`).
    pub const KMD_CUDA_RELEASE_CONTEXT: u32 = 0x0100_016d;
    /// CUDA KMD query context ID (`0x34` bytes, `nvcuda64.dll` `0x1804c6e05`).
    pub const KMD_CUDA_QUERY_CTX_ID: u32 = 0x0100_0170;
    /// CUDA KMD set context param (`0x34` bytes, `nvcuda64.dll` `0x1804c6f7b`).
    pub const KMD_CUDA_SET_CTX_PARAM: u32 = 0x0100_0171;
    /// NVML KMD query power state (`0x36` bytes, `nvml.dll` `0x18016d046`).
    pub const KMD_NVML_QUERY_POWER_STATE: u32 = 0x0100_0176;
    /// NVML KMD telemetry snapshot (`0x78` bytes, `nvml.dll` `0x18016ce0e`).
    pub const KMD_NVML_GET_TELEMETRY: u32 = 0x0100_0177;
    /// NVML KMD utilization snapshot (`0x50` bytes, `nvml.dll` `0x18016cf56`).
    pub const KMD_NVML_GET_UTILIZATION: u32 = 0x0100_017b;
    /// Common context channel / GP-FIFO info query (`0x7d` bytes, `nvdxgdmal64.dll` `0x18000acdf`).
    pub const COMMON_QUERY_CONTEXT_CHANNEL: u32 = 0x0200_0002;
    /// Common DRS / profile setting query (`0xac` bytes, `"NVDX"`, `nvoglv64.dll`).
    pub const COMMON_DRS_QUERY: u32 = 0x0200_000c;
    /// Common query event state (`0x0200_001e`, `nvcuda64.dll`).
    pub const COMMON_QUERY_EVENT_STATE: u32 = 0x0200_001e;
    /// Common process/adapter identity (`0xdc` bytes, `nvcuda64.dll` `0x1804c6505`).
    pub const COMMON_GET_PROCESS_ADAPTER_INFO: u32 = 0x0200_0026;
    /// `NVOS21_PARAMETERS` `NvRmAlloc` (`0x50` bytes = `0x30` hdr + 32B payload, `0x1804136e1`).
    pub const RM_ALLOC_NVOS21: u32 = 0x0500_0003;
    /// `NvRmConfigGet` / 20B payload (`0x44` bytes, `0x1804132f9`).
    pub const RM_CONFIG_GET: u32 = 0x0500_000B;
    /// `NVOS00_PARAMETERS` `NvRmFree` (`0x40` bytes = `0x30` hdr + 16B payload, `0x1802853a9`).
    pub const RM_FREE: u32 = 0x0500_000C;
    /// `NvRmVidHeapControl` (`0xe8` bytes, `0x180413876`).
    pub const RM_VID_HEAP_CONTROL: u32 = 0x0500_0010;
    /// `NvRmI2cAccess` (`0x50` bytes = `0x30` hdr + 32B payload, `0x180413c2b`).
    pub const RM_I2C_ACCESS: u32 = 0x0500_0016;
    /// `NvRmMapMemory` (`0x68` bytes = `0x30` hdr + 56B payload, `0x180413dc8`).
    pub const RM_MAP_MEMORY: u32 = 0x0500_0018;
    /// `NvRmMapMemoryDma` (`0x60` bytes = `0x30` hdr + 48B payload, `0x180413f56`).
    pub const RM_MAP_MEMORY_DMA: u32 = 0x0500_001B;
    /// `NvRmUnmapMemoryDma` (`0x50` bytes = `0x30` hdr + 32B payload, `0x1804140ae`).
    pub const RM_UNMAP_MEMORY_DMA: u32 = 0x0500_001C;
    /// `NvRmAllocContextDma2` (`0x68` bytes = `0x30` hdr + 56B payload, `0x180414223`).
    pub const RM_ALLOC_CONTEXT_DMA2: u32 = 0x0500_001D;
    /// `NvRmBindContextDma` (`0x40` bytes = `0x30` hdr + 16B payload, `0x180414355`).
    pub const RM_BIND_CONTEXT_DMA: u32 = 0x0500_001E;
    /// `NvRmAllocMemory64` (`0x70` bytes = `0x30` hdr + 64B payload, `0x18041448d`).
    pub const RM_ALLOC_MEMORY64: u32 = 0x0500_0020;
    /// `NVOS64_PARAMETERS` `NvRmAllocWithRights` (`0x60` bytes = `0x30` hdr + 48B `RmAlloc`, `0x1804146d9`).
    pub const RM_ALLOC_WITH_RIGHTS: u32 = 0x0500_0021;
    /// `NVOS54_PARAMETERS` `NvRmControl` (`0x50` bytes = `0x30` hdr + 32B `RmControl`, `0x180413abe`).
    pub const RM_CONTROL: u32 = 0x0500_0024;
    /// `NVOS55_PARAMETERS` `NvRmDupObject` (`0x4c` bytes = `0x30` hdr + 28B `RmDupObject`, `0x180414979`).
    pub const RM_DUP_OBJECT: u32 = 0x0500_0026;
    /// Inline-parameter `NvRmAlloc` over `D3DKMTEscape` (`0x48 + params_size`, `0x18028576d`).
    pub const RM_ALLOC_INLINE: u32 = 0x0500_002A;
    /// Inline-parameter `NvRmControl` over `D3DKMTEscape` (`0x44 + params_size`, `0x18028623c`).
    pub const RM_CONTROL_INLINE: u32 = 0x0500_002B;
    /// `NVOS57_PARAMETERS` `NvRmShare` (`0x48` bytes = `0x30` hdr + 24B `RmShare`, `0x180414b80`).
    pub const RM_SHARE: u32 = 0x0500_002C;
}

/// 32-byte `NVOS21_PARAMETERS` (`RM_ALLOC_NVOS21 = 0x05000003`) payload at `+0x30`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct RmAlloc21 {
    pub h_root: u32,
    pub h_parent: u32,
    pub h_new: u32,
    pub class: u32,
    pub params: u64,
    pub status: u32,
    pub _pad: u32,
}

impl Wire for RmAlloc21 {
    const SIZE: usize = 32;

    fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        check(bytes, Self::SIZE)?;
        Ok(Self {
            h_root: u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
            h_parent: u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
            h_new: u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
            class: u32::from_le_bytes(bytes[12..16].try_into().unwrap()),
            params: u64::from_le_bytes(bytes[16..24].try_into().unwrap()),
            status: u32::from_le_bytes(bytes[24..28].try_into().unwrap()),
            _pad: u32::from_le_bytes(bytes[28..32].try_into().unwrap()),
        })
    }

    fn encode(&self, bytes: &mut [u8]) -> Result<(), WireError> {
        check(bytes, Self::SIZE)?;
        bytes.fill(0);
        bytes[0..4].copy_from_slice(&self.h_root.to_le_bytes());
        bytes[4..8].copy_from_slice(&self.h_parent.to_le_bytes());
        bytes[8..12].copy_from_slice(&self.h_new.to_le_bytes());
        bytes[12..16].copy_from_slice(&self.class.to_le_bytes());
        bytes[16..24].copy_from_slice(&self.params.to_le_bytes());
        bytes[24..28].copy_from_slice(&self.status.to_le_bytes());
        bytes[28..32].copy_from_slice(&self._pad.to_le_bytes());
        Ok(())
    }
}

/// 28-byte `NVOS55_PARAMETERS` (`RM_DUP_OBJECT = 0x05000026`) payload at `+0x30`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct RmDupObject {
    pub h_client: u32,
    pub h_parent: u32,
    pub h_object: u32,
    pub h_client_src: u32,
    pub h_object_src: u32,
    pub flags: u32,
    pub status: u32,
}

impl Wire for RmDupObject {
    const SIZE: usize = 28;

    fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        check(bytes, Self::SIZE)?;
        Ok(Self {
            h_client: u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
            h_parent: u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
            h_object: u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
            h_client_src: u32::from_le_bytes(bytes[12..16].try_into().unwrap()),
            h_object_src: u32::from_le_bytes(bytes[16..20].try_into().unwrap()),
            flags: u32::from_le_bytes(bytes[20..24].try_into().unwrap()),
            status: u32::from_le_bytes(bytes[24..28].try_into().unwrap()),
        })
    }

    fn encode(&self, bytes: &mut [u8]) -> Result<(), WireError> {
        check(bytes, Self::SIZE)?;
        bytes.fill(0);
        bytes[0..4].copy_from_slice(&self.h_client.to_le_bytes());
        bytes[4..8].copy_from_slice(&self.h_parent.to_le_bytes());
        bytes[8..12].copy_from_slice(&self.h_object.to_le_bytes());
        bytes[12..16].copy_from_slice(&self.h_client_src.to_le_bytes());
        bytes[16..20].copy_from_slice(&self.h_object_src.to_le_bytes());
        bytes[20..24].copy_from_slice(&self.flags.to_le_bytes());
        bytes[24..28].copy_from_slice(&self.status.to_le_bytes());
        Ok(())
    }
}

/// 24-byte `NVOS57_PARAMETERS` (`RM_SHARE = 0x0500002C`) payload at `+0x30`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct RmShare {
    pub h_client: u32,
    pub h_object: u32,
    pub share_policy: u64,
    pub status: u32,
    pub _pad: u32,
}

impl Wire for RmShare {
    const SIZE: usize = 24;

    fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        check(bytes, Self::SIZE)?;
        Ok(Self {
            h_client: u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
            h_object: u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
            share_policy: u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
            status: u32::from_le_bytes(bytes[16..20].try_into().unwrap()),
            _pad: u32::from_le_bytes(bytes[20..24].try_into().unwrap()),
        })
    }

    fn encode(&self, bytes: &mut [u8]) -> Result<(), WireError> {
        check(bytes, Self::SIZE)?;
        bytes.fill(0);
        bytes[0..4].copy_from_slice(&self.h_client.to_le_bytes());
        bytes[4..8].copy_from_slice(&self.h_object.to_le_bytes());
        bytes[8..16].copy_from_slice(&self.share_policy.to_le_bytes());
        bytes[16..20].copy_from_slice(&self.status.to_le_bytes());
        bytes[20..24].copy_from_slice(&self._pad.to_le_bytes());
        Ok(())
    }
}

/// Live-verified `[O]` 144-byte (`0x90` B) `KMD_ADAPTER_INFO` (`0x01000001`, total `0xc0` B)
/// payload layout observed on RTX 5090 stock `621.01`:
/// - `+0x00`: decimal driver version (`62101` = `621.01 * 100`)
/// - `+0x10`: 64-byte ASCII branch string (e.g. `"r620_97-3\0"`)
/// - `+0x50`: 64-byte ASCII adapter product name (e.g. `"NVIDIA GeForce RTX 5090\0"`)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct KmdAdapterInfo {
    pub driver_version_num: u32,
    pub reserved0: [u32; 3],
    pub branch_name: [u8; 64],
    pub adapter_name: [u8; 64],
}

impl Wire for KmdAdapterInfo {
    const SIZE: usize = 0x90;

    fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        check(bytes, Self::SIZE)?;
        let mut branch_name = [0u8; 64];
        branch_name.copy_from_slice(&bytes[0x10..0x50]);
        let mut adapter_name = [0u8; 64];
        adapter_name.copy_from_slice(&bytes[0x50..0x90]);
        Ok(Self {
            driver_version_num: u32::from_le_bytes(bytes[0x00..0x04].try_into().unwrap()),
            reserved0: [
                u32::from_le_bytes(bytes[0x04..0x08].try_into().unwrap()),
                u32::from_le_bytes(bytes[0x08..0x0c].try_into().unwrap()),
                u32::from_le_bytes(bytes[0x0c..0x10].try_into().unwrap()),
            ],
            branch_name,
            adapter_name,
        })
    }

    fn encode(&self, bytes: &mut [u8]) -> Result<(), WireError> {
        check(bytes, Self::SIZE)?;
        bytes.fill(0);
        bytes[0x00..0x04].copy_from_slice(&self.driver_version_num.to_le_bytes());
        bytes[0x04..0x08].copy_from_slice(&self.reserved0[0].to_le_bytes());
        bytes[0x08..0x0c].copy_from_slice(&self.reserved0[1].to_le_bytes());
        bytes[0x0c..0x10].copy_from_slice(&self.reserved0[2].to_le_bytes());
        bytes[0x10..0x50].copy_from_slice(&self.branch_name);
        bytes[0x50..0x90].copy_from_slice(&self.adapter_name);
        Ok(())
    }
}

/// Live-verified `[O]` 36-byte (`0x24` B) `KMD_GET_VRAM_MEMORY_INFO` (`0x01000012`, total `0x54` B)
/// payload layout observed on RTX 5090 stock `621.01`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct KmdVramMemoryInfo {
    /// `+0x00`: Total framebuffer VRAM in KiB (e.g. `33_389_568` = `32,607` MiB on RTX 5090).
    pub total_vram_kb: u32,
    /// `+0x04`: Usable framebuffer VRAM in KiB (total minus reserved).
    pub usable_vram_kb: u32,
    /// `+0x08`: Currently free framebuffer VRAM in KiB.
    pub free_vram_kb: u32,
    /// `+0x0c`: Reserved / eviction count.
    pub reserved0: u32,
    /// `+0x10`: Shared system memory limit in KiB.
    pub shared_sysmem_kb: u32,
    /// `+0x14..+0x24`: Trailing reserved dwords.
    pub reserved1: [u32; 4],
}

impl Wire for KmdVramMemoryInfo {
    const SIZE: usize = 0x24;

    fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        check(bytes, Self::SIZE)?;
        let rd = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        Ok(Self {
            total_vram_kb: rd(0x00),
            usable_vram_kb: rd(0x04),
            free_vram_kb: rd(0x08),
            reserved0: rd(0x0c),
            shared_sysmem_kb: rd(0x10),
            reserved1: [rd(0x14), rd(0x18), rd(0x1c), rd(0x20)],
        })
    }

    fn encode(&self, bytes: &mut [u8]) -> Result<(), WireError> {
        check(bytes, Self::SIZE)?;
        bytes.fill(0);
        bytes[0x00..0x04].copy_from_slice(&self.total_vram_kb.to_le_bytes());
        bytes[0x04..0x08].copy_from_slice(&self.usable_vram_kb.to_le_bytes());
        bytes[0x08..0x0c].copy_from_slice(&self.free_vram_kb.to_le_bytes());
        bytes[0x0c..0x10].copy_from_slice(&self.reserved0.to_le_bytes());
        bytes[0x10..0x14].copy_from_slice(&self.shared_sysmem_kb.to_le_bytes());
        for (i, &v) in self.reserved1.iter().enumerate() {
            let off = 0x14 + i * 4;
            bytes[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
        Ok(())
    }
}

/// Live-verified `[O]` 136-byte (`0x88` B) `\\.\NvAdminDevice` `IOCTL_NV_ADMIN_ENUM_ADAPTERS`
/// (`0x08DE0004`) buffer layout observed on RTX 5090 stock `621.01`:
/// - `+0x00`: `mode` (`1` = WDDM, `2` = TCC)
/// - `+0x04`: `adapter_count`
/// - `+0x08..+0x88`: `adapter_ids[32]` (e.g. `adapter_ids[0] = 0x0600`)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct NvAdminEnumAdapters {
    pub mode: u32,
    pub adapter_count: u32,
    pub adapter_ids: [u32; 32],
}

impl Wire for NvAdminEnumAdapters {
    const SIZE: usize = 0x88;

    fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        check(bytes, Self::SIZE)?;
        let rd = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let mut adapter_ids = [0u32; 32];
        for (i, slot) in adapter_ids.iter_mut().enumerate() {
            *slot = rd(0x08 + i * 4);
        }
        Ok(Self {
            mode: rd(0x00),
            adapter_count: rd(0x04),
            adapter_ids,
        })
    }

    fn encode(&self, bytes: &mut [u8]) -> Result<(), WireError> {
        check(bytes, Self::SIZE)?;
        bytes.fill(0);
        bytes[0x00..0x04].copy_from_slice(&self.mode.to_le_bytes());
        bytes[0x04..0x08].copy_from_slice(&self.adapter_count.to_le_bytes());
        for (i, &id) in self.adapter_ids.iter().enumerate() {
            let off = 0x08 + i * 4;
            bytes[off..off + 4].copy_from_slice(&id.to_le_bytes());
        }
        Ok(())
    }
}

/// 20-byte `NVOS13_PARAMETERS` (`RM_CONFIG_GET = 0x0500000B`, total `0x44` B).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct RmConfigGet {
    pub h_client: u32,
    pub h_device: u32,
    pub index: u32,
    pub value: u32,
    pub status: u32,
}

impl Wire for RmConfigGet {
    const SIZE: usize = 20;

    fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        check(bytes, Self::SIZE)?;
        Ok(Self {
            h_client: u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
            h_device: u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
            index: u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
            value: u32::from_le_bytes(bytes[12..16].try_into().unwrap()),
            status: u32::from_le_bytes(bytes[16..20].try_into().unwrap()),
        })
    }

    fn encode(&self, bytes: &mut [u8]) -> Result<(), WireError> {
        check(bytes, Self::SIZE)?;
        bytes[0..4].copy_from_slice(&self.h_client.to_le_bytes());
        bytes[4..8].copy_from_slice(&self.h_device.to_le_bytes());
        bytes[8..12].copy_from_slice(&self.index.to_le_bytes());
        bytes[12..16].copy_from_slice(&self.value.to_le_bytes());
        bytes[16..20].copy_from_slice(&self.status.to_le_bytes());
        Ok(())
    }
}

/// 184-byte (`0xb8`) `NVOS32_PARAMETERS` (`RM_VID_HEAP_CONTROL = 0x05000010`, total `0xe8` B).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct RmVidHeapControl {
    pub h_root: u32,
    pub h_object_parent: u32,
    pub function: u32,
    pub h_vaspace: u32,
    pub ivc_heap_number: u16,
    pub _pad0: u16,
    pub status: u32,
    pub total: u64,
    pub free: u64,
    pub data: [u8; 144],
}

impl Wire for RmVidHeapControl {
    const SIZE: usize = 0xb8;

    fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        check(bytes, Self::SIZE)?;
        let mut data = [0u8; 144];
        data.copy_from_slice(&bytes[0x28..0xb8]);
        Ok(Self {
            h_root: u32::from_le_bytes(bytes[0x00..0x04].try_into().unwrap()),
            h_object_parent: u32::from_le_bytes(bytes[0x04..0x08].try_into().unwrap()),
            function: u32::from_le_bytes(bytes[0x08..0x0c].try_into().unwrap()),
            h_vaspace: u32::from_le_bytes(bytes[0x0c..0x10].try_into().unwrap()),
            ivc_heap_number: u16::from_le_bytes(bytes[0x10..0x12].try_into().unwrap()),
            _pad0: u16::from_le_bytes(bytes[0x12..0x14].try_into().unwrap()),
            status: u32::from_le_bytes(bytes[0x14..0x18].try_into().unwrap()),
            total: u64::from_le_bytes(bytes[0x18..0x20].try_into().unwrap()),
            free: u64::from_le_bytes(bytes[0x20..0x28].try_into().unwrap()),
            data,
        })
    }

    fn encode(&self, bytes: &mut [u8]) -> Result<(), WireError> {
        check(bytes, Self::SIZE)?;
        bytes[0x00..0x04].copy_from_slice(&self.h_root.to_le_bytes());
        bytes[0x04..0x08].copy_from_slice(&self.h_object_parent.to_le_bytes());
        bytes[0x08..0x0c].copy_from_slice(&self.function.to_le_bytes());
        bytes[0x0c..0x10].copy_from_slice(&self.h_vaspace.to_le_bytes());
        bytes[0x10..0x12].copy_from_slice(&self.ivc_heap_number.to_le_bytes());
        bytes[0x12..0x14].copy_from_slice(&self._pad0.to_le_bytes());
        bytes[0x14..0x18].copy_from_slice(&self.status.to_le_bytes());
        bytes[0x18..0x20].copy_from_slice(&self.total.to_le_bytes());
        bytes[0x20..0x28].copy_from_slice(&self.free.to_le_bytes());
        bytes[0x28..0xb8].copy_from_slice(&self.data);
        Ok(())
    }
}

/// 32-byte `NVOS_I2C_ACCESS_PARAMS` (`RM_I2C_ACCESS = 0x05000016`, total `0x50` B).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct RmI2cAccess {
    pub h_client: u32,
    pub h_device: u32,
    pub param_size: u32,
    pub _pad0: u32,
    pub param_struct_ptr: u64,
    pub status: u32,
    pub _pad1: u32,
}

impl Wire for RmI2cAccess {
    const SIZE: usize = 32;

    fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        check(bytes, Self::SIZE)?;
        Ok(Self {
            h_client: u32::from_le_bytes(bytes[0x00..0x04].try_into().unwrap()),
            h_device: u32::from_le_bytes(bytes[0x04..0x08].try_into().unwrap()),
            param_size: u32::from_le_bytes(bytes[0x08..0x0c].try_into().unwrap()),
            _pad0: u32::from_le_bytes(bytes[0x0c..0x10].try_into().unwrap()),
            param_struct_ptr: u64::from_le_bytes(bytes[0x10..0x18].try_into().unwrap()),
            status: u32::from_le_bytes(bytes[0x18..0x1c].try_into().unwrap()),
            _pad1: u32::from_le_bytes(bytes[0x1c..0x20].try_into().unwrap()),
        })
    }

    fn encode(&self, bytes: &mut [u8]) -> Result<(), WireError> {
        check(bytes, Self::SIZE)?;
        bytes[0x00..0x04].copy_from_slice(&self.h_client.to_le_bytes());
        bytes[0x04..0x08].copy_from_slice(&self.h_device.to_le_bytes());
        bytes[0x08..0x0c].copy_from_slice(&self.param_size.to_le_bytes());
        bytes[0x0c..0x10].copy_from_slice(&self._pad0.to_le_bytes());
        bytes[0x10..0x18].copy_from_slice(&self.param_struct_ptr.to_le_bytes());
        bytes[0x18..0x1c].copy_from_slice(&self.status.to_le_bytes());
        bytes[0x1c..0x20].copy_from_slice(&self._pad1.to_le_bytes());
        Ok(())
    }
}

/// 56-byte `NVOS33_PARAMETERS` (`RM_MAP_MEMORY = 0x05000018`, total `0x68` B).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct RmMapMemory {
    pub h_client: u32,
    pub h_device: u32,
    pub h_memory: u32,
    pub h_memory_ctx: u32,
    pub offset: u64,
    pub length: u64,
    pub linear_address: u64,
    pub flags: u32,
    pub reserved: u32,
    pub status: u32,
    pub _pad: u32,
}

impl Wire for RmMapMemory {
    const SIZE: usize = 56;

    fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        check(bytes, Self::SIZE)?;
        Ok(Self {
            h_client: u32::from_le_bytes(bytes[0x00..0x04].try_into().unwrap()),
            h_device: u32::from_le_bytes(bytes[0x04..0x08].try_into().unwrap()),
            h_memory: u32::from_le_bytes(bytes[0x08..0x0c].try_into().unwrap()),
            h_memory_ctx: u32::from_le_bytes(bytes[0x0c..0x10].try_into().unwrap()),
            offset: u64::from_le_bytes(bytes[0x10..0x18].try_into().unwrap()),
            length: u64::from_le_bytes(bytes[0x18..0x20].try_into().unwrap()),
            linear_address: u64::from_le_bytes(bytes[0x20..0x28].try_into().unwrap()),
            flags: u32::from_le_bytes(bytes[0x28..0x2c].try_into().unwrap()),
            reserved: u32::from_le_bytes(bytes[0x2c..0x30].try_into().unwrap()),
            status: u32::from_le_bytes(bytes[0x30..0x34].try_into().unwrap()),
            _pad: u32::from_le_bytes(bytes[0x34..0x38].try_into().unwrap()),
        })
    }

    fn encode(&self, bytes: &mut [u8]) -> Result<(), WireError> {
        check(bytes, Self::SIZE)?;
        bytes[0x00..0x04].copy_from_slice(&self.h_client.to_le_bytes());
        bytes[0x04..0x08].copy_from_slice(&self.h_device.to_le_bytes());
        bytes[0x08..0x0c].copy_from_slice(&self.h_memory.to_le_bytes());
        bytes[0x0c..0x10].copy_from_slice(&self.h_memory_ctx.to_le_bytes());
        bytes[0x10..0x18].copy_from_slice(&self.offset.to_le_bytes());
        bytes[0x18..0x20].copy_from_slice(&self.length.to_le_bytes());
        bytes[0x20..0x28].copy_from_slice(&self.linear_address.to_le_bytes());
        bytes[0x28..0x2c].copy_from_slice(&self.flags.to_le_bytes());
        bytes[0x2c..0x30].copy_from_slice(&self.reserved.to_le_bytes());
        bytes[0x30..0x34].copy_from_slice(&self.status.to_le_bytes());
        bytes[0x34..0x38].copy_from_slice(&self._pad.to_le_bytes());
        Ok(())
    }
}

/// 48-byte `NVOS46_PARAMETERS` (`RM_MAP_MEMORY_DMA = 0x0500001B`, total `0x60` B).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct RmMapMemoryDma {
    pub h_client: u32,
    pub h_device: u32,
    pub h_dma: u32,
    pub h_memory: u32,
    pub offset: u64,
    pub length: u64,
    pub dma_offset: u64,
    pub status: u32,
    pub flags: u32,
}

impl Wire for RmMapMemoryDma {
    const SIZE: usize = 48;

    fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        check(bytes, Self::SIZE)?;
        Ok(Self {
            h_client: u32::from_le_bytes(bytes[0x00..0x04].try_into().unwrap()),
            h_device: u32::from_le_bytes(bytes[0x04..0x08].try_into().unwrap()),
            h_dma: u32::from_le_bytes(bytes[0x08..0x0c].try_into().unwrap()),
            h_memory: u32::from_le_bytes(bytes[0x0c..0x10].try_into().unwrap()),
            offset: u64::from_le_bytes(bytes[0x10..0x18].try_into().unwrap()),
            length: u64::from_le_bytes(bytes[0x18..0x20].try_into().unwrap()),
            dma_offset: u64::from_le_bytes(bytes[0x20..0x28].try_into().unwrap()),
            status: u32::from_le_bytes(bytes[0x28..0x2c].try_into().unwrap()),
            flags: u32::from_le_bytes(bytes[0x2c..0x30].try_into().unwrap()),
        })
    }

    fn encode(&self, bytes: &mut [u8]) -> Result<(), WireError> {
        check(bytes, Self::SIZE)?;
        bytes[0x00..0x04].copy_from_slice(&self.h_client.to_le_bytes());
        bytes[0x04..0x08].copy_from_slice(&self.h_device.to_le_bytes());
        bytes[0x08..0x0c].copy_from_slice(&self.h_dma.to_le_bytes());
        bytes[0x0c..0x10].copy_from_slice(&self.h_memory.to_le_bytes());
        bytes[0x10..0x18].copy_from_slice(&self.offset.to_le_bytes());
        bytes[0x18..0x20].copy_from_slice(&self.length.to_le_bytes());
        bytes[0x20..0x28].copy_from_slice(&self.dma_offset.to_le_bytes());
        bytes[0x28..0x2c].copy_from_slice(&self.status.to_le_bytes());
        bytes[0x2c..0x30].copy_from_slice(&self.flags.to_le_bytes());
        Ok(())
    }
}

/// 32-byte `NVOS47_PARAMETERS` (`RM_UNMAP_MEMORY_DMA = 0x0500001C`, total `0x50` B).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct RmUnmapMemoryDma {
    pub h_client: u32,
    pub h_device: u32,
    pub h_dma: u32,
    pub h_memory: u32,
    pub dma_offset: u64,
    pub status: u32,
    pub flags: u32,
}

impl Wire for RmUnmapMemoryDma {
    const SIZE: usize = 32;

    fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        check(bytes, Self::SIZE)?;
        Ok(Self {
            h_client: u32::from_le_bytes(bytes[0x00..0x04].try_into().unwrap()),
            h_device: u32::from_le_bytes(bytes[0x04..0x08].try_into().unwrap()),
            h_dma: u32::from_le_bytes(bytes[0x08..0x0c].try_into().unwrap()),
            h_memory: u32::from_le_bytes(bytes[0x0c..0x10].try_into().unwrap()),
            dma_offset: u64::from_le_bytes(bytes[0x10..0x18].try_into().unwrap()),
            status: u32::from_le_bytes(bytes[0x18..0x1c].try_into().unwrap()),
            flags: u32::from_le_bytes(bytes[0x1c..0x20].try_into().unwrap()),
        })
    }

    fn encode(&self, bytes: &mut [u8]) -> Result<(), WireError> {
        check(bytes, Self::SIZE)?;
        bytes[0x00..0x04].copy_from_slice(&self.h_client.to_le_bytes());
        bytes[0x04..0x08].copy_from_slice(&self.h_device.to_le_bytes());
        bytes[0x08..0x0c].copy_from_slice(&self.h_dma.to_le_bytes());
        bytes[0x0c..0x10].copy_from_slice(&self.h_memory.to_le_bytes());
        bytes[0x10..0x18].copy_from_slice(&self.dma_offset.to_le_bytes());
        bytes[0x18..0x1c].copy_from_slice(&self.status.to_le_bytes());
        bytes[0x1c..0x20].copy_from_slice(&self.flags.to_le_bytes());
        Ok(())
    }
}

/// 56-byte `NVOS39_PARAMETERS` (`RM_ALLOC_CONTEXT_DMA2 = 0x0500001D`, total `0x68` B).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct RmAllocContextDma2 {
    pub h_object_parent: u32,
    pub h_sub_device: u32,
    pub h_object_new: u32,
    pub h_class: u32,
    pub flags: u32,
    pub selector: u32,
    pub h_memory: u32,
    pub _pad0: u32,
    pub offset: u64,
    pub limit: u64,
    pub status: u32,
    pub _pad1: u32,
}

impl Wire for RmAllocContextDma2 {
    const SIZE: usize = 56;

    fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        check(bytes, Self::SIZE)?;
        Ok(Self {
            h_object_parent: u32::from_le_bytes(bytes[0x00..0x04].try_into().unwrap()),
            h_sub_device: u32::from_le_bytes(bytes[0x04..0x08].try_into().unwrap()),
            h_object_new: u32::from_le_bytes(bytes[0x08..0x0c].try_into().unwrap()),
            h_class: u32::from_le_bytes(bytes[0x0c..0x10].try_into().unwrap()),
            flags: u32::from_le_bytes(bytes[0x10..0x14].try_into().unwrap()),
            selector: u32::from_le_bytes(bytes[0x14..0x18].try_into().unwrap()),
            h_memory: u32::from_le_bytes(bytes[0x18..0x1c].try_into().unwrap()),
            _pad0: u32::from_le_bytes(bytes[0x1c..0x20].try_into().unwrap()),
            offset: u64::from_le_bytes(bytes[0x20..0x28].try_into().unwrap()),
            limit: u64::from_le_bytes(bytes[0x28..0x30].try_into().unwrap()),
            status: u32::from_le_bytes(bytes[0x30..0x34].try_into().unwrap()),
            _pad1: u32::from_le_bytes(bytes[0x34..0x38].try_into().unwrap()),
        })
    }

    fn encode(&self, bytes: &mut [u8]) -> Result<(), WireError> {
        check(bytes, Self::SIZE)?;
        bytes[0x00..0x04].copy_from_slice(&self.h_object_parent.to_le_bytes());
        bytes[0x04..0x08].copy_from_slice(&self.h_sub_device.to_le_bytes());
        bytes[0x08..0x0c].copy_from_slice(&self.h_object_new.to_le_bytes());
        bytes[0x0c..0x10].copy_from_slice(&self.h_class.to_le_bytes());
        bytes[0x10..0x14].copy_from_slice(&self.flags.to_le_bytes());
        bytes[0x14..0x18].copy_from_slice(&self.selector.to_le_bytes());
        bytes[0x18..0x1c].copy_from_slice(&self.h_memory.to_le_bytes());
        bytes[0x1c..0x20].copy_from_slice(&self._pad0.to_le_bytes());
        bytes[0x20..0x28].copy_from_slice(&self.offset.to_le_bytes());
        bytes[0x28..0x30].copy_from_slice(&self.limit.to_le_bytes());
        bytes[0x30..0x34].copy_from_slice(&self.status.to_le_bytes());
        bytes[0x34..0x38].copy_from_slice(&self._pad1.to_le_bytes());
        Ok(())
    }
}

/// 16-byte `NVOS49_PARAMETERS` (`RM_BIND_CONTEXT_DMA = 0x0500001E`, total `0x40` B).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct RmBindContextDma {
    pub h_client: u32,
    pub h_channel: u32,
    pub h_ctx_dma: u32,
    pub status: u32,
}

impl Wire for RmBindContextDma {
    const SIZE: usize = 16;

    fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        check(bytes, Self::SIZE)?;
        Ok(Self {
            h_client: u32::from_le_bytes(bytes[0x00..0x04].try_into().unwrap()),
            h_channel: u32::from_le_bytes(bytes[0x04..0x08].try_into().unwrap()),
            h_ctx_dma: u32::from_le_bytes(bytes[0x08..0x0c].try_into().unwrap()),
            status: u32::from_le_bytes(bytes[0x0c..0x10].try_into().unwrap()),
        })
    }

    fn encode(&self, bytes: &mut [u8]) -> Result<(), WireError> {
        check(bytes, Self::SIZE)?;
        bytes[0x00..0x04].copy_from_slice(&self.h_client.to_le_bytes());
        bytes[0x04..0x08].copy_from_slice(&self.h_channel.to_le_bytes());
        bytes[0x08..0x0c].copy_from_slice(&self.h_ctx_dma.to_le_bytes());
        bytes[0x0c..0x10].copy_from_slice(&self.status.to_le_bytes());
        Ok(())
    }
}

/// 64-byte `NVOS02_PARAMETERS` (`RM_ALLOC_MEMORY64 = 0x05000020`, total `0x70` B).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct RmAllocMemory64 {
    pub h_root: u32,
    pub h_object_parent: u32,
    pub h_object_new: u32,
    pub h_class: u32,
    pub flags: u32,
    pub _pad0: u32,
    pub p_memory: u64,
    pub limit: u64,
    pub reserved0: u64,
    pub reserved1: u64,
    pub status: u32,
    pub _pad1: u32,
}

impl Wire for RmAllocMemory64 {
    const SIZE: usize = 64;

    fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        check(bytes, Self::SIZE)?;
        Ok(Self {
            h_root: u32::from_le_bytes(bytes[0x00..0x04].try_into().unwrap()),
            h_object_parent: u32::from_le_bytes(bytes[0x04..0x08].try_into().unwrap()),
            h_object_new: u32::from_le_bytes(bytes[0x08..0x0c].try_into().unwrap()),
            h_class: u32::from_le_bytes(bytes[0x0c..0x10].try_into().unwrap()),
            flags: u32::from_le_bytes(bytes[0x10..0x14].try_into().unwrap()),
            _pad0: u32::from_le_bytes(bytes[0x14..0x18].try_into().unwrap()),
            p_memory: u64::from_le_bytes(bytes[0x18..0x20].try_into().unwrap()),
            limit: u64::from_le_bytes(bytes[0x20..0x28].try_into().unwrap()),
            reserved0: u64::from_le_bytes(bytes[0x28..0x30].try_into().unwrap()),
            reserved1: u64::from_le_bytes(bytes[0x30..0x38].try_into().unwrap()),
            status: u32::from_le_bytes(bytes[0x38..0x3c].try_into().unwrap()),
            _pad1: u32::from_le_bytes(bytes[0x3c..0x40].try_into().unwrap()),
        })
    }

    fn encode(&self, bytes: &mut [u8]) -> Result<(), WireError> {
        check(bytes, Self::SIZE)?;
        bytes[0x00..0x04].copy_from_slice(&self.h_root.to_le_bytes());
        bytes[0x04..0x08].copy_from_slice(&self.h_object_parent.to_le_bytes());
        bytes[0x08..0x0c].copy_from_slice(&self.h_object_new.to_le_bytes());
        bytes[0x0c..0x10].copy_from_slice(&self.h_class.to_le_bytes());
        bytes[0x10..0x14].copy_from_slice(&self.flags.to_le_bytes());
        bytes[0x14..0x18].copy_from_slice(&self._pad0.to_le_bytes());
        bytes[0x18..0x20].copy_from_slice(&self.p_memory.to_le_bytes());
        bytes[0x20..0x28].copy_from_slice(&self.limit.to_le_bytes());
        bytes[0x28..0x30].copy_from_slice(&self.reserved0.to_le_bytes());
        bytes[0x30..0x38].copy_from_slice(&self.reserved1.to_le_bytes());
        bytes[0x38..0x3c].copy_from_slice(&self.status.to_le_bytes());
        bytes[0x3c..0x40].copy_from_slice(&self._pad1.to_le_bytes());
        Ok(())
    }
}

/// 24-byte (`0x18`) fixed header for `RM_ALLOC_INLINE` (`0x0500002A`, followed by `params_size` inline bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct RmAllocInlineHeader {
    pub h_root: u32,
    pub h_parent: u32,
    pub h_new: u32,
    pub class: u32,
    pub params_size: u32,
    pub status: u32,
}

impl Wire for RmAllocInlineHeader {
    const SIZE: usize = 24;

    fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        check(bytes, Self::SIZE)?;
        Ok(Self {
            h_root: u32::from_le_bytes(bytes[0x00..0x04].try_into().unwrap()),
            h_parent: u32::from_le_bytes(bytes[0x04..0x08].try_into().unwrap()),
            h_new: u32::from_le_bytes(bytes[0x08..0x0c].try_into().unwrap()),
            class: u32::from_le_bytes(bytes[0x0c..0x10].try_into().unwrap()),
            params_size: u32::from_le_bytes(bytes[0x10..0x14].try_into().unwrap()),
            status: u32::from_le_bytes(bytes[0x14..0x18].try_into().unwrap()),
        })
    }

    fn encode(&self, bytes: &mut [u8]) -> Result<(), WireError> {
        check(bytes, Self::SIZE)?;
        bytes[0x00..0x04].copy_from_slice(&self.h_root.to_le_bytes());
        bytes[0x04..0x08].copy_from_slice(&self.h_parent.to_le_bytes());
        bytes[0x08..0x0c].copy_from_slice(&self.h_new.to_le_bytes());
        bytes[0x0c..0x10].copy_from_slice(&self.class.to_le_bytes());
        bytes[0x10..0x14].copy_from_slice(&self.params_size.to_le_bytes());
        bytes[0x14..0x18].copy_from_slice(&self.status.to_le_bytes());
        Ok(())
    }
}

/// 20-byte (`0x14`) fixed header for `RM_CONTROL_INLINE` (`0x0500002B`, followed by `params_size` inline bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct RmControlInlineHeader {
    pub h_client: u32,
    pub h_object: u32,
    pub cmd: u32,
    pub params_size: u32,
    pub status: u32,
}

impl Wire for RmControlInlineHeader {
    const SIZE: usize = 20;

    fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        check(bytes, Self::SIZE)?;
        Ok(Self {
            h_client: u32::from_le_bytes(bytes[0x00..0x04].try_into().unwrap()),
            h_object: u32::from_le_bytes(bytes[0x04..0x08].try_into().unwrap()),
            cmd: u32::from_le_bytes(bytes[0x08..0x0c].try_into().unwrap()),
            params_size: u32::from_le_bytes(bytes[0x0c..0x10].try_into().unwrap()),
            status: u32::from_le_bytes(bytes[0x10..0x14].try_into().unwrap()),
        })
    }

    fn encode(&self, bytes: &mut [u8]) -> Result<(), WireError> {
        check(bytes, Self::SIZE)?;
        bytes[0x00..0x04].copy_from_slice(&self.h_client.to_le_bytes());
        bytes[0x04..0x08].copy_from_slice(&self.h_object.to_le_bytes());
        bytes[0x08..0x0c].copy_from_slice(&self.cmd.to_le_bytes());
        bytes[0x0c..0x10].copy_from_slice(&self.params_size.to_le_bytes());
        bytes[0x10..0x14].copy_from_slice(&self.status.to_le_bytes());
        Ok(())
    }
}

/// High-byte escape namespace categories observed across 57 opcodes in `621.47` `nvcuda64.dll`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EscapeCategory {
    /// `0x0100_xxxx` ?????????????????? KMD / WDDM adapter & allocation escapes (37 opcodes in `nvcuda64.dll`).
    Kmd,
    /// `0x0200_xxxx` ?????????????????? Common shared escapes (2 opcodes in `nvcuda64.dll`).
    Common,
    /// `0x0500_xxxx` ?????????????????? RM API escapes (18 opcodes in `nvcuda64.dll`).
    Rm,
    /// Unrecognized category.
    Unknown(u8),
}

impl EscapeCategory {
    pub const fn from_escape_id(escape_id: u32) -> Self {
        match (escape_id >> 24) as u8 {
            0x01 => Self::Kmd,
            0x02 => Self::Common,
            0x05 => Self::Rm,
            other => Self::Unknown(other),
        }
    }
}

/// REA-verified 48-byte (`0x30`) NVIDIA Windows private escape header shared by
/// WDDM `D3DKMTEscape` and `\\.\NvAdminDevice` `DeviceIoControl(0x08DE0008)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct NvlEscapeHeader {
    /// `+0x00`: `NVL_ESC_SIGNATURE` (`0x4E564441`)
    pub signature: u32,
    /// `+0x04`: `NVL_ESC_VERSION_1_2` (`0x00010002`)
    pub version: u32,
    /// `+0x08`: Total escape packet size in bytes (`>= 0x30`)
    pub size: u32,
    /// `+0x0c`: `NVL_ESC_CLIENT_SIGNATURE` (`0x4E562A2A`)
    pub client_signature: u32,
    /// `+0x10`: Escape opcode (`0x0100xxxx` / `0x0200xxxx` / `0x0500xxxx`)
    pub escape_id: u32,
    /// `+0x14..+0x1f`: Reserved/header metadata
    pub reserved0: [u32; 3],
    /// `+0x20`: Preserved context/GPU selector (`nvcuda64.dll` `0x180283f74`)
    pub context_id: u32,
    /// `+0x24..+0x2f`: Reserved/status tail
    pub reserved1: [u32; 3],
}

impl NvlEscapeHeader {
    pub const fn is_valid_signature(&self) -> bool {
        // Real nvlddmkm.sys accepts "NVDA" + any "NV__" client signature ("NV**", "NVDX", "NVGL", "NVKM").
        self.signature == NVL_ESC_SIGNATURE && (self.client_signature >> 16) == 0x4E56
    }

    pub const fn category(&self) -> EscapeCategory {
        EscapeCategory::from_escape_id(self.escape_id)
    }
}

impl Wire for NvlEscapeHeader {
    const SIZE: usize = NVL_ESC_HEADER_BYTES;

    fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        check(bytes, Self::SIZE)?;
        Ok(Self {
            signature: u32::from_le_bytes(bytes[0x00..0x04].try_into().unwrap()),
            version: u32::from_le_bytes(bytes[0x04..0x08].try_into().unwrap()),
            size: u32::from_le_bytes(bytes[0x08..0x0c].try_into().unwrap()),
            client_signature: u32::from_le_bytes(bytes[0x0c..0x10].try_into().unwrap()),
            escape_id: u32::from_le_bytes(bytes[0x10..0x14].try_into().unwrap()),
            reserved0: [
                u32::from_le_bytes(bytes[0x14..0x18].try_into().unwrap()),
                u32::from_le_bytes(bytes[0x18..0x1c].try_into().unwrap()),
                u32::from_le_bytes(bytes[0x1c..0x20].try_into().unwrap()),
            ],
            context_id: u32::from_le_bytes(bytes[0x20..0x24].try_into().unwrap()),
            reserved1: [
                u32::from_le_bytes(bytes[0x24..0x28].try_into().unwrap()),
                u32::from_le_bytes(bytes[0x28..0x2c].try_into().unwrap()),
                u32::from_le_bytes(bytes[0x2c..0x30].try_into().unwrap()),
            ],
        })
    }

    fn encode(&self, bytes: &mut [u8]) -> Result<(), WireError> {
        check(bytes, Self::SIZE)?;
        bytes.fill(0);
        bytes[0x00..0x04].copy_from_slice(&self.signature.to_le_bytes());
        bytes[0x04..0x08].copy_from_slice(&self.version.to_le_bytes());
        bytes[0x08..0x0c].copy_from_slice(&self.size.to_le_bytes());
        bytes[0x0c..0x10].copy_from_slice(&self.client_signature.to_le_bytes());
        bytes[0x10..0x14].copy_from_slice(&self.escape_id.to_le_bytes());
        for (i, v) in self.reserved0.iter().enumerate() {
            bytes[0x14 + i * 4..0x18 + i * 4].copy_from_slice(&v.to_le_bytes());
        }
        bytes[0x20..0x24].copy_from_slice(&self.context_id.to_le_bytes());
        for (i, v) in self.reserved1.iter().enumerate() {
            bytes[0x24 + i * 4..0x28 + i * 4].copy_from_slice(&v.to_le_bytes());
        }
        Ok(())
    }
}

/// REA-verified 12-byte prefix wrapping `NvlEscapeHeader` on `\\.\NvAdminDevice`
/// `DeviceIoControl(IOCTL_NV_ADMIN_ESCAPE = 0x08DE0008)` (`nvcuda64.dll` `0x180285161..0x1802851cb`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct NvAdminIoctlHeader {
    pub adapter_id: u32,
    pub flags: u32,
    pub escape_size: u32,
}

impl Wire for NvAdminIoctlHeader {
    const SIZE: usize = 12;

    fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        check(bytes, Self::SIZE)?;
        Ok(Self {
            adapter_id: u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
            flags: u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
            escape_size: u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
        })
    }

    fn encode(&self, bytes: &mut [u8]) -> Result<(), WireError> {
        check(bytes, Self::SIZE)?;
        bytes.fill(0);
        bytes[0..4].copy_from_slice(&self.adapter_id.to_le_bytes());
        bytes[4..8].copy_from_slice(&self.flags.to_le_bytes());
        bytes[8..12].copy_from_slice(&self.escape_size.to_le_bytes());
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Internal clean-room diagnostic escape header (`NVWN`)
// ---------------------------------------------------------------------------

pub const NVWIN_ESCAPE_MAGIC: u32 = u32::from_le_bytes(*b"NVWN");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum NativeEscapeOp {
    QueryVersion = 1,
    QueryChipIdentity = 2,
    RmAlloc = 3,
    RmControl = 4,
    RmFree = 5,
}

impl NativeEscapeOp {
    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            1 => Some(Self::QueryVersion),
            2 => Some(Self::QueryChipIdentity),
            3 => Some(Self::RmAlloc),
            4 => Some(Self::RmControl),
            5 => Some(Self::RmFree),
            _ => None,
        }
    }
}

/// 16-byte wire header for `nvdriver-windows` internal diagnostic escapes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct EscapeHeader {
    pub magic: u32,
    pub op: u32,
    pub payload_size: u32,
    pub status: u32,
}

impl Wire for EscapeHeader {
    const SIZE: usize = 16;

    fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        check(bytes, Self::SIZE)?;
        Ok(Self {
            magic: u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
            op: u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
            payload_size: u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
            status: u32::from_le_bytes(bytes[12..16].try_into().unwrap()),
        })
    }

    fn encode(&self, bytes: &mut [u8]) -> Result<(), WireError> {
        check(bytes, Self::SIZE)?;
        bytes.fill(0);
        bytes[0..4].copy_from_slice(&self.magic.to_le_bytes());
        bytes[4..8].copy_from_slice(&self.op.to_le_bytes());
        bytes[8..12].copy_from_slice(&self.payload_size.to_le_bytes());
        bytes[12..16].copy_from_slice(&self.status.to_le_bytes());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, offset_of, size_of};

    #[test]
    fn wddm_and_rea_escape_layouts() {
        assert!(is_supported_dxgk_interface_version(
            DXGKDDI_INTERFACE_VERSION_WDDM3_2
        ));
        assert!(is_supported_dxgk_interface_version(
            DXGKDDI_INTERFACE_VERSION_WDDM3_3
        ));
        assert!(!is_supported_dxgk_interface_version(0x10002)); // pre-REA wrong guess

        assert_eq!(size_of::<PciResourceBar>(), 24);
        assert_eq!(align_of::<PciResourceBar>(), 8);
        assert_eq!(offset_of!(PciResourceBar, bar_index), 0);
        assert_eq!(offset_of!(PciResourceBar, flags), 4);
        assert_eq!(offset_of!(PciResourceBar, physical_address), 8);
        assert_eq!(offset_of!(PciResourceBar, size), 16);

        assert_eq!(size_of::<NvlEscapeHeader>(), 0x30);
        assert_eq!(align_of::<NvlEscapeHeader>(), 4);
        assert_eq!(offset_of!(NvlEscapeHeader, signature), 0x00);
        assert_eq!(offset_of!(NvlEscapeHeader, version), 0x04);
        assert_eq!(offset_of!(NvlEscapeHeader, size), 0x08);
        assert_eq!(offset_of!(NvlEscapeHeader, client_signature), 0x0c);
        assert_eq!(offset_of!(NvlEscapeHeader, escape_id), 0x10);
        assert_eq!(offset_of!(NvlEscapeHeader, context_id), 0x20);

        let nvl = NvlEscapeHeader {
            signature: NVL_ESC_SIGNATURE,
            version: NVL_ESC_VERSION_1_2,
            size: 0x50,
            client_signature: NVL_ESC_CLIENT_SIGNATURE,
            escape_id: 0x0500_0003,
            reserved0: [0; 3],
            context_id: 0x1234,
            reserved1: [0; 3],
        };
        assert!(nvl.is_valid_signature());
        assert_eq!(nvl.category(), EscapeCategory::Rm);
        let mut raw_nvl = [0u8; NvlEscapeHeader::SIZE];
        nvl.encode(&mut raw_nvl).unwrap();
        assert_eq!(NvlEscapeHeader::decode(&raw_nvl).unwrap(), nvl);

        assert_eq!(size_of::<NvAdminIoctlHeader>(), 12);
        let adm = NvAdminIoctlHeader {
            adapter_id: 1,
            flags: 0,
            escape_size: 0x50,
        };
        let mut raw_adm = [0u8; NvAdminIoctlHeader::SIZE];
        adm.encode(&mut raw_adm).unwrap();
        assert_eq!(NvAdminIoctlHeader::decode(&raw_adm).unwrap(), adm);

        assert_eq!(size_of::<EscapeHeader>(), 16);
        let hdr = EscapeHeader {
            magic: NVWIN_ESCAPE_MAGIC,
            op: NativeEscapeOp::QueryChipIdentity as u32,
            payload_size: 0,
            status: 0,
        };
        let mut raw = [0u8; EscapeHeader::SIZE];
        hdr.encode(&mut raw).unwrap();
        assert_eq!(EscapeHeader::decode(&raw).unwrap(), hdr);
    }

    #[test]
    fn wave5_rm_0500_and_kmd_adapter_info_layouts_and_roundtrips() {
        assert_eq!(size_of::<KmdAdapterInfo>(), 0x90);
        assert_eq!(offset_of!(KmdAdapterInfo, driver_version_num), 0x00);
        assert_eq!(offset_of!(KmdAdapterInfo, branch_name), 0x10);
        assert_eq!(offset_of!(KmdAdapterInfo, adapter_name), 0x50);
        assert_eq!(size_of::<KmdVramMemoryInfo>(), 0x24);
        assert_eq!(offset_of!(KmdVramMemoryInfo, total_vram_kb), 0x00);
        assert_eq!(offset_of!(KmdVramMemoryInfo, usable_vram_kb), 0x04);
        assert_eq!(offset_of!(KmdVramMemoryInfo, free_vram_kb), 0x08);
        assert_eq!(offset_of!(KmdVramMemoryInfo, shared_sysmem_kb), 0x10);
        assert_eq!(size_of::<NvAdminEnumAdapters>(), 0x88);
        assert_eq!(offset_of!(NvAdminEnumAdapters, mode), 0x00);
        assert_eq!(offset_of!(NvAdminEnumAdapters, adapter_count), 0x04);
        assert_eq!(offset_of!(NvAdminEnumAdapters, adapter_ids), 0x08);

        assert_eq!(size_of::<RmConfigGet>(), 20);
        assert_eq!(offset_of!(RmConfigGet, value), 0x0c);
        assert_eq!(offset_of!(RmConfigGet, status), 0x10);

        assert_eq!(size_of::<RmVidHeapControl>(), 0xb8);
        assert_eq!(offset_of!(RmVidHeapControl, status), 0x14);
        assert_eq!(offset_of!(RmVidHeapControl, total), 0x18);
        assert_eq!(offset_of!(RmVidHeapControl, free), 0x20);

        assert_eq!(size_of::<RmI2cAccess>(), 32);
        assert_eq!(offset_of!(RmI2cAccess, param_size), 0x08);
        assert_eq!(offset_of!(RmI2cAccess, param_struct_ptr), 0x10);
        assert_eq!(offset_of!(RmI2cAccess, status), 0x18);

        assert_eq!(size_of::<RmMapMemory>(), 56);
        assert_eq!(offset_of!(RmMapMemory, offset), 0x10);
        assert_eq!(offset_of!(RmMapMemory, linear_address), 0x20);
        assert_eq!(offset_of!(RmMapMemory, status), 0x30);

        assert_eq!(size_of::<RmMapMemoryDma>(), 48);
        assert_eq!(offset_of!(RmMapMemoryDma, offset), 0x10);
        assert_eq!(offset_of!(RmMapMemoryDma, dma_offset), 0x20);
        assert_eq!(offset_of!(RmMapMemoryDma, status), 0x28);

        assert_eq!(size_of::<RmUnmapMemoryDma>(), 32);
        assert_eq!(offset_of!(RmUnmapMemoryDma, dma_offset), 0x10);
        assert_eq!(offset_of!(RmUnmapMemoryDma, status), 0x18);

        assert_eq!(size_of::<RmAllocContextDma2>(), 56);
        assert_eq!(offset_of!(RmAllocContextDma2, h_memory), 0x18);
        assert_eq!(offset_of!(RmAllocContextDma2, offset), 0x20);
        assert_eq!(offset_of!(RmAllocContextDma2, status), 0x30);

        assert_eq!(size_of::<RmBindContextDma>(), 16);
        assert_eq!(offset_of!(RmBindContextDma, status), 0x0c);

        assert_eq!(size_of::<RmAllocMemory64>(), 64);
        assert_eq!(offset_of!(RmAllocMemory64, p_memory), 0x18);
        assert_eq!(offset_of!(RmAllocMemory64, limit), 0x20);
        assert_eq!(offset_of!(RmAllocMemory64, status), 0x38);

        assert_eq!(size_of::<RmAllocInlineHeader>(), 24);
        assert_eq!(offset_of!(RmAllocInlineHeader, params_size), 0x10);
        assert_eq!(offset_of!(RmAllocInlineHeader, status), 0x14);

        assert_eq!(size_of::<RmControlInlineHeader>(), 20);
        assert_eq!(offset_of!(RmControlInlineHeader, params_size), 0x0c);
        assert_eq!(offset_of!(RmControlInlineHeader, status), 0x10);

        // Roundtrip spot checks
        let dma = RmMapMemoryDma {
            h_client: 1,
            h_device: 2,
            h_dma: 3,
            h_memory: 4,
            offset: 0x1000,
            length: 0x2000,
            dma_offset: 0x1_0000_0000,
            status: 0,
            flags: 0x10,
        };
        let mut b48 = [0u8; RmMapMemoryDma::SIZE];
        dma.encode(&mut b48).unwrap();
        assert_eq!(RmMapMemoryDma::decode(&b48).unwrap(), dma);

        let inline_ctrl = RmControlInlineHeader {
            h_client: 0xc1d0_0001,
            h_object: 0x2080_0001,
            cmd: 0x2080_0102,
            params_size: 16,
            status: 0,
        };
        let mut b20 = [0u8; RmControlInlineHeader::SIZE];
        inline_ctrl.encode(&mut b20).unwrap();
        assert_eq!(RmControlInlineHeader::decode(&b20).unwrap(), inline_ctrl);
    }

    #[test]
    fn wave10_kmd_and_common_escape_layouts_and_roundtrips() {
        assert_eq!(size_of::<KmdDriverVersion>(), 0x24);
        assert_eq!(offset_of!(KmdDriverVersion, branch_major), 0x00);
        assert_eq!(offset_of!(KmdDriverVersion, driver_string), 0x10);
        let ver = KmdDriverVersion {
            branch_major: 621,
            branch_minor: 47,
            wddm_version: 0x3300,
            flags: 1,
            driver_string: *b"621.47\0\0\0\0\0\0\0\0\0\0\0\0\0\0",
        };
        let mut raw_v = [0u8; KmdDriverVersion::SIZE];
        ver.encode(&mut raw_v).unwrap();
        assert_eq!(KmdDriverVersion::decode(&raw_v).unwrap(), ver);

        assert_eq!(size_of::<KmdNvmlTelemetry>(), 0x48);
        assert_eq!(offset_of!(KmdNvmlTelemetry, temp_c), 0x00);
        assert_eq!(offset_of!(KmdNvmlTelemetry, power_mw), 0x04);
        assert_eq!(offset_of!(KmdNvmlTelemetry, fan_pct), 0x08);
        assert_eq!(offset_of!(KmdNvmlTelemetry, sm_clock_mhz), 0x0c);
        let tel = KmdNvmlTelemetry {
            temp_c: 38,
            power_mw: 42_000,
            fan_pct: 30,
            sm_clock_mhz: 2407,
            mem_clock_mhz: 14000,
            power_limit_mw: 575_000,
            pcie_gen: 5,
            pcie_width: 16,
            vram_used_mb: 512,
            vram_total_mb: 32768,
            pstate: 0,
            ecc_errors: 0,
            reserved: [0; 6],
        };
        let mut raw_t = [0u8; KmdNvmlTelemetry::SIZE];
        tel.encode(&mut raw_t).unwrap();
        assert_eq!(KmdNvmlTelemetry::decode(&raw_t).unwrap(), tel);

        assert_eq!(size_of::<KmdNvmlUtilization>(), 0x20);
        let util = KmdNvmlUtilization {
            gpu_pct: 12,
            mem_pct: 8,
            enc_pct: 0,
            dec_pct: 0,
            nvenc_sessions_max: 0xFFFF,
            status: 0,
            reserved: [0; 2],
        };
        let mut raw_u = [0u8; KmdNvmlUtilization::SIZE];
        util.encode(&mut raw_u).unwrap();
        assert_eq!(KmdNvmlUtilization::decode(&raw_u).unwrap(), util);

        assert_eq!(size_of::<KmdCudaSyncObj>(), 0x18);
        assert_eq!(size_of::<KmdCudaP2pCaps>(), 0x08);
        assert_eq!(size_of::<CommonProcessAdapterInfo>(), 0xac);
    }

    #[test]
    fn wave12_umd_private_data_and_query_adapter_info_codecs() {
        assert_eq!(size_of::<UmdPrivateAllocData>(), 0x28);
        let a = UmdPrivateAllocData {
            magic: NVL_ESC_SIGNATURE,
            umd_kind: UmdClientKind::Direct3D12 as u32,
            size_bytes: 0x10_0000,
            width: 3840,
            height: 2160,
            pitch: 15360,
            format: 28,
            flags: 0x3,
            prefer_vram: 1,
        };
        let mut raw_a = [0u8; UmdPrivateAllocData::SIZE];
        a.encode(&mut raw_a).unwrap();
        assert_eq!(UmdPrivateAllocData::decode(&raw_a).unwrap(), a);

        assert_eq!(size_of::<QueryGpuMmuCaps>(), 0x18);
        let mmu = QueryGpuMmuCaps {
            flags: 0x11,
            page_table_update_mode: 0,
            va_bit_count: 48,
            leaf_page_table_size_64k: 0x1000,
            page_table_level_count: 4,
            legacy_behaviors: 0,
        };
        let mut raw_m = [0u8; QueryGpuMmuCaps::SIZE];
        mmu.encode(&mut raw_m).unwrap();
        assert_eq!(QueryGpuMmuCaps::decode(&raw_m).unwrap(), mmu);
    }

    #[test]
    fn wave16_wddm24_qai_and_client_signatures() {
        assert!(is_supported_dxgk_interface_version(
            DXGKDDI_INTERFACE_VERSION_WDDM2_4
        ));
        assert_eq!(
            QueryAdapterInfoType::from_raw(19),
            Some(QueryAdapterInfoType::QueryColorimetryOverrides)
        );
        assert_eq!(
            QueryAdapterInfoType::from_raw(24),
            Some(QueryAdapterInfoType::NodePerfData)
        );
        assert_eq!(
            QueryAdapterInfoType::from_raw(25),
            Some(QueryAdapterInfoType::AdapterPerfData)
        );
        assert_eq!(
            QueryAdapterInfoType::from_raw(26),
            Some(QueryAdapterInfoType::AdapterPerfDataCaps)
        );
        for sig in [NVL_ESC_CLIENT_SIGNATURE, 0x4E56_4458, 0x4E56_474C] {
            let h = NvlEscapeHeader {
                signature: NVL_ESC_SIGNATURE,
                version: NVL_ESC_VERSION_1_2,
                size: 0x45,
                client_signature: sig,
                escape_id: esc_id::KMD_CUDA_QUERY_UVA_RANGE,
                reserved0: [0; 3],
                context_id: 0,
                reserved1: [0; 3],
            };
            assert!(h.is_valid_signature());
        }
    }
}

/// User-mode driver client family tagging `CreateAllocation` / `CreateContext` private driver data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum UmdClientKind {
    Direct3D9 = 1,
    Direct3D11 = 2,
    Direct3D12 = 3,
    Vulkan = 4,
    OpenGl = 5,
    Cuda = 6,
    Nvenc = 7,
}

/// Clean-room UMD `CreateAllocation` private driver data codec (`0x28` B).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct UmdPrivateAllocData {
    pub magic: u32,
    pub umd_kind: u32,
    pub size_bytes: u64,
    pub width: u32,
    pub height: u32,
    pub pitch: u32,
    pub format: u32,
    pub flags: u32,
    pub prefer_vram: u32,
}

impl Wire for UmdPrivateAllocData {
    const SIZE: usize = 0x28;

    fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        check(bytes, Self::SIZE)?;
        let rd = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        Ok(Self {
            magic: rd(0x00),
            umd_kind: rd(0x04),
            size_bytes: u64::from_le_bytes(bytes[0x08..0x10].try_into().unwrap()),
            width: rd(0x10),
            height: rd(0x14),
            pitch: rd(0x18),
            format: rd(0x1c),
            flags: rd(0x20),
            prefer_vram: rd(0x24),
        })
    }

    fn encode(&self, bytes: &mut [u8]) -> Result<(), WireError> {
        check(bytes, Self::SIZE)?;
        bytes[0x00..0x04].copy_from_slice(&self.magic.to_le_bytes());
        bytes[0x04..0x08].copy_from_slice(&self.umd_kind.to_le_bytes());
        bytes[0x08..0x10].copy_from_slice(&self.size_bytes.to_le_bytes());
        bytes[0x10..0x14].copy_from_slice(&self.width.to_le_bytes());
        bytes[0x14..0x18].copy_from_slice(&self.height.to_le_bytes());
        bytes[0x18..0x1c].copy_from_slice(&self.pitch.to_le_bytes());
        bytes[0x1c..0x20].copy_from_slice(&self.format.to_le_bytes());
        bytes[0x20..0x24].copy_from_slice(&self.flags.to_le_bytes());
        bytes[0x24..0x28].copy_from_slice(&self.prefer_vram.to_le_bytes());
        Ok(())
    }
}

/// Exact WDK `DXGK_GPUMMUCAPS` (`DXGKQAITYPE_GPUMMUCAPS = 13`, `0x18` B).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct QueryGpuMmuCaps {
    /// `+0x00`: `ReadOnlyMemorySupported (0x1) | CacheCoherentMemorySupported (0x10)`
    pub flags: u32,
    /// `+0x04`: `DXGK_PAGETABLEUPDATEMODE` (`0` = `CPU_VIRTUAL`)
    pub page_table_update_mode: u32,
    /// `+0x08`: `VirtualAddressBitCount` (`48` for 4-level 4 KiB paging)
    pub va_bit_count: u32,
    /// `+0x0c`: `LeafPageTableSizeFor64KPagesInBytes` (`0x1000`)
    pub leaf_page_table_size_64k: u32,
    /// `+0x10`: `PageTableLevelCount` (`4`)
    pub page_table_level_count: u32,
    /// `+0x14`: `LegacyBehaviors`
    pub legacy_behaviors: u32,
}

impl Wire for QueryGpuMmuCaps {
    const SIZE: usize = 0x18;

    fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        check(bytes, Self::SIZE)?;
        let rd = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        Ok(Self {
            flags: rd(0x00),
            page_table_update_mode: rd(0x04),
            va_bit_count: rd(0x08),
            leaf_page_table_size_64k: rd(0x0c),
            page_table_level_count: rd(0x10),
            legacy_behaviors: rd(0x14),
        })
    }

    fn encode(&self, bytes: &mut [u8]) -> Result<(), WireError> {
        check(bytes, Self::SIZE)?;
        let vals = [
            self.flags,
            self.page_table_update_mode,
            self.va_bit_count,
            self.leaf_page_table_size_64k,
            self.page_table_level_count,
            self.legacy_behaviors,
        ];
        for (i, v) in vals.iter().enumerate() {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        Ok(())
    }
}

/// `0x01000012` (`KMD_GET_DRIVER_VERSION`, `0x54` total = `0x30` hdr + `0x24` payload).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct KmdDriverVersion {
    pub branch_major: u32,
    pub branch_minor: u32,
    pub wddm_version: u32,
    pub flags: u32,
    pub driver_string: [u8; 20],
}

impl Wire for KmdDriverVersion {
    const SIZE: usize = 0x24;

    fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        check(bytes, Self::SIZE)?;
        let mut s = [0u8; 20];
        s.copy_from_slice(&bytes[0x10..0x24]);
        Ok(Self {
            branch_major: u32::from_le_bytes(bytes[0x00..0x04].try_into().unwrap()),
            branch_minor: u32::from_le_bytes(bytes[0x04..0x08].try_into().unwrap()),
            wddm_version: u32::from_le_bytes(bytes[0x08..0x0c].try_into().unwrap()),
            flags: u32::from_le_bytes(bytes[0x0c..0x10].try_into().unwrap()),
            driver_string: s,
        })
    }

    fn encode(&self, bytes: &mut [u8]) -> Result<(), WireError> {
        check(bytes, Self::SIZE)?;
        bytes[0x00..0x04].copy_from_slice(&self.branch_major.to_le_bytes());
        bytes[0x04..0x08].copy_from_slice(&self.branch_minor.to_le_bytes());
        bytes[0x08..0x0c].copy_from_slice(&self.wddm_version.to_le_bytes());
        bytes[0x0c..0x10].copy_from_slice(&self.flags.to_le_bytes());
        bytes[0x10..0x24].copy_from_slice(&self.driver_string);
        Ok(())
    }
}

/// `0x01000146` (`KMD_CUDA_ALLOC_SYNC_OBJ`, `0x48` total = `0x30` hdr + `0x18` payload).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct KmdCudaSyncObj {
    pub sync_handle: u32,
    pub flags: u32,
    pub fence_gpu_va: u64,
    pub initial_value: u64,
}

impl Wire for KmdCudaSyncObj {
    const SIZE: usize = 0x18;

    fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        check(bytes, Self::SIZE)?;
        Ok(Self {
            sync_handle: u32::from_le_bytes(bytes[0x00..0x04].try_into().unwrap()),
            flags: u32::from_le_bytes(bytes[0x04..0x08].try_into().unwrap()),
            fence_gpu_va: u64::from_le_bytes(bytes[0x08..0x10].try_into().unwrap()),
            initial_value: u64::from_le_bytes(bytes[0x10..0x18].try_into().unwrap()),
        })
    }

    fn encode(&self, bytes: &mut [u8]) -> Result<(), WireError> {
        check(bytes, Self::SIZE)?;
        bytes[0x00..0x04].copy_from_slice(&self.sync_handle.to_le_bytes());
        bytes[0x04..0x08].copy_from_slice(&self.flags.to_le_bytes());
        bytes[0x08..0x10].copy_from_slice(&self.fence_gpu_va.to_le_bytes());
        bytes[0x10..0x18].copy_from_slice(&self.initial_value.to_le_bytes());
        Ok(())
    }
}

/// `0x0100016b` (`KMD_CUDA_GET_P2P_CAPS`, `0x38` total = `0x30` hdr + `0x08` payload).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct KmdCudaP2pCaps {
    pub peer_gpu_id: u32,
    pub p2p_caps_mask: u32,
}

impl Wire for KmdCudaP2pCaps {
    const SIZE: usize = 0x08;

    fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        check(bytes, Self::SIZE)?;
        Ok(Self {
            peer_gpu_id: u32::from_le_bytes(bytes[0x00..0x04].try_into().unwrap()),
            p2p_caps_mask: u32::from_le_bytes(bytes[0x04..0x08].try_into().unwrap()),
        })
    }

    fn encode(&self, bytes: &mut [u8]) -> Result<(), WireError> {
        check(bytes, Self::SIZE)?;
        bytes[0x00..0x04].copy_from_slice(&self.peer_gpu_id.to_le_bytes());
        bytes[0x04..0x08].copy_from_slice(&self.p2p_caps_mask.to_le_bytes());
        Ok(())
    }
}

/// `0x01000177` (`KMD_NVML_GET_TELEMETRY`, `0x78` total = `0x30` hdr + `0x48` payload).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct KmdNvmlTelemetry {
    pub temp_c: u32,
    pub power_mw: u32,
    pub fan_pct: u32,
    pub sm_clock_mhz: u32,
    pub mem_clock_mhz: u32,
    pub power_limit_mw: u32,
    pub pcie_gen: u32,
    pub pcie_width: u32,
    pub vram_used_mb: u32,
    pub vram_total_mb: u32,
    pub pstate: u32,
    pub ecc_errors: u32,
    pub reserved: [u32; 6],
}

impl Wire for KmdNvmlTelemetry {
    const SIZE: usize = 0x48;

    fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        check(bytes, Self::SIZE)?;
        let rd = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        Ok(Self {
            temp_c: rd(0x00),
            power_mw: rd(0x04),
            fan_pct: rd(0x08),
            sm_clock_mhz: rd(0x0c),
            mem_clock_mhz: rd(0x10),
            power_limit_mw: rd(0x14),
            pcie_gen: rd(0x18),
            pcie_width: rd(0x1c),
            vram_used_mb: rd(0x20),
            vram_total_mb: rd(0x24),
            pstate: rd(0x28),
            ecc_errors: rd(0x2c),
            reserved: [rd(0x30), rd(0x34), rd(0x38), rd(0x3c), rd(0x40), rd(0x44)],
        })
    }

    fn encode(&self, bytes: &mut [u8]) -> Result<(), WireError> {
        check(bytes, Self::SIZE)?;
        let vals = [
            self.temp_c,
            self.power_mw,
            self.fan_pct,
            self.sm_clock_mhz,
            self.mem_clock_mhz,
            self.power_limit_mw,
            self.pcie_gen,
            self.pcie_width,
            self.vram_used_mb,
            self.vram_total_mb,
            self.pstate,
            self.ecc_errors,
            self.reserved[0],
            self.reserved[1],
            self.reserved[2],
            self.reserved[3],
            self.reserved[4],
            self.reserved[5],
        ];
        for (i, v) in vals.iter().enumerate() {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        Ok(())
    }
}

/// `0x0100017b` (`KMD_NVML_GET_UTILIZATION`, `0x50` total = `0x30` hdr + `0x20` payload).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct KmdNvmlUtilization {
    pub gpu_pct: u32,
    pub mem_pct: u32,
    pub enc_pct: u32,
    pub dec_pct: u32,
    pub nvenc_sessions_max: u32,
    pub status: u32,
    pub reserved: [u32; 2],
}

impl Wire for KmdNvmlUtilization {
    const SIZE: usize = 0x20;

    fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        check(bytes, Self::SIZE)?;
        let rd = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        Ok(Self {
            gpu_pct: rd(0x00),
            mem_pct: rd(0x04),
            enc_pct: rd(0x08),
            dec_pct: rd(0x0c),
            nvenc_sessions_max: rd(0x10),
            status: rd(0x14),
            reserved: [rd(0x18), rd(0x1c)],
        })
    }

    fn encode(&self, bytes: &mut [u8]) -> Result<(), WireError> {
        check(bytes, Self::SIZE)?;
        let vals = [
            self.gpu_pct,
            self.mem_pct,
            self.enc_pct,
            self.dec_pct,
            self.nvenc_sessions_max,
            self.status,
            self.reserved[0],
            self.reserved[1],
        ];
        for (i, v) in vals.iter().enumerate() {
            bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        Ok(())
    }
}

/// `0x02000026` (`COMMON_GET_PROCESS_ADAPTER_INFO`, `0xdc` total = `0x30` hdr + `0xac` payload).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct CommonProcessAdapterInfo {
    pub adapter_id: u32,
    pub gpu_id: u32,
    pub chip_id: u32,
    pub wddm_version: u32,
    pub flags: u32,
    pub reserved: [u32; 38],
}

impl Wire for CommonProcessAdapterInfo {
    const SIZE: usize = 0xac;

    fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        check(bytes, Self::SIZE)?;
        let rd = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let mut reserved = [0u32; 38];
        for (i, slot) in reserved.iter_mut().enumerate() {
            *slot = rd(0x14 + i * 4);
        }
        Ok(Self {
            adapter_id: rd(0x00),
            gpu_id: rd(0x04),
            chip_id: rd(0x08),
            wddm_version: rd(0x0c),
            flags: rd(0x10),
            reserved,
        })
    }

    fn encode(&self, bytes: &mut [u8]) -> Result<(), WireError> {
        check(bytes, Self::SIZE)?;
        bytes[0x00..0x04].copy_from_slice(&self.adapter_id.to_le_bytes());
        bytes[0x04..0x08].copy_from_slice(&self.gpu_id.to_le_bytes());
        bytes[0x08..0x0c].copy_from_slice(&self.chip_id.to_le_bytes());
        bytes[0x0c..0x10].copy_from_slice(&self.wddm_version.to_le_bytes());
        bytes[0x10..0x14].copy_from_slice(&self.flags.to_le_bytes());
        for (i, v) in self.reserved.iter().enumerate() {
            bytes[0x14 + i * 4..0x18 + i * 4].copy_from_slice(&v.to_le_bytes());
        }
        Ok(())
    }
}
