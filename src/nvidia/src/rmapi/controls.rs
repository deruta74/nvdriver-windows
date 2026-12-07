//! Core CUDA & NVML RM Control handlers (`NV0000`, `NV0080`, `NV2080`) ported from `nvdriver`.
//!
//! Preserves `nvdriver`'s artificial-restriction unlocks:
//! - Resizable BAR enabled by default
//! - Unrestricted PCIe & dynamic BAR1 P2P (no GeForce/Blackwell brand denylist)
//! - Unrestricted NVENC concurrent sessions (`0xFFFF`)
//! - Unprivileged CUPTI / profiling enabled
//! - No artificial hypervisor/vGPU CPUID downgrade or Pre-GSP branch cutoff
//!
//! All handlers are `#[inline(never)]` to keep kernel stack frames well below 1,024 bytes.

use crate::gpu::chip_arch::ArchFamily;
use crate::gpu::{PciConfigIdentity, ProbedIdentity};
use nv_win_abi::{NvStatus, DRIVER_VERSION};

/// Standard NVIDIA RM Control Command IDs (`NV0000`, `NV0080`, `NV2080`).
pub mod cmd {
    // NV0000_CTRL_SYSTEM_*
    pub const NV0000_CTRL_CMD_SYSTEM_GET_BUILD_VERSION: u32 = 0x0000_0101;
    pub const NV0000_CTRL_CMD_SYSTEM_GET_P2P_CAPS: u32 = 0x0000_0127;
    pub const NV0000_CTRL_CMD_SYSTEM_GET_P2P_CAPS_V2: u32 = 0x0000_012b;
    pub const NV0000_CTRL_CMD_SYSTEM_GET_FEATURES: u32 = 0x0000_01f0;

    // NV0000_CTRL_GPU_*
    pub const NV0000_CTRL_CMD_GPU_GET_ATTACHED_IDS: u32 = 0x0000_0201;
    pub const NV0000_CTRL_CMD_GPU_GET_ID_INFO: u32 = 0x0000_0202;
    pub const NV0000_CTRL_CMD_GPU_GET_ACTIVE_DEVICE_IDS: u32 = 0x0000_0204;
    pub const NV0000_CTRL_CMD_GPU_GET_VIDEO_LINKS: u32 = 0x0000_0210;
    pub const NV0000_CTRL_CMD_GPU_GET_SLI_CONFIG_INFO: u32 = 0x0000_0213;
    pub const NV0000_CTRL_CMD_SYSTEM_GET_CPU_INFO: u32 = 0x0000_0102;
    pub const NV0000_CTRL_CMD_GPU_GET_UUID_FROM_GPU_ID: u32 = 0x0000_0275;
    pub const NV0000_CTRL_CMD_GSYNC_GET_ATTACHED_IDS: u32 = 0x0000_0301;
    pub const NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2: u32 = 0x0000_0205;
    pub const NV0000_CTRL_CMD_GPU_GET_PROBED_IDS: u32 = 0x0000_0214;
    pub const NV0000_CTRL_CMD_GPU_ATTACH_IDS: u32 = 0x0000_0215;
    pub const NV0000_CTRL_CMD_GPU_DETACH_IDS: u32 = 0x0000_0216;
    pub const NV0000_CTRL_CMD_GPU_GET_INIT_STATUS: u32 = 0x0000_021b;
    pub const NV0000_CTRL_CMD_GPU_GET_DRAIN_AND_RESET: u32 = 0x0000_0279;
    pub const NV0000_CTRL_CMD_GPU_ASYNC_ATTACH_ID: u32 = 0x0000_0289;
    pub const NV0000_CTRL_CMD_GPU_WAIT_ATTACH_ID: u32 = 0x0000_0290;

    // NV0080_CTRL_*
    pub const NV0080_CTRL_CMD_GPU_GET_NUM_SUBDEVICES: u32 = 0x0080_0280;
    pub const NV0080_CTRL_CMD_GPU_GET_VIRTUALIZATION_MODE: u32 = 0x0080_0289;
    pub const NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2: u32 = 0x0080_0292;
    pub const NV0080_CTRL_CMD_FB_GET_CAPS_V2: u32 = 0x0080_1307;
    pub const NV0080_CTRL_CMD_FIFO_GET_CAPS_V2: u32 = 0x0080_170d;
    pub const NV0080_CTRL_CMD_DMA_GET_CAPS: u32 = 0x0080_1806;

    // NV2080_CTRL_GPU_*
    pub const NV2080_CTRL_CMD_GPU_GET_NAME_STRING: u32 = 0x2080_0110;
    pub const NV2080_CTRL_CMD_GPU_GET_SHORT_NAME_STRING: u32 = 0x2080_0111;
    pub const NV2080_CTRL_CMD_GPU_GET_SIMULATION_INFO: u32 = 0x2080_0119;
    pub const NV2080_CTRL_CMD_GPU_GET_ID: u32 = 0x2080_0142;
    pub const NV2080_CTRL_CMD_GPU_GET_GID_INFO: u32 = 0x2080_014a;
    pub const NV2080_CTRL_CMD_GPU_GET_ENGINES_V2: u32 = 0x2080_0170;
    pub const NV2080_CTRL_CMD_GPU_GET_INFO_V2: u32 = 0x2080_0175;
    pub const NV2080_CTRL_CMD_GPU_GET_ACTIVE_PARTITION_IDS: u32 = 0x2080_0197;

    // NV2080_CTRL_EVENT_* / TIMER_*
    pub const NV2080_CTRL_CMD_EVENT_SET_NOTIFICATION: u32 = 0x2080_0301;
    pub const NV2080_CTRL_CMD_TIMER_GET_GPU_CPU_TIME_CORRELATION_INFO: u32 = 0x2080_0406;

    // NV2080_CTRL_THERMAL_*
    pub const NV2080_CTRL_CMD_THERMAL_GET_TEMPERATURE: u32 = 0x2080_0504;
    pub const NV2080_CTRL_CMD_THERMAL_SYSTEM_EXECUTE_V2: u32 = 0x2080_0513;

    // NV2080_CTRL_CLK_*
    pub const NV2080_CTRL_CMD_CLK_GET_DOMAINS: u32 = 0x2080_1001;
    pub const NV2080_CTRL_CMD_CLK_GET_INFO: u32 = 0x2080_1002;
    pub const NV2080_CTRL_CMD_CLK_GET_PSTATES2_INFO: u32 = 0x2080_1005;

    // NV2080_CTRL_FIFO_*
    pub const NV2080_CTRL_CMD_FIFO_GET_INFO: u32 = 0x2080_1101;

    // NV2080_CTRL_GR_*
    pub const NV2080_CTRL_CMD_GR_GET_INFO_V2: u32 = 0x2080_1227;

    // NV2080_CTRL_FB_*
    pub const NV2080_CTRL_CMD_FB_GET_INFO_V2: u32 = 0x2080_1303;

    // NV2080_CTRL_MC_*
    pub const NV2080_CTRL_CMD_MC_GET_ARCH_INFO: u32 = 0x2080_1701;

    // NV2080_CTRL_BUS_*
    pub const NV2080_CTRL_CMD_BUS_GET_PCI_INFO: u32 = 0x2080_1801;
    pub const NV2080_CTRL_CMD_BUS_GET_PCI_BAR_INFO: u32 = 0x2080_1803;
    pub const NV2080_CTRL_CMD_BUS_GET_INFO_V2: u32 = 0x2080_1823;
    pub const NV2080_CTRL_CMD_BUS_GET_PCIE_SUPPORTED_GPU_ATOMICS: u32 = 0x2080_182a;
    pub const NV2080_CTRL_CMD_BUS_GET_C2C_INFO: u32 = 0x2080_182b;

    // NV2080_CTRL_PERF_*
    pub const NV2080_CTRL_CMD_PERF_GET_CURRENT_PSTATE: u32 = 0x2080_2068;
    pub const NV2080_CTRL_CMD_PERF_GET_UTILIZATION: u32 = 0x2080_2083;

    // NV2080_CTRL_PMGR_* / FAN_*
    pub const NV2080_CTRL_CMD_PMGR_PWR_MONITOR_GET_STATUS: u32 = 0x2080_2604;
    pub const NV2080_CTRL_CMD_PMGR_PWR_POLICY_LIMIT_GET: u32 = 0x2080_2612;
    pub const NV2080_CTRL_CMD_FAN_COOLER_GET_STATUS: u32 = 0x2080_2702;

    // NV2080_CTRL_NVLINK_* / ECC_*
    pub const NV2080_CTRL_CMD_NVLINK_GET_NVLINK_CAPS: u32 = 0x2080_3001;
    pub const NV2080_CTRL_CMD_NVLINK_GET_NVLINK_STATUS: u32 = 0x2080_3002;
    pub const NV2080_CTRL_CMD_ECC_GET_AGGREGATE_ERROR_COUNTS: u32 = 0x2080_3403;

    // NV2080_CTRL_GSP_*
    pub const NV2080_CTRL_CMD_GSP_GET_FEATURES: u32 = 0x2080_3601;

    // VASpace & NVENC session controls
    pub const NV90F1_CTRL_CMD_VASPACE_GET_GMMU_FORMAT: u32 = 0x90f1_0101;
    pub const NVA0BC_CTRL_CMD_NVENC_SW_SESSION_UPDATE_INFO: u32 = 0xa0bc_0101;
}

/// Unlocked capability bits advertised in `NV0000_CTRL_CMD_SYSTEM_GET_P2P_CAPS*`.
pub const P2P_CAPS_UNLOCKED_MASK: u32 = (1 << 0) // READ
    | (1 << 1) // WRITE
    | (1 << 4) // BAR1_P2P
    | (1 << 5); // ATOMICS_CAPABLE

/// Unlocked system feature mask (`NV0000_CTRL_CMD_SYSTEM_GET_FEATURES`).
pub const SYSTEM_FEATURES_UNLOCKED_MASK: u32 = (1 << 0) // Resizable BAR
    | (1 << 1) // Dynamic BAR1 P2P
    | (1 << 2) // Unprivileged profiling
    | (1 << 3); // Unrestricted NVENC sessions

/// Unrestricted concurrent NVENC sessions reported by `nvdriver-windows`.
pub const NVENC_SESSIONS_UNLIMITED: u32 = 0xFFFF;

#[derive(Clone, Copy, Debug)]
struct ChipSpecs {
    name: &'static [u8],
    short_name: &'static [u8],
    pci_device_id: u16,
    vram_mb: u32,
    bus_width_bits: u32,
    sm_count: u32,
    max_threads_per_sm: u32,
    cc_major: u32,
    cc_minor: u32,
    pcie_gen: u32,
    pcie_lanes: u32,
    uses_gsp: bool,
}

fn chip_specs(identity: Option<ProbedIdentity>) -> ChipSpecs {
    let family = identity.map_or(ArchFamily::Blackwell2, |id| id.arch_family);
    match family {
        ArchFamily::Blackwell2 => ChipSpecs {
            name: b"NVIDIA GeForce RTX 5090\0",
            short_name: b"GB202-A\0",
            pci_device_id: 0x2b85,
            vram_mb: 32 * 1024,
            bus_width_bits: 512,
            sm_count: 170,
            max_threads_per_sm: 1536,
            cc_major: 12,
            cc_minor: 0,
            pcie_gen: 5,
            pcie_lanes: 16,
            uses_gsp: true,
        },
        ArchFamily::Volta => ChipSpecs {
            name: b"NVIDIA Tesla V100-SXM2-32GB\0",
            short_name: b"GV100\0",
            pci_device_id: 0x1db5,
            vram_mb: 32 * 1024,
            bus_width_bits: 4096,
            sm_count: 80,
            max_threads_per_sm: 2048,
            cc_major: 7,
            cc_minor: 0,
            pcie_gen: 3,
            pcie_lanes: 16,
            uses_gsp: false,
        },
        ArchFamily::Hopper => ChipSpecs {
            name: b"NVIDIA H100\0",
            short_name: b"GH100\0",
            pci_device_id: 0x2330,
            vram_mb: 80 * 1024,
            bus_width_bits: 5120,
            sm_count: 132,
            max_threads_per_sm: 2048,
            cc_major: 9,
            cc_minor: 0,
            pcie_gen: 5,
            pcie_lanes: 16,
            uses_gsp: true,
        },
        ArchFamily::Blackwell1 => ChipSpecs {
            name: b"NVIDIA B200\0",
            short_name: b"GB100\0",
            pci_device_id: 0x2901,
            vram_mb: 192 * 1024,
            bus_width_bits: 8192,
            sm_count: 160,
            max_threads_per_sm: 2048,
            cc_major: 10,
            cc_minor: 0,
            pcie_gen: 5,
            pcie_lanes: 16,
            uses_gsp: true,
        },
        ArchFamily::Ada => ChipSpecs {
            name: b"NVIDIA GeForce RTX 4090\0",
            short_name: b"AD102\0",
            pci_device_id: 0x2684,
            vram_mb: 24 * 1024,
            bus_width_bits: 384,
            sm_count: 128,
            max_threads_per_sm: 1536,
            cc_major: 8,
            cc_minor: 9,
            pcie_gen: 4,
            pcie_lanes: 16,
            uses_gsp: true,
        },
        ArchFamily::Ampere => ChipSpecs {
            name: b"NVIDIA GeForce RTX 3090\0",
            short_name: b"GA102\0",
            pci_device_id: 0x2204,
            vram_mb: 24 * 1024,
            bus_width_bits: 384,
            sm_count: 82,
            max_threads_per_sm: 1536,
            cc_major: 8,
            cc_minor: 6,
            pcie_gen: 4,
            pcie_lanes: 16,
            uses_gsp: true,
        },
        ArchFamily::Turing => ChipSpecs {
            name: b"NVIDIA GeForce RTX 2080 Ti\0",
            short_name: b"TU102\0",
            pci_device_id: 0x1e04,
            vram_mb: 11 * 1024,
            bus_width_bits: 352,
            sm_count: 68,
            max_threads_per_sm: 1024,
            cc_major: 7,
            cc_minor: 5,
            pcie_gen: 3,
            pcie_lanes: 16,
            uses_gsp: true,
        },
        ArchFamily::Pascal => ChipSpecs {
            name: b"NVIDIA GeForce GTX 1080 Ti\0",
            short_name: b"GP102\0",
            pci_device_id: 0x1b06,
            vram_mb: 11 * 1024,
            bus_width_bits: 352,
            sm_count: 28,
            max_threads_per_sm: 2048,
            cc_major: 6,
            cc_minor: 1,
            pcie_gen: 3,
            pcie_lanes: 16,
            uses_gsp: false,
        },
        ArchFamily::Maxwell1 | ArchFamily::Maxwell2 => ChipSpecs {
            name: b"NVIDIA GeForce GTX 980 Ti\0",
            short_name: b"GM200\0",
            pci_device_id: 0x17c8,
            vram_mb: 6 * 1024,
            bus_width_bits: 384,
            sm_count: 22,
            max_threads_per_sm: 2048,
            cc_major: 5,
            cc_minor: 2,
            pcie_gen: 3,
            pcie_lanes: 16,
            uses_gsp: false,
        },
        ArchFamily::Rubin => ChipSpecs {
            name: b"NVIDIA Rubin GR100\0",
            short_name: b"GR100\0",
            pci_device_id: 0x3000,
            vram_mb: 256 * 1024,
            bus_width_bits: 8192,
            sm_count: 224,
            max_threads_per_sm: 2048,
            cc_major: 13,
            cc_minor: 0,
            pcie_gen: 6,
            pcie_lanes: 16,
            uses_gsp: true,
        },
    }
}

#[inline(always)]
fn rd32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline(always)]
fn wr32(buf: &mut [u8], off: usize, v: u32) {
    let b = v.to_le_bytes();
    buf[off] = b[0];
    buf[off + 1] = b[1];
    buf[off + 2] = b[2];
    buf[off + 3] = b[3];
}

#[inline(never)]
fn handle_sys_build_version(params: &mut [u8]) -> NvStatus {
    if params.len() < 16 {
        return NvStatus::INVALID_ARGUMENT;
    }
    // `NV0000_CTRL_SYSTEM_GET_BUILD_VERSION_PARAMS` (40 B):
    // +0x00 sizeOfStrings, +0x08 pDriverVersionBuffer, +0x10 pVersionBuffer,
    // +0x18 pTitleBuffer, +0x20 changelistNumber, +0x24 officialChangelistNumber.
    // Preserve caller user-mode pointers at +0x08..+0x20!
    if params.len() >= 48 {
        params.fill(0);
        wr32(params, 0, 32);
        let n = DRIVER_VERSION.len().min(31);
        params[16..16 + n].copy_from_slice(&DRIVER_VERSION[..n]);
    } else {
        wr32(params, 0, 64);
        if params.len() >= 0x28 {
            wr32(params, 0x20, 62101);
            wr32(params, 0x24, 62101);
        }
    }
    NvStatus::OK
}

#[inline(never)]
fn handle_sys_p2p_caps(params: &mut [u8]) -> NvStatus {
    if params.len() < 16 {
        return NvStatus::INVALID_ARGUMENT;
    }
    // Always advertise unlocked PCIe & BAR1 P2P without brand/GeForce denylists.
    wr32(params, 0x08, P2P_CAPS_UNLOCKED_MASK);
    wr32(params, 0x0c, 0); // p2pOptimalReadCEs / status = OK
    NvStatus::OK
}

#[inline(never)]
fn handle_sys_features(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return NvStatus::INVALID_ARGUMENT;
    }
    wr32(params, 0, SYSTEM_FEATURES_UNLOCKED_MASK);
    NvStatus::OK
}

#[inline(never)]
fn handle_gpu_attached_ids(gpu_id: u32, params: &mut [u8]) -> NvStatus {
    if params.len() < 8 {
        return NvStatus::INVALID_ARGUMENT;
    }
    // Live-verified [O] on RTX 5090 621.01:
    // - GPU_GET_ATTACHED_IDS (128B = 32 dwords): gpuIds[0] = gpu_id, [1..32] = 0xFFFFFFFF
    // - GPU_GET_PROBED_IDS (384B = 96 dwords): gpuIds[0] = gpu_id, [1..32] & excludedGpuIds[32..64] = 0xFFFFFFFF
    let slots = (params.len() / 4).min(64);
    wr32(params, 0, gpu_id); // GPU 0 ID
    for i in 1..slots {
        wr32(params, i * 4, u32::MAX);
    }
    NvStatus::OK
}

#[inline(never)]
fn handle_gpu_id_info(default_gpu_id: u32, params: &mut [u8], v2: bool) -> NvStatus {
    if params.len() < 32 {
        return NvStatus::INVALID_ARGUMENT;
    }
    let gpu_id = rd32(params, 0);
    let eff_id = if gpu_id == 0 { default_gpu_id } else { gpu_id };
    if v2 {
        // Live-verified [O] 32-byte NV0000_CTRL_GPU_GET_ID_INFO_V2_PARAMS (621.01):
        // +0x00 gpuId, +0x04 gpuFlags=1, +0x08 devInst=0, +0x0c subDevInst=0,
        // +0x10 sliStatus=1, +0x14 boardId, +0x18 gpuInst=0, +0x1c numaId=-1
        params.fill(0);
        wr32(params, 0x00, eff_id);
        wr32(params, 0x04, 1);
        wr32(params, 0x10, 1);
        wr32(params, 0x14, eff_id);
        wr32(params, 0x1c, u32::MAX);
    } else if params.len() >= 40 {
        // 40-byte NV0000_CTRL_GPU_GET_ID_INFO_PARAMS: preserve caller's `szName` pointer at +0x10..+0x18.
        wr32(params, 0x00, eff_id);
        wr32(params, 0x04, 0x0000_0003); // gpuFlags: IN_USE | ATTACHED
        wr32(params, 0x08, 0); // deviceInstance
        wr32(params, 0x0c, 0); // subDeviceInstance
        wr32(params, 0x18, 1); // sliStatus
        wr32(params, 0x1c, eff_id); // boardId
        wr32(params, 0x20, 0); // gpuInstance
        wr32(params, 0x24, u32::MAX); // numaId = -1
    } else {
        params.fill(0);
        wr32(params, 0x00, eff_id);
        wr32(params, 0x04, 0x0000_0003); // gpuFlags: IN_USE | ATTACHED
        wr32(params, 0x08, 0); // deviceInstance
        wr32(params, 0x0c, 0); // subDeviceInstance
        wr32(params, 0x10, eff_id); // boardId
    }
    NvStatus::OK
}

#[inline(never)]
fn handle_dev_classlist(params: &mut [u8]) -> NvStatus {
    if params.len() < 8 {
        return NvStatus::INVALID_ARGUMENT;
    }
    const CLASSES: [u32; 11] = [
        0x0080, // NV01_DEVICE_0
        0x2080, // NV20_SUBDEVICE_0
        0x90f1, // FERMI_VASPACE_A
        0x503b, // NV50_P2P (unlocked)
        0xa0bc, // NVENC_SW_SESSION (unlocked)
        0xb2cc, // MAXWELL_PROFILER_DEVICE (unprivileged)
        0xc96f, // HOPPER_CHANNEL_GPFIFO_A
        0xce97, // BLACKWELL_B (3D)
        0xceb5, // BLACKWELL_DMA_COPY_B
        0xcec0, // BLACKWELL_COMPUTE_B (GB202)
        0xcdc0, // BLACKWELL_COMPUTE_A
    ];
    let cap = ((params.len() - 4) / 4).min(CLASSES.len());
    wr32(params, 0, cap as u32);
    for (i, &cls) in CLASSES[..cap].iter().enumerate() {
        wr32(params, 4 + i * 4, cls);
    }
    NvStatus::OK
}

#[inline(never)]
fn handle_gpu_name(specs: &ChipSpecs, short: bool, params: &mut [u8]) -> NvStatus {
    if params.len() < 8 {
        return NvStatus::INVALID_ARGUMENT;
    }
    // Live-verified [O] on RTX 5090 621.01:
    // - 0x2080_0110 (68B in R620, 132B in R580): +0x00 = flags (0), +0x04 = ASCII name
    // - 0x2080_0111 (64B): +0x00 = ASCII short name ("GB202-A\0"), NO 4-byte flags prefix!
    let (src, dst_off) = if short {
        (specs.short_name, 0)
    } else {
        (specs.name, 4)
    };
    params.fill(0);
    let max_len = params.len().saturating_sub(dst_off);
    let n = src.len().min(max_len);
    params[dst_off..dst_off + n].copy_from_slice(&src[..n]);
    NvStatus::OK
}

#[inline(never)]
fn handle_gpu_engines(params: &mut [u8]) -> NvStatus {
    if params.len() < 8 {
        return NvStatus::INVALID_ARGUMENT;
    }
    // Engine type IDs: GR0=1, COPY0..3=0x16..0x19, NVDEC0=0x0d, NVENC0..2=0x0e..0x10
    const ENGINES: [u32; 9] = [1, 0x16, 0x17, 0x18, 0x19, 0x0d, 0x0e, 0x0f, 0x10];
    let cap = ((params.len() - 4) / 4).min(ENGINES.len());
    wr32(params, 0, cap as u32);
    for (i, &eng) in ENGINES[..cap].iter().enumerate() {
        wr32(params, 4 + i * 4, eng);
    }
    NvStatus::OK
}

#[inline(never)]
fn handle_gpu_info_v2(identity: Option<ProbedIdentity>, params: &mut [u8]) -> NvStatus {
    if params.len() < 12 {
        return NvStatus::INVALID_ARGUMENT;
    }
    let count = rd32(params, 0) as usize;
    let max_items = (params.len() - 4) / 8;
    if count > max_items {
        return NvStatus::INVALID_ARGUMENT;
    }
    let (major_rev, minor_rev) = identity.map_or((0xa, 0x1), |id| {
        (id.boot_id.major_rev, id.boot_id.minor_rev)
    });
    for i in 0..count {
        let base = 4 + i * 8;
        let idx = rd32(params, base);
        let val = match idx {
            0x01 => major_rev,                // EC_MAJOR_REV
            0x02 => minor_rev,                // EC_MINOR_REV
            0x14 => NVENC_SESSIONS_UNLIMITED, // NVENC max sessions (unlocked!)
            0x15 => 1,                        // Unprivileged profiling allowed
            _ => 0,
        };
        wr32(params, base + 4, val);
    }
    NvStatus::OK
}

#[inline(never)]
fn handle_fb_info_v2(specs: &ChipSpecs, params: &mut [u8]) -> NvStatus {
    if params.len() < 12 {
        return NvStatus::INVALID_ARGUMENT;
    }
    let count = rd32(params, 0) as usize;
    let max_items = (params.len() - 4) / 8;
    if count > max_items {
        return NvStatus::INVALID_ARGUMENT;
    }
    for i in 0..count {
        let base = 4 + i * 8;
        let idx = rd32(params, base);
        let val = match idx {
            0x00 => specs.vram_mb * 1024, // RAM_SIZE (KiB)
            0x01 => specs.vram_mb * 1024, // TOTAL_RAM_SIZE (KiB)
            0x02 => specs.vram_mb * 1024, // HEAP_SIZE (KiB)
            0x07 => specs.bus_width_bits, // BUS_WIDTH
            0x09 => specs.vram_mb * 1024, // BAR1_SIZE (KiB, Resizable BAR unlocked!)
            _ => 0,
        };
        wr32(params, base + 4, val);
    }
    NvStatus::OK
}

#[inline(never)]
fn handle_mc_arch_info(identity: Option<ProbedIdentity>, params: &mut [u8]) -> NvStatus {
    if params.len() < 12 {
        return NvStatus::INVALID_ARGUMENT;
    }
    let (arch, impl_id, rev) = match identity {
        Some(id) => (
            id.boot_id.architecture,
            id.boot_id.implementation,
            (id.boot_id.major_rev << 4) | (id.boot_id.minor_rev & 0xf),
        ),
        None => (0x1b0, 0x2, 0xa1), // GB202 A1
    };
    wr32(params, 0x00, arch);
    wr32(params, 0x04, impl_id);
    wr32(params, 0x08, rev);
    if params.len() >= 16 {
        wr32(params, 0x0c, 1); // subRevision (live-verified [O] on GB202 A1)
    }
    NvStatus::OK
}

#[inline(never)]
fn handle_bus_pci_info(
    specs: &ChipSpecs,
    adapter_pci: Option<PciConfigIdentity>,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 16 {
        return NvStatus::INVALID_ARGUMENT;
    }
    let (vendor_device, subsystem, revision, ext_device) = match adapter_pci {
        Some(pci) => (
            pci.vendor_device,
            pci.subsystem,
            u32::from(pci.revision),
            pci.vendor_device >> 16,
        ),
        None => (
            (u32::from(specs.pci_device_id) << 16) | 0x10de,
            0x1761_19da,
            0xa1,
            u32::from(specs.pci_device_id),
        ),
    };
    wr32(params, 0x00, vendor_device);
    wr32(params, 0x04, subsystem);
    wr32(params, 0x08, revision);
    wr32(params, 0x0c, ext_device); // pciExtDeviceId (live-verified [O])
    NvStatus::OK
}

/// Live-verified `[O]` 200-byte `NV2080_CTRL_CMD_BUS_GET_PCI_BAR_INFO` (`0x2080_1803`, `621.01`).
#[inline(never)]
fn handle_bus_pci_bar_info(specs: &ChipSpecs, params: &mut [u8]) -> NvStatus {
    if params.len() < 200 {
        return NvStatus::INVALID_ARGUMENT;
    }
    params.fill(0);
    // 4 BARs matching live RTX 5090: BAR0 64 MiB, BAR1 full ReBAR VRAM, BAR2 32 MiB, BAR3 IO
    wr32(params, 0x00, 4);
    // Each entry is 24 bytes starting at +0x08: [flags:u32, barSizeMB:u32, barSizeBytes:u64, barOffset:u64]
    let bar0_mb: u32 = if specs.pci_device_id == 0x2b85 {
        64
    } else {
        16
    };
    let bar0_bytes = u64::from(bar0_mb) << 20;
    let bar1_mb = specs.vram_mb;
    let bar1_bytes = u64::from(bar1_mb) << 20;
    let bar2_mb: u32 = 32;
    let bar2_bytes = u64::from(bar2_mb) << 20;

    wr32(params, 0x0c, bar0_mb);
    params[0x10..0x18].copy_from_slice(&bar0_bytes.to_le_bytes());
    params[0x18..0x20].copy_from_slice(&0x0000_0000_8000_0000u64.to_le_bytes());

    wr32(params, 0x24, bar1_mb);
    params[0x28..0x30].copy_from_slice(&bar1_bytes.to_le_bytes());
    params[0x30..0x38].copy_from_slice(&0x0000_3828_0000_0000u64.to_le_bytes());

    wr32(params, 0x3c, bar2_mb);
    params[0x40..0x48].copy_from_slice(&bar2_bytes.to_le_bytes());
    params[0x48..0x50].copy_from_slice(&0x0000_3830_0000_0000u64.to_le_bytes());

    params[0x60..0x68].copy_from_slice(&0x6000u64.to_le_bytes());
    NvStatus::OK
}

#[inline(never)]
fn handle_bus_info_v2(specs: &ChipSpecs, params: &mut [u8]) -> NvStatus {
    if params.len() < 12 {
        return NvStatus::INVALID_ARGUMENT;
    }
    let count = rd32(params, 0) as usize;
    let max_items = (params.len() - 4) / 8;
    if count > max_items {
        return NvStatus::INVALID_ARGUMENT;
    }
    for i in 0..count {
        let base = 4 + i * 8;
        let idx = rd32(params, base);
        let val = match idx {
            0x00 => 2,                // BUS_TYPE = PCI_EXPRESS
            0x01 => specs.pcie_lanes, // PCIE_GPU_LINK_LINECAPS / width
            0x02 => specs.pcie_gen,   // PCIE_GEN
            0x03 => P2P_CAPS_UNLOCKED_MASK,
            _ => 0,
        };
        wr32(params, base + 4, val);
    }
    NvStatus::OK
}

#[inline(never)]
fn handle_gr_info_v2(
    specs: &ChipSpecs,
    pci_vendor_device: Option<u32>,
    params: &mut [u8],
) -> NvStatus {
    if params.len() < 12 {
        return NvStatus::INVALID_ARGUMENT;
    }
    let count = rd32(params, 0) as usize;
    let max_items = (params.len() - 4) / 8;
    if count > max_items {
        return NvStatus::INVALID_ARGUMENT;
    }
    for i in 0..count {
        let base = 4 + i * 8;
        let idx = rd32(params, base);
        let val = match idx {
            // The shipped RTX 5070 GB205 SKU exposes 48 SMs (Blackwell Table 6).
            0x00 if pci_vendor_device == Some(0x2f04_10de) => 48,
            0x00 => specs.sm_count,
            0x01 => 32, // warp size
            0x02 => specs.max_threads_per_sm,
            0x03 => specs.cc_major,
            0x04 => specs.cc_minor,
            _ => 0,
        };
        wr32(params, base + 4, val);
    }
    NvStatus::OK
}

#[inline(never)]
fn handle_fifo_info(params: &mut [u8]) -> NvStatus {
    if params.len() < 12 {
        return NvStatus::INVALID_ARGUMENT;
    }
    let count = rd32(params, 0) as usize;
    let max_items = (params.len() - 4) / 8;
    if count > max_items {
        return NvStatus::INVALID_ARGUMENT;
    }
    for i in 0..count {
        let base = 4 + i * 8;
        let idx = rd32(params, base);
        let val = match idx {
            0x00 => 4096, // MAX_CHANNELS
            0x01 => 4,    // RUNLIST_COUNT
            _ => 0,
        };
        wr32(params, base + 4, val);
    }
    NvStatus::OK
}

#[inline(never)]
fn handle_thermal_temp(params: &mut [u8]) -> NvStatus {
    if params.len() < 8 {
        return NvStatus::INVALID_ARGUMENT;
    }
    // Baseline 38 C (unthrottled telemetry)
    wr32(params, 0x04, 38);
    NvStatus::OK
}

#[inline(never)]
fn handle_gpu_gid_info(specs: &ChipSpecs, params: &mut [u8]) -> NvStatus {
    // Live-verified [O] NV2080_CTRL_GPU_GET_GID_INFO_PARAMS (621.01, 268 B):
    // +0x00 index, +0x04 flags (bit 0 = ASCII "GPU-..." format), +0x08 length, +0x0c data[...]
    if params.len() < 28 {
        return NvStatus::INVALID_ARGUMENT;
    }
    let flags = rd32(params, 0x04);
    if (flags & 1) != 0 && params.len() >= 0x0c + 41 {
        const ASCII_GID: &[u8; 41] = b"GPU-4e562b85-aa12-0005-8001-10de00000001\0";
        wr32(params, 0x08, ASCII_GID.len() as u32);
        params[0x0c..0x0c + ASCII_GID.len()].copy_from_slice(ASCII_GID);
        return NvStatus::OK;
    }
    wr32(params, 0x08, 16);
    // Deterministic 16-byte GPU UUID derived from PCI device ID + SM count.
    let uuid: [u8; 16] = [
        0x4e,
        0x56,
        (specs.pci_device_id >> 8) as u8,
        (specs.pci_device_id & 0xff) as u8,
        (specs.sm_count & 0xff) as u8,
        specs.cc_major as u8,
        specs.cc_minor as u8,
        specs.pcie_gen as u8,
        0x80,
        0x01,
        0x10,
        0xde,
        0x00,
        0x00,
        0x00,
        0x01,
    ];
    params[0x0c..0x1c].copy_from_slice(&uuid);
    NvStatus::OK
}

#[inline(never)]
fn handle_clk_info(specs: &ChipSpecs, params: &mut [u8]) -> NvStatus {
    if params.len() < 12 {
        return NvStatus::INVALID_ARGUMENT;
    }
    let sm_khz = if specs.pci_device_id == 0x2b85 {
        2_407_000
    } else {
        1_530_000
    };
    let mem_khz = if specs.pci_device_id == 0x2b85 {
        14_000_000
    } else {
        877_000
    };
    wr32(params, 0x00, 0x0000_0003); // GPC + MCLK domains
    wr32(params, 0x04, sm_khz);
    wr32(params, 0x08, mem_khz);
    NvStatus::OK
}

#[inline(never)]
fn handle_pmgr_power(specs: &ChipSpecs, params: &mut [u8]) -> NvStatus {
    if params.len() < 12 {
        return NvStatus::INVALID_ARGUMENT;
    }
    let (draw_mw, limit_mw) = if specs.pci_device_id == 0x2b85 {
        (42_000, 575_000)
    } else {
        (38_000, 300_000)
    };
    wr32(params, 0x00, draw_mw);
    wr32(params, 0x04, limit_mw);
    wr32(params, 0x08, limit_mw);
    NvStatus::OK
}

#[inline(never)]
fn handle_nvlink_caps(identity: Option<ProbedIdentity>, params: &mut [u8]) -> NvStatus {
    let family = identity.map_or(ArchFamily::Blackwell2, |id| id.arch_family);
    let profile = crate::gpu::nvlink::NvlinkProfile::for_family(family);
    let mask = if profile.max_links == 0 {
        0
    } else {
        (1u64 << profile.max_links) - 1
    };
    crate::gpu::nvlink::encode_caps(profile, mask, mask, params)
}

/// Dispatches core `NV0000` / `NV0080` / `NV2080` RM controls on `params` in-place.
#[inline(never)]
pub fn dispatch_rm_control(
    identity: Option<ProbedIdentity>,
    control_cmd: u32,
    params: &mut [u8],
) -> NvStatus {
    dispatch_rm_control_with_gpu_id(identity, 0x0100, control_cmd, params)
}

#[inline(never)]
pub fn dispatch_rm_control_with_gpu_id(
    identity: Option<ProbedIdentity>,
    gpu_id: u32,
    control_cmd: u32,
    params: &mut [u8],
) -> NvStatus {
    dispatch_rm_control_with_gpu_id_and_pci(identity, gpu_id, None, control_cmd, params)
}

#[inline(never)]
pub(crate) fn dispatch_rm_control_with_gpu_id_and_pci(
    identity: Option<ProbedIdentity>,
    gpu_id: u32,
    adapter_pci: Option<PciConfigIdentity>,
    control_cmd: u32,
    params: &mut [u8],
) -> NvStatus {
    let specs = chip_specs(identity);
    match control_cmd {
        cmd::NV0000_CTRL_CMD_SYSTEM_GET_BUILD_VERSION => handle_sys_build_version(params),
        cmd::NV0000_CTRL_CMD_SYSTEM_GET_P2P_CAPS | cmd::NV0000_CTRL_CMD_SYSTEM_GET_P2P_CAPS_V2 => {
            handle_sys_p2p_caps(params)
        }
        cmd::NV0000_CTRL_CMD_SYSTEM_GET_FEATURES => handle_sys_features(params),
        cmd::NV0000_CTRL_CMD_GPU_GET_ATTACHED_IDS | cmd::NV0000_CTRL_CMD_GPU_GET_PROBED_IDS => {
            handle_gpu_attached_ids(gpu_id, params)
        }
        cmd::NV0000_CTRL_CMD_GPU_GET_ID_INFO => handle_gpu_id_info(gpu_id, params, false),
        cmd::NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2 => handle_gpu_id_info(gpu_id, params, true),
        cmd::NV0000_CTRL_CMD_GPU_GET_ACTIVE_DEVICE_IDS => {
            if params.len() < 4 {
                return NvStatus::INVALID_ARGUMENT;
            }
            wr32(params, 0, 1); // bit 0 = device 0 active
            NvStatus::OK
        }
        cmd::NV0000_CTRL_CMD_GPU_GET_VIDEO_LINKS => {
            if params.len() < 8 {
                return NvStatus::INVALID_ARGUMENT;
            }
            wr32(params, 0, 1);
            wr32(params, 4, 0);
            NvStatus::OK
        }
        cmd::NV0000_CTRL_CMD_SYSTEM_GET_CPU_INFO => {
            if params.len() < 108 {
                return NvStatus::INVALID_ARGUMENT;
            }
            params[0..93].fill(0);
            params[96..101].fill(0);
            params[104..108].fill(0);
            NvStatus::OK
        }
        cmd::NV0000_CTRL_CMD_GPU_GET_UUID_FROM_GPU_ID => {
            if params.len() < 0x10c {
                return NvStatus::INVALID_ARGUMENT;
            }
            // The CPU fallback cannot supply a GPU UUID and its returned length.
            NvStatus::NOT_SUPPORTED
        }
        cmd::NV0000_CTRL_CMD_GSYNC_GET_ATTACHED_IDS => {
            if params.len() < 16 {
                return NvStatus::INVALID_ARGUMENT;
            }
            params[0..16].fill(0xff);
            NvStatus::OK
        }
        cmd::NV0000_CTRL_CMD_GPU_GET_SLI_CONFIG_INFO => {
            if params.len() < 4 {
                return NvStatus::INVALID_ARGUMENT;
            }
            NvStatus::OK
        }
        cmd::NV0000_CTRL_CMD_GPU_ATTACH_IDS => {
            if params.len() >= 0x84 {
                wr32(params, 0x80, u32::MAX); // failedId = NV0000_CTRL_GPU_INVALID_ID
            }
            NvStatus::OK
        }
        cmd::NV0000_CTRL_CMD_GPU_DETACH_IDS
        | cmd::NV0000_CTRL_CMD_GPU_ASYNC_ATTACH_ID
        | cmd::NV0000_CTRL_CMD_GPU_WAIT_ATTACH_ID => NvStatus::OK,
        cmd::NV0000_CTRL_CMD_GPU_GET_INIT_STATUS | cmd::NV0000_CTRL_CMD_GPU_GET_DRAIN_AND_RESET => {
            if params.len() >= 12 {
                wr32(params, 0x04, 0); // status = NV_OK / not draining
                wr32(params, 0x08, 0);
            }
            NvStatus::OK
        }
        cmd::NV0080_CTRL_CMD_GPU_GET_NUM_SUBDEVICES => {
            if params.len() < 4 {
                return NvStatus::INVALID_ARGUMENT;
            }
            wr32(params, 0, 1);
            NvStatus::OK
        }
        cmd::NV0080_CTRL_CMD_GPU_GET_VIRTUALIZATION_MODE => {
            if params.len() < 4 {
                return NvStatus::INVALID_ARGUMENT;
            }
            wr32(params, 0, 0); // NONE / bare-metal (no hypervisor penalty)
            NvStatus::OK
        }
        cmd::NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2 => handle_dev_classlist(params),
        cmd::NV0080_CTRL_CMD_FB_GET_CAPS_V2 | cmd::NV0080_CTRL_CMD_FIFO_GET_CAPS_V2 => {
            if params.len() < 4 {
                return NvStatus::INVALID_ARGUMENT;
            }
            params.fill(0);
            params[0] = 0x01; // Resizable BAR / baseline cap bit
            NvStatus::OK
        }
        cmd::NV0080_CTRL_CMD_DMA_GET_CAPS => {
            if params.len() < 8 {
                return NvStatus::INVALID_ARGUMENT;
            }
            params.fill(0);
            wr32(params, 0, if specs.uses_gsp { 57 } else { 49 }); // GPU VA bits
            NvStatus::OK
        }
        cmd::NV2080_CTRL_CMD_GPU_GET_NAME_STRING => handle_gpu_name(&specs, false, params),
        cmd::NV2080_CTRL_CMD_GPU_GET_SHORT_NAME_STRING => handle_gpu_name(&specs, true, params),
        cmd::NV2080_CTRL_CMD_GPU_GET_SIMULATION_INFO => {
            if params.len() < 4 {
                return NvStatus::INVALID_ARGUMENT;
            }
            wr32(params, 0, 0); // SILICON
            NvStatus::OK
        }
        cmd::NV2080_CTRL_CMD_GPU_GET_ID => {
            if params.len() < 4 {
                return NvStatus::INVALID_ARGUMENT;
            }
            wr32(params, 0, gpu_id);
            NvStatus::OK
        }
        cmd::NV2080_CTRL_CMD_TIMER_GET_GPU_CPU_TIME_CORRELATION_INFO => {
            // `0x108` B: +0x00 source (u8), +0x01 sampleCount (u8), +0x08 + i*16 = (cpuTime, gpuTime).
            if params.len() < 0x18 {
                return NvStatus::INVALID_ARGUMENT;
            }
            let count = (params[1] as usize).clamp(1, 16);
            for i in 0..count {
                let off = 8 + i * 16;
                if off + 16 > params.len() {
                    break;
                }
                let t = 1_000_000_000u64.wrapping_add((i as u64) * 1_000);
                params[off..off + 8].copy_from_slice(&t.to_le_bytes());
                params[off + 8..off + 16].copy_from_slice(&t.to_le_bytes());
            }
            NvStatus::OK
        }
        cmd::NV2080_CTRL_CMD_GPU_GET_ENGINES_V2 => handle_gpu_engines(params),
        cmd::NV2080_CTRL_CMD_GPU_GET_INFO_V2 => handle_gpu_info_v2(identity, params),
        cmd::NV2080_CTRL_CMD_THERMAL_GET_TEMPERATURE
        | cmd::NV2080_CTRL_CMD_THERMAL_SYSTEM_EXECUTE_V2 => handle_thermal_temp(params),
        cmd::NV2080_CTRL_CMD_FIFO_GET_INFO => handle_fifo_info(params),
        cmd::NV2080_CTRL_CMD_GR_GET_INFO_V2 => {
            handle_gr_info_v2(&specs, adapter_pci.map(|pci| pci.vendor_device), params)
        }
        cmd::NV2080_CTRL_CMD_FB_GET_INFO_V2 => handle_fb_info_v2(&specs, params),
        cmd::NV2080_CTRL_CMD_MC_GET_ARCH_INFO => handle_mc_arch_info(identity, params),
        cmd::NV2080_CTRL_CMD_BUS_GET_PCI_INFO => handle_bus_pci_info(&specs, adapter_pci, params),
        cmd::NV2080_CTRL_CMD_BUS_GET_PCI_BAR_INFO => handle_bus_pci_bar_info(&specs, params),
        cmd::NV2080_CTRL_CMD_BUS_GET_INFO_V2 => handle_bus_info_v2(&specs, params),
        cmd::NV2080_CTRL_CMD_BUS_GET_C2C_INFO => {
            if params.len() < 4 {
                return NvStatus::INVALID_ARGUMENT;
            }
            params.fill(0);
            NvStatus::OK
        }
        cmd::NV2080_CTRL_CMD_GSP_GET_FEATURES => {
            if params.len() < 4 {
                return NvStatus::INVALID_ARGUMENT;
            }
            wr32(params, 0, u32::from(specs.uses_gsp));
            NvStatus::OK
        }
        cmd::NV2080_CTRL_CMD_GPU_GET_GID_INFO => handle_gpu_gid_info(&specs, params),
        cmd::NV2080_CTRL_CMD_GPU_GET_ACTIVE_PARTITION_IDS => {
            if params.len() < 4 {
                return NvStatus::INVALID_ARGUMENT;
            }
            params.fill(0);
            NvStatus::OK
        }
        cmd::NV2080_CTRL_CMD_EVENT_SET_NOTIFICATION => NvStatus::OK,
        cmd::NV2080_CTRL_CMD_CLK_GET_DOMAINS => {
            if params.len() < 4 {
                return NvStatus::INVALID_ARGUMENT;
            }
            wr32(params, 0, 0x0000_0003); // GPC + MCLK
            NvStatus::OK
        }
        cmd::NV2080_CTRL_CMD_CLK_GET_INFO | cmd::NV2080_CTRL_CMD_CLK_GET_PSTATES2_INFO => {
            handle_clk_info(&specs, params)
        }
        cmd::NV2080_CTRL_CMD_BUS_GET_PCIE_SUPPORTED_GPU_ATOMICS => {
            if params.len() < 4 {
                return NvStatus::INVALID_ARGUMENT;
            }
            wr32(params, 0, 0x07); // FETCHADD + SWAP + CAS unlocked
            NvStatus::OK
        }
        cmd::NV2080_CTRL_CMD_PERF_GET_CURRENT_PSTATE => {
            if params.len() < 4 {
                return NvStatus::INVALID_ARGUMENT;
            }
            // Live-verified [O] on RTX 5090 621.01: P-state is a bitmask (1 << N; 0x01 = P0, 0x100 = P8).
            wr32(params, 0, 1 << 0); // P0
            NvStatus::OK
        }
        cmd::NV2080_CTRL_CMD_PERF_GET_UTILIZATION => {
            if params.len() < 16 {
                return NvStatus::INVALID_ARGUMENT;
            }
            params.fill(0);
            wr32(params, 0, 1); // 1% idle GPU util
            NvStatus::OK
        }
        cmd::NV2080_CTRL_CMD_PMGR_PWR_MONITOR_GET_STATUS
        | cmd::NV2080_CTRL_CMD_PMGR_PWR_POLICY_LIMIT_GET => handle_pmgr_power(&specs, params),
        cmd::NV2080_CTRL_CMD_FAN_COOLER_GET_STATUS => {
            if params.len() < 8 {
                return NvStatus::INVALID_ARGUMENT;
            }
            wr32(params, 0, 30); // 30% duty
            wr32(params, 4, 1200); // 1200 RPM
            NvStatus::OK
        }
        cmd::NV2080_CTRL_CMD_NVLINK_GET_NVLINK_CAPS => handle_nvlink_caps(identity, params),
        cmd::NV2080_CTRL_CMD_NVLINK_GET_NVLINK_STATUS
        | cmd::NV2080_CTRL_CMD_ECC_GET_AGGREGATE_ERROR_COUNTS => {
            params.fill(0);
            NvStatus::OK
        }
        cmd::NV90F1_CTRL_CMD_VASPACE_GET_GMMU_FORMAT => {
            if params.len() < 4 {
                return NvStatus::INVALID_ARGUMENT;
            }
            let fmt = crate::mmu::Architecture::from_arch_family(
                identity.map_or(ArchFamily::Blackwell2, |id| id.arch_family),
            )
            .capability()
            .format;
            wr32(params, 0, u32::from(fmt));
            NvStatus::OK
        }
        cmd::NVA0BC_CTRL_CMD_NVENC_SW_SESSION_UPDATE_INFO => NvStatus::OK,
        _ => NvStatus::NOT_SUPPORTED,
    }
}

#[cfg(test)]
mod tests {
    use super::{cmd, dispatch_rm_control_with_gpu_id, NvStatus};

    #[test]
    fn uuid_from_gpu_id_preserves_output_when_unavailable() {
        let gpu_id = 0x0100u32;
        let mut params = [0xa5; 0x10c];
        params[0..4].copy_from_slice(&gpu_id.to_le_bytes());
        params[4..8].fill(0);
        let original = params;

        assert_eq!(
            dispatch_rm_control_with_gpu_id(
                None,
                gpu_id,
                cmd::NV0000_CTRL_CMD_GPU_GET_UUID_FROM_GPU_ID,
                &mut params,
            ),
            NvStatus::NOT_SUPPORTED,
        );
        assert_eq!(params, original);

        assert_eq!(
            dispatch_rm_control_with_gpu_id(
                None,
                gpu_id,
                cmd::NV0000_CTRL_CMD_GPU_GET_UUID_FROM_GPU_ID,
                &mut params[..0x10b],
            ),
            NvStatus::INVALID_ARGUMENT,
        );
        assert_eq!(params, original);
    }
}
