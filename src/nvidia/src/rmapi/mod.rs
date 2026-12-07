//! Clean-room RM server, `NvlEscapeHeader` dispatcher, `\\.\NvAdminDevice` unwrap,
//! core `NV0000`/`NV0080`/`NV2080` RM controls, and `KMTQAITYPE_UMDRIVERPRIVATE` serializer.
//! Mirrors `nvdriver/src/nvidia/src/rmapi/` with zero unsafe code.

pub mod controls;

use crate::gpu::gsp_pointer_controls;
use crate::gpu::gsp_rpc::{func as gsp_func, GspAbiVersion, MSG_PAGE_BYTES, RPC_HEADER_BYTES};
use crate::gpu::gsp_transport::{
    recv_rpc_reassembled_620, send_rpc_fragmented_620, GspBootHost, RingIndices, PRIMARY_QUEUE_ID,
};
use crate::gpu::{PciConfigIdentity, ProbedIdentity};
use crate::hardware;
use core::num::NonZeroU64;
use nv_win_abi::wddm::{
    esc_id, CommonProcessAdapterInfo, EscapeCategory, EscapeHeader, KmdAdapterInfo, KmdCudaP2pCaps,
    KmdCudaSyncObj, KmdNvmlTelemetry, KmdNvmlUtilization, KmdVramMemoryInfo, NativeEscapeOp,
    NvAdminEnumAdapters, NvAdminIoctlHeader, NvlEscapeHeader, QueryGpuMmuCaps, RmAlloc21,
    RmAllocContextDma2, RmAllocInlineHeader, RmAllocMemory64, RmBindContextDma, RmConfigGet,
    RmControlInlineHeader, RmDupObject, RmI2cAccess, RmMapMemory, RmMapMemoryDma, RmShare,
    RmUnmapMemoryDma, RmVidHeapControl, NVL_ESC_CLIENT_SIGNATURE, NVL_ESC_HEADER_BYTES,
    NVL_ESC_KMD_SIGNATURE, NVL_ESC_SIGNATURE, NVL_ESC_STATUS_SUCCESS, NVWIN_ESCAPE_MAGIC,
    UMDRIVERPRIVATE_COMPACT_SIZE, UMDRIVERPRIVATE_OFF_ADAPTER_ID, UMDRIVERPRIVATE_OFF_ARCH_ID,
    UMDRIVERPRIVATE_OFF_BOARD_ID_A, UMDRIVERPRIVATE_OFF_BOARD_ID_B,
    UMDRIVERPRIVATE_OFF_DRV_VER_621, UMDRIVERPRIVATE_OFF_GPU_COUNT,
    UMDRIVERPRIVATE_OFF_GPU_COUNT_621, UMDRIVERPRIVATE_OFF_GPU_IDS, UMDRIVERPRIVATE_OFF_PCI_DEV_ID,
    UMDRIVERPRIVATE_OFF_PCI_REV_ID, UMDRIVERPRIVATE_OFF_PCI_SUBSYS_ID,
    UMDRIVERPRIVATE_OFF_PCI_VEN_DEV_ID, UMDRIVERPRIVATE_OFF_STATUS, UMDRIVERPRIVATE_SIZE_582,
    UMDRIVERPRIVATE_SIZE_621, UMDRIVERPRIVATE_VERSION_1_4,
};
use nv_win_abi::{NvStatus, RmAlloc, RmControl, RmFree, Wire, DRIVER_VERSION};

/// Standard NVIDIA RM root/device/subdevice class IDs.
pub mod rm_class {
    pub const NV01_ROOT: u32 = 0x0000_0000;
    pub const NV01_ROOT_NON_PRIV: u32 = 0x0000_0001;
    pub const NV01_ROOT_CLIENT: u32 = 0x0000_0041;
    pub const NV01_DEVICE_0: u32 = 0x0000_0080;
    pub const NV20_SUBDEVICE_0: u32 = 0x0000_2080;
}

const MAX_CLIENTS: usize = 32;
const MAX_OBJECTS: usize = 128;
const MAX_DMA_MAPPINGS: usize = 64;

/// Default simulated GPU VA bump allocator base for `RM_MAP_MEMORY_DMA` (64 MiB aligned).
const GPU_VA_BASE: u64 = 0x0000_0001_0000_0000;
/// Default reported VRAM size when identity is GB202 (RTX 5090 = 32 GiB).
const DEFAULT_VRAM_BYTES: u64 = 32u64 << 30;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DmaMappingEntry {
    in_use: bool,
    h_client: u32,
    h_memory: u32,
    dma_offset: u64,
    length: u64,
}

impl DmaMappingEntry {
    const fn empty() -> Self {
        Self {
            in_use: false,
            h_client: 0,
            h_memory: 0,
            dma_offset: 0,
            length: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RmObjectEntry {
    in_use: bool,
    h_client: u32,
    h_parent: u32,
    h_object: u32,
    class_id: u32,
}

impl RmObjectEntry {
    const fn empty() -> Self {
        Self {
            in_use: false,
            h_client: 0,
            h_parent: 0,
            h_object: 0,
            class_id: 0,
        }
    }
}

/// Stateful `#![no_std]` RM client/object/DMA handle server for Windows escape dispatch.
pub struct RmServer {
    next_client_handle: u32,
    next_gpu_va: u64,
    adapter_pci: Option<PciConfigIdentity>,
    live_vram_total: Option<NonZeroU64>,
    vram_used: u64,
    gpu_id: u32,
    clients: [u32; MAX_CLIENTS],
    objects: [RmObjectEntry; MAX_OBJECTS],
    dma_mappings: [DmaMappingEntry; MAX_DMA_MAPPINGS],
}

fn pci_product_name(pci: Option<PciConfigIdentity>) -> Option<&'static [u8]> {
    let id = pci?.vendor_device;
    hardware::admit_pci_device(id as u16, (id >> 16) as u16).map(|product| product.name.as_bytes())
}

impl RmServer {
    pub const fn new() -> Self {
        Self {
            next_client_handle: 0xC1D0_0001,
            next_gpu_va: GPU_VA_BASE,
            adapter_pci: None,
            live_vram_total: None,
            vram_used: 0,
            gpu_id: 0x0100,
            clients: [0; MAX_CLIENTS],
            objects: [RmObjectEntry::empty(); MAX_OBJECTS],
            dma_mappings: [DmaMappingEntry::empty(); MAX_DMA_MAPPINGS],
        }
    }

    /// Initializes a zero-filled `RmServer` in-place with zero stack allocation.
    pub fn init_zeroed(&mut self) {
        self.next_client_handle = 0xC1D0_0001;
        self.next_gpu_va = GPU_VA_BASE;
        self.set_adapter_pci_config(None);
        self.vram_used = 0;
        self.gpu_id = 0x0100;
    }

    /// Updates the reported adapter/GPU ID (e.g. `(pci_bus << 8)` = `0x0600` on Bus 6).
    pub fn set_gpu_id(&mut self, gpu_id: u32) {
        if gpu_id != 0 {
            self.gpu_id = gpu_id;
        }
    }

    pub const fn gpu_id(&self) -> u32 {
        self.gpu_id
    }

    /// Refreshes per-start PCI identity and discards observations from the previous GSP session.
    pub fn set_adapter_pci_config(&mut self, pci: Option<PciConfigIdentity>) {
        self.adapter_pci = pci;
        self.live_vram_total = None;
    }

    /// Updates total usable VRAM reported by live GSP-RM `GspStaticConfigInfo::fb_length`.
    pub fn set_vram_total(&mut self, bytes: u64) {
        if let Some(bytes) = NonZeroU64::new(bytes) {
            self.live_vram_total = Some(bytes);
        }
    }

    fn vram_total(&self) -> u64 {
        self.live_vram_total
            .map_or(DEFAULT_VRAM_BYTES, NonZeroU64::get)
    }

    pub fn query_umdriver_private(
        &self,
        identity: Option<ProbedIdentity>,
        adapter_id: u32,
        out: &mut [u8],
    ) -> Result<(), NvStatus> {
        fill_umdriver_private_for_adapter(
            identity,
            adapter_id,
            self.gpu_id,
            self.adapter_pci,
            self.live_vram_total,
            out,
        )
    }

    fn has_client(&self, h_client: u32) -> bool {
        h_client != 0 && self.clients.contains(&h_client)
    }

    fn alloc_root(&mut self, requested: u32) -> Result<u32, NvStatus> {
        let slot = self
            .clients
            .iter_mut()
            .find(|c| **c == 0)
            .ok_or(NvStatus::INSUFFICIENT_RESOURCES)?;
        let handle = if requested != 0 {
            requested
        } else {
            let h = self.next_client_handle;
            self.next_client_handle = self.next_client_handle.wrapping_add(1);
            h
        };
        *slot = handle;
        Ok(handle)
    }

    fn alloc_object(
        &mut self,
        h_root: u32,
        h_parent: u32,
        h_new: u32,
        class_id: u32,
    ) -> Result<u32, NvStatus> {
        if matches!(
            class_id,
            rm_class::NV01_ROOT | rm_class::NV01_ROOT_NON_PRIV | rm_class::NV01_ROOT_CLIENT
        ) {
            return self.alloc_root(h_new);
        }
        if !self.has_client(h_root) {
            return Err(NvStatus::INVALID_CLIENT);
        }
        if h_new == 0 {
            return Err(NvStatus::INVALID_OBJECT_HANDLE);
        }
        if self
            .objects
            .iter()
            .any(|o| o.in_use && o.h_client == h_root && o.h_object == h_new)
        {
            return Err(NvStatus::STATE_IN_USE);
        }
        let slot = self
            .objects
            .iter_mut()
            .find(|o| !o.in_use)
            .ok_or(NvStatus::INSUFFICIENT_RESOURCES)?;
        *slot = RmObjectEntry {
            in_use: true,
            h_client: h_root,
            h_parent,
            h_object: h_new,
            class_id,
        };
        Ok(h_new)
    }

    fn free_object(&mut self, h_root: u32, h_object: u32) -> NvStatus {
        if !self.has_client(h_root) {
            return NvStatus::INVALID_CLIENT;
        }
        if h_object == h_root {
            for m in &mut self.dma_mappings {
                if m.in_use && m.h_client == h_root {
                    *m = DmaMappingEntry::empty();
                }
            }
            for o in &mut self.objects {
                if o.in_use && o.h_client == h_root {
                    *o = RmObjectEntry::empty();
                }
            }
            for c in &mut self.clients {
                if *c == h_root {
                    *c = 0;
                    return NvStatus::OK;
                }
            }
            return NvStatus::INVALID_CLIENT;
        }
        for o in &mut self.objects {
            if o.in_use && o.h_client == h_root && o.h_object == h_object {
                *o = RmObjectEntry::empty();
                return NvStatus::OK;
            }
        }
        NvStatus::OBJECT_NOT_FOUND
    }

    fn dup_object(&mut self, dup: &RmDupObject) -> NvStatus {
        if !self.has_client(dup.h_client) || !self.has_client(dup.h_client_src) {
            return NvStatus::INVALID_CLIENT;
        }
        let src_class =
            match self.objects.iter().find(|o| {
                o.in_use && o.h_client == dup.h_client_src && o.h_object == dup.h_object_src
            }) {
                Some(o) => o.class_id,
                None => return NvStatus::OBJECT_NOT_FOUND,
            };
        match self.alloc_object(dup.h_client, dup.h_parent, dup.h_object, src_class) {
            Ok(_) => NvStatus::OK,
            Err(e) => e,
        }
    }

    fn has_object(&self, h_client: u32, h_object: u32) -> bool {
        h_object == h_client
            || self
                .objects
                .iter()
                .any(|o| o.in_use && o.h_client == h_client && o.h_object == h_object)
    }

    fn handle_control(&self, ctrl: &RmControl) -> NvStatus {
        if !self.has_client(ctrl.h_client) {
            return NvStatus::INVALID_CLIENT;
        }
        if !self.has_object(ctrl.h_client, ctrl.h_object) {
            return NvStatus::OBJECT_NOT_FOUND;
        }
        NvStatus::NOT_SUPPORTED
    }

    #[inline(never)]
    fn handle_kmd_adapter_info(
        &self,
        identity: Option<ProbedIdentity>,
        payload: &mut [u8],
    ) -> Result<(), NvStatus> {
        if payload.len() != KmdAdapterInfo::SIZE {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        // Live-verified [O] on RTX 5090 stock 621.01:
        // +0x00 = decimal driver version (e.g. 62147 = 621.47 * 100)
        // +0x10 = ASCII branch string ("r620_97-3\0")
        // +0x50 = ASCII product name ("NVIDIA GeForce RTX 5090\0")
        payload.fill(0);
        payload[0x00..0x04].copy_from_slice(&62147u32.to_le_bytes());
        const BRANCH: &[u8] = b"r620_97-3\0";
        payload[0x10..0x10 + BRANCH.len()].copy_from_slice(BRANCH);
        let fallback_name: &[u8] = match identity.map(|id| id.arch_family) {
            Some(crate::gpu::chip_arch::ArchFamily::Volta) => b"NVIDIA Tesla V100-SXM2-32GB\0",
            Some(crate::gpu::chip_arch::ArchFamily::Hopper) => b"NVIDIA H100\0",
            Some(crate::gpu::chip_arch::ArchFamily::Ada) => b"NVIDIA GeForce RTX 4090\0",
            _ => b"NVIDIA GeForce RTX 5090\0",
        };
        let name = pci_product_name(self.adapter_pci).unwrap_or(fallback_name);
        let n = name.len().min(63);
        payload[0x50..0x50 + n].copy_from_slice(&name[..n]);
        Ok(())
    }

    #[inline(never)]
    fn handle_config_get(
        &self,
        identity: Option<ProbedIdentity>,
        payload: &mut [u8],
    ) -> Result<(), NvStatus> {
        let mut req = RmConfigGet::decode(payload).map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        if !self.has_client(req.h_client) {
            req.status = NvStatus::INVALID_CLIENT.0;
        } else {
            req.value = match req.index {
                0x0000_0001 => identity.map_or(0x1b2, |id| id.boot_id.chip_id),
                _ => 0,
            };
            req.status = NvStatus::OK.0;
        }
        req.encode(payload)
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        Ok(())
    }

    #[inline(never)]
    fn handle_vid_heap_control(&mut self, payload: &mut [u8]) -> Result<(), NvStatus> {
        if payload.len() != RmVidHeapControl::SIZE {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let h_root = u32::from_le_bytes(payload[0x00..0x04].try_into().unwrap());
        let function = u32::from_le_bytes(payload[0x08..0x0c].try_into().unwrap());
        let status = if !self.has_client(h_root) {
            NvStatus::INVALID_CLIENT
        } else {
            match function {
                // NVOS32_FUNCTION_INFO (5) / FREE (4) / ALLOC_SIZE (2)
                2 => {
                    let size = u64::from_le_bytes(payload[0x38..0x40].try_into().unwrap());
                    let align_sz = (size.saturating_add(0xfff)) & !0xfff;
                    if self.vram_used.saturating_add(align_sz) <= self.vram_total() {
                        let off = self.vram_used;
                        self.vram_used = self.vram_used.saturating_add(align_sz);
                        payload[0x30..0x38].copy_from_slice(&off.to_le_bytes());
                        NvStatus::OK
                    } else {
                        NvStatus::INSUFFICIENT_RESOURCES
                    }
                }
                4 | 5 => NvStatus::OK,
                _ => NvStatus::OK,
            }
        };
        let total = self.vram_total();
        let free = total.saturating_sub(self.vram_used);
        payload[0x14..0x18].copy_from_slice(&status.0.to_le_bytes());
        payload[0x18..0x20].copy_from_slice(&total.to_le_bytes());
        payload[0x20..0x28].copy_from_slice(&free.to_le_bytes());
        Ok(())
    }

    #[inline(never)]
    fn handle_i2c_access(&self, payload: &mut [u8]) -> Result<(), NvStatus> {
        let mut req = RmI2cAccess::decode(payload).map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        req.status = if !self.has_client(req.h_client) {
            NvStatus::INVALID_CLIENT.0
        } else {
            NvStatus::NOT_SUPPORTED.0
        };
        req.encode(payload)
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        Ok(())
    }

    #[inline(never)]
    fn handle_map_memory(&self, payload: &mut [u8]) -> Result<(), NvStatus> {
        let mut req = RmMapMemory::decode(payload).map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        let is_rusd = self.objects.iter().any(|o| {
            o.in_use
                && o.h_client == req.h_client
                && o.h_object == req.h_memory
                && o.class_id == 0x00de
        });
        if !self.has_client(req.h_client) {
            req.status = NvStatus::INVALID_CLIENT.0;
        } else if !self.has_object(req.h_client, req.h_memory) {
            req.status = NvStatus::OBJECT_NOT_FOUND.0;
        } else if is_rusd {
            // RM User Shared Data (`NV00DE_RUSD`) has no kernel-to-user mapped shared page yet;
            // returning NOT_SUPPORTED here triggers NVML's live GSP-RM thermal RPC fallback.
            req.status = NvStatus::NOT_SUPPORTED.0;
        } else {
            // Do not claim OK without mapping a valid user-mode VA into `p_linear_address`,
            // otherwise UMDs (e.g. `nvoglv64.dll` HOPPER_USERMODE_A PTIMER) dereference garbage.
            req.linear_address = 0;
            req.status = NvStatus::NOT_SUPPORTED.0;
        }
        req.encode(payload)
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        Ok(())
    }

    #[inline(never)]
    fn handle_map_memory_dma(&mut self, payload: &mut [u8]) -> Result<(), NvStatus> {
        let mut req = RmMapMemoryDma::decode(payload).map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        // Live Windows `0x0500001B` (`48` B) also carries `NVOS33_PARAMETERS` (`NvRmMapMemory`),
        // where `hMemory` is at `+0x08` (`req.h_dma`), `+0x0c` (`req.h_memory`) is padding (`0`),
        // and `status` is at `+0x28`. Detect both layouts cleanly.
        let is_nvos33 = req.h_memory == 0 && req.h_dma != 0;
        let mem_handle = if is_nvos33 { req.h_dma } else { req.h_memory };
        let is_rusd = self.objects.iter().any(|o| {
            o.in_use
                && o.h_client == req.h_client
                && o.h_object == mem_handle
                && o.class_id == 0x00de
        });
        if !self.has_client(req.h_client) {
            req.status = NvStatus::INVALID_CLIENT.0;
        } else if !self.has_object(req.h_client, mem_handle) {
            req.status = NvStatus::OBJECT_NOT_FOUND.0;
        } else if is_rusd {
            // RM User Shared Data (`NV00DE_RUSD`) has no kernel-to-user mapped shared page yet;
            // returning NOT_SUPPORTED triggers NVML's live GSP-RM thermal RPC fallback.
            req.status = NvStatus::NOT_SUPPORTED.0;
        } else if is_nvos33 {
            req.status = NvStatus::NOT_SUPPORTED.0;
        } else if let Some(slot) = self.dma_mappings.iter_mut().find(|m| !m.in_use) {
            let align_len = (req.length.max(0x1000).saturating_add(0xffff)) & !0xffff;
            let va = if req.dma_offset != 0 {
                req.dma_offset
            } else {
                let assigned = self.next_gpu_va;
                self.next_gpu_va = self.next_gpu_va.saturating_add(align_len);
                assigned
            };
            *slot = DmaMappingEntry {
                in_use: true,
                h_client: req.h_client,
                h_memory: req.h_memory,
                dma_offset: va,
                length: align_len,
            };
            req.dma_offset = va;
            req.status = NvStatus::OK.0;
        } else {
            req.status = NvStatus::INSUFFICIENT_RESOURCES.0;
        }
        req.encode(payload)
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        Ok(())
    }

    #[inline(never)]
    fn handle_unmap_memory_dma(&mut self, payload: &mut [u8]) -> Result<(), NvStatus> {
        let mut req = RmUnmapMemoryDma::decode(payload).map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        if !self.has_client(req.h_client) {
            req.status = NvStatus::INVALID_CLIENT.0;
        } else if let Some(slot) = self.dma_mappings.iter_mut().find(|m| {
            m.in_use
                && m.h_client == req.h_client
                && m.h_memory == req.h_memory
                && m.dma_offset == req.dma_offset
        }) {
            *slot = DmaMappingEntry::empty();
            req.status = NvStatus::OK.0;
        } else {
            req.status = NvStatus::OBJECT_NOT_FOUND.0;
        }
        req.encode(payload)
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        Ok(())
    }

    #[inline(never)]
    fn handle_alloc_context_dma2(&mut self, payload: &mut [u8]) -> Result<(), NvStatus> {
        let mut req =
            RmAllocContextDma2::decode(payload).map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        req.status = match self.alloc_object(
            req.h_object_parent,
            req.h_object_parent,
            req.h_object_new,
            req.h_class,
        ) {
            Ok(_) => NvStatus::OK.0,
            Err(st) => st.0,
        };
        req.encode(payload)
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        Ok(())
    }

    #[inline(never)]
    fn handle_bind_context_dma(&self, payload: &mut [u8]) -> Result<(), NvStatus> {
        let mut req = RmBindContextDma::decode(payload).map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        req.status = if !self.has_client(req.h_client) {
            NvStatus::INVALID_CLIENT.0
        } else if !self.has_object(req.h_client, req.h_ctx_dma) {
            NvStatus::OBJECT_NOT_FOUND.0
        } else {
            NvStatus::OK.0
        };
        req.encode(payload)
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        Ok(())
    }

    #[inline(never)]
    fn handle_alloc_memory64(&mut self, payload: &mut [u8]) -> Result<(), NvStatus> {
        let mut req = RmAllocMemory64::decode(payload).map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        req.status = match self.alloc_object(
            req.h_root,
            req.h_object_parent,
            req.h_object_new,
            req.h_class,
        ) {
            Ok(_) => NvStatus::OK.0,
            Err(st) => st.0,
        };
        req.encode(payload)
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        Ok(())
    }

    #[inline(never)]
    fn handle_alloc_inline(&mut self, payload: &mut [u8]) -> Result<(), NvStatus> {
        if payload.len() < RmAllocInlineHeader::SIZE {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let mut hdr = RmAllocInlineHeader::decode(&payload[..RmAllocInlineHeader::SIZE])
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        let need = RmAllocInlineHeader::SIZE
            .checked_add(hdr.params_size as usize)
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        if need > payload.len() {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        match self.alloc_object(hdr.h_root, hdr.h_parent, hdr.h_new, hdr.class) {
            Ok(h) => {
                if matches!(
                    hdr.class,
                    rm_class::NV01_ROOT | rm_class::NV01_ROOT_NON_PRIV | rm_class::NV01_ROOT_CLIENT
                ) {
                    hdr.h_root = h;
                    hdr.h_new = h;
                    if hdr.params_size >= 4 {
                        payload[RmAllocInlineHeader::SIZE..RmAllocInlineHeader::SIZE + 4]
                            .copy_from_slice(&h.to_le_bytes());
                    }
                }
                hdr.status = NvStatus::OK.0;
            }
            Err(st) => hdr.status = st.0,
        }
        hdr.encode(&mut payload[..RmAllocInlineHeader::SIZE])
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        Ok(())
    }

    /// Dispatches one RM control command (`NVOS54` or inline) against a caller-marshaled parameter
    /// slice after validating `(h_client, h_object)`.
    #[inline(never)]
    pub fn dispatch_control_params(
        &self,
        identity: Option<ProbedIdentity>,
        h_client: u32,
        h_object: u32,
        cmd: u32,
        params: &mut [u8],
    ) -> NvStatus {
        if h_client != 0 && !self.has_client(h_client) {
            return NvStatus::INVALID_CLIENT;
        }
        if h_client != 0 && !self.has_object(h_client, h_object) {
            return NvStatus::OBJECT_NOT_FOUND;
        }
        controls::dispatch_rm_control_with_gpu_id_and_pci(
            identity,
            self.gpu_id,
            self.adapter_pci,
            cmd,
            params,
        )
    }

    #[inline(never)]
    fn handle_control_inline(
        &mut self,
        identity: Option<ProbedIdentity>,
        payload: &mut [u8],
    ) -> Result<(), NvStatus> {
        if payload.len() < RmControlInlineHeader::SIZE {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let mut hdr = RmControlInlineHeader::decode(&payload[..RmControlInlineHeader::SIZE])
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        let need = RmControlInlineHeader::SIZE
            .checked_add(hdr.params_size as usize)
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        if need > payload.len() {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let inline_params = &mut payload[RmControlInlineHeader::SIZE..need];
        hdr.status = self
            .dispatch_control_params(identity, hdr.h_client, hdr.h_object, hdr.cmd, inline_params)
            .0;
        hdr.encode(&mut payload[..RmControlInlineHeader::SIZE])
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        Ok(())
    }

    #[inline(never)]
    fn handle_kmd_or_common_escape(
        &mut self,
        escape_id: u32,
        identity: Option<ProbedIdentity>,
        payload: &mut [u8],
    ) -> Result<(), NvStatus> {
        let chip_id = identity.map_or(0x1b2, |id| id.boot_id.chip_id);
        match escape_id {
            esc_id::KMD_GET_VRAM_MEMORY_INFO => {
                if payload.len() < KmdVramMemoryInfo::SIZE {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                // Live-verified [O] on RTX 5090 stock 621.01 (KiB counters):
                let total_kb = (self.vram_total() >> 10) as u32;
                let reserved_kb = 420u32 * 1024;
                let usable_kb = total_kb.saturating_sub(reserved_kb);
                let used_kb = (self.vram_used >> 10) as u32;
                let free_kb = usable_kb.saturating_sub(used_kb);
                let mem = KmdVramMemoryInfo {
                    total_vram_kb: total_kb,
                    usable_vram_kb: usable_kb,
                    free_vram_kb: free_kb,
                    reserved0: 0,
                    shared_sysmem_kb: 8 * 1024 * 1024, // 8 GiB baseline shared sysmem
                    reserved1: [0; 4],
                };
                mem.encode(&mut payload[..KmdVramMemoryInfo::SIZE])
                    .map_err(|_| NvStatus::INVALID_ARGUMENT)
            }
            esc_id::KMD_QUERY_FEATURE_MASK => {
                if payload.len() < 4 {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                payload[0..4]
                    .copy_from_slice(&controls::SYSTEM_FEATURES_UNLOCKED_MASK.to_le_bytes());
                Ok(())
            }
            esc_id::KMD_GET_REGISTRY_DWORD => {
                // `0x0100_0077` (0x3c B, NVDX) maps the GPU USERMODE PTIMER MMIO page into
                // user-mode VA at `buf+0x34..0x3c` (`payload[4..12]`). Returning NOT_SUPPORTED
                // cleanly triggers `nvwgf2umx`'s NULL-safe fallback instead of dereferencing
                // an invalid pointer at `+0x400`/`+0x410` during `ExecuteCommandLists`.
                if payload.len() >= 12 {
                    payload[4..12].fill(0);
                }
                Ok(())
            }
            esc_id::KMD_QUERY_REBAR_STATE | esc_id::KMD_QUERY_WDDM_CAPS => {
                if payload.len() < 4 {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                payload[0..4].copy_from_slice(&1u32.to_le_bytes());
                Ok(())
            }
            esc_id::KMD_QUERY_NVENC_CAPS => {
                if payload.len() < 4 {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                payload[0..4].copy_from_slice(&controls::NVENC_SESSIONS_UNLIMITED.to_le_bytes());
                Ok(())
            }
            esc_id::KMD_QUERY_TCC_MODE | esc_id::KMD_NVML_QUERY_POWER_STATE => {
                payload.fill(0);
                if !payload.is_empty() {
                    payload[0] = 1; // D0 / WDDM active
                }
                Ok(())
            }
            esc_id::KMD_CUDA_INIT_ADAPTER
            | esc_id::KMD_CUDA_QUERY_GPU_VA_CAPS
            | esc_id::KMD_CUDA_FREE_SYNC_OBJ
            | esc_id::KMD_CUDA_SET_CONTEXT_ATTR
            | esc_id::KMD_CUDA_QUERY_ENGINE_CAPS
            | esc_id::KMD_CUDA_RESERVE_VA
            | esc_id::KMD_CUDA_BATCH_MAP_OP
            | esc_id::KMD_CUDA_GET_STATIC_TOPOLOGY
            | esc_id::KMD_CUDA_REGISTER_RESOURCE
            | esc_id::KMD_CUDA_UNREGISTER_RESOURCE
            | esc_id::KMD_CUDA_ACQUIRE_CONTEXT
            | esc_id::KMD_CUDA_RELEASE_CONTEXT
            | esc_id::COMMON_QUERY_EVENT_STATE => {
                if payload.len() >= 4 {
                    payload[0..4].copy_from_slice(&1u32.to_le_bytes());
                }
                Ok(())
            }
            esc_id::KMD_CUDA_GET_API_VERSION => {
                if payload.len() < 4 {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                payload[0..4].copy_from_slice(&12080u32.to_le_bytes()); // CUDA 12.8
                Ok(())
            }
            esc_id::KMD_CUDA_ALLOC_SYNC_OBJ => {
                if payload.len() < KmdCudaSyncObj::SIZE {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                let va = self.next_gpu_va;
                self.next_gpu_va = self.next_gpu_va.wrapping_add(0x1000);
                let sync = KmdCudaSyncObj {
                    sync_handle: 0x5100_0001,
                    flags: 1,
                    fence_gpu_va: va,
                    initial_value: 0,
                };
                sync.encode(&mut payload[..KmdCudaSyncObj::SIZE])
                    .map_err(|_| NvStatus::INVALID_ARGUMENT)
            }
            esc_id::KMD_CUDA_GET_P2P_CAPS => {
                if payload.len() < KmdCudaP2pCaps::SIZE {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                let mut req = KmdCudaP2pCaps::decode(&payload[..KmdCudaP2pCaps::SIZE])
                    .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
                req.p2p_caps_mask = controls::P2P_CAPS_UNLOCKED_MASK;
                req.encode(&mut payload[..KmdCudaP2pCaps::SIZE])
                    .map_err(|_| NvStatus::INVALID_ARGUMENT)
            }
            esc_id::KMD_NVML_GET_TELEMETRY => {
                if payload.len() < KmdNvmlTelemetry::SIZE {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                let tel = KmdNvmlTelemetry {
                    temp_c: 38,
                    power_mw: 42_000,
                    fan_pct: 30,
                    sm_clock_mhz: if chip_id == 0x1b2 { 2407 } else { 1530 },
                    mem_clock_mhz: if chip_id == 0x1b2 { 14000 } else { 877 },
                    power_limit_mw: if chip_id == 0x1b2 { 575_000 } else { 300_000 },
                    pcie_gen: if chip_id == 0x1b2 { 5 } else { 3 },
                    pcie_width: 16,
                    vram_used_mb: (self.vram_used >> 20) as u32,
                    vram_total_mb: (self.vram_total() >> 20) as u32,
                    pstate: 0,
                    ecc_errors: 0,
                    reserved: [0; 6],
                };
                tel.encode(&mut payload[..KmdNvmlTelemetry::SIZE])
                    .map_err(|_| NvStatus::INVALID_ARGUMENT)
            }
            esc_id::KMD_NVML_GET_UTILIZATION => {
                if payload.len() < KmdNvmlUtilization::SIZE {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                let util = KmdNvmlUtilization {
                    gpu_pct: 1,
                    mem_pct: 0,
                    enc_pct: 0,
                    dec_pct: 0,
                    nvenc_sessions_max: controls::NVENC_SESSIONS_UNLIMITED,
                    status: NvStatus::OK.0,
                    reserved: [0; 2],
                };
                util.encode(&mut payload[..KmdNvmlUtilization::SIZE])
                    .map_err(|_| NvStatus::INVALID_ARGUMENT)
            }
            esc_id::COMMON_GET_PROCESS_ADAPTER_INFO => {
                if payload.len() < CommonProcessAdapterInfo::SIZE {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                let info = CommonProcessAdapterInfo {
                    adapter_id: 1,
                    gpu_id: 0x0100,
                    chip_id,
                    wddm_version: 0x3300,
                    flags: controls::SYSTEM_FEATURES_UNLOCKED_MASK,
                    reserved: [0; 38],
                };
                info.encode(&mut payload[..CommonProcessAdapterInfo::SIZE])
                    .map_err(|_| NvStatus::INVALID_ARGUMENT)
            }
            esc_id::KMD_QUERY_REGISTRY => {
                // `nvoglv64.dll` (`0x240` B, min `0x140` B) queries optional driver registry
                // overrides; leave the output value zeroed so the UMD uses clean defaults.
                if payload.len() < 0x110 {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                Ok(())
            }
            esc_id::KMD_GET_PCI_LOCATION => {
                // `nvcuda64.dll` (`0x180493640`, `0x54` B = `0x30` hdr + `0x24` payload) reads
                // `[+0x3c, +0x40, +0x44]` = payload `[+0x0c, +0x10, +0x14]` (domain, bus, device).
                if payload.len() < 0x18 {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                payload.fill(0);
                let pci_bus = (self.gpu_id >> 8) & 0xff;
                payload[0x0c..0x10].copy_from_slice(&0u32.to_le_bytes()); // domain = 0
                payload[0x10..0x14].copy_from_slice(&pci_bus.to_le_bytes()); // bus = 6
                payload[0x14..0x18].copy_from_slice(&0u32.to_le_bytes()); // device = 0
                Ok(())
            }
            esc_id::KMD_GET_DEVICE_CONTEXT_HANDLE => {
                // `nvoglv64.dll` (`0x180a6755f` / `0x180a6c06a`, `0x38` B = `0x30` hdr + `8` B)
                // reads the 64-bit KMD device/context handle from payload `+0x00..+0x08`.
                if payload.len() < 8 {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                let cookie = 0x0000_0001_0000_0000u64 | u64::from(self.next_client_handle);
                self.next_client_handle = self.next_client_handle.wrapping_add(1).max(0xc100_0001);
                payload[0..8].copy_from_slice(&cookie.to_le_bytes());
                Ok(())
            }
            esc_id::KMD_QUERY_CAPS_69 | esc_id::KMD_QUERY_GL_CAPS_A7 => {
                if payload.len() < 0x10 {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                Ok(())
            }
            esc_id::KMD_QUERY_GL_CAPS_124 => {
                if payload.len() != 0x18 {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                // RTX 5070 / 621.40 replaces the complete 24-byte request payload with zeroes.
                payload.fill(0);
                Ok(())
            }
            esc_id::KMD_QUERY_GL_FEATURE => {
                if payload.len() < 0x78 {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                Ok(())
            }
            esc_id::KMD_CUDA_QUERY_UVA_RANGE => {
                // `nvcuda64.dll` (`0x1804c5b75` / `0x1804df83e`, `0x45` B = `0x30` hdr + 21 B):
                // payload[0] = valid (1), payload[5..13] = va_start, payload[13..21] = va_end.
                if payload.len() < 0x15 {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                payload.fill(0);
                payload[0] = 1;
                payload[5..13].copy_from_slice(&0x0000_0100_0000_0000u64.to_le_bytes());
                payload[13..21].copy_from_slice(&0x0000_7000_0000_0000u64.to_le_bytes());
                Ok(())
            }
            esc_id::KMD_CUDA_QUERY_VA_162 => {
                // `nvcuda64.dll` (`0x1804c70a3`, `0x50` B = `0x30` hdr + `0x20` B):
                // writes 64-bit GPU VA/handle to payload[0x18..0x20].
                if payload.len() < 0x20 {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                let va = self.next_gpu_va;
                self.next_gpu_va = self.next_gpu_va.wrapping_add(0x0020_0000);
                payload[0x18..0x20].copy_from_slice(&va.to_le_bytes());
                Ok(())
            }
            esc_id::KMD_CUDA_QUERY_CTX_ID => {
                if payload.len() < 4 {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                payload[0..4].copy_from_slice(&1u32.to_le_bytes());
                Ok(())
            }
            esc_id::KMD_D3D_SET_CTX_PROP
            | esc_id::KMD_D3D_QUERY_152
            | esc_id::KMD_D3D_QUERY_06B => {
                if payload.len() < 0x0c {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                Ok(())
            }
            esc_id::KMD_CUDA_SET_CTX_PARAM => {
                if payload.len() < 4 {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                Ok(())
            }
            esc_id::COMMON_QUERY_CONTEXT_CHANNEL => {
                // `nvdxgdmal64.dll` (`0x7d` B, `0x18000acdf`): returns channel/context ID at `+0x34`
                // (`payload[0x04..0x08]`) and 64-bit notifier/handle token at `+0x50` (`payload[0x20..0x28]`).
                if payload.len() < 0x28 {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                payload[0x04..0x08].copy_from_slice(&1u32.to_le_bytes());
                payload[0x20..0x28].copy_from_slice(&0u64.to_le_bytes());
                // Command/DMA buffer size in bytes at +0x6c (payload[0x3c..0x40]), checked >= 0x100 by nvwgf2umx.
                if payload.len() >= 0x40 {
                    payload[0x3c..0x40].copy_from_slice(&0x10000u32.to_le_bytes());
                }
                if payload.len() >= 0x44 {
                    payload[0x40..0x44].copy_from_slice(&0x4000u32.to_le_bytes());
                }
                Ok(())
            }
            esc_id::COMMON_DRS_QUERY => {
                // `nvoglv64.dll` (`0xac` B, `"NVDX"`): optional DRS/profile setting query.
                if payload.len() < 0x7c {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                Ok(())
            }
            _ => Err(NvStatus::NOT_SUPPORTED),
        }
    }

    #[inline(never)]
    fn handle_share(&self, payload: &mut [u8]) -> Result<(), NvStatus> {
        let mut req = RmShare::decode(payload).map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        req.status = if !self.has_client(req.h_client) {
            NvStatus::INVALID_CLIENT.0
        } else if !self.has_object(req.h_client, req.h_object) {
            NvStatus::OBJECT_NOT_FOUND.0
        } else {
            NvStatus::OK.0
        };
        req.encode(payload)
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        Ok(())
    }

    /// Dispatches an REA-verified 48-byte `NvlEscapeHeader` packet in-place.
    pub fn dispatch_nvl_escape(
        &mut self,
        identity: Option<ProbedIdentity>,
        buf: &mut [u8],
    ) -> Result<usize, NvStatus> {
        if buf.len() < NVL_ESC_HEADER_BYTES {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let hdr = NvlEscapeHeader::decode(&buf[..NVL_ESC_HEADER_BYTES])
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        if !hdr.is_valid_signature() {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let total_size = hdr.size as usize;
        if total_size < NVL_ESC_HEADER_BYTES || total_size > buf.len() {
            return Err(NvStatus::INVALID_ARGUMENT);
        }

        let payload = &mut buf[NVL_ESC_HEADER_BYTES..total_size];
        match hdr.escape_id {
            esc_id::KMD_ADAPTER_INFO => self.handle_kmd_adapter_info(identity, payload)?,
            esc_id::KMD_GET_REGISTRY_DWORD => {
                if payload.len() < 12 {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                if hdr.client_signature == 0x4E56_4458 || hdr.client_signature == 0x4E56_474C {
                    // `nvwgf2umx` ("NVDX") uses `0x0100_0077` to map USERMODE PTIMER MMIO
                    // at `buf+0x34..0x3c` (`payload[4..12]`); returning NULL triggers its clean
                    // fallback in `ExecuteCommandLists`.
                    payload[4..12].fill(0);
                } else {
                    // `nvcuda64` ("NV**") expects non-zero status/value at `payload[4..8]`.
                    payload[4..8].copy_from_slice(&1u32.to_le_bytes());
                    payload[8..12].copy_from_slice(&NvStatus::OK.0.to_le_bytes());
                }
            }
            esc_id::KMD_QUERY_REGISTRY
            | esc_id::KMD_GET_DRIVER_VERSION
            | esc_id::KMD_GET_PCI_LOCATION
            | esc_id::KMD_QUERY_FEATURE_MASK
            | esc_id::KMD_GET_DEVICE_CONTEXT_HANDLE
            | esc_id::KMD_QUERY_CAPS_69
            | esc_id::KMD_QUERY_GL_CAPS_124
            | esc_id::KMD_QUERY_GL_FEATURE
            | esc_id::KMD_QUERY_REBAR_STATE
            | esc_id::KMD_D3D_SET_CTX_PROP
            | esc_id::KMD_D3D_QUERY_152
            | esc_id::KMD_D3D_QUERY_06B
            | esc_id::KMD_QUERY_NVENC_CAPS
            | esc_id::KMD_CUDA_QUERY_UVA_RANGE
            | esc_id::KMD_QUERY_WDDM_CAPS
            | esc_id::KMD_QUERY_TCC_MODE
            | esc_id::KMD_CUDA_INIT_ADAPTER
            | esc_id::KMD_CUDA_QUERY_GPU_VA_CAPS
            | esc_id::KMD_CUDA_ALLOC_SYNC_OBJ
            | esc_id::KMD_CUDA_FREE_SYNC_OBJ
            | esc_id::KMD_CUDA_SET_CONTEXT_ATTR
            | esc_id::KMD_CUDA_QUERY_ENGINE_CAPS
            | esc_id::KMD_CUDA_RESERVE_VA
            | esc_id::KMD_CUDA_BATCH_MAP_OP
            | esc_id::KMD_CUDA_GET_API_VERSION
            | esc_id::KMD_CUDA_QUERY_VA_162
            | esc_id::KMD_CUDA_GET_STATIC_TOPOLOGY
            | esc_id::KMD_CUDA_REGISTER_RESOURCE
            | esc_id::KMD_CUDA_UNREGISTER_RESOURCE
            | esc_id::KMD_CUDA_GET_P2P_CAPS
            | esc_id::KMD_CUDA_ACQUIRE_CONTEXT
            | esc_id::KMD_CUDA_RELEASE_CONTEXT
            | esc_id::KMD_CUDA_QUERY_CTX_ID
            | esc_id::KMD_CUDA_SET_CTX_PARAM
            | esc_id::KMD_NVML_QUERY_POWER_STATE
            | esc_id::KMD_NVML_GET_TELEMETRY
            | esc_id::KMD_NVML_GET_UTILIZATION
            | esc_id::COMMON_QUERY_CONTEXT_CHANNEL
            | esc_id::COMMON_DRS_QUERY
            | esc_id::COMMON_QUERY_EVENT_STATE
            | esc_id::COMMON_GET_PROCESS_ADAPTER_INFO => {
                self.handle_kmd_or_common_escape(hdr.escape_id, identity, payload)?
            }
            esc_id::RM_ALLOC_NVOS21 => {
                // `nvcuda64.dll` sends 32B `RmAlloc21` (NVOS21), while `621.01` `nvml.dll`
                // sends 48B `RmAlloc` (NVOS64 layout) under the same `0x05000003` opcode.
                if payload.len() == RmAlloc::SIZE {
                    let mut req =
                        RmAlloc::decode(payload).map_err(|_| NvStatus::INVALID_ARGUMENT)?;
                    match self.alloc_object(req.h_root, req.h_parent, req.h_new, req.class) {
                        Ok(h) => {
                            if req.h_root == 0 {
                                req.h_root = h;
                                req.h_new = h;
                            }
                            req.status = NvStatus::OK.0;
                        }
                        Err(st) => req.status = st.0,
                    }
                    req.encode(payload)
                        .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
                } else {
                    let mut req =
                        RmAlloc21::decode(payload).map_err(|_| NvStatus::INVALID_ARGUMENT)?;
                    match self.alloc_object(req.h_root, req.h_parent, req.h_new, req.class) {
                        Ok(h) => {
                            if req.h_root == 0 {
                                req.h_root = h;
                                req.h_new = h;
                            }
                            req.status = NvStatus::OK.0;
                        }
                        Err(st) => req.status = st.0,
                    }
                    req.encode(payload)
                        .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
                }
            }
            esc_id::RM_CONFIG_GET => self.handle_config_get(identity, payload)?,
            esc_id::RM_FREE => {
                let mut req = RmFree::decode(payload).map_err(|_| NvStatus::INVALID_ARGUMENT)?;
                req.status = self.free_object(req.h_root, req.h_object).0;
                req.encode(payload)
                    .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
            }
            esc_id::RM_VID_HEAP_CONTROL => self.handle_vid_heap_control(payload)?,
            esc_id::RM_I2C_ACCESS => self.handle_i2c_access(payload)?,
            esc_id::RM_MAP_MEMORY => self.handle_map_memory(payload)?,
            esc_id::RM_MAP_MEMORY_DMA => self.handle_map_memory_dma(payload)?,
            esc_id::RM_UNMAP_MEMORY_DMA => self.handle_unmap_memory_dma(payload)?,
            esc_id::RM_ALLOC_CONTEXT_DMA2 => self.handle_alloc_context_dma2(payload)?,
            esc_id::RM_BIND_CONTEXT_DMA => self.handle_bind_context_dma(payload)?,
            esc_id::RM_ALLOC_MEMORY64 => self.handle_alloc_memory64(payload)?,
            esc_id::RM_ALLOC_WITH_RIGHTS => {
                let mut req = RmAlloc::decode(payload).map_err(|_| NvStatus::INVALID_ARGUMENT)?;
                match self.alloc_object(req.h_root, req.h_parent, req.h_new, req.class) {
                    Ok(h) => {
                        if req.h_root == 0 {
                            req.h_root = h;
                            req.h_new = h;
                        }
                        req.status = NvStatus::OK.0;
                    }
                    Err(st) => req.status = st.0,
                }
                req.encode(payload)
                    .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
            }
            esc_id::RM_CONTROL => {
                let mut req = RmControl::decode(payload).map_err(|_| NvStatus::INVALID_ARGUMENT)?;
                req.status = self.handle_control(&req).0;
                req.encode(payload)
                    .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
            }
            esc_id::RM_DUP_OBJECT => {
                let mut req =
                    RmDupObject::decode(payload).map_err(|_| NvStatus::INVALID_ARGUMENT)?;
                req.status = self.dup_object(&req).0;
                req.encode(payload)
                    .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
            }
            esc_id::RM_ALLOC_INLINE => self.handle_alloc_inline(payload)?,
            esc_id::RM_CONTROL_INLINE => self.handle_control_inline(identity, payload)?,
            esc_id::RM_SHARE => self.handle_share(payload)?,
            _ => {
                return match hdr.category() {
                    EscapeCategory::Kmd | EscapeCategory::Common | EscapeCategory::Rm => {
                        Err(NvStatus::NOT_SUPPORTED)
                    }
                    EscapeCategory::Unknown(_) => Err(NvStatus::INVALID_ARGUMENT),
                };
            }
        }
        // Mark `NvlEscapeHeader+0x2c` = 1 (`NVL_ESC_STATUS_SUCCESS`) checked by `nvcuda64.dll`.
        buf[0x2c..0x30].copy_from_slice(&NVL_ESC_STATUS_SUCCESS.to_le_bytes());
        Ok(total_size)
    }

    /// Dispatches `\\.\NvAdminDevice` `DeviceIoControl(0x08DE0004)` (`IOCTL_NV_ADMIN_ENUM_ADAPTERS`,
    /// `0x88` B) observed live `[O]` on RTX 5090 stock `621.01`:
    /// - `mode == 1` (WDDM): returns `adapter_count = 1`, `adapter_ids[0] = 0x0100`
    /// - `mode == 2` (TCC): returns `adapter_count = 0`
    #[inline(never)]
    pub fn dispatch_admin_enum_adapters(&self, buf: &mut [u8]) -> Result<usize, NvStatus> {
        if buf.len() < NvAdminEnumAdapters::SIZE {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let mut req = NvAdminEnumAdapters::decode(&buf[..NvAdminEnumAdapters::SIZE])
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        req.adapter_ids = [0; 32];
        if req.mode == 1 {
            req.adapter_count = 1;
            req.adapter_ids[0] = self.gpu_id;
        } else {
            req.adapter_count = 0;
        }
        req.encode(&mut buf[..NvAdminEnumAdapters::SIZE])
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        Ok(NvAdminEnumAdapters::SIZE)
    }

    /// Unwraps a `\\.\NvAdminDevice` `DeviceIoControl(0x08DE0008)` buffer (`12B prefix + NvlEscapeHeader + payload`).
    pub fn dispatch_admin_ioctl(
        &mut self,
        identity: Option<ProbedIdentity>,
        buf: &mut [u8],
    ) -> Result<usize, NvStatus> {
        if buf.len() < NvAdminIoctlHeader::SIZE + NVL_ESC_HEADER_BYTES {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let prefix = NvAdminIoctlHeader::decode(&buf[..NvAdminIoctlHeader::SIZE])
            .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        let esc_len = prefix.escape_size as usize;
        let total = NvAdminIoctlHeader::SIZE
            .checked_add(esc_len)
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        if esc_len < NVL_ESC_HEADER_BYTES || total > buf.len() {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let written =
            self.dispatch_nvl_escape(identity, &mut buf[NvAdminIoctlHeader::SIZE..total])?;
        Ok(NvAdminIoctlHeader::SIZE + written)
    }
}

impl Default for RmServer {
    fn default() -> Self {
        Self::new()
    }
}

/// Populates a `KMTQAITYPE_UMDRIVERPRIVATE` (`Type = 0`) buffer supporting BOTH
/// R620 (`621.01`/`621.47`, `0xCDF8` B), R580 (`582.78`, `0xC115` B), and compact (`0x040D` B) UMDs
/// (`nvwgf2umx.dll`, `nvoglv64.dll`, `nvd3dumx.dll`, `nvcuda64.dll`), aligned with live `[O]` `621.01`.
pub fn fill_umdriver_private(
    identity: Option<ProbedIdentity>,
    adapter_id: u32,
    gpu_id: u32,
    out: &mut [u8],
) -> Result<(), NvStatus> {
    fill_umdriver_private_for_adapter(identity, adapter_id, gpu_id, None, None, out)
}

fn fill_umdriver_private_for_adapter(
    identity: Option<ProbedIdentity>,
    adapter_id: u32,
    gpu_id: u32,
    pci: Option<PciConfigIdentity>,
    live_vram_total: Option<NonZeroU64>,
    out: &mut [u8],
) -> Result<(), NvStatus> {
    let valid_size = matches!(
        out.len(),
        UMDRIVERPRIVATE_SIZE_621 | UMDRIVERPRIVATE_SIZE_582 | UMDRIVERPRIVATE_COMPACT_SIZE
    );
    if !valid_size {
        return Err(NvStatus::INVALID_ARGUMENT);
    }

    let (arch_id, impl_id, rev_id, fallback_pci_device) = match identity {
        Some(id) => {
            let dev = match id.arch_family {
                crate::gpu::chip_arch::ArchFamily::Volta => 0x1db5u32,
                crate::gpu::chip_arch::ArchFamily::Hopper => 0x2330u32,
                crate::gpu::chip_arch::ArchFamily::Ada => 0x2684u32,
                _ => 0x2b85u32,
            };
            (
                id.boot_id.architecture,
                id.boot_id.implementation,
                (id.boot_id.major_rev << 4) | (id.boot_id.minor_rev & 0xf),
                dev,
            )
        }
        None => (0x1b0, 0x2, 0xa1, 0x2b85),
    };
    let pci_dev_id = pci.map_or(fallback_pci_device, |config| config.vendor_device >> 16);
    let pci_rev = pci.map_or(rev_id, |config| u32::from(config.revision));

    // Live-verified [O] compact 0x040D format does not require an NVDA/NV** input header.
    if out.len() == UMDRIVERPRIVATE_COMPACT_SIZE {
        out.fill(0);
        out[0x10..0x14].copy_from_slice(&2u32.to_le_bytes());
        out[0x34..0x38].copy_from_slice(&pci_dev_id.to_le_bytes());
        out[0x38..0x3c].copy_from_slice(&arch_id.to_le_bytes());
        out[0x3c..0x40].copy_from_slice(&impl_id.to_le_bytes());
        return Ok(());
    }

    let sig = u32::from_le_bytes(out[0x00..0x04].try_into().unwrap());
    let client_sig = u32::from_le_bytes(out[0x0C..0x10].try_into().unwrap());
    // Live Windows dxgkrnl passes a zero-initialized output buffer for KMTQAITYPE_UMDRIVERPRIVATE
    // (pInputData = NULL), while direct callers may pre-fill NVDA / NV**. Accept both.
    let valid_hdr = (sig == 0 && client_sig == 0)
        || (sig == NVL_ESC_SIGNATURE && client_sig == NVL_ESC_CLIENT_SIGNATURE);
    if !valid_hdr {
        return Err(NvStatus::INVALID_ARGUMENT);
    }

    let out_len = out.len() as u32;
    out[0x00..0x04].copy_from_slice(&NVL_ESC_SIGNATURE.to_le_bytes());
    out[0x04..0x08].copy_from_slice(&UMDRIVERPRIVATE_VERSION_1_4.to_le_bytes());
    out[0x08..0x0C].copy_from_slice(&out_len.to_le_bytes());
    // Live-verified [O] 621.01 overwrites +0x0c from "NV**" to "NVKM" and writes status=1 at +0x10.
    out[0x0C..0x10].copy_from_slice(&NVL_ESC_KMD_SIGNATURE.to_le_bytes());
    out[UMDRIVERPRIVATE_OFF_STATUS..UMDRIVERPRIVATE_OFF_STATUS + 4]
        .copy_from_slice(&1u32.to_le_bytes());

    // `+0x001C` is the 0-based WDDM GPU adapter index (`0..31`), used directly by
    // `nvoglv64.dll` (`DrvPresentBuffers+0xaf50`) to index its 32-entry adapter table.
    let gpu_instance = adapter_id.saturating_sub(1).min(31);
    out[UMDRIVERPRIVATE_OFF_ADAPTER_ID..UMDRIVERPRIVATE_OFF_ADAPTER_ID + 4]
        .copy_from_slice(&gpu_instance.to_le_bytes());
    out[UMDRIVERPRIVATE_OFF_PCI_DEV_ID..UMDRIVERPRIVATE_OFF_PCI_DEV_ID + 4]
        .copy_from_slice(&pci_dev_id.to_le_bytes());
    out[UMDRIVERPRIVATE_OFF_PCI_SUBSYS_ID..UMDRIVERPRIVATE_OFF_PCI_SUBSYS_ID + 4].copy_from_slice(
        &pci.map_or(0x1761_19da, |config| config.subsystem)
            .to_le_bytes(),
    );
    out[UMDRIVERPRIVATE_OFF_PCI_REV_ID..UMDRIVERPRIVATE_OFF_PCI_REV_ID + 4]
        .copy_from_slice(&pci_rev.to_le_bytes());
    let ven_dev = pci.map_or((pci_dev_id << 16) | 0x10de, |config| config.vendor_device);
    out[UMDRIVERPRIVATE_OFF_PCI_VEN_DEV_ID..UMDRIVERPRIVATE_OFF_PCI_VEN_DEV_ID + 4]
        .copy_from_slice(&ven_dev.to_le_bytes());
    out[UMDRIVERPRIVATE_OFF_ARCH_ID..UMDRIVERPRIVATE_OFF_ARCH_ID + 4]
        .copy_from_slice(&arch_id.to_le_bytes());
    out[UMDRIVERPRIVATE_OFF_ARCH_ID + 4..UMDRIVERPRIVATE_OFF_ARCH_ID + 8]
        .copy_from_slice(&impl_id.to_le_bytes());
    out[UMDRIVERPRIVATE_OFF_ARCH_ID + 8..UMDRIVERPRIVATE_OFF_ARCH_ID + 12]
        .copy_from_slice(&rev_id.to_le_bytes());

    if out.len() >= UMDRIVERPRIVATE_OFF_BOARD_ID_B + 4 {
        let pci_bus = (gpu_id >> 8) & 0xff;
        // Bus type at `+0x13d7` = 3 (PCI Express), checked by `nvdxgdmal64.dll` (`0x180002c43`)
        // before copying PCI domain/bus/device (`+0x1537`, `+0x144f`, `+0x1457`).
        out[0x13d7..0x13db].copy_from_slice(&3u32.to_le_bytes());
        // PCI bus / device / domain fields parsed by `nvdxgdmal64.dll` (`0x180002c8e`, `0x1800041b7`).
        out[0x144f..0x1453].copy_from_slice(&pci_bus.to_le_bytes());
        out[0x1457..0x145b].copy_from_slice(&0u32.to_le_bytes());
        out[0x1537..0x153b].copy_from_slice(&0u32.to_le_bytes());
        // Non-zero 16-byte GPU UUID at `+0x15cb` (`nvdxgdmal64.dll` `0x180002bdb`).
        const DEFAULT_UUID: [u8; 16] = [
            0xa1, 0x69, 0xf5, 0x77, 0x17, 0x2e, 0xbb, 0xb9, 0xce, 0x7b, 0xdb, 0x1b, 0x79, 0x29,
            0xcf, 0xa2,
        ];
        out[0x15cb..0x15db].copy_from_slice(&DEFAULT_UUID);
        // WDDM DDI version checked at `+0x1763` by `621.01` `nvcuda64.dll` (`cmp eax, 0x2900`).
        out[0x1763..0x1767].copy_from_slice(&0x3200u32.to_le_bytes());
        out[0x18a3..0x18a7].copy_from_slice(&0u32.to_le_bytes());
        out[0x18a7..0x18ab].copy_from_slice(&pci_bus.to_le_bytes());
        out[0x18ab..0x18af].copy_from_slice(&0u32.to_le_bytes());
        out[UMDRIVERPRIVATE_OFF_GPU_COUNT..UMDRIVERPRIVATE_OFF_GPU_COUNT + 4]
            .copy_from_slice(&1u32.to_le_bytes());
        out[UMDRIVERPRIVATE_OFF_GPU_COUNT_621..UMDRIVERPRIVATE_OFF_GPU_COUNT_621 + 4]
            .copy_from_slice(&1u32.to_le_bytes());
        out[UMDRIVERPRIVATE_OFF_GPU_IDS..UMDRIVERPRIVATE_OFF_GPU_IDS + 4]
            .copy_from_slice(&gpu_id.to_le_bytes());
        out[UMDRIVERPRIVATE_OFF_BOARD_ID_A..UMDRIVERPRIVATE_OFF_BOARD_ID_A + 4]
            .copy_from_slice(&gpu_id.to_le_bytes());
        out[UMDRIVERPRIVATE_OFF_BOARD_ID_B..UMDRIVERPRIVATE_OFF_BOARD_ID_B + 4]
            .copy_from_slice(&gpu_id.to_le_bytes());
        if out.len() >= 0x3e8c {
            // Subdevice / GPU count at +0x3df8 checked by nvwgf2umx (+0x21b4fb, +0x22e484).
            out[0x3df8..0x3dfc].copy_from_slice(&1u32.to_le_bytes());
            out[0x3e84..0x3e88].copy_from_slice(&pci_bus.to_le_bytes());
            out[0x3e88..0x3e8c].copy_from_slice(&0u32.to_le_bytes());
        }
        // Engine/node table parsed by `nvdxgdmal64.dll` (`0x1800036b0`) and checked by
        // `nvcuda64.dll` (`0x1804c0f00`) during `cuCtxCreate_v2`:
        // `+0x77ff`: node_count (2: node 0 = 3D/Compute `1 -> 0x1000`, node 1 = Copy `0x0b -> 0x2000`)
        // `+0x7327 + i * 0x28`: +0x00 engine_type, +0x08 hw_queue_supported (0 = WDDM 2.0 virtual context)
        if out.len() >= 0x7803 {
            out[0x77ff..0x7803].copy_from_slice(&4u32.to_le_bytes());
            // Node 0: 3D / Graphics / Compute (engine_type = 1 -> 0x1000)
            out[0x7327..0x732b].copy_from_slice(&1u32.to_le_bytes());
            out[0x732f..0x7333].copy_from_slice(&0u32.to_le_bytes());
            out[0x7333..0x7337].copy_from_slice(&0u32.to_le_bytes());
            // Node 1: Copy Engine CE0 (engine_type = 0x0b -> 0x2000)
            out[0x734f..0x7353].copy_from_slice(&0x0bu32.to_le_bytes());
            out[0x7357..0x735b].copy_from_slice(&0u32.to_le_bytes());
            out[0x735b..0x735f].copy_from_slice(&0u32.to_le_bytes());
            // Node 2: Paging / Copy Engine CE1 (engine_type = 0x0c)
            out[0x7377..0x737b].copy_from_slice(&0x0cu32.to_le_bytes());
            out[0x737f..0x7383].copy_from_slice(&0u32.to_le_bytes());
            out[0x7383..0x7387].copy_from_slice(&0u32.to_le_bytes());
            // Node 3: Async Compute / D3D12 Compute Queue (engine_type = 0x17)
            out[0x739f..0x73a3].copy_from_slice(&0x17u32.to_le_bytes());
            out[0x73a7..0x73ab].copy_from_slice(&0u32.to_le_bytes());
            out[0x73ab..0x73af].copy_from_slice(&0u32.to_le_bytes());
        }
    }
    if out.len() >= UMDRIVERPRIVATE_SIZE_621 {
        // Total local VRAM in bytes at `+0xb968` (`nvdxgdmal64.dll` `0x180004095` -> `cuDeviceTotalMem_v2`).
        let fallback_vram = match identity.map(|id| id.arch_family) {
            Some(crate::gpu::chip_arch::ArchFamily::Ada) => 24u64 * 1024 * 1024 * 1024,
            Some(crate::gpu::chip_arch::ArchFamily::Hopper) => 80u64 * 1024 * 1024 * 1024,
            Some(crate::gpu::chip_arch::ArchFamily::Volta) => 32u64 * 1024 * 1024 * 1024,
            _ => 32_607u64 * 1024 * 1024, // 32607 MiB matching live RTX 5090 usable VRAM
        };
        let vram_bytes = live_vram_total.map_or(fallback_vram, NonZeroU64::get);
        out[0xb968..0xb970].copy_from_slice(&vram_bytes.to_le_bytes());
        // Supported GPU RM class list at `+0xb998` (count) and `+0xb99c` (class IDs),
        // copied by `nvdxgdmal64.dll` (`0x1800040da`) and checked for compute class support
        // (`0xcec0` BLACKWELL_COMPUTE_B, `0xc9c0`, `0xcbc0`, etc.) by `nvcuda64.dll` (`0x1804bdffd`).
        let classes: &[u32] = match identity.map(|id| id.arch_family) {
            Some(crate::gpu::chip_arch::ArchFamily::Volta) => {
                &[0xc3c0, 0xc397, 0xc3b5, 0xc36f, 0x90f1, 0x2080, 0x0080]
            }
            Some(crate::gpu::chip_arch::ArchFamily::Hopper) => {
                &[0xcbc0, 0xcb97, 0xc8b5, 0xc86f, 0x90f1, 0x2080, 0x0080]
            }
            Some(crate::gpu::chip_arch::ArchFamily::Ada) => {
                &[0xc9c0, 0xc997, 0xc8b5, 0xc86f, 0x90f1, 0x2080, 0x0080]
            }
            _ => &[
                0xcec0, 0xce97, 0xcab5, 0xca6f, 0xceb5, 0xc96f, 0x902d, 0xa140, 0x90f1, 0x2080,
                0x0080,
            ],
        };
        out[0xb998..0xb99c].copy_from_slice(&(classes.len() as u32).to_le_bytes());
        for (i, &cls) in classes.iter().enumerate() {
            let off = 0xb99c + i * 4;
            out[off..off + 4].copy_from_slice(&cls.to_le_bytes());
        }
        // D3D12 / WDDM 2.x enable flags checked by `nvwgf2umx!OpenAdapter12` and `GetCaps(D3D12_OPTIONS)`:
        // - `+0x189f` bit 31: virtual addressing / tiled resources capability
        // - `+0xcc9c != 0`: TiledResourcesTier 3/4 (required for FL 12_0 / 12_1 / 12_2)
        // - `+0xcca4 != 0`, `+0xccb4 != 0`: D3D12 adapter enable
        // - `+0xccf4 != 0`: ResourceHeapTier 2
        // Internal shader/SM architecture IDs read by nvwgf2umx.dll during D3D12 device init:
        // - +0x024f: SM architecture version (e.g. 0x0809=Ada, 0x0900=Hopper, 0x0A03=Blackwell)
        // - +0x1893: shader binary ISA arch (e.g. 0x7000=Volta, 0x9000=Ada, 0x9001=Hopper, 0x9003=Blackwell)
        let (sm_arch_id, shader_isa_id): (u32, u32) = match identity.map(|id| id.arch_family) {
            Some(crate::gpu::chip_arch::ArchFamily::Volta) => (0x0700, 0x7000),
            Some(crate::gpu::chip_arch::ArchFamily::Ada) => (0x0809, 0x9000),
            Some(crate::gpu::chip_arch::ArchFamily::Hopper) => (0x0900, 0x9001),
            _ => (0x0a04, 0x9004),
        };
        // NVIDIA RTX Blackwell GPU Architecture, Table 6: RTX 5070 GB205 SKU has 48 SMs.
        let (sm_count, warps_per_sm): (u32, u32) =
            if pci.is_some_and(|config| config.vendor_device == 0x2f04_10de) {
                (48, 48)
            } else {
                match identity.map(|id| id.arch_family) {
                    Some(crate::gpu::chip_arch::ArchFamily::Volta) => (80, 64),
                    Some(crate::gpu::chip_arch::ArchFamily::Ada) => (128, 48),
                    Some(crate::gpu::chip_arch::ArchFamily::Hopper) => (132, 64),
                    _ => (170, 48),
                }
            };
        out[0x022f..0x0233].copy_from_slice(&sm_count.to_le_bytes());
        out[0x024f..0x0253].copy_from_slice(&sm_arch_id.to_le_bytes());
        out[0x0257..0x025b].copy_from_slice(&warps_per_sm.to_le_bytes());
        out[0x02cf..0x02d3].copy_from_slice(&1u32.to_le_bytes());
        // +0x02d7: TotalLaneCount (D3D12DDICAPS_TYPE_SHADER, read by nvwgf2umx+0x5f5ea5).
        let total_lanes = sm_count.saturating_mul(128);
        out[0x02d7..0x02db].copy_from_slice(&total_lanes.to_le_bytes());
        out[0x02ef..0x02f3].copy_from_slice(&1u32.to_le_bytes());
        out[0x1893..0x1897].copy_from_slice(&shader_isa_id.to_le_bytes());
        // +0x189f bit 31 is CacheCoherent (read by nvwgf2umx+0x5f6734); must be 0 for discrete non-UMA GPUs.
        out[0x189f..0x18a3].copy_from_slice(&0u32.to_le_bytes());
        out[0xcc9c..0xcca0].copy_from_slice(&1u32.to_le_bytes());
        out[0xcca4..0xcca8].copy_from_slice(&1u32.to_le_bytes());
        out[0xccb4..0xccb8].copy_from_slice(&1u32.to_le_bytes());
        out[0xccf4..0xccf8].copy_from_slice(&1u32.to_le_bytes());
        // UTF-16LE adapter name at `+0xccf8` (`nvdxgdmal64.dll` `0x180003b5a`, max 63 chars).
        let fallback_name: &[u8] = match identity.map(|id| id.arch_family) {
            Some(crate::gpu::chip_arch::ArchFamily::Volta) => b"NVIDIA Tesla V100-SXM2-32GB",
            Some(crate::gpu::chip_arch::ArchFamily::Hopper) => b"NVIDIA H100",
            Some(crate::gpu::chip_arch::ArchFamily::Ada) => b"NVIDIA GeForce RTX 4090",
            _ => b"NVIDIA GeForce RTX 5090",
        };
        let name = pci_product_name(pci).unwrap_or(fallback_name);
        out[0xccf8..0xcd78].fill(0);
        for (i, &b) in name.iter().take(63).enumerate() {
            let off = 0xccf8 + i * 2;
            out[off] = b;
            out[off + 1] = 0;
        }
        // ASCII branch string at `+0xcd78` (`nvdxgdmal64.dll` `0x180003bb3`, < 32 bytes).
        const BRANCH: &[u8] = b"r620_97-3\0";
        out[0xcd78..0xcd78 + BRANCH.len()].copy_from_slice(BRANCH);
    }
    if out.len() >= UMDRIVERPRIVATE_OFF_DRV_VER_621 + 4 {
        out[UMDRIVERPRIVATE_OFF_DRV_VER_621..UMDRIVERPRIVATE_OFF_DRV_VER_621 + 4]
            .copy_from_slice(&62147u32.to_le_bytes());
    }
    Ok(())
}

/// Populates exact WDK `DXGK_GPUMMUCAPS` (`DXGKQAITYPE_GPUMMUCAPS = 13`, `0x18` B).
/// Uses 4-level 47-bit (`9+9+8+9+12`) CPU-virtual page tables matching native Blackwell (`GB202`)
/// `GMMU_FMT_VERSION_3` (`PD2 -> PD1 -> dual PD0 (256x16B) -> PT_4K (512x8B)`), wrapped under
/// static per-process `PD4[0] -> PD3[0] -> WDDM PD2`.
pub fn fill_gpu_mmu_caps(
    _identity: Option<ProbedIdentity>,
    out: &mut [u8],
) -> Result<(), NvStatus> {
    if out.len() < QueryGpuMmuCaps::SIZE {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    let mmu = QueryGpuMmuCaps {
        flags: 0x11, // ReadOnlyMemorySupported (bit 0) | CacheCoherentMemorySupported (bit 4)
        page_table_update_mode: 0, // DXGK_PAGETABLEUPDATE_CPU_VIRTUAL
        va_bit_count: 47,
        leaf_page_table_size_64k: 0,
        page_table_level_count: 4,
        legacy_behaviors: 0,
    };
    mmu.encode(&mut out[..QueryGpuMmuCaps::SIZE])
        .map_err(|_| NvStatus::INVALID_ARGUMENT)
}

/// Populates exact WDK `DXGK_PAGE_TABLE_LEVEL_DESC` (`DXGKQAITYPE_PAGETABLELEVELDESC = 14`, `0x14` B)
/// matching native Blackwell `GMMU_FMT_VERSION_3` 47-bit hierarchy in implicit system memory (`SegmentId = 0`):
/// - Level 0 (`PT_4K`): 9 index bits (`[20:12]`, 512 x 8 B = 4 KiB)
/// - Level 1 (`PD0` dual PDE): 8 index bits (`[28:21]`, 256 x 16 B = 4 KiB)
/// - Level 2 (`PD1`): 9 index bits (`[37:29]`, 512 x 8 B = 4 KiB)
/// - Level 3 (`PD2` root): 9 index bits (`[46:38]`, 512 x 8 B = 4 KiB)
pub fn fill_page_table_level_desc(level_index: u16, out: &mut [u8]) -> Result<(), NvStatus> {
    if out.len() < 0x14 || level_index >= 4 {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    out.fill(0);
    let idx_bits: u32 = if level_index == 1 { 8 } else { 9 };
    // +0x00: PageTableIndexBitCount (9, 8, 9, 9 + 12 = 47 VA bits)
    out[0x00..0x04].copy_from_slice(&idx_bits.to_le_bytes());
    // +0x04: PageTableSegmentId = 0 (implicit CPU-accessible system memory segment)
    out[0x04..0x08].copy_from_slice(&0u32.to_le_bytes());
    // +0x08: PagingProcessPageTableSegmentId = 0 (implicit system memory segment)
    out[0x08..0x0c].copy_from_slice(&0u32.to_le_bytes());
    // +0x0c: PageTableSizeInBytes = 4096 (512*8B or 256*16B)
    out[0x0c..0x10].copy_from_slice(&0x1000u32.to_le_bytes());
    // +0x10: PageTableAlignmentInBytes = 4096
    out[0x10..0x14].copy_from_slice(&0x1000u32.to_le_bytes());
    Ok(())
}

/// Populates WDDM 2.7 / 3.0 / 3.2 extended capability structs (`HwSch`, `WorkGraphs`, `Paravirt`).
/// Live-verified `[O]` on RTX 5090 stock `621.01`: `KMTQAITYPE_WDDM_2_7_CAPS` returns `0x0000_000b`.
pub fn fill_wddm_ext_caps(out: &mut [u8]) -> Result<(), NvStatus> {
    if out.len() < 4 {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    out.fill(0);
    out[0..4].copy_from_slice(&0x0000_000bu32.to_le_bytes());
    Ok(())
}

/// Populates exact WDK `DXGK_NODEMETADATA` (`0x4a` B) for `DxgkDdiGetNodeMetadata`:
/// `+0x00` `EngineType`, `+0x04` `FriendlyName[32]` (UTF-16LE), `+0x44` `Flags`, `+0x48` `GpuMmuSupported`.
pub fn fill_node_metadata(node_ordinal: u32, out: &mut [u8]) -> Result<(), NvStatus> {
    if out.len() < 16 {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    out.fill(0);
    // DXGK_ENGINE_TYPE: 1=3D, 2=VideoDecode, 3=VideoEncode, 5=Copy, 7=Compute
    let (eng_type, name): (u32, &[u8]) = match node_ordinal {
        0 => (1, b"3D"),
        1 => (5, b"Copy"),
        2 => (5, b"Paging"),
        3 => (7, b"Compute"),
        4 => (2, b"VideoDecode"),
        5 => (3, b"VideoEncode"),
        _ => (7, b"Compute"),
    };
    out[0..4].copy_from_slice(&eng_type.to_le_bytes());
    if out.len() >= 0x44 {
        for (i, &ch) in name.iter().take(31).enumerate() {
            let off = 4 + i * 2;
            out[off] = ch;
            out[off + 1] = 0;
        }
    }
    if out.len() >= 0x49 {
        // +0x48: GpuMmuSupported = TRUE
        out[0x48] = 1;
    }
    Ok(())
}

/// Populates exact x64 WDK `DXGK_DRIVERCAPS` (`DXGKQAITYPE_DRIVERCAPS = 1`, `0x23c..0x250` B).
/// Offsets compiler-verified against WDK `10.0.28000.0\shared\d3dkmddi.h`.
pub fn fill_driver_caps_baseline(out: &mut [u8]) -> Result<(), NvStatus> {
    if out.len() < 0x154 {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    out.fill(0);
    // +0x000: HighestAcceptableAddress (48-bit positive physical address ceiling)
    out[0x000..0x008].copy_from_slice(&0x0000_FFFF_FFFF_FFFFu64.to_le_bytes());
    // +0x008: MaxAllocationListSlotId
    out[0x008..0x00C].copy_from_slice(&0x1000u32.to_le_bytes());
    // +0x010: ApertureSegmentCommitLimit (8 GiB shared system memory commit ceiling)
    out[0x010..0x018].copy_from_slice(&0x0000_0002_0000_0000u64.to_le_bytes());
    // +0x018: MaxPointerWidth / +0x01c: MaxPointerHeight / +0x020: PointerCaps (Monochrome|Color)
    out[0x018..0x01C].copy_from_slice(&64u32.to_le_bytes());
    out[0x01C..0x020].copy_from_slice(&64u32.to_le_bytes());
    out[0x020..0x024].copy_from_slice(&0x3u32.to_le_bytes());
    // +0x038: MaxQueuedFlipOnVSync = 1, +0x03c: FlipCaps (FlipOnVSyncMmIo bit 1 = 0x2)
    out[0x038..0x03C].copy_from_slice(&1u32.to_le_bytes());
    out[0x03C..0x040].copy_from_slice(&0x2u32.to_le_bytes());
    // +0x040: SchedulingCaps. HwQueuePacketCap (bits 7–10) allows one DMA packet per node.
    let scheduling_caps = 0x1du32 | (1 << 7);
    out[0x040..0x044].copy_from_slice(&scheduling_caps.to_le_bytes());
    // +0x044: MemoryManagementCaps (DedicatedPagingEngine bit 1 | VirtualAddressingSupported bit 5 | GpuMmuSupported bit 6 = 0x62)
    out[0x044..0x048].copy_from_slice(&0x0000_0062u32.to_le_bytes());
    // +0x048: MemoryManagementCaps.PagingNode = 2 (dedicated paging node separate from user Copy node 1)
    out[0x048..0x04C].copy_from_slice(&2u32.to_le_bytes());
    // +0x04c: GpuEngineTopology.NbAsymetricProcessingNodes = 4 (node 0 = 3D, node 1 = Copy, node 2 = Paging, node 3 = Compute)
    out[0x04C..0x050].copy_from_slice(&4u32.to_le_bytes());
    // +0x150: WDDMVersion = DXGKDDI_WDDMv2_6 (0x2600, enables AllowNotZeroed + ADAPTERPERFDATA)
    out[0x150..0x154].copy_from_slice(&0x2600u32.to_le_bytes());
    if out.len() >= 0x218 {
        // +0x210: GraphicsPreemptionGranularity = DMA_BUFFER_BOUNDARY (100)
        // +0x214: ComputePreemptionGranularity  = DMA_BUFFER_BOUNDARY (100)
        out[0x210..0x214].copy_from_slice(&100u32.to_le_bytes());
        out[0x214..0x218].copy_from_slice(&100u32.to_le_bytes());
    }
    if out.len() >= 0x219 {
        // +0x218: SupportNonVGA = TRUE (secondary GPU alongside VirtIO fallback display)
        out[0x218] = 1;
    }
    if out.len() >= 0x239 {
        // +0x238: SupportSurpriseRemoval = TRUE
        out[0x238] = 1;
    }
    Ok(())
}

/// Populates exact x64 WDK `DXGK_QUERYSEGMENTOUT4` (`DXGKQAITYPE_QUERYSEGMENT4 = 11`, `0x28` B)
/// header (`NbSegment = 1`: segment 1 = local VRAM; `PagingBufferSegmentId = 0` = implicit system memory,
/// `PagingBufferSize = 64 KiB`). WDDM 2.0 `VirtualAddressingSupported` uses implicit system memory
/// (`SegmentId = 0`) rather than legacy aperture segments.
pub fn fill_query_segment4_header(out: &mut [u8]) -> Result<(), NvStatus> {
    if out.len() < 0x28 {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    // +0x00: NbSegment = 2 (Segment 1 = local VRAM BAR1; Segment 2 = coherent SysMem Aperture)
    out[0x00..0x04].copy_from_slice(&2u32.to_le_bytes());
    // +0x10: PagingBufferSegmentId = 0 (implicit system memory)
    out[0x10..0x14].copy_from_slice(&0u32.to_le_bytes());
    // +0x14: PagingBufferSize = 64 KiB
    out[0x14..0x18].copy_from_slice(&0x1_0000u32.to_le_bytes());
    // +0x18: PagingBufferPrivateDataSize = 0
    out[0x18..0x1C].copy_from_slice(&0u32.to_le_bytes());
    // +0x20: Preserve caller stride (`0x58` on WDDM 2.0, `0x60`/`0x68` on newer OS builds); set 0x58 only if 0.
    let cur_stride = u64::from_le_bytes(out[0x20..0x28].try_into().unwrap());
    if cur_stride == 0 {
        out[0x20..0x28].copy_from_slice(&0x58u64.to_le_bytes());
    }
    Ok(())
}

/// Populates one x64 WDK `DXGK_SEGMENTDESCRIPTOR4` entry (`0x58`..`0x68` B):
/// - `seg_index == 0` (SegmentId 1): Local VRAM segment backed by live PCIe BAR1
/// - `seg_index == 1` (SegmentId 2): Shared system memory segment (`PopulatedFromSystemMemory | NonLocalBudgetGroup`)
pub fn fill_segment_descriptor4(
    seg_index: u32,
    bar1_phys: u64,
    bar1_size: u64,
    out: &mut [u8],
) -> Result<(), NvStatus> {
    if out.len() < 0x58 {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    out.fill(0);
    match seg_index {
        0 => {
            // CpuVisible (0x4) | LocalBudgetGroup (0x80000)
            let flags: u32 = if bar1_phys != 0 && bar1_size >= 0x10_0000 {
                0x0008_0004
            } else {
                0x0008_0000
            };
            // Report usable BAR1 VRAM aperture size capped at 30 GiB on 32 GiB RTX 5090
            // so WDDM allocations stay cleanly below top-of-VRAM GSP-RM WPR2/FRTS/heap.
            let sz: u64 = if bar1_size >= 0x10_0000 {
                bar1_size.min(0x0000_0007_8000_0000)
            } else {
                0x1000_0000
            };
            out[0x00..0x04].copy_from_slice(&flags.to_le_bytes());
            out[0x08..0x10].copy_from_slice(&0u64.to_le_bytes());
            out[0x10..0x18].copy_from_slice(&sz.to_le_bytes());
            out[0x18..0x20].copy_from_slice(&0u64.to_le_bytes());
            out[0x28..0x30].copy_from_slice(&bar1_phys.to_le_bytes());
        }
        1 => {
            // Aperture (0x1) | CacheCoherent (0x10) | NonLocalBudgetGroup (0x100000).
            // Under WDDM 2.0 GpuMmuSupported without AccessedPhysically, VidMm automatically
            // upgrades allocations targeting this aperture segment to implicit system memory
            // (SegmentId = 0) with real host physical PFNs, including ExistingSysMem.
            let flags: u32 = 0x0010_0011;
            let sz: u64 = 0x0000_0002_0000_0000; // 8 GiB shared system memory aperture
            out[0x00..0x04].copy_from_slice(&flags.to_le_bytes());
            out[0x08..0x10].copy_from_slice(&0u64.to_le_bytes());
            out[0x10..0x18].copy_from_slice(&sz.to_le_bytes());
            out[0x18..0x20].copy_from_slice(&sz.to_le_bytes());
            out[0x28..0x30].copy_from_slice(&0u64.to_le_bytes());
        }
        _ => return Err(NvStatus::INVALID_ARGUMENT),
    }
    Ok(())
}

/// Stateless/top-level escape entry point for `DxgkDdiEscape` (dispatches both `NVDA` and `NVWN`).
/// Live GSP-RM RPC transport hook used by `RmServer` when GSP-RM is online.
pub trait GspRpcForwarder {
    /// Sends an RPC `function` with in/out `payload` over the GSP-RM ring and returns
    /// the RPC's `NvStatus` result, updating `payload` in-place with the reply bytes.
    fn forward_rpc(&mut self, function: u32, payload: &mut [u8]) -> Result<NvStatus, NvStatus>;
}

/// Concrete `#![forbid(unsafe_code)]` GSP-RM ring forwarder built over `send_rpc_fragmented_620`
/// and `recv_rpc_reassembled_620` (`CONTINUATION_RECORD` `0x47` capable).
pub struct GspRingForwarder<'a, H: GspBootHost> {
    pub host: &'a mut H,
    pub indices: &'a mut RingIndices,
    pub cmdq_ring: &'a mut [u8],
    pub msgq_ring: &'a mut [u8],
    pub scratch: &'a mut [u8],
    pub max_rpc_bytes: usize,
    pub max_poll_iters: u32,
}

impl<H: GspBootHost> GspRpcForwarder for GspRingForwarder<'_, H> {
    #[inline(never)]
    fn forward_rpc(&mut self, function: u32, payload: &mut [u8]) -> Result<NvStatus, NvStatus> {
        let max_chunk = self
            .max_rpc_bytes
            .max(RPC_HEADER_BYTES + 64)
            .min(MSG_PAGE_BYTES.saturating_sub(0x38));
        let (start_seq, _pkts) = send_rpc_fragmented_620(
            self.host,
            self.indices,
            PRIMARY_QUEUE_ID,
            self.cmdq_ring,
            self.scratch,
            function,
            payload,
            0,
            max_chunk,
        )?;
        self.host.step_device(self.cmdq_ring, self.msgq_ring);
        for _ in 0..self.max_poll_iters.max(1) {
            match recv_rpc_reassembled_620(
                self.host,
                self.indices,
                PRIMARY_QUEUE_ID,
                self.msgq_ring,
                self.scratch,
                function,
                start_seq,
                payload,
            ) {
                Ok((st, _n)) => return Ok(st),
                Err(NvStatus::TIMEOUT) => {
                    self.host.step_device(self.cmdq_ring, self.msgq_ring);
                }
                Err(e) => return Err(e),
            }
        }
        Err(NvStatus::TIMEOUT)
    }
}

/// Dispatches an REA-verified 48-byte `NvlEscapeHeader` packet in-place, optionally forwarding
/// flat `RM_ALLOC`/`RM_CONTROL`/`RM_FREE`/`MAP_MEMORY_DMA`/`UNMAP_MEMORY_DMA` over live GSP-RM.
#[inline(never)]
pub fn dispatch_nvl_escape_with_gsp(
    server: &mut RmServer,
    identity: Option<ProbedIdentity>,
    mut gsp: Option<&mut dyn GspRpcForwarder>,
    buf: &mut [u8],
) -> Result<usize, NvStatus> {
    if buf.len() < NVL_ESC_HEADER_BYTES {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    let hdr = NvlEscapeHeader::decode(&buf[..NVL_ESC_HEADER_BYTES])
        .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
    if !hdr.is_valid_signature() {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    let total_size = hdr.size as usize;
    if total_size < NVL_ESC_HEADER_BYTES || total_size > buf.len() {
        return Err(NvStatus::INVALID_ARGUMENT);
    }

    let abi = identity.map_or(GspAbiVersion::R620, |id| id.gsp_abi);

    // First execute local state/unlock handling so client/object tables remain authoritative.
    let written = server.dispatch_nvl_escape(identity, buf)?;

    // If a live GSP-RM ring is online, forward supported flat RPCs while keeping pointer controls
    // (`gsp_pointer_controls::holds_user_pointer`) strictly CPU-RM local.
    if let Some(ref mut fwd) = gsp {
        let payload = &mut buf[NVL_ESC_HEADER_BYTES..total_size];
        match hdr.escape_id {
            esc_id::RM_ALLOC_INLINE => {
                if payload.len() >= RmAllocInlineHeader::SIZE {
                    let st = fwd.forward_rpc(gsp_func::GSP_RM_ALLOC, payload)?;
                    if let Ok(mut ah) =
                        RmAllocInlineHeader::decode(&payload[..RmAllocInlineHeader::SIZE])
                    {
                        ah.status = st.0;
                        let _ = ah.encode(&mut payload[..RmAllocInlineHeader::SIZE]);
                    }
                }
            }
            esc_id::RM_CONTROL_INLINE => {
                if payload.len() >= RmControlInlineHeader::SIZE {
                    if let Ok(mut ch) =
                        RmControlInlineHeader::decode(&payload[..RmControlInlineHeader::SIZE])
                    {
                        // Only forward flat controls when local unlock controls returned NOT_SUPPORTED
                        // or when the control is flat and not pointer-bearing.
                        let local_answered = ch.status == NvStatus::OK.0;
                        if !local_answered && gsp_pointer_controls::forwards_flat(abi, ch.cmd) {
                            let need = RmControlInlineHeader::SIZE + ch.params_size as usize;
                            if need <= payload.len() {
                                let st = fwd.forward_rpc(
                                    gsp_func::GSP_RM_CONTROL,
                                    &mut payload[RmControlInlineHeader::SIZE..need],
                                )?;
                                ch.status = st.0;
                                let _ = ch.encode(&mut payload[..RmControlInlineHeader::SIZE]);
                            }
                        }
                    }
                }
            }
            esc_id::RM_FREE => {
                let _ = fwd.forward_rpc(gsp_func::FREE, payload)?;
            }
            esc_id::RM_MAP_MEMORY_DMA => {
                let _ = fwd.forward_rpc(gsp_func::MAP_MEMORY_DMA, payload)?;
            }
            esc_id::RM_UNMAP_MEMORY_DMA => {
                let _ = fwd.forward_rpc(gsp_func::UNMAP_MEMORY_DMA, payload)?;
            }
            _ => {}
        }
    }
    Ok(written)
}

/// Top-level WDDM `DxgkDdiEscape` dispatcher with optional live GSP-RM RPC forwarding.
pub fn dispatch_escape_with_gsp(
    server: &mut RmServer,
    identity: Option<ProbedIdentity>,
    gsp: Option<&mut dyn GspRpcForwarder>,
    buf: &mut [u8],
) -> Result<usize, NvStatus> {
    if buf.len() < 4 {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    let sig = u32::from_le_bytes(buf[0..4].try_into().unwrap());
    if sig == NVL_ESC_SIGNATURE {
        dispatch_nvl_escape_with_gsp(server, identity, gsp, buf)
    } else if sig == NVWIN_ESCAPE_MAGIC {
        dispatch_native_escape(identity, buf)
    } else {
        Err(NvStatus::NOT_SUPPORTED)
    }
}

pub fn dispatch_escape(
    server: &mut RmServer,
    identity: Option<ProbedIdentity>,
    buf: &mut [u8],
) -> Result<usize, NvStatus> {
    dispatch_escape_with_gsp(server, identity, None, buf)
}

/// Dispatches an internal `nvdriver-windows` diagnostic escape buffer in-place.
pub fn dispatch_native_escape(
    identity: Option<ProbedIdentity>,
    buf: &mut [u8],
) -> Result<usize, NvStatus> {
    if buf.len() < EscapeHeader::SIZE {
        return Err(NvStatus::INVALID_ARGUMENT);
    }

    let mut hdr =
        EscapeHeader::decode(&buf[..EscapeHeader::SIZE]).map_err(|_| NvStatus::INVALID_ARGUMENT)?;
    if hdr.magic != NVWIN_ESCAPE_MAGIC {
        return Err(NvStatus::NOT_SUPPORTED);
    }

    let op = NativeEscapeOp::from_raw(hdr.op).ok_or(NvStatus::NOT_SUPPORTED)?;
    let payload = &mut buf[EscapeHeader::SIZE..];

    let written = match op {
        NativeEscapeOp::QueryVersion => {
            let n = DRIVER_VERSION.len().min(payload.len());
            payload[..n].copy_from_slice(&DRIVER_VERSION[..n]);
            hdr.payload_size = n as u32;
            hdr.status = NvStatus::OK.0;
            n
        }
        NativeEscapeOp::QueryChipIdentity => {
            if payload.len() < 16 {
                return Err(NvStatus::INVALID_ARGUMENT);
            }
            let Some(id) = identity else {
                hdr.status = NvStatus::OBJECT_NOT_FOUND.0;
                hdr.payload_size = 0;
                hdr.encode(&mut buf[..EscapeHeader::SIZE])
                    .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
                return Ok(EscapeHeader::SIZE);
            };
            payload[0..4].copy_from_slice(&id.boot0.to_le_bytes());
            payload[4..8].copy_from_slice(&id.boot42.to_le_bytes());
            payload[8..12].copy_from_slice(&id.boot_id.chip_id.to_le_bytes());
            payload[12..16].copy_from_slice(&(id.arch_family as u32).to_le_bytes());
            hdr.payload_size = 16;
            hdr.status = NvStatus::OK.0;
            16
        }
        NativeEscapeOp::RmAlloc | NativeEscapeOp::RmControl | NativeEscapeOp::RmFree => {
            hdr.payload_size = 0;
            hdr.status = NvStatus::NOT_SUPPORTED.0;
            0
        }
    };

    hdr.encode(&mut buf[..EscapeHeader::SIZE])
        .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
    Ok(EscapeHeader::SIZE + written)
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::gpu::chip_arch::{ArchFamily, BootId};
    use crate::gpu::gsp_boot::GspAbiVersion;
    use nv_win_abi::wddm::NVL_ESC_VERSION_1_2;
    use std::vec;

    #[test]
    fn bus_pci_info_reports_observed_adapter_identity_or_5090_default() {
        let mut rm = RmServer::new();
        let rtx5070 = PciConfigIdentity {
            mirror_base: 0x0009_2000,
            vendor_device: 0x2f04_10de,
            subsystem: 0x89e6_1043,
            revision: 0xa1,
        };
        let rtx5090 = PciConfigIdentity {
            mirror_base: 0x0009_2000,
            vendor_device: 0x2b85_10de,
            subsystem: 0x1761_19da,
            revision: 0xa1,
        };
        let synthetic_revision = PciConfigIdentity {
            revision: 0xb2,
            ..rtx5070
        };

        for (adapter_pci, expected) in [
            (Some(rtx5070), [0x2f04_10de, 0x89e6_1043, 0xa1, 0x2f04]),
            (
                Some(synthetic_revision),
                [0x2f04_10de, 0x89e6_1043, 0xb2, 0x2f04],
            ),
            (Some(rtx5090), [0x2b85_10de, 0x1761_19da, 0xa1, 0x2b85]),
            (None, [0x2b85_10de, 0x1761_19da, 0xa1, 0x2b85]),
        ] {
            rm.set_adapter_pci_config(adapter_pci);
            let mut params = [0xff; 16];
            assert_eq!(
                rm.dispatch_control_params(
                    None,
                    0,
                    0,
                    controls::cmd::NV2080_CTRL_CMD_BUS_GET_PCI_INFO,
                    &mut params,
                ),
                NvStatus::OK,
            );
            let actual = [
                u32::from_le_bytes(params[0..4].try_into().unwrap()),
                u32::from_le_bytes(params[4..8].try_into().unwrap()),
                u32::from_le_bytes(params[8..12].try_into().unwrap()),
                u32::from_le_bytes(params[12..16].try_into().unwrap()),
            ];
            assert_eq!(actual, expected, "adapter_pci={adapter_pci:?}");
        }
    }

    #[test]
    fn umdriver_private_reports_observed_rtx5070_identity() {
        let pci = crate::gpu::PciConfigIdentity {
            mirror_base: 0x0009_2000,
            vendor_device: 0x2f04_10de,
            subsystem: 0x89e6_1043,
            revision: 0xa1,
        };
        let vram_bytes = 12_820_938_752;
        let mut rm = RmServer::new();
        rm.set_adapter_pci_config(Some(pci));
        rm.set_vram_total(vram_bytes);

        let mut extended = vec![0; UMDRIVERPRIVATE_SIZE_621];
        extended[0xccf8..0xcd78].fill(0xff);
        rm.query_umdriver_private(None, 1, &mut extended).unwrap();
        for (offset, expected) in [
            (0x30, 0x2f04),
            (0x34, 0x89e6_1043),
            (0x38, 0xa1),
            (0x3c, 0x2f04_10de),
        ] {
            assert_eq!(
                u32::from_le_bytes(extended[offset..offset + 4].try_into().unwrap()),
                expected
            );
        }
        assert_eq!(
            u64::from_le_bytes(extended[0xb968..0xb970].try_into().unwrap()),
            vram_bytes
        );
        assert_eq!(
            u32::from_le_bytes(extended[0x022f..0x0233].try_into().unwrap()),
            48
        );
        assert_eq!(
            u32::from_le_bytes(extended[0x02d7..0x02db].try_into().unwrap()),
            48 * 128
        );
        let mut gr_info = [0u8; 12];
        gr_info[0..4].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            rm.dispatch_control_params(
                None,
                0,
                0,
                controls::cmd::NV2080_CTRL_CMD_GR_GET_INFO_V2,
                &mut gr_info,
            ),
            NvStatus::OK
        );
        assert_eq!(u32::from_le_bytes(gr_info[8..12].try_into().unwrap()), 48);
        let (name, _) = extended[0xccf8..0xcd78].as_chunks::<2>();
        let name = name
            .iter()
            .copied()
            .map(u16::from_le_bytes)
            .take_while(|unit| *unit != 0)
            .collect::<std::vec::Vec<_>>();
        assert_eq!(
            std::string::String::from_utf16(&name).unwrap(),
            "NVIDIA GeForce RTX 5070"
        );
        let mut kmd = [0; KmdAdapterInfo::SIZE];
        rm.handle_kmd_adapter_info(None, &mut kmd).unwrap();
        assert!(kmd[0x50..].starts_with(b"NVIDIA GeForce RTX 5070\0"));

        let mut compact = vec![0; UMDRIVERPRIVATE_COMPACT_SIZE];
        rm.query_umdriver_private(None, 1, &mut compact).unwrap();
        assert_eq!(
            u32::from_le_bytes(compact[0x34..0x38].try_into().unwrap()),
            0x2f04
        );

        let mut rtx5090_pci = pci;
        rtx5090_pci.vendor_device = 0x2b85_10de;
        rm.set_adapter_pci_config(Some(rtx5090_pci));
        gr_info[8..12].fill(0);
        assert_eq!(
            rm.dispatch_control_params(
                None,
                0,
                0,
                controls::cmd::NV2080_CTRL_CMD_GR_GET_INFO_V2,
                &mut gr_info,
            ),
            NvStatus::OK
        );
        assert_eq!(u32::from_le_bytes(gr_info[8..12].try_into().unwrap()), 170);

        rm.set_adapter_pci_config(None);
        extended.fill(0);
        rm.query_umdriver_private(None, 1, &mut extended).unwrap();
        assert_eq!(
            u32::from_le_bytes(extended[0x30..0x34].try_into().unwrap()),
            0x2b85
        );
        assert_eq!(
            u64::from_le_bytes(extended[0xb968..0xb970].try_into().unwrap()),
            32_607 * 1024 * 1024
        );
        assert_eq!(
            u32::from_le_bytes(extended[0x022f..0x0233].try_into().unwrap()),
            170
        );
        assert_eq!(
            u32::from_le_bytes(extended[0x02d7..0x02db].try_into().unwrap()),
            170 * 128
        );
        gr_info[8..12].fill(0);
        assert_eq!(
            rm.dispatch_control_params(
                None,
                0,
                0,
                controls::cmd::NV2080_CTRL_CMD_GR_GET_INFO_V2,
                &mut gr_info,
            ),
            NvStatus::OK
        );
        assert_eq!(u32::from_le_bytes(gr_info[8..12].try_into().unwrap()), 170);
    }

    #[test]
    fn rm_server_alloc_dup_control_free_over_admin_ioctl() {
        let mut srv = RmServer::new();

        // 1. AllocRoot via 0x05000003 wrapped in 12B NvAdminIoctlHeader (0x5c bytes)
        let mut alloc_root_buf = [0u8; 0x5c];
        NvAdminIoctlHeader {
            adapter_id: 1,
            flags: 0,
            escape_size: 0x50,
        }
        .encode(&mut alloc_root_buf[..12])
        .unwrap();
        NvlEscapeHeader {
            signature: NVL_ESC_SIGNATURE,
            version: NVL_ESC_VERSION_1_2,
            size: 0x50,
            client_signature: NVL_ESC_CLIENT_SIGNATURE,
            escape_id: esc_id::RM_ALLOC_NVOS21,
            reserved0: [0; 3],
            context_id: 0,
            reserved1: [0; 3],
        }
        .encode(&mut alloc_root_buf[12..12 + 0x30])
        .unwrap();
        RmAlloc21 {
            h_root: 0,
            h_parent: 0,
            h_new: 0,
            class: rm_class::NV01_ROOT_CLIENT,
            params: 0,
            status: 0,
            _pad: 0,
        }
        .encode(&mut alloc_root_buf[12 + 0x30..0x5c])
        .unwrap();

        let written = srv.dispatch_admin_ioctl(None, &mut alloc_root_buf).unwrap();
        assert_eq!(written, 0x5c);
        let root_resp = RmAlloc21::decode(&alloc_root_buf[12 + 0x30..0x5c]).unwrap();
        assert_eq!(root_resp.status, NvStatus::OK.0);
        let h_client = root_resp.h_root;
        assert_ne!(h_client, 0);

        // 2. Alloc NV01_DEVICE_0 via 0x05000021 (NVOS64)
        let mut alloc_dev_buf = [0u8; 0x60];
        NvlEscapeHeader {
            signature: NVL_ESC_SIGNATURE,
            version: NVL_ESC_VERSION_1_2,
            size: 0x60,
            client_signature: NVL_ESC_CLIENT_SIGNATURE,
            escape_id: esc_id::RM_ALLOC_WITH_RIGHTS,
            reserved0: [0; 3],
            context_id: 0,
            reserved1: [0; 3],
        }
        .encode(&mut alloc_dev_buf[..0x30])
        .unwrap();
        RmAlloc {
            h_root: h_client,
            h_parent: h_client,
            h_new: 0x1001,
            class: rm_class::NV01_DEVICE_0,
            params: 0,
            rights: 0,
            params_size: 0,
            flags: 0,
            status: 0,
        }
        .encode(&mut alloc_dev_buf[0x30..0x60])
        .unwrap();

        srv.dispatch_nvl_escape(None, &mut alloc_dev_buf).unwrap();
        let dev_resp = RmAlloc::decode(&alloc_dev_buf[0x30..0x60]).unwrap();
        assert_eq!(dev_resp.status, NvStatus::OK.0);

        // 3. Free client root via 0x0500000c (NVOS00)
        let mut free_buf = [0u8; 0x40];
        NvlEscapeHeader {
            signature: NVL_ESC_SIGNATURE,
            version: NVL_ESC_VERSION_1_2,
            size: 0x40,
            client_signature: NVL_ESC_CLIENT_SIGNATURE,
            escape_id: esc_id::RM_FREE,
            reserved0: [0; 3],
            context_id: 0,
            reserved1: [0; 3],
        }
        .encode(&mut free_buf[..0x30])
        .unwrap();
        RmFree {
            h_root: h_client,
            h_parent: h_client,
            h_object: h_client,
            status: 0,
        }
        .encode(&mut free_buf[0x30..0x40])
        .unwrap();
        srv.dispatch_nvl_escape(None, &mut free_buf).unwrap();
        let free_resp = RmFree::decode(&free_buf[0x30..0x40]).unwrap();
        assert_eq!(free_resp.status, NvStatus::OK.0);
    }

    #[test]
    fn fills_umdriver_private_for_gb202() {
        let boot42 = (0x1b2 << 20) | (0xa << 16) | (0x1 << 12);
        let id = ProbedIdentity {
            boot0: 0,
            boot42,
            boot_id: BootId::decode(0, boot42),
            arch_family: ArchFamily::Blackwell2,
            gsp_abi: GspAbiVersion::R620,
            gsp_firmware: Some("gsp_ga10x.bin"),
        };
        let mut out = vec![0u8; UMDRIVERPRIVATE_SIZE_621];
        out[0..4].copy_from_slice(&NVL_ESC_SIGNATURE.to_le_bytes());
        out[0x0c..0x10].copy_from_slice(&NVL_ESC_CLIENT_SIGNATURE.to_le_bytes());

        fill_umdriver_private(Some(id), 1, 0x0100, &mut out).unwrap();
        assert_eq!(u32::from_le_bytes(out[0x1c..0x20].try_into().unwrap()), 0);
        assert_eq!(
            u32::from_le_bytes(out[0x3df8..0x3dfc].try_into().unwrap()),
            1
        );
        assert_eq!(
            u32::from_le_bytes(out[0x3e04..0x3e08].try_into().unwrap()),
            0x0100
        );
    }

    fn make_nvl_hdr(escape_id: u32, size: u32) -> NvlEscapeHeader {
        NvlEscapeHeader {
            signature: NVL_ESC_SIGNATURE,
            version: NVL_ESC_VERSION_1_2,
            size,
            client_signature: NVL_ESC_CLIENT_SIGNATURE,
            escape_id,
            reserved0: [0; 3],
            context_id: 0,
            reserved1: [0; 3],
        }
    }

    #[test]
    fn gl_caps_124_clears_the_observed_rtx5070_request_payload() {
        let mut server = RmServer::new();
        let mut packet = [0xa5; NVL_ESC_HEADER_BYTES + 0x18];
        let mut header = make_nvl_hdr(esc_id::KMD_QUERY_GL_CAPS_124, packet.len() as u32);
        header.client_signature = 0x4e56_474c; // NVGL
        header.encode(&mut packet[..NVL_ESC_HEADER_BYTES]).unwrap();

        assert_eq!(
            dispatch_escape_with_gsp(&mut server, None, None, &mut packet),
            Ok(packet.len())
        );
        assert_eq!(&packet[NVL_ESC_HEADER_BYTES..], &[0; 0x18]);
        assert_eq!(
            u32::from_le_bytes(packet[0x2c..0x30].try_into().unwrap()),
            NVL_ESC_STATUS_SUCCESS
        );
    }

    #[test]
    fn wave5_full_rm_0500_and_kmd_adapter_info_escapes() {
        let mut srv = RmServer::new();
        let boot42 = (0x1b2 << 20) | (0xa << 16) | (0x1 << 12);
        let gb202 = ProbedIdentity {
            boot0: 0,
            boot42,
            boot_id: BootId::decode(0, boot42),
            arch_family: ArchFamily::Blackwell2,
            gsp_abi: GspAbiVersion::R620,
            gsp_firmware: Some("gsp_ga10x.bin"),
        };

        // 1. 0x01000001 KMD_ADAPTER_INFO (0xc0 B over D3DKMTEscape)
        let mut kmd_buf = [0u8; 0xc0];
        make_nvl_hdr(esc_id::KMD_ADAPTER_INFO, 0xc0)
            .encode(&mut kmd_buf[..0x30])
            .unwrap();
        assert_eq!(
            srv.dispatch_nvl_escape(Some(gb202), &mut kmd_buf).unwrap(),
            0xc0
        );
        assert_eq!(
            u32::from_le_bytes(kmd_buf[0x2c..0x30].try_into().unwrap()),
            NVL_ESC_STATUS_SUCCESS
        );
        let kmd_info = KmdAdapterInfo::decode(&kmd_buf[0x30..0xc0]).unwrap();
        assert_eq!(kmd_info.driver_version_num, 62147);
        assert!(kmd_info.branch_name.starts_with(b"r620_97-3\0"));
        assert!(kmd_info
            .adapter_name
            .starts_with(b"NVIDIA GeForce RTX 5090\0"));

        // 2. 0x0500002a RM_ALLOC_INLINE for NV01_ROOT_CLIENT (0x4c B = 0x30 + 0x18 + 4)
        let mut alloc_inline = [0u8; 0x4c];
        make_nvl_hdr(esc_id::RM_ALLOC_INLINE, 0x4c)
            .encode(&mut alloc_inline[..0x30])
            .unwrap();
        RmAllocInlineHeader {
            h_root: 0,
            h_parent: 0,
            h_new: 0,
            class: rm_class::NV01_ROOT_CLIENT,
            params_size: 4,
            status: 0,
        }
        .encode(&mut alloc_inline[0x30..0x48])
        .unwrap();
        srv.dispatch_nvl_escape(Some(gb202), &mut alloc_inline)
            .unwrap();
        let h_client = u32::from_le_bytes(alloc_inline[0x48..0x4c].try_into().unwrap());
        assert_ne!(h_client, 0);

        // 3. 0x0500000b RM_CONFIG_GET (0x44 B)
        let mut cfg_buf = [0u8; 0x44];
        make_nvl_hdr(esc_id::RM_CONFIG_GET, 0x44)
            .encode(&mut cfg_buf[..0x30])
            .unwrap();
        RmConfigGet {
            h_client,
            h_device: 0x1001,
            index: 1,
            value: 0,
            status: 0,
        }
        .encode(&mut cfg_buf[0x30..0x44])
        .unwrap();
        srv.dispatch_nvl_escape(Some(gb202), &mut cfg_buf).unwrap();
        let cfg_resp = RmConfigGet::decode(&cfg_buf[0x30..0x44]).unwrap();
        assert_eq!(cfg_resp.status, NvStatus::OK.0);
        assert_eq!(cfg_resp.value, 0x1b2);

        // 4. 0x05000010 RM_VID_HEAP_CONTROL (0xe8 B)
        let mut heap_buf = [0u8; 0xe8];
        make_nvl_hdr(esc_id::RM_VID_HEAP_CONTROL, 0xe8)
            .encode(&mut heap_buf[..0x30])
            .unwrap();
        heap_buf[0x30..0x34].copy_from_slice(&h_client.to_le_bytes());
        heap_buf[0x38..0x3c].copy_from_slice(&2u32.to_le_bytes()); // ALLOC_SIZE
        heap_buf[0x68..0x70].copy_from_slice(&(0x10_0000u64).to_le_bytes());
        srv.dispatch_nvl_escape(Some(gb202), &mut heap_buf).unwrap();
        let heap_resp = RmVidHeapControl::decode(&heap_buf[0x30..0xe8]).unwrap();
        assert_eq!(heap_resp.status, NvStatus::OK.0);
        assert_eq!(heap_resp.total, 32u64 << 30);
        assert_eq!(heap_resp.free, (32u64 << 30) - 0x10_0000);

        // 5. 0x05000020 RM_ALLOC_MEMORY64 + 0x05000018 RM_MAP_MEMORY + 0x0500001b/1c DMA map/unmap
        let mut mem_buf = [0u8; 0x70];
        make_nvl_hdr(esc_id::RM_ALLOC_MEMORY64, 0x70)
            .encode(&mut mem_buf[..0x30])
            .unwrap();
        RmAllocMemory64 {
            h_root: h_client,
            h_object_parent: h_client,
            h_object_new: 0x3001,
            h_class: 0x0040,
            flags: 0,
            _pad0: 0,
            p_memory: 0,
            limit: 0x1_0000,
            reserved0: 0,
            reserved1: 0,
            status: 0,
            _pad1: 0,
        }
        .encode(&mut mem_buf[0x30..0x70])
        .unwrap();
        srv.dispatch_nvl_escape(Some(gb202), &mut mem_buf).unwrap();
        assert_eq!(
            RmAllocMemory64::decode(&mem_buf[0x30..0x70])
                .unwrap()
                .status,
            NvStatus::OK.0
        );

        let mut map_dma = [0u8; 0x60];
        make_nvl_hdr(esc_id::RM_MAP_MEMORY_DMA, 0x60)
            .encode(&mut map_dma[..0x30])
            .unwrap();
        RmMapMemoryDma {
            h_client,
            h_device: h_client,
            h_dma: 0x4001,
            h_memory: 0x3001,
            offset: 0,
            length: 0x1_0000,
            dma_offset: 0,
            status: 0,
            flags: 0,
        }
        .encode(&mut map_dma[0x30..0x60])
        .unwrap();
        srv.dispatch_nvl_escape(Some(gb202), &mut map_dma).unwrap();
        let dma_resp = RmMapMemoryDma::decode(&map_dma[0x30..0x60]).unwrap();
        assert_eq!(dma_resp.status, NvStatus::OK.0);
        assert!(dma_resp.dma_offset >= GPU_VA_BASE);

        let mut unmap_dma = [0u8; 0x50];
        make_nvl_hdr(esc_id::RM_UNMAP_MEMORY_DMA, 0x50)
            .encode(&mut unmap_dma[..0x30])
            .unwrap();
        RmUnmapMemoryDma {
            h_client,
            h_device: h_client,
            h_dma: 0x4001,
            h_memory: 0x3001,
            dma_offset: dma_resp.dma_offset,
            status: 0,
            flags: 0,
        }
        .encode(&mut unmap_dma[0x30..0x50])
        .unwrap();
        srv.dispatch_nvl_escape(Some(gb202), &mut unmap_dma)
            .unwrap();
        assert_eq!(
            RmUnmapMemoryDma::decode(&unmap_dma[0x30..0x50])
                .unwrap()
                .status,
            NvStatus::OK.0
        );

        // 6. 0x0500001d ALLOC_CONTEXT_DMA2 + 0x0500001e BIND_CONTEXT_DMA + 0x0500002c SHARE
        let mut ctx_buf = [0u8; 0x68];
        make_nvl_hdr(esc_id::RM_ALLOC_CONTEXT_DMA2, 0x68)
            .encode(&mut ctx_buf[..0x30])
            .unwrap();
        RmAllocContextDma2 {
            h_object_parent: h_client,
            h_sub_device: 0,
            h_object_new: 0x5001,
            h_class: 0x0002,
            flags: 0,
            selector: 0,
            h_memory: 0x3001,
            _pad0: 0,
            offset: 0,
            limit: 0x1_0000,
            status: 0,
            _pad1: 0,
        }
        .encode(&mut ctx_buf[0x30..0x68])
        .unwrap();
        srv.dispatch_nvl_escape(Some(gb202), &mut ctx_buf).unwrap();
        assert_eq!(
            RmAllocContextDma2::decode(&ctx_buf[0x30..0x68])
                .unwrap()
                .status,
            NvStatus::OK.0
        );

        let mut bind_buf = [0u8; 0x40];
        make_nvl_hdr(esc_id::RM_BIND_CONTEXT_DMA, 0x40)
            .encode(&mut bind_buf[..0x30])
            .unwrap();
        RmBindContextDma {
            h_client,
            h_channel: 0x6001,
            h_ctx_dma: 0x5001,
            status: 0,
        }
        .encode(&mut bind_buf[0x30..0x40])
        .unwrap();
        srv.dispatch_nvl_escape(Some(gb202), &mut bind_buf).unwrap();
        assert_eq!(
            RmBindContextDma::decode(&bind_buf[0x30..0x40])
                .unwrap()
                .status,
            NvStatus::OK.0
        );

        let mut share_buf = [0u8; 0x48];
        make_nvl_hdr(esc_id::RM_SHARE, 0x48)
            .encode(&mut share_buf[..0x30])
            .unwrap();
        RmShare {
            h_client,
            h_object: 0x3001,
            share_policy: 1,
            status: 0,
            _pad: 0,
        }
        .encode(&mut share_buf[0x30..0x48])
        .unwrap();
        srv.dispatch_nvl_escape(Some(gb202), &mut share_buf)
            .unwrap();
        assert_eq!(
            RmShare::decode(&share_buf[0x30..0x48]).unwrap().status,
            NvStatus::OK.0
        );
    }

    #[test]
    fn wave6_rm_controls_for_gb202_and_gv100_preserve_unlocks() {
        use controls::{
            cmd, NVENC_SESSIONS_UNLIMITED, P2P_CAPS_UNLOCKED_MASK, SYSTEM_FEATURES_UNLOCKED_MASK,
        };

        let mut srv = RmServer::new();
        let gb202_boot42 = (0x1b2 << 20) | (0xa << 16) | (0x1 << 12);
        let gb202 = ProbedIdentity {
            boot0: 0,
            boot42: gb202_boot42,
            boot_id: BootId::decode(0, gb202_boot42),
            arch_family: ArchFamily::Blackwell2,
            gsp_abi: GspAbiVersion::R620,
            gsp_firmware: Some("gsp_ga10x.bin"),
        };
        let gv100_boot0 = (0x140 << 20) | (0xa << 4) | 0x1;
        let gv100_boot42 = (0x140 << 20) | (0xa << 16) | (0x1 << 12);
        let gv100 = ProbedIdentity {
            boot0: gv100_boot0,
            boot42: gv100_boot42,
            boot_id: BootId::decode(gv100_boot0, gv100_boot42),
            arch_family: ArchFamily::Volta,
            gsp_abi: GspAbiVersion::R580,
            gsp_firmware: None,
        };

        // Allocate client via 0x0500002a RM_ALLOC_INLINE
        let mut root = [0u8; 0x4c];
        make_nvl_hdr(esc_id::RM_ALLOC_INLINE, 0x4c)
            .encode(&mut root[..0x30])
            .unwrap();
        RmAllocInlineHeader {
            h_root: 0,
            h_parent: 0,
            h_new: 0,
            class: rm_class::NV01_ROOT_CLIENT,
            params_size: 4,
            status: 0,
        }
        .encode(&mut root[0x30..0x48])
        .unwrap();
        srv.dispatch_nvl_escape(Some(gb202), &mut root).unwrap();
        let h_client = u32::from_le_bytes(root[0x48..0x4c].try_into().unwrap());

        let run_ctrl = |srv: &mut RmServer, id: ProbedIdentity, c: u32, params: &mut [u8]| {
            let total = 0x30 + RmControlInlineHeader::SIZE + params.len();
            let mut pkt = vec![0u8; total];
            make_nvl_hdr(esc_id::RM_CONTROL_INLINE, total as u32)
                .encode(&mut pkt[..0x30])
                .unwrap();
            RmControlInlineHeader {
                h_client,
                h_object: h_client,
                cmd: c,
                params_size: params.len() as u32,
                status: 0,
            }
            .encode(&mut pkt[0x30..0x44])
            .unwrap();
            pkt[0x44..total].copy_from_slice(params);
            srv.dispatch_nvl_escape(Some(id), &mut pkt).unwrap();
            let rsp = RmControlInlineHeader::decode(&pkt[0x30..0x44]).unwrap();
            assert_eq!(rsp.status, NvStatus::OK.0);
            params.copy_from_slice(&pkt[0x44..total]);
        };

        // 1. Unlocked P2P + system features
        let mut p2p = [0u8; 16];
        run_ctrl(
            &mut srv,
            gb202,
            cmd::NV0000_CTRL_CMD_SYSTEM_GET_P2P_CAPS_V2,
            &mut p2p,
        );
        assert_eq!(
            u32::from_le_bytes(p2p[8..12].try_into().unwrap()),
            P2P_CAPS_UNLOCKED_MASK
        );

        let mut feat = [0u8; 4];
        run_ctrl(
            &mut srv,
            gb202,
            cmd::NV0000_CTRL_CMD_SYSTEM_GET_FEATURES,
            &mut feat,
        );
        assert_eq!(u32::from_le_bytes(feat), SYSTEM_FEATURES_UNLOCKED_MASK);

        // 2. GB202 (RTX 5090): Arch, GR (170 SMs, CC 12.0), FB (32 GiB + ReBAR), GPU_INFO (unlimited NVENC + unpriv profiling), GSP=1
        let mut arch = [0u8; 12];
        run_ctrl(
            &mut srv,
            gb202,
            cmd::NV2080_CTRL_CMD_MC_GET_ARCH_INFO,
            &mut arch,
        );
        assert_eq!(u32::from_le_bytes(arch[0..4].try_into().unwrap()), 0x1b0);
        assert_eq!(u32::from_le_bytes(arch[4..8].try_into().unwrap()), 0x2);

        let mut gr = [0u8; 4 + 3 * 8];
        gr[0..4].copy_from_slice(&3u32.to_le_bytes());
        gr[4..8].copy_from_slice(&0u32.to_le_bytes()); // SM count
        gr[12..16].copy_from_slice(&3u32.to_le_bytes()); // CC major
        gr[20..24].copy_from_slice(&4u32.to_le_bytes()); // CC minor
        run_ctrl(
            &mut srv,
            gb202,
            cmd::NV2080_CTRL_CMD_GR_GET_INFO_V2,
            &mut gr,
        );
        assert_eq!(u32::from_le_bytes(gr[8..12].try_into().unwrap()), 170);
        assert_eq!(u32::from_le_bytes(gr[16..20].try_into().unwrap()), 12);
        assert_eq!(u32::from_le_bytes(gr[24..28].try_into().unwrap()), 0);

        let mut gpu_info = [0u8; 4 + 2 * 8];
        gpu_info[0..4].copy_from_slice(&2u32.to_le_bytes());
        gpu_info[4..8].copy_from_slice(&0x14u32.to_le_bytes()); // NVENC sessions
        gpu_info[12..16].copy_from_slice(&0x15u32.to_le_bytes()); // unpriv profiling
        run_ctrl(
            &mut srv,
            gb202,
            cmd::NV2080_CTRL_CMD_GPU_GET_INFO_V2,
            &mut gpu_info,
        );
        assert_eq!(
            u32::from_le_bytes(gpu_info[8..12].try_into().unwrap()),
            NVENC_SESSIONS_UNLIMITED
        );
        assert_eq!(u32::from_le_bytes(gpu_info[16..20].try_into().unwrap()), 1);

        let mut gsp_gb202 = [0u8; 4];
        run_ctrl(
            &mut srv,
            gb202,
            cmd::NV2080_CTRL_CMD_GSP_GET_FEATURES,
            &mut gsp_gb202,
        );
        assert_eq!(u32::from_le_bytes(gsp_gb202), 1);

        // 3. GV100 (Tesla V100): Pre-GSP=0, 80 SMs, CC 7.0, 4096-bit HBM2 bus, thermal 38 C
        let mut gsp_gv100 = [0u8; 4];
        run_ctrl(
            &mut srv,
            gv100,
            cmd::NV2080_CTRL_CMD_GSP_GET_FEATURES,
            &mut gsp_gv100,
        );
        assert_eq!(u32::from_le_bytes(gsp_gv100), 0);

        let mut fb_gv100 = [0u8; 4 + 8];
        fb_gv100[0..4].copy_from_slice(&1u32.to_le_bytes());
        fb_gv100[4..8].copy_from_slice(&0x07u32.to_le_bytes()); // bus width
        run_ctrl(
            &mut srv,
            gv100,
            cmd::NV2080_CTRL_CMD_FB_GET_INFO_V2,
            &mut fb_gv100,
        );
        assert_eq!(
            u32::from_le_bytes(fb_gv100[8..12].try_into().unwrap()),
            4096
        );

        let mut therm = [0u8; 8];
        run_ctrl(
            &mut srv,
            gv100,
            cmd::NV2080_CTRL_CMD_THERMAL_GET_TEMPERATURE,
            &mut therm,
        );
        assert_eq!(u32::from_le_bytes(therm[4..8].try_into().unwrap()), 38);
    }

    #[test]
    fn wave8_gsp_ring_forwarding_handles_fragmentation_and_pointer_interception() {
        use crate::gpu::gsp_rpc::{
            pack_message_620, unpack_message_620, ContinuationSplitter, RpcHeader,
            MSG_ELEM_HDR_620_NO_ENC, NVDM_TYPE_RM_RPC, NV_PGSP_CMDQ_TAIL_0, NV_PGSP_MSGQ_TAIL_0,
            NV_PGSP_QUEUE_HEAD_0, NV_PGSP_QUEUE_TAIL_0,
        };
        use crate::gpu::gsp_transport::{read_ring_pages, write_ring_pages};
        use crate::gpu::MmioAccess;

        struct MockGspRpcHost {
            cmdq_head: u32,
            cmdq_tail: u32,
            msgq_head: u32,
            msgq_tail: u32,
            ring_pages: u32,
            forwarded_funcs: std::vec::Vec<u32>,
        }

        impl MmioAccess for MockGspRpcHost {
            fn read32(&self, offset: u32) -> u32 {
                match offset {
                    NV_PGSP_QUEUE_HEAD_0 => self.cmdq_head,
                    NV_PGSP_CMDQ_TAIL_0 => self.cmdq_tail,
                    NV_PGSP_QUEUE_TAIL_0 => self.msgq_head,
                    NV_PGSP_MSGQ_TAIL_0 => self.msgq_tail,
                    _ => 0,
                }
            }
            fn write32(&mut self, offset: u32, value: u32) {
                match offset {
                    NV_PGSP_QUEUE_HEAD_0 => self.cmdq_head = value,
                    NV_PGSP_MSGQ_TAIL_0 => self.msgq_tail = value,
                    _ => {}
                }
            }
        }

        impl GspBootHost for MockGspRpcHost {
            fn step_device(&mut self, cmdq_ring: &[u8], msgq_ring: &mut [u8]) {
                let mut tmp = vec![0u8; MSG_PAGE_BYTES];
                let mut reasm_buf = vec![0u8; 4096];
                let mut total_len = 0usize;
                let mut orig_func = 0u32;
                let mut orig_seq = 0u32;
                let mut saw_any = false;

                while self.cmdq_tail != self.cmdq_head {
                    read_ring_pages(cmdq_ring, self.ring_pages, self.cmdq_tail, 1, &mut tmp)
                        .unwrap();
                    let (_t, rpc, pl) = unpack_message_620(&tmp, false).unwrap();
                    self.cmdq_tail = (self.cmdq_tail + 1) % self.ring_pages;
                    if !saw_any {
                        orig_func = rpc.function;
                        orig_seq = rpc.sequence;
                        saw_any = true;
                    }
                    reasm_buf[total_len..total_len + pl.len()].copy_from_slice(pl);
                    total_len += pl.len();
                }

                if saw_any {
                    self.forwarded_funcs.push(orig_func);
                    if orig_func == gsp_func::GSP_RM_CONTROL && total_len >= 4 {
                        reasm_buf[0..4].copy_from_slice(&0xCAFE_BABEu32.to_le_bytes());
                    }
                    let mut splitter = ContinuationSplitter::new(
                        orig_func,
                        &reasm_buf[..total_len],
                        orig_seq,
                        0,
                        128,
                    )
                    .unwrap();
                    while let Some((mut rhdr, chunk)) = splitter.next_chunk() {
                        rhdr.rpc_result = NvStatus::OK.0;
                        let mut pkt = vec![0u8; MSG_PAGE_BYTES];
                        let (n, _) =
                            pack_message_620(&mut pkt, NVDM_TYPE_RM_RPC, &rhdr, chunk, false, None)
                                .unwrap();
                        self.msgq_head =
                            write_ring_pages(msgq_ring, self.ring_pages, self.msgq_head, &pkt[..n])
                                .unwrap();
                    }
                }
            }
        }

        let mut srv = RmServer::new();
        let boot42 = (0x1b2 << 20) | (0xa << 16) | (0x1 << 12);
        let gb202 = ProbedIdentity {
            boot0: 0,
            boot42,
            boot_id: BootId::decode(0, boot42),
            arch_family: ArchFamily::Blackwell2,
            gsp_abi: GspAbiVersion::R620,
            gsp_firmware: Some("gsp_ga10x.bin"),
        };

        let mut host = MockGspRpcHost {
            cmdq_head: 0,
            cmdq_tail: 0,
            msgq_head: 0,
            msgq_tail: 0,
            ring_pages: 16,
            forwarded_funcs: vec![],
        };
        let mut indices = RingIndices::new(16);
        let mut cmdq = vec![0u8; 16 * MSG_PAGE_BYTES];
        let mut msgq = vec![0u8; 16 * MSG_PAGE_BYTES];
        let mut scratch = vec![0u8; MSG_PAGE_BYTES];

        let mut fwd = GspRingForwarder {
            host: &mut host,
            indices: &mut indices,
            cmdq_ring: &mut cmdq,
            msgq_ring: &mut msgq,
            scratch: &mut scratch,
            max_rpc_bytes: 128, // Force multi-packet CONTINUATION_RECORD fragmentation!
            max_poll_iters: 16,
        };

        // 1. Alloc client root -> forwards GSP_RM_ALLOC (0x67)
        let mut root = [0u8; 0x4c];
        make_nvl_hdr(esc_id::RM_ALLOC_INLINE, 0x4c)
            .encode(&mut root[..0x30])
            .unwrap();
        RmAllocInlineHeader {
            h_root: 0,
            h_parent: 0,
            h_new: 0,
            class: rm_class::NV01_ROOT_CLIENT,
            params_size: 4,
            status: 0,
        }
        .encode(&mut root[0x30..0x48])
        .unwrap();
        dispatch_escape_with_gsp(&mut srv, Some(gb202), Some(&mut fwd), &mut root).unwrap();
        let h_client = u32::from_le_bytes(root[0x48..0x4c].try_into().unwrap());
        assert_ne!(h_client, 0);

        // 2. Flat control (`0x2080_0199`, 256B -> fragmented!) not handled locally forwards to GSP.
        let flat_len = 0x30 + RmControlInlineHeader::SIZE + 256;
        let mut flat_ctrl = vec![0u8; flat_len];
        make_nvl_hdr(esc_id::RM_CONTROL_INLINE, flat_len as u32)
            .encode(&mut flat_ctrl[..0x30])
            .unwrap();
        RmControlInlineHeader {
            h_client,
            h_object: h_client,
            cmd: 0x2080_0199,
            params_size: 256,
            status: 0,
        }
        .encode(&mut flat_ctrl[0x30..0x44])
        .unwrap();
        dispatch_escape_with_gsp(&mut srv, Some(gb202), Some(&mut fwd), &mut flat_ctrl).unwrap();
        let rsp_hdr = RmControlInlineHeader::decode(&flat_ctrl[0x30..0x44]).unwrap();
        assert_eq!(rsp_hdr.status, NvStatus::OK.0);
        assert_eq!(
            u32::from_le_bytes(flat_ctrl[0x44..0x48].try_into().unwrap()),
            0xCAFE_BABE
        );

        // 3. Pointer control (`0x2080_0122` GPU_EXEC_REG_OPS) must NOT be forwarded flat to GSP!
        let before_count = fwd.host.forwarded_funcs.len();
        let ptr_len = 0x30 + RmControlInlineHeader::SIZE + 32;
        let mut ptr_ctrl = vec![0u8; ptr_len];
        make_nvl_hdr(esc_id::RM_CONTROL_INLINE, ptr_len as u32)
            .encode(&mut ptr_ctrl[..0x30])
            .unwrap();
        RmControlInlineHeader {
            h_client,
            h_object: h_client,
            cmd: 0x2080_0122,
            params_size: 32,
            status: 0,
        }
        .encode(&mut ptr_ctrl[0x30..0x44])
        .unwrap();
        dispatch_escape_with_gsp(&mut srv, Some(gb202), Some(&mut fwd), &mut ptr_ctrl).unwrap();
        assert_eq!(fwd.host.forwarded_funcs.len(), before_count);

        // 4. RM_FREE forwards `func::FREE` (0x0a)
        let mut free_pkt = [0u8; 0x40];
        make_nvl_hdr(esc_id::RM_FREE, 0x40)
            .encode(&mut free_pkt[..0x30])
            .unwrap();
        RmFree {
            h_root: h_client,
            h_parent: h_client,
            h_object: h_client,
            status: 0,
        }
        .encode(&mut free_pkt[0x30..0x40])
        .unwrap();
        dispatch_escape_with_gsp(&mut srv, Some(gb202), Some(&mut fwd), &mut free_pkt).unwrap();

        assert_eq!(
            fwd.host.forwarded_funcs,
            vec![
                gsp_func::GSP_RM_ALLOC,
                gsp_func::GSP_RM_CONTROL,
                gsp_func::FREE
            ]
        );
        let _ = (MSG_ELEM_HDR_620_NO_ENC, RpcHeader::request(0, 0, 0, 0));
    }

    #[test]
    fn wave10_replay_nvidia_smi_nvml_and_cuda_kernel_lifecycle() {
        use controls::{cmd, NVENC_SESSIONS_UNLIMITED, P2P_CAPS_UNLOCKED_MASK};

        let mut srv = RmServer::new();
        let boot42 = (0x1b2 << 20) | (0xa << 16) | (0x1 << 12);
        let gb202 = ProbedIdentity {
            boot0: 0,
            boot42,
            boot_id: BootId::decode(0, boot42),
            arch_family: ArchFamily::Blackwell2,
            gsp_abi: GspAbiVersion::R620,
            gsp_firmware: Some("gsp_ga10x.bin"),
        };

        // --- Part 1: nvidia-smi -q / nvmlInit_v2 replay ---
        let mut mem_pkt = [0u8; 0x54];
        make_nvl_hdr(esc_id::KMD_GET_VRAM_MEMORY_INFO, 0x54)
            .encode(&mut mem_pkt[..0x30])
            .unwrap();
        srv.dispatch_nvl_escape(Some(gb202), &mut mem_pkt).unwrap();
        let mem = KmdVramMemoryInfo::decode(&mem_pkt[0x30..0x54]).unwrap();
        assert_eq!(mem.total_vram_kb, 32 * 1024 * 1024);
        assert!(mem.usable_vram_kb < mem.total_vram_kb);
        assert_eq!(mem.free_vram_kb, mem.usable_vram_kb);

        let mut tel_pkt = [0u8; 0x78];
        make_nvl_hdr(esc_id::KMD_NVML_GET_TELEMETRY, 0x78)
            .encode(&mut tel_pkt[..0x30])
            .unwrap();
        srv.dispatch_nvl_escape(Some(gb202), &mut tel_pkt).unwrap();
        let tel = KmdNvmlTelemetry::decode(&tel_pkt[0x30..0x78]).unwrap();
        assert_eq!(tel.temp_c, 38);
        assert_eq!(tel.vram_total_mb, 32768);
        assert_eq!(tel.pcie_gen, 5);

        let mut util_pkt = [0u8; 0x50];
        make_nvl_hdr(esc_id::KMD_NVML_GET_UTILIZATION, 0x50)
            .encode(&mut util_pkt[..0x30])
            .unwrap();
        srv.dispatch_nvl_escape(Some(gb202), &mut util_pkt).unwrap();
        let util = KmdNvmlUtilization::decode(&util_pkt[0x30..0x50]).unwrap();
        assert_eq!(util.nvenc_sessions_max, NVENC_SESSIONS_UNLIMITED);

        // --- Part 2: cuInit -> cuCtxCreate -> cuMemAlloc -> cuLaunchKernel -> cuCtxSynchronize ---
        let mut proc_pkt = [0u8; 0xdc];
        make_nvl_hdr(esc_id::COMMON_GET_PROCESS_ADAPTER_INFO, 0xdc)
            .encode(&mut proc_pkt[..0x30])
            .unwrap();
        srv.dispatch_nvl_escape(Some(gb202), &mut proc_pkt).unwrap();
        let pinfo = CommonProcessAdapterInfo::decode(&proc_pkt[0x30..0xdc]).unwrap();
        assert_eq!(pinfo.chip_id, 0x1b2);

        let mut p2p_pkt = [0u8; 0x38];
        make_nvl_hdr(esc_id::KMD_CUDA_GET_P2P_CAPS, 0x38)
            .encode(&mut p2p_pkt[..0x30])
            .unwrap();
        srv.dispatch_nvl_escape(Some(gb202), &mut p2p_pkt).unwrap();
        assert_eq!(
            KmdCudaP2pCaps::decode(&p2p_pkt[0x30..0x38])
                .unwrap()
                .p2p_caps_mask,
            P2P_CAPS_UNLOCKED_MASK
        );

        let mut sync_pkt = [0u8; 0x48];
        make_nvl_hdr(esc_id::KMD_CUDA_ALLOC_SYNC_OBJ, 0x48)
            .encode(&mut sync_pkt[..0x30])
            .unwrap();
        srv.dispatch_nvl_escape(Some(gb202), &mut sync_pkt).unwrap();
        let sync = KmdCudaSyncObj::decode(&sync_pkt[0x30..0x48]).unwrap();
        assert_ne!(sync.fence_gpu_va, 0);

        // Allocate root client + query UUID, Clocks, Power, NVLink 5.0, GMMU Ver3
        let mut root = [0u8; 0x4c];
        make_nvl_hdr(esc_id::RM_ALLOC_INLINE, 0x4c)
            .encode(&mut root[..0x30])
            .unwrap();
        RmAllocInlineHeader {
            h_root: 0,
            h_parent: 0,
            h_new: 0,
            class: rm_class::NV01_ROOT_CLIENT,
            params_size: 4,
            status: 0,
        }
        .encode(&mut root[0x30..0x48])
        .unwrap();
        srv.dispatch_nvl_escape(Some(gb202), &mut root).unwrap();
        let h_client = u32::from_le_bytes(root[0x48..0x4c].try_into().unwrap());

        for (c, len) in [
            (cmd::NV2080_CTRL_CMD_GPU_GET_GID_INFO, 32usize),
            (cmd::NV2080_CTRL_CMD_CLK_GET_INFO, 12),
            (cmd::NV2080_CTRL_CMD_PMGR_PWR_MONITOR_GET_STATUS, 12),
            (cmd::NV2080_CTRL_CMD_FAN_COOLER_GET_STATUS, 8),
            (cmd::NV2080_CTRL_CMD_NVLINK_GET_NVLINK_CAPS, 48),
            (cmd::NV2080_CTRL_CMD_BUS_GET_PCIE_SUPPORTED_GPU_ATOMICS, 4),
            (cmd::NV90F1_CTRL_CMD_VASPACE_GET_GMMU_FORMAT, 4),
        ] {
            let total = 0x30 + RmControlInlineHeader::SIZE + len;
            let mut pkt = vec![0u8; total];
            make_nvl_hdr(esc_id::RM_CONTROL_INLINE, total as u32)
                .encode(&mut pkt[..0x30])
                .unwrap();
            RmControlInlineHeader {
                h_client,
                h_object: h_client,
                cmd: c,
                params_size: len as u32,
                status: 0,
            }
            .encode(&mut pkt[0x30..0x44])
            .unwrap();
            srv.dispatch_nvl_escape(Some(gb202), &mut pkt).unwrap();
            let rsp = RmControlInlineHeader::decode(&pkt[0x30..0x44]).unwrap();
            assert_eq!(rsp.status, NvStatus::OK.0, "control {c:#x} failed");
        }
    }

    #[test]
    fn wave12_umd_handshakes_d3d12_vulkan_cuda_nvenc_dual_r620_and_r580() {
        let gb202_boot42 = (0x1b2 << 20) | (0xa << 16) | (0x1 << 12);
        let gb202 = ProbedIdentity {
            boot0: 0,
            boot42: gb202_boot42,
            boot_id: BootId::decode(0, gb202_boot42),
            arch_family: ArchFamily::Blackwell2,
            gsp_abi: GspAbiVersion::R620,
            gsp_firmware: Some("gsp_ga10x.bin"),
        };
        let gv100_boot0 = (0x140 << 20) | (0xa << 4) | 0x1;
        let gv100_boot42 = (0x140 << 20) | (0xa << 16) | (0x1 << 12);
        let gv100 = ProbedIdentity {
            boot0: gv100_boot0,
            boot42: gv100_boot42,
            boot_id: BootId::decode(gv100_boot0, gv100_boot42),
            arch_family: ArchFamily::Volta,
            gsp_abi: GspAbiVersion::R580,
            gsp_firmware: None,
        };

        // 1. D3D12 (nvwgf2umx.dll) / Vulkan (nvoglv64.dll) R620 0xCDF8 handshake
        let mut r620_buf = vec![0u8; UMDRIVERPRIVATE_SIZE_621];
        r620_buf[0..4].copy_from_slice(&NVL_ESC_SIGNATURE.to_le_bytes());
        r620_buf[0x0c..0x10].copy_from_slice(&NVL_ESC_CLIENT_SIGNATURE.to_le_bytes());
        fill_umdriver_private(Some(gb202), 1, 0x0100, &mut r620_buf).unwrap();
        assert_eq!(
            u32::from_le_bytes(r620_buf[0x08..0x0c].try_into().unwrap()) as usize,
            UMDRIVERPRIVATE_SIZE_621
        );
        assert_eq!(
            u32::from_le_bytes(r620_buf[0x1c..0x20].try_into().unwrap()),
            0
        );

        // 2. R580 (582.78) 0xC115 handshake on GV100
        let mut r580_buf = vec![0u8; UMDRIVERPRIVATE_SIZE_582];
        r580_buf[0..4].copy_from_slice(&NVL_ESC_SIGNATURE.to_le_bytes());
        r580_buf[0x0c..0x10].copy_from_slice(&NVL_ESC_CLIENT_SIGNATURE.to_le_bytes());
        fill_umdriver_private(Some(gv100), 1, 0x0100, &mut r580_buf).unwrap();
        assert_eq!(
            u32::from_le_bytes(r580_buf[0x08..0x0c].try_into().unwrap()) as usize,
            UMDRIVERPRIVATE_SIZE_582
        );
        assert_eq!(
            u32::from_le_bytes(r580_buf[0x1c..0x20].try_into().unwrap()),
            0
        );

        // 3. QueryAdapterInfo GpuMmuCaps (exact WDK 0x18B 4-level 47-bit for GB202) + PageTableLevelDesc + DriverCaps + Segment4 + NodeMetadata
        let mut mmu_raw = [0u8; QueryGpuMmuCaps::SIZE];
        fill_gpu_mmu_caps(Some(gb202), &mut mmu_raw).unwrap();
        let mmu_gb = QueryGpuMmuCaps::decode(&mmu_raw).unwrap();
        assert_eq!(
            (mmu_gb.va_bit_count, mmu_gb.page_table_level_count),
            (47, 4)
        );

        let mut pt_raw = [0u8; 0x14];
        fill_page_table_level_desc(0, &mut pt_raw).unwrap();
        assert_eq!(u32::from_le_bytes(pt_raw[0..4].try_into().unwrap()), 9);
        assert_eq!(
            u32::from_le_bytes(pt_raw[12..16].try_into().unwrap()),
            0x1000
        );

        let mut caps_raw = [0u8; 0x250];
        fill_driver_caps_baseline(&mut caps_raw).unwrap();
        assert_eq!(
            u32::from_le_bytes(caps_raw[0x44..0x48].try_into().unwrap()),
            0x62
        );
        assert_eq!(
            u32::from_le_bytes(caps_raw[0x4c..0x50].try_into().unwrap()),
            4
        );
        assert_eq!(
            u32::from_le_bytes(caps_raw[0x150..0x154].try_into().unwrap()),
            0x2600
        );

        let mut seg_hdr = [0u8; 0x28];
        fill_query_segment4_header(&mut seg_hdr).unwrap();
        assert_eq!(u32::from_le_bytes(seg_hdr[0..4].try_into().unwrap()), 2);
        assert_eq!(
            u64::from_le_bytes(seg_hdr[0x20..0x28].try_into().unwrap()),
            0x58
        );
        let mut seg0 = [0u8; 0x60];
        fill_segment_descriptor4(0, 0x3828_0000_0000, 32u64 << 30, &mut seg0).unwrap();
        assert_eq!(
            u64::from_le_bytes(seg0[0x28..0x30].try_into().unwrap()),
            0x3828_0000_0000
        );

        let mut node_raw = [0u8; 0x4a];
        fill_node_metadata(0, &mut node_raw).unwrap();
        assert_eq!(u32::from_le_bytes(node_raw[0..4].try_into().unwrap()), 1); // 3D
        assert_eq!(node_raw[0x48], 1); // GpuMmuSupported
        fill_node_metadata(3, &mut node_raw).unwrap();
        assert_eq!(u32::from_le_bytes(node_raw[0..4].try_into().unwrap()), 7); // Compute
    }

    #[test]
    fn driver_caps_limit_hardware_queue_to_one_packet_per_node() {
        let mut caps = [0u8; 0x250];
        fill_driver_caps_baseline(&mut caps).unwrap();

        let scheduling = u32::from_le_bytes(caps[0x040..0x044].try_into().unwrap());
        assert_eq!((scheduling >> 7) & 0x0f, 1);
        assert_eq!(scheduling & !(0x0f << 7), 0x1d);
    }

    #[test]
    fn wave14_live_rtx5090_621_wire_parity_regression() {
        use controls::cmd;
        let srv = RmServer::new();
        let gb202_boot42 = (0x1b2 << 20) | (0xa << 16) | (0x1 << 12);
        let gb202 = ProbedIdentity {
            boot0: 0,
            boot42: gb202_boot42,
            boot_id: BootId::decode(0, gb202_boot42),
            arch_family: ArchFamily::Blackwell2,
            gsp_abi: GspAbiVersion::R620,
            gsp_firmware: Some("gsp_ga10x.bin"),
        };

        // 1. \\.\NvAdminDevice IOCTL 0x08DE0004 (WDDM mode=1 -> 1 adapter; TCC mode=2 -> 0)
        let mut enum_buf = [0u8; NvAdminEnumAdapters::SIZE];
        enum_buf[0..4].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            srv.dispatch_admin_enum_adapters(&mut enum_buf).unwrap(),
            0x88
        );
        let e1 = NvAdminEnumAdapters::decode(&enum_buf).unwrap();
        assert_eq!(
            (e1.mode, e1.adapter_count, e1.adapter_ids[0]),
            (1, 1, 0x0100)
        );

        enum_buf.fill(0);
        enum_buf[0..4].copy_from_slice(&2u32.to_le_bytes());
        srv.dispatch_admin_enum_adapters(&mut enum_buf).unwrap();
        let e2 = NvAdminEnumAdapters::decode(&enum_buf).unwrap();
        assert_eq!((e2.mode, e2.adapter_count), (2, 0));

        // 2. UMDRIVERPRIVATE 0xCDF8 (NVKM signature, PCI IDs, board_id, drv ver) & 0x040D compact
        let mut u621 = vec![0u8; UMDRIVERPRIVATE_SIZE_621];
        u621[0..4].copy_from_slice(&NVL_ESC_SIGNATURE.to_le_bytes());
        u621[0x0c..0x10].copy_from_slice(&NVL_ESC_CLIENT_SIGNATURE.to_le_bytes());
        fill_umdriver_private(Some(gb202), 1, 0x0600, &mut u621).unwrap();
        assert_eq!(
            u32::from_le_bytes(u621[0x0c..0x10].try_into().unwrap()),
            NVL_ESC_KMD_SIGNATURE
        );
        assert_eq!(
            u32::from_le_bytes(u621[0x30..0x34].try_into().unwrap()),
            0x2b85
        );
        assert_eq!(
            u32::from_le_bytes(u621[0x3c..0x40].try_into().unwrap()),
            0x2b85_10de
        );
        assert_eq!(
            u32::from_le_bytes(u621[0xec..0xf0].try_into().unwrap()),
            0x1b0
        );
        assert_eq!(
            u32::from_le_bytes(u621[0x3e24..0x3e28].try_into().unwrap()),
            0x0600
        );
        assert_eq!(
            u32::from_le_bytes(u621[0xbcc0..0xbcc4].try_into().unwrap()),
            62147
        );

        let mut u40d = vec![0u8; UMDRIVERPRIVATE_COMPACT_SIZE];
        fill_umdriver_private(Some(gb202), 1, 0x0600, &mut u40d).unwrap();
        assert_eq!(
            u32::from_le_bytes(u40d[0x34..0x38].try_into().unwrap()),
            0x2b85
        );
        assert_eq!(
            u32::from_le_bytes(u40d[0x38..0x3c].try_into().unwrap()),
            0x1b0
        );
        assert_eq!(
            u32::from_le_bytes(u40d[0x3c..0x40].try_into().unwrap()),
            0x2
        );

        // 3. Live-verified R620 RM control wire formats
        let mut short_name = [0u8; 64];
        assert_eq!(
            controls::dispatch_rm_control(
                Some(gb202),
                cmd::NV2080_CTRL_CMD_GPU_GET_SHORT_NAME_STRING,
                &mut short_name
            ),
            NvStatus::OK
        );
        assert!(short_name.starts_with(b"GB202-A\0"));

        let mut arch = [0u8; 16];
        assert_eq!(
            controls::dispatch_rm_control(
                Some(gb202),
                cmd::NV2080_CTRL_CMD_MC_GET_ARCH_INFO,
                &mut arch
            ),
            NvStatus::OK
        );
        assert_eq!(u32::from_le_bytes(arch[0..4].try_into().unwrap()), 0x1b0);
        assert_eq!(u32::from_le_bytes(arch[4..8].try_into().unwrap()), 0x2);
        assert_eq!(u32::from_le_bytes(arch[8..12].try_into().unwrap()), 0xa1);
        assert_eq!(u32::from_le_bytes(arch[12..16].try_into().unwrap()), 0x1);

        let mut pci = [0u8; 16];
        assert_eq!(
            controls::dispatch_rm_control(
                Some(gb202),
                cmd::NV2080_CTRL_CMD_BUS_GET_PCI_INFO,
                &mut pci
            ),
            NvStatus::OK
        );
        assert_eq!(u32::from_le_bytes(pci[12..16].try_into().unwrap()), 0x2b85);

        let mut bars = [0u8; 200];
        assert_eq!(
            controls::dispatch_rm_control(
                Some(gb202),
                cmd::NV2080_CTRL_CMD_BUS_GET_PCI_BAR_INFO,
                &mut bars
            ),
            NvStatus::OK
        );
        assert_eq!(u32::from_le_bytes(bars[0..4].try_into().unwrap()), 4);
        assert_eq!(u32::from_le_bytes(bars[0x0c..0x10].try_into().unwrap()), 64);
        assert_eq!(
            u32::from_le_bytes(bars[0x24..0x28].try_into().unwrap()),
            32768
        );

        let mut pstate = [0u8; 4];
        assert_eq!(
            controls::dispatch_rm_control(
                Some(gb202),
                cmd::NV2080_CTRL_CMD_PERF_GET_CURRENT_PSTATE,
                &mut pstate
            ),
            NvStatus::OK
        );
        assert_eq!(u32::from_le_bytes(pstate), 0x0000_0001); // Bitmask 1 << 0 (P0)

        let mut gid = [0u8; 268];
        gid[4..8].copy_from_slice(&1u32.to_le_bytes()); // ASCII format
        assert_eq!(
            controls::dispatch_rm_control(
                Some(gb202),
                cmd::NV2080_CTRL_CMD_GPU_GET_GID_INFO,
                &mut gid
            ),
            NvStatus::OK
        );
        assert_eq!(u32::from_le_bytes(gid[8..12].try_into().unwrap()), 41);
        assert!(gid[0x0c..].starts_with(b"GPU-"));

        let mut probed = [0u8; 384];
        assert_eq!(
            controls::dispatch_rm_control(
                Some(gb202),
                cmd::NV0000_CTRL_CMD_GPU_GET_PROBED_IDS,
                &mut probed
            ),
            NvStatus::OK
        );
        assert_eq!(
            u32::from_le_bytes(probed[32 * 4..33 * 4].try_into().unwrap()),
            u32::MAX
        );

        let mut idv2 = [0u8; 32];
        assert_eq!(
            controls::dispatch_rm_control(
                Some(gb202),
                cmd::NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2,
                &mut idv2
            ),
            NvStatus::OK
        );
        assert_eq!(
            u32::from_le_bytes(idv2[0x1c..0x20].try_into().unwrap()),
            u32::MAX
        );
    }

    #[test]
    fn wave16_live_umd_cuda_vulkan_nvml_parity() {
        use controls::cmd;
        let mut srv = RmServer::new();
        srv.set_gpu_id(0x0600);
        let gb202_boot42 = (0x1b2 << 20) | (0xa << 16) | (0x1 << 12);
        let gb202 = ProbedIdentity {
            boot0: 0,
            boot42: gb202_boot42,
            boot_id: BootId::decode(0, gb202_boot42),
            arch_family: ArchFamily::Blackwell2,
            gsp_abi: GspAbiVersion::R620,
            gsp_firmware: Some("gsp_ga10x.bin"),
        };

        // 1. UMDRIVERPRIVATE (0xCDF8) Wave 16 CUDA/NVML fields
        let mut u621 = vec![0u8; UMDRIVERPRIVATE_SIZE_621];
        fill_umdriver_private(Some(gb202), 1, 0x0600, &mut u621).unwrap();
        assert_eq!(
            u32::from_le_bytes(u621[0x00f0..0x00f4].try_into().unwrap()),
            0x2
        );
        assert_eq!(
            u32::from_le_bytes(u621[0x13d7..0x13db].try_into().unwrap()),
            3
        ); // PCIe
        assert_eq!(
            u32::from_le_bytes(u621[0x144f..0x1453].try_into().unwrap()),
            6
        ); // PCI bus 6
        assert_eq!(
            u32::from_le_bytes(u621[0x1763..0x1767].try_into().unwrap()),
            0x3200
        );
        assert_eq!(
            u32::from_le_bytes(u621[0x18a7..0x18ab].try_into().unwrap()),
            6
        );
        assert_eq!(
            u32::from_le_bytes(u621[0x3e84..0x3e88].try_into().unwrap()),
            6
        );
        assert_eq!(
            u64::from_le_bytes(u621[0xb968..0xb970].try_into().unwrap()),
            32_607u64 * 1024 * 1024
        );
        assert_eq!(
            u32::from_le_bytes(u621[0xb998..0xb99c].try_into().unwrap()),
            11
        );
        assert_eq!(
            u32::from_le_bytes(u621[0xb99c..0xb9a0].try_into().unwrap()),
            0xcec0
        );
        // UTF-16LE adapter name at +0xccf8 & ASCII branch at +0xcd78
        assert_eq!(
            u16::from_le_bytes(u621[0xccf8..0xccfa].try_into().unwrap()),
            b'N' as u16
        );
        assert!(u621[0xcd78..].starts_with(b"r620_97-3\0"));

        let mk_hdr = |eid: u32, sz: usize, sig: u32| NvlEscapeHeader {
            signature: NVL_ESC_SIGNATURE,
            version: NVL_ESC_VERSION_1_2,
            size: sz as u32,
            client_signature: sig,
            escape_id: eid,
            reserved0: [0; 3],
            context_id: 0,
            reserved1: [0; 3],
        };

        // 2. NVDX / NVGL client signatures accepted alongside NV**
        for client_sig in [NVL_ESC_CLIENT_SIGNATURE, 0x4E56_4458, 0x4E56_474C] {
            let mut esc = vec![0u8; NVL_ESC_HEADER_BYTES + 0x18];
            mk_hdr(esc_id::KMD_GET_PCI_LOCATION, esc.len(), client_sig)
                .encode(&mut esc[..NVL_ESC_HEADER_BYTES])
                .unwrap();
            srv.dispatch_nvl_escape(Some(gb202), &mut esc).unwrap();
            assert_eq!(
                u32::from_le_bytes(
                    esc[NVL_ESC_HEADER_BYTES + 0x10..NVL_ESC_HEADER_BYTES + 0x14]
                        .try_into()
                        .unwrap()
                ),
                6
            );
        }

        // 3. Wave 16 CUDA & Vulkan KMD/Common escapes
        // 0x0100_0113 KMD_CUDA_QUERY_UVA_RANGE (0x45 B)
        let mut uva = vec![0u8; 0x45];
        mk_hdr(
            esc_id::KMD_CUDA_QUERY_UVA_RANGE,
            0x45,
            NVL_ESC_CLIENT_SIGNATURE,
        )
        .encode(&mut uva[..NVL_ESC_HEADER_BYTES])
        .unwrap();
        srv.dispatch_nvl_escape(Some(gb202), &mut uva).unwrap();
        assert_eq!(uva[NVL_ESC_HEADER_BYTES], 1);
        assert_eq!(
            u64::from_le_bytes(
                uva[NVL_ESC_HEADER_BYTES + 5..NVL_ESC_HEADER_BYTES + 13]
                    .try_into()
                    .unwrap()
            ),
            0x0000_0100_0000_0000
        );

        // 0x0100_0057 KMD_GET_DEVICE_CONTEXT_HANDLE (0x38 B)
        let mut devctx = vec![0u8; 0x38];
        mk_hdr(
            esc_id::KMD_GET_DEVICE_CONTEXT_HANDLE,
            0x38,
            NVL_ESC_CLIENT_SIGNATURE,
        )
        .encode(&mut devctx[..NVL_ESC_HEADER_BYTES])
        .unwrap();
        srv.dispatch_nvl_escape(Some(gb202), &mut devctx).unwrap();
        assert_ne!(
            u64::from_le_bytes(
                devctx[NVL_ESC_HEADER_BYTES..NVL_ESC_HEADER_BYTES + 8]
                    .try_into()
                    .unwrap()
            ),
            0
        );

        // Vulkan/CUDA query escapes succeed cleanly
        for (eid, sz) in [
            (esc_id::KMD_QUERY_REGISTRY, 0x140usize),
            (esc_id::KMD_QUERY_CAPS_69, 0x40),
            (esc_id::KMD_QUERY_GL_FEATURE, 0xa8),
            (esc_id::KMD_CUDA_QUERY_VA_162, 0x50),
            (esc_id::KMD_CUDA_QUERY_CTX_ID, 0x34),
            (esc_id::KMD_CUDA_SET_CTX_PARAM, 0x34),
            (esc_id::COMMON_DRS_QUERY, 0xac),
        ] {
            let mut buf = vec![0u8; sz];
            mk_hdr(eid, sz, NVL_ESC_CLIENT_SIGNATURE)
                .encode(&mut buf[..NVL_ESC_HEADER_BYTES])
                .unwrap();
            assert_eq!(srv.dispatch_nvl_escape(Some(gb202), &mut buf).unwrap(), sz);
        }

        // 4. NV00DE_RUSD (0x00de) alloc succeeds; NVOS33-layout 0x0500_001B map returns NOT_SUPPORTED
        let h_client = srv
            .alloc_object(0, 0, 0, rm_class::NV01_ROOT_CLIENT)
            .unwrap();
        srv.alloc_object(h_client, h_client, 0x1001, rm_class::NV01_DEVICE_0)
            .unwrap();
        srv.alloc_object(h_client, 0x1001, 0x1002, 0x00de).unwrap();
        let mut map_buf = vec![0u8; NVL_ESC_HEADER_BYTES + RmMapMemoryDma::SIZE];
        mk_hdr(
            esc_id::RM_MAP_MEMORY_DMA,
            map_buf.len(),
            NVL_ESC_CLIENT_SIGNATURE,
        )
        .encode(&mut map_buf[..NVL_ESC_HEADER_BYTES])
        .unwrap();
        // NVOS33 layout: hClient(+0), hDevice(+4), hMemory(+8 = h_dma slot), pad(+0x0c = 0)
        RmMapMemoryDma {
            h_client,
            h_device: 0x1001,
            h_dma: 0x1002,
            h_memory: 0,
            offset: 0,
            length: 0xc70,
            dma_offset: 0,
            status: 0,
            flags: 1,
        }
        .encode(&mut map_buf[NVL_ESC_HEADER_BYTES..])
        .unwrap();
        srv.dispatch_nvl_escape(Some(gb202), &mut map_buf).unwrap();
        let map_rep = RmMapMemoryDma::decode(&map_buf[NVL_ESC_HEADER_BYTES..]).unwrap();
        assert_eq!(map_rep.status, NvStatus::NOT_SUPPORTED.0);

        // 5. NV0000 attach controls & 0x2080_0406 timer correlation & 0x0000_0101 pointer preservation
        let mut attach = [0u8; 16];
        for c in [
            cmd::NV0000_CTRL_CMD_GPU_ATTACH_IDS,
            cmd::NV0000_CTRL_CMD_GPU_DETACH_IDS,
            0x0000_021b,
            0x0000_0279,
            0x0000_0289,
            0x0000_0290,
        ] {
            assert_eq!(
                controls::dispatch_rm_control_with_gpu_id(Some(gb202), 0x0600, c, &mut attach),
                NvStatus::OK
            );
        }
        let mut corr = [0u8; 32];
        corr[1] = 1;
        assert_eq!(
            controls::dispatch_rm_control_with_gpu_id(Some(gb202), 0x0600, 0x2080_0406, &mut corr),
            NvStatus::OK
        );
        assert_ne!(u64::from_le_bytes(corr[8..16].try_into().unwrap()), 0);
        assert_ne!(u64::from_le_bytes(corr[16..24].try_into().unwrap()), 0);
        let mut classlist = [0u8; 16];
        classlist[8..16].copy_from_slice(&0x0000_7ff0_1234_5678u64.to_le_bytes());
        assert_eq!(
            controls::dispatch_rm_control_with_gpu_id(
                Some(gb202),
                0x0600,
                0x0000_0101,
                &mut classlist
            ),
            NvStatus::OK
        );
        assert_eq!(
            u64::from_le_bytes(classlist[8..16].try_into().unwrap()),
            0x0000_7ff0_1234_5678
        );
    }
}
