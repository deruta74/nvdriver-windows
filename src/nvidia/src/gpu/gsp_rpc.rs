//! GSP-RM RPC message header (`rpc_message_header_v`) and R620/R580 message queue
//! element framing (`MCTP` + `NVDM` + `GMCAPI` and legacy R580 `0x30`-byte XOR-checksum)
//! ported directly from `nvdriver/src/nvidia/src/gpu/gsp_rpc.rs`.
//!
//! Pure `#![no_std]`, `#![forbid(unsafe_code)]`, zero-allocation wire codecs for
//! Turing–Blackwell (`GB202` RTX 5090)–Rubin.

use nv_win_abi::NvStatus;

/// `rpc_message_header_v` byte size (`0x20`).
pub const RPC_HEADER_BYTES: usize = 0x20;
/// `header_version` (`3 << 24`).
pub const RPC_HEADER_VERSION: u32 = 0x0300_0000;
/// `signature` (`"VRPC"` little-endian).
pub const RPC_SIGNATURE: u32 = 0x4350_5256;
/// Sentinel stored in `rpc_result` and `rpc_result_private` before dispatch.
pub const RPC_RESULT_SENTINEL: u32 = 0xffff_ffff;

/// R580 `GSP_MSG_QUEUE_ELEMENT` header size (`0x30` bytes).
pub const MSG_ELEM_HEADER_BYTES: usize = 0x30;
/// Maximum R580 `rpc_message_header_v.length` (`0xffd0`).
pub const RPC_MAX_LENGTH: usize = 0xffd0;
/// GSP-RM queue element page stride (`4 KiB`).
pub const MSG_PAGE_BYTES: usize = 0x1000;

/// BAR0 GSP queue doorbell registers (`_nv034199rm`/`_nv041429rm`, stride 8, count 8).
pub const NV_PGSP_QUEUE_HEAD_0: u32 = 0x0011_0c00;
pub const NV_PGSP_CMDQ_TAIL_0: u32 = 0x0011_0c04;
pub const NV_PGSP_QUEUE_TAIL_0: u32 = 0x0011_0c80;
pub const NV_PGSP_MSGQ_TAIL_0: u32 = 0x0011_0c84;
pub const GSP_QUEUE_COUNT: u32 = 8;

pub const fn cmdq_head_reg(queue_id: u32) -> Option<u32> {
    if queue_id < GSP_QUEUE_COUNT {
        Some(NV_PGSP_QUEUE_HEAD_0 + queue_id * 8)
    } else {
        None
    }
}

pub const fn msgq_head_reg(queue_id: u32) -> Option<u32> {
    if queue_id < GSP_QUEUE_COUNT {
        Some(NV_PGSP_QUEUE_TAIL_0 + queue_id * 8)
    } else {
        None
    }
}

/// GSP-RM wire protocol ABI version (`R580` = legacy 0x30 XOR-checksum; `R620` = MCTP+NVDM+GMCAPI).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GspAbiVersion {
    R580,
    R620,
}

/// Default GSP-RM ABI for RTX 5090 (`GB202`) / `621.47` Windows baseline.
pub const DEFAULT_GSP_ABI: GspAbiVersion = GspAbiVersion::R620;

/// R620 MCTP/NVDM framing constants (verified against `nvdriver`'s `620.70.06` oracle).
pub const MCTP_MAGIC: u32 = 0x4d43_5450; // "MCTP"
pub const MCTP_MAGIC_SEEN: u32 = 0x5345_454e; // "SEEN"
pub const MCTP_HEADER_VERSION_1: u32 = 0x1;
pub const MCTP_MSG_HEADER_TYPE_VENDOR_PCI: u32 = 0x7e;
pub const MCTP_MSG_HEADER_VENDOR_ID_NV: u32 = 0x10de;
pub const NVDM_TYPE_RM_RPC: u8 = 0x25;
pub const NVDM_TYPE_GMCAPI: u8 = 0x26;
pub const MSG_ELEM_HDR_620_NO_ENC: usize = 0x18;
pub const MSG_ELEM_HDR_620_WITH_ENC: usize = 0x28;
pub const MSG_ELEM_620_ENC_OFFSET: usize = 0x20;
pub const MSG_ELEM_MAX_BYTES: usize = 0x1_0000;
pub const RPC_MAX_LENGTH_620: usize = MSG_ELEM_MAX_BYTES - MSG_ELEM_HDR_620_NO_ENC;
pub const RPC_MAX_LENGTH_620_ENCRYPTED: usize = MSG_ELEM_MAX_BYTES - MSG_ELEM_HDR_620_WITH_ENC;

/// `sizeof(GMCAPI_HEADER)` (`0x28` = 40 bytes).
pub const GMCAPI_HEADER_BYTES: usize = 0x28;
pub const GMCAPI_HEADER_COMMAND_ID_MASK: u32 = 0x00ff_ffff;
pub const GMCAPI_HEADER_COMMAND_FLAGS_RESPONSE: u32 = 0x0100_0000;

pub mod gmcapi_cmd {
    pub const GSP_INIT: u32 = 0x0001_0001;
    pub const EXEC_GENERIC_BOOTLOADER: u32 = 0x0001_0002;
    pub const EXEC_HS_BINARY: u32 = 0x0001_0003;
    /// `0x0001_0004` (`621.01` `0x1401ba4eb`): 8-byte `u64` flags payload (`0` = full driver
    /// unload; bit 0 = suspend).
    pub const GSP_UNLOAD: u32 = 0x0001_0004;
    pub const GSP_SUSPEND: u32 = 0x0001_0004;
    pub const GSP_RESUME_DONE: u32 = 0x0001_0005;
}

#[inline]
pub const fn mctp_create_transport_header(som: u8, eom: u8, seid: u8, deid: u8, seq: u8) -> u32 {
    (MCTP_HEADER_VERSION_1 & 0xf)
        | (((deid as u32) & 0xff) << 8)
        | (((seid as u32) & 0xff) << 16)
        | (((seq as u32) & 0x3) << 28)
        | (((eom as u32) & 0x1) << 30)
        | (((som as u32) & 0x1) << 31)
}

#[inline]
pub const fn mctp_create_nvdm_header(nvdm_type: u8) -> u32 {
    (MCTP_MSG_HEADER_TYPE_VENDOR_PCI & 0x7f)
        | ((MCTP_MSG_HEADER_VENDOR_ID_NV & 0xffff) << 8)
        | ((nvdm_type as u32) << 24)
}

#[inline]
pub const fn mctp_header_version(hdr: u32) -> u8 {
    (hdr & 0xf) as u8
}

#[inline]
pub const fn nvdm_header_vendor_id(hdr: u32) -> u16 {
    ((hdr >> 8) & 0xffff) as u16
}

#[inline]
pub const fn nvdm_header_type(hdr: u32) -> u8 {
    ((hdr >> 24) & 0xff) as u8
}

/// Fixed header byte size of `GSP_RM_CONTROL` (`func::GSP_RM_CONTROL = 0x4c`).
pub const RM_CONTROL_HEADER_BYTES: usize = 0x28;
/// Fixed header byte size of `GSP_RM_ALLOC` (`func::GSP_RM_ALLOC = 0x67`).
pub const RM_ALLOC_HEADER_BYTES: usize = 0x20;
/// Fixed payload byte size of `FREE` (`func::FREE = 0x0a`).
pub const FREE_PAYLOAD_BYTES: usize = 0x10;

/// Exact 40-byte `rpc_gsp_rm_control_v03_00` header (`nvdriver` `[A]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RmControlHeader {
    pub client: u32,
    pub object: u32,
    pub cmd: u32,
    pub status: u32,
    pub params_size: u32,
}

impl RmControlHeader {
    pub fn encode(&self, params: &[u8], out: &mut [u8]) -> Result<usize, Error> {
        let total = RM_CONTROL_HEADER_BYTES
            .checked_add(params.len())
            .ok_or(Error::BadLength)?;
        if out.len() < total || self.params_size as usize != params.len() {
            return Err(Error::BufferTooSmall);
        }
        for b in &mut out[..RM_CONTROL_HEADER_BYTES] {
            *b = core::hint::black_box(0);
        }
        out[0x00..0x04].copy_from_slice(&self.client.to_le_bytes());
        out[0x04..0x08].copy_from_slice(&self.object.to_le_bytes());
        out[0x08..0x0c].copy_from_slice(&self.cmd.to_le_bytes());
        out[0x0c..0x10].copy_from_slice(&self.status.to_le_bytes());
        out[0x10..0x14].copy_from_slice(&self.params_size.to_le_bytes());
        out[RM_CONTROL_HEADER_BYTES..total].copy_from_slice(params);
        Ok(total)
    }

    pub fn decode(bytes: &[u8]) -> Result<(Self, &[u8]), Error> {
        if bytes.len() < RM_CONTROL_HEADER_BYTES {
            return Err(Error::BufferTooSmall);
        }
        let rd =
            |o: usize| u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
        let hdr = Self {
            client: rd(0x00),
            object: rd(0x04),
            cmd: rd(0x08),
            status: rd(0x0c),
            params_size: rd(0x10),
        };
        let total = RM_CONTROL_HEADER_BYTES
            .checked_add(hdr.params_size as usize)
            .ok_or(Error::BadLength)?;
        if total > bytes.len() {
            return Err(Error::BadLength);
        }
        Ok((hdr, &bytes[RM_CONTROL_HEADER_BYTES..total]))
    }
}

/// Exact 32-byte `rpc_gsp_rm_alloc_v03_00` header (`nvdriver` `[A]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RmAllocHeader {
    pub client: u32,
    pub parent: u32,
    pub object: u32,
    pub class: u32,
    pub status: u32,
    pub params_size: u32,
}

impl RmAllocHeader {
    pub fn encode(&self, params: &[u8], out: &mut [u8]) -> Result<usize, Error> {
        let total = RM_ALLOC_HEADER_BYTES
            .checked_add(params.len())
            .ok_or(Error::BadLength)?;
        if out.len() < total || self.params_size as usize != params.len() {
            return Err(Error::BufferTooSmall);
        }
        for b in &mut out[..RM_ALLOC_HEADER_BYTES] {
            *b = core::hint::black_box(0);
        }
        out[0x00..0x04].copy_from_slice(&self.client.to_le_bytes());
        out[0x04..0x08].copy_from_slice(&self.parent.to_le_bytes());
        out[0x08..0x0c].copy_from_slice(&self.object.to_le_bytes());
        out[0x0c..0x10].copy_from_slice(&self.class.to_le_bytes());
        out[0x10..0x14].copy_from_slice(&self.status.to_le_bytes());
        out[0x14..0x18].copy_from_slice(&self.params_size.to_le_bytes());
        out[RM_ALLOC_HEADER_BYTES..total].copy_from_slice(params);
        Ok(total)
    }

    pub fn decode(bytes: &[u8]) -> Result<(Self, &[u8]), Error> {
        if bytes.len() < RM_ALLOC_HEADER_BYTES {
            return Err(Error::BufferTooSmall);
        }
        let rd =
            |o: usize| u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
        let hdr = Self {
            client: rd(0x00),
            parent: rd(0x04),
            object: rd(0x08),
            class: rd(0x0c),
            status: rd(0x10),
            params_size: rd(0x14),
        };
        let total = RM_ALLOC_HEADER_BYTES
            .checked_add(hdr.params_size as usize)
            .ok_or(Error::BadLength)?;
        if total > bytes.len() {
            return Err(Error::BadLength);
        }
        Ok((hdr, &bytes[RM_ALLOC_HEADER_BYTES..total]))
    }
}

/// Exact 16-byte `FREE` payload (`func::FREE = 0x0a`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FreePayload {
    pub client: u32,
    pub parent: u32,
    pub object: u32,
    pub status: u32,
}

impl FreePayload {
    pub fn encode(&self, out: &mut [u8]) -> Result<usize, Error> {
        if out.len() < FREE_PAYLOAD_BYTES {
            return Err(Error::BufferTooSmall);
        }
        out[0x00..0x04].copy_from_slice(&self.client.to_le_bytes());
        out[0x04..0x08].copy_from_slice(&self.parent.to_le_bytes());
        out[0x08..0x0c].copy_from_slice(&self.object.to_le_bytes());
        out[0x0c..0x10].copy_from_slice(&self.status.to_le_bytes());
        Ok(FREE_PAYLOAD_BYTES)
    }
}

/// Core `NV_VGPU_MSG_FUNCTION_*` IDs shared by R580 & R620 GSP-RM.
pub mod func {
    pub const NOP: u32 = 0x00;
    pub const ALLOC_ROOT: u32 = 0x02;
    pub const ALLOC_MEMORY: u32 = 0x04;
    pub const FREE: u32 = 0x0a;
    pub const MAP_MEMORY_DMA: u32 = 0x0e;
    pub const UNMAP_MEMORY_DMA: u32 = 0x0f;
    pub const DUP_OBJECT: u32 = 0x15;
    pub const UNLOADING_GUEST_DRIVER: u32 = 0x2f;
    pub const GET_GSP_STATIC_INFO: u32 = 0x41;
    pub const UPDATE_BAR_PDE: u32 = 0x46;
    pub const CONTINUATION_RECORD: u32 = 0x47;
    pub const GSP_SET_SYSTEM_INFO: u32 = 0x48;
    pub const SET_REGISTRY: u32 = 0x49;
    pub const GSP_INIT_POST_OBJGPU: u32 = 0x4a;
    pub const GSP_RM_CONTROL: u32 = 0x4c;
    pub const GSP_RM_ALLOC: u32 = 0x67;
    pub const NUM_FUNCTIONS_620: u32 = 233;
}

/// Core `NV_VGPU_MSG_EVENT_*` IDs shared by R580 & R620 GSP-RM.
pub mod event {
    pub const FIRST_EVENT: u32 = 0x1000;
    pub const GSP_INIT_DONE: u32 = 0x1001;
    pub const GSP_RUN_CPU_SEQUENCER: u32 = 0x1002;
    pub const POST_EVENT: u32 = 0x1003;
    pub const RC_TRIGGERED: u32 = 0x1004;
    pub const MMU_FAULT_QUEUED: u32 = 0x1005;
    pub const OS_ERROR_LOG: u32 = 0x1006;
    pub const UCODE_LIBOS_PRINT: u32 = 0x100c;
    pub const GSP_POST_NOCAT_RECORD: u32 = 0x1020;
    pub const BIND_BAR2: u32 = 0x1024;
    pub const FORCED_DRIVER_SHUTDOWN: u32 = 0x1025;
    pub const GSP_LOAD_EXEC_GENERIC_BOOTLOADER: u32 = 0x1026;
    pub const GSP_LOAD_EXEC_HS_BINARY: u32 = 0x1027;
    pub const NUM_EVENTS_620: u32 = 0x102e;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BootPhase {
    Reset,
    SystemInfoSent,
    RegistrySent,
    InitDoneReceived,
    StaticInfoReceived,
    Ready,
}

impl BootPhase {
    pub const fn next_outbound_rpc(self) -> Option<u32> {
        match self {
            Self::Reset => Some(func::GSP_SET_SYSTEM_INFO),
            Self::SystemInfoSent => Some(func::SET_REGISTRY),
            Self::RegistrySent => None,
            Self::InitDoneReceived => Some(func::GET_GSP_STATIC_INFO),
            Self::StaticInfoReceived => Some(func::GSP_INIT_POST_OBJGPU),
            Self::Ready => None,
        }
    }

    pub const fn advance(self, msg_id: u32) -> Option<Self> {
        match (self, msg_id) {
            (Self::Reset, func::GSP_SET_SYSTEM_INFO) => Some(Self::SystemInfoSent),
            (Self::SystemInfoSent, func::SET_REGISTRY) => Some(Self::RegistrySent),
            (Self::RegistrySent, event::GSP_INIT_DONE) => Some(Self::InitDoneReceived),
            (Self::InitDoneReceived, func::GET_GSP_STATIC_INFO) => Some(Self::StaticInfoReceived),
            (Self::StaticInfoReceived, func::GSP_INIT_POST_OBJGPU) => Some(Self::Ready),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BufferTooSmall,
    BadVersion,
    BadSignature,
    BadLength,
    MissingStaticConfig,
    BadChecksum,
    StaleMessage,
    QueueFull,
}

/// Exact 32-byte `rpc_message_header_v`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RpcHeader {
    pub header_version: u32,
    pub signature: u32,
    pub length: u32,
    pub function: u32,
    pub rpc_result: u32,
    pub rpc_result_private: u32,
    pub sequence: u32,
    pub cpu_rm_gfid: u32,
}

impl RpcHeader {
    pub const fn request(function: u32, payload_bytes: u32, sequence: u32, gfid: u32) -> Self {
        Self {
            header_version: RPC_HEADER_VERSION,
            signature: RPC_SIGNATURE,
            length: payload_bytes.saturating_add(RPC_HEADER_BYTES as u32),
            function,
            rpc_result: RPC_RESULT_SENTINEL,
            rpc_result_private: RPC_RESULT_SENTINEL,
            sequence,
            cpu_rm_gfid: gfid,
        }
    }

    pub fn encode(&self, out: &mut [u8]) -> Result<(), Error> {
        if out.len() < RPC_HEADER_BYTES {
            return Err(Error::BufferTooSmall);
        }
        out[0..4].copy_from_slice(&self.header_version.to_le_bytes());
        out[4..8].copy_from_slice(&self.signature.to_le_bytes());
        out[8..12].copy_from_slice(&self.length.to_le_bytes());
        out[12..16].copy_from_slice(&self.function.to_le_bytes());
        out[16..20].copy_from_slice(&self.rpc_result.to_le_bytes());
        out[20..24].copy_from_slice(&self.rpc_result_private.to_le_bytes());
        out[24..28].copy_from_slice(&self.sequence.to_le_bytes());
        out[28..32].copy_from_slice(&self.cpu_rm_gfid.to_le_bytes());
        Ok(())
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() < RPC_HEADER_BYTES {
            return Err(Error::BufferTooSmall);
        }
        let rd =
            |o: usize| u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
        let hdr = Self {
            header_version: rd(0),
            signature: rd(4),
            length: rd(8),
            function: rd(12),
            rpc_result: rd(16),
            rpc_result_private: rd(20),
            sequence: rd(24),
            cpu_rm_gfid: rd(28),
        };
        if hdr.header_version != RPC_HEADER_VERSION {
            return Err(Error::BadVersion);
        }
        if hdr.signature != RPC_SIGNATURE {
            return Err(Error::BadSignature);
        }
        if (hdr.length as usize) < RPC_HEADER_BYTES {
            return Err(Error::BadLength);
        }
        Ok(hdr)
    }

    pub const fn status(&self) -> NvStatus {
        NvStatus(self.rpc_result)
    }
}

/// 40-byte R620 `GMCAPI_HEADER`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GmcApiHeader {
    pub command: u32,
    pub size: u32,
    pub sequence: u64,
    pub param: u32,
}

impl GmcApiHeader {
    pub const fn request(command: u32, size: u32, sequence: u64, max_response_size: u32) -> Self {
        Self {
            command: command & GMCAPI_HEADER_COMMAND_ID_MASK,
            size,
            sequence,
            param: max_response_size,
        }
    }

    pub const fn response(command: u32, size: u32, sequence: u64, status: u32) -> Self {
        Self {
            command: (command & GMCAPI_HEADER_COMMAND_ID_MASK)
                | GMCAPI_HEADER_COMMAND_FLAGS_RESPONSE,
            size,
            sequence,
            param: status,
        }
    }

    pub const fn is_response(&self) -> bool {
        (self.command & GMCAPI_HEADER_COMMAND_FLAGS_RESPONSE) != 0
    }

    pub const fn command_id(&self) -> u32 {
        self.command & GMCAPI_HEADER_COMMAND_ID_MASK
    }

    pub fn encode(&self, out: &mut [u8]) -> Result<(), Error> {
        if out.len() < GMCAPI_HEADER_BYTES {
            return Err(Error::BufferTooSmall);
        }
        out[0x00..0x04].copy_from_slice(&self.command.to_le_bytes());
        out[0x04..0x08].copy_from_slice(&self.size.to_le_bytes());
        out[0x08..0x10].copy_from_slice(&self.sequence.to_le_bytes());
        out[0x10..0x14].copy_from_slice(&self.param.to_le_bytes());
        out[0x14..GMCAPI_HEADER_BYTES].fill(0);
        Ok(())
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() < GMCAPI_HEADER_BYTES {
            return Err(Error::BufferTooSmall);
        }
        Ok(Self {
            command: u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            size: u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            sequence: u64::from_le_bytes([
                bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14],
                bytes[15],
            ]),
            param: u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]),
        })
    }
}

/// 32-bit folded 64-bit XOR checksum used by R580 `GSP_MSG_QUEUE_ELEMENT`.
pub fn message_checksum(bytes: &[u8]) -> u32 {
    let mut acc = 0u64;
    let (chunks, rem) = bytes.as_chunks::<8>();
    for chunk in chunks {
        acc ^= u64::from_le_bytes(*chunk);
    }
    if !rem.is_empty() {
        let mut tail = 0u64;
        for (i, &b) in rem.iter().enumerate() {
            tail |= u64::from(b) << (i * 8);
        }
        acc ^= tail;
    }
    (acc as u32) ^ ((acc >> 32) as u32)
}

/// Packs an R620 MCTP+NVDM `GSP_MSG_QUEUE_ELEMENT` frame carrying a vGPU RPC.
pub fn pack_message_620(
    frame: &mut [u8],
    nvdm_type: u8,
    rpc: &RpcHeader,
    payload: &[u8],
    encrypted: bool,
    auth_tag: Option<&[u8; 16]>,
) -> Result<(usize, u32), Error> {
    let hdr_bytes = if encrypted {
        MSG_ELEM_HDR_620_WITH_ENC
    } else {
        MSG_ELEM_HDR_620_NO_ENC
    };
    let rpc_len = rpc.length as usize;
    let rpc_max = if encrypted {
        RPC_MAX_LENGTH_620_ENCRYPTED
    } else {
        RPC_MAX_LENGTH_620
    };
    if !(RPC_HEADER_BYTES..=rpc_max).contains(&rpc_len) {
        return Err(Error::BadLength);
    }
    if rpc_len != RPC_HEADER_BYTES + payload.len() {
        return Err(Error::BufferTooSmall);
    }
    let total = hdr_bytes.checked_add(rpc_len).ok_or(Error::BadLength)?;
    let elem_count = total.div_ceil(MSG_PAGE_BYTES) as u32;
    let mctp_payload_size = if encrypted {
        (elem_count as usize) * MSG_PAGE_BYTES
    } else {
        total
    };
    if frame.len() < total {
        return Err(Error::BufferTooSmall);
    }
    frame[..hdr_bytes].fill(0);
    frame[0x00..0x04].copy_from_slice(&MCTP_MAGIC.to_le_bytes());
    frame[0x04..0x08].copy_from_slice(&(mctp_payload_size as u32).to_le_bytes());
    frame[0x08..0x0c].copy_from_slice(&mctp_create_transport_header(1, 1, 0, 0, 0).to_le_bytes());
    frame[0x0c..0x10].copy_from_slice(&mctp_create_nvdm_header(nvdm_type).to_le_bytes());
    if encrypted {
        if let Some(tag) = auth_tag {
            frame[0x10..0x20].copy_from_slice(tag);
        }
        frame[0x20..0x24].copy_from_slice(&(rpc_len as u32).to_le_bytes());
    } else {
        frame[0x10..0x14].copy_from_slice(&(rpc_len as u32).to_le_bytes());
    }
    rpc.encode(&mut frame[hdr_bytes..hdr_bytes + RPC_HEADER_BYTES])?;
    frame[hdr_bytes + RPC_HEADER_BYTES..total].copy_from_slice(payload);
    Ok((total, elem_count))
}

/// Packs one R620 MCTP+NVDM RPC frame where `rpc.length` may exceed `RPC_HEADER_BYTES + chunk.len()`
/// for the primary frame of a multi-record `CONTINUATION_RECORD` (`0x47`) transfer.
pub fn pack_rpc_chunk_620(
    frame: &mut [u8],
    nvdm_type: u8,
    rpc: &RpcHeader,
    chunk: &[u8],
) -> Result<(usize, u32), Error> {
    let chunk_rpc_len = RPC_HEADER_BYTES
        .checked_add(chunk.len())
        .ok_or(Error::BadLength)?;
    if chunk_rpc_len > RPC_MAX_LENGTH_620 {
        return Err(Error::BadLength);
    }
    let total = MSG_ELEM_HDR_620_NO_ENC
        .checked_add(chunk_rpc_len)
        .ok_or(Error::BadLength)?;
    let elem_count = total.div_ceil(MSG_PAGE_BYTES) as u32;
    if frame.len() < total {
        return Err(Error::BufferTooSmall);
    }
    frame[..MSG_ELEM_HDR_620_NO_ENC].fill(0);
    frame[0x00..0x04].copy_from_slice(&MCTP_MAGIC.to_le_bytes());
    frame[0x04..0x08].copy_from_slice(&(total as u32).to_le_bytes());
    frame[0x08..0x0c].copy_from_slice(&mctp_create_transport_header(1, 1, 0, 0, 0).to_le_bytes());
    frame[0x0c..0x10].copy_from_slice(&mctp_create_nvdm_header(nvdm_type).to_le_bytes());
    frame[0x10..0x14].copy_from_slice(&(chunk_rpc_len as u32).to_le_bytes());
    rpc.encode(&mut frame[MSG_ELEM_HDR_620_NO_ENC..MSG_ELEM_HDR_620_NO_ENC + RPC_HEADER_BYTES])?;
    frame[MSG_ELEM_HDR_620_NO_ENC + RPC_HEADER_BYTES..total].copy_from_slice(chunk);
    Ok((total, elem_count))
}

/// Packs an R620 MCTP+NVDM `NVDM_TYPE_GMCAPI` (`0x26`) command frame (`0x18` MCTP header +
/// `0x28` `GMCAPI_HEADER` + `payload`) into `frame`, returning `(total_bytes, element_pages)`.
pub fn pack_gmcapi_620(
    frame: &mut [u8],
    header: &GmcApiHeader,
    payload: &[u8],
) -> Result<(usize, u32), Error> {
    let gmc_len = GMCAPI_HEADER_BYTES
        .checked_add(payload.len())
        .ok_or(Error::BadLength)?;
    if gmc_len > RPC_MAX_LENGTH_620 {
        return Err(Error::BadLength);
    }
    let total = MSG_ELEM_HDR_620_NO_ENC + gmc_len;
    let elem_count = total.div_ceil(MSG_PAGE_BYTES) as u32;
    if frame.len() < total {
        return Err(Error::BufferTooSmall);
    }
    frame[..MSG_ELEM_HDR_620_NO_ENC].fill(0);
    frame[0x00..0x04].copy_from_slice(&MCTP_MAGIC.to_le_bytes());
    frame[0x04..0x08].copy_from_slice(&(total as u32).to_le_bytes());
    frame[0x08..0x0c].copy_from_slice(&mctp_create_transport_header(1, 1, 0, 0, 0).to_le_bytes());
    frame[0x0c..0x10].copy_from_slice(&mctp_create_nvdm_header(NVDM_TYPE_GMCAPI).to_le_bytes());
    frame[0x10..0x14].copy_from_slice(&(gmc_len as u32).to_le_bytes());
    header.encode(
        &mut frame[MSG_ELEM_HDR_620_NO_ENC..MSG_ELEM_HDR_620_NO_ENC + GMCAPI_HEADER_BYTES],
    )?;
    frame[MSG_ELEM_HDR_620_NO_ENC + GMCAPI_HEADER_BYTES..total].copy_from_slice(payload);
    Ok((total, elem_count))
}

/// Validates an R620 MCTP+NVDM `GSP_MSG_QUEUE_ELEMENT` envelope and returns `(nvdm_type, nvdm_payload)`.
/// Works for both `NVDM_TYPE_RM_RPC` (`0x25`) and `NVDM_TYPE_GMCAPI` (`0x26`).
pub fn unpack_raw_620(frame: &[u8], encrypted: bool) -> Result<(u8, &[u8]), Error> {
    let hdr_bytes = if encrypted {
        MSG_ELEM_HDR_620_WITH_ENC
    } else {
        MSG_ELEM_HDR_620_NO_ENC
    };
    if frame.len() < hdr_bytes {
        return Err(Error::BufferTooSmall);
    }
    let magic = u32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]);
    if magic == MCTP_MAGIC_SEEN {
        return Err(Error::StaleMessage);
    }
    if magic != MCTP_MAGIC {
        return Err(Error::BadSignature);
    }
    let mctp_payload_size = u32::from_le_bytes([frame[4], frame[5], frame[6], frame[7]]) as usize;
    let mctp_hdr = u32::from_le_bytes([frame[8], frame[9], frame[10], frame[11]]);
    let nvdm_hdr = u32::from_le_bytes([frame[12], frame[13], frame[14], frame[15]]);
    if mctp_header_version(mctp_hdr) != MCTP_HEADER_VERSION_1 as u8 {
        return Err(Error::BadVersion);
    }
    if nvdm_header_vendor_id(nvdm_hdr) != MCTP_MSG_HEADER_VENDOR_ID_NV as u16 {
        return Err(Error::BadSignature);
    }
    if mctp_payload_size < hdr_bytes || mctp_payload_size > frame.len() {
        return Err(Error::BadLength);
    }
    let nvdm_size_off = if encrypted { 0x20 } else { 0x10 };
    let nvdm_size = u32::from_le_bytes([
        frame[nvdm_size_off],
        frame[nvdm_size_off + 1],
        frame[nvdm_size_off + 2],
        frame[nvdm_size_off + 3],
    ]) as usize;
    let end = hdr_bytes.checked_add(nvdm_size).ok_or(Error::BadLength)?;
    if end > frame.len() {
        return Err(Error::BadLength);
    }
    Ok((nvdm_header_type(nvdm_hdr), &frame[hdr_bytes..end]))
}

/// Validates and unpacks an R620 MCTP+NVDM `GSP_MSG_QUEUE_ELEMENT` frame.
pub fn unpack_message_620(frame: &[u8], encrypted: bool) -> Result<(u8, RpcHeader, &[u8]), Error> {
    let hdr_bytes = if encrypted {
        MSG_ELEM_HDR_620_WITH_ENC
    } else {
        MSG_ELEM_HDR_620_NO_ENC
    };
    if frame.len() < hdr_bytes + RPC_HEADER_BYTES {
        return Err(Error::BufferTooSmall);
    }
    let magic = u32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]);
    if magic == MCTP_MAGIC_SEEN {
        return Err(Error::StaleMessage);
    }
    if magic != MCTP_MAGIC {
        return Err(Error::BadSignature);
    }
    let mctp_payload_size = u32::from_le_bytes([frame[4], frame[5], frame[6], frame[7]]) as usize;
    let mctp_hdr = u32::from_le_bytes([frame[8], frame[9], frame[10], frame[11]]);
    let nvdm_hdr = u32::from_le_bytes([frame[12], frame[13], frame[14], frame[15]]);
    if mctp_header_version(mctp_hdr) != MCTP_HEADER_VERSION_1 as u8 {
        return Err(Error::BadVersion);
    }
    if nvdm_header_vendor_id(nvdm_hdr) != MCTP_MSG_HEADER_VENDOR_ID_NV as u16 {
        return Err(Error::BadSignature);
    }
    if mctp_payload_size < hdr_bytes || mctp_payload_size > frame.len() {
        return Err(Error::BadLength);
    }
    let nvdm_size_off = if encrypted { 0x20 } else { 0x10 };
    let nvdm_size = u32::from_le_bytes([
        frame[nvdm_size_off],
        frame[nvdm_size_off + 1],
        frame[nvdm_size_off + 2],
        frame[nvdm_size_off + 3],
    ]) as usize;
    let rpc = RpcHeader::decode(&frame[hdr_bytes..])?;
    let rpc_len = rpc.length as usize;
    let rpc_max = if encrypted {
        RPC_MAX_LENGTH_620_ENCRYPTED
    } else {
        RPC_MAX_LENGTH_620
    };
    if !(RPC_HEADER_BYTES..=rpc_max).contains(&rpc_len) || rpc_len > nvdm_size {
        return Err(Error::BadLength);
    }
    let total = hdr_bytes.checked_add(rpc_len).ok_or(Error::BadLength)?;
    if total > frame.len() {
        return Err(Error::BadLength);
    }
    Ok((
        nvdm_header_type(nvdm_hdr),
        rpc,
        &frame[hdr_bytes + RPC_HEADER_BYTES..total],
    ))
}

/// Ring-buffer page arithmetic for one GSP-RM command or status queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueueRing {
    pub pages: u32,
    pub read_ptr: u32,
    pub write_ptr: u32,
}

impl QueueRing {
    pub const fn new(pages: u32) -> Self {
        Self {
            pages,
            read_ptr: 0,
            write_ptr: 0,
        }
    }

    pub const fn free_pages(&self) -> u32 {
        if self.pages <= 1 {
            return 0;
        }
        let w = self.write_ptr % self.pages;
        let r = self.read_ptr % self.pages;
        let used = if w >= r { w - r } else { self.pages - r + w };
        self.pages - 1 - used
    }

    pub fn reserve(&mut self, elem_pages: u32) -> Result<u32, Error> {
        if elem_pages == 0 || elem_pages > self.free_pages() {
            return Err(Error::QueueFull);
        }
        let start = self.write_ptr % self.pages;
        self.write_ptr = ((start as u64 + elem_pages as u64) % self.pages as u64) as u32;
        Ok(start)
    }

    pub fn consume(&mut self, elem_pages: u32) {
        if self.pages != 0 {
            let r = self.read_ptr % self.pages;
            self.read_ptr = ((r as u64 + elem_pages as u64) % self.pages as u64) as u32;
        }
    }
}

fn zero_slice(buf: &mut [u8]) {
    for b in buf.iter_mut() {
        *b = core::hint::black_box(0);
    }
}

fn copy_slice(dst: &mut [u8], src: &[u8]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = core::hint::black_box(s);
    }
}

fn rd_u32(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn rd_u64(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
}

fn wr_u32(out: &mut [u8], off: usize, v: u32) {
    let b = v.to_le_bytes();
    out[off..off + 4].copy_from_slice(&b);
}

fn wr_u64(out: &mut [u8], off: usize, v: u64) {
    let b = v.to_le_bytes();
    out[off..off + 8].copy_from_slice(&b);
}

/// Fixed payload byte size of `GSP_SET_SYSTEM_INFO` (`func::GSP_SET_SYSTEM_INFO = 0x48`, `_nv054780rm`).
pub const GSP_SET_SYSTEM_INFO_BYTES: usize = 0x3a8;

/// Exact wire layout of `GSP_SET_SYSTEM_INFO` (`0x3a8` bytes, matching `nvdriver/src/nvidia/src/gpu/ga10x_gsp.rs`
/// `write_system_info` verified on real Turing/Ampere/Ada/Blackwell silicon).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct GspSystemInfo {
    pub gpu_phys_addr: u64,             // +0x00 BAR0 physical address
    pub gpu_phys_fb_addr: u64,          // +0x08 BAR1 physical address
    pub gpu_phys_inst_addr: u64,        // +0x10 BAR2/BAR3 physical address
    pub gpu_phys_io_addr: u64,          // +0x18 PCI I/O BAR (0 on Blackwell)
    pub nv_domain_bus_device_func: u64, // +0x20 (domain << 32) | (bus << 8) | slot
    pub max_user_va: u64,               // +0x48
    pub pci_config_mirror_base: u32,    // +0x50 (0 on Blackwell; 0x88000 TU..AD; 0x92000 GH100)
    pub pci_config_mirror_size: u32,    // +0x54 (0 on Blackwell; 0x1000 TU..GH100)
    pub pci_vendor_device_id: u32,      // +0x58 (device << 16) | vendor
    pub pci_sub_id: u32,                // +0x5c (subsys_dev << 16) | subsys_ven
    pub pci_rev_id: u32,                // +0x60 revision
    pub cl_pdb_properties: u64,         // +0x70 bit 0 = PCIe root port / sysmem access
    pub behind_bridge: bool,            // +0x7c bGpuBehindBridge
    pub flr_supported: bool,            // +0x7d bFlrSupported
    pub bar0_64b: bool,                 // +0x7e b64bBar0Supported
    pub is_passthru: bool,              // +0x34a bIsPassthru
    pub link_cap: u32,                  // +0x384 PCI_EXP_LNKCAP
    pub host_page_size: u64,            // +0x398 host PAGE_SIZE (0x1000)
}

/// Windows driver metadata in R620 GSP initialization tags 0x1101 and 0x1102.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct R620GspDriver {
    version: [u8; 8],
    build: u32,
}

impl R620GspDriver {
    const WINDOWS_621_01: Self = Self {
        version: *b"621.01\0\0",
        build: 0x0255_94e5,
    };

    /// Selects the known Windows metadata using the ELF `.fwversion` string.
    /// Firmware without a verified mapping retains the original 621.01 values.
    pub fn for_windows_firmware(firmware_version: &[u8]) -> Self {
        match firmware_version {
            // Windows 621.40 uses firmware 620.73.04. Its GSP init builder
            // references "621.40" at 0x1401ae941 and writes 0x1102 at 0x1401ae979.
            b"620.73.04" => Self {
                version: *b"621.40\0\0",
                build: 0,
            },
            _ => Self::WINDOWS_621_01,
        }
    }
}

impl GspSystemInfo {
    pub fn encode(&self, out: &mut [u8]) -> Result<usize, Error> {
        if out.len() < GSP_SET_SYSTEM_INFO_BYTES {
            return Err(Error::BufferTooSmall);
        }
        zero_slice(&mut out[..GSP_SET_SYSTEM_INFO_BYTES]);
        wr_u64(out, 0x00, self.gpu_phys_addr);
        wr_u64(out, 0x08, self.gpu_phys_fb_addr);
        wr_u64(out, 0x10, self.gpu_phys_inst_addr);
        wr_u64(out, 0x18, self.gpu_phys_io_addr);
        wr_u64(out, 0x20, self.nv_domain_bus_device_func);
        wr_u64(out, 0x48, self.max_user_va);
        wr_u32(out, 0x50, self.pci_config_mirror_base);
        wr_u32(out, 0x54, self.pci_config_mirror_size);
        wr_u32(out, 0x58, self.pci_vendor_device_id);
        wr_u32(out, 0x5c, self.pci_sub_id);
        wr_u32(out, 0x60, self.pci_rev_id);
        wr_u64(
            out,
            0x70,
            if self.cl_pdb_properties != 0 {
                self.cl_pdb_properties
            } else {
                1
            },
        );
        out[0x7c] = u8::from(self.behind_bridge);
        out[0x7d] = u8::from(self.flr_supported);
        out[0x7e] = u8::from(self.bar0_64b);
        out[0x34a] = u8::from(self.is_passthru);
        wr_u32(out, 0x384, self.link_cap);
        wr_u64(
            out,
            0x398,
            if self.host_page_size != 0 {
                self.host_page_size
            } else {
                0x1000
            },
        );
        Ok(GSP_SET_SYSTEM_INFO_BYTES)
    }

    /// Encodes the R620 (`621.01` `0x1401adba0`) `GMCAPI_CMD_GSP_INIT` (`0x0001_0001`) 64-bit
    /// TLV input stream containing PCI identity, BAR0/1/2/IO addresses, BDF, bus/OS types,
    /// VA/page-size config, feature masks, and the Windows 621.01 version tags.
    pub fn encode_r620_gsp_init_tlv(&self, out: &mut [u8]) -> Result<usize, Error> {
        self.encode_r620_gsp_init_tlv_with_driver(out, R620GspDriver::WINDOWS_621_01)
    }

    pub fn encode_r620_gsp_init_tlv_with_driver(
        &self,
        out: &mut [u8],
        driver: R620GspDriver,
    ) -> Result<usize, Error> {
        let host_pg = if self.host_page_size != 0 {
            self.host_page_size as u32
        } else {
            0x1000
        };
        let words: [u64; 46] = [
            // Tag 0x0001: PCI device/subsys/rev (3 x u32)
            0x0000_0003_1000_0001,
            (u64::from(self.pci_sub_id) << 32) | u64::from(self.pci_vendor_device_id),
            u64::from(self.pci_rev_id),
            // Tag 0x1010: BAR0, BAR1, BAR2, IO physical addresses (4 x u64)
            0x0000_0004_2000_1010,
            self.gpu_phys_addr,
            self.gpu_phys_fb_addr,
            self.gpu_phys_inst_addr,
            self.gpu_phys_io_addr,
            // Tag 0x1020: nvDomainBusDeviceFunc (1 x u64)
            0x0000_0001_2000_1020,
            self.nv_domain_bus_device_func,
            // Tag 0x0070: bus type = 1 (PCIe, verified at 621.01 0x1401adcc1)
            0x0000_0001_0000_0070,
            // Tag 0x0071: OS type = 2 (Windows, verified at 621.01 0x1401add12)
            0x0000_0002_0000_0071,
            // Tag 0x0010..0x0011: pciConfigMirrorBase (lo32) + pciConfigMirrorSize (hi32)
            // (verified at 621.01 0x1401add87 and gsp_ga10x.bin rm.elf 0x19352ac/0x1935292 -> s6+0x50/0x54)
            0x0000_0002_1000_0010,
            (u64::from(self.pci_config_mirror_size) << 32) | u64::from(self.pci_config_mirror_base),
            // Tag 0x0031: inline u32 = 0
            0x0000_0000_0000_0031,
            // Tag 0x0050: upstream bridge IDs (3 x u32)
            0x0000_0003_1000_0050,
            0,
            0,
            // Tag 0x1030: 1 x u64 = 0
            0x0000_0001_2000_1030,
            0,
            // Tag 0x0020: inline u32 = 0
            0x0000_0000_0000_0020,
            // Tag 0x1031: maxUserVa + osTime (2 x u64)
            0x0000_0002_2000_1031,
            self.max_user_va,
            0,
            // Tag 0x0078: hostPageSize = 0x1000 (verified at 621.01 0x1401ae062 -> 0x14001ae90)
            (u64::from(host_pg) << 32) | 0x0000_0078,
            // Tag 0x00a0..0x00a2: mandatory RM timeouts (1.8s, 1.8s, 30s; verified at 621.01 0x1401ae08f
            // and enforced non-zero in gsp_ga10x.bin rm.elf 0x1938ed6..0x1938ef6)
            0x0000_0003_1000_00a0,
            0x001b_7740_001b_7740,
            0x0000_0000_01c9_c380,
            // Tag 0x0040: hypervisor type + domain (2 x u32, verified at 621.01 0x1401ae376 -> 0x1401c4ac9)
            0x0000_0002_1000_0040,
            4,
            // Tag 0x0060: inline u32 = 0 (CPU/OS capability flags)
            0x0000_0000_0000_0060,
            // Tag 0x1000: feature flag bitmasks (4 x u64, 0x20 verified at 621.01 0x1401ae539)
            0x0000_0004_2000_1000,
            0,
            0x20,
            0,
            0,
            // Tag 0x1100: driver tag string "NVRM\0" (len 5)
            0x0000_0005_3000_1100,
            u64::from_le_bytes(*b"NVRM\0\0\0\0"),
            // Tag 0x1101: null-terminated Windows driver version (len 7).
            0x0000_0007_3000_1101,
            u64::from_le_bytes(driver.version),
            // Tag 0x1102: inline build CL.
            (u64::from(driver.build) << 32) | 0x0000_1102,
            // Tag 0x1110: ABI revision = 3 (verified at 621.01 0x1401ae77f)
            0x0000_0003_0000_1110,
            // Tag 0x3070 + 0x3071: minimal registry entry ("RmGspLogLevel\0" = 0) so rm.elf
            // `0x1935794` sets `bRegistryInitialized = 1` (verified at 621.01 0x1401ad4f7..0x1401ad55a).
            0x0000_000e_3000_3070,
            u64::from_le_bytes(*b"RmGspLog"),
            u64::from_le_bytes(*b"Level\0\0\0"),
            0x0000_0000_0000_3071,
        ];
        let total = words.len() * 8;
        if out.len() < total {
            return Err(Error::BufferTooSmall);
        }
        for (i, &w) in words.iter().enumerate() {
            wr_u64(out, i * 8, w);
        }
        Ok(total)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() < GSP_SET_SYSTEM_INFO_BYTES {
            return Err(Error::BufferTooSmall);
        }
        Ok(Self {
            gpu_phys_addr: rd_u64(bytes, 0x00),
            gpu_phys_fb_addr: rd_u64(bytes, 0x08),
            gpu_phys_inst_addr: rd_u64(bytes, 0x10),
            gpu_phys_io_addr: rd_u64(bytes, 0x18),
            nv_domain_bus_device_func: rd_u64(bytes, 0x20),
            max_user_va: rd_u64(bytes, 0x48),
            pci_config_mirror_base: rd_u32(bytes, 0x50),
            pci_config_mirror_size: rd_u32(bytes, 0x54),
            pci_vendor_device_id: rd_u32(bytes, 0x58),
            pci_sub_id: rd_u32(bytes, 0x5c),
            pci_rev_id: rd_u32(bytes, 0x60),
            cl_pdb_properties: rd_u64(bytes, 0x70),
            behind_bridge: bytes[0x7c] != 0,
            flr_supported: bytes[0x7d] != 0,
            bar0_64b: bytes[0x7e] != 0,
            is_passthru: bytes[0x34a] != 0,
            link_cap: rd_u32(bytes, 0x384),
            host_page_size: rd_u64(bytes, 0x398),
        })
    }
}

/// Core `GspStaticConfigInfo` subset returned by `GET_GSP_STATIC_INFO` (`0x41`).
pub const GSP_STATIC_CONFIG_INFO_BYTES: usize = 0x80;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspStaticConfigInfo {
    pub fb_length: u64,
    pub bar1_pde_base: u64,
    pub bar2_pde_base: u64,
    pub vmmu_segment_size: u64,
    pub internal_client: u32,
    pub internal_device: u32,
    pub internal_subdevice: u32,
    pub sm_count: u32,
    pub gpu_name: [u8; 64],
}

impl Default for GspStaticConfigInfo {
    fn default() -> Self {
        Self {
            fb_length: 0,
            bar1_pde_base: 0,
            bar2_pde_base: 0,
            vmmu_segment_size: 0,
            internal_client: 0,
            internal_device: 0,
            internal_subdevice: 0,
            sm_count: 0,
            gpu_name: [0u8; 64],
        }
    }
}

impl GspStaticConfigInfo {
    pub fn encode(&self, out: &mut [u8]) -> Result<usize, Error> {
        if out.len() < GSP_STATIC_CONFIG_INFO_BYTES {
            return Err(Error::BufferTooSmall);
        }
        zero_slice(&mut out[..GSP_STATIC_CONFIG_INFO_BYTES]);
        wr_u64(out, 0x00, self.fb_length);
        wr_u64(out, 0x08, self.bar1_pde_base);
        wr_u64(out, 0x10, self.bar2_pde_base);
        wr_u64(out, 0x18, self.vmmu_segment_size);
        wr_u32(out, 0x20, self.internal_client);
        wr_u32(out, 0x24, self.internal_device);
        wr_u32(out, 0x28, self.internal_subdevice);
        wr_u32(out, 0x2c, self.sm_count);
        copy_slice(&mut out[0x40..0x80], &self.gpu_name);
        Ok(GSP_STATIC_CONFIG_INFO_BYTES)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() < GSP_STATIC_CONFIG_INFO_BYTES {
            return Err(Error::BufferTooSmall);
        }
        let mut gpu_name = [0u8; 64];
        copy_slice(&mut gpu_name, &bytes[0x40..0x80]);
        Ok(Self {
            fb_length: rd_u64(bytes, 0x00),
            bar1_pde_base: rd_u64(bytes, 0x08),
            bar2_pde_base: rd_u64(bytes, 0x10),
            vmmu_segment_size: rd_u64(bytes, 0x18),
            internal_client: rd_u32(bytes, 0x20),
            internal_device: rd_u32(bytes, 0x24),
            internal_subdevice: rd_u32(bytes, 0x28),
            sm_count: rd_u32(bytes, 0x2c),
            gpu_name,
        })
    }

    /// Decodes an R620 `GMCAPI_CMD_GSP_INIT` (`0x0101_0001`) 64-bit TLV response stream
    /// (walker verified at `621.01` `0x14064a0e0`, tag table at `0x1401b35a0`) into
    /// `GspStaticConfigInfo`.
    pub fn decode_r620_gsp_init_reply(declared_len: u32, payload: &[u8]) -> Result<Self, Error> {
        if declared_len as usize != payload.len() {
            return Err(Error::BadLength);
        }
        Self::decode_r620_gsp_init_tlv(payload)
    }

    pub fn decode_r620_gsp_init_tlv(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.is_empty() || !bytes.len().is_multiple_of(8) {
            return Err(Error::BadLength);
        }
        let mut out = Self::default();
        let word_count = bytes.len() / 8;
        let mut wi = 0usize;
        while wi < word_count {
            let hdr = rd_u64(bytes, wi * 8);
            wi += 1;
            let tag = (hdr & 0xffff) as u32;
            let kind = ((hdr >> 28) & 0xf) as u8;
            let hi32 = (hdr >> 32) as u32;
            match kind {
                0 => {
                    // Inline u32 for `tag`.
                    match tag {
                        0x0ff0 => out.internal_client = hi32,
                        0x0ff1 => out.internal_device = hi32,
                        0x0ff2 => out.internal_subdevice = hi32,
                        _ => {}
                    }
                }
                1 => {
                    // `hi32` contiguous u32 tags (`tag + i`).
                    let count = hi32 as usize;
                    let extra_words = count.saturating_mul(4).div_ceil(8);
                    if wi + extra_words > word_count {
                        return Err(Error::BadLength);
                    }
                    let base_off = wi * 8;
                    for i in 0..count {
                        let v = rd_u32(bytes, base_off + i * 4);
                        match tag.wrapping_add(i as u32) {
                            0x0ff0 => out.internal_client = v,
                            0x0ff1 => out.internal_device = v,
                            0x0ff2 => out.internal_subdevice = v,
                            _ => {}
                        }
                    }
                    wi += extra_words;
                }
                2 => {
                    // `hi32` contiguous u64 tags (`tag + i`).
                    let count = hi32 as usize;
                    if wi + count > word_count {
                        return Err(Error::BadLength);
                    }
                    let base_off = wi * 8;
                    for i in 0..count {
                        let v = rd_u64(bytes, base_off + i * 8);
                        match tag.wrapping_add(i as u32) {
                            0x1010 => out.fb_length = v,
                            0x1020 => out.bar1_pde_base = v,
                            0x1021 => out.bar2_pde_base = v,
                            0x1080 => out.vmmu_segment_size = v,
                            _ => {}
                        }
                    }
                    wi += count;
                }
                3 => {
                    // Byte/string blob (`hi32` bytes).
                    let byte_len = hi32 as usize;
                    let extra_words = byte_len.div_ceil(8);
                    if wi + extra_words > word_count {
                        return Err(Error::BadLength);
                    }
                    let base_off = wi * 8;
                    if tag == 0x2000 {
                        let n = byte_len.min(out.gpu_name.len());
                        copy_slice(&mut out.gpu_name[..n], &bytes[base_off..base_off + n]);
                    }
                    wi += extra_words;
                }
                4 => {
                    // Single-tag u32 array (`hi32` elements).
                    let extra_words = (hi32 as usize).saturating_mul(4).div_ceil(8);
                    if wi + extra_words > word_count {
                        return Err(Error::BadLength);
                    }
                    wi += extra_words;
                }
                5 => {
                    // Single-tag u64 array (`hi32` elements).
                    let count = hi32 as usize;
                    if wi + count > word_count {
                        return Err(Error::BadLength);
                    }
                    wi += count;
                }
                _ => return Err(Error::BadVersion),
            }
        }
        if out.fb_length == 0
            || out.internal_client == 0
            || out.internal_device == 0
            || out.internal_subdevice == 0
        {
            return Err(Error::MissingStaticConfig);
        }
        Ok(out)
    }
}

/// `PACKED_REGISTRY_ENTRY` value type (`1=DWORD, 2=BINARY, 3=STRING`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegistryEntryType {
    None = 0,
    Dword = 1,
    Binary = 2,
    String = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegistryValue<'a> {
    Dword(u32),
    Binary(&'a [u8]),
    String(&'a [u8]),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegistryEntry<'a> {
    pub name: &'a str,
    pub value: RegistryValue<'a>,
}

pub fn packed_registry_size(entries: &[RegistryEntry<'_>]) -> Result<usize, Error> {
    let mut total = 8usize
        .checked_add(entries.len().checked_mul(16).ok_or(Error::BadLength)?)
        .ok_or(Error::BadLength)?;
    for entry in entries {
        total = total
            .checked_add(entry.name.len())
            .and_then(|n| n.checked_add(1))
            .ok_or(Error::BadLength)?;
        match entry.value {
            RegistryValue::Dword(_) => {}
            RegistryValue::Binary(b) | RegistryValue::String(b) => {
                total = total.checked_add(b.len()).ok_or(Error::BadLength)?;
            }
        }
    }
    Ok(total)
}

pub fn encode_packed_registry(
    entries: &[RegistryEntry<'_>],
    out: &mut [u8],
) -> Result<usize, Error> {
    let total = packed_registry_size(entries)?;
    if out.len() < total {
        return Err(Error::BufferTooSmall);
    }
    zero_slice(&mut out[..total]);
    wr_u32(out, 0x00, total as u32);
    wr_u32(out, 0x04, entries.len() as u32);
    let mut data_off = 8 + entries.len() * 16;
    for (idx, entry) in entries.iter().enumerate() {
        let eoff = 8 + idx * 16;
        let name_bytes = entry.name.as_bytes();
        wr_u32(out, eoff, data_off as u32);
        copy_slice(&mut out[data_off..data_off + name_bytes.len()], name_bytes);
        out[data_off + name_bytes.len()] = 0;
        data_off += name_bytes.len() + 1;
        match entry.value {
            RegistryValue::Dword(v) => {
                out[eoff + 4] = RegistryEntryType::Dword as u8;
                wr_u32(out, eoff + 8, v);
                wr_u32(out, eoff + 12, 4);
            }
            RegistryValue::Binary(b) => {
                out[eoff + 4] = RegistryEntryType::Binary as u8;
                if !b.is_empty() {
                    wr_u32(out, eoff + 8, data_off as u32);
                    wr_u32(out, eoff + 12, b.len() as u32);
                    copy_slice(&mut out[data_off..data_off + b.len()], b);
                    data_off += b.len();
                }
            }
            RegistryValue::String(s) => {
                out[eoff + 4] = RegistryEntryType::String as u8;
                if !s.is_empty() {
                    wr_u32(out, eoff + 8, data_off as u32);
                    wr_u32(out, eoff + 12, s.len() as u32);
                    copy_slice(&mut out[data_off..data_off + s.len()], s);
                    data_off += s.len();
                }
            }
        }
    }
    Ok(total)
}

/// Feature-unlock registry configuration carried over from `nvdriver`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspUnlockRegistryConfig {
    pub enable_resizable_bar: bool,
    pub enable_dyn_bar1_p2p: bool,
    pub unpriv_profiling: bool,
    pub disable_ecc: bool,
}

impl Default for GspUnlockRegistryConfig {
    fn default() -> Self {
        Self {
            enable_resizable_bar: true,
            enable_dyn_bar1_p2p: true,
            unpriv_profiling: true,
            disable_ecc: false,
        }
    }
}

pub fn pack_unlock_registry(cfg: GspUnlockRegistryConfig, out: &mut [u8]) -> Result<usize, Error> {
    let mut entries = [RegistryEntry {
        name: "",
        value: RegistryValue::Dword(0),
    }; 9];
    let mut n = 0usize;
    // Canonical base registry keys GSP-RM always boots with (matching `nvdriver` `REGISTRY`).
    entries[n] = RegistryEntry {
        name: "RMSecBusResetEnable",
        value: RegistryValue::Dword(1),
    };
    n += 1;
    entries[n] = RegistryEntry {
        name: "RMForcePcieConfigSave",
        value: RegistryValue::Dword(1),
    };
    n += 1;
    entries[n] = RegistryEntry {
        name: "RMDevidCheckIgnore",
        value: RegistryValue::Dword(1),
    };
    n += 1;
    if cfg.enable_resizable_bar {
        entries[n] = RegistryEntry {
            name: "EnableResizableBar",
            value: RegistryValue::Dword(1),
        };
        n += 1;
    }
    if cfg.enable_dyn_bar1_p2p {
        entries[n] = RegistryEntry {
            name: "RMDynBar1P2PEnable",
            value: RegistryValue::Dword(1),
        };
        n += 1;
        entries[n] = RegistryEntry {
            name: "RMDisableFeatureDisablement",
            value: RegistryValue::Dword(1),
        };
        n += 1;
        entries[n] = RegistryEntry {
            name: "RMForceP2PType",
            value: RegistryValue::Dword(2),
        };
        n += 1;
    }
    if cfg.unpriv_profiling {
        entries[n] = RegistryEntry {
            name: "RMRestrictProfilingToAdminUsers",
            value: RegistryValue::Dword(0),
        };
        n += 1;
    }
    if cfg.disable_ecc {
        entries[n] = RegistryEntry {
            name: "RMEnableEcc",
            value: RegistryValue::Dword(0),
        };
        n += 1;
    }
    encode_packed_registry(&entries[..n], out)
}

/// Multi-page `CONTINUATION_RECORD` (`0x47`) fragmentation iterator matching `_nv013893rm`.
#[derive(Clone, Copy, Debug)]
pub struct ContinuationSplitter<'a> {
    function: u32,
    gfid: u32,
    next_seq: u32,
    max_rpc_bytes: usize,
    payload: &'a [u8],
    offset: usize,
    sent_primary: bool,
}

impl<'a> ContinuationSplitter<'a> {
    pub fn new(
        function: u32,
        payload: &'a [u8],
        start_seq: u32,
        gfid: u32,
        max_rpc_bytes: usize,
    ) -> Result<Self, Error> {
        if max_rpc_bytes <= RPC_HEADER_BYTES || max_rpc_bytes > RPC_MAX_LENGTH_620 {
            return Err(Error::BadLength);
        }
        Ok(Self {
            function,
            gfid,
            next_seq: start_seq,
            max_rpc_bytes,
            payload,
            offset: 0,
            sent_primary: false,
        })
    }

    pub fn packet_count(&self) -> usize {
        let max_body = self.max_rpc_bytes - RPC_HEADER_BYTES;
        if self.payload.is_empty() {
            1
        } else {
            self.payload.len().div_ceil(max_body)
        }
    }

    pub fn next_chunk(&mut self) -> Option<(RpcHeader, &'a [u8])> {
        let max_body = self.max_rpc_bytes - RPC_HEADER_BYTES;
        if !self.sent_primary {
            self.sent_primary = true;
            let take = self.payload.len().min(max_body);
            let slice = &self.payload[..take];
            self.offset = take;
            let seq = self.next_seq;
            self.next_seq = self.next_seq.wrapping_add(1);
            return Some((
                RpcHeader::request(self.function, take as u32, seq, self.gfid),
                slice,
            ));
        }
        if self.offset >= self.payload.len() {
            return None;
        }
        let rem = self.payload.len() - self.offset;
        let take = rem.min(max_body);
        let slice = &self.payload[self.offset..self.offset + take];
        self.offset += take;
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        Some((
            RpcHeader::request(func::CONTINUATION_RECORD, take as u32, seq, self.gfid),
            slice,
        ))
    }
}

/// Multi-page `CONTINUATION_RECORD` (`0x47`) reassembler matching `_nv013893rm`.
#[derive(Clone, Copy, Debug)]
pub struct ContinuationAssembler {
    expected_func: u32,
    expected_seq: u32,
    expected_payload_len: usize,
    received_bytes: usize,
    received_primary: bool,
    primary_status: u32,
}

impl ContinuationAssembler {
    pub const fn new(expected_func: u32, start_seq: u32, expected_payload_len: usize) -> Self {
        Self {
            expected_func,
            expected_seq: start_seq,
            expected_payload_len,
            received_bytes: 0,
            received_primary: false,
            primary_status: RPC_RESULT_SENTINEL,
        }
    }

    pub const fn is_complete(&self) -> bool {
        self.received_primary && self.received_bytes >= self.expected_payload_len
    }

    pub const fn received_bytes(&self) -> usize {
        self.received_bytes
    }

    pub const fn primary_status(&self) -> NvStatus {
        NvStatus(self.primary_status)
    }

    pub fn push(&mut self, hdr: &RpcHeader, payload: &[u8], out: &mut [u8]) -> Result<bool, Error> {
        if hdr.sequence != self.expected_seq {
            return Err(Error::BadLength);
        }
        if !self.received_primary {
            if hdr.function != self.expected_func {
                return Err(Error::BadSignature);
            }
            self.received_primary = true;
            self.primary_status = hdr.rpc_result;
        } else if hdr.function != func::CONTINUATION_RECORD {
            return Err(Error::BadSignature);
        }
        let rem = self
            .expected_payload_len
            .saturating_sub(self.received_bytes);
        let take = payload.len().min(rem);
        if self.received_bytes + take > out.len() {
            return Err(Error::BufferTooSmall);
        }
        copy_slice(
            &mut out[self.received_bytes..self.received_bytes + take],
            &payload[..take],
        );
        self.received_bytes += take;
        self.expected_seq = self.expected_seq.wrapping_add(1);
        Ok(self.is_complete())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn r620_init_rejects_incomplete_static_configuration() {
        assert!(GspStaticConfigInfo::decode_r620_gsp_init_tlv(&[]).is_err());

        let complete = [
            0x0000_0001_2000_1010_u64,
            0x0000_0002_f000_0000,
            0x0000_0003_1000_0ff0,
            0xabcd_0080_c200_0006,
            0x0000_0000_abcd_2080,
        ];
        let mut payload = [0; 41];
        for (index, word) in complete.into_iter().enumerate() {
            wr_u64(&mut payload, index * 8, word);
        }
        assert!(GspStaticConfigInfo::decode_r620_gsp_init_tlv(&payload).is_err());
        assert_eq!(
            GspStaticConfigInfo::decode_r620_gsp_init_reply(48, &payload[..40]),
            Err(Error::BadLength),
        );
        for (offset, length) in [(8, 8), (24, 4), (28, 4), (32, 4)] {
            let mut missing = payload;
            missing[offset..offset + length].fill(0);
            assert_eq!(
                GspStaticConfigInfo::decode_r620_gsp_init_reply(40, &missing[..40]),
                Err(Error::MissingStaticConfig),
            );
        }
        assert!(GspStaticConfigInfo::decode_r620_gsp_init_reply(40, &payload[..40]).is_ok());
    }

    #[test]
    fn r620_init_carries_the_windows_driver_metadata_for_the_loaded_firmware() {
        let sys = GspSystemInfo::default();
        for (firmware, version, build) in [
            (&b"620.67.01"[..], *b"621.01\0\0", 0x0255_94e5_u64),
            (&b"620.73.04"[..], *b"621.40\0\0", 0),
            (&b"620.85.01"[..], *b"621.01\0\0", 0x0255_94e5),
        ] {
            let mut payload = [0; 512];
            let length = sys
                .encode_r620_gsp_init_tlv_with_driver(
                    &mut payload,
                    R620GspDriver::for_windows_firmware(firmware),
                )
                .unwrap();
            let expected = [
                0x0000_0007_3000_1101,
                u64::from_le_bytes(version),
                (build << 32) | 0x0000_1102,
                0x0000_0003_0000_1110,
            ];
            let (words, remainder) = payload[..length].as_chunks::<8>();
            assert!(remainder.is_empty());
            assert!(words
                .iter()
                .copied()
                .map(u64::from_le_bytes)
                .skip_while(|word| *word != expected[0])
                .take(expected.len())
                .eq(expected));
        }
    }

    #[test]
    fn r620_mctp_nvdm_roundtrip_and_boot_phase() {
        let mut frame = [0u8; 256];
        let payload = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
        let rpc = RpcHeader::request(func::GSP_SET_SYSTEM_INFO, payload.len() as u32, 7, 0);
        let (total, elems) =
            pack_message_620(&mut frame, NVDM_TYPE_RM_RPC, &rpc, &payload, false, None).unwrap();
        assert_eq!(total, MSG_ELEM_HDR_620_NO_ENC + RPC_HEADER_BYTES + 8);
        assert_eq!(elems, 1);

        let (nvdm_type, decoded_rpc, decoded_payload) = unpack_message_620(&frame, false).unwrap();
        assert_eq!(nvdm_type, NVDM_TYPE_RM_RPC);
        assert_eq!(decoded_rpc, rpc);
        assert_eq!(decoded_payload, &payload);

        // Stale "SEEN" rejection
        frame[0..4].copy_from_slice(&MCTP_MAGIC_SEEN.to_le_bytes());
        assert_eq!(unpack_message_620(&frame, false), Err(Error::StaleMessage));

        // Boot phase progression
        let mut phase = BootPhase::Reset;
        for step in [
            func::GSP_SET_SYSTEM_INFO,
            func::SET_REGISTRY,
            event::GSP_INIT_DONE,
            func::GET_GSP_STATIC_INFO,
            func::GSP_INIT_POST_OBJGPU,
        ] {
            phase = phase.advance(step).unwrap();
        }
        assert_eq!(phase, BootPhase::Ready);

        // GMCAPI header + frame + R620 GSP_INIT TLV roundtrip
        let mut gbuf = [0u8; GMCAPI_HEADER_BYTES];
        let g = GmcApiHeader::request(gmcapi_cmd::GSP_INIT, 0x40, 1, 0x100);
        g.encode(&mut gbuf).unwrap();
        let g2 = GmcApiHeader::decode(&gbuf).unwrap();
        assert_eq!(g2, g);
        assert!(!g2.is_response());
        assert_eq!(g2.command_id(), gmcapi_cmd::GSP_INIT);

        let sys = GspSystemInfo {
            gpu_phys_addr: 0x8000_0000,
            gpu_phys_fb_addr: 0x38_2800_0000,
            gpu_phys_inst_addr: 0x38_3000_0000,
            nv_domain_bus_device_func: 0x0600,
            max_user_va: 0x0000_7fff_ffff_0000,
            pci_vendor_device_id: 0x2b85_10de,
            pci_sub_id: 0x1761_19da,
            pci_rev_id: 0xa1,
            host_page_size: 0x1000,
            ..GspSystemInfo::default()
        };
        let mut tlv = [0u8; 512];
        let tlv_len = sys.encode_r620_gsp_init_tlv(&mut tlv).unwrap();
        assert_eq!(tlv_len, 46 * 8);
        let mut gframe = [0u8; 512];
        let ghdr = GmcApiHeader::request(gmcapi_cmd::GSP_INIT, tlv_len as u32, 0, 0xc000);
        let (gtotal, gpages) = pack_gmcapi_620(&mut gframe, &ghdr, &tlv[..tlv_len]).unwrap();
        assert_eq!(gpages, 1);
        let (nvdm_t, raw_g) = unpack_raw_620(&gframe[..gtotal], false).unwrap();
        assert_eq!(nvdm_t, NVDM_TYPE_GMCAPI);
        assert_eq!(GmcApiHeader::decode(raw_g).unwrap(), ghdr);
        assert_eq!(&raw_g[GMCAPI_HEADER_BYTES..], &tlv[..tlv_len]);

        // R620 GMCAPI_CMD_GSP_INIT response TLV decode (tag 0x2000 gpuName + 0x1010/0x1020/0x1021 + 0x0ff0..0x0ff2)
        let resp_words: [u64; 12] = [
            0x0000_0018_3000_2000,
            u64::from_le_bytes(*b"NVIDIA G"),
            u64::from_le_bytes(*b"eForce R"),
            u64::from_le_bytes(*b"TX 5090\0"),
            0x0000_0001_2000_1010,
            0x0000_0007_f5f0_0000,
            0x0000_0002_2000_1020,
            0x0000_0007_f000_0000,
            0x0000_0007_f010_0000,
            0x0000_0003_1000_0ff0,
            (0xc1d0_0002u64 << 32) | 0xc1d0_0001u64,
            0xc1d0_0003u64,
        ];
        let mut resp_bytes = [0u8; 96];
        for (i, w) in resp_words.iter().enumerate() {
            resp_bytes[i * 8..i * 8 + 8].copy_from_slice(&w.to_le_bytes());
        }
        let info = GspStaticConfigInfo::decode_r620_gsp_init_tlv(&resp_bytes).unwrap();
        assert_eq!(&info.gpu_name[..24], b"NVIDIA GeForce RTX 5090\0");
        assert_eq!(info.fb_length, 0x0000_0007_f5f0_0000);
        assert_eq!(info.bar1_pde_base, 0x0000_0007_f000_0000);
        assert_eq!(info.bar2_pde_base, 0x0000_0007_f010_0000);
        assert_eq!(info.internal_client, 0xc1d0_0001);
        assert_eq!(info.internal_device, 0xc1d0_0002);
        assert_eq!(info.internal_subdevice, 0xc1d0_0003);

        // Doorbell register offsets
        assert_eq!(cmdq_head_reg(0), Some(0x0011_0c00));
        assert_eq!(msgq_head_reg(0), Some(0x0011_0c80));
        assert_eq!(cmdq_head_reg(8), None);
    }

    #[test]
    fn wave16_gsp_rm_control_alloc_free_and_continuation_chunk_codecs() {
        // 1. RmControlHeader (0x28 B) roundtrip
        let ctrl_hdr = RmControlHeader {
            client: 0xc200_0006,
            object: 0xabcd_2080,
            cmd: 0x2080_121b,
            status: 0,
            params_size: 8,
        };
        let params = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let mut wire = [0u8; RM_CONTROL_HEADER_BYTES + 8];
        let total = ctrl_hdr.encode(&params, &mut wire).unwrap();
        assert_eq!(total, RM_CONTROL_HEADER_BYTES + 8);
        let (dec_hdr, dec_params) = RmControlHeader::decode(&wire[..total]).unwrap();
        assert_eq!(dec_hdr, ctrl_hdr);
        assert_eq!(dec_params, &params);

        // 2. RmAllocHeader (0x20 B) + FreePayload (0x10 B) roundtrip
        let alloc_hdr = RmAllocHeader {
            client: 0xc200_0006,
            parent: 0xabcd_0080,
            object: 0xabcd_2080,
            class: 0x2080,
            status: 0,
            params_size: 4,
        };
        let mut awire = [0u8; RM_ALLOC_HEADER_BYTES + 4];
        let atotal = alloc_hdr
            .encode(&[0xaa, 0xbb, 0xcc, 0xdd], &mut awire)
            .unwrap();
        assert_eq!(atotal, RM_ALLOC_HEADER_BYTES + 4);
        let (dec_a, dec_ap) = RmAllocHeader::decode(&awire).unwrap();
        assert_eq!(dec_a, alloc_hdr);
        assert_eq!(dec_ap, &[0xaa, 0xbb, 0xcc, 0xdd]);

        let fp = FreePayload {
            client: 0xc200_0006,
            parent: 0xabcd_0080,
            object: 0xabcd_2080,
            status: 0,
        };
        let mut fwire = [0u8; FREE_PAYLOAD_BYTES];
        assert_eq!(fp.encode(&mut fwire).unwrap(), FREE_PAYLOAD_BYTES);
        assert_eq!(
            u32::from_le_bytes(fwire[0..4].try_into().unwrap()),
            0xc200_0006
        );
        assert_eq!(
            u32::from_le_bytes(fwire[8..12].try_into().unwrap()),
            0xabcd_2080
        );

        // 3. pack_rpc_chunk_620 preserves total rpc.length across split continuation chunks
        let rpc = RpcHeader::request(func::GSP_RM_CONTROL, 0x18000, 1, 0);
        let chunk = [0x5au8; 64];
        let mut frame = [0u8; MSG_PAGE_BYTES];
        let (flen, pages) = pack_rpc_chunk_620(&mut frame, NVDM_TYPE_RM_RPC, &rpc, &chunk).unwrap();
        assert_eq!(pages, 1);
        assert_eq!(
            flen,
            MSG_ELEM_HDR_620_NO_ENC + RPC_HEADER_BYTES + chunk.len()
        );
        let (nvdm_t, raw) = unpack_raw_620(&frame[..flen], false).unwrap();
        assert_eq!(nvdm_t, NVDM_TYPE_RM_RPC);
        let dec_rpc = RpcHeader::decode(raw).unwrap();
        assert_eq!(dec_rpc.length, 0x18000 + RPC_HEADER_BYTES as u32);
        assert_eq!(&raw[RPC_HEADER_BYTES..], &chunk);
    }
}
