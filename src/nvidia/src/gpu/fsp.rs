//! FSP Chain-of-Trust boot of GSP-FMC on Blackwell 2 (`GB202` RTX 5090..`GB207`).
//!
//! Ported cleanly from `nvdriver/src/nvidia/src/gpu/fsp.rs` (`#![no_std]`, `#![forbid(unsafe_code)]`)
//! over `crate::gpu::MmioAccess`.

use crate::gpu::chip_arch::ArchFamily;
use crate::gpu::gsp_rpc::mctp_create_nvdm_header;
use crate::gpu::MmioAccess;
use nv_win_abi::NvStatus;

/// `NV_THERM_I2CS_SCRATCH_FSP_BOOT_COMPLETE` (GB202).
pub const THERM_FSP_BOOT_COMPLETE: u32 = 0x00ad_00bc;
pub const FSP_BOOT_SUCCESS: u32 = 0xff;
/// `NV_PGSP_FALCON_HWCFG2`.
pub const NV_PGSP_FALCON_HWCFG2: u32 = 0x0011_00f4;

/// RM channel 0 FSP EMEM & queue doorbell registers.
pub const FSP_EMEMC: u32 = 0x008f_2ac0;
pub const FSP_EMEMD: u32 = 0x008f_2ac4;
pub const FSP_QUEUE_HEAD: u32 = 0x008f_2c00;
pub const FSP_QUEUE_TAIL: u32 = 0x008f_2c04;
pub const FSP_MSGQ_HEAD: u32 = 0x008f_2c80;
pub const FSP_MSGQ_TAIL: u32 = 0x008f_2c84;
pub const FSP_SCRATCH_GROUP_2: u32 = 0x008f_0320;
const EMEMC_AINCW: u32 = 1 << 24;
const EMEMC_AINCR: u32 = 1 << 25;

/// `NV_PFB_FBHUB0_PCIE_FLUSH_SYSMEM_ADDR_LO/HI` (GB20x).
pub const FBHUB0_FLUSH_SYSMEM_LO: u32 = 0x008a_1d58;
pub const FBHUB0_FLUSH_SYSMEM_HI: u32 = 0x008a_1d5c;

/// `NV_PBUS_SW_SCRATCH(61..63)` FRTS sysmem handoff registers (`621.01` `0x140bb6040`).
pub const NV_PBUS_SW_SCRATCH_FRTS_SYSMEM_LO: u32 = 0x0000_14f4;
pub const NV_PBUS_SW_SCRATCH_FRTS_SYSMEM_HI: u32 = 0x0000_14f8;
pub const NV_PBUS_SW_SCRATCH_FRTS_SYSMEM_SIZE: u32 = 0x0000_14fc;

pub const FSP_CHANNEL_BYTES: usize = 1024;
const MCTP_SINGLE_PACKET: u32 = 0xc000_0001;
const NVDM_TYPE_COT: u8 = 0x14;
const NVDM_TYPE_FSP_RESPONSE: u8 = 0x15;
pub const NVDM_TYPE_FSP_QUERY_CAPS: u8 = 0x16;
pub const NVDM_TYPE_FSP_R620_INIT: u8 = 0x20;

const COT_BYTES: usize = 860;
pub const COT_PACKET_BYTES: usize = 8 + COT_BYTES;
const COT_VERSION: u32 = 2;
const HASH_BYTES: usize = 48;
const PUBLIC_KEY_BYTES: usize = 97;
const SIGNATURE_BYTES: usize = 96;

pub const FMC_ARGS_BYTES: usize = 88;
/// R620 (`621.01`) `GSP_FMC_BOOT_PARAMS` size (`0x100` bytes with `"FMC "` header).
pub const FMC_ARGS_R620_BYTES: usize = 256;
/// R620 `GSP_FMC_BOOT_PARAMS` magic (`"FMC "` little-endian, verified in `621.01` `0x14095855b`).
pub const FMC_ARGS_R620_MAGIC: u32 = 0x2043_4d46;
const DMA_TARGET_COHERENT_SYSTEM: u32 = 1;
pub const FRTS_BYTES: u32 = 0x10_0000;
const FB_END_RESERVE: u64 = 0x22_0000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FspError {
    Truncated,
    Unsupported,
    BadLayout,
}

pub const fn boots_through_fsp(arch: ArchFamily) -> bool {
    matches!(arch, ArchFamily::Blackwell2)
}

pub const fn frts_offset_from_fb_end(pmu_reserved: u64) -> u64 {
    let off = FB_END_RESERVE + pmu_reserved;
    if pmu_reserved == 0 {
        off
    } else {
        (off + 0x1f_ffff) & !0x1f_ffff
    }
}

/// Parsed ELF32 GSP-FMC container (`image`, `hash`, `publickey`, `signature`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fmc<'a> {
    pub image: &'a [u8],
    pub hash: &'a [u8],
    pub public_key: &'a [u8],
    pub signature: &'a [u8],
}

fn rd32(b: &[u8], off: usize) -> Result<u32, FspError> {
    let end = off.checked_add(4).ok_or(FspError::Truncated)?;
    let s = b.get(off..end).ok_or(FspError::Truncated)?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn name_is(strings: &[u8], off: usize, want: &[u8]) -> bool {
    let Some(end) = off.checked_add(want.len() + 1) else {
        return false;
    };
    let Some(got) = strings.get(off..end) else {
        return false;
    };
    got[want.len()] == 0 && want.iter().zip(got).all(|(a, b)| a == b)
}

/// Parses an ELF32 FMC image into `(image, hash, public_key, signature)`.
pub fn parse_fmc(elf: &[u8]) -> Result<Fmc<'_>, FspError> {
    if rd32(elf, 0)? != 0x464c_457f || (rd32(elf, 4)? & 0xffff) != 0x0101 {
        return Err(FspError::Unsupported);
    }
    let shoff = rd32(elf, 32)? as usize;
    let shentsize = (rd32(elf, 44)? >> 16) as usize;
    let shnum = (rd32(elf, 48)? & 0xffff) as usize;
    let shstrndx = (rd32(elf, 48)? >> 16) as usize;
    if shentsize < 40 || shstrndx >= shnum {
        return Err(FspError::BadLayout);
    }
    let header = |i: usize| -> Result<&[u8], FspError> {
        let start = shoff
            .checked_add(i * shentsize)
            .ok_or(FspError::Truncated)?;
        let end = start.checked_add(40).ok_or(FspError::Truncated)?;
        elf.get(start..end).ok_or(FspError::Truncated)
    };
    let body = |h: &[u8]| -> Result<&[u8], FspError> {
        let off = rd32(h, 16)? as usize;
        let len = rd32(h, 20)? as usize;
        let end = off.checked_add(len).ok_or(FspError::Truncated)?;
        elf.get(off..end).ok_or(FspError::Truncated)
    };
    let strings = body(header(shstrndx)?)?;
    let find = |want: &[u8]| -> Result<&[u8], FspError> {
        for i in 1..shnum {
            let h = header(i)?;
            if name_is(strings, rd32(h, 0)? as usize, want) {
                return body(h);
            }
        }
        Err(FspError::BadLayout)
    };
    let fmc = Fmc {
        image: find(b"image")?,
        hash: find(b"hash")?,
        public_key: find(b"publickey")?,
        signature: find(b"signature")?,
    };
    if fmc.image.is_empty()
        || fmc.hash.len() != HASH_BYTES
        || fmc.public_key.len() != PUBLIC_KEY_BYTES
        || fmc.signature.len() != SIGNATURE_BYTES
    {
        return Err(FspError::BadLayout);
    }
    Ok(fmc)
}

/// Writes a 12-byte single-packet FSP NVDM command with a 1-byte payload (`621.01` `0x140bb5bc0` / `0x140bb6130`).
pub fn write_nvdm_byte_packet(
    out: &mut [u8],
    nvdm_type: u8,
    payload: u8,
) -> Result<usize, FspError> {
    if out.len() < 12 {
        return Err(FspError::Truncated);
    }
    let pkt = &mut out[..12];
    pkt.fill(0);
    pkt[0..4].copy_from_slice(&MCTP_SINGLE_PACKET.to_le_bytes());
    pkt[4..8].copy_from_slice(&mctp_create_nvdm_header(nvdm_type).to_le_bytes());
    pkt[8] = payload;
    Ok(12)
}

/// Programs `NV_PBUS_SW_SCRATCH(61..63)` with the 1 MiB FRTS sysmem buffer (`621.01` `0x140bb6040`).
pub fn program_frts_sysmem_scratch(io: &mut impl MmioAccess, frts_sysmem_pa: u64, size_bytes: u32) {
    let size_pages_valid = ((size_bytes >> 12) & 0xffff) | (1 << 16);
    io.write32(NV_PBUS_SW_SCRATCH_FRTS_SYSMEM_LO, frts_sysmem_pa as u32);
    io.write32(
        NV_PBUS_SW_SCRATCH_FRTS_SYSMEM_HI,
        (frts_sysmem_pa >> 32) as u32,
    );
    io.write32(NV_PBUS_SW_SCRATCH_FRTS_SYSMEM_SIZE, size_pages_valid);
}

/// Writes the 868-byte single-packet `NVDM_TYPE_COT` Chain-of-Trust message for GB20x FSP.
pub fn write_cot_packet(
    out: &mut [u8],
    fmc: &Fmc<'_>,
    fmc_dma: u64,
    args_dma: u64,
    frts_from_fb_end: u64,
) -> Result<(), FspError> {
    write_cot_packet_with_frts_sysmem(out, fmc, fmc_dma, args_dma, frts_from_fb_end, 0)
}

/// Writes the 868-byte `NVDM_TYPE_COT` message with optional FRTS sysmem buffer (`621.01` `0x140bb452b`).
pub fn write_cot_packet_with_frts_sysmem(
    out: &mut [u8],
    fmc: &Fmc<'_>,
    fmc_dma: u64,
    args_dma: u64,
    frts_from_fb_end: u64,
    frts_sysmem_pa: u64,
) -> Result<(), FspError> {
    if out.len() < COT_PACKET_BYTES {
        return Err(FspError::Truncated);
    }
    let pkt = &mut out[..COT_PACKET_BYTES];
    pkt.fill(0);
    pkt[0..4].copy_from_slice(&MCTP_SINGLE_PACKET.to_le_bytes());
    pkt[4..8].copy_from_slice(&mctp_create_nvdm_header(NVDM_TYPE_COT).to_le_bytes());

    let p = &mut pkt[8..COT_PACKET_BYTES];
    p[0..4].copy_from_slice(&(COT_VERSION | ((COT_BYTES as u32) << 16)).to_le_bytes());
    p[4..12].copy_from_slice(&fmc_dma.to_le_bytes());
    // GB202 (`621.01` `0x140bb452b..0x140bb4619` `kfspCreateAndPopulateCotPayload_GB202`):
    // - `+0x0c` (`u64`): `frtsSysmemOffset`
    // - `+0x14` (`u32`): `frtsSysmemSize` (`0x10_0000` when `frtsSysmemOffset != 0`)
    // - `+0x18` (`u64`): `frtsVidmemOffset` (distance from FB end, 128 KiB aligned)
    // - `+0x20` (`u32`): `frtsVidmemSize` (`0x10_0000` = 1 MiB)
    if frts_sysmem_pa != 0 {
        p[12..20].copy_from_slice(&frts_sysmem_pa.to_le_bytes());
        p[20..24].copy_from_slice(&FRTS_BYTES.to_le_bytes());
    }
    if frts_from_fb_end != 0 {
        p[24..32].copy_from_slice(&frts_from_fb_end.to_le_bytes());
        p[32..36].copy_from_slice(&FRTS_BYTES.to_le_bytes());
    }
    p[36..36 + HASH_BYTES].copy_from_slice(fmc.hash);
    p[84..84 + PUBLIC_KEY_BYTES].copy_from_slice(fmc.public_key);
    p[468..468 + SIGNATURE_BYTES].copy_from_slice(fmc.signature);
    p[852..860].copy_from_slice(&args_dma.to_le_bytes());
    Ok(())
}

/// Writes the 88-byte R580 `GSP_FMC_BOOT_PARAMS` structure.
pub fn write_fmc_args(out: &mut [u8], wpr_meta_dma: u64, libos_dma: u64) -> Result<(), FspError> {
    if out.len() < FMC_ARGS_BYTES {
        return Err(FspError::Truncated);
    }
    let dst = &mut out[..FMC_ARGS_BYTES];
    dst.fill(0);
    dst[8..12].copy_from_slice(&DMA_TARGET_COHERENT_SYSTEM.to_le_bytes());
    dst[12..16].copy_from_slice(&256u32.to_le_bytes());
    dst[16..24].copy_from_slice(&wpr_meta_dma.to_le_bytes());
    dst[36..40].copy_from_slice(&1u32.to_le_bytes());
    dst[40..44].copy_from_slice(&DMA_TARGET_COHERENT_SYSTEM.to_le_bytes());
    dst[48..56].copy_from_slice(&libos_dma.to_le_bytes());
    Ok(())
}

/// Writes the 256-byte R620 (`621.01`) `GSP_FMC_BOOT_PARAMS` structure (`0x1409584c0`).
///
/// Layout (`[A]` from `621.01` `nvlddmkm.sys` `kgspPopulateGspFmcBootParams`):
/// - `+0x00`: `magic = 0x2043_4d46` (`"FMC "`)
/// - `+0x04`: `u16 size = 0x0100` (256 bytes)
/// - `+0x40`: `bootGspRmParams.target = 1` (`DMA_TARGET_COHERENT_SYSTEM`)
/// - `+0x44`: `bootGspRmParams.size = 0x100` (`sizeof(GspFwWprMeta)`)
/// - `+0x48`: `bootGspRmParams.addr = wpr_meta_dma`
/// - `+0x5c`: `u8 bIsGspRmBoot = 1`
/// - `+0x80`: `gspRmParams.target = 2` (live-verified against `621.01` on RTX 5090 `[H]`)
/// - `+0x88`: `gspRmParams.bootArgsOffset = libos_dma`
pub fn write_fmc_args_r620(
    out: &mut [u8],
    wpr_meta_dma: u64,
    libos_dma: u64,
) -> Result<(), FspError> {
    if out.len() < FMC_ARGS_R620_BYTES {
        return Err(FspError::Truncated);
    }
    let dst = &mut out[..FMC_ARGS_R620_BYTES];
    dst.fill(0);
    dst[0x00..0x04].copy_from_slice(&FMC_ARGS_R620_MAGIC.to_le_bytes());
    dst[0x04..0x06].copy_from_slice(&(FMC_ARGS_R620_BYTES as u16).to_le_bytes());
    dst[0x40..0x44].copy_from_slice(&DMA_TARGET_COHERENT_SYSTEM.to_le_bytes());
    dst[0x44..0x48].copy_from_slice(&256u32.to_le_bytes());
    dst[0x48..0x50].copy_from_slice(&wpr_meta_dma.to_le_bytes());
    dst[0x5c] = 1;
    dst[0x80..0x84].copy_from_slice(&2u32.to_le_bytes());
    dst[0x88..0x90].copy_from_slice(&libos_dma.to_le_bytes());
    Ok(())
}

pub fn program_sysmem_flush(io: &mut impl MmioAccess, dma: u64) {
    io.write32(FBHUB0_FLUSH_SYSMEM_HI, ((dma >> 32) as u32) & 0x000f_ffff);
    io.write32(FBHUB0_FLUSH_SYSMEM_LO, dma as u32);
}

/// Invalidates FRTS before clearing its address and verifies the PCIe writes reached the device.
pub fn clear_frts_sysmem_scratch(io: &mut impl MmioAccess) -> bool {
    // Invalidate the FRTS region before changing either half of its address.
    io.write32(NV_PBUS_SW_SCRATCH_FRTS_SYSMEM_SIZE, 0);
    io.write32(NV_PBUS_SW_SCRATCH_FRTS_SYSMEM_LO, 0);
    io.write32(NV_PBUS_SW_SCRATCH_FRTS_SYSMEM_HI, 0);
    [
        NV_PBUS_SW_SCRATCH_FRTS_SYSMEM_SIZE,
        NV_PBUS_SW_SCRATCH_FRTS_SYSMEM_LO,
        NV_PBUS_SW_SCRATCH_FRTS_SYSMEM_HI,
    ]
    .into_iter()
    .all(|offset| io.read32(offset) == 0)
}

/// Clears the published flush page and reads it back before the caller can free the page.
pub fn clear_sysmem_flush(io: &mut impl MmioAccess) -> bool {
    program_sysmem_flush(io, 0);
    io.read32(FBHUB0_FLUSH_SYSMEM_HI) == 0 && io.read32(FBHUB0_FLUSH_SYSMEM_LO) == 0
}

pub fn boot_complete(io: &impl MmioAccess) -> bool {
    io.read32(THERM_FSP_BOOT_COMPLETE) == FSP_BOOT_SUCCESS
}

pub fn can_send(io: &impl MmioAccess) -> bool {
    let head = io.read32(FSP_QUEUE_HEAD);
    head != u32::MAX
        && head == io.read32(FSP_QUEUE_TAIL)
        && io.read32(FSP_MSGQ_HEAD) == io.read32(FSP_MSGQ_TAIL)
}

pub fn send(io: &mut impl MmioAccess, packet: &[u8]) -> Result<(), NvStatus> {
    if packet.is_empty() || packet.len() > FSP_CHANNEL_BYTES || !packet.len().is_multiple_of(4) {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    io.write32(FSP_EMEMC, EMEMC_AINCW);
    for w in packet.as_chunks::<4>().0 {
        io.write32(FSP_EMEMD, u32::from_le_bytes(*w));
    }
    io.write32(FSP_QUEUE_TAIL, packet.len() as u32 - 4);
    io.write32(FSP_QUEUE_HEAD, 0);
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FspReply {
    pub task_id: u32,
    pub command: u32,
    pub error: u32,
}

pub fn take_reply(io: &mut impl MmioAccess) -> Result<Option<FspReply>, NvStatus> {
    let head = io.read32(FSP_MSGQ_HEAD);
    let tail = io.read32(FSP_MSGQ_TAIL);
    if head == tail {
        return Ok(None);
    }
    let bytes = tail.wrapping_sub(head).wrapping_add(4) as usize;
    let mut w = [0u32; 5];
    if (20..=FSP_CHANNEL_BYTES).contains(&bytes) {
        io.write32(FSP_EMEMC, EMEMC_AINCR);
        for v in &mut w {
            *v = io.read32(FSP_EMEMD);
        }
    }
    io.write32(FSP_MSGQ_TAIL, head);
    io.write32(FSP_MSGQ_HEAD, head);
    if w[1] != mctp_create_nvdm_header(NVDM_TYPE_FSP_RESPONSE) {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    Ok(Some(FspReply {
        task_id: w[2],
        command: w[3],
        error: w[4],
    }))
}

pub fn gsp_released(io: &impl MmioAccess) -> bool {
    let v = io.read32(NV_PGSP_FALCON_HWCFG2);
    v != 0 && (v & 0xffff_ff00) != 0xbadf_4100
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clears_dma_addresses_after_invalidating_frts() {
        #[derive(Default)]
        struct Writes {
            writes: [(u32, u32); 5],
            next: usize,
            unreadable: bool,
        }
        impl MmioAccess for Writes {
            fn read32(&self, offset: u32) -> u32 {
                assert!(self.writes[..self.next].contains(&(offset, 0)));
                if self.unreadable && offset == FBHUB0_FLUSH_SYSMEM_LO {
                    u32::MAX
                } else {
                    0
                }
            }

            fn write32(&mut self, offset: u32, value: u32) {
                self.writes[self.next] = (offset, value);
                self.next += 1;
            }
        }

        let mut io = Writes::default();
        assert!(clear_frts_sysmem_scratch(&mut io));
        assert!(clear_sysmem_flush(&mut io));
        assert_eq!(
            io.writes,
            [
                (NV_PBUS_SW_SCRATCH_FRTS_SYSMEM_SIZE, 0),
                (NV_PBUS_SW_SCRATCH_FRTS_SYSMEM_LO, 0),
                (NV_PBUS_SW_SCRATCH_FRTS_SYSMEM_HI, 0),
                (FBHUB0_FLUSH_SYSMEM_HI, 0),
                (FBHUB0_FLUSH_SYSMEM_LO, 0),
            ]
        );
        let mut inaccessible = Writes {
            unreadable: true,
            ..Writes::default()
        };
        assert!(!clear_sysmem_flush(&mut inaccessible));
        assert_eq!(
            &inaccessible.writes[..inaccessible.next],
            &[(FBHUB0_FLUSH_SYSMEM_HI, 0), (FBHUB0_FLUSH_SYSMEM_LO, 0)],
        );
    }

    #[test]
    fn builds_gb202_cot_packet_and_fmc_args() {
        assert!(boots_through_fsp(ArchFamily::Blackwell2));
        assert!(!boots_through_fsp(ArchFamily::Volta));
        assert_eq!(frts_offset_from_fb_end(0), 0x22_0000);
        assert_eq!(frts_offset_from_fb_end(0x40_0000), 0x80_0000);

        let fmc = Fmc {
            image: &[0x90; 16],
            hash: &[0x11; HASH_BYTES],
            public_key: &[0x22; PUBLIC_KEY_BYTES],
            signature: &[0x33; SIGNATURE_BYTES],
        };
        let mut pkt = [0u8; COT_PACKET_BYTES];
        write_cot_packet(&mut pkt, &fmc, 0x1_0000_0000, 0x2_0000_0000, 0x22_0000).unwrap();
        assert_eq!(
            u32::from_le_bytes(pkt[0..4].try_into().unwrap()),
            MCTP_SINGLE_PACKET
        );
        assert_eq!(
            u32::from_le_bytes(pkt[4..8].try_into().unwrap()),
            mctp_create_nvdm_header(NVDM_TYPE_COT)
        );
        assert_eq!(
            u64::from_le_bytes(pkt[8 + 852..8 + 860].try_into().unwrap()),
            0x2_0000_0000
        );

        let mut args = [0u8; FMC_ARGS_BYTES];
        write_fmc_args(&mut args, 0x3_0000_0000, 0x4_0000_0000).unwrap();
        assert_eq!(u32::from_le_bytes(args[12..16].try_into().unwrap()), 256);
        assert_eq!(
            u64::from_le_bytes(args[16..24].try_into().unwrap()),
            0x3_0000_0000
        );
        assert_eq!(
            u64::from_le_bytes(args[48..56].try_into().unwrap()),
            0x4_0000_0000
        );

        let mut args620 = [0u8; FMC_ARGS_R620_BYTES];
        write_fmc_args_r620(&mut args620, 0x3_0000_0000, 0x4_0000_0000).unwrap();
        assert_eq!(
            u32::from_le_bytes(args620[0x00..0x04].try_into().unwrap()),
            FMC_ARGS_R620_MAGIC
        );
        assert_eq!(
            u16::from_le_bytes(args620[0x04..0x06].try_into().unwrap()),
            256
        );
        assert_eq!(
            u64::from_le_bytes(args620[0x48..0x50].try_into().unwrap()),
            0x3_0000_0000
        );
        assert_eq!(args620[0x5c], 1);
        assert_eq!(
            u64::from_le_bytes(args620[0x88..0x90].try_into().unwrap()),
            0x4_0000_0000
        );
    }
}
