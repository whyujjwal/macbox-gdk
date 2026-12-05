//! Reads the color export masks of a translated pixel shader for Metal diagnostics.

use gdk_shader::dxbc::{Container, FourCC};

/// RGBA channels written at each `SV_Target` index, before any blend mapping.
/// Returns `None` when the signature is missing or malformed.
pub(crate) fn pixel_color_exports(dxil: &[u8]) -> Option<[u8; 8]> {
    let container = Container::parse(dxil).ok()?;
    signature_color_exports(container.part(FourCC::OSG1)?.data)
}

fn signature_color_exports(signature: &[u8]) -> Option<[u8; 8]> {
    let count = word(signature, 0)? as usize;
    let base = word(signature, 4)? as usize;
    if base < 8 {
        return None;
    }
    let end = base.checked_add(count.checked_mul(32)?)?;
    let mut exports = [None; 8];
    for row in signature.get(base..end)?.as_chunks::<32>().0 {
        let name = word(row, 4)? as usize;
        if word(row, 0)? != 0 || name < end || !signature.get(name..)?.contains(&0) {
            return None;
        }
        match word(row, 12)? {
            64 => {}             // D3D_NAME_TARGET
            65..=69 => continue, // Depth, coverage, or stencil reference.
            _ => return None,
        }
        let target = word(row, 8)?;
        let channels = exports.get_mut(target as usize)?;
        if word(row, 20)? != target || channels.is_some() {
            return None;
        }
        *channels = Some(row[24] & !row[25] & 0xf); // Declared and not NeverWrites.
    }
    Some(exports.map(|channels| channels.unwrap_or(0)))
}

fn word(bytes: &[u8], offset: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        bytes.get(offset..offset + 4)?.try_into().ok()?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signature(outputs: &[(u32, u32, u32, u8, u8)]) -> Vec<u8> {
        let names_at = 8 + outputs.len() * 32;
        let mut bytes = vec![0; names_at];
        bytes[..4].copy_from_slice(&(outputs.len() as u32).to_le_bytes());
        bytes[4..8].copy_from_slice(&8u32.to_le_bytes());
        let (rows, _) = bytes[8..].as_chunks_mut::<32>();
        for (row, &(kind, target, register, declared, never_written)) in rows.iter_mut().zip(outputs) {
            row[4..8].copy_from_slice(&(names_at as u32).to_le_bytes());
            row[8..12].copy_from_slice(&target.to_le_bytes());
            row[12..16].copy_from_slice(&kind.to_le_bytes());
            row[20..24].copy_from_slice(&register.to_le_bytes());
            row[24] = declared;
            row[25] = never_written;
        }
        bytes.extend_from_slice(b"SV_Target\0");
        bytes
    }

    fn container(signature: Option<&[u8]>) -> Vec<u8> {
        let mut bytes = vec![0; 32];
        bytes[..4].copy_from_slice(b"DXBC");
        if let Some(signature) = signature {
            bytes[28] = 1;
            bytes.extend_from_slice(&36u32.to_le_bytes());
            bytes.extend_from_slice(b"OSG1");
            bytes.extend_from_slice(&(signature.len() as u32).to_le_bytes());
            bytes.extend_from_slice(signature);
        }
        let size = bytes.len() as u32;
        bytes[24..28].copy_from_slice(&size.to_le_bytes());
        bytes
    }

    #[test]
    fn reports_written_channels_by_semantic() {
        let signature = signature(&[
            (64, 1, 1, 0b1111, 0b0111),
            (65, 0, u32::MAX, 1, 0),
            (64, 0, 0, 0b1111, 0b1010),
            (64, 7, 7, 0b0011, 0b0001),
        ]);
        assert_eq!(
            pixel_color_exports(&container(Some(&signature))),
            Some([5, 8, 0, 0, 0, 0, 0, 2])
        );
    }

    #[test]
    fn distinguishes_no_writes_from_unknown() {
        for signature in [signature(&[(64, 0, 0, 0xf, 0xf)]), signature(&[])] {
            assert_eq!(
                pixel_color_exports(&container(Some(&signature))),
                Some([0; 8])
            );
        }
        assert_eq!(pixel_color_exports(&container(None)), None);
    }

    #[test]
    fn rejects_malformed_signatures() {
        let truncated = signature(&[(64, 0, 0, 0xf, 0xe)]);
        assert_eq!(pixel_color_exports(&container(Some(&truncated[..8]))), None);
        let inconsistent = signature(&[(64, 1, 0, 0xf, 0xe)]);
        assert_eq!(pixel_color_exports(&container(Some(&inconsistent))), None);
    }
}
