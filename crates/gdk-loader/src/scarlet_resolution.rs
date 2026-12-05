//! Build-specific title tuning. The FidelityFX scale follows ReVictory-RDNA3's
//! `victory-loader/src/resolution.rs`. The loaded image is changed in memory.

mod gi_rays;

const FUNCTION_RVA: u32 = 0x028e_f680;
const LOADS: [(usize, u32); 2] = [(0x28, 0x05fc_6ed8), (0x32, 0x0615_d95c)];
const LITERAL: usize = 0x64;
const LENGTH: usize = LITERAL + 4;
const LOWEST_SCALE: f32 = 1.0 / 3.0;
const MOVSS_FROM_RIP: [u8; 4] = [0xc5, 0xfa, 0x10, 0x05];

#[cfg(windows)]
const ENABLE: &str = "MACBOX_SCARLET_RENDER_SCALE";
#[cfg(any(windows, test))]
const RETAIL_BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

fn parse_scale(value: &str) -> Option<f32> {
    let scale = value.trim().parse().ok()?;
    (LOWEST_SCALE..=1.0).contains(&scale).then_some(scale)
}

fn changed_scale(stock: &[u8; LENGTH], scale: f32) -> Option<[u8; LENGTH]> {
    if !(LOWEST_SCALE..=1.0).contains(&scale) || stock[LITERAL..] != [0xcc; 4] {
        return None;
    }
    let mut updated = *stock;
    for (load, target) in LOADS {
        let next = FUNCTION_RVA + load as u32 + 8;
        let displacement = i32::from_le_bytes(stock[load + 4..load + 8].try_into().ok()?);
        if stock[load..load + 4] != MOVSS_FROM_RIP
            || next.checked_add_signed(displacement) != Some(target)
        {
            return None;
        }
        let local = LITERAL as i32 - (load as i32 + 8);
        updated[load + 4..load + 8].copy_from_slice(&local.to_le_bytes());
    }
    updated[LITERAL..].copy_from_slice(&scale.to_le_bytes());
    Some(updated)
}

/// Apply the requested tuning before running any code from a mapped title image.
/// The render and output sizes stay under the game's own control.
///
/// # Safety
/// The image at `base` occupies `image_size` readable mapped bytes at the
/// scale function and GI preset table, and the loader has not started its code.
#[cfg(windows)]
pub unsafe fn apply_requested(base: usize, image_size: usize, original_hash: &str) {
    // SAFETY: the same mapped image and initialization contract applies.
    unsafe { gi_rays::apply_requested(base, image_size, original_hash) };
    let Ok(spec) = std::env::var(ENABLE) else {
        return;
    };
    if spec.trim() == "0" || spec.trim().is_empty() {
        return;
    }
    let Some(scale) = parse_scale(&spec) else {
        tracing::warn!(%spec, "Invalid MACBOX_SCARLET_RENDER_SCALE, expected one third to 1.0");
        return;
    };
    let offset = FUNCTION_RVA as usize;
    if original_hash != RETAIL_BUILD || image_size < offset + LENGTH {
        tracing::warn!("Scene scale is unavailable on this title build");
        return;
    }
    // SAFETY: the build and image bounds match the caller's mapped image.
    let stock = unsafe { ((base + offset) as *const [u8; LENGTH]).read_unaligned() };
    let Some(updated) = changed_scale(&stock, scale) else {
        tracing::warn!("The title scene scale function no longer matches its expected layout");
        return;
    };
    if crate::patch::patch_code(base as u64, FUNCTION_RVA, &stock, &updated) {
        tracing::info!(scale, "Applied the title FidelityFX scene scale");
    } else {
        tracing::warn!("The loader could not apply the title scene scale");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_function() -> [u8; LENGTH] {
        let mut code = [0u8; LENGTH];
        for (load, target) in LOADS {
            code[load..load + 4].copy_from_slice(&MOVSS_FROM_RIP);
            let next = FUNCTION_RVA + load as u32 + 8;
            code[load + 4..load + 8].copy_from_slice(&(target as i32 - next as i32).to_le_bytes());
        }
        code[LITERAL..].fill(0xcc);
        code
    }

    #[test]
    fn both_loads_share_an_image_local_scale_without_changing_their_instructions() {
        let stock = synthetic_function();
        let updated = changed_scale(&stock, 0.5).unwrap();
        assert_eq!(&updated[LITERAL..], &0.5f32.to_le_bytes());
        for (load, _) in LOADS {
            assert_eq!(&updated[load..load + 4], &MOVSS_FROM_RIP);
            let displacement = i32::from_le_bytes(updated[load + 4..load + 8].try_into().unwrap());
            assert_eq!((load as i32 + 8 + displacement) as usize, LITERAL);
        }
        assert_eq!(&updated[..0x28], &stock[..0x28]);
        assert_eq!(&updated[0x3a..LITERAL], &stock[0x3a..LITERAL]);
    }

    #[test]
    fn accepting_a_scale_preserves_the_supported_range() {
        assert_eq!(parse_scale(" 0.5 "), Some(0.5));
        assert_eq!(parse_scale("NaN"), None);
        let cinematic = parse_scale("0.33333334").unwrap();
        assert_eq!((1920.0 * cinematic) as u32, 640);
        assert_eq!((1080.0 * cinematic) as u32, 360);
        assert_eq!(parse_scale("0.33"), None);
        assert_eq!(parse_scale("1.1"), None);
    }

    #[test]
    fn refuses_changed_operands_or_padding() {
        for changed in [0x28, 0x2c, 0x36, LITERAL] {
            let mut stock = synthetic_function();
            stock[changed] ^= 1;
            assert!(changed_scale(&stock, 0.5).is_none());
        }
    }
}
