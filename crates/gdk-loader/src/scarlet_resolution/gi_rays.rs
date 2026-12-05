//! Build-specific ScreenProbe GI ray multiplier. The preset field location
//! follows ReVictory-RDNA3's rt_preset.rs. Only the four multipliers are changed.

use super::RETAIL_BUILD;

const PRESET_STRIDE: usize = 256;
const PRESET_COUNT: usize = 4;
const FIRST_MULTIPLIER_RVA: u32 = 0x06b4_d768;
const FIELD_SIZE: usize = size_of::<f32>();
const SPAN: usize = (PRESET_COUNT - 1) * PRESET_STRIDE + FIELD_SIZE;

#[cfg(windows)]
const ENABLE: &str = "MACBOX_SCARLET_GI_RAYS";

fn parse_multiplier(value: &str) -> Option<f32> {
    let multiplier = value.trim().parse().ok()?;
    (0.25..=1.0).contains(&multiplier).then_some(multiplier)
}

fn checked_rva(image_size: usize, original_hash: &str) -> Option<u32> {
    let end = FIRST_MULTIPLIER_RVA as usize + SPAN;
    (original_hash == RETAIL_BUILD && image_size >= end).then_some(FIRST_MULTIPLIER_RVA)
}

fn changed_rays(stock: &[u8; SPAN], multiplier: f32) -> Option<[u8; SPAN]> {
    if !(0.25..=1.0).contains(&multiplier) {
        return None;
    }
    let expected = 1.0f32.to_le_bytes();
    let replacement = multiplier.to_le_bytes();
    let mut updated = *stock;
    for (original, revised) in stock
        .chunks(PRESET_STRIDE)
        .zip(updated.chunks_mut(PRESET_STRIDE))
    {
        if original[..FIELD_SIZE] != expected {
            return None;
        }
        revised[..FIELD_SIZE].copy_from_slice(&replacement);
    }
    Some(updated)
}

/// The caller has mapped the image and has not begun title initialization.
#[cfg(windows)]
pub(super) unsafe fn apply_requested(base: usize, image_size: usize, original_hash: &str) {
    let Ok(spec) = std::env::var(ENABLE) else {
        return;
    };
    if spec.trim().is_empty() || spec.trim() == "0" {
        return;
    }
    let Some(multiplier) = parse_multiplier(&spec) else {
        tracing::warn!(%spec, "Invalid MACBOX_SCARLET_GI_RAYS, expected 0.25 to 1.0");
        return;
    };
    if multiplier == 1.0 {
        return;
    }
    let Some(rva) = checked_rva(image_size, original_hash) else {
        tracing::warn!("GI ray scaling is unavailable on this title build");
        return;
    };
    let Some(at) = base.checked_add(rva as usize) else {
        return;
    };
    // SAFETY: the caller guarantees a readable mapped image before title
    // initialization, and the checked build and span identify these fields.
    let stock = unsafe { (at as *const [u8; SPAN]).read_unaligned() };
    let Some(updated) = changed_rays(&stock, multiplier) else {
        tracing::warn!("The title GI multipliers no longer match their expected values");
        return;
    };
    // Submit one checked write within one page. The intermediate bytes come
    // from the mapped image and are preserved byte for byte.
    if crate::patch::patch_code(base as u64, rva, &stock, &updated) {
        tracing::info!(
            multiplier,
            "Applied the ScreenProbe GI ray-count multiplier"
        );
    } else {
        tracing::warn!("The loader could not apply the title GI ray multiplier");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stock_fields() -> [u8; SPAN] {
        let mut mapped = [0u8; SPAN];
        for (at, byte) in mapped.iter_mut().enumerate() {
            *byte = at.wrapping_mul(19) as u8;
        }
        for preset in mapped.chunks_mut(PRESET_STRIDE) {
            preset[..FIELD_SIZE].copy_from_slice(&1.0f32.to_le_bytes());
        }
        mapped
    }

    #[test]
    fn replaces_only_the_four_multipliers() {
        let stock = stock_fields();
        let updated = changed_rays(&stock, 0.375).unwrap();
        for (before, after) in stock
            .chunks(PRESET_STRIDE)
            .zip(updated.chunks(PRESET_STRIDE))
        {
            assert_eq!(after[..FIELD_SIZE], 0.375f32.to_le_bytes());
            assert_eq!(after[FIELD_SIZE..], before[FIELD_SIZE..]);
        }
        assert_eq!(changed_rays(&stock, 1.0), Some(stock));
    }

    #[test]
    fn a_changed_multiplier_in_any_preset_refuses_the_whole_span() {
        for i in 0..PRESET_COUNT {
            let mut stock = stock_fields();
            stock[i * PRESET_STRIDE] ^= 1;
            assert!(changed_rays(&stock, 0.25).is_none());
        }
    }

    #[test]
    fn exact_retail_build_and_complete_span_are_required() {
        let end = FIRST_MULTIPLIER_RVA as usize + SPAN;
        assert_eq!(checked_rva(end, RETAIL_BUILD), Some(FIRST_MULTIPLIER_RVA));
        assert_eq!(checked_rva(end - 1, RETAIL_BUILD), None);
        assert_eq!(checked_rva(end, "another build"), None);
        assert_eq!(FIRST_MULTIPLIER_RVA as usize / 4096, (end - 1) / 4096);
    }

    #[test]
    fn the_multiplier_must_be_finite_and_within_the_documented_range() {
        assert_eq!(parse_multiplier(" 0.25 "), Some(0.25));
        assert_eq!(parse_multiplier("1"), Some(1.0));
        for bad in ["", "0", "0.24", "1.01", "NaN", "inf", "-inf", "other"] {
            assert!(parse_multiplier(bad).is_none(), "{bad}");
        }
        let stock = stock_fields();
        assert!(changed_rays(&stock, f32::NAN).is_none());
        assert!(changed_rays(&stock, 0.24).is_none());
    }
}
