//! Physical extent validation for direct Flex primitives.

use burn::backend::flex::FlexTensor;

pub(super) fn check_layout(tensor: &FlexTensor) -> Option<()> {
    let layout = tensor.layout();
    let dims = layout.shape().as_slice();
    let strides = layout.strides();
    let bytes = tensor.bytes();
    let element_size = tensor.dtype().size();
    if dims.len() != strides.len()
        || !bytes.len().is_multiple_of(element_size)
        || bytes.as_ptr().align_offset(element_size) != 0
    {
        return None;
    }
    let start = isize::try_from(layout.start_offset()).ok()?;
    let (mut low, mut high) = (start, start);
    for (&extent, &stride) in dims.iter().zip(strides) {
        let last_index = isize::try_from(extent.checked_sub(1)?).ok()?;
        let displacement = last_index.checked_mul(stride)?;
        low = low.checked_add(displacement.min(0))?;
        high = high.checked_add(displacement.max(0))?;
    }
    (low >= 0 && (high as usize) < bytes.len() / element_size).then_some(())
}
