//! Deterministic diagnostic inputs and an independent learned assignment fixture.

use burn::tensor::{
    Bool, Device, Tensor, TensorData,
    activation::{softmax, softplus},
};

pub fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor.into_data().try_to_vec::<f32>().unwrap()
}

pub fn sample(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| ((i * (seed + 7) + seed * 3) % 47) as f32 / 16.0 - 1.4375)
        .collect()
}

pub fn fixed_planes(device: &Device, width: usize) -> Tensor<3> {
    Tensor::from_data(TensorData::new(sample(9 * width, 9), [3, 3, width]), device)
}

pub fn learned_assignment(
    qk: Tensor<4>,
    planes: &Tensor<3>,
    theta: &Tensor<1>,
    mask: &Tensor<2, Bool>,
) -> Tensor<4> {
    let [b, h, t, d] = qk.dims();
    let qk = qk.mask_fill(mask.clone().bool_not().reshape([b, 1, t, 1]), 0.0);
    let max = qk.clone().detach().abs().max_dim(3);
    let zero = max.clone().equal_elem(0.0);
    let bounded = qk / max.mask_fill(zero.clone(), 1.0);
    let length = bounded
        .clone()
        .square()
        .sum_dim(3)
        .mask_fill(zero.clone(), 1.0)
        .sqrt();
    let unit = (bounded / length)
        .mask_fill(zero, 0.0)
        .reshape([b * h * t, d]);
    let projected = unit.matmul(planes.clone().reshape([9, d]).transpose());
    let corners: [[f32; 3]; 8] =
        std::array::from_fn(|i| [4, 2, 1].map(|bit| if i & bit == 0 { -1.0 } else { 1.0 }));
    let corners = Tensor::<2>::from_data(corners, &theta.device()).transpose();
    let scores = (projected.reshape([b * h * t * 3, 3]).tanh()
        * softplus(theta.clone(), 1.0).reshape([1, 1]))
    .matmul(corners);
    softmax(scores, 1).reshape([b, h, t, 24])
}

pub fn mask_for(tokens: usize, device: &Device) -> Tensor<2, Bool> {
    let flags = (0..2 * tokens)
        .map(|i| i < tokens && i > 1 && !i.is_multiple_of(5) && i < tokens - 1)
        .collect::<Vec<_>>();
    Tensor::from_data(TensorData::new(flags, [2, tokens]), device)
}

pub fn projected_qkv(shape: [usize; 4], device: &Device) -> [Tensor<4>; 3] {
    let [b, h, t, d] = shape;
    [2, 5, 7].map(|seed| {
        Tensor::<4>::from_data(
            TensorData::new(sample((b + 1) * h * t * d, seed), [b + 1, h, t, d]),
            device,
        )
        .narrow(0, 1, b)
    })
}
