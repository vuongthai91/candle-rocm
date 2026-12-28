//! LoRA (Low-Rank Adaptation) wrappers for [`Linear`] layers.
//!
//! A [`LoraLinear`] computes
//!
//! ```text
//! y = base(x) + scale · (x @ Aᵀ) @ Bᵀ
//! ```
//!
//! where `A` is `[rank, in_dim]` and `B` is `[out_dim, rank]`. The base
//! weight/bias are meant to stay frozen: hand **only**
//! [`LoraLinear::adapter_vars`] to the optimizer — anything else that ends up
//! in the optimizer will be updated by it.
//!
//! Standard LoRA init: `A` uses [`init::DEFAULT_KAIMING_NORMAL`], `B` is
//! zeros, so a freshly wrapped layer is a bit-exact no-op relative to the
//! base until training moves `B`.
//!
//! ```no_run
//! use candle_nn::{linear, LoraLinear, Optimizer, SGD, VarBuilder, VarMap};
//! # fn demo(vb: VarBuilder) -> candle::Result<()> {
//! let varmap = VarMap::new();
//! let vb = VarBuilder::from_varmap(&varmap, candle::DType::F32, &candle::Device::Cpu);
//! let base1 = linear(784, 100, vb.pp("lin1"))?;
//! let lin1 = LoraLinear::wrap(base1, vb.pp("lin1"), 8, 2.0)?;
//! let base2 = linear(100, 10, vb.pp("lin2"))?;
//! let lin2 = LoraLinear::wrap(base2, vb.pp("lin2"), 8, 2.0)?;
//! let mut opt = SGD::new(
//!     [lin1.adapter_vars()?, lin2.adapter_vars()?].concat(),
//!     0.05,
//! )?;
//! // forward: lin1.forward(&x)?.relu() … then feed to lin2, loss.backward_step(…)
//! # let _ = (varmap, opt);
//! # Ok(()) }
//! ```

use crate::{init, Linear, Module, VarBuilder};
use candle::{Result, Tensor, Var};

#[derive(Clone, Debug)]
pub struct LoraLinear {
    inner: Linear,
    a: Tensor,
    b: Tensor,
    scale: f64,
}

impl LoraLinear {
    /// Wrap existing base `weight`/`bias` tensors with adapter tensors
    /// `a: [rank, in_dim]` and `b: [out_dim, rank]`.
    pub fn new(base: Linear, a: Tensor, b: Tensor, scale: f64) -> Self {
        Self {
            inner: base,
            a,
            b,
            scale,
        }
    }

    /// Wrap a base [`Linear`], creating the adapter variables under `vb`'s
    /// path as `lora_a` (`[rank, in_dim]`, kaiming) and `lora_b`
    /// (`[out_dim, rank]`, zeros).
    pub fn wrap(base: Linear, vb: VarBuilder, rank: usize, scale: f64) -> Result<Self> {
        let dims = base.weight().dims();
        let [out_dim, in_dim] = dims else {
            candle::bail!(
                "LoraLinear::wrap expects a 2D base weight, got {:?}",
                base.weight().dims()
            );
        };
        let a = vb.get_with_hints((rank, *in_dim), "lora_a", init::DEFAULT_KAIMING_NORMAL)?;
        let b = vb.get_with_hints((*out_dim, rank), "lora_b", init::ZERO)?;
        Ok(Self::new(base, a, b, scale))
    }

    pub fn inner(&self) -> &Linear {
        &self.inner
    }

    pub fn a(&self) -> &Tensor {
        &self.a
    }

    pub fn b(&self) -> &Tensor {
        &self.b
    }

    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// The trainable variables of this layer — exactly `A` and `B`.
    ///
    /// Pass these (concatenated across layers) to the optimizer. The base
    /// weight/bias are deliberately excluded: that is what freezes them.
    pub fn adapter_vars(&self) -> Result<Vec<Var>> {
        Ok(vec![Var::from_tensor(&self.a)?, Var::from_tensor(&self.b)?])
    }
}

impl Module for LoraLinear {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let base = self.inner.forward(xs)?;
        let xa = xs.matmul(&self.a.t()?)?;
        let delta = xa.matmul(&self.b.t()?)?.affine(self.scale, 0.0)?;
        base.add(&delta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{linear, VarMap};
    use candle::{DType, Device};

    #[test]
    fn zero_b_is_bit_exact_noop() -> Result<()> {
        let dev = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
        let base = linear(4, 3, vb.pp("lin"))?;
        let lora = LoraLinear::wrap(base, vb.pp("lin"), 2, 2.0)?;

        let x_data: Vec<f32> = (0..8).map(|i| (i as f32) * 0.3 - 0.5).collect();
        let x = Tensor::from_slice(&x_data, (2, 4), &dev)?;

        let out_lora = lora.forward(&x)?;
        let out_base = lora.inner().forward(&x)?;
        let diff = out_lora
            .sub(&out_base)?
            .abs()?
            .sum_all()?
            .to_scalar::<f32>()?;
        assert_eq!(diff, 0.0, "B=0 LoRA must be a bit-exact no-op, got {diff}");
        Ok(())
    }

    #[test]
    fn grads_at_zero_b_match_lora_dynamics() -> Result<()> {
        let dev = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
        let base = linear(4, 3, vb.pp("lin"))?;
        let lora = LoraLinear::wrap(base, vb.pp("lin"), 2, 2.0)?;

        let x_data: Vec<f32> = (0..8).map(|i| (i as f32) * 0.3 - 0.5).collect();
        let x = Tensor::from_slice(&x_data, (2, 4), &dev)?;
        let loss = lora.forward(&x)?.sum_all()?;
        let grads = loss.backward()?;

        // At B = 0: dL/dA flows through B, so it is exactly zero, while
        // dL/dB is nonzero — the standard LoRA init dynamics.
        let ga = grads
            .get(lora.a())
            .unwrap()
            .abs()?
            .sum_all()?
            .to_scalar::<f32>()?;
        let gb = grads
            .get(lora.b())
            .unwrap()
            .abs()?
            .sum_all()?
            .to_scalar::<f32>()?;
        assert_eq!(ga, 0.0, "grad_a must be zero at B=0, got {ga}");
        assert!(gb > 0.0, "grad_b must be nonzero at B=0, got {gb}");
        Ok(())
    }

    #[test]
    fn forward_matches_manual_formula() -> Result<()> {
        let dev = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
        let base = linear(4, 3, vb.pp("lin"))?;
        let lora = LoraLinear::wrap(base, vb.pp("lin"), 2, 2.0)?;

        let x_data: Vec<f32> = (0..8).map(|i| (i as f32) * 0.3 - 0.5).collect();
        let x = Tensor::from_slice(&x_data, (2, 4), &dev)?;
        let out_base = lora.inner().forward(&x)?;

        // Set B to a deterministic nonzero pattern (Var::set mutates the
        // shared storage in place, exactly like an optimizer step would).
        let b_data: Vec<f32> = (0..6).map(|i| (i as f32) * 0.11 - 0.2).collect();
        Var::from_tensor(lora.b())?.set(&Tensor::from_slice(&b_data, (3, 2), &dev)?)?;

        let out = lora.forward(&x)?;
        let xa = x.matmul(&lora.a().t()?)?;
        let delta = xa.matmul(&lora.b().t()?)?.affine(2.0, 0.0)?;
        let expected = out_base.add(&delta)?;
        let diff = out.sub(&expected)?.abs()?.sum_all()?.to_scalar::<f32>()?;
        assert!(diff < 1e-6, "forward mismatch vs manual formula: {diff}");
        Ok(())
    }

    #[test]
    fn adapter_vars_are_variables_with_right_shapes() -> Result<()> {
        let dev = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
        let base = linear(4, 3, vb.pp("lin"))?;
        let lora = LoraLinear::wrap(base, vb.pp("lin"), 2, 2.0)?;
        let vars = lora.adapter_vars()?;
        assert_eq!(vars.len(), 2);
        assert!(vars[0].is_variable(), "A must be a variable");
        assert!(vars[1].is_variable(), "B must be a variable");
        assert_eq!(vars[0].dims(), [2, 4], "A shape [rank, in_dim]");
        assert_eq!(vars[1].dims(), [3, 2], "B shape [out_dim, rank]");
        Ok(())
    }
}
