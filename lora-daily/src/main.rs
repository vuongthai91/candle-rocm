//! lora-daily — the "model gets a little smarter every day" loop.
//!
//! A daily retrain → eval-gate → promote cycle for LoRA adapters on top of a
//! frozen base model, running on the candle ROCm backend (RX 6900 XT /
//! gfx1030). The reference workload is a small synthetic classifier
//! (32-dim gaussian-blob classes, MLP 32→64→4 with LoRA-wrapped layers) —
//! the loop mechanics (store, gate, atomic promote, rollback) are
//! workload-agnostic; swapping in an LLM trainer means replacing
//! `build_model`/`train` with the real workload while keeping the gating.
//!
//! Lifecycle:
//!   init            create the store, generate the initial dataset + a FIXED held-out eval set
//!   add             append new samples (simulates a day of incoming data / corrections;
//!                   --label-flip injects bad data to demonstrate the gate rejecting it)
//!   train           train a candidate adapter on `samples.jsonl`, eval on the held-out
//!                   set, promote (atomically) only if the score strictly improves
//!   status          show the current generation, score, and history
//!   infer           load the current generation and predict JSON lines from stdin
//!   run             alias of `train` (the cron entry point)
//!
//! State layout ($LORA_DAILY_DIR, default ~/.lora-daily):
//!   samples.jsonl / heldout.jsonl     data (one JSON object per line)
//!   gens/gen-<UTC ts>/                model.safetensors + meta.json per generation
//!   current.json                      {"gen", "score", "ts"} — atomic swap on promote
//!   history.jsonl                     one line per train attempt (promoted or not)

use std::fs;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use candle::{DType, Device, Tensor};
use candle_nn::{linear, loss, ops, LoraLinear, Module, Optimizer, VarBuilder, VarMap, SGD};
use clap::{Parser, Subcommand};
use rand::rng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, Normal};

const DIM: usize = 32;
const CLASSES: usize = 4;
const HIDDEN: usize = 64;
/// Shared class definitions for init/add/held-out; only noise and sampling
/// seeds vary, so every data batch has the SAME label semantics.
const CENTER_SEED: u64 = 42;

#[derive(Parser)]
#[command(about = "Daily LoRA retrain + eval-gate loop")]
struct Args {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Create the store and generate the initial dataset + held-out eval set.
    Init {
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 2000)]
        n: usize,
        #[arg(long, default_value_t = 400)]
        heldout: usize,
    },
    /// Append new samples (a day of incoming data / corrections).
    Add {
        #[arg(long, default_value_t = 200)]
        n: usize,
        /// Fraction of labels to flip — injects bad data to demo the gate.
        #[arg(long, default_value_t = 0.0)]
        label_flip: f64,
        #[arg(long)]
        seed: Option<u64>,
    },
    /// Train a candidate adapter, eval on held-out, promote only if better.
    Train {
        #[arg(long, default_value_t = 30)]
        epochs: usize,
        #[arg(long, default_value_t = 0.05)]
        lr: f64,
        #[arg(long, default_value = "rocm")]
        device: String,
        #[arg(long, default_value_t = 4)]
        rank: usize,
        #[arg(long, default_value_t = 2.0)]
        scale: f64,
    },
    /// Show the current generation, score, and recent history.
    Status,
    /// Load the current generation and predict {"x":[...]} lines from stdin.
    Infer {
        #[arg(long, default_value = "rocm")]
        device: String,
    },
    /// Alias of `train` (cron entry point).
    Run {
        #[command(flatten)]
        t: TrainOpts,
    },
}

#[derive(clap::Args, Clone)]
struct TrainOpts {
    #[arg(long, default_value_t = 30)]
    epochs: usize,
    #[arg(long, default_value_t = 0.05)]
    lr: f64,
    #[arg(long, default_value = "rocm")]
    device: String,
    #[arg(long, default_value_t = 4)]
    rank: usize,
    #[arg(long, default_value_t = 2.0)]
    scale: f64,
}

#[derive(serde::Serialize, serde::Deserialize, Clone)]
struct Sample {
    x: Vec<f32>,
    y: u32,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Current {
    gen: String,
    score: f64,
    ts: String,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Meta {
    gen: String,
    ts: String,
    score: f64,
    n_samples: usize,
    n_heldout: usize,
    epochs: usize,
    lr: f64,
    rank: usize,
    scale: f64,
    device: String,
}

fn store_dir() -> PathBuf {
    std::env::var("LORA_DAILY_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
            Path::new(&home).join(".lora-daily")
        })
}

fn utc_now() -> String {
    // Good enough for ordering/labels; no extra dependency.
    let d = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    format!("{d}")
}

// ── synthetic reference workload ────────────────────────────────────────────

fn class_centers(seed: u64) -> Vec<Vec<f32>> {
    (0..CLASSES)
        .map(|k| {
            (0..DIM)
                .map(|j| (((seed as f32) * 0.7 + (k as f32) * 1.3 + (j as f32) * 0.37).sin()) * 2.0)
                .collect()
        })
        .collect()
}

fn gen_samples(seed: u64, n: usize, label_flip: f64) -> Vec<Sample> {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let centers = class_centers(CENTER_SEED);
    let noise = Normal::new(0.0f32, 0.8).unwrap();
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let k = rng.random_range(0..CLASSES);
        let x: Vec<f32> = centers[k]
            .iter()
            .map(|c| c + noise.sample(&mut rng))
            .collect();
        let mut y = k as u32;
        if rng.random_bool(label_flip.min(1.0)) {
            y = (y + 1 + rng.random_range(0..(CLASSES as u32 - 1))) % CLASSES as u32;
        }
        out.push(Sample { x, y });
    }
    out
}

fn read_jsonl(path: &Path) -> Result<Vec<Sample>> {
    let f = fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut out = Vec::new();
    for (i, line) in std::io::BufReader::new(f).lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        out.push(
            serde_json::from_str(&line)
                .with_context(|| format!("{} line {}", path.display(), i + 1))?,
        );
    }
    Ok(out)
}

fn append_jsonl(path: &Path, samples: &[Sample]) -> Result<()> {
    let mut f = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .with_context(|| format!("opening {}", path.display()))?;
    for s in samples {
        serde_json::to_writer(&mut f, s)?;
        f.write_all(b"\n")?;
    }
    Ok(())
}

fn write_json_atomic(path: &Path, value: &impl serde::Serialize) -> Result<()> {
    let tmp = path.with_extension("tmp");
    let f = fs::File::create(&tmp)?;
    serde_json::to_writer_pretty(&f, value)?;
    f.sync_all()?;
    drop(f);
    fs::rename(&tmp, path)?;
    Ok(())
}

// ── model ───────────────────────────────────────────────────────────────────

struct Model {
    lora1: LoraLinear,
    lora2: LoraLinear,
    varmap: VarMap,
}

impl Model {
    fn new(dev: &Device, rank: usize, scale: f64) -> candle::Result<Self> {
        let varmap = VarMap::new();
        let vs = VarBuilder::from_varmap(&varmap, DType::F32, dev);
        let base1 = linear(DIM, HIDDEN, vs.pp("lin1"))?;
        let lora1 = LoraLinear::wrap(base1, vs.pp("lin1"), rank, scale)?;
        let base2 = linear(HIDDEN, CLASSES, vs.pp("lin2"))?;
        let lora2 = LoraLinear::wrap(base2, vs.pp("lin2"), rank, scale)?;
        Ok(Self {
            lora1,
            lora2,
            varmap,
        })
    }

    /// Rebuild the structure and fill weights from a saved generation.
    fn load(gen_dir: &Path, dev: &Device, rank: usize, scale: f64) -> candle::Result<Self> {
        let mut m = Self::new(dev, rank, scale)?;
        m.varmap.load(&gen_dir.join("model.safetensors"))?;
        Ok(m)
    }

    fn forward(&self, x: &Tensor) -> candle::Result<Tensor> {
        let h = self.lora1.forward(x)?.relu()?;
        self.lora2.forward(&h)
    }

    fn train(
        &mut self,
        samples: &[Sample],
        epochs: usize,
        lr: f64,
        dev: &Device,
    ) -> candle::Result<()> {
        let xs: Vec<f32> = samples.iter().flat_map(|s| s.x.iter().copied()).collect();
        let ys: Vec<u32> = samples.iter().map(|s| s.y).collect();
        let n = samples.len();
        let x = Tensor::from_slice(&xs, (n, DIM), dev)?;
        let y = Tensor::from_slice(&ys, (n,), dev)?.to_dtype(DType::U32)?;
        let mut adapters = self.lora1.adapter_vars()?;
        adapters.extend(self.lora2.adapter_vars()?);
        let mut opt = SGD::new(adapters, lr)?;
        for _ in 0..epochs {
            let logits = self.forward(&x)?;
            let log_sm = ops::log_softmax(&logits, candle::D::Minus1)?;
            let loss = loss::nll(&log_sm, &y)?;
            opt.backward_step(&loss)?;
        }
        Ok(())
    }

    fn evaluate(&self, samples: &[Sample], dev: &Device) -> candle::Result<f64> {
        let xs: Vec<f32> = samples.iter().flat_map(|s| s.x.iter().copied()).collect();
        let ys: Vec<u32> = samples.iter().map(|s| s.y).collect();
        let x = Tensor::from_slice(&xs, (samples.len(), DIM), dev)?;
        let y = Tensor::from_slice(&ys, (samples.len(),), dev)?;
        let logits = self.forward(&x)?;
        let ok = logits
            .argmax(candle::D::Minus1)?
            .eq(&y)?
            .to_dtype(DType::F32)?
            .sum_all()?
            .to_scalar::<f32>()?;
        Ok(ok as f64 / samples.len() as f64)
    }

    fn predict_probs(&self, x_row: &[f32], dev: &Device) -> candle::Result<Vec<f32>> {
        let x = Tensor::from_slice(x_row, (1, DIM), dev)?;
        let logits = self.forward(&x)?;
        let log_probs = ops::log_softmax(&logits, candle::D::Minus1)?;
        Ok(log_probs.squeeze(0)?.to_vec1::<f32>()?)
    }
}

fn pick_device(name: &str) -> Result<Device> {
    Ok(match name {
        "cpu" => Device::Cpu,
        "rocm" => Device::new_rocm(0)?,
        other => bail!("unknown device '{other}' (use rocm or cpu)"),
    })
}

// ── commands ────────────────────────────────────────────────────────────────

fn cmd_init(seed: u64, n: usize, heldout: usize) -> Result<()> {
    let dir = store_dir();
    fs::create_dir_all(dir.join("gens"))?;
    let samples_path = dir.join("samples.jsonl");
    let heldout_path = dir.join("heldout.jsonl");
    if samples_path.exists() {
        println!("store already initialized at {}", dir.display());
        return Ok(());
    }
    let samples = gen_samples(seed, n, 0.0);
    append_jsonl(&samples_path, &samples)?;
    let held = gen_samples(seed.wrapping_add(1), heldout, 0.0);
    append_jsonl(&heldout_path, &held)?;
    println!(
        "initialized {} — {} train samples, {} held-out (seed {seed})",
        dir.display(),
        n,
        heldout
    );
    Ok(())
}

fn cmd_add(n: usize, label_flip: f64, seed: Option<u64>) -> Result<()> {
    let dir = store_dir();
    let samples_path = dir.join("samples.jsonl");
    if !samples_path.exists() {
        bail!("store not initialized — run `lora-daily init` first");
    }
    let seed = seed.unwrap_or_else(|| rng().random_range(1..u64::MAX / 2));
    let batch = gen_samples(seed, n, label_flip);
    append_jsonl(&samples_path, &batch)?;
    println!("added {n} samples (label_flip={label_flip}, seed {seed})");
    Ok(())
}

fn cmd_train(opts: &TrainOpts) -> Result<()> {
    let dir = store_dir();
    let samples = read_jsonl(&dir.join("samples.jsonl"))?;
    let heldout = read_jsonl(&dir.join("heldout.jsonl"))?;
    if samples.is_empty() || heldout.is_empty() {
        bail!("empty store — run `lora-daily init` first");
    }
    let dev = pick_device(&opts.device)?;
    println!(
        "training on {} samples, eval gate on {} held-out (device={}, epochs={}, lr={})",
        samples.len(),
        heldout.len(),
        opts.device,
        opts.epochs,
        opts.lr
    );

    let mut model = Model::new(&dev, opts.rank, opts.scale)?;
    model.train(&samples, opts.epochs, opts.lr, &dev)?;
    let score = model.evaluate(&heldout, &dev)?;
    println!("candidate score: {score:.4}");

    let current_path = dir.join("current.json");
    let current: Option<Current> = if current_path.exists() {
        serde_json::from_str(&fs::read_to_string(&current_path)?)?
    } else {
        None
    };

    let ts = utc_now();
    let gen = format!("gen-{ts}");
    let gen_dir = dir.join("gens").join(&gen);
    fs::create_dir_all(&gen_dir)?;
    model.varmap.save(&gen_dir.join("model.safetensors"))?;

    let promote = match &current {
        None => true, // first generation becomes the baseline
        Some(c) => score > c.score,
    };
    let note = match &current {
        None => "baseline".to_string(),
        Some(c) if promote => format!("improved over {:.4}", c.score),
        Some(c) => format!("rejected: {:.4} <= current {:.4}", score, c.score),
    };

    let meta = Meta {
        gen: gen.clone(),
        ts: ts.clone(),
        score,
        n_samples: samples.len(),
        n_heldout: heldout.len(),
        epochs: opts.epochs,
        lr: opts.lr,
        rank: opts.rank,
        scale: opts.scale,
        device: opts.device.clone(),
    };
    write_json_atomic(&gen_dir.join("meta.json"), &meta)?;

    if promote {
        write_json_atomic(
            &current_path,
            &Current {
                gen: gen.clone(),
                score,
                ts: ts.clone(),
            },
        )?;
        println!("PROMOTED {gen} (score {score:.4}) — {note}");
    } else {
        println!("KEPT current — {note} (candidate {gen} stored but not promoted)");
    }

    // history + prune to the last 5 generations
    let hist = dir.join("history.jsonl");
    let mut f = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&hist)?;
    serde_json::to_writer(
        &mut f,
        &serde_json::json!({ "ts": ts, "gen": gen, "score": score, "promoted": promote, "note": note }),
    )?;
    f.write_all(b"\n")?;
    drop(f);
    let mut gens: Vec<_> = fs::read_dir(dir.join("gens"))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    gens.sort();
    while gens.len() > 5 {
        let old = gens.remove(0);
        let _ = fs::remove_dir_all(&old);
    }
    Ok(())
}

fn cmd_status() -> Result<()> {
    let dir = store_dir();
    let current_path = dir.join("current.json");
    if !current_path.exists() {
        println!("no current generation — run `lora-daily init` then `train`");
        return Ok(());
    }
    let current: Current = serde_json::from_str(&fs::read_to_string(&current_path)?)?;
    let n_samples = read_jsonl(&dir.join("samples.jsonl"))?.len();
    println!("store:    {}", dir.display());
    println!("samples:  {n_samples}");
    println!(
        "current:  {} (score {:.4}, ts {})",
        current.gen, current.score, current.ts
    );
    let hist = dir.join("history.jsonl");
    if hist.exists() {
        println!("history (last 5):");
        let lines: Vec<String> = fs::read_to_string(&hist)?
            .lines()
            .rev()
            .take(5)
            .map(|s| s.to_string())
            .collect();
        for l in lines.into_iter().rev() {
            println!("  {l}");
        }
    }
    Ok(())
}

fn cmd_infer(device: &str) -> Result<()> {
    let dir = store_dir();
    let current: Current = serde_json::from_str(&fs::read_to_string(dir.join("current.json"))?)?;
    let meta: Meta = serde_json::from_str(&fs::read_to_string(
        dir.join("gens").join(&current.gen).join("meta.json"),
    )?)?;
    let dev = pick_device(device)?;
    let model = Model::load(
        &dir.join("gens").join(&current.gen),
        &dev,
        meta.rank,
        meta.scale,
    )?;
    println!(
        "# loaded {} (score {:.4}) — feed one {{\"x\":[...]}} JSON object per line",
        current.gen, current.score
    );
    let stdin = std::io::stdin();
    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(&line)?;
        let x: Vec<f32> = serde_json::from_value(v["x"].clone())?;
        if x.len() != DIM {
            bail!("x must have {DIM} dims");
        }
        let probs = model.predict_probs(&x, &dev)?;
        let (best, p) = probs
            .iter()
            .enumerate()
            .fold(
                (0usize, f32::MIN),
                |(bi, bp), (i, &pi)| {
                    if pi > bp {
                        (i, pi)
                    } else {
                        (bi, bp)
                    }
                },
            );
        println!(
            "{}",
            serde_json::to_string(&serde_json::json!({
                "y": best, "p": probs, "probs": probs.iter().map(|q| (q.exp() as f64 * 1e4).round() / 1e4).collect::<Vec<_>>()
            }))?
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    match args.cmd {
        Cmd::Init { seed, n, heldout } => cmd_init(seed, n, heldout),
        Cmd::Add {
            n,
            label_flip,
            seed,
        } => cmd_add(n, label_flip, seed),
        Cmd::Train {
            epochs,
            lr,
            device,
            rank,
            scale,
        } => cmd_train(&TrainOpts {
            epochs,
            lr,
            device,
            rank,
            scale,
        }),
        Cmd::Status => cmd_status(),
        Cmd::Infer { device } => cmd_infer(&device),
        Cmd::Run { t } => cmd_train(&t),
    }
}
