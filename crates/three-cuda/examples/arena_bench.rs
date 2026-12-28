//! `arena_bench` — three-cuda v0.3.0 steady-state CUDA benchmark.
//!
//! Runs [`run_steady_state_benchmark`] (device-resident buffers, CUDA-event
//! timed) and prints a markdown report plus one JSON object per kernel for
//! the bench harness.
//!
//! ```text
//! arena_bench [iterations] [warmup]
//! ```
#![allow(missing_docs)]

use three_cuda::{run_steady_state_benchmark, BenchmarkConfig};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let iterations = args
        .get(1)
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(200);
    let warmup = args
        .get(2)
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(20);
    let config = BenchmarkConfig {
        warmup,
        iterations,
        ..Default::default()
    };
    match run_steady_state_benchmark(config) {
        Ok(report) => {
            println!("{report}");
            for k in &report.kernels {
                println!(
                    "{{\"kernel\":\"{}\",\"elements\":{},\"steady_ms\":{:.6},\"cold_ms\":{:.6},\"cpu_ms\":{:.6},\"gpu_vs_cpu\":{:.3},\"cold_over_gpu\":{:.3},\"steady_allocations\":{}}}",
                    k.name,
                    k.elements,
                    k.steady_ms,
                    k.cold_ms,
                    k.cpu_ms,
                    k.gpu_vs_cpu,
                    k.cold_over_gpu,
                    k.steady_allocations,
                );
            }
        }
        Err(e) => {
            eprintln!("arena_bench failed: {e}");
            std::process::exit(1);
        }
    }
}
