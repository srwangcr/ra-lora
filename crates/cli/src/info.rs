//! `ra-lora info`: adaptadores Vulkan detectados, límites y VRAM.

use anyhow::{Context, Result};
use clap::Args;
use ra_lora_engine::device::DEFAULT_VRAM_FRACTION;
use ra_lora_engine::{detect_vram, list_vulkan_adapters, VramBudget};
use serde_json::json;

#[derive(Debug, Args)]
pub struct InfoArgs {
    /// Emite el informe en JSON
    #[arg(long)]
    pub json: bool,
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

pub fn run(args: InfoArgs) -> Result<()> {
    let adapters = list_vulkan_adapters().context("enumerando adaptadores Vulkan")?;
    let vram = detect_vram();
    let default_budget = vram
        .as_ref()
        .and_then(|v| VramBudget::default_for_detected(Some(v.total_bytes)).ok());

    if args.json {
        let adapters_json: Vec<_> = adapters
            .iter()
            .map(|a| {
                json!({
                    "index": a.index,
                    "name": a.name,
                    "backend": a.backend,
                    "device_type": a.device_type,
                    "vendor_id": format!("0x{:04x}", a.vendor_id),
                    "device_id": format!("0x{:04x}", a.device_id),
                    "driver": a.driver,
                    "driver_info": a.driver_info,
                    "pci_bus_id": a.pci_bus_id,
                    "limits": {
                        "max_storage_buffer_binding_size": a.limits.max_storage_buffer_binding_size,
                        "max_storage_buffer_binding_size_mib": mib(a.limits.max_storage_buffer_binding_size),
                        "max_compute_workgroups_per_dimension": a.limits.max_compute_workgroups_per_dimension,
                        "max_compute_invocations_per_workgroup": a.limits.max_compute_invocations_per_workgroup,
                        "max_compute_workgroup_size_x": a.limits.max_compute_workgroup_size_x,
                        "max_compute_workgroup_size_y": a.limits.max_compute_workgroup_size_y,
                        "max_compute_workgroup_size_z": a.limits.max_compute_workgroup_size_z,
                        "max_buffer_size": a.limits.max_buffer_size,
                        "max_buffer_size_mib": mib(a.limits.max_buffer_size),
                        "max_storage_buffers_per_shader_stage": a.limits.max_storage_buffers_per_shader_stage,
                    },
                })
            })
            .collect();
        let vram_json = vram.as_ref().map(|v| {
            json!({
                "total_bytes": v.total_bytes,
                "total_mib": mib(v.total_bytes),
                "used_bytes": v.used_bytes,
                "used_mib": v.used_bytes.map(mib),
                "source": v.source,
            })
        });
        let budget_json = default_budget.map(|b| {
            json!({
                "limit_bytes": b.limit_bytes(),
                "limit_mib": b.limit_mib(),
                "fraction": DEFAULT_VRAM_FRACTION,
            })
        });
        let out = json!({
            "tool": "ra-lora info",
            "backend": "VULKAN",
            "adapter_count": adapters.len(),
            "adapters": adapters_json,
            "vram": vram_json,
            "default_budget": budget_json,
        });
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }

    println!("RA-LoRA · info  (backend compilado: VULKAN exclusivo + WGSL)");
    println!();
    println!("Adaptadores Vulkan detectados: {}", adapters.len());
    if adapters.is_empty() {
        println!("  (ninguno: ¿driver RADV/ANV/NVK instalado?)");
    }
    for a in &adapters {
        println!();
        println!("[{}] {}", a.index, a.name);
        println!("    {:<38}: {}", "backend", a.backend);
        println!("    {:<38}: {}", "device_type", a.device_type);
        println!(
            "    {:<38}: 0x{:04x}  (device_id 0x{:04x})",
            "vendor_id", a.vendor_id, a.device_id
        );
        println!("    {:<38}: {} ({})", "driver", a.driver, a.driver_info);
        if !a.pci_bus_id.is_empty() {
            println!("    {:<38}: {}", "pci_bus_id", a.pci_bus_id);
        }
        println!("    límites relevantes:");
        println!(
            "      {:<36}: {} bytes ({:.2} MiB)",
            "max_storage_buffer_binding_size",
            a.limits.max_storage_buffer_binding_size,
            mib(a.limits.max_storage_buffer_binding_size)
        );
        println!(
            "      {:<36}: {}",
            "max_compute_workgroups_per_dimension", a.limits.max_compute_workgroups_per_dimension
        );
        println!(
            "      {:<36}: {}",
            "max_compute_invocations_per_workgroup", a.limits.max_compute_invocations_per_workgroup
        );
        println!(
            "      {:<36}: {} × {} × {}",
            "max_compute_workgroup_size",
            a.limits.max_compute_workgroup_size_x,
            a.limits.max_compute_workgroup_size_y,
            a.limits.max_compute_workgroup_size_z
        );
        println!(
            "      {:<36}: {} bytes ({:.2} MiB)",
            "max_buffer_size",
            a.limits.max_buffer_size,
            mib(a.limits.max_buffer_size)
        );
        println!(
            "      {:<36}: {}",
            "max_storage_buffers_per_shader_stage", a.limits.max_storage_buffers_per_shader_stage
        );
    }

    println!();
    match &vram {
        Some(v) => {
            println!(
                "VRAM detectada : {:.1} MiB total{}  (fuente: {})",
                mib(v.total_bytes),
                v.used_bytes
                    .map(|u| format!(", {:.1} MiB en uso", mib(u)))
                    .unwrap_or_default(),
                v.source
            );
            match &default_budget {
                Some(b) => println!(
                    "Presupuesto por defecto ({:.0}%): {:.1} MiB  (tope duro alternativo: --vram-mb N)",
                    DEFAULT_VRAM_FRACTION * 100.0,
                    b.limit_mib()
                ),
                None => println!("Presupuesto por defecto: no calculable (VRAM total = 0)"),
            }
        }
        None => {
            println!(
                "VRAM detectada : desconocida en este SO; usa --vram-mb N para fijar un tope duro"
            );
        }
    }
    Ok(())
}
