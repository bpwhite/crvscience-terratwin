// Copyright (C) 2026 CRV Science Network (https://crvscience.com)
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <https://gnu.org>.

//! Unified binary entrypoint (`terratwin`) supporting both:
//! 1. **Native Desktop Global Map GUI + Background Worker Threads** (`terratwin` or `terratwin gui`)
//! 2. **Native Headless Background Daemon & CLI Utilities** (`terratwin --headless`, `terratwin daemon`,
//!    `terratwin step`, `terratwin status`, `terratwin export`, `terratwin prune`)

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
#![deny(unsafe_code)]

use anyhow::Result;
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::time::Duration;
use terratwin_climate_hub::{
    db::{ClimateDatabase, RetentionPolicy, ZarrCompressionCodec},
    physics::{
        assess_coastal_slr_site, assess_global_heat_hazards, assess_global_hydroclimate_audit,
        assess_global_ocean_acidification, assess_global_slr_budget, assess_hydroclimate_site,
        assess_location_heat_hazard, assess_ocean_site_stress, assess_tipping_points,
        compare_all_ssp_heat_audits, compare_all_ssp_hydro_audits, compare_all_ssp_ocean_audits,
        compare_all_ssp_slr_audits, compare_all_ssp_tipping_audits, compare_ssp_pathways,
        compute_gmsl_budget_components, CoastalFloodRiskTier, HydroDroughtTier,
        HydroclimateAuditReport, MarineEcosystemStressTier, OceanAcidificationAuditReport,
        SimulationConfig, SlrBudgetAuditReport,
    },
    schema::{HubSchema, SspScenario},
    worker::{run_single_headless_cycle, BackgroundCoordinator},
};
use tracing::info;

#[derive(Debug, Parser)]
#[command(
    name = "terratwin",
    version = "2.5.0",
    about = "TerraTwin HPC Climate Modeling & Telemetry Hub — Headless Daemon + Native Global Map GUI"
)]
struct Cli {
    /// SQLite WAL database file path for raw telemetry & simulated layer grids
    #[arg(long, default_value = "terratwin_climate.db", global = true)]
    db: PathBuf,

    /// Optional external schema JSON override (defaults to embedded climate_modeling_hub_schema.json)
    #[arg(long, global = true)]
    schema: Option<PathBuf>,

    /// Force headless background daemon mode without opening a GUI window
    #[arg(long, default_value_t = false)]
    headless: bool,

    /// Render an offscreen 1600x1000 RGBA PNG screenshot without opening a GUI window
    #[arg(long, value_name = "PATH", global = true)]
    #[allow(dead_code)]
    screenshot: Option<PathBuf>,

    /// Headless screenshot view preset (1 = Default 3D Globe, 2 = 2D Equirectangular Cryosphere, 3 = SSP5-8.5 Ocean & CMIP6)
    #[arg(long, default_value_t = 1, value_name = "VIEW", global = true)]
    #[allow(dead_code)]
    screenshot_view: u8,

    /// Default SSP climate forcing scenario (SSP1-1.9, SSP1-2.6, SSP2-4.5, SSP3-7.0, SSP5-8.5)
    #[arg(long, default_value = "SSP2-4.5", global = true)]
    scenario: String,

    /// Number of Rayon worker threads (0 = use all available CPU cores)
    #[arg(long, default_value_t = 0, global = true)]
    threads: usize,

    /// Maximum historical simulation ticks retained per SSP scenario in SQLite (0 = unlimited)
    #[arg(long, default_value_t = 96, global = true)]
    max_history_ticks: usize,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Launch the interactive global map GUI with background telemetry & Rayon simulation workers
    Gui,

    /// Run continuously in headless background daemon mode, downloading raw data & updating SQLite
    Daemon {
        /// Telemetry HTTP download interval in seconds
        #[arg(long, default_value_t = 300)]
        ingest_interval_secs: u64,
        /// Multi-threaded climate physics refresh interval in seconds
        #[arg(long, default_value_t = 30)]
        sim_interval_secs: u64,
        /// Optional maximum daemon cycles before exiting (0 = run indefinitely)
        #[arg(long, default_value_t = 0)]
        max_cycles: usize,
    },

    /// Execute a single synchronous ingestion + 34-layer multi-threaded simulation pass and exit
    Step {
        /// Target simulation year (1950.0 .. 2100.0)
        #[arg(long, default_value_t = 2026.86)]
        year: f64,
        /// Atmospheric vertical slice in hPa (1000 .. 10)
        #[arg(long, default_value_t = 850.0)]
        hpa: f64,
        /// Ocean vertical slice depth in meters (0 .. 6000)
        #[arg(long, default_value_t = 0.0)]
        depth_m: f64,
        /// Skip network calls and seed from deterministic physical climatology
        #[arg(long, default_value_t = false)]
        offline: bool,
    },

    /// Print SQLite database catalog statistics and latest simulated global climate readouts
    Status,

    /// Export a chunked Zarr v3 binary directory store (`.zarr`) or legacy `.json` subset from SQLite
    Export {
        /// Layer identifier from climate_modeling_hub_schema.json (e.g. sst_marine_heatwaves)
        #[arg(long)]
        layer: String,
        /// Output Zarr v3 directory (e.g. `layer_subset.zarr`) or `.json` subset path
        #[arg(long, default_value = "layer_subset.zarr")]
        output: PathBuf,
        #[arg(long, default_value_t = -90.0)]
        min_lat: f64,
        #[arg(long, default_value_t = 90.0)]
        max_lat: f64,
        #[arg(long, default_value_t = -180.0)]
        min_lon: f64,
        #[arg(long, default_value_t = 180.0)]
        max_lon: f64,
        #[arg(long, default_value_t = 850.0)]
        level: f64,
        #[arg(long, default_value_t = 36)]
        chunk_rows: usize,
        #[arg(long, default_value_t = 72)]
        chunk_cols: usize,
        /// Zarr v3 compression codec (`zstd`, `gzip`, or `none`)
        #[arg(long, default_value = "zstd")]
        codec: String,
        /// Compression level (`1..=22` for `zstd`, `1..=9` for `gzip`)
        #[arg(long, default_value_t = 3)]
        compression_level: i32,
        #[arg(long, default_value_t = false)]
        json_subset: bool,
    },

    /// Prune expired SQLite simulation ticks, raw observations, and sync logs (with optional VACUUM)
    Prune {
        /// Number of most recent 4D ticks to keep per SSP scenario (0 = keep all)
        #[arg(long, default_value_t = 96)]
        keep_ticks: usize,
        /// Number of most recent raw telemetry observations to keep per layer (0 = keep all)
        #[arg(long, default_value_t = 4096)]
        keep_raw_per_layer: usize,
        /// Run `PRAGMA wal_checkpoint(TRUNCATE)` and `VACUUM` to reclaim disk pages immediately
        #[arg(long, default_value_t = false)]
        vacuum: bool,
    },

    /// Compare SSP1-2.6 vs SSP2-4.5 vs SSP5-8.5 temperature, sea-level rise, and carbon anomalies
    CompareSsp {
        /// Target simulation year (1950.0 .. 2100.0)
        #[arg(long, default_value_t = 2100.0)]
        year: f64,
        /// Output format (`table`, `json`, or `csv`)
        #[arg(long, default_value = "table")]
        format: String,
        /// Optional output file path (writes stdout when omitted)
        #[arg(long)]
        output: Option<PathBuf>,
    },

    /// Audit climate tipping-element threshold crossing years & margins (`1950..=year`)
    TippingAudit {
        /// Target horizon year (1950.0 .. 2100.0)
        #[arg(long, default_value_t = 2100.0)]
        year: f64,
        /// Audit all 5 IPCC SSP pathways (`SSP1-1.9` through `SSP5-8.5`) instead of only `--scenario`
        #[arg(long, default_value_t = false)]
        all_ssp: bool,
        /// Output format (`table`, `json`, or `csv`)
        #[arg(long, default_value = "table")]
        format: String,
        /// Optional output file path (writes stdout when omitted)
        #[arg(long)]
        output: Option<PathBuf>,
    },

    /// Audit compound Stull wet-bulb (T_w), outdoor WBGT, VPD, and FWI heat-stress hazards
    HeatAudit {
        /// Target horizon year (1950.0 .. 2100.0)
        #[arg(long, default_value_t = 2050.0)]
        year: f64,
        /// Optional custom latitude (-90 .. 90) paired with --lon
        #[arg(long)]
        lat: Option<f64>,
        /// Optional custom longitude (-180 .. 180) paired with --lat
        #[arg(long)]
        lon: Option<f64>,
        /// Relative humidity (%) for custom --lat/--lon coordinate audit
        #[arg(long, default_value_t = 65.0)]
        rh: f64,
        /// Audit all 5 IPCC SSP pathways (`SSP1-1.9` through `SSP5-8.5`) for global hotspots
        #[arg(long, default_value_t = false)]
        all_ssp: bool,
        /// Output format (`table`, `json`, or `csv`)
        #[arg(long, default_value = "table")]
        format: String,
        /// Optional output file path (writes stdout when omitted)
        #[arg(long)]
        output: Option<PathBuf>,
    },

    /// Audit coupled ocean acidification (pH_T, Omega_arag), Hobday MHW category & calcification stress
    OceanAudit {
        /// Target horizon year (1950.0 .. 2100.0)
        #[arg(long, default_value_t = 2050.0)]
        year: f64,
        /// Optional custom latitude (-90 .. 90) paired with --lon
        #[arg(long)]
        lat: Option<f64>,
        /// Optional custom longitude (-180 .. 180) paired with --lat
        #[arg(long)]
        lon: Option<f64>,
        /// Ocean depth in meters (0.0 .. 6000.0) for Millero pressure-adjusted aragonite saturation
        #[arg(long, default_value_t = 0.0)]
        depth_m: f64,
        /// Practical salinity (PSU) for custom --lat/--lon coordinate audit
        #[arg(long, default_value_t = 35.0)]
        salinity: f64,
        /// Audit all 5 IPCC SSP pathways (`SSP1-1.9` through `SSP5-8.5`) across 10 benchmark ecosystems
        #[arg(long, default_value_t = false)]
        all_ssp: bool,
        /// Output format (`table`, `json`, or `csv`)
        #[arg(long, default_value = "table")]
        format: String,
        /// Optional output file path (writes stdout when omitted)
        #[arg(long)]
        output: Option<PathBuf>,
    },

    /// Audit coupled cryosphere & regional sea-level rise (SLR) budget + Hunter (2012) coastal flood amplification
    SlrAudit {
        /// Target horizon year (1950.0 .. 2100.0)
        #[arg(long, default_value_t = 2100.0)]
        year: f64,
        /// Optional custom latitude (-90 .. 90) paired with --lon
        #[arg(long)]
        lat: Option<f64>,
        /// Optional custom longitude (-180 .. 180) paired with --lat
        #[arg(long)]
        lon: Option<f64>,
        /// Local vertical land subsidence rate (mm/yr) for custom --lat/--lon site
        #[arg(long, default_value_t = 1.5)]
        subsidence_mm_yr: f64,
        /// Gumbel extreme sea-level scale parameter (cm) for custom --lat/--lon site
        #[arg(long, default_value_t = 16.0)]
        gumbel_scale_cm: f64,
        /// Audit all 5 IPCC SSP pathways (`SSP1-1.9` through `SSP5-8.5`) across 10 coastal cities
        #[arg(long, default_value_t = false)]
        all_ssp: bool,
        /// Output format (`table`, `json`, or `csv`)
        #[arg(long, default_value = "table")]
        format: String,
        /// Optional output file path (writes stdout when omitted)
        #[arg(long)]
        output: Option<PathBuf>,
    },

    /// Audit coupled hydroclimate aridity (UNEP AI = P/PET), evaporative demand & Clausius-Clapeyron extreme precip scaling
    HydroAudit {
        /// Target horizon year (1950.0 .. 2100.0)
        #[arg(long, default_value_t = 2050.0)]
        year: f64,
        /// Optional custom latitude (-90 .. 90) paired with --lon
        #[arg(long)]
        lat: Option<f64>,
        /// Optional custom longitude (-180 .. 180) paired with --lat
        #[arg(long)]
        lon: Option<f64>,
        /// Optional baseline annual precipitation (mm/yr) override for custom --lat/--lon site
        #[arg(long)]
        precip_mm_yr: Option<f64>,
        /// Audit all 5 IPCC SSP pathways (`SSP1-1.9` through `SSP5-8.5`) across 10 global river basins
        #[arg(long, default_value_t = false)]
        all_ssp: bool,
        /// Output format (`table`, `json`, or `csv`)
        #[arg(long, default_value = "table")]
        format: String,
        /// Optional output file path (writes stdout when omitted)
        #[arg(long)]
        output: Option<PathBuf>,
    },
}

#[cfg(windows)]
#[allow(unsafe_code)]
fn attach_parent_console_if_cli() {
    if std::env::args_os().len() > 1 {
        unsafe {
            windows_sys::Win32::System::Console::AttachConsole(
                windows_sys::Win32::System::Console::ATTACH_PARENT_PROCESS,
            );
        }
    }
}

fn main() -> Result<()> {
    #[cfg(windows)]
    attach_parent_console_if_cli();

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();

    if cli.threads > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(cli.threads)
            .build_global()
            .ok();
    }

    let schema = HubSchema::load(cli.schema.as_deref())?;
    let db = ClimateDatabase::open(&cli.db)?;
    db.set_retention_policy(RetentionPolicy {
        max_ticks_per_scenario: cli.max_history_ticks,
        ..RetentionPolicy::default()
    });
    let synced_layers = db.sync_schema_catalog(&schema)?;
    info!(
        "Initialized SQLite WAL store ({}) with {} predictive layers across {} groups",
        cli.db.display(),
        synced_layers,
        schema.layer_groups.len()
    );

    let ssp = SspScenario::from_code(&cli.scenario);
    let mut base_cfg = SimulationConfig::default();
    base_cfg.scenario = ssp;

    if cli.headless && cli.command.is_none() {
        return run_daemon_loop(schema, db, base_cfg, 300, 30, 0);
    }

    match cli.command {
        Some(Commands::Daemon {
            ingest_interval_secs,
            sim_interval_secs,
            max_cycles,
        }) => run_daemon_loop(
            schema,
            db,
            base_cfg,
            ingest_interval_secs,
            sim_interval_secs,
            max_cycles,
        ),

        Some(Commands::Step {
            year,
            hpa,
            depth_m,
            offline,
        }) => {
            base_cfg.sim_year = year;
            base_cfg.atmospheric_level_hpa = hpa;
            base_cfg.ocean_depth_m = depth_m;
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()?;
            let readouts =
                rt.block_on(run_single_headless_cycle(&schema, &db, &base_cfg, !offline))?;
            let stats = db.summary_stats()?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "mode": "headless_single_step",
                    "readouts": readouts,
                    "sqlite_stats": stats,
                }))?
            );
            Ok(())
        }

        Some(Commands::Status) => {
            let stats = db.summary_stats()?;
            let latest_readouts = db.latest_global_readouts(ssp)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "application": schema.application.name,
                    "version": schema.application.version,
                    "sqlite_stats": stats,
                    "latest_readouts": latest_readouts,
                }))?
            );
            Ok(())
        }

        Some(Commands::Export {
            layer,
            output,
            min_lat,
            max_lat,
            min_lon,
            max_lon,
            level,
            chunk_rows,
            chunk_cols,
            codec,
            compression_level,
            json_subset,
        }) => {
            let is_json = json_subset
                || output
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.eq_ignore_ascii_case("json"))
                    .unwrap_or(false);
            if is_json {
                let cells = db.export_layer_subset_json(
                    &layer, ssp, level, min_lat, max_lat, min_lon, max_lon, &output,
                )?;
                info!(
                    "Exported {} grid cells for layer '{}' to JSON {}",
                    cells,
                    layer,
                    output.display()
                );
            } else {
                let zarr_codec = ZarrCompressionCodec::from_cli(&codec, compression_level)?;
                let summary = db.export_zarr_v3_store_with_codec(
                    &layer,
                    ssp,
                    level,
                    min_lat,
                    max_lat,
                    min_lon,
                    max_lon,
                    (chunk_rows, chunk_cols),
                    zarr_codec,
                    &output,
                )?;
                println!("{}", serde_json::to_string_pretty(&summary)?);
            }
            Ok(())
        }

        Some(Commands::Prune {
            keep_ticks,
            keep_raw_per_layer,
            vacuum,
        }) => {
            db.set_retention_policy(RetentionPolicy {
                max_ticks_per_scenario: keep_ticks,
                max_raw_samples_per_layer: keep_raw_per_layer,
                max_sync_log_rows: 1_000,
            });
            let report = db.prune_expired_history(vacuum)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }

        Some(Commands::CompareSsp {
            year,
            format,
            output,
        }) => {
            let report = compare_ssp_pathways(year);
            let rendered = match format.trim().to_ascii_lowercase().as_str() {
                "json" => report.to_json_pretty()?,
                "csv" => report.to_csv(),
                _ => report.format_table(),
            };
            if let Some(ref out_path) = output {
                if let Some(parent) = out_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                std::fs::write(out_path, &rendered)?;
                info!(
                    "Wrote SSP pathway delta comparison ({}) to {}",
                    format,
                    out_path.display()
                );
            } else {
                println!("{rendered}");
            }
            Ok(())
        }

        Some(Commands::TippingAudit {
            year,
            all_ssp,
            format,
            output,
        }) => {
            let fmt = format.trim().to_ascii_lowercase();
            let rendered = if all_ssp {
                let reports = compare_all_ssp_tipping_audits(year);
                match fmt.as_str() {
                    "json" => serde_json::to_string_pretty(&reports)?,
                    "csv" => {
                        let mut csv = String::from(
                            "scenario,target_year,element_id,name,region,threshold_gmst_c,peak_gmst_c,peak_year,crossing_year,margin_to_threshold_c,omega_aragonite,status\n",
                        );
                        for rep in &reports {
                            let part = rep.to_csv();
                            if let Some((_, body)) = part.split_once('\n') {
                                csv.push_str(body);
                            }
                        }
                        csv
                    }
                    _ => reports
                        .iter()
                        .map(|r| r.format_table())
                        .collect::<Vec<_>>()
                        .join("\n"),
                }
            } else {
                let rep = assess_tipping_points(ssp, year);
                match fmt.as_str() {
                    "json" => rep.to_json_pretty()?,
                    "csv" => rep.to_csv(),
                    _ => rep.format_table(),
                }
            };
            if let Some(ref out_path) = output {
                if let Some(parent) = out_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                std::fs::write(out_path, &rendered)?;
                info!(
                    "Wrote climate tipping-element audit ({}) to {}",
                    format,
                    out_path.display()
                );
            } else {
                println!("{rendered}");
            }
            Ok(())
        }

        Some(Commands::HeatAudit {
            year,
            lat,
            lon,
            rh,
            all_ssp,
            format,
            output,
        }) => {
            let fmt = format.trim().to_ascii_lowercase();
            let rendered = if let (Some(la), Some(lo)) = (lat, lon) {
                let st = assess_location_heat_hazard(
                    "CustomCoordinate",
                    la,
                    lo,
                    ssp,
                    year,
                    rh,
                    820.0,
                    2.5,
                );
                let rep = terratwin_climate_hub::physics::HeatHazardAuditReport {
                    scenario: ssp.code().to_string(),
                    target_year: year.clamp(1950.0, 2100.0),
                    co2_ppm: ssp.co2_ppm_at_year(year),
                    global_gmst_anomaly_c: terratwin_climate_hub::physics::transient_global_warming_c(
                        ssp.co2_ppm_at_year(year),
                    ),
                    severe_or_lethal_count: usize::from(matches!(
                        st.tier,
                        terratwin_climate_hub::physics::HeatHazardTier::SevereWetBulb
                            | terratwin_climate_hub::physics::HeatHazardTier::LethalWetBulb
                            | terratwin_climate_hub::physics::HeatHazardTier::Danger
                    )),
                    stations: vec![st],
                };
                match fmt.as_str() {
                    "json" => rep.to_json_pretty()?,
                    "csv" => rep.to_csv(),
                    _ => rep.format_table(),
                }
            } else if all_ssp {
                let reports = compare_all_ssp_heat_audits(year);
                match fmt.as_str() {
                    "json" => serde_json::to_string_pretty(&reports)?,
                    "csv" => {
                        let mut csv = String::from(
                            "scenario,target_year,station_name,lat_deg,lon_deg,elevation_m,baseline_t2m_c,projected_t2m_c,delta_t_c,rh_pct,stull_wet_bulb_c,outdoor_wbgt_c,vpd_kpa,fwi,tier\n",
                        );
                        for rep in &reports {
                            let part = rep.to_csv();
                            if let Some((_, body)) = part.split_once('\n') {
                                csv.push_str(body);
                            }
                        }
                        csv
                    }
                    _ => reports
                        .iter()
                        .map(|r| r.format_table())
                        .collect::<Vec<_>>()
                        .join("\n"),
                }
            } else {
                let rep = assess_global_heat_hazards(ssp, year);
                match fmt.as_str() {
                    "json" => rep.to_json_pretty()?,
                    "csv" => rep.to_csv(),
                    _ => rep.format_table(),
                }
            };
            if let Some(ref out_path) = output {
                if let Some(parent) = out_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                std::fs::write(out_path, &rendered)?;
                info!(
                    "Wrote compound heat-stress & wet-bulb audit ({}) to {}",
                    format,
                    out_path.display()
                );
            } else {
                println!("{rendered}");
            }
            Ok(())
        }

        Some(Commands::OceanAudit {
            year,
            lat,
            lon,
            depth_m,
            salinity,
            all_ssp,
            format,
            output,
        }) => {
            let fmt = format.trim().to_ascii_lowercase();
            let rendered = if let (Some(la), Some(lo)) = (lat, lon) {
                let st = assess_ocean_site_stress(
                    "CustomMarineSite",
                    la,
                    lo,
                    depth_m,
                    salinity,
                    ssp,
                    year,
                );
                let co2 = ssp.co2_ppm_at_year(year);
                let rep = OceanAcidificationAuditReport {
                    scenario: ssp.code().to_string(),
                    target_year: year.clamp(1950.0, 2100.0),
                    co2_ppm: co2,
                    global_gmst_anomaly_c:
                        terratwin_climate_hub::physics::transient_global_warming_c(co2),
                    undersaturated_site_count: usize::from(st.aragonite_undersaturated),
                    severe_or_critical_count: usize::from(matches!(
                        st.stress_tier,
                        MarineEcosystemStressTier::Severe | MarineEcosystemStressTier::Critical
                    )),
                    sites: vec![st],
                };
                match fmt.as_str() {
                    "json" => rep.to_json_pretty()?,
                    "csv" => rep.to_csv(),
                    _ => rep.format_table(),
                }
            } else if all_ssp {
                let reports = compare_all_ssp_ocean_audits(year, depth_m);
                match fmt.as_str() {
                    "json" => serde_json::to_string_pretty(&reports)?,
                    "csv" => {
                        let mut csv = String::from(
                            "scenario,target_year,site_name,lat_deg,lon_deg,depth_m,salinity_psu,baseline_sst_c,projected_sst_c,sst_anomaly_c,baseline_ph_total,projected_ph_total,delta_ph,baseline_omega_arag,projected_omega_arag,calcification_index_pct,aragonite_undersaturated,mhw_category,stress_tier\n",
                        );
                        for rep in &reports {
                            let part = rep.to_csv();
                            if let Some((_, body)) = part.split_once('\n') {
                                csv.push_str(body);
                            }
                        }
                        csv
                    }
                    _ => reports
                        .iter()
                        .map(|r| r.format_table())
                        .collect::<Vec<_>>()
                        .join("\n"),
                }
            } else {
                let rep = assess_global_ocean_acidification(ssp, year, depth_m);
                match fmt.as_str() {
                    "json" => rep.to_json_pretty()?,
                    "csv" => rep.to_csv(),
                    _ => rep.format_table(),
                }
            };
            if let Some(ref out_path) = output {
                if let Some(parent) = out_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                std::fs::write(out_path, &rendered)?;
                info!(
                    "Wrote ocean acidification & MHW stress audit ({}) to {}",
                    format,
                    out_path.display()
                );
            } else {
                println!("{rendered}");
            }
            Ok(())
        }

        Some(Commands::SlrAudit {
            year,
            lat,
            lon,
            subsidence_mm_yr,
            gumbel_scale_cm,
            all_ssp,
            format,
            output,
        }) => {
            let fmt = format.trim().to_ascii_lowercase();
            let rendered = if let (Some(la), Some(lo)) = (lat, lon) {
                let st = assess_coastal_slr_site(
                    "CustomCoastalSite",
                    la,
                    lo,
                    subsidence_mm_yr,
                    gumbel_scale_cm,
                    ssp,
                    year,
                );
                let yr = year.clamp(1950.0, 2100.0);
                let co2 = ssp.co2_ppm_at_year(yr);
                let (
                    thermosteric_cm,
                    glaciers_cm,
                    greenland_cm,
                    antarctica_cm,
                    land_water_cm,
                    total_gmsl_cm,
                ) = compute_gmsl_budget_components(ssp, yr);
                let rep = SlrBudgetAuditReport {
                    scenario: ssp.code().to_string(),
                    target_year: yr,
                    co2_ppm: co2,
                    global_gmst_anomaly_c:
                        terratwin_climate_hub::physics::transient_global_warming_c(co2),
                    thermosteric_cm,
                    glaciers_cm,
                    greenland_cm,
                    antarctica_cm,
                    land_water_cm,
                    total_gmsl_cm,
                    severe_or_chronic_site_count: usize::from(matches!(
                        st.risk_tier,
                        CoastalFloodRiskTier::Severe | CoastalFloodRiskTier::Chronic
                    )),
                    sites: vec![st],
                };
                match fmt.as_str() {
                    "json" => rep.to_json_pretty()?,
                    "csv" => rep.to_csv(),
                    _ => rep.format_table(),
                }
            } else if all_ssp {
                let reports = compare_all_ssp_slr_audits(year);
                match fmt.as_str() {
                    "json" => serde_json::to_string_pretty(&reports)?,
                    "csv" => {
                        let mut csv = String::from(
                            "scenario,target_year,total_gmsl_cm,thermosteric_cm,glaciers_cm,greenland_cm,antarctica_cm,land_water_cm,site_name,lat_deg,lon_deg,gris_fingerprint,ais_fingerprint,subsidence_cm,regional_slr_cm,gumbel_scale_cm,flood_amplification_factor,projected_100yr_return_yr,risk_tier\n",
                        );
                        for rep in &reports {
                            let part = rep.to_csv();
                            if let Some((_, body)) = part.split_once('\n') {
                                csv.push_str(body);
                            }
                        }
                        csv
                    }
                    _ => reports
                        .iter()
                        .map(|r| r.format_table())
                        .collect::<Vec<_>>()
                        .join("\n"),
                }
            } else {
                let rep = assess_global_slr_budget(ssp, year);
                match fmt.as_str() {
                    "json" => rep.to_json_pretty()?,
                    "csv" => rep.to_csv(),
                    _ => rep.format_table(),
                }
            };
            if let Some(ref out_path) = output {
                if let Some(parent) = out_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                std::fs::write(out_path, &rendered)?;
                info!(
                    "Wrote cryosphere & sea-level rise budget audit ({}) to {}",
                    format,
                    out_path.display()
                );
            } else {
                println!("{rendered}");
            }
            Ok(())
        }

        Some(Commands::HydroAudit {
            year,
            lat,
            lon,
            precip_mm_yr,
            all_ssp,
            format,
            output,
        }) => {
            let fmt = format.trim().to_ascii_lowercase();
            let rendered = if let (Some(la), Some(lo)) = (lat, lon) {
                let st = assess_hydroclimate_site(
                    "CustomBasin",
                    la,
                    lo,
                    precip_mm_yr,
                    ssp,
                    year,
                );
                let yr = year.clamp(1950.0, 2100.0);
                let co2 = ssp.co2_ppm_at_year(yr);
                let gmst = terratwin_climate_hub::physics::transient_global_warming_c(co2);
                let rep = HydroclimateAuditReport {
                    scenario: ssp.code().to_string(),
                    target_year: yr,
                    co2_ppm: co2,
                    global_gmst_anomaly_c: gmst,
                    global_cc_extreme_multiplier: (0.068 * gmst.max(0.0)).min(3.0).exp(),
                    arid_or_semiarid_basin_count: usize::from(matches!(
                        st.drought_tier,
                        HydroDroughtTier::SemiArid
                            | HydroDroughtTier::Arid
                            | HydroDroughtTier::HyperArid
                    )),
                    basins: vec![st],
                };
                match fmt.as_str() {
                    "json" => rep.to_json_pretty()?,
                    "csv" => rep.to_csv(),
                    _ => rep.format_table(),
                }
            } else if all_ssp {
                let reports = compare_all_ssp_hydro_audits(year);
                match fmt.as_str() {
                    "json" => serde_json::to_string_pretty(&reports)?,
                    "csv" => {
                        let mut csv = String::from(
                            "scenario,target_year,co2_ppm,global_gmst_anomaly_c,basin_name,lat_deg,lon_deg,local_warming_c,baseline_precip_mm_yr,projected_precip_mm_yr,baseline_pet_mm_yr,projected_pet_mm_yr,p_minus_e_mm_yr,baseline_aridity_index,projected_aridity_index,aridity_delta_pct,cc_extreme_precip_multiplier,drought_tier\n",
                        );
                        for rep in &reports {
                            let part = rep.to_csv();
                            if let Some((_, body)) = part.split_once('\n') {
                                csv.push_str(body);
                            }
                        }
                        csv
                    }
                    _ => reports
                        .iter()
                        .map(|r| r.format_table())
                        .collect::<Vec<_>>()
                        .join("\n"),
                }
            } else {
                let rep = assess_global_hydroclimate_audit(ssp, year);
                match fmt.as_str() {
                    "json" => rep.to_json_pretty()?,
                    "csv" => rep.to_csv(),
                    _ => rep.format_table(),
                }
            };
            if let Some(ref out_path) = output {
                if let Some(parent) = out_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                std::fs::write(out_path, &rendered)?;
                info!(
                    "Wrote hydroclimate aridity & Clausius-Clapeyron audit ({}) to {}",
                    format,
                    out_path.display()
                );
            } else {
                println!("{rendered}");
            }
            Ok(())
        }

        Some(Commands::Gui) | None => {
            #[cfg(feature = "gui")]
            {
                let coord = BackgroundCoordinator::new(schema, db, base_cfg);
                let workers = coord.spawn_background_workers(
                    Duration::from_secs(300),
                    Duration::from_secs(45),
                );
                if let Some(ref out_path) = cli.screenshot {
                    terratwin_climate_hub::gui::render_headless_screenshot(
                        workers,
                        out_path,
                        cli.screenshot_view,
                    )
                } else {
                    terratwin_climate_hub::gui::launch_native_gui(workers)
                }
            }
            #[cfg(not(feature = "gui"))]
            {
                info!("Binary compiled without `gui` feature; starting headless daemon mode");
                run_daemon_loop(schema, db, base_cfg, 300, 30, 0)
            }
        }
    }
}

fn run_daemon_loop(
    schema: HubSchema,
    db: ClimateDatabase,
    mut cfg: SimulationConfig,
    ingest_secs: u64,
    sim_secs: u64,
    max_cycles: usize,
) -> Result<()> {
    info!(
        "Starting TerraTwin headless daemon (ingest={}s, sim={}s, scenario={})",
        ingest_secs,
        sim_secs,
        cfg.scenario.code()
    );
    let coord = BackgroundCoordinator::new(schema, db, cfg.clone());
    let workers = coord.spawn_background_workers(
        Duration::from_secs(ingest_secs.max(5)),
        Duration::from_secs(sim_secs.max(2)),
    );

    let mut cycles = 0usize;
    loop {
        std::thread::sleep(Duration::from_secs(sim_secs.max(2)));
        if let Some(snap) = workers.coordinator.latest_snapshot() {
            info!(
                "[Headless Tick] Scenario={} | dT={:+.2}C | CO2={:.1}ppm | ENSO={:+.2}C | SST_Anom={:+.2}C | Grids={} ({} ms)",
                snap.readouts.scenario,
                snap.readouts.global_2m_temp_anomaly_c,
                snap.readouts.mauna_loa_co2_ppm,
                snap.readouts.enso_nino34_c,
                snap.readouts.global_sst_anomaly_c,
                snap.db_stats.simulated_grid_count,
                snap.last_step_ms
            );
            cycles += 1;
            if max_cycles > 0 && cycles >= max_cycles {
                info!("Reached max_cycles={}, shutting down headless daemon cleanly", max_cycles);
                break;
            }
            cfg.advance_tick();
            workers.coordinator.request_simulation_update(cfg.clone());
        }
    }
    Ok(())
}
