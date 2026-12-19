use anyhow::{bail, Result};
use clap::Parser;
use driftgeist_compile::{compile_pbf, BBox, CompileConfig};
use std::path::PathBuf;

#[derive(Parser, Debug)]
#[command(
    name = "driftgeist-compile",
    version,
    about = "Native streaming OSM PBF compiler for DRIFTGEIST binary road-network shards"
)]
struct Cli {
    /// Input Geofabrik/OSM .osm.pbf file
    #[arg(short, long)]
    input: PathBuf,

    /// Output shard directory for binary arrays + manifest.json
    #[arg(short, long)]
    output: PathBuf,

    /// Human-readable region name stored in manifest.json
    #[arg(short, long)]
    name: String,

    /// Optional bounding box filter: south,west,north,east (WGS84 degrees)
    #[arg(long, allow_hyphen_values = true)]
    bbox: Option<String>,

    /// Spatial tile grid size in degrees (default: 0.025)
    #[arg(long, default_value_t = 0.025)]
    tile_deg: f64,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    if !cli.input.is_file() {
        bail!("input file does not exist or is not a regular file: {}", cli.input.display());
    }
    if !cli.tile_deg.is_finite() || cli.tile_deg <= 0.0 || cli.tile_deg > 90.0 {
        bail!("--tile-deg must be finite and in (0, 90], got {}", cli.tile_deg);
    }

    let bbox = match cli.bbox {
        Some(ref s) => Some(BBox::parse(s)?),
        None => None,
    };

    let cfg = CompileConfig::new(cli.input, cli.output.clone(), cli.name, bbox, cli.tile_deg);
    let (graph, stats) = compile_pbf(&cfg)?;
    let m = &graph.manifest;

    println!(
        "[driftgeist-compile] '{}' -> {}",
        m.name,
        cli.output.display()
    );
    println!(
        "  Timing: pass1={:.2}s  pass2={:.2}s  pass3={:.2}s  write={:.2}s  total={:.2}s",
        stats.pass1_secs, stats.pass2_secs, stats.pass3_secs, stats.write_secs, stats.total_secs
    );
    println!(
        "  Nodes:  {} junctions ({}/{} referenced OSM nodes resolved)",
        m.num_nodes, stats.resolved_nodes, stats.referenced_nodes
    );
    println!(
        "  Edges:  {} directed ({:.2} road km, {} roundabout, {} tunnel, {} polyline pts)",
        m.num_edges, m.total_road_km, m.roundabout_edges, m.tunnel_edges, m.num_pts
    );
    println!(
        "  Turn restrictions: {} resolved directed pairs (from {} raw relations)",
        m.num_restrictions, stats.raw_restrictions
    );
    println!(
        "  Origin: ({:.6}, {:.6})  BBox: [{:.6}, {:.6}, {:.6}, {:.6}]  Radius: {:.2} km  Tile: {} deg",
        m.origin_lat,
        m.origin_lon,
        m.bbox[0],
        m.bbox[1],
        m.bbox[2],
        m.bbox[3],
        m.radius_km,
        m.tile_deg
    );

    Ok(())
}
