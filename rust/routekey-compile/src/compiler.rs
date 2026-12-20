use crate::geo::{BBox, DEFAULT_SAMPLE_STEP_M};
use crate::graph::{
    precompute_way_chains, write_shard, CompiledGraph, GraphBuilder, NodeTable, PrecomputedWay,
};
use crate::osm::{is_drivable_way, parse_drivable_way, parse_restriction_tags, RawRestriction};
use anyhow::{Context, Result};
use osmpbf::{Blob, BlobReader, BlobType, ByteOffset, RelMemberType};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::time::Instant;

const BLOB_BATCH_SIZE: usize = 64;
const IO_BUF_CAPACITY: usize = 256 * 1024;

#[derive(Debug, Clone)]
pub struct CompileConfig {
    pub input: PathBuf,
    pub output: PathBuf,
    pub name: String,
    pub bbox: Option<BBox>,
    pub tile_deg: f64,
    pub step_m: f64,
}

impl CompileConfig {
    pub fn new(
        input: PathBuf,
        output: PathBuf,
        name: String,
        bbox: Option<BBox>,
        tile_deg: f64,
    ) -> Self {
        Self {
            input,
            output,
            name,
            bbox,
            tile_deg,
            step_m: DEFAULT_SAMPLE_STEP_M,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CompileStats {
    pub pass1_secs: f64,
    pub pass2_secs: f64,
    pub pass3_secs: f64,
    pub write_secs: f64,
    pub total_secs: f64,
    pub referenced_nodes: usize,
    pub resolved_nodes: usize,
    pub raw_restrictions: usize,
}

struct Pass1BlobResult {
    offset: ByteOffset,
    has_nodes: bool,
    has_ways: bool,
    node_refs: Vec<(i64, u8)>,
    restrictions: Vec<RawRestriction>,
}

struct Pass1Output {
    node_table: NodeTable,
    raw_restrictions: Vec<RawRestriction>,
    node_blob_offsets: Vec<ByteOffset>,
    way_blob_offsets: Vec<ByteOffset>,
}

fn open_seekable_blob_reader(path: &Path) -> Result<BlobReader<BufReader<File>>> {
    let f = File::open(path).with_context(|| format!("opening PBF file {}", path.display()))?;
    let buf = BufReader::with_capacity(IO_BUF_CAPACITY, f);
    BlobReader::new_seekable(buf).with_context(|| format!("initializing PBF reader for {}", path.display()))
}

fn decode_pass1_blob(offset: ByteOffset, blob: Blob) -> Result<Pass1BlobResult> {
    let block = blob
        .to_primitiveblock()
        .context("decoding PrimitiveBlock in Pass 1")?;

    let mut has_nodes = false;
    let mut has_ways = false;
    let mut node_refs: Vec<(i64, u8)> = Vec::new();
    let mut restrictions: Vec<RawRestriction> = Vec::new();

    for group in block.groups() {
        if group.dense_nodes().len() > 0 || group.nodes().len() > 0 {
            has_nodes = true;
        }
        if group.ways().len() > 0 {
            has_ways = true;
            for way in group.ways() {
                let raw_refs = way.raw_refs();
                if raw_refs.len() < 2 {
                    continue;
                }
                if !is_drivable_way(way.tags()) {
                    continue;
                }
                let n = raw_refs.len();
                node_refs.reserve(n);
                for (i, nid) in way.refs().enumerate() {
                    let weight = if i == 0 || i + 1 == n { 2_u8 } else { 1_u8 };
                    node_refs.push((nid, weight));
                }
            }
        }
        if group.relations().len() > 0 {
            let mut from_ways: Vec<i64> = Vec::new();
            let mut to_ways: Vec<i64> = Vec::new();
            let mut via_nodes: Vec<i64> = Vec::new();
            for rel in group.relations() {
                let Some((kind, is_u_turn)) = parse_restriction_tags(rel.tags()) else {
                    continue;
                };
                from_ways.clear();
                to_ways.clear();
                via_nodes.clear();
                let mut has_via_way = false;

                for m in rel.members() {
                    let role = match m.role() {
                        Ok(r) => r,
                        Err(_) => continue,
                    };
                    match (role, m.member_type) {
                        ("from", RelMemberType::Way) => from_ways.push(m.member_id),
                        ("to", RelMemberType::Way) => to_ways.push(m.member_id),
                        ("via", RelMemberType::Node) => via_nodes.push(m.member_id),
                        ("via", RelMemberType::Way) => {
                            has_via_way = true;
                            break;
                        }
                        _ => {}
                    }
                }

                if has_via_way
                    || via_nodes.len() != 1
                    || from_ways.is_empty()
                    || to_ways.is_empty()
                {
                    continue;
                }
                let via_nid = via_nodes[0];
                for &fw in &from_ways {
                    for &tw in &to_ways {
                        restrictions.push(RawRestriction {
                            from_way_id: fw,
                            via_node_id: via_nid,
                            to_way_id: tw,
                            kind,
                            is_u_turn,
                        });
                    }
                }
            }
        }
    }

    Ok(Pass1BlobResult {
        offset,
        has_nodes,
        has_ways,
        node_refs,
        restrictions,
    })
}

fn run_pass1(path: &Path) -> Result<Pass1Output> {
    let mut reader = open_seekable_blob_reader(path)?;
    let mut ref_counts: FxHashMap<i64, u8> = FxHashMap::default();
    let mut raw_restrictions: Vec<RawRestriction> = Vec::new();
    let mut node_blob_offsets: Vec<ByteOffset> = Vec::new();
    let mut way_blob_offsets: Vec<ByteOffset> = Vec::new();

    let mut batch: Vec<(ByteOffset, Blob)> = Vec::with_capacity(BLOB_BATCH_SIZE);

    let process_batch = |batch: &mut Vec<(ByteOffset, Blob)>,
                         ref_counts: &mut FxHashMap<i64, u8>,
                         raw_restrictions: &mut Vec<RawRestriction>,
                         node_blob_offsets: &mut Vec<ByteOffset>,
                         way_blob_offsets: &mut Vec<ByteOffset>|
     -> Result<()> {
        let items = std::mem::take(batch);
        let decoded: Result<Vec<Pass1BlobResult>> = items
            .into_par_iter()
            .map(|(off, blob)| decode_pass1_blob(off, blob))
            .collect();
        for res in decoded? {
            if res.has_nodes {
                node_blob_offsets.push(res.offset);
            }
            if res.has_ways {
                way_blob_offsets.push(res.offset);
            }
            for (nid, weight) in res.node_refs {
                let entry = ref_counts.entry(nid).or_insert(0);
                *entry = entry.saturating_add(weight).min(2);
            }
            raw_restrictions.extend(res.restrictions);
        }
        Ok(())
    };

    for blob_res in &mut reader {
        let blob = blob_res.context("reading PBF blob in Pass 1")?;
        if blob.get_type() != BlobType::OsmData {
            continue;
        }
        let offset = blob
            .offset()
            .context("seekable BlobReader did not provide a byte offset")?;
        batch.push((offset, blob));
        if batch.len() >= BLOB_BATCH_SIZE {
            process_batch(
                &mut batch,
                &mut ref_counts,
                &mut raw_restrictions,
                &mut node_blob_offsets,
                &mut way_blob_offsets,
            )?;
        }
    }
    if !batch.is_empty() {
        process_batch(
            &mut batch,
            &mut ref_counts,
            &mut raw_restrictions,
            &mut node_blob_offsets,
            &mut way_blob_offsets,
        )?;
    }

    // Ensure every restriction `via` node that sits on a drivable way is marked as a junction.
    for r in &raw_restrictions {
        if let Some(cnt) = ref_counts.get_mut(&r.via_node_id) {
            *cnt = 2;
        }
    }

    let node_table = NodeTable::from_ref_counts(ref_counts);
    Ok(Pass1Output {
        node_table,
        raw_restrictions,
        node_blob_offsets,
        way_blob_offsets,
    })
}

/// Fast exponential (galloping) search for strictly increasing target IDs in sorted `ids`.
/// Precondition: `*cursor == 0 || ids[*cursor - 1] < target`.
#[inline]
pub(crate) fn gallop_find(ids: &[i64], cursor: &mut usize, target: i64) -> Option<usize> {
    let mut lo = *cursor;
    let n = ids.len();
    if lo >= n {
        return None;
    }
    let first = ids[lo];
    if first > target {
        return None;
    }
    if first == target {
        *cursor = lo + 1;
        return Some(lo);
    }

    let mut step = 1_usize;
    let mut hi = lo + step;
    while hi < n && ids[hi] < target {
        lo = hi;
        step <<= 1;
        hi = lo.saturating_add(step);
    }
    let upper = hi.saturating_add(1).min(n);
    match ids[lo..upper].binary_search(&target) {
        Ok(rel) => {
            let idx = lo + rel;
            *cursor = idx + 1;
            Some(idx)
        }
        Err(rel) => {
            *cursor = lo + rel;
            None
        }
    }
}

fn decode_pass2_blob(blob: Blob, ids: &[i64]) -> Result<Vec<(u32, i32, i32)>> {
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    let block = blob
        .to_primitiveblock()
        .context("decoding PrimitiveBlock in Pass 2")?;

    let min_id = ids[0];
    let max_id = *ids.last().unwrap();
    let mut matches: Vec<(u32, i32, i32)> = Vec::new();

    for group in block.groups() {
        // DenseNodes (99.9% of Geofabrik PBF nodes)
        let mut cursor = 0_usize;
        let mut prev_id = i64::MIN;
        for dn in group.dense_nodes() {
            let nid = dn.id();
            if nid < min_id || nid > max_id {
                prev_id = nid;
                continue;
            }
            let found = if nid > prev_id {
                gallop_find(ids, &mut cursor, nid)
            } else {
                match ids.binary_search(&nid) {
                    Ok(idx) => {
                        cursor = idx + 1;
                        Some(idx)
                    }
                    Err(pos) => {
                        cursor = pos;
                        None
                    }
                }
            };
            prev_id = nid;
            if let Some(idx) = found {
                matches.push((idx as u32, dn.decimicro_lat(), dn.decimicro_lon()));
            }
        }

        // Standard (non-dense) Nodes
        let mut cursor = 0_usize;
        let mut prev_id = i64::MIN;
        for node in group.nodes() {
            let nid = node.id();
            if nid < min_id || nid > max_id {
                prev_id = nid;
                continue;
            }
            let found = if nid > prev_id {
                gallop_find(ids, &mut cursor, nid)
            } else {
                match ids.binary_search(&nid) {
                    Ok(idx) => {
                        cursor = idx + 1;
                        Some(idx)
                    }
                    Err(pos) => {
                        cursor = pos;
                        None
                    }
                }
            };
            prev_id = nid;
            if let Some(idx) = found {
                matches.push((idx as u32, node.decimicro_lat(), node.decimicro_lon()));
            }
        }
    }

    Ok(matches)
}

fn run_pass2(
    path: &Path,
    node_blob_offsets: &[ByteOffset],
    node_table: &mut NodeTable,
) -> Result<()> {
    if node_table.is_empty() || node_blob_offsets.is_empty() {
        return Ok(());
    }
    let mut reader = open_seekable_blob_reader(path)?;
    let mut batch: Vec<Blob> = Vec::with_capacity(BLOB_BATCH_SIZE);

    for chunk in node_blob_offsets.chunks(BLOB_BATCH_SIZE) {
        batch.clear();
        for &off in chunk {
            let blob = reader
                .blob_from_offset(off)
                .with_context(|| format!("seeking to node blob at offset {}", off.0))?;
            batch.push(blob);
        }

        let ids_ref: &[i64] = &node_table.ids;
        let batch_owned = std::mem::take(&mut batch);
        let results: Result<Vec<Vec<(u32, i32, i32)>>> = batch_owned
            .into_par_iter()
            .map(|blob| decode_pass2_blob(blob, ids_ref))
            .collect();

        for matches in results? {
            for (idx, lat_e7, lon_e7) in matches {
                node_table.set_coord(idx as usize, lat_e7, lon_e7);
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_pass3_blob(
    blob: Blob,
    nodes: &NodeTable,
    bbox: Option<BBox>,
    origin_lat: f64,
    origin_lon: f64,
    cos_origin_lat: f64,
    tile_deg: f64,
    step_m: f64,
) -> Result<Vec<PrecomputedWay>> {
    let block = blob
        .to_primitiveblock()
        .context("decoding PrimitiveBlock in Pass 3")?;

    let mut ways_out: Vec<PrecomputedWay> = Vec::new();
    let mut refs_buf: Vec<i64> = Vec::new();

    for group in block.groups() {
        for way in group.ways() {
            if way.raw_refs().len() < 2 {
                continue;
            }
            let Some(info) = parse_drivable_way(way.tags()) else {
                continue;
            };
            refs_buf.clear();
            refs_buf.extend(way.refs());
            if let Some(pw) = precompute_way_chains(
                way.id(),
                &refs_buf,
                info,
                nodes,
                bbox,
                origin_lat,
                origin_lon,
                cos_origin_lat,
                tile_deg,
                step_m,
            ) {
                ways_out.push(pw);
            }
        }
    }

    Ok(ways_out)
}

fn run_pass3(
    cfg: &CompileConfig,
    way_blob_offsets: &[ByteOffset],
    node_table: &NodeTable,
    raw_restrictions: &[RawRestriction],
    origin_lat: f64,
    origin_lon: f64,
) -> Result<CompiledGraph> {
    let cos_origin_lat = origin_lat.to_radians().cos();
    let mut builder = GraphBuilder::new(
        node_table.len(),
        origin_lat,
        origin_lon,
        cfg.tile_deg,
        raw_restrictions,
    );

    let mut reader = open_seekable_blob_reader(&cfg.input)?;
    let mut batch: Vec<Blob> = Vec::with_capacity(BLOB_BATCH_SIZE);

    for chunk in way_blob_offsets.chunks(BLOB_BATCH_SIZE) {
        batch.clear();
        for &off in chunk {
            let blob = reader
                .blob_from_offset(off)
                .with_context(|| format!("seeking to way blob at offset {}", off.0))?;
            batch.push(blob);
        }

        let batch_owned = std::mem::take(&mut batch);
        let decoded: Result<Vec<Vec<PrecomputedWay>>> = batch_owned
            .into_par_iter()
            .map(|blob| {
                decode_pass3_blob(
                    blob,
                    node_table,
                    cfg.bbox,
                    origin_lat,
                    origin_lon,
                    cos_origin_lat,
                    cfg.tile_deg,
                    cfg.step_m,
                )
            })
            .collect();

        for blob_ways in decoded? {
            for pw in blob_ways {
                builder.add_precomputed_way(pw, node_table)?;
            }
        }
    }

    builder.finish(cfg.name.clone(), raw_restrictions)
}

/// Run the full 3-pass streaming OSM PBF compiler and write the binary shard to `cfg.output`.
pub fn compile_pbf(cfg: &CompileConfig) -> Result<(CompiledGraph, CompileStats)> {
    let t_total = Instant::now();

    // Pass 1: Ways + Turn Restrictions + Blob offsets
    let t1 = Instant::now();
    let mut p1 = run_pass1(&cfg.input)?;
    let pass1_secs = t1.elapsed().as_secs_f64();
    let referenced_nodes = p1.node_table.len();
    let raw_restrictions_cnt = p1.raw_restrictions.len();

    // Pass 2: Coordinates for referenced nodes only
    let t2 = Instant::now();
    run_pass2(&cfg.input, &p1.node_blob_offsets, &mut p1.node_table)?;
    let pass2_secs = t2.elapsed().as_secs_f64();
    let resolved_nodes = p1.node_table.count_with_coords();

    let (origin_lat, origin_lon) = p1.node_table.compute_origin(cfg.bbox)?;

    // Pass 3: Re-scan drivable ways -> split chains -> resample -> CSR + restrictions
    let t3 = Instant::now();
    let graph = run_pass3(
        cfg,
        &p1.way_blob_offsets,
        &p1.node_table,
        &p1.raw_restrictions,
        origin_lat,
        origin_lon,
    )?;
    let pass3_secs = t3.elapsed().as_secs_f64();

    // Drop Pass-1/2 node table before disk writes to minimize peak RSS
    drop(p1);

    // Write binary shard files
    let tw = Instant::now();
    write_shard(&graph, &cfg.output)?;
    let write_secs = tw.elapsed().as_secs_f64();

    let stats = CompileStats {
        pass1_secs,
        pass2_secs,
        pass3_secs,
        write_secs,
        total_secs: t_total.elapsed().as_secs_f64(),
        referenced_nodes,
        resolved_nodes,
        raw_restrictions: raw_restrictions_cnt,
    };

    Ok((graph, stats))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gallop_find_exhaustive() {
        let ids: Vec<i64> = vec![10, 20, 21, 50, 100, 101, 102, 500, 1000, 9999];
        let mut cursor = 0_usize;

        let queries = [
            (5, None),
            (10, Some(0)),
            (15, None),
            (20, Some(1)),
            (21, Some(2)),
            (22, None),
            (99, None),
            (100, Some(4)),
            (102, Some(6)),
            (500, Some(7)),
            (9998, None),
            (9999, Some(9)),
            (10000, None),
        ];

        for &(q, expected) in &queries {
            assert_eq!(gallop_find(&ids, &mut cursor, q), expected, "query={q}");
        }

        // Exhaustive randomized/power-of-two gap test against std binary_search
        let big: Vec<i64> = (0..1000_i64).map(|i| i * 3 + (i / 7) * 5).collect();
        let mut cur = 0_usize;
        for q in -5..3800_i64 {
            let expected = big.binary_search(&q).ok();
            assert_eq!(gallop_find(&big, &mut cur, q), expected, "big query={q}");
        }
    }
}
