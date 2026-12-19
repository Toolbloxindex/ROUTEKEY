use crate::geo::{
    bbox_radius_km, compute_tile_id, enu_to_latlon, latlon_to_enu, resample_polyline, BBox,
    ResampledPolyline,
};
use crate::osm::{
    DrivableWayInfo, RawRestriction, FLAG_ROUNDABOUT, FLAG_TUNNEL,
};
use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

pub const NODE_FLAG_JUNCTION: u8 = 1 << 0;
pub const NODE_FLAG_HAS_COORD: u8 = 1 << 1;

/// Compact sorted table of referenced OSM nodes (~17 bytes/node).
/// Stores coordinates in OSM native decimicrodegrees (`i32`, 1e-7 deg ≈ 1.1 cm accuracy).
pub struct NodeTable {
    pub ids: Vec<i64>,
    pub lat_e7: Vec<i32>,
    pub lon_e7: Vec<i32>,
    pub flags: Vec<u8>,
}

impl NodeTable {
    /// Build sorted `NodeTable` from Pass-1 node reference counts and immediately drop the HashMap.
    pub fn from_ref_counts(ref_counts: FxHashMap<i64, u8>) -> Self {
        let mut pairs: Vec<(i64, u8)> = ref_counts.into_iter().collect();
        pairs.par_sort_unstable_by_key(|&(id, _)| id);

        let n = pairs.len();
        let mut ids = Vec::with_capacity(n);
        let mut flags = Vec::with_capacity(n);
        for (id, cnt) in pairs {
            ids.push(id);
            flags.push(if cnt >= 2 { NODE_FLAG_JUNCTION } else { 0 });
        }

        Self {
            ids,
            lat_e7: vec![0_i32; n],
            lon_e7: vec![0_i32; n],
            flags,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    #[inline]
    pub fn lookup_idx(&self, osm_id: i64) -> Option<usize> {
        self.ids.binary_search(&osm_id).ok()
    }

    /// Set coordinates for `idx` (from Pass 2).
    #[inline]
    pub fn set_coord(&mut self, idx: usize, lat_e7: i32, lon_e7: i32) {
        self.lat_e7[idx] = lat_e7;
        self.lon_e7[idx] = lon_e7;
        self.flags[idx] |= NODE_FLAG_HAS_COORD;
    }

    #[inline]
    pub fn has_coord(&self, idx: usize) -> bool {
        (self.flags[idx] & NODE_FLAG_HAS_COORD) != 0
    }

    #[inline]
    pub fn is_junction(&self, idx: usize) -> bool {
        (self.flags[idx] & NODE_FLAG_JUNCTION) != 0
    }

    #[inline]
    pub fn coord_deg(&self, idx: usize) -> (f64, f64) {
        (
            (self.lat_e7[idx] as f64) * 1e-7,
            (self.lon_e7[idx] as f64) * 1e-7,
        )
    }

    pub fn count_with_coords(&self) -> usize {
        self.flags
            .iter()
            .filter(|&&f| (f & NODE_FLAG_HAS_COORD) != 0)
            .count()
    }

    /// Compute centroid `(origin_lat, origin_lon)` of found referenced nodes (inside `bbox` if given).
    pub fn compute_origin(&self, bbox: Option<BBox>) -> Result<(f64, f64)> {
        let mut sum_lat = 0.0_f64;
        let mut sum_lon = 0.0_f64;
        let mut count = 0_u64;

        for i in 0..self.ids.len() {
            if !self.has_coord(i) {
                continue;
            }
            let (lat, lon) = self.coord_deg(i);
            if let Some(bb) = bbox {
                if !bb.contains(lat, lon) {
                    continue;
                }
            }
            sum_lat += lat;
            sum_lon += lon;
            count += 1;
        }

        if count > 0 {
            return Ok((sum_lat / (count as f64), sum_lon / (count as f64)));
        }
        if let Some(bb) = bbox {
            return Ok(bb.center());
        }
        bail!("no referenced drivable road nodes were found with coordinates in the PBF file");
    }
}

/// Split an OSM way's node sequence into maximal contiguous runs of nodes that exist in `nodes`
/// with valid coordinates, then split each contiguous run at junctions (`ref_count >= 2`).
///
/// CRITICAL OSM LEGALITY: Never bridges across missing nodes — any missing node cleanly terminates
/// the current run and starts a new run afterward.
pub fn for_each_way_chain<F>(way_refs: &[i64], nodes: &NodeTable, mut on_chain: F)
where
    F: FnMut(&[usize]),
{
    let mut run: Vec<usize> = Vec::new();

    let flush_run = |run: &[usize], cb: &mut F| {
        if run.len() < 2 {
            return;
        }
        let mut start = 0_usize;
        for k in 1..(run.len() - 1) {
            if nodes.is_junction(run[k]) {
                cb(&run[start..=k]);
                start = k;
            }
        }
        cb(&run[start..]);
    };

    for &osm_id in way_refs {
        match nodes.lookup_idx(osm_id) {
            Some(idx) if nodes.has_coord(idx) => {
                run.push(idx);
            }
            _ => {
                // Missing node: break the chain cleanly, never bridge!
                flush_run(&run, &mut on_chain);
                run.clear();
            }
        }
    }
    flush_run(&run, &mut on_chain);
}

/// Convenience wrapper for testing chain splitting.
pub fn split_way_into_chains(way_refs: &[i64], nodes: &NodeTable) -> Vec<Vec<usize>> {
    let mut chains = Vec::new();
    for_each_way_chain(way_refs, nodes, |c| chains.push(c.to_vec()));
    chains
}

/// Precomputed geometry for a single junction-to-junction chain (computed in parallel in Pass 3).
pub struct PrecomputedChain {
    pub u_table_idx: usize,
    pub v_table_idx: usize,
    pub tile_id: u32,
    pub fwd: Option<ResampledPolyline>,
    pub rev: Option<ResampledPolyline>,
}

/// Precomputed chains for one drivable way (produced in parallel in Pass 3).
pub struct PrecomputedWay {
    pub way_id: i64,
    pub highway: u8,
    pub flags: u8,
    pub name: String,
    pub chains: Vec<PrecomputedChain>,
}

/// Process one drivable way into precomputed chains (thread-safe, called in parallel in Pass 3).
pub fn precompute_way_chains(
    way_id: i64,
    way_refs: &[i64],
    info: DrivableWayInfo,
    nodes: &NodeTable,
    bbox: Option<BBox>,
    origin_lat: f64,
    origin_lon: f64,
    cos_origin_lat: f64,
    tile_deg: f64,
    step_m: f64,
) -> Option<PrecomputedWay> {
    if way_refs.len() < 2 {
        return None;
    }

    // If --bbox is specified, check whether any valid contiguous segment of this way intersects bbox.
    if let Some(bb) = bbox {
        let mut intersects = false;
        let mut prev_coord: Option<(f64, f64)> = None;
        for &osm_id in way_refs {
            match nodes.lookup_idx(osm_id) {
                Some(idx) if nodes.has_coord(idx) => {
                    let cur = nodes.coord_deg(idx);
                    if bb.contains(cur.0, cur.1) {
                        intersects = true;
                        break;
                    }
                    if let Some(prev) = prev_coord {
                        if bb.intersects_segment(prev.0, prev.1, cur.0, cur.1) {
                            intersects = true;
                            break;
                        }
                    }
                    prev_coord = Some(cur);
                }
                _ => {
                    // Break segment continuity at missing node!
                    prev_coord = None;
                }
            }
        }
        if !intersects {
            return None;
        }
    }

    let mut chains = Vec::new();
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut rxs = Vec::new();
    let mut rys = Vec::new();

    for_each_way_chain(way_refs, nodes, |chain| {
        xs.clear();
        ys.clear();
        xs.reserve(chain.len());
        ys.reserve(chain.len());
        for &nidx in chain {
            let (lat, lon) = nodes.coord_deg(nidx);
            let (x, y) = latlon_to_enu(lat, lon, origin_lat, origin_lon, cos_origin_lat);
            xs.push(x);
            ys.push(y);
        }

        // Compute forward resample first to check length >= MIN_EDGE_LENGTH_M uniformly for both directions.
        let fwd_res = resample_polyline(&xs, &ys, step_m);
        let Some(fwd_poly) = fwd_res else {
            return;
        };

        let (mid_lat, mid_lon) = enu_to_latlon(
            fwd_poly.mid_x,
            fwd_poly.mid_y,
            origin_lat,
            origin_lon,
            cos_origin_lat,
        );
        let tile_id = compute_tile_id(mid_lat, mid_lon, tile_deg);

        let rev_poly = if info.allow_rev {
            rxs.clear();
            rys.clear();
            rxs.extend(xs.iter().rev().copied());
            rys.extend(ys.iter().rev().copied());
            resample_polyline(&rxs, &rys, step_m)
        } else {
            None
        };

        let fwd_opt = if info.allow_fwd { Some(fwd_poly) } else { None };
        if fwd_opt.is_none() && rev_poly.is_none() {
            return;
        }

        chains.push(PrecomputedChain {
            u_table_idx: chain[0],
            v_table_idx: *chain.last().unwrap(),
            tile_id,
            fwd: fwd_opt,
            rev: rev_poly,
        });
    });

    if chains.is_empty() {
        return None;
    }

    Some(PrecomputedWay {
        way_id,
        highway: info.highway,
        flags: info.flags,
        name: info.name,
        chains,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    pub name: String,
    pub origin_lat: f64,
    pub origin_lon: f64,
    pub bbox: [f64; 4],
    pub radius_km: f64,
    pub tile_deg: f64,
    pub num_nodes: usize,
    pub num_edges: usize,
    pub num_pts: usize,
    pub num_restrictions: usize,
    pub total_road_km: f64,
    pub roundabout_edges: usize,
    pub tunnel_edges: usize,
}

pub struct CompiledGraph {
    pub manifest: Manifest,

    pub node_x: Vec<f32>,
    pub node_y: Vec<f32>,
    pub node_lat: Vec<f32>,
    pub node_lon: Vec<f32>,

    pub node_out_offsets: Vec<i32>,
    pub node_out_edges: Vec<i32>,
    pub node_in_offsets: Vec<i32>,
    pub node_in_edges: Vec<i32>,

    pub edge_u: Vec<i32>,
    pub edge_v: Vec<i32>,
    pub edge_rev: Vec<i32>,
    pub edge_length: Vec<f32>,
    pub edge_start_heading: Vec<f32>,
    pub edge_end_heading: Vec<f32>,
    pub edge_net_turn: Vec<f32>,
    pub edge_abs_turn: Vec<f32>,
    pub edge_flags: Vec<u8>,
    pub edge_highway: Vec<u8>,
    pub edge_tile_id: Vec<u32>,
    pub edge_names: Vec<String>,

    pub edge_pt_offsets: Vec<i32>,
    pub pts_x: Vec<f32>,
    pub pts_y: Vec<f32>,
    pub pts_s: Vec<f32>,
    pub pts_heading: Vec<f32>,

    pub restrictions_from: Vec<i32>,
    pub restrictions_to: Vec<i32>,
    pub restrictions_kind: Vec<u8>,
}

/// Incremental deterministic builder fed by Pass-3 precomputed ways.
pub struct GraphBuilder {
    origin_lat: f64,
    origin_lon: f64,
    cos_origin_lat: f64,
    tile_deg: f64,

    /// Direct O(1) map from `NodeTable` index -> dense junction ID (`-1` if unassigned).
    node_to_junction: Vec<i32>,

    node_x: Vec<f32>,
    node_y: Vec<f32>,
    node_lat: Vec<f32>,
    node_lon: Vec<f32>,
    min_lat: f64,
    min_lon: f64,
    max_lat: f64,
    max_lon: f64,

    edge_u: Vec<i32>,
    edge_v: Vec<i32>,
    edge_rev: Vec<i32>,
    edge_length: Vec<f32>,
    edge_start_heading: Vec<f32>,
    edge_end_heading: Vec<f32>,
    edge_net_turn: Vec<f32>,
    edge_abs_turn: Vec<f32>,
    edge_flags: Vec<u8>,
    edge_highway: Vec<u8>,
    edge_tile_id: Vec<u32>,
    edge_names: Vec<String>,

    edge_pt_offsets: Vec<i32>,
    pts_x: Vec<f32>,
    pts_y: Vec<f32>,
    pts_s: Vec<f32>,
    pts_heading: Vec<f32>,

    // Restriction tracking ONLY for ways/via nodes that participate in raw restrictions
    restricted_from_ways: FxHashSet<i64>,
    restricted_to_ways: FxHashSet<i64>,
    restricted_via_nodes: FxHashSet<i64>,
    /// `(from_way_id, via_osm_node_id)` -> directed edge IDs entering `via` along `from_way`
    from_way_edges: FxHashMap<(i64, i64), Vec<i32>>,
    /// `(to_way_id, via_osm_node_id)` -> directed edge IDs leaving `via` along `to_way`
    to_way_edges: FxHashMap<(i64, i64), Vec<i32>>,
}

impl GraphBuilder {
    pub fn new(
        node_table_len: usize,
        origin_lat: f64,
        origin_lon: f64,
        tile_deg: f64,
        raw_restrictions: &[RawRestriction],
    ) -> Self {
        let mut restricted_from_ways = FxHashSet::default();
        let mut restricted_to_ways = FxHashSet::default();
        let mut restricted_via_nodes = FxHashSet::default();
        for r in raw_restrictions {
            restricted_from_ways.insert(r.from_way_id);
            restricted_to_ways.insert(r.to_way_id);
            restricted_via_nodes.insert(r.via_node_id);
        }

        Self {
            origin_lat,
            origin_lon,
            cos_origin_lat: origin_lat.to_radians().cos(),
            tile_deg,
            node_to_junction: vec![-1_i32; node_table_len],
            node_x: Vec::new(),
            node_y: Vec::new(),
            node_lat: Vec::new(),
            node_lon: Vec::new(),
            min_lat: f64::INFINITY,
            min_lon: f64::INFINITY,
            max_lat: f64::NEG_INFINITY,
            max_lon: f64::NEG_INFINITY,
            edge_u: Vec::new(),
            edge_v: Vec::new(),
            edge_rev: Vec::new(),
            edge_length: Vec::new(),
            edge_start_heading: Vec::new(),
            edge_end_heading: Vec::new(),
            edge_net_turn: Vec::new(),
            edge_abs_turn: Vec::new(),
            edge_flags: Vec::new(),
            edge_highway: Vec::new(),
            edge_tile_id: Vec::new(),
            edge_names: Vec::new(),
            edge_pt_offsets: vec![0_i32],
            pts_x: Vec::new(),
            pts_y: Vec::new(),
            pts_s: Vec::new(),
            pts_heading: Vec::new(),
            restricted_from_ways,
            restricted_to_ways,
            restricted_via_nodes,
            from_way_edges: FxHashMap::default(),
            to_way_edges: FxHashMap::default(),
        }
    }

    #[inline]
    fn get_or_insert_junction(&mut self, table_idx: usize, nodes: &NodeTable) -> Result<i32> {
        let existing = self.node_to_junction[table_idx];
        if existing >= 0 {
            return Ok(existing);
        }
        let next_id = i32::try_from(self.node_x.len())
            .context("number of junction nodes exceeds i32::MAX")?;
        let (lat, lon) = nodes.coord_deg(table_idx);
        let (x, y) = latlon_to_enu(
            lat,
            lon,
            self.origin_lat,
            self.origin_lon,
            self.cos_origin_lat,
        );
        self.node_to_junction[table_idx] = next_id;
        self.node_x.push(x as f32);
        self.node_y.push(y as f32);
        self.node_lat.push(lat as f32);
        self.node_lon.push(lon as f32);
        self.min_lat = self.min_lat.min(lat);
        self.min_lon = self.min_lon.min(lon);
        self.max_lat = self.max_lat.max(lat);
        self.max_lon = self.max_lon.max(lon);
        Ok(next_id)
    }

    fn push_directed_edge(
        &mut self,
        u: i32,
        v: i32,
        poly: ResampledPolyline,
        flags: u8,
        highway: u8,
        tile_id: u32,
        name: String,
    ) -> Result<i32> {
        let eid = i32::try_from(self.edge_u.len())
            .context("number of directed edges exceeds i32::MAX")?;
        let next_pt_off = i32::try_from(self.pts_x.len() + poly.x.len())
            .context("total polyline points exceed i32::MAX")?;

        self.edge_u.push(u);
        self.edge_v.push(v);
        self.edge_rev.push(-1);
        self.edge_length.push(poly.length);
        self.edge_start_heading.push(poly.start_heading);
        self.edge_end_heading.push(poly.end_heading);
        self.edge_net_turn.push(poly.net_turn);
        self.edge_abs_turn.push(poly.abs_turn);
        self.edge_flags.push(flags);
        self.edge_highway.push(highway);
        self.edge_tile_id.push(tile_id);
        self.edge_names.push(name);

        self.pts_x.extend_from_slice(&poly.x);
        self.pts_y.extend_from_slice(&poly.y);
        self.pts_s.extend_from_slice(&poly.s);
        self.pts_heading.extend_from_slice(&poly.heading);
        self.edge_pt_offsets.push(next_pt_off);

        Ok(eid)
    }

    pub fn add_precomputed_way(&mut self, way: PrecomputedWay, nodes: &NodeTable) -> Result<()> {
        let track_from = self.restricted_from_ways.contains(&way.way_id);
        let track_to = self.restricted_to_ways.contains(&way.way_id);

        for chain in way.chains {
            let u_idx = self.get_or_insert_junction(chain.u_table_idx, nodes)?;
            let v_idx = self.get_or_insert_junction(chain.v_table_idx, nodes)?;
            let u_osm = nodes.ids[chain.u_table_idx];
            let v_osm = nodes.ids[chain.v_table_idx];

            let mut fwd_id: i32 = -1;
            let mut rev_id: i32 = -1;

            if let Some(fwd_poly) = chain.fwd {
                let eid = self.push_directed_edge(
                    u_idx,
                    v_idx,
                    fwd_poly,
                    way.flags,
                    way.highway,
                    chain.tile_id,
                    way.name.clone(),
                )?;
                fwd_id = eid;
                if track_from && self.restricted_via_nodes.contains(&v_osm) {
                    self.from_way_edges
                        .entry((way.way_id, v_osm))
                        .or_default()
                        .push(eid);
                }
                if track_to && self.restricted_via_nodes.contains(&u_osm) {
                    self.to_way_edges
                        .entry((way.way_id, u_osm))
                        .or_default()
                        .push(eid);
                }
            }

            if let Some(rev_poly) = chain.rev {
                let eid = self.push_directed_edge(
                    v_idx,
                    u_idx,
                    rev_poly,
                    way.flags,
                    way.highway,
                    chain.tile_id,
                    way.name.clone(),
                )?;
                rev_id = eid;
                if track_from && self.restricted_via_nodes.contains(&u_osm) {
                    self.from_way_edges
                        .entry((way.way_id, u_osm))
                        .or_default()
                        .push(eid);
                }
                if track_to && self.restricted_via_nodes.contains(&v_osm) {
                    self.to_way_edges
                        .entry((way.way_id, v_osm))
                        .or_default()
                        .push(eid);
                }
            }

            if fwd_id >= 0 && rev_id >= 0 {
                self.edge_rev[fwd_id as usize] = rev_id;
                self.edge_rev[rev_id as usize] = fwd_id;
            }
        }
        Ok(())
    }

    /// Finalize CSR arrays, resolve turn restrictions, and build `CompiledGraph`.
    pub fn finish(
        self,
        name: String,
        raw_restrictions: &[RawRestriction],
    ) -> Result<CompiledGraph> {
        let num_nodes = self.node_x.len();
        let num_edges = self.edge_u.len();
        let num_pts = self.pts_x.len();

        if num_edges == 0 || num_nodes == 0 {
            bail!("compiled road graph for '{name}' has zero drivable edges");
        }

        // Build outgoing CSR in O(N + E) via counting sort
        let mut out_deg = vec![0_i32; num_nodes];
        for &u in &self.edge_u {
            out_deg[u as usize] += 1;
        }
        let mut node_out_offsets = vec![0_i32; num_nodes + 1];
        for i in 0..num_nodes {
            node_out_offsets[i + 1] = node_out_offsets[i] + out_deg[i];
        }
        let mut out_cursor = node_out_offsets[..num_nodes].to_vec();
        let mut node_out_edges = vec![0_i32; num_edges];
        for (eid, &u) in self.edge_u.iter().enumerate() {
            let slot = out_cursor[u as usize] as usize;
            node_out_edges[slot] = eid as i32;
            out_cursor[u as usize] += 1;
        }

        // Build incoming CSR in O(N + E) via counting sort
        let mut in_deg = vec![0_i32; num_nodes];
        for &v in &self.edge_v {
            in_deg[v as usize] += 1;
        }
        let mut node_in_offsets = vec![0_i32; num_nodes + 1];
        for i in 0..num_nodes {
            node_in_offsets[i + 1] = node_in_offsets[i] + in_deg[i];
        }
        let mut in_cursor = node_in_offsets[..num_nodes].to_vec();
        let mut node_in_edges = vec![0_i32; num_edges];
        for (eid, &v) in self.edge_v.iter().enumerate() {
            let slot = in_cursor[v as usize] as usize;
            node_in_edges[slot] = eid as i32;
            in_cursor[v as usize] += 1;
        }

        // Resolve turn restrictions onto directed edge pairs `(from_edge_id, to_edge_id, kind)`
        let mut resolved: Vec<(i32, i32, u8)> = Vec::new();
        for r in raw_restrictions {
            let Some(from_list) = self.from_way_edges.get(&(r.from_way_id, r.via_node_id)) else {
                continue;
            };
            let Some(to_list) = self.to_way_edges.get(&(r.to_way_id, r.via_node_id)) else {
                continue;
            };
            for &fe in from_list {
                for &te in to_list {
                    if fe == te {
                        continue;
                    }
                    // Verify topological continuity at the via junction
                    if self.edge_v[fe as usize] != self.edge_u[te as usize] {
                        continue;
                    }
                    // For same-way U-turn restrictions (e.g., unsplit two-way street with no_u_turn),
                    // restrict only the true U-turn pair (edge -> its reverse), not straight-through!
                    if r.from_way_id == r.to_way_id && r.is_u_turn {
                        if self.edge_rev[fe as usize] != te
                            && !(from_list.len() == 1 && to_list.len() == 1)
                        {
                            continue;
                        }
                    }
                    resolved.push((fe, te, r.kind));
                }
            }
        }
        resolved.sort_unstable();
        resolved.dedup();

        let num_restrictions = resolved.len();
        let mut restrictions_from = Vec::with_capacity(num_restrictions);
        let mut restrictions_to = Vec::with_capacity(num_restrictions);
        let mut restrictions_kind = Vec::with_capacity(num_restrictions);
        for (fe, te, kind) in resolved {
            restrictions_from.push(fe);
            restrictions_to.push(te);
            restrictions_kind.push(kind);
        }

        // Compute summary statistics matching RoadGraph.summary()
        let mut oneway_m = 0.0_f64;
        let mut twoway_m = 0.0_f64;
        let mut roundabout_edges = 0_usize;
        let mut tunnel_edges = 0_usize;

        for e in 0..num_edges {
            let len = self.edge_length[e] as f64;
            if self.edge_rev[e] < 0 {
                oneway_m += len;
            } else {
                twoway_m += len;
            }
            let fl = self.edge_flags[e];
            if (fl & FLAG_ROUNDABOUT) != 0 {
                roundabout_edges += 1;
            }
            if (fl & FLAG_TUNNEL) != 0 {
                tunnel_edges += 1;
            }
        }

        let total_road_km = (((oneway_m + 0.5 * twoway_m) / 1000.0) * 100.0).round() / 100.0;
        let bbox = [self.min_lat, self.min_lon, self.max_lat, self.max_lon];
        let radius_km = (bbox_radius_km(bbox, self.origin_lat) * 100.0).round() / 100.0;

        let manifest = Manifest {
            name,
            origin_lat: self.origin_lat,
            origin_lon: self.origin_lon,
            bbox,
            radius_km,
            tile_deg: self.tile_deg,
            num_nodes,
            num_edges,
            num_pts,
            num_restrictions,
            total_road_km,
            roundabout_edges,
            tunnel_edges,
        };

        Ok(CompiledGraph {
            manifest,
            node_x: self.node_x,
            node_y: self.node_y,
            node_lat: self.node_lat,
            node_lon: self.node_lon,
            node_out_offsets,
            node_out_edges,
            node_in_offsets,
            node_in_edges,
            edge_u: self.edge_u,
            edge_v: self.edge_v,
            edge_rev: self.edge_rev,
            edge_length: self.edge_length,
            edge_start_heading: self.edge_start_heading,
            edge_end_heading: self.edge_end_heading,
            edge_net_turn: self.edge_net_turn,
            edge_abs_turn: self.edge_abs_turn,
            edge_flags: self.edge_flags,
            edge_highway: self.edge_highway,
            edge_tile_id: self.edge_tile_id,
            edge_names: self.edge_names,
            edge_pt_offsets: self.edge_pt_offsets,
            pts_x: self.pts_x,
            pts_y: self.pts_y,
            pts_s: self.pts_s,
            pts_heading: self.pts_heading,
            restrictions_from,
            restrictions_to,
            restrictions_kind,
        })
    }
}

fn write_f32_le(path: &Path, data: &[f32]) -> Result<()> {
    let f = File::create(path).with_context(|| format!("creating {}", path.display()))?;
    let mut w = BufWriter::with_capacity(256 * 1024, f);
    for &v in data {
        w.write_all(&v.to_le_bytes())?;
    }
    w.flush()?;
    Ok(())
}

fn write_i32_le(path: &Path, data: &[i32]) -> Result<()> {
    let f = File::create(path).with_context(|| format!("creating {}", path.display()))?;
    let mut w = BufWriter::with_capacity(256 * 1024, f);
    for &v in data {
        w.write_all(&v.to_le_bytes())?;
    }
    w.flush()?;
    Ok(())
}

fn write_u32_le(path: &Path, data: &[u32]) -> Result<()> {
    let f = File::create(path).with_context(|| format!("creating {}", path.display()))?;
    let mut w = BufWriter::with_capacity(256 * 1024, f);
    for &v in data {
        w.write_all(&v.to_le_bytes())?;
    }
    w.flush()?;
    Ok(())
}

fn write_u8(path: &Path, data: &[u8]) -> Result<()> {
    let f = File::create(path).with_context(|| format!("creating {}", path.display()))?;
    let mut w = BufWriter::with_capacity(256 * 1024, f);
    w.write_all(data)?;
    w.flush()?;
    Ok(())
}

/// Write compiled shard binary arrays, `manifest.json`, and `edge_names.txt` to `out_dir`.
pub fn write_shard(graph: &CompiledGraph, out_dir: &Path) -> Result<()> {
    fs::create_dir_all(out_dir)
        .with_context(|| format!("creating output directory {}", out_dir.display()))?;

    // Manifest
    let manifest_json = serde_json::to_string_pretty(&graph.manifest)?;
    fs::write(out_dir.join("manifest.json"), manifest_json)?;

    // Nodes
    write_f32_le(&out_dir.join("node_x.f32"), &graph.node_x)?;
    write_f32_le(&out_dir.join("node_y.f32"), &graph.node_y)?;
    write_f32_le(&out_dir.join("node_lat.f32"), &graph.node_lat)?;
    write_f32_le(&out_dir.join("node_lon.f32"), &graph.node_lon)?;

    // CSR adjacency
    write_i32_le(&out_dir.join("node_out_offsets.i32"), &graph.node_out_offsets)?;
    write_i32_le(&out_dir.join("node_out_edges.i32"), &graph.node_out_edges)?;
    write_i32_le(&out_dir.join("node_in_offsets.i32"), &graph.node_in_offsets)?;
    write_i32_le(&out_dir.join("node_in_edges.i32"), &graph.node_in_edges)?;

    // Edges
    write_i32_le(&out_dir.join("edge_u.i32"), &graph.edge_u)?;
    write_i32_le(&out_dir.join("edge_v.i32"), &graph.edge_v)?;
    write_i32_le(&out_dir.join("edge_rev.i32"), &graph.edge_rev)?;
    write_f32_le(&out_dir.join("edge_length.f32"), &graph.edge_length)?;
    write_f32_le(
        &out_dir.join("edge_start_heading.f32"),
        &graph.edge_start_heading,
    )?;
    write_f32_le(
        &out_dir.join("edge_end_heading.f32"),
        &graph.edge_end_heading,
    )?;
    write_f32_le(&out_dir.join("edge_net_turn.f32"), &graph.edge_net_turn)?;
    write_f32_le(&out_dir.join("edge_abs_turn.f32"), &graph.edge_abs_turn)?;
    write_u8(&out_dir.join("edge_flags.u8"), &graph.edge_flags)?;
    write_u8(&out_dir.join("edge_highway.u8"), &graph.edge_highway)?;
    write_u32_le(&out_dir.join("edge_tile_id.u32"), &graph.edge_tile_id)?;

    // Polyline points
    write_i32_le(&out_dir.join("edge_pt_offsets.i32"), &graph.edge_pt_offsets)?;
    write_f32_le(&out_dir.join("pts_x.f32"), &graph.pts_x)?;
    write_f32_le(&out_dir.join("pts_y.f32"), &graph.pts_y)?;
    write_f32_le(&out_dir.join("pts_s.f32"), &graph.pts_s)?;
    write_f32_le(&out_dir.join("pts_heading.f32"), &graph.pts_heading)?;

    // Turn restrictions
    write_i32_le(
        &out_dir.join("restrictions_from.i32"),
        &graph.restrictions_from,
    )?;
    write_i32_le(&out_dir.join("restrictions_to.i32"), &graph.restrictions_to)?;
    write_u8(
        &out_dir.join("restrictions_kind.u8"),
        &graph.restrictions_kind,
    )?;

    // Street names: strictly num_edges UTF-8 lines delimited by '\n'
    let names_path = out_dir.join("edge_names.txt");
    let f = File::create(&names_path)?;
    let mut w = BufWriter::with_capacity(256 * 1024, f);
    for nm in &graph.edge_names {
        w.write_all(nm.as_bytes())?;
        w.write_all(b"\n")?;
    }
    w.flush()?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::osm::{
        parse_drivable_way, RESTRICTION_FORBIDDEN, RESTRICTION_MANDATORY,
    };

    fn make_test_node_table(entries: &[(i64, u8, Option<(f64, f64)>)]) -> NodeTable {
        let mut rc = FxHashMap::default();
        for &(id, cnt, _) in entries {
            rc.insert(id, cnt);
        }
        let mut tbl = NodeTable::from_ref_counts(rc);
        for &(id, _, coord) in entries {
            if let Some((lat, lon)) = coord {
                let idx = tbl.lookup_idx(id).unwrap();
                tbl.set_coord(
                    idx,
                    (lat * 1e7).round() as i32,
                    (lon * 1e7).round() as i32,
                );
            }
        }
        tbl
    }

    #[test]
    fn test_never_bridge_across_missing_node() {
        // Way: 1 -> 2 -> 3 (MISSING!) -> 4 -> 5
        // Must emit chains [1, 2] and [4, 5] and NEVER bridge 2 -> 4!
        let tbl = make_test_node_table(&[
            (1, 2, Some((49.6000, 6.1000))),
            (2, 1, Some((49.6000, 6.1010))),
            (3, 1, None), // missing coordinates!
            (4, 1, Some((49.6000, 6.1030))),
            (5, 2, Some((49.6000, 6.1040))),
        ]);
        let chains = split_way_into_chains(&[1, 2, 3, 4, 5], &tbl);
        assert_eq!(chains.len(), 2, "must split into 2 disconnected chains");
        let ids0: Vec<i64> = chains[0].iter().map(|&i| tbl.ids[i]).collect();
        let ids1: Vec<i64> = chains[1].iter().map(|&i| tbl.ids[i]).collect();
        assert_eq!(ids0, vec![1, 2]);
        assert_eq!(ids1, vec![4, 5]);

        // Also test node completely absent from NodeTable
        let chains2 = split_way_into_chains(&[1, 2, 999, 4, 5], &tbl);
        assert_eq!(chains2.len(), 2);

        // Isolated valid node between two missing nodes must be dropped
        let chains3 = split_way_into_chains(&[3, 2, 999, 4, 5], &tbl);
        assert_eq!(chains3.len(), 1);
        let ids_only: Vec<i64> = chains3[0].iter().map(|&i| tbl.ids[i]).collect();
        assert_eq!(ids_only, vec![4, 5]);
    }

    #[test]
    fn test_csr_and_turn_restriction_resolution() {
        // T-intersection at node 2:
        // Way 100 (two-way): 1 -> 2 (East)
        // Way 200 (two-way): 2 -> 3 (North)
        // Way 300 (two-way): 2 -> 4 (East)
        // Restrictions:
        //   no_left_turn: from=100, via=2, to=200 (FORBIDDEN = 1)
        //   only_straight_on: from=100, via=2, to=300 (MANDATORY = 2)
        let tbl = make_test_node_table(&[
            (1, 2, Some((49.6000, 6.1000))),
            (2, 2, Some((49.6000, 6.1010))),
            (3, 2, Some((49.6010, 6.1010))),
            (4, 2, Some((49.6000, 6.1020))),
        ]);

        let raw_restrictions = vec![
            RawRestriction {
                from_way_id: 100,
                via_node_id: 2,
                to_way_id: 200,
                kind: RESTRICTION_FORBIDDEN,
                is_u_turn: false,
            },
            RawRestriction {
                from_way_id: 100,
                via_node_id: 2,
                to_way_id: 300,
                kind: RESTRICTION_MANDATORY,
                is_u_turn: false,
            },
        ];

        let (orig_lat, orig_lon) = tbl.compute_origin(None).unwrap();
        let cos_lat = orig_lat.to_radians().cos();
        let mut gb = GraphBuilder::new(tbl.len(), orig_lat, orig_lon, 0.025, &raw_restrictions);

        for (wid, refs, nm) in [
            (100, vec![1, 2], "Main St"),
            (200, vec![2, 3], "North Ave"),
            (300, vec![2, 4], "Main St East"),
        ] {
            let info = parse_drivable_way([("highway", "primary"), ("name", nm)]).unwrap();
            let pw = precompute_way_chains(
                wid, &refs, info, &tbl, None, orig_lat, orig_lon, cos_lat, 0.025, 5.0,
            )
            .unwrap();
            gb.add_precomputed_way(pw, &tbl).unwrap();
        }

        let g = gb.finish("Test".to_string(), &raw_restrictions).unwrap();
        assert_eq!(g.manifest.num_nodes, 4);
        assert_eq!(g.manifest.num_edges, 6); // 3 two-way chains = 6 directed edges
        assert_eq!(g.manifest.num_restrictions, 2);

        // Verify outgoing and incoming CSR invariants
        assert_eq!(g.node_out_offsets.len(), g.manifest.num_nodes + 1);
        assert_eq!(g.node_in_offsets.len(), g.manifest.num_nodes + 1);
        assert_eq!(*g.node_out_offsets.last().unwrap() as usize, g.manifest.num_edges);
        assert_eq!(*g.node_in_offsets.last().unwrap() as usize, g.manifest.num_edges);

        for u in 0..g.manifest.num_nodes {
            let a = g.node_out_offsets[u] as usize;
            let b = g.node_out_offsets[u + 1] as usize;
            for &eid in &g.node_out_edges[a..b] {
                assert_eq!(g.edge_u[eid as usize] as usize, u);
            }
            let ia = g.node_in_offsets[u] as usize;
            let ib = g.node_in_offsets[u + 1] as usize;
            for &eid in &g.node_in_edges[ia..ib] {
                assert_eq!(g.edge_v[eid as usize] as usize, u);
            }
        }

        // Verify restrictions point from 1->2 edge (eid=0) to 2->3 (eid=2, FORBIDDEN) and 2->4 (eid=4, MANDATORY)
        assert_eq!(g.restrictions_from, vec![0, 0]);
        assert_eq!(g.restrictions_to, vec![2, 4]);
        assert_eq!(
            g.restrictions_kind,
            vec![RESTRICTION_FORBIDDEN, RESTRICTION_MANDATORY]
        );
        for i in 0..g.manifest.num_restrictions {
            let fe = g.restrictions_from[i] as usize;
            let te = g.restrictions_to[i] as usize;
            assert_eq!(g.edge_v[fe], g.edge_u[te]);
        }

        // Verify edge endpoints match node coordinates
        for e in 0..g.manifest.num_edges {
            let p0 = g.edge_pt_offsets[e] as usize;
            let p1 = g.edge_pt_offsets[e + 1] as usize - 1;
            let u = g.edge_u[e] as usize;
            let v = g.edge_v[e] as usize;
            assert!((g.pts_x[p0] - g.node_x[u]).abs() < 1e-4);
            assert!((g.pts_y[p0] - g.node_y[u]).abs() < 1e-4);
            assert!((g.pts_x[p1] - g.node_x[v]).abs() < 1e-4);
            assert!((g.pts_y[p1] - g.node_y[v]).abs() < 1e-4);
        }
    }
}
