use driftgeist_compile::geo::BBox;
use driftgeist_compile::graph::{precompute_way_chains, write_shard, GraphBuilder, Manifest, NodeTable};
use driftgeist_compile::osm::{
    highway_code, parse_drivable_way, RawRestriction, FLAG_BRIDGE, FLAG_CIRCULAR,
    FLAG_MOTORWAY_OR_TRUNK, FLAG_ONEWAY, FLAG_ROUNDABOUT, FLAG_TUNNEL, RESTRICTION_FORBIDDEN,
    RESTRICTION_MANDATORY,
};
use rustc_hash::FxHashMap;
use std::fs;

fn read_f32_le(path: &std::path::Path) -> Vec<f32> {
    let bytes = fs::read(path).unwrap();
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn read_i32_le(path: &std::path::Path) -> Vec<i32> {
    let bytes = fs::read(path).unwrap();
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn read_u32_le(path: &std::path::Path) -> Vec<u32> {
    let bytes = fs::read(path).unwrap();
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn test_all_14_highway_codes() {
    let expected = [
        ("motorway", 0),
        ("trunk", 1),
        ("primary", 2),
        ("secondary", 3),
        ("tertiary", 4),
        ("unclassified", 5),
        ("residential", 6),
        ("living_street", 7),
        ("service", 8),
        ("motorway_link", 9),
        ("trunk_link", 10),
        ("primary_link", 11),
        ("secondary_link", 12),
        ("tertiary_link", 13),
    ];
    for (name, code) in expected {
        assert_eq!(highway_code(name), Some(code), "mismatch for {name}");
    }
    assert_eq!(highway_code("footway"), None);
    assert_eq!(highway_code("cycleway"), None);
    assert_eq!(highway_code("track"), None);
}

#[test]
fn test_shard_binary_roundtrip_and_legality_invariants() {
    // Build a synthetic mini road network exercising:
    // - Way 10: unsplit two-way residential street 1 -> 2 -> 3 with a no_u_turn at via=2
    // - Way 20: junction=circular (MUST produce 2 directed edges — NOT forced one-way!)
    // - Way 30: junction=roundabout (MUST produce 1 directed edge — forced one-way!)
    // - Way 40: motorway with tunnel=yes & bridge=yes & missing node 999 in middle (MUST NOT bridge!)
    // - Way 50: outside bbox (when bbox is tested)
    let mut rc = FxHashMap::default();
    for (id, cnt) in [
        (1, 2),
        (2, 2),
        (3, 2),
        (4, 2),
        (5, 2),
        (6, 2),
        (7, 2),
        (8, 2),
        (9, 2),
        (10, 2),
        (11, 2),
        (12, 2),
        (999, 1), // intentionally left without coords!
    ] {
        rc.insert(id, cnt);
    }
    let mut tbl = NodeTable::from_ref_counts(rc);
    let coords: [(i64, f64, f64); 12] = [
        (1, 49.6000, 6.1000),
        (2, 49.6000, 6.1010),
        (3, 49.6000, 6.1020),
        (4, 49.6010, 6.1010),
        (5, 49.6020, 6.1010),
        (6, 49.6020, 6.1020),
        (7, 49.6030, 6.1020),
        (8, 49.6040, 6.1020),
        (9, 49.6040, 6.1030),
        (10, 49.6040, 6.1050),
        (11, 49.6040, 6.1060),
        (12, 50.5000, 7.5000),
    ];
    for (id, lat, lon) in coords {
        let idx = tbl.lookup_idx(id).unwrap();
        tbl.set_coord(idx, (lat * 1e7).round() as i32, (lon * 1e7).round() as i32);
    }

    let raw_restrictions = vec![
        // Same-way no_u_turn at via=2 on unsplit way 10: must restrict only U-turns (e -> rev(e)), NOT straight 1->2->3!
        RawRestriction {
            from_way_id: 10,
            via_node_id: 2,
            to_way_id: 10,
            kind: RESTRICTION_FORBIDDEN,
            is_u_turn: true,
        },
        // Mandatory turn from way 10 onto way 20 at node 2
        RawRestriction {
            from_way_id: 10,
            via_node_id: 2,
            to_way_id: 20,
            kind: RESTRICTION_MANDATORY,
            is_u_turn: false,
        },
    ];

    let bbox = BBox::new(49.59, 6.09, 49.61, 6.12).unwrap();
    let (orig_lat, orig_lon) = tbl.compute_origin(Some(bbox)).unwrap();
    let cos_lat = orig_lat.to_radians().cos();
    let mut gb = GraphBuilder::new(tbl.len(), orig_lat, orig_lon, 0.025, &raw_restrictions);

    let ways: Vec<(i64, Vec<i64>, Vec<(&str, &str)>)> = vec![
        (10, vec![1, 2, 3], vec![("highway", "residential"), ("name", "Main St")]),
        (
            20,
            vec![2, 4, 5],
            vec![("highway", "secondary"), ("junction", "circular"), ("name", "Circular Plaza")],
        ),
        (
            30,
            vec![5, 6, 7],
            vec![("highway", "primary"), ("junction", "roundabout"), ("name", "Roundabout")],
        ),
        (
            40,
            vec![8, 9, 999, 10, 11],
            vec![
                ("highway", "motorway"),
                ("tunnel", "yes"),
                ("bridge", "viaduct"),
                ("ref", "A1"),
            ],
        ),
        // Way 50 lies completely outside bbox -> must be filtered out!
        (50, vec![12, 12], vec![("highway", "primary"), ("name", "Far Away")]),
    ];

    for (wid, refs, tags) in ways {
        let info = parse_drivable_way(tags).unwrap();
        if let Some(pw) = precompute_way_chains(
            wid,
            &refs,
            info,
            &tbl,
            Some(bbox),
            orig_lat,
            orig_lon,
            cos_lat,
            0.025,
            5.0,
        ) {
            gb.add_precomputed_way(pw, &tbl).unwrap();
        }
    }

    let graph = gb.finish("Mini Lux".to_string(), &raw_restrictions).unwrap();
    let m = &graph.manifest;

    // Count expected directed edges:
    // Way 10: 2 chains (1-2, 2-3), two-way -> 4 edges
    // Way 20: 2 chains (2-4, 4-5), circular two-way -> 4 edges
    // Way 30: 2 chains (5-6, 6-7), roundabout one-way -> 2 edges
    // Way 40: 2 chains (8-9, 10-11) broken at missing 999 (NO 9-10 bridge!), motorway one-way -> 2 edges
    // Total: 12 directed edges!
    assert_eq!(m.num_edges, 12, "expected 12 directed edges");
    assert_eq!(m.roundabout_edges, 2);
    assert_eq!(m.tunnel_edges, 2);

    // Check flags on circular vs roundabout vs motorway
    let mut circular_cnt = 0;
    let mut rb_cnt = 0;
    let mut mw_tun_br_cnt = 0;
    for e in 0..m.num_edges {
        let f = graph.edge_flags[e];
        if (f & FLAG_CIRCULAR) != 0 {
            assert_eq!(f & FLAG_ONEWAY, 0, "circular edge must not be forced oneway");
            assert!(graph.edge_rev[e] >= 0);
            circular_cnt += 1;
        }
        if (f & FLAG_ROUNDABOUT) != 0 {
            assert_eq!(f & FLAG_ONEWAY, FLAG_ONEWAY);
            assert_eq!(graph.edge_rev[e], -1);
            rb_cnt += 1;
        }
        if (f & FLAG_MOTORWAY_OR_TRUNK) != 0 {
            assert_eq!(f & FLAG_TUNNEL, FLAG_TUNNEL);
            assert_eq!(f & FLAG_BRIDGE, FLAG_BRIDGE);
            assert_eq!(f & FLAG_ONEWAY, FLAG_ONEWAY);
            mw_tun_br_cnt += 1;
        }
    }
    assert_eq!(circular_cnt, 4);
    assert_eq!(rb_cnt, 2);
    assert_eq!(mw_tun_br_cnt, 2);

    // Verify no_u_turn on unsplit way 10 only created U-turns (fe -> rev(fe)), NEVER straight-through!
    let mut u_turn_count = 0;
    let mut mandatory_count = 0;
    for i in 0..m.num_restrictions {
        let fe = graph.restrictions_from[i] as usize;
        let te = graph.restrictions_to[i] as usize;
        let k = graph.restrictions_kind[i];
        assert_eq!(graph.edge_v[fe], graph.edge_u[te]);
        if k == RESTRICTION_FORBIDDEN {
            assert_eq!(
                graph.edge_rev[fe] as usize, te,
                "same-way no_u_turn must only forbid true U-turn, not straight-through"
            );
            u_turn_count += 1;
        } else if k == RESTRICTION_MANDATORY {
            mandatory_count += 1;
        }
    }
    assert_eq!(u_turn_count, 2); // 1->2 => 2->1, and 3->2 => 2->3
    assert_eq!(mandatory_count, 2); // both directions of way 10 entering node 2 -> edge 2->4 of way 20

    // Write shard to temp directory and verify all 29 output files byte-for-byte
    let tmp_dir = std::env::temp_dir().join(format!(
        "driftgeist_compile_test_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_dir);
    write_shard(&graph, &tmp_dir).unwrap();

    let manifest_back: Manifest =
        serde_json::from_str(&fs::read_to_string(tmp_dir.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(manifest_back.name, "Mini Lux");
    assert_eq!(manifest_back.num_nodes, m.num_nodes);
    assert_eq!(manifest_back.num_edges, m.num_edges);
    assert_eq!(manifest_back.num_pts, m.num_pts);
    assert_eq!(manifest_back.num_restrictions, m.num_restrictions);

    assert_eq!(read_f32_le(&tmp_dir.join("node_x.f32")), graph.node_x);
    assert_eq!(read_f32_le(&tmp_dir.join("node_y.f32")), graph.node_y);
    assert_eq!(read_f32_le(&tmp_dir.join("node_lat.f32")), graph.node_lat);
    assert_eq!(read_f32_le(&tmp_dir.join("node_lon.f32")), graph.node_lon);

    assert_eq!(read_i32_le(&tmp_dir.join("node_out_offsets.i32")), graph.node_out_offsets);
    assert_eq!(read_i32_le(&tmp_dir.join("node_out_edges.i32")), graph.node_out_edges);
    assert_eq!(read_i32_le(&tmp_dir.join("node_in_offsets.i32")), graph.node_in_offsets);
    assert_eq!(read_i32_le(&tmp_dir.join("node_in_edges.i32")), graph.node_in_edges);

    assert_eq!(read_i32_le(&tmp_dir.join("edge_u.i32")), graph.edge_u);
    assert_eq!(read_i32_le(&tmp_dir.join("edge_v.i32")), graph.edge_v);
    assert_eq!(read_i32_le(&tmp_dir.join("edge_rev.i32")), graph.edge_rev);
    assert_eq!(read_f32_le(&tmp_dir.join("edge_length.f32")), graph.edge_length);
    assert_eq!(
        read_f32_le(&tmp_dir.join("edge_start_heading.f32")),
        graph.edge_start_heading
    );
    assert_eq!(
        read_f32_le(&tmp_dir.join("edge_end_heading.f32")),
        graph.edge_end_heading
    );
    assert_eq!(read_f32_le(&tmp_dir.join("edge_net_turn.f32")), graph.edge_net_turn);
    assert_eq!(read_f32_le(&tmp_dir.join("edge_abs_turn.f32")), graph.edge_abs_turn);
    assert_eq!(fs::read(tmp_dir.join("edge_flags.u8")).unwrap(), graph.edge_flags);
    assert_eq!(fs::read(tmp_dir.join("edge_highway.u8")).unwrap(), graph.edge_highway);
    assert_eq!(read_u32_le(&tmp_dir.join("edge_tile_id.u32")), graph.edge_tile_id);

    assert_eq!(read_i32_le(&tmp_dir.join("edge_pt_offsets.i32")), graph.edge_pt_offsets);
    assert_eq!(read_f32_le(&tmp_dir.join("pts_x.f32")), graph.pts_x);
    assert_eq!(read_f32_le(&tmp_dir.join("pts_y.f32")), graph.pts_y);
    assert_eq!(read_f32_le(&tmp_dir.join("pts_s.f32")), graph.pts_s);
    assert_eq!(read_f32_le(&tmp_dir.join("pts_heading.f32")), graph.pts_heading);

    assert_eq!(read_i32_le(&tmp_dir.join("restrictions_from.i32")), graph.restrictions_from);
    assert_eq!(read_i32_le(&tmp_dir.join("restrictions_to.i32")), graph.restrictions_to);
    assert_eq!(
        fs::read(tmp_dir.join("restrictions_kind.u8")).unwrap(),
        graph.restrictions_kind
    );

    let names_raw = fs::read_to_string(tmp_dir.join("edge_names.txt")).unwrap();
    let names_lines: Vec<&str> = names_raw.lines().collect();
    assert_eq!(names_lines.len(), m.num_edges);
    assert_eq!(names_lines, graph.edge_names);

    fs::remove_dir_all(&tmp_dir).unwrap();
}
