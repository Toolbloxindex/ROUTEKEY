pub const FLAG_ROUNDABOUT: u8 = 1 << 0;
pub const FLAG_TUNNEL: u8 = 1 << 1;
pub const FLAG_BRIDGE: u8 = 1 << 2;
pub const FLAG_ONEWAY: u8 = 1 << 3;
pub const FLAG_CIRCULAR: u8 = 1 << 4;
pub const FLAG_MOTORWAY_OR_TRUNK: u8 = 1 << 5;

pub const RESTRICTION_FORBIDDEN: u8 = 1;
pub const RESTRICTION_MANDATORY: u8 = 2;

/// Map OSM `highway` tag value to compact `u8` class code (`0..=13`).
#[inline]
pub fn highway_code(val: &str) -> Option<u8> {
    match val {
        "motorway" => Some(0),
        "trunk" => Some(1),
        "primary" => Some(2),
        "secondary" => Some(3),
        "tertiary" => Some(4),
        "unclassified" => Some(5),
        "residential" => Some(6),
        "living_street" => Some(7),
        "service" => Some(8),
        "motorway_link" => Some(9),
        "trunk_link" => Some(10),
        "primary_link" => Some(11),
        "secondary_link" => Some(12),
        "tertiary_link" => Some(13),
        _ => None,
    }
}

#[inline]
fn is_skipped_service_subtype(val: &str) -> bool {
    val.eq_ignore_ascii_case("parking_aisle")
        || val.eq_ignore_ascii_case("driveway")
        || val.eq_ignore_ascii_case("emergency_access")
        || val.eq_ignore_ascii_case("alley")
        || val.eq_ignore_ascii_case("drive-through")
}

#[inline]
fn is_private_or_no_access(val: &str) -> bool {
    val.eq_ignore_ascii_case("private") || val.eq_ignore_ascii_case("no")
}

#[inline]
fn is_tunnel_val(val: &str) -> bool {
    val.eq_ignore_ascii_case("yes")
        || val.eq_ignore_ascii_case("building_passage")
        || val.eq_ignore_ascii_case("avalanche_protector")
}

#[inline]
fn is_bridge_val(val: &str) -> bool {
    val.eq_ignore_ascii_case("yes")
        || val.eq_ignore_ascii_case("viaduct")
        || val.eq_ignore_ascii_case("aqueduct")
        || val.eq_ignore_ascii_case("cantilever")
        || val.eq_ignore_ascii_case("movable")
        || val.eq_ignore_ascii_case("trestle")
}

/// Sanitize an OSM road name/ref for single-line UTF-8 `edge_names.txt`.
pub fn sanitize_road_name(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if !trimmed.contains('\n') && !trimmed.contains('\r') {
        return trimmed.to_owned();
    }
    trimmed
        .chars()
        .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
        .collect::<String>()
        .trim()
        .to_owned()
}

/// Parsed drivable OSM way metadata (zero-copy check in Pass 1, with name extraction in Pass 3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrivableWayInfo {
    pub highway: u8,
    pub flags: u8,
    pub allow_fwd: bool,
    pub allow_rev: bool,
    pub name: String,
}

/// Fast Pass-1 check: returns `true` iff the tag stream describes a drivable OSM way.
pub fn is_drivable_way<'a, I>(tags: I) -> bool
where
    I: IntoIterator<Item = (&'a str, &'a str)>,
{
    let mut hw: Option<u8> = None;
    let mut service_skip = false;
    let mut access_skip = false;
    let mut area_yes = false;
    let mut is_roundabout_or_circular = false;

    for (k, v) in tags {
        match k {
            "highway" => {
                hw = highway_code(v);
            }
            "service" => {
                if is_skipped_service_subtype(v) {
                    service_skip = true;
                }
            }
            "access" => {
                if is_private_or_no_access(v) {
                    access_skip = true;
                }
            }
            "area" => {
                if v.eq_ignore_ascii_case("yes") {
                    area_yes = true;
                }
            }
            "junction" => {
                if v.eq_ignore_ascii_case("roundabout") || v.eq_ignore_ascii_case("circular") {
                    is_roundabout_or_circular = true;
                }
            }
            _ => {}
        }
    }

    let Some(hw_code) = hw else {
        return false;
    };
    if hw_code == 8 && service_skip {
        return false;
    }
    if access_skip {
        return false;
    }
    if area_yes && !is_roundabout_or_circular {
        return false;
    }
    true
}

/// Full Pass-3 way tag parser enforcing all DRIFTGEIST OSM legality rules.
pub fn parse_drivable_way<'a, I>(tags: I) -> Option<DrivableWayInfo>
where
    I: IntoIterator<Item = (&'a str, &'a str)>,
{
    let mut hw: Option<u8> = None;
    let mut service_skip = false;
    let mut access_skip = false;
    let mut area_yes = false;
    let mut is_roundabout = false;
    let mut is_circular = false;
    let mut is_tunnel = false;
    let mut is_bridge = false;
    let mut oneway: Option<&'a str> = None;
    let mut name_tag: Option<&'a str> = None;
    let mut ref_tag: Option<&'a str> = None;

    for (k, v) in tags {
        match k {
            "highway" => {
                hw = highway_code(v);
            }
            "service" => {
                if is_skipped_service_subtype(v) {
                    service_skip = true;
                }
            }
            "access" => {
                if is_private_or_no_access(v) {
                    access_skip = true;
                }
            }
            "area" => {
                if v.eq_ignore_ascii_case("yes") {
                    area_yes = true;
                }
            }
            "junction" => {
                if v.eq_ignore_ascii_case("roundabout") {
                    is_roundabout = true;
                } else if v.eq_ignore_ascii_case("circular") {
                    is_circular = true;
                }
            }
            "tunnel" => {
                if is_tunnel_val(v) {
                    is_tunnel = true;
                }
            }
            "bridge" => {
                if is_bridge_val(v) {
                    is_bridge = true;
                }
            }
            "oneway" => {
                oneway = Some(v);
            }
            "name" => {
                if !v.trim().is_empty() {
                    name_tag = Some(v);
                }
            }
            "ref" => {
                if !v.trim().is_empty() {
                    ref_tag = Some(v);
                }
            }
            _ => {}
        }
    }

    let hw_code = hw?;
    if hw_code == 8 && service_skip {
        return None;
    }
    if access_skip {
        return None;
    }
    if area_yes && !(is_roundabout || is_circular) {
        return None;
    }

    // OSM Legality:
    // - junction=circular is NOT forced one-way!
    // - Only oneway=yes/true/1, junction=roundabout (unless oneway=no),
    //   or motorway/motorway_link (unless oneway=no) force one-way.
    // - oneway=-1/reverse flips direction to reverse-only.
    let is_motorway = hw_code == 0 || hw_code == 9;
    let is_motorway_or_trunk = matches!(hw_code, 0 | 1 | 9 | 10);

    let (allow_fwd, allow_rev) = match oneway {
        Some(v) if v == "-1" || v.eq_ignore_ascii_case("reverse") => (false, true),
        Some(v)
            if v.eq_ignore_ascii_case("no")
                || v.eq_ignore_ascii_case("false")
                || v == "0" =>
        {
            (true, true)
        }
        Some(v)
            if v.eq_ignore_ascii_case("yes")
                || v.eq_ignore_ascii_case("true")
                || v == "1" =>
        {
            (true, false)
        }
        _ => (true, !(is_roundabout || is_motorway)),
    };

    let is_oneway = allow_fwd != allow_rev;

    let mut flags: u8 = 0;
    if is_roundabout {
        flags |= FLAG_ROUNDABOUT;
    }
    if is_tunnel {
        flags |= FLAG_TUNNEL;
    }
    if is_bridge {
        flags |= FLAG_BRIDGE;
    }
    if is_oneway {
        flags |= FLAG_ONEWAY;
    }
    if is_circular {
        flags |= FLAG_CIRCULAR;
    }
    if is_motorway_or_trunk {
        flags |= FLAG_MOTORWAY_OR_TRUNK;
    }

    let name = name_tag
        .or(ref_tag)
        .map(sanitize_road_name)
        .unwrap_or_default();

    Some(DrivableWayInfo {
        highway: hw_code,
        flags,
        allow_fwd,
        allow_rev,
        name,
    })
}

/// Parsed raw turn restriction relation referencing OSM way/node IDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawRestriction {
    pub from_way_id: i64,
    pub via_node_id: i64,
    pub to_way_id: i64,
    pub kind: u8, // 1 = FORBIDDEN (no_*), 2 = MANDATORY (only_*)
    pub is_u_turn: bool,
}

/// Parse restriction tags from a relation. Returns `Some((kind, is_u_turn))` if this is a
/// car-applicable `type=restriction` with `restriction=no_*|only_*`.
pub fn parse_restriction_tags<'a, I>(tags: I) -> Option<(u8, bool)>
where
    I: IntoIterator<Item = (&'a str, &'a str)>,
{
    let mut is_restriction_type = false;
    let mut restriction_main: Option<&'a str> = None;
    let mut restriction_car: Option<&'a str> = None;
    let mut restriction_mv: Option<&'a str> = None;
    let mut restriction_veh: Option<&'a str> = None;
    let mut except_car = false;

    for (k, v) in tags {
        match k {
            "type" => {
                if v.eq_ignore_ascii_case("restriction")
                    || v.eq_ignore_ascii_case("restriction:motorcar")
                    || v.eq_ignore_ascii_case("restriction:motor_vehicle")
                    || v.eq_ignore_ascii_case("restriction:vehicle")
                {
                    is_restriction_type = true;
                }
            }
            "restriction" => restriction_main = Some(v),
            "restriction:motorcar" => restriction_car = Some(v),
            "restriction:motor_vehicle" => restriction_mv = Some(v),
            "restriction:vehicle" => restriction_veh = Some(v),
            "except" => {
                for tok in v.split(';') {
                    let t = tok.trim();
                    if t.eq_ignore_ascii_case("motorcar")
                        || t.eq_ignore_ascii_case("motor_vehicle")
                        || t.eq_ignore_ascii_case("vehicle")
                    {
                        except_car = true;
                        break;
                    }
                }
            }
            _ => {}
        }
    }

    if !is_restriction_type || except_car {
        return None;
    }

    let val = restriction_car
        .or(restriction_mv)
        .or(restriction_veh)
        .or(restriction_main)?
        .trim();

    let kind = if val.len() >= 3 && val[..3].eq_ignore_ascii_case("no_") {
        RESTRICTION_FORBIDDEN
    } else if val.len() >= 5 && val[..5].eq_ignore_ascii_case("only_") {
        RESTRICTION_MANDATORY
    } else {
        return None;
    };

    let is_u_turn =
        val.eq_ignore_ascii_case("no_u_turn") || val.eq_ignore_ascii_case("only_u_turn");
    Some((kind, is_u_turn))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_junction_circular_is_not_forced_oneway() {
        let info = parse_drivable_way([("highway", "primary"), ("junction", "circular")]).unwrap();
        assert!(info.allow_fwd);
        assert!(info.allow_rev, "junction=circular MUST NOT be forced one-way");
        assert_eq!(info.flags & FLAG_CIRCULAR, FLAG_CIRCULAR);
        assert_eq!(info.flags & FLAG_ROUNDABOUT, 0);
        assert_eq!(info.flags & FLAG_ONEWAY, 0);

        // Explicit oneway=yes on circular IS respected
        let info_ow = parse_drivable_way([
            ("highway", "primary"),
            ("junction", "circular"),
            ("oneway", "yes"),
        ])
        .unwrap();
        assert!(info_ow.allow_fwd);
        assert!(!info_ow.allow_rev);
        assert_eq!(info_ow.flags & FLAG_CIRCULAR, FLAG_CIRCULAR);
        assert_eq!(info_ow.flags & FLAG_ONEWAY, FLAG_ONEWAY);
    }

    #[test]
    fn test_junction_roundabout_oneway_rules() {
        let rb = parse_drivable_way([("highway", "secondary"), ("junction", "roundabout")]).unwrap();
        assert!(rb.allow_fwd);
        assert!(!rb.allow_rev);
        assert_eq!(rb.flags & FLAG_ROUNDABOUT, FLAG_ROUNDABOUT);
        assert_eq!(rb.flags & FLAG_ONEWAY, FLAG_ONEWAY);

        // Explicit oneway=no overrides roundabout default
        let rb_two = parse_drivable_way([
            ("highway", "secondary"),
            ("junction", "roundabout"),
            ("oneway", "no"),
        ])
        .unwrap();
        assert!(rb_two.allow_fwd);
        assert!(rb_two.allow_rev);
        assert_eq!(rb_two.flags & FLAG_ROUNDABOUT, FLAG_ROUNDABOUT);
        assert_eq!(rb_two.flags & FLAG_ONEWAY, 0);
    }

    #[test]
    fn test_motorway_and_trunk_rules() {
        let mw = parse_drivable_way([("highway", "motorway"), ("ref", "A1")]).unwrap();
        assert_eq!(mw.highway, 0);
        assert!(mw.allow_fwd && !mw.allow_rev);
        assert_eq!(mw.flags & FLAG_ONEWAY, FLAG_ONEWAY);
        assert_eq!(mw.flags & FLAG_MOTORWAY_OR_TRUNK, FLAG_MOTORWAY_OR_TRUNK);
        assert_eq!(mw.name, "A1");

        let mw_no = parse_drivable_way([("highway", "motorway_link"), ("oneway", "no")]).unwrap();
        assert_eq!(mw_no.highway, 9);
        assert!(mw_no.allow_fwd && mw_no.allow_rev);
        assert_eq!(mw_no.flags & FLAG_ONEWAY, 0);
        assert_eq!(mw_no.flags & FLAG_MOTORWAY_OR_TRUNK, FLAG_MOTORWAY_OR_TRUNK);

        let trunk = parse_drivable_way([("highway", "trunk")]).unwrap();
        assert_eq!(trunk.highway, 1);
        assert!(trunk.allow_fwd && trunk.allow_rev);
        assert_eq!(trunk.flags & FLAG_ONEWAY, 0);
        assert_eq!(trunk.flags & FLAG_MOTORWAY_OR_TRUNK, FLAG_MOTORWAY_OR_TRUNK);
    }

    #[test]
    fn test_drivable_filtering_and_name_sanitization() {
        assert!(!is_drivable_way([("highway", "footway")]));
        assert!(!is_drivable_way([("highway", "service"), ("service", "parking_aisle")]));
        assert!(!is_drivable_way([("highway", "service"), ("service", "drive-through")]));
        assert!(!is_drivable_way([("highway", "residential"), ("access", "private")]));
        assert!(!is_drivable_way([("highway", "unclassified"), ("access", "no")]));
        assert!(is_drivable_way([("highway", "service")]));
        assert!(is_drivable_way([("highway", "residential"), ("access", "destination")]));

        let w = parse_drivable_way([
            ("highway", "residential"),
            ("name", "Rue\nDe\rLa Paix"),
            ("tunnel", "yes"),
            ("bridge", "viaduct"),
            ("oneway", "-1"),
        ])
        .unwrap();
        assert_eq!(w.name, "Rue De La Paix");
        assert!(!w.allow_fwd && w.allow_rev);
        assert_eq!(w.flags & FLAG_TUNNEL, FLAG_TUNNEL);
        assert_eq!(w.flags & FLAG_BRIDGE, FLAG_BRIDGE);
        assert_eq!(w.flags & FLAG_ONEWAY, FLAG_ONEWAY);
    }

    #[test]
    fn test_restriction_tag_parsing() {
        assert_eq!(
            parse_restriction_tags([("type", "restriction"), ("restriction", "no_left_turn")]),
            Some((RESTRICTION_FORBIDDEN, false))
        );
        assert_eq!(
            parse_restriction_tags([("type", "restriction"), ("restriction", "only_straight_on")]),
            Some((RESTRICTION_MANDATORY, false))
        );
        assert_eq!(
            parse_restriction_tags([("type", "restriction"), ("restriction", "no_u_turn")]),
            Some((RESTRICTION_FORBIDDEN, true))
        );
        // Exempt motorcar -> ignored
        assert_eq!(
            parse_restriction_tags([
                ("type", "restriction"),
                ("restriction", "no_right_turn"),
                ("except", "bicycle;motorcar"),
            ]),
            None
        );
        // Bicycle-only restriction -> ignored
        assert_eq!(
            parse_restriction_tags([
                ("type", "restriction"),
                ("restriction:bicycle", "no_left_turn"),
            ]),
            None
        );
    }
}
