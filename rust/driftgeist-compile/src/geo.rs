use anyhow::{bail, Result};
use std::f64::consts::PI;

pub const EARTH_RADIUS_M: f64 = 6_371_008.8;
pub const DEFAULT_SAMPLE_STEP_M: f64 = 5.0;
pub const MIN_EDGE_LENGTH_M: f64 = 1.5;

/// Geographic bounding box `[south, west, north, east]` in WGS84 degrees.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BBox {
    pub south: f64,
    pub west: f64,
    pub north: f64,
    pub east: f64,
}

impl BBox {
    pub fn new(south: f64, west: f64, north: f64, east: f64) -> Result<Self> {
        if !(south.is_finite() && west.is_finite() && north.is_finite() && east.is_finite()) {
            bail!("bbox values must be finite numbers");
        }
        if south < -90.0 || north > 90.0 || south >= north {
            bail!("invalid bbox latitude range: south={south}, north={north}");
        }
        if west < -180.0 || east > 180.0 || west >= east {
            bail!("invalid bbox longitude range: west={west}, east={east}");
        }
        Ok(Self {
            south,
            west,
            north,
            east,
        })
    }

    /// Parse `"south,west,north,east"` from CLI argument.
    pub fn parse(s: &str) -> Result<Self> {
        let parts: Vec<&str> = s.split(',').map(|p| p.trim()).collect();
        if parts.len() != 4 {
            bail!("--bbox must have 4 comma-separated floats: south,west,north,east (got '{s}')");
        }
        let south: f64 = parts[0]
            .parse()
            .map_err(|_| anyhow::anyhow!("invalid bbox south: '{}'", parts[0]))?;
        let west: f64 = parts[1]
            .parse()
            .map_err(|_| anyhow::anyhow!("invalid bbox west: '{}'", parts[1]))?;
        let north: f64 = parts[2]
            .parse()
            .map_err(|_| anyhow::anyhow!("invalid bbox north: '{}'", parts[2]))?;
        let east: f64 = parts[3]
            .parse()
            .map_err(|_| anyhow::anyhow!("invalid bbox east: '{}'", parts[3]))?;
        Self::new(south, west, north, east)
    }

    #[inline]
    pub fn contains(&self, lat: f64, lon: f64) -> bool {
        lat >= self.south && lat <= self.north && lon >= self.west && lon <= self.east
    }

    /// Exact Liang-Barsky line segment vs axis-aligned bounding box intersection test.
    #[inline]
    pub fn intersects_segment(&self, lat0: f64, lon0: f64, lat1: f64, lon1: f64) -> bool {
        if self.contains(lat0, lon0) || self.contains(lat1, lon1) {
            return true;
        }
        // Fast AABB rejection
        if lat0.max(lat1) < self.south
            || lat0.min(lat1) > self.north
            || lon0.max(lon1) < self.west
            || lon0.min(lon1) > self.east
        {
            return false;
        }

        let dx = lon1 - lon0;
        let dy = lat1 - lat0;
        let p = [-dx, dx, -dy, dy];
        let q = [
            lon0 - self.west,
            self.east - lon0,
            lat0 - self.south,
            self.north - lat0,
        ];

        let mut u0 = 0.0_f64;
        let mut u1 = 1.0_f64;
        for i in 0..4 {
            if p[i] == 0.0 {
                if q[i] < 0.0 {
                    return false;
                }
            } else {
                let t = q[i] / p[i];
                if p[i] < 0.0 {
                    if t > u1 {
                        return false;
                    }
                    if t > u0 {
                        u0 = t;
                    }
                } else {
                    if t < u0 {
                        return false;
                    }
                    if t < u1 {
                        u1 = t;
                    }
                }
            }
        }
        u0 <= u1
    }

    pub fn center(&self) -> (f64, f64) {
        (0.5 * (self.south + self.north), 0.5 * (self.west + self.east))
    }

    pub fn as_array(&self) -> [f64; 4] {
        [self.south, self.west, self.north, self.east]
    }
}

/// Wrap angle in radians cleanly into `[-pi, pi]`.
#[inline]
pub fn wrap_angle(angle: f64) -> f64 {
    let two_pi = 2.0 * PI;
    (angle + PI).rem_euclid(two_pi) - PI
}

/// Convert WGS84 `(lat, lon)` degrees to local ENU meters `(x_east, y_north)` relative to `(origin_lat, origin_lon)`.
#[inline]
pub fn latlon_to_enu(lat: f64, lon: f64, origin_lat: f64, origin_lon: f64, cos_origin_lat: f64) -> (f64, f64) {
    let x = (lon - origin_lon).to_radians() * EARTH_RADIUS_M * cos_origin_lat;
    let y = (lat - origin_lat).to_radians() * EARTH_RADIUS_M;
    (x, y)
}

/// Convert local ENU meters `(x_east, y_north)` back to WGS84 `(lat, lon)` degrees.
#[inline]
pub fn enu_to_latlon(x: f64, y: f64, origin_lat: f64, origin_lon: f64, cos_origin_lat: f64) -> (f64, f64) {
    let safe_cos = cos_origin_lat.max(1e-6);
    let lat = origin_lat + (y / EARTH_RADIUS_M).to_degrees();
    let lon = origin_lon + (x / (EARTH_RADIUS_M * safe_cos)).to_degrees();
    (lat, lon)
}

/// Compute global spatial tile ID `u32 = (lat_tile << 16) | lon_tile` on a `tile_deg` WGS84 grid.
#[inline]
pub fn compute_tile_id(lat: f64, lon: f64, tile_deg: f64) -> u32 {
    let max_lat_idx = ((180.0 / tile_deg).ceil() as u32).min(65535);
    let max_lon_idx = ((360.0 / tile_deg).ceil() as u32).min(65535);
    let lat_idx = (((lat + 90.0) / tile_deg).floor().max(0.0) as u32).min(max_lat_idx);
    let lon_idx = (((lon + 180.0) / tile_deg).floor().max(0.0) as u32).min(max_lon_idx);
    (lat_idx << 16) | lon_idx
}

/// Compute characteristic half-extent `radius_km` of a bounding box around `origin_lat`.
pub fn bbox_radius_km(bbox: [f64; 4], origin_lat: f64) -> f64 {
    let [s, w, n, e] = bbox;
    let cos_lat = origin_lat.to_radians().cos().max(0.05);
    let half_h_km = 0.5 * (n - s).abs().to_radians() * EARTH_RADIUS_M / 1000.0;
    let half_w_km = 0.5 * (e - w).abs().to_radians() * EARTH_RADIUS_M * cos_lat / 1000.0;
    half_h_km.max(half_w_km)
}

/// Result of resampling a directed ENU polyline at ~`step_m` spacing.
#[derive(Debug, Clone)]
pub struct ResampledPolyline {
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub s: Vec<f32>,
    pub heading: Vec<f32>,
    pub length: f32,
    pub start_heading: f32,
    pub end_heading: f32,
    pub net_turn: f32,
    pub abs_turn: f32,
    pub mid_x: f64,
    pub mid_y: f64,
}

/// Resample an ENU polyline `(xs, ys)` at approximately `step_m` intervals.
///
/// Returns `None` if the polyline has fewer than 2 distinct points or total length < `MIN_EDGE_LENGTH_M`.
pub fn resample_polyline(xs: &[f64], ys: &[f64], step_m: f64) -> Option<ResampledPolyline> {
    debug_assert_eq!(xs.len(), ys.len());
    if xs.len() < 2 {
        return None;
    }

    // Deduplicate consecutive near-identical points cleanly and compute cumulative arc length.
    let mut clean_x = Vec::with_capacity(xs.len());
    let mut clean_y = Vec::with_capacity(ys.len());
    let mut cum_s = Vec::with_capacity(xs.len());
    clean_x.push(xs[0]);
    clean_y.push(ys[0]);
    cum_s.push(0.0_f64);

    let mut total_len = 0.0_f64;
    for i in 1..xs.len() {
        let lx = *clean_x.last().unwrap();
        let ly = *clean_y.last().unwrap();
        let d = (xs[i] - lx).hypot(ys[i] - ly);
        if d > 1e-3 {
            total_len += d;
            clean_x.push(xs[i]);
            clean_y.push(ys[i]);
            cum_s.push(total_len);
        }
    }

    if clean_x.len() < 2 || total_len < MIN_EDGE_LENGTH_M {
        return None;
    }

    let n_steps = ((total_len / step_m).round() as usize).max(1);
    let n_pts = n_steps + 1;

    let mut rx64 = Vec::with_capacity(n_pts);
    let mut ry64 = Vec::with_capacity(n_pts);
    let mut rs = Vec::with_capacity(n_pts);

    let mut seg_idx = 0_usize;
    let last_seg = clean_x.len() - 2;

    for k in 0..n_pts {
        let target_s = if k == 0 {
            0.0
        } else if k == n_steps {
            total_len
        } else {
            total_len * (k as f64) / (n_steps as f64)
        };

        while seg_idx < last_seg && cum_s[seg_idx + 1] < target_s {
            seg_idx += 1;
        }

        let s0 = cum_s[seg_idx];
        let s1 = cum_s[seg_idx + 1];
        let t = if s1 > s0 {
            ((target_s - s0) / (s1 - s0)).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let px = if k == 0 {
            clean_x[0]
        } else if k == n_steps {
            *clean_x.last().unwrap()
        } else {
            clean_x[seg_idx] + t * (clean_x[seg_idx + 1] - clean_x[seg_idx])
        };
        let py = if k == 0 {
            clean_y[0]
        } else if k == n_steps {
            *clean_y.last().unwrap()
        } else {
            clean_y[seg_idx] + t * (clean_y[seg_idx + 1] - clean_y[seg_idx])
        };

        rx64.push(px);
        ry64.push(py);
        rs.push(target_s as f32);
    }

    // Segment tangent headings: theta = atan2(dy, dx) in [-pi, pi]
    let mut rh64 = Vec::with_capacity(n_pts);
    for k in 0..n_steps {
        let dx = rx64[k + 1] - rx64[k];
        let dy = ry64[k + 1] - ry64[k];
        rh64.push(dy.atan2(dx));
    }
    let last_h = *rh64.last().unwrap();
    rh64.push(last_h);

    // Integrated signed and absolute curvature along the resampled polyline
    let mut net_turn = 0.0_f64;
    let mut abs_turn = 0.0_f64;
    for k in 0..(n_steps - 1) {
        let dtheta = wrap_angle(rh64[k + 1] - rh64[k]);
        net_turn += dtheta;
        abs_turn += dtheta.abs();
    }

    // Exact geometric arc-length midpoint (symmetric between forward and reverse edges)
    let (mid_x, mid_y) = if n_steps % 2 == 0 {
        let mid = n_steps / 2;
        (rx64[mid], ry64[mid])
    } else {
        let mid = n_steps / 2;
        (0.5 * (rx64[mid] + rx64[mid + 1]), 0.5 * (ry64[mid] + ry64[mid + 1]))
    };

    let rx: Vec<f32> = rx64.iter().map(|&v| v as f32).collect();
    let ry: Vec<f32> = ry64.iter().map(|&v| v as f32).collect();
    let rh: Vec<f32> = rh64.iter().map(|&v| v as f32).collect();

    Some(ResampledPolyline {
        x: rx,
        y: ry,
        s: rs,
        heading: rh,
        length: total_len as f32,
        start_heading: rh64[0] as f32,
        end_heading: last_h as f32,
        net_turn: net_turn as f32,
        abs_turn: abs_turn as f32,
        mid_x,
        mid_y,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wrap_angle() {
        assert!((wrap_angle(0.0)).abs() < 1e-12);
        assert!((wrap_angle(3.0 * PI) - (-PI)).abs() < 1e-12 || (wrap_angle(3.0 * PI) - PI).abs() < 1e-12);
        assert!((wrap_angle(PI + 0.2) - (-PI + 0.2)).abs() < 1e-12);
        assert!((wrap_angle(-PI - 0.3) - (PI - 0.3)).abs() < 1e-12);
    }

    #[test]
    fn test_enu_roundtrip() {
        let origin_lat: f64 = 49.6116;
        let origin_lon: f64 = 6.1319;
        let cos_lat = origin_lat.to_radians().cos();
        let (x, y) = latlon_to_enu(49.6216, 6.1519, origin_lat, origin_lon, cos_lat);
        assert!(x > 1000.0 && y > 1000.0);
        let (lat, lon) = enu_to_latlon(x, y, origin_lat, origin_lon, cos_lat);
        assert!((lat - 49.6216).abs() < 1e-9);
        assert!((lon - 6.1519).abs() < 1e-9);
    }

    #[test]
    fn test_bbox_intersection() {
        let bb = BBox::new(49.5, 6.0, 49.7, 6.2).unwrap();
        assert!(bb.intersects_segment(49.6, 6.1, 49.8, 6.5)); // endpoint inside
        assert!(bb.intersects_segment(49.4, 5.9, 49.8, 6.3)); // diagonal crossing
        assert!(!bb.intersects_segment(49.4, 5.9, 49.4, 6.5)); // below
        assert!(!bb.intersects_segment(49.4, 6.25, 49.8, 6.3)); // right of box
    }

    #[test]
    fn test_resample_straight_and_turn_curvature() {
        // Straight East 25m road -> heading 0, net_turn 0, abs_turn 0
        let res = resample_polyline(&[0.0, 25.0], &[0.0, 0.0], 5.0).unwrap();
        assert_eq!(res.x.len(), 6);
        assert!((res.length - 25.0).abs() < 1e-4);
        assert!(res.start_heading.abs() < 1e-5);
        assert!(res.end_heading.abs() < 1e-5);
        assert!(res.net_turn.abs() < 1e-5);
        assert!(res.abs_turn.abs() < 1e-5);

        // S-bend chicane: East -> North-East (+45°) -> East (-45°)
        // net_turn ≈ 0, abs_turn ≈ 90° (pi/2)
        let d = 20.0;
        let s2 = std::f64::consts::FRAC_1_SQRT_2;
        let xs = [0.0, d, d + d * s2, 2.0 * d + d * s2];
        let ys = [0.0, 0.0, d * s2, d * s2];
        let chicane = resample_polyline(&xs, &ys, 5.0).unwrap();
        assert!(chicane.net_turn.abs() < 0.05, "net_turn={}", chicane.net_turn);
        assert!(
            (chicane.abs_turn - (PI as f32 / 2.0)).abs() < 0.15,
            "abs_turn={}",
            chicane.abs_turn
        );

        // Reverse polyline symmetry
        let mut rxs = xs;
        let mut rys = ys;
        rxs.reverse();
        rys.reverse();
        let rev = resample_polyline(&rxs, &rys, 5.0).unwrap();
        assert!((rev.length - chicane.length).abs() < 1e-3);
        assert!((rev.net_turn + chicane.net_turn).abs() < 1e-3);
        assert!((rev.abs_turn - chicane.abs_turn).abs() < 1e-3);
        assert!((rev.mid_x - chicane.mid_x).abs() < 1e-3);
        assert!((rev.mid_y - chicane.mid_y).abs() < 1e-3);
    }

    #[test]
    fn test_resample_full_circle_loop_no_aliasing() {
        // Counterclockwise circle of radius 20m -> net_turn ≈ +2*pi, abs_turn ≈ 2*pi
        let n = 64;
        let r = 20.0;
        let mut xs = Vec::with_capacity(n + 1);
        let mut ys = Vec::with_capacity(n + 1);
        for i in 0..=n {
            let a = 2.0 * PI * (i as f64) / (n as f64);
            xs.push(r * a.cos());
            ys.push(r * a.sin());
        }
        let loop_res = resample_polyline(&xs, &ys, 5.0).unwrap();
        let n_steps = loop_res.x.len() - 1;
        // On a closed polygon with n_steps chords, internal turns sum to 2*pi*(n_steps-1)/n_steps
        let expected_turn = 2.0 * PI * ((n_steps - 1) as f64) / (n_steps as f64);
        assert!(
            (loop_res.net_turn as f64 - expected_turn).abs() < 0.05,
            "net_turn={} expected={}",
            loop_res.net_turn,
            expected_turn
        );
        assert!(
            (loop_res.abs_turn as f64 - expected_turn).abs() < 0.05,
            "abs_turn={} expected={}",
            loop_res.abs_turn,
            expected_turn
        );
    }

    #[test]
    fn test_tile_id_packing() {
        let tid = compute_tile_id(49.6116, 6.1319, 0.025);
        let lat_idx = tid >> 16;
        let lon_idx = tid & 0xFFFF;
        assert_eq!(lat_idx, 5584);
        assert_eq!(lon_idx, 7445);
    }
}
