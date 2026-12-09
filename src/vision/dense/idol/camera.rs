// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0
//! Camera token decoding (mlx-vlm `mlx_vlm/models/idol/camera.py`), adapted
//! from speridlabs/idol-sdk (Apache-2.0).
use serde::Serialize;

/// Yaw and pitch in radians, radius, and vertical field of view in degrees.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Camera {
    pub yaw: f64,
    pub pitch: f64,
    pub radius: f64,
    pub fov: f64,
}

/// `decode_camera`: `[direction (3), inverse_distance, half_width]`. An
/// inverse distance below `1e-3` is an orthographic camera at radius 1000.
pub fn decode_camera(latent: [f32; 5]) -> Camera {
    let direction = [latent[0], latent[1], latent[2]];
    let inverse_distance = f64::from(latent[3]);
    let half_width = f64::from(latent[4]);
    // `mx.linalg.norm` of the f32 direction, read back as a Python float.
    let norm = direction.iter().map(|v| v * v).sum::<f32>().sqrt();
    let (dx, dy, dz) = if f64::from(norm) > 1e-6 {
        let unit = direction.map(|v| f64::from(v / norm));
        (unit[0], unit[1], unit[2])
    } else {
        (0.0, 0.0, 1.0)
    };
    let (radius, fov) = if inverse_distance < 1e-3 {
        let radius = 1000.0;
        (radius, (2.0 * (half_width / radius).atan()).to_degrees())
    } else {
        (
            1.0 / inverse_distance,
            (2.0 * (half_width * inverse_distance).atan()).to_degrees(),
        )
    };
    Camera {
        yaw: dx.atan2(dy),
        pitch: dz.clamp(-1.0, 1.0).asin(),
        radius,
        fov,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-6 * b.abs().max(1.0)
    }

    #[test]
    fn perspective_camera_reads_distance_and_field_of_view() {
        // Direction (0, 3, 4) normalizes to (0, 0.6, 0.8): yaw 0, pitch asin(0.8).
        let c = decode_camera([0.0, 3.0, 4.0, 0.5, 0.25]);
        assert!(close(c.yaw, 0.0));
        assert!(close(c.pitch, 0.8f64.asin()));
        assert!(close(c.radius, 2.0));
        assert!(close(c.fov, (2.0 * 0.125f64.atan()).to_degrees()));
        // A direction along +x is a quarter turn of yaw.
        let c = decode_camera([2.0, 0.0, 0.0, 1.0, 1.0]);
        assert!(close(c.yaw, std::f64::consts::FRAC_PI_2));
        assert!(close(c.pitch, 0.0));
        assert!(close(c.radius, 1.0));
        assert!(close(c.fov, 90.0));
    }

    #[test]
    fn orthographic_and_degenerate_cameras() {
        // Below 1e-3 the camera is orthographic at radius 1000. The f32
        // nearest 1e-3 is slightly above it, so that camera is perspective.
        let c = decode_camera([0.0, 1.0, 0.0, 1e-4, 10.0]);
        assert_eq!(c.radius, 1000.0);
        assert!(close(c.fov, (2.0 * 0.01f64.atan()).to_degrees()));
        let c = decode_camera([0.0, 1.0, 0.0, 1e-3, 0.0]);
        assert!(c.radius < 1000.0 && c.radius > 999.99);
        assert_eq!(c.fov, 0.0);
        let c = decode_camera([0.0, 1.0, 0.0, 0.0, 0.0]);
        assert_eq!(c.radius, 1000.0);
        // A zero direction falls back to straight up.
        let c = decode_camera([0.0, 0.0, 0.0, 0.5, 0.5]);
        assert!(close(c.pitch, std::f64::consts::FRAC_PI_2));
        assert_eq!(c.yaw, 0.0);
    }
}
