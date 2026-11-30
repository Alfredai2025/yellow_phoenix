Create src/algebra/conformal.rs. Implement a ConformalPoint struct:

Fields: x, y, z, inf, origin — all f32.

- from_lsh(cx: u16, cy: u16, cz: u16) -> Self: set x=2*cx, y=2*cy, z=2*cz, inf=cx^2+cy^2+cz^2, origin=1.0
- dot(&self, other: &Self) -> f32: conformal inner product = -0.5 * ((x1-x2)^2 + (y1-y2)^2 + (z1-z2)^2)
- conformal_distance(&self, other: &Self) -> f32: sqrt(-2.0 * dot(self, other))

Add tests:
- two identical points -> distance 0
- two points (0,0,0) and (1,0,0) -> distance 2.0 (because x is doubled)

The crate is no_std outside tests; avoid std. Use core::primitive f32 operations.
