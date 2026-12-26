use bytemuck::NoUninit;
use crossterm::{ExecutableCommand, QueueableCommand, cursor};
use nalgebra::Vector3;
use ply_rs::{
    parser::Parser,
    ply::{Property, PropertyAccess},
};
use std::io::Write;
use std::path::Path;

type Vec3 = Vector3<f32>;

pub fn ply_to_voxels(path: impl AsRef<Path>, resolution: u32) -> Vec<u128> {
    print!("Voxelizing... ");

    let start = std::time::Instant::now();

    let mut mesh = parse_ply(path);
    transform_vertices(&mut mesh.vertices, resolution);
    let voxels = voxelize_mesh(&mesh, resolution);

    println!(" ({:?})", start.elapsed());

    voxels
}

fn parse_ply(path: impl AsRef<Path>) -> Mesh {
    let file = std::fs::File::open(path).unwrap();
    let mut reader = std::io::BufReader::new(file);

    #[derive(Clone, Copy, NoUninit)]
    #[repr(C)]
    struct Vertex {
        inner: [f32; 3],
    }

    #[derive(Clone, Copy, NoUninit)]
    #[repr(C)]
    struct Triangle {
        inner: [i32; 3],
    }

    impl PropertyAccess for Vertex {
        fn new() -> Self {
            Vertex { inner: [0.0; 3] }
        }

        fn set_property(&mut self, key: String, property: Property) {
            // Flips the x axis and swaps y and z axes to match our coordinate system
            match (key.as_ref(), property) {
                ("x", Property::Float(v)) => self.inner[0] = -v,
                ("y", Property::Float(v)) => self.inner[2] = v,
                ("z", Property::Float(v)) => self.inner[1] = v,
                _ => (),
            }
        }
    }

    impl PropertyAccess for Triangle {
        fn new() -> Self {
            Triangle { inner: [0; 3] }
        }

        fn set_property(&mut self, key: String, property: Property) {
            if let ("vertex_indices", Property::ListInt(vec)) = (key.as_ref(), property) {
                self.inner.copy_from_slice(&vec)
            }
        }
    }

    let vertex_parser = Parser::<Vertex>::new();
    let face_parser = Parser::<Triangle>::new();

    let header = vertex_parser.read_header(&mut reader).unwrap();

    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for (_ignore_key, element) in &header.elements {
        match element.name.as_ref() {
            "vertex" => {
                vertices = vertex_parser
                    .read_payload_for_element(&mut reader, element, &header)
                    .unwrap();
            }
            "face" => {
                triangles = face_parser
                    .read_payload_for_element(&mut reader, element, &header)
                    .unwrap();
            }
            _ => panic!(),
        }
    }

    let vertices: Vec<Vec3> = bytemuck::cast_vec(vertices);
    let triangles: Vec<[i32; 3]> = bytemuck::cast_vec(triangles);

    Mesh {
        vertices,
        triangles,
    }
}

fn transform_vertices(vertices: &mut [Vec3], resolution: u32) {
    let mut min = Vec3::from_element(f32::MAX);
    let mut max = Vec3::from_element(f32::MIN);

    for vertex in vertices.iter() {
        for i in 0..3 {
            max[i] = max[i].max(vertex[i]);
            min[i] = min[i].min(vertex[i]);
        }
    }

    let range = max - min;
    let size = (range.x).max(range.y).max(range.z);
    let res_f = resolution as f32;
    let max_coord = res_f.next_down();

    for vertex in vertices.iter_mut() {
        vertex.x = (((vertex.x - min.x) / size) * res_f).clamp(0.0, max_coord);
        vertex.y = (((vertex.y - min.y) / size) * res_f).clamp(0.0, max_coord);
        vertex.z = (((vertex.z - min.z) / size) * res_f).clamp(0.0, max_coord);
    }
}

#[inline(always)]
fn fmin(a: f32, b: f32) -> f32 {
    if a < b { a } else { b }
}

#[inline(always)]
fn fmax(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

#[inline(always)]
fn fpos(a: f32) -> f32 {
    if a > 0.0 { a } else { 0.0 }
}

#[inline(always)]
fn signum_finite(x: f32) -> f32 {
    1.0f32.copysign(x)
}

// Each u128 is an rgba32ui on the GPU in a 3D texture.
// Each texel is 4x4x8 voxels, and each channel is 1x4x8 voxels.
fn voxelize_mesh(mesh: &Mesh, resolution: u32) -> Vec<u128> {
    let resolution = resolution as usize;
    let mut voxels = vec![0u128; resolution * resolution * resolution / 128];

    let mut bar = Progress::begin(mesh.triangles.len());
    let res_div4 = resolution >> 2;
    let aligned_res = (resolution & 3) == 0;
    let vertices = mesh.vertices.as_slice();

    for triangle in &mesh.triangles {
        bar.update();

        let a = &vertices[triangle[0] as usize];
        let b = &vertices[triangle[1] as usize];
        let c = &vertices[triangle[2] as usize];

        let min_x = fmin(fmin(a.x, b.x), c.x) as usize;
        let max_x = fmax(fmax(a.x, b.x), c.x) as usize;
        let min_y = fmin(fmin(a.y, b.y), c.y) as usize;
        let max_y = fmax(fmax(a.y, b.y), c.y) as usize;
        let min_z = fmin(fmin(a.z, b.z), c.z) as usize;
        let max_z = fmax(fmax(a.z, b.z), c.z) as usize;

        if min_x == max_x && min_y == max_y && min_z == max_z {
            let texel = (min_x + (((min_y + (min_z >> 3) * resolution) >> 2) * resolution)) >> 2;
            let bit = ((min_x & 3) << 5) | (min_y & 3) | ((min_z & 7) << 2);
            voxels[texel] |= 1u128 << bit;
            continue;
        }

        let helper = Helper::new(a, b, c, [min_x, min_y, min_z], [max_x, max_y, max_z]);
        helper.voxelize_into(&mut voxels, resolution, res_div4, aligned_res);
    }

    bar.end();

    voxels
}

struct Helper {
    // Integer voxel bounds
    min: [usize; 3],
    max: [usize; 3],

    // Plane test
    n: Vec3,
    lower: f32,
    upper: f32,

    // Projected 2D edge tests split by plane: (coeff_a, coeff_b, threshold)
    xy: [(f32, f32, f32); 3],
    yz: [(f32, f32, f32); 3],
    zx: [(f32, f32, f32); 3],
}

impl Helper {
    #[inline]
    fn new(a: &Vec3, b: &Vec3, c: &Vec3, min: [usize; 3], max: [usize; 3]) -> Self {
        let e0 = b - a;
        let e2_raw = c - a;
        let n = e0.cross(&e2_raw);
        let sx = signum_finite(n.x);
        let sy = signum_finite(n.y);
        let sz = signum_finite(n.z);

        let nd1 = n.x + n.y + n.z;
        let nda = (n.x * a.x + n.y * a.y) + n.z * a.z;
        let nds = (n.x * sx + n.y * sy) + n.z * sz;

        let lower = nda - (nd1 + nds) * 0.5;
        let upper = nda - (nd1 - nds) * 0.5;

        let e1 = c - b;
        let e2 = a - c;
        let edges = [e0, e1, e2];
        let verts = [a, b, c];

        let mut xy = [(0.0f32, 0.0f32, 0.0f32); 3];
        let mut yz = [(0.0f32, 0.0f32, 0.0f32); 3];
        let mut zx = [(0.0f32, 0.0f32, 0.0f32); 3];

        for i in 0..3 {
            let pos = verts[i];
            let edge = edges[i];

            // XY plane (a = 0, b = 1, c = 2)
            let nx_xy = -edge.y * sz;
            let ny_xy = edge.x * sz;
            let d_xy = (nx_xy * pos.x + ny_xy * pos.y) - fpos(nx_xy) - fpos(ny_xy);
            xy[i] = (nx_xy, ny_xy, d_xy);

            // YZ plane (a = 1, b = 2, c = 0)
            let ny_yz = -edge.z * sx;
            let nz_yz = edge.y * sx;
            let d_yz = (ny_yz * pos.y + nz_yz * pos.z) - fpos(ny_yz) - fpos(nz_yz);
            yz[i] = (ny_yz, nz_yz, d_yz);

            // ZX plane (a = 2, b = 0, c = 1)
            let nz_zx = -edge.x * sy;
            let nx_zx = edge.z * sy;
            let d_zx = (nz_zx * pos.z + nx_zx * pos.x) - fpos(nz_zx) - fpos(nx_zx);
            zx[i] = (nx_zx, nz_zx, d_zx);
        }

        Self {
            min,
            max,
            n,
            lower,
            upper,
            xy,
            yz,
            zx,
        }
    }

    #[inline]
    fn voxelize_into(
        &self,
        voxels: &mut [u128],
        resolution: usize,
        res_div4: usize,
        aligned_res: bool,
    ) {
        let [min_x, min_y, min_z] = self.min;
        let [max_x, max_y, max_z] = self.max;

        let nx = self.n.x;
        let ny = self.n.y;
        let nz = self.n.z;
        let lower = self.lower;
        let upper = self.upper;

        let span_x = max_x - min_x;
        let min_xf = min_x as f32;
        let max_xf = max_x as f32;
        let inv_nx = if span_x >= 4 && nx != 0.0 {
            1.0 / nx
        } else {
            0.0
        };
        let use_slab = inv_nx.is_finite() && inv_nx != 0.0;
        let lu_abs = lower.abs() + upper.abs();

        for z in min_z..=max_z {
            let pz = z as f32;
            let nz_pz = nz * pz;

            let yz0_tz = self.yz[0].1 * pz;
            let yz1_tz = self.yz[1].1 * pz;
            let yz2_tz = self.yz[2].1 * pz;
            let zx0_tz = self.zx[0].1 * pz;
            let zx1_tz = self.zx[1].1 * pz;
            let zx2_tz = self.zx[2].1 * pz;

            let z_row = (z >> 3) * resolution;
            let z_bit = (z & 7) << 2;

            let mut y_started = false;
            for y in min_y..=max_y {
                let py = y as f32;

                // YZ edge tests are invariant across x; skip entire x scanline on failure.
                let yz_ok = (self.yz[0].0 * py + yz0_tz >= self.yz[0].2)
                    & (self.yz[1].0 * py + yz1_tz >= self.yz[1].2)
                    & (self.yz[2].0 * py + yz2_tz >= self.yz[2].2);
                if !yz_ok {
                    if y_started {
                        break;
                    }
                    continue;
                }

                let ny_py = ny * py;

                // Narrow the x scanline conservatively using the plane slab when x spans >= 4 voxels.
                let (x_start, x_end) = if nx == 0.0 {
                    let d = ny_py + nz_pz;
                    if (d < lower) | (d > upper) {
                        if y_started {
                            break;
                        }
                        continue;
                    }
                    (min_x, max_x)
                } else if use_slab {
                    let base = ny_py + nz_pz;
                    let eps = (ny_py.abs() + nz_pz.abs() + lu_abs) * 4e-6;
                    let t0 = (lower - eps - base) * inv_nx;
                    let t1 = (upper + eps - base) * inv_nx;
                    let lo = fmin(t0, t1).floor() - 1.0;
                    let hi = fmax(t0, t1).ceil() + 1.0;
                    if lo.is_nan() || hi.is_nan() {
                        (min_x, max_x)
                    } else if (lo > max_xf) | (hi < min_xf) {
                        if y_started {
                            break;
                        }
                        continue;
                    } else {
                        let s = if lo <= min_xf {
                            min_x
                        } else {
                            (lo as usize).max(min_x)
                        };
                        let e = if hi >= max_xf {
                            max_x
                        } else {
                            (hi as usize).min(max_x)
                        };
                        (s, e)
                    }
                } else {
                    (min_x, max_x)
                };

                let xy0_ty = self.xy[0].1 * py;
                let xy1_ty = self.xy[1].1 * py;
                let xy2_ty = self.xy[2].1 * py;

                let yz_row = (y + z_row) >> 2;
                let yz_texel = yz_row * res_div4;
                let yz_row_unaligned = yz_row * resolution;
                let yz_bit = (y & 3) | z_bit;

                let mut x_started = false;
                for x in x_start..=x_end {
                    let px = x as f32;
                    let d = (nx * px + ny_py) + nz_pz;
                    let mut intersects = (d >= lower) & (d <= upper);
                    if intersects {
                        intersects = (self.xy[0].0 * px + xy0_ty >= self.xy[0].2)
                            & (self.xy[1].0 * px + xy1_ty >= self.xy[1].2)
                            & (self.xy[2].0 * px + xy2_ty >= self.xy[2].2)
                            & (self.zx[0].0 * px + zx0_tz >= self.zx[0].2)
                            & (self.zx[1].0 * px + zx1_tz >= self.zx[1].2)
                            & (self.zx[2].0 * px + zx2_tz >= self.zx[2].2);
                        if intersects {
                            let texel = if aligned_res {
                                yz_texel + (x >> 2)
                            } else {
                                (x + yz_row_unaligned) >> 2
                            };
                            let bit = ((x & 3) << 5) | yz_bit;
                            voxels[texel] |= 1u128 << bit;
                        }
                    }

                    if x_started && !intersects {
                        break;
                    }
                    x_started = intersects;
                }
                if y_started && !x_started {
                    break;
                }
                y_started = x_started;
            }
        }
    }
}

struct Mesh {
    vertices: Vec<Vec3>,
    triangles: Vec<[i32; 3]>,
}

struct Progress {
    length: usize,
    index: usize,
    percent: usize,
    next_index: usize,
}

impl Progress {
    fn begin(length: usize) -> Self {
        let mut stdout = std::io::stdout();
        stdout.queue(cursor::Hide).unwrap();
        stdout.queue(cursor::SavePosition).unwrap();
        stdout.write_all("0%".as_bytes()).unwrap();
        stdout.flush().unwrap();
        let next_index = if length > 1 {
            (length - 1).div_ceil(100)
        } else {
            usize::MAX
        };
        Self {
            length,
            index: 0,
            percent: 0,
            next_index,
        }
    }

    #[inline]
    fn update(&mut self) {
        self.index += 1;
        if self.index >= self.next_index && self.length > 1 {
            let denom = self.length - 1;
            let b = 100 * self.index / denom;
            if b != self.percent {
                self.percent = b;
                self.next_index = ((b + 1) * denom).div_ceil(100);
                let mut stdout = std::io::stdout();
                stdout.queue(cursor::RestorePosition).unwrap();
                stdout.write_all(format!("{}%", b).as_bytes()).unwrap();
                stdout.flush().unwrap();
            }
        }
    }

    fn end(&mut self) {
        let mut stdout = std::io::stdout();
        stdout.execute(cursor::Show).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Vector2, Vector4};

    fn reference_voxelize(mesh: &Mesh, resolution: u32) -> Vec<u128> {
        let resolution = resolution as usize;
        let mut voxels = vec![0u128; resolution * resolution * resolution / 128];
        for triangle in &mesh.triangles {
            let a = &mesh.vertices[triangle[0] as usize];
            let b = &mesh.vertices[triangle[1] as usize];
            let c = &mesh.vertices[triangle[2] as usize];

            let n = (b - a).cross(&(c - a));
            let signum = n.map(f32::signum);
            let min = a.zip_zip_map(b, c, |a, b, c| a.min(b).min(c));
            let max = a.zip_zip_map(b, c, |a, b, c| a.max(b).max(c));

            let nd1 = n.sum();
            let nda = n.dot(a);
            let nds = n.dot(&signum);
            let lower = nda - (nd1 + nds) * 0.5;
            let upper = nda - (nd1 - nds) * 0.5;

            let mut tests = [Vector4::zeros(); 9];
            let tri = [a, b, c];
            for i in 0..3 {
                let pos = tri[i];
                let edge = tri[(i + 1) % 3] - tri[i];
                for axis in 0..3 {
                    let b_ax = (axis + 1) % 3;
                    let c_ax = (axis + 2) % 3;
                    let en = Vector2::new(-edge[b_ax], edge[axis]) * signum[c_ax];
                    let p = Vector2::new(pos[axis], pos[b_ax]);
                    let d = en.dot(&p) - en.x.max(0.0) - en.y.max(0.0);
                    tests[axis * 3 + i][axis] = en.x;
                    tests[axis * 3 + i][b_ax] = en.y;
                    tests[axis * 3 + i].w = d;
                }
            }

            let min_u = min.map(|x| x as usize);
            let max_u = max.map(|x| x as usize);
            for z in min_u.z..=max_u.z {
                let mut y_started = false;
                for y in min_u.y..=max_u.y {
                    let mut x_started = false;
                    for x in min_u.x..=max_u.x {
                        let p = Vec3::new(x as f32, y as f32, z as f32);
                        let d = n.dot(&p);
                        let intersects = d >= lower
                            && d <= upper
                            && tests.iter().all(|t| t.xyz().dot(&p) >= t.w);
                        if intersects {
                            let texel = (x + ((y + (z / 8) * resolution) / 4) * resolution) / 4;
                            let bit = (x % 4) * 32 + (y % 4) + (z % 8) * 4;
                            voxels[texel] |= 1u128 << bit;
                        }
                        if x_started && !intersects {
                            break;
                        }
                        x_started = intersects;
                    }
                    if y_started && !x_started {
                        break;
                    }
                    y_started = x_started;
                }
            }
        }
        voxels
    }

    #[test]
    fn voxelize_mesh_matches_reference_on_edge_cases() {
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_f32 = || -> f32 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32) / ((1u32 << 24) as f32)
        };

        let resolution = 32u32;
        let max_c = (resolution as f32).next_down();
        let mut vertices = Vec::new();
        let mut triangles = Vec::new();
        let mut push_tri = |a: Vec3, b: Vec3, c: Vec3| {
            let base = vertices.len() as i32;
            vertices.push(a);
            vertices.push(b);
            vertices.push(c);
            triangles.push([base, base + 1, base + 2]);
        };

        // Single-voxel, degenerate, axis-aligned, thin-slab, and general triangles.
        for _ in 0..200 {
            let p = Vec3::new(next_f32() * max_c, next_f32() * max_c, next_f32() * max_c);
            push_tri(p, p, p);

            let fx = p.x.floor();
            let fy = p.y.floor();
            let fz = p.z.floor();
            push_tri(
                Vec3::new(fx + 0.1, fy + 0.2, fz + 0.3),
                Vec3::new(fx + 0.8, fy + 0.4, fz + 0.6),
                Vec3::new(fx + 0.3, fy + 0.9, fz + 0.7),
            );

            // Axis-aligned (nx == 0)
            push_tri(
                p,
                Vec3::new(p.x, next_f32() * max_c, next_f32() * max_c),
                Vec3::new(p.x, next_f32() * max_c, next_f32() * max_c),
            );

            // Nearly parallel to X (tiny nx)
            push_tri(
                p,
                Vec3::new(
                    (p.x + 1e-6).min(max_c),
                    next_f32() * max_c,
                    next_f32() * max_c,
                ),
                Vec3::new(
                    (p.x - 1e-6).max(0.0),
                    next_f32() * max_c,
                    next_f32() * max_c,
                ),
            );

            // General triangle spanning multiple voxels (triggers slab clipping)
            push_tri(
                Vec3::new(next_f32() * max_c, next_f32() * max_c, next_f32() * max_c),
                Vec3::new(next_f32() * max_c, next_f32() * max_c, next_f32() * max_c),
                Vec3::new(next_f32() * max_c, next_f32() * max_c, next_f32() * max_c),
            );
        }

        let mesh = Mesh {
            vertices,
            triangles,
        };
        let expected = reference_voxelize(&mesh, resolution);
        let actual = voxelize_mesh(&mesh, resolution);
        assert_eq!(actual, expected);
    }

    #[test]
    fn voxelize_empty_and_single_triangle_meshes() {
        let empty = Mesh {
            vertices: vec![],
            triangles: vec![],
        };
        assert_eq!(voxelize_mesh(&empty, 16), vec![0u128; 16 * 16 * 16 / 128]);

        let single = Mesh {
            vertices: vec![
                Vec3::new(1.2, 2.3, 3.4),
                Vec3::new(1.8, 2.7, 3.6),
                Vec3::new(1.4, 2.9, 3.1),
            ],
            triangles: vec![[0, 1, 2]],
        };
        assert_eq!(voxelize_mesh(&single, 16), reference_voxelize(&single, 16));
    }
}
