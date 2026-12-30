//! Allocation-count regression test for the stack-allocated BVH traversal.
//!
//! `Bvh::intersect` must not allocate on the heap per ray; the baseline
//! heap-`Vec` traversal allocates at least once per ray.

#![allow(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use three_geometries::{Attribute, Bvh, BufferGeometry};
use three_math::{Ray, Vector3};

struct CountingAllocator;

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: forwards every allocation operation to the system allocator and only
// increments an atomic counter as a side effect.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: `layout` is forwarded unchanged from the caller.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` and `layout` come from a matching `alloc`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: `ptr`, `layout` and `new_size` come from the caller.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn grid(n: u32) -> BufferGeometry {
    let mut positions = Vec::new();
    let mut indices = Vec::new();
    for y in 0..=n {
        for x in 0..=n {
            positions.extend_from_slice(&[x as f32, y as f32, 0.0]);
        }
    }
    let stride = n + 1;
    for y in 0..n {
        for x in 0..n {
            let a = y * stride + x;
            let b = a + 1;
            let c = a + stride + 1;
            let d = a + stride;
            indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }
    let mut geometry = BufferGeometry::new();
    geometry.set_attribute("position", Attribute::f32(positions, 3));
    geometry.set_index_from_slice(&indices);
    geometry
}

fn rays() -> Vec<Ray> {
    (0..64)
        .map(|i| {
            let f = i as f32;
            Ray::new(
                Vector3::new((f * 0.731).sin() * 4.0 + 5.0, (f * 0.317).cos() * 4.0 + 5.0, 9.0),
                Vector3::new((f * 0.13).sin() * 0.2, (f * 0.17).cos() * 0.2, -1.0),
            )
        })
        .collect()
}

/// Baseline traversal with a heap-allocated `Vec<u32>` stack.
fn vec_stack_intersect(bvh: &Bvh, ray: &Ray) -> bool {
    let Some(root) = bvh.nodes.first() else {
        return false;
    };
    let mut stack: Vec<u32> = Vec::new();
    stack.push(0);
    let _ = root;
    let mut hit = false;
    while let Some(node_index) = stack.pop() {
        let node = &bvh.nodes[node_index as usize];
        if node.internal {
            let left = &bvh.nodes[node.left as usize];
            let right = &bvh.nodes[node.right as usize];
            // Front-to-back order by the slab entry parameter.
            let left_near = aabb_near(ray, left.bounds.min, left.bounds.max);
            let right_near = aabb_near(ray, right.bounds.min, right.bounds.max);
            match (left_near, right_near) {
                (Some(ln), Some(rn)) => {
                    if ln < rn {
                        stack.push(node.right);
                        stack.push(node.left);
                    } else {
                        stack.push(node.left);
                        stack.push(node.right);
                    }
                }
                (Some(_), None) => stack.push(node.left),
                (None, Some(_)) => stack.push(node.right),
                (None, None) => {}
            }
        } else {
            let start = node.left as usize;
            let end = (start + node.right as usize).min(bvh.triangles.len());
            for tri in &bvh.triangles[start..end] {
                if ray
                    .intersect_triangle(
                        &tri.positions[0],
                        &tri.positions[1],
                        &tri.positions[2],
                        false,
                    )
                    .is_some()
                {
                    hit = true;
                }
            }
        }
    }
    hit
}

fn aabb_near(ray: &Ray, min: Vector3, max: Vector3) -> Option<f32> {
    let mut tmin = 0.0f32;
    let mut tmax = f32::INFINITY;
    for (origin, direction, lo, hi) in [
        (ray.origin.x, ray.direction.x, min.x, max.x),
        (ray.origin.y, ray.direction.y, min.y, max.y),
        (ray.origin.z, ray.direction.z, min.z, max.z),
    ] {
        let inv = 1.0 / direction;
        let mut t1 = (lo - origin) * inv;
        let mut t2 = (hi - origin) * inv;
        if t1 > t2 {
            std::mem::swap(&mut t1, &mut t2);
        }
        tmin = tmin.max(t1);
        tmax = tmax.min(t2);
        if tmin > tmax {
            return None;
        }
    }
    Some(tmin)
}

#[test]
fn bvh_intersect_does_not_allocate_per_ray() {
    let geometry = grid(16);
    let bvh = Bvh::build(&geometry);
    let rays = rays();

    // Warm up any lazy state.
    let mut range = 0.0..f32::INFINITY;
    let _ = bvh.intersect(&rays[0], &mut range);

    ALLOCATIONS.store(0, Ordering::SeqCst);
    let mut hits = 0usize;
    for ray in &rays {
        let mut range = 0.0..f32::INFINITY;
        if bvh.intersect(ray, &mut range).is_some() {
            hits += 1;
        }
    }
    let inline_allocs = ALLOCATIONS.load(Ordering::SeqCst);
    assert!(hits > 0, "benchmark rays must hit the grid");
    assert_eq!(inline_allocs, 0, "Bvh::intersect allocated per ray");

    ALLOCATIONS.store(0, Ordering::SeqCst);
    let mut baseline_hits = 0usize;
    for ray in &rays {
        if vec_stack_intersect(&bvh, ray) {
            baseline_hits += 1;
        }
    }
    let heap_allocs = ALLOCATIONS.load(Ordering::SeqCst);
    assert!(baseline_hits > 0);
    assert!(
        heap_allocs >= rays.len(),
        "expected at least one heap allocation per ray, got {heap_allocs}"
    );
}
