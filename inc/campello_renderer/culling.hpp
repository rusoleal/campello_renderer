#pragma once

// Frustum culling helpers shared by render_system() (ecs.hpp) and usable on
// their own: no campello_core dependency.

#include <campello_renderer/campello_renderer.hpp>
#include <vector_math/vector_math.hpp>

#include <cmath>
#include <cstdint>
#include <array>
#include <vector>

namespace systems::leal::campello_renderer {

/// True when the local-space box lo..hi lies entirely outside the view
/// frustum, i.e. when `clipFromWorld * world` (projection * view * world,
/// row-major, column vectors) maps the whole box outside one clip plane.
/// The test runs in the box's local space, so it stays exact under any
/// rotation or scale in `world`. Conservative: the near plane is z >= -w
/// (looser than a [0, 1] depth range), so nothing visible is ever culled.
inline bool isOutsideFrustum(const systems::leal::vector_math::Matrix4<double>& clipFromWorld,
                             const systems::leal::vector_math::Matrix4<double>& world,
                             const double lo[3], const double hi[3])
{
    const auto m = clipFromWorld * world;
    const double* r = m.data;  // row i at r[i*4 + 0..3]
    // Planes as (a, b, c, d) with a*x + b*y + c*z + d >= 0 inside:
    // left, right, bottom, top, near, far (row3 +/- row0/1/2).
    const double planes[6][4] = {
        {r[12] + r[0], r[13] + r[1], r[14] + r[2],  r[15] + r[3]},
        {r[12] - r[0], r[13] - r[1], r[14] - r[2],  r[15] - r[3]},
        {r[12] + r[4], r[13] + r[5], r[14] + r[6],  r[15] + r[7]},
        {r[12] - r[4], r[13] - r[5], r[14] - r[6],  r[15] - r[7]},
        {r[12] + r[8], r[13] + r[9], r[14] + r[10], r[15] + r[11]},
        {r[12] - r[8], r[13] - r[9], r[14] - r[10], r[15] - r[11]},
    };
    for (const auto& p : planes) {
        // The box corner furthest along the plane normal: if even it is
        // outside, the whole box is.
        const double x = p[0] >= 0.0 ? hi[0] : lo[0];
        const double y = p[1] >= 0.0 ? hi[1] : lo[1];
        const double z = p[2] >= 0.0 ? hi[2] : lo[2];
        if (p[0] * x + p[1] * y + p[2] * z + p[3] < 0.0) return true;
    }
    return false;
}

/// The same for a mesh's local-space bounds. Meshes without bounds are
/// never outside.
inline bool isOutsideFrustum(const systems::leal::vector_math::Matrix4<double>& clipFromWorld,
                             const systems::leal::vector_math::Matrix4<double>& world,
                             const GpuMesh& mesh)
{
    if (!mesh.hasBounds) return false;
    const double lo[3] = {mesh.boundsMin[0], mesh.boundsMin[1], mesh.boundsMin[2]};
    const double hi[3] = {mesh.boundsMax[0], mesh.boundsMax[1], mesh.boundsMax[2]};
    return isOutsideFrustum(clipFromWorld, world, lo, hi);
}

/// The range of `row . (x, y, z, 1)` over the box `lo`..`hi`: with a row of
/// an affine matrix, that axis of the transformed box's bounds (the same as
/// from its 8 corners).
inline void boxRange(const double row[4], const double lo[3], const double hi[3], double& outLo, double& outHi)
{
    double centre = row[3], half = 0.0;
    for (int k = 0; k < 3; ++k) {
        centre += row[k] * 0.5 * (lo[k] + hi[k]);
        half += std::abs(row[k] * 0.5 * (hi[k] - lo[k]));
    }
    outLo = centre - half;
    outHi = centre + half;
}

/// Radius in pixels of the mesh's bounding sphere on screen, for size
/// culling: the sphere around the local bounds, scaled by `world`'s largest
/// axis scale, at its distance from the camera. `projYScale` is the
/// projection's [1][1] (1 / tan(fovY / 2) for a perspective projection) and
/// `viewportHeight` the target height in pixels. Returns +infinity (never
/// small) for meshes without bounds and for spheres reaching the camera
/// plane, where the estimate breaks down.
inline double projectedRadiusPixels(const systems::leal::vector_math::Matrix4<double>& clipFromWorld,
                                    double projYScale,
                                    const systems::leal::vector_math::Matrix4<double>& world,
                                    const GpuMesh& mesh,
                                    uint32_t viewportHeight)
{
    constexpr double NEVER_SMALL = 1e300;
    if (!mesh.hasBounds || viewportHeight == 0) return NEVER_SMALL;
    const double cx = 0.5 * (static_cast<double>(mesh.boundsMin[0]) + mesh.boundsMax[0]);
    const double cy = 0.5 * (static_cast<double>(mesh.boundsMin[1]) + mesh.boundsMax[1]);
    const double cz = 0.5 * (static_cast<double>(mesh.boundsMin[2]) + mesh.boundsMax[2]);
    const double hx = 0.5 * (static_cast<double>(mesh.boundsMax[0]) - mesh.boundsMin[0]);
    const double hy = 0.5 * (static_cast<double>(mesh.boundsMax[1]) - mesh.boundsMin[1]);
    const double hz = 0.5 * (static_cast<double>(mesh.boundsMax[2]) - mesh.boundsMin[2]);
    const double* w = world.data;  // row-major: column j is (w[j], w[4 + j], w[8 + j])
    double scale = 0.0;
    for (int j = 0; j < 3; ++j) {
        const double len = w[j] * w[j] + w[4 + j] * w[4 + j] + w[8 + j] * w[8 + j];
        if (len > scale) scale = len;
    }
    const double radius = std::sqrt(hx * hx + hy * hy + hz * hz) * std::sqrt(scale);
    // Clip-space w of the centre = its distance in front of the camera.
    const auto m = clipFromWorld * world;
    const double depth = m.data[12] * cx + m.data[13] * cy + m.data[14] * cz + m.data[15];
    if (depth <= radius) return NEVER_SMALL;
    return radius * projYScale / depth * 0.5 * static_cast<double>(viewportHeight);
}

/// True if the mesh's bounds lie entirely on the clipped side of one of the
/// world-space planes {nx, ny, nz, d} (Renderer::setClipPlanes(): kept where
/// n.p + d >= 0), so every fragment would be discarded. Exact for affine
/// world matrices: the plane is moved into the mesh's local space and tested
/// against the box's farthest corner. Meshes without bounds are never clipped.
inline bool isClippedAway(const std::vector<std::array<double, 4>>& planes,
                          const systems::leal::vector_math::Matrix4<double>& world,
                          const GpuMesh& mesh) {
    if (!mesh.hasBounds) return false;
    const double* w = world.data;  // row-major: p_world = M p_local + t
    for (const auto& plane : planes) {
        // Local plane: n_l = M^T n, d_l = n.t + d.
        double nl[3];
        for (int j = 0; j < 3; ++j) {
            nl[j] = w[j] * plane[0] + w[4 + j] * plane[1] + w[8 + j] * plane[2];
        }
        const double dl = w[3] * plane[0] + w[7] * plane[1] + w[11] * plane[2] + plane[3];
        double farthest = dl;
        for (int j = 0; j < 3; ++j) {
            farthest += nl[j] * (nl[j] >= 0.0 ? mesh.boundsMax[j] : mesh.boundsMin[j]);
        }
        if (farthest < 0.0) return true;
    }
    return false;
}

} // namespace systems::leal::campello_renderer
