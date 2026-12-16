/* -------------------------------------------------------------------------- *
 *               Smith2018SmoothArticularContactForce.cpp                     *
 * -------------------------------------------------------------------------- *
 * Licensed under the Apache License, Version 2.0 (the "License"); you may    *
 * not use this file except in compliance with the License. You may obtain a  *
 * copy of the License at http://www.apache.org/licenses/LICENSE-2.0.         *
 * -------------------------------------------------------------------------- */

#include "Smith2018SmoothArticularContactForce.h"

#include <OpenSim/Common/Exception.h>
#include <OpenSim/Common/Logger.h>
#include <OpenSim/Simulation/Model/Model.h>

#include <algorithm>
#include <array>
#include <limits>
#include <chrono>
#include <cmath>
#include <map>
#include <mutex>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace OpenSim;
using SimTK::Vec3;

//=============================================================================
// DISTANCE FIELD
//=============================================================================
struct Smith2018SmoothArticularContactForce::DistanceField {
    Vec3 origin{0.0};
    double h = 0.0;          // spacing
    int nx = 0, ny = 0, nz = 0;
    double band = 0.0;
    double mean_thickness = 0.0;
    std::vector<float> phi;  // interpolating cubic B-spline coefficients
    std::vector<float> thick; // smoothing cubic B-spline coefficients (= values)

    std::size_t index(int i, int j, int k) const {
        return (static_cast<std::size_t>(k) * ny + j) * nx + i;
    }

    // Signed distance, its gradient and the target thickness at p.
    void eval(const Vec3& p, double& d, Vec3& grad, double& thickness,
            Vec3& thicknessGrad) const {
        const Vec3 u = (p - origin) / h;
        const int ix = static_cast<int>(std::floor(u[0]));
        const int iy = static_cast<int>(std::floor(u[1]));
        const int iz = static_cast<int>(std::floor(u[2]));
        if (ix < 1 || iy < 1 || iz < 1 || ix + 2 >= nx || iy + 2 >= ny ||
                iz + 2 >= nz) {
            // Outside the grid: the coefficients near its faces are all +band.
            d = band;
            grad = Vec3(0.0);
            thickness = mean_thickness;
            thicknessGrad = Vec3(0.0);
            return;
        }
        double w[3][4], dw[3][4];
        for (int a = 0; a < 3; ++a) {
            const double t = u[a] - std::floor(u[a]);
            const double t2 = t * t, t3 = t2 * t, s = 1.0 - t;
            w[a][0] = s * s * s / 6.0;
            w[a][1] = (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0;
            w[a][2] = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0;
            w[a][3] = t3 / 6.0;
            dw[a][0] = -0.5 * s * s;
            dw[a][1] = 0.5 * (3.0 * t2 - 4.0 * t);
            dw[a][2] = 0.5 * (-3.0 * t2 + 2.0 * t + 1.0);
            dw[a][3] = 0.5 * t2;
        }
        double v = 0.0, gx = 0.0, gy = 0.0, gz = 0.0, th = 0.0;
        double tx = 0.0, ty = 0.0, tz = 0.0;
        for (int c = 0; c < 4; ++c) {
            for (int b = 0; b < 4; ++b) {
                const std::size_t row = index(ix - 1, iy - 1 + b, iz - 1 + c);
                const double wyz = w[1][b] * w[2][c];
                const double dwy = dw[1][b] * w[2][c];
                const double dwz = w[1][b] * dw[2][c];
                for (int a = 0; a < 4; ++a) {
                    const double cf = phi[row + a];
                    v += w[0][a] * wyz * cf;
                    gx += dw[0][a] * wyz * cf;
                    gy += w[0][a] * dwy * cf;
                    gz += w[0][a] * dwz * cf;
                    const double tc = thick[row + a];
                    th += w[0][a] * wyz * tc;
                    tx += dw[0][a] * wyz * tc;
                    ty += w[0][a] * dwy * tc;
                    tz += w[0][a] * dwz * tc;
                }
            }
        }
        d = v;
        grad = Vec3(gx, gy, gz) / h;
        thickness = th;
        thicknessGrad = Vec3(tx, ty, tz) / h;
    }
};

namespace {

// Closest point on triangle abc to p (Ericson, Real-Time Collision Detection
// 5.1.5). region: 0 face, 1-3 vertex a/b/c, 4 edge ab, 5 edge bc, 6 edge ca.
Vec3 closestPointOnTriangle(const Vec3& p, const Vec3& a, const Vec3& b,
        const Vec3& c, int& region) {
    const Vec3 ab = b - a, ac = c - a, ap = p - a;
    const double d1 = ~ab * ap, d2 = ~ac * ap;
    if (d1 <= 0 && d2 <= 0) { region = 1; return a; }
    const Vec3 bp = p - b;
    const double d3 = ~ab * bp, d4 = ~ac * bp;
    if (d3 >= 0 && d4 <= d3) { region = 2; return b; }
    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0) {
        region = 4; return a + (d1 / (d1 - d3)) * ab;
    }
    const Vec3 cp = p - c;
    const double d5 = ~ab * cp, d6 = ~ac * cp;
    if (d6 >= 0 && d5 <= d6) { region = 3; return c; }
    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0) {
        region = 6; return a + (d2 / (d2 - d6)) * ac;
    }
    const double va = d3 * d6 - d5 * d4;
    if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
        region = 5;
        return b + ((d4 - d3) / ((d4 - d3) + (d5 - d6))) * (c - b);
    }
    const double denom = 1.0 / (va + vb + vc);
    region = 0;
    return a + ab * (vb * denom) + ac * (vc * denom);
}

// In-place cubic B-spline interpolation prefilter of one line (mirror
// boundaries; Unser 1999, Thevenaz et al. 2000).
void prefilterLine(std::vector<double>& c) {
    const int n = static_cast<int>(c.size());
    if (n < 2) return;
    const double z = std::sqrt(3.0) - 2.0;
    for (double& x : c) x *= 6.0;
    const int horizon = std::min(n, 30);
    double zk = z, sum = c[0];
    for (int k = 1; k < horizon; ++k) { sum += zk * c[k]; zk *= z; }
    c[0] = sum;
    for (int k = 1; k < n; ++k) c[k] += z * c[k - 1];
    c[n - 1] = (z / (z * z - 1.0)) * (c[n - 1] + z * c[n - 2]);
    for (int k = n - 2; k >= 0; --k) c[k] = z * (c[k + 1] - c[k]);
}

using Field = Smith2018SmoothArticularContactForce::DistanceField;

std::shared_ptr<const Field> buildField(const Smith2018ContactMesh& mesh,
        double spacing, double band) {
    const auto t0 = std::chrono::steady_clock::now();
    const SimTK::PolygonalMesh& pm = mesh.getPolygonalMesh();
    const int nf = pm.getNumFaces();
    const SimTK::Vector_<SimTK::UnitVec3>& fn = mesh.getTriangleNormals();

    // Weld vertices by position (STL files repeat them per face).
    std::vector<Vec3> verts;
    std::vector<std::array<int, 3>> faces(nf);
    {
        std::map<std::array<long long, 3>, int> lookup;
        for (int f = 0; f < nf; ++f) {
            for (int k = 0; k < 3; ++k) {
                const Vec3 v = pm.getVertexPosition(pm.getFaceVertex(f, k));
                const std::array<long long, 3> key{
                    std::llround(v[0] * 1e9), std::llround(v[1] * 1e9),
                    std::llround(v[2] * 1e9)};
                auto it = lookup.find(key);
                if (it == lookup.end()) {
                    it = lookup.emplace(key, static_cast<int>(verts.size())).first;
                    verts.push_back(v);
                }
                faces[f][k] = it->second;
            }
        }
    }
    const int nv = static_cast<int>(verts.size());

    // Pseudonormals (Baerentzen & Aanaes 2005) and boundary features.
    std::map<std::pair<int, int>, std::vector<int>> edgeFaces;
    for (int f = 0; f < nf; ++f)
        for (int k = 0; k < 3; ++k) {
            int a = faces[f][k], b = faces[f][(k + 1) % 3];
            edgeFaces[{std::min(a, b), std::max(a, b)}].push_back(f);
        }
    std::vector<Vec3> vertexNormal(nv, Vec3(0.0));
    std::vector<char> vertexBoundary(nv, 0);
    for (int f = 0; f < nf; ++f)
        for (int k = 0; k < 3; ++k) {
            const int i0 = faces[f][k];
            const Vec3 e1 = verts[faces[f][(k + 1) % 3]] - verts[i0];
            const Vec3 e2 = verts[faces[f][(k + 2) % 3]] - verts[i0];
            const double cosang = std::max(-1.0, std::min(1.0,
                (~e1 * e2) / std::max(1e-30, e1.norm() * e2.norm())));
            vertexNormal[i0] += std::acos(cosang) * Vec3(fn(f));
        }
    for (const auto& ef : edgeFaces)
        if (ef.second.size() == 1) {
            vertexBoundary[ef.first.first] = 1;
            vertexBoundary[ef.first.second] = 1;
        }
    // Per face and local edge k (k -> k+1): pseudonormal, boundary flag.
    std::vector<std::array<Vec3, 3>> edgeNormal(nf);
    std::vector<std::array<char, 3>> edgeBoundary(nf);
    for (int f = 0; f < nf; ++f)
        for (int k = 0; k < 3; ++k) {
            int a = faces[f][k], b = faces[f][(k + 1) % 3];
            const auto& adj = edgeFaces[{std::min(a, b), std::max(a, b)}];
            Vec3 n(0.0);
            for (int g : adj) n += Vec3(fn(g));
            edgeNormal[f][k] = n;
            edgeBoundary[f][k] = adj.size() == 1 ? 1 : 0;
        }

    // Grid covering the mesh plus the band and a margin of constant values.
    Vec3 lo(SimTK::Infinity), hi(-SimTK::Infinity);
    for (const Vec3& v : verts)
        for (int a = 0; a < 3; ++a) {
            lo[a] = std::min(lo[a], v[a]);
            hi[a] = std::max(hi[a], v[a]);
        }
    auto field = std::make_shared<Field>();
    const double pad = band + 4.0 * spacing;
    field->h = spacing;
    field->band = band;
    field->origin = lo - Vec3(pad);
    field->nx = static_cast<int>(std::ceil((hi[0] - lo[0] + 2 * pad) / spacing)) + 1;
    field->ny = static_cast<int>(std::ceil((hi[1] - lo[1] + 2 * pad) / spacing)) + 1;
    field->nz = static_cast<int>(std::ceil((hi[2] - lo[2] + 2 * pad) / spacing)) + 1;
    const std::size_t nn =
        static_cast<std::size_t>(field->nx) * field->ny * field->nz;

    double meanThickness = 0.0;
    for (int f = 0; f < nf; ++f) meanThickness += mesh.getTriangleThickness(f);
    meanThickness /= std::max(1, nf);
    field->mean_thickness = meanThickness;

    std::vector<float> dist(nn, static_cast<float>(band));
    std::vector<float> absd(nn, std::numeric_limits<float>::max());
    std::vector<float> thick(nn, static_cast<float>(meanThickness));

    // Narrow band: each triangle updates the nodes within `band` of its
    // bounding box. Threads own disjoint z-slabs, so no locking is needed.
    const int nThreads = std::max(1u,
        std::min(8u, std::thread::hardware_concurrency()));
    auto work = [&](int kBegin, int kEnd) {
        for (int f = 0; f < nf; ++f) {
            const Vec3& a = verts[faces[f][0]];
            const Vec3& b = verts[faces[f][1]];
            const Vec3& c = verts[faces[f][2]];
            int i0[3], i1[3];
            for (int ax = 0; ax < 3; ++ax) {
                const double mn = std::min({a[ax], b[ax], c[ax]}) - band;
                const double mx = std::max({a[ax], b[ax], c[ax]}) + band;
                i0[ax] = std::max(0, static_cast<int>(std::floor(
                    (mn - field->origin[ax]) / spacing)));
                i1[ax] = static_cast<int>(std::ceil(
                    (mx - field->origin[ax]) / spacing));
            }
            i1[0] = std::min(i1[0], field->nx - 1);
            i1[1] = std::min(i1[1], field->ny - 1);
            i1[2] = std::min(i1[2], field->nz - 1);
            const int kk0 = std::max(i0[2], kBegin);
            const int kk1 = std::min(i1[2], kEnd - 1);
            if (kk0 > kk1) continue;
            const double th = mesh.getTriangleThickness(f);
            for (int k = kk0; k <= kk1; ++k)
                for (int j = i0[1]; j <= i1[1]; ++j)
                    for (int i = i0[0]; i <= i1[0]; ++i) {
                        const Vec3 p = field->origin +
                            spacing * Vec3(i, j, k);
                        int region = 0;
                        const Vec3 q = closestPointOnTriangle(p, a, b, c, region);
                        const Vec3 r = p - q;
                        const double dd = r.norm();
                        if (dd > band) continue;
                        const std::size_t idx = field->index(i, j, k);
                        if (dd >= absd[idx]) continue;
                        Vec3 pn;
                        bool boundary = false;
                        switch (region) {
                        case 0: pn = Vec3(fn(f)); break;
                        case 1: case 2: case 3: {
                            const int vi = faces[f][region - 1];
                            pn = vertexNormal[vi];
                            boundary = vertexBoundary[vi] != 0;
                            break;
                        }
                        default: {
                            const int e = region - 4; // 0 ab, 1 bc, 2 ca
                            pn = edgeNormal[f][e];
                            boundary = edgeBoundary[f][e] != 0;
                        }
                        }
                        const double sgn =
                            (boundary || ~r * pn >= 0.0) ? 1.0 : -1.0;
                        absd[idx] = static_cast<float>(dd);
                        dist[idx] = static_cast<float>(sgn * dd);
                        thick[idx] = static_cast<float>(th);
                    }
        }
    };
    std::vector<std::thread> pool;
    const int slab = (field->nz + nThreads - 1) / nThreads;
    for (int t = 0; t < nThreads; ++t) {
        const int k0 = t * slab, k1 = std::min(field->nz, k0 + slab);
        if (k0 < k1) pool.emplace_back(work, k0, k1);
    }
    for (auto& th : pool) th.join();

    // Interpolating B-spline coefficients of the distance, axis by axis.
    std::vector<double> line;
    auto filterAxis = [&](int axis) {
        const int n[3] = {field->nx, field->ny, field->nz};
        const int a1 = (axis + 1) % 3, a2 = (axis + 2) % 3;
        line.resize(n[axis]);
        for (int u = 0; u < n[a1]; ++u)
            for (int v = 0; v < n[a2]; ++v) {
                int ijk[3];
                ijk[a1] = u; ijk[a2] = v;
                for (int s = 0; s < n[axis]; ++s) {
                    ijk[axis] = s;
                    line[s] = dist[field->index(ijk[0], ijk[1], ijk[2])];
                }
                prefilterLine(line);
                for (int s = 0; s < n[axis]; ++s) {
                    ijk[axis] = s;
                    dist[field->index(ijk[0], ijk[1], ijk[2])] =
                        static_cast<float>(line[s]);
                }
            }
    };
    filterAxis(0);
    filterAxis(1);
    filterAxis(2);
    field->phi = std::move(dist);
    field->thick = std::move(thick);

    const double secs = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();
    log_info("Smith2018SmoothArticularContactForce: distance field for '{}' "
             "({} triangles): {}x{}x{} nodes at {} mm, band {} mm, {:.1f} s.",
        mesh.getName(), nf, field->nx, field->ny, field->nz, spacing * 1e3,
        band * 1e3, secs);
    return field;
}

// Process-wide cache: one field per (mesh geometry, spacing, band), shared by
// model copies and threads.
std::mutex& fieldMutex() { static std::mutex m; return m; }
std::map<std::string, std::shared_ptr<const Field>>& fieldCache() {
    static std::map<std::string, std::shared_ptr<const Field>> c;
    return c;
}

double softplus(double x, double w) {
    return x > 0 ? x + w * std::log1p(std::exp(-x / w))
                 : w * std::log1p(std::exp(x / w));
}
double sigmoid(double x, double w) {
    return x >= 0 ? 1.0 / (1.0 + std::exp(-x / w))
                  : std::exp(x / w) / (1.0 + std::exp(x / w));
}

// Pressure P(x) and energy density W(x) = int_0^x P for an overlap x >= 0.
// Nonlinear laws are extended quadratically (C2) past 95% of their limit.
struct PressureLaw {
    bool linear = true, lumped = false;
    double hC, hT, EC, ET, vC, vT;

    void eval(double x, double& P, double& W) const {
        if (lumped) {
            const double E = 0.5 * (EC + ET), v = 0.5 * (vC + vT);
            const double h = hC + hT;
            const double K = (1.0 - v) * E / ((1.0 + v) * (1.0 - 2.0 * v));
            if (linear) { P = K * x / h; W = 0.5 * K * x * x / h; return; }
            auto f = [&](double s, double& p, double& w, double& dp) {
                p = -K * std::log(1.0 - s / h);
                w = -K * ((s - h) * std::log(1.0 - s / h) - s);
                dp = K / (h - s);
            };
            extend(x, 0.95 * h, f, P, W);
            return;
        }
        const double kC = (1.0 - vC) * EC / ((1.0 + vC) * (1.0 - 2.0 * vC));
        const double kT = (1.0 - vT) * ET / ((1.0 + vT) * (1.0 - 2.0 * vT));
        if (linear) {
            const double a = kC / hC, b = kT / hT;
            const double keff = a * b / (a + b);
            P = keff * x; W = 0.5 * keff * x * x; return;
        }
        // Smith2018 variable nonlinear model:
        //   x = hC (1 - exp(-P/kC)) + hT (1 - exp(-P/kT)), solved by Newton.
        auto f = [&](double s, double& p, double& w, double& dp) {
            double P0 = s / (hC / kC + hT / kT);  // below the root (concave)
            for (int it = 0; it < 100; ++it) {
                const double eC = std::exp(-P0 / kC), eT = std::exp(-P0 / kT);
                const double g = hC * (1 - eC) + hT * (1 - eT) - s;
                const double dg = hC / kC * eC + hT / kT * eT;
                const double step = g / dg;
                P0 -= step;
                if (std::abs(step) <= 1e-14 * (1.0 + std::abs(P0))) break;
            }
            const double eC = std::exp(-P0 / kC), eT = std::exp(-P0 / kT);
            p = P0;
            w = P0 * s - (hC * (P0 - kC * (1 - eC)) + hT * (P0 - kT * (1 - eT)));
            dp = 1.0 / (hC / kC * eC + hT / kT * eT);
        };
        extend(x, 0.95 * (hC + hT), f, P, W);
    }

    template <typename F>
    static void extend(double x, double xs, F f, double& P, double& W) {
        double p, w, dp;
        if (x <= xs) { f(x, p, w, dp); P = p; W = w; return; }
        f(xs, p, w, dp);
        const double dx = x - xs;
        P = p + dp * dx;
        W = w + p * dx + 0.5 * dp * dx * dx;
    }
};

} // namespace

//=============================================================================
// CONSTRUCTION
//=============================================================================
Smith2018SmoothArticularContactForce::Smith2018SmoothArticularContactForce()
    : Force() {
    constructProperties();
}

Smith2018SmoothArticularContactForce::Smith2018SmoothArticularContactForce(
        const std::string& name, Smith2018ContactMesh& target_mesh,
        Smith2018ContactMesh& casting_mesh)
    : Smith2018SmoothArticularContactForce() {
    setName(name);
    connectSocket_target_mesh(target_mesh);
    connectSocket_casting_mesh(casting_mesh);
}

void Smith2018SmoothArticularContactForce::constructProperties() {
    constructProperty_elastic_foundation_formulation("linear");
    constructProperty_use_lumped_contact_model(false);
    constructProperty_force_direction("normal");
    constructProperty_proximity_smoothing_width(2.5e-5);
    constructProperty_distance_field_spacing(5e-4);
    constructProperty_distance_field_band(5e-3);
    constructProperty_smooth_max_pressure_rho(1e-5);
}

void Smith2018SmoothArticularContactForce::extendFinalizeFromProperties() {
    Super::extendFinalizeFromProperties();
    const std::string& ef = get_elastic_foundation_formulation();
    OPENSIM_THROW_IF_FRMOBJ(ef != "linear" && ef != "nonlinear", Exception,
        "elastic_foundation_formulation must be 'linear' or 'nonlinear'.");
    const std::string& dir = get_force_direction();
    OPENSIM_THROW_IF_FRMOBJ(dir != "normal" && dir != "gradient", Exception,
        "force_direction must be 'normal' or 'gradient'.");
    OPENSIM_THROW_IF_FRMOBJ(get_proximity_smoothing_width() <= 0 ||
        get_distance_field_spacing() <= 0 || get_distance_field_band() <= 0,
        Exception, "Smoothing width, field spacing and band must be > 0.");
    _field.reset();
}

void Smith2018SmoothArticularContactForce::extendAddToSystem(
        SimTK::MultibodySystem& system) const {
    Super::extendAddToSystem(system);
    addCacheVariable<Result>("result", Result(), SimTK::Stage::Position);
}

const Smith2018SmoothArticularContactForce::DistanceField&
Smith2018SmoothArticularContactForce::getField() const {
    if (_field) return *_field;
    const auto& mesh = getConnectee<Smith2018ContactMesh>("target_mesh");
    const double spacing = get_distance_field_spacing();
    const double band = get_distance_field_band();
    // Key: geometry (vertex checksum, scaled), thickness and grid settings.
    const SimTK::PolygonalMesh& pm = mesh.getPolygonalMesh();
    double checksum = 0.0, thickSum = 0.0;
    for (int v = 0; v < pm.getNumVertices(); ++v) {
        const Vec3 p = pm.getVertexPosition(v);
        checksum += (v % 97 + 1) * (p[0] + 2.0 * p[1] + 3.0 * p[2]);
    }
    for (int f = 0; f < mesh.getNumFaces(); ++f)
        thickSum += mesh.getTriangleThickness(f);
    std::ostringstream key;
    key.precision(17);
    key << mesh.get_mesh_file() << '|' << pm.getNumFaces() << '|' << checksum
        << '|' << thickSum << '|' << spacing << '|' << band;
    std::lock_guard<std::mutex> lock(fieldMutex());
    auto& cache = fieldCache();
    auto it = cache.find(key.str());
    if (it == cache.end())
        it = cache.emplace(key.str(), buildField(mesh, spacing, band)).first;
    _field = it->second;
    return *_field;
}

//=============================================================================
// CONTACT
//=============================================================================
const Smith2018SmoothArticularContactForce::Result&
Smith2018SmoothArticularContactForce::getResult(const SimTK::State& s) const {
    if (isCacheVariableValid(s, "result"))
        return getCacheVariableValue<Result>(s, "result");

    const auto& casting = getConnectee<Smith2018ContactMesh>("casting_mesh");
    const auto& target = getConnectee<Smith2018ContactMesh>("target_mesh");
    const DistanceField& field = getField();

    const SimTK::Transform X_TC =
        casting.getMeshFrame().findTransformBetween(s, target.getMeshFrame());
    const SimTK::Rotation& R_TC = X_TC.R();

    const int nf = casting.getNumFaces();
    const auto& centers = casting.getTriangleCenters();
    const auto& normals = casting.getTriangleNormals();
    const auto& areas = casting.getTriangleAreas();
    const double w = get_proximity_smoothing_width();
    const bool gradientDir = get_force_direction() == "gradient";

    PressureLaw law;
    law.linear = get_elastic_foundation_formulation() == "linear";
    law.lumped = get_use_lumped_contact_model();
    law.ET = target.getTriangleElasticModulus(0);
    law.vT = target.getTrianglePoissonsRatio(0);

    Result r;
    r.proximity.resize(nf);
    r.pressure.resize(nf);
    r.proximity = 0.0;
    r.pressure = 0.0;
    Vec3 F_C(0.0), M_C(0.0);
    double sumSig = 0.0, sumSigP = 0.0, maxP = 0.0, energy = 0.0;

    for (int i = 0; i < nf; ++i) {
        const Vec3 c_T = X_TC.shiftFrameStationToBase(centers(i));
        double phi, hT;
        Vec3 grad, gradH;
        field.eval(c_T, phi, grad, hT, gradH);
        const double d = -phi;
        if (d < -40.0 * w) continue; // sigmoid < 5e-18
        const double x = softplus(d, w);
        const double sig = sigmoid(d, w);
        law.hC = casting.getTriangleThickness(i);
        law.hT = std::max(hT, 1e-5);
        law.EC = casting.getTriangleElasticModulus(i);
        law.vC = casting.getTrianglePoissonsRatio(i);
        double P, Wd;
        law.eval(x, P, Wd);
        const double p = P * sig;  // = dU/dd / area
        const double A = areas(i);
        Vec3 f_C;  // force on the casting triangle, casting frame
        if (gradientDir) {
            // Exactly -dU/dc for U = A W(softplus(-phi(c)), hT(c)): the
            // distance term plus the term from the varying target thickness.
            double dWdh = 0.0;
            if (hT > 1e-5) {
                const double dh = 1e-6 * law.hT;
                double Pp, Wp, Pm, Wm;
                law.hT = hT + dh; law.eval(x, Pp, Wp);
                law.hT = hT - dh; law.eval(x, Pm, Wm);
                law.hT = hT;
                dWdh = (Wp - Wm) / (2.0 * dh);
            }
            f_C = ~R_TC * (A * (p * grad - dWdh * gradH));
        } else {
            f_C = -p * A * Vec3(normals(i));
        }
        F_C += f_C;
        M_C += SimTK::cross(centers(i), f_C);
        r.proximity(i) = x;
        r.pressure(i) = p;
        energy += A * Wd;
        sumSig += A * sig;
        sumSigP += A * sig * p;
        maxP = std::max(maxP, p);
    }

    // Smooth contact statistics (area-weighted by the contact sigmoid).
    // Kreisselmeier-Steinhauser smooth max, area-weighted over the
    // triangles in contact (sigmoid weights), offset by the max for overflow.
    double ks = 0.0;
    if (sumSig > 0.0) {
        const double rho = get_smooth_max_pressure_rho();
        double sumExp = 0.0;
        for (int i = 0; i < nf; ++i) {
            if (r.pressure(i) <= 0.0) continue;
            sumExp += areas(i) * std::exp(rho * (r.pressure(i) - maxP));
        }
        double sumA = 0.0;
        for (int i = 0; i < nf; ++i)
            if (r.pressure(i) > 0.0) sumA += areas(i);
        ks = std::max(0.0, maxP + std::log(sumExp / sumA) / rho);
    }

    r.force_on_casting = F_C;
    r.moment_on_casting = M_C;
    r.force_on_target = -(R_TC * F_C);
    r.moment_on_target =
        SimTK::cross(X_TC.p(), r.force_on_target) - R_TC * M_C;
    r.contact_area = sumSig;
    r.mean_pressure = sumSig > 0 ? sumSigP / sumSig : 0.0;
    r.max_pressure = maxP;
    r.smooth_max_pressure = ks;
    r.potential_energy = energy;

    setCacheVariableValue<Result>(s, "result", r);
    return getCacheVariableValue<Result>(s, "result");
}

void Smith2018SmoothArticularContactForce::computeForce(const SimTK::State& s,
        SimTK::Vector_<SimTK::SpatialVec>& bodyForces,
        SimTK::Vector& /*generalizedForces*/) const {
    const Result& r = getResult(s);
    const auto& casting = getConnectee<Smith2018ContactMesh>("casting_mesh");
    const auto& target = getConnectee<Smith2018ContactMesh>("target_mesh");
    const PhysicalFrame& cf = casting.getMeshFrame();
    const PhysicalFrame& tf = target.getMeshFrame();
    const SimTK::Rotation& R_GC = cf.getTransformInGround(s).R();
    const Vec3 F_G = R_GC * r.force_on_casting;
    const Vec3 M_G = R_GC * r.moment_on_casting;
    // Casting body: wrench about the casting mesh origin.
    applyForceToPoint(s, cf, Vec3(0.0), F_G, bodyForces);
    applyTorque(s, cf, M_G, bodyForces);
    // Target body: equal and opposite, about the same point.
    const Vec3 p_T = cf.findTransformBetween(s, tf).p();
    applyForceToPoint(s, tf, p_T, -F_G, bodyForces);
    applyTorque(s, tf, -M_G, bodyForces);
}

double Smith2018SmoothArticularContactForce::computePotentialEnergy(
        const SimTK::State& s) const {
    return getResult(s).potential_energy;
}

double Smith2018SmoothArticularContactForce::calcTargetSignedDistance(
        const Vec3& point, Vec3& gradient) const {
    double d, h;
    Vec3 gh;
    getField().eval(point, d, gradient, h, gh);
    return d;
}

//=============================================================================
// OUTPUTS
//=============================================================================
Vec3 Smith2018SmoothArticularContactForce::getContactForce(
        const SimTK::State& s) const { return getResult(s).force_on_target; }
Vec3 Smith2018SmoothArticularContactForce::getContactMoment(
        const SimTK::State& s) const { return getResult(s).moment_on_target; }
double Smith2018SmoothArticularContactForce::getContactForceMagnitude(
        const SimTK::State& s) const {
    return getResult(s).force_on_target.norm();
}
double Smith2018SmoothArticularContactForce::getContactArea(
        const SimTK::State& s) const { return getResult(s).contact_area; }
double Smith2018SmoothArticularContactForce::getMeanPressure(
        const SimTK::State& s) const { return getResult(s).mean_pressure; }
double Smith2018SmoothArticularContactForce::getMaxPressure(
        const SimTK::State& s) const { return getResult(s).max_pressure; }
double Smith2018SmoothArticularContactForce::getSmoothMaxPressure(
        const SimTK::State& s) const {
    return getResult(s).smooth_max_pressure;
}
double Smith2018SmoothArticularContactForce::getContactEnergy(
        const SimTK::State& s) const { return getResult(s).potential_energy; }
SimTK::Vector Smith2018SmoothArticularContactForce::getCastingTriangleProximity(
        const SimTK::State& s) const { return getResult(s).proximity; }
SimTK::Vector Smith2018SmoothArticularContactForce::getCastingTrianglePressure(
        const SimTK::State& s) const { return getResult(s).pressure; }
double Smith2018SmoothArticularContactForce::getContactForceComponent(
        const SimTK::State& s, int i) const {
    return getResult(s).force_on_target[i];
}
double Smith2018SmoothArticularContactForce::getContactMomentComponent(
        const SimTK::State& s, int i) const {
    return getResult(s).moment_on_target[i];
}

OpenSim::Array<std::string>
Smith2018SmoothArticularContactForce::getRecordLabels() const {
    OpenSim::Array<std::string> labels("");
    const std::string n = getName();
    for (const char* a : {"x", "y", "z"})
        labels.append(n + ".contact_force_" + a);
    for (const char* a : {"x", "y", "z"})
        labels.append(n + ".contact_moment_" + a);
    labels.append(n + ".contact_area");
    labels.append(n + ".mean_pressure");
    labels.append(n + ".max_pressure");
    labels.append(n + ".contact_energy");
    return labels;
}

OpenSim::Array<double> Smith2018SmoothArticularContactForce::getRecordValues(
        const SimTK::State& s) const {
    const Result& r = getResult(s);
    OpenSim::Array<double> v(0.0);
    for (int i = 0; i < 3; ++i) v.append(r.force_on_target[i]);
    for (int i = 0; i < 3; ++i) v.append(r.moment_on_target[i]);
    v.append(r.contact_area);
    v.append(r.mean_pressure);
    v.append(r.max_pressure);
    v.append(r.potential_energy);
    return v;
}
