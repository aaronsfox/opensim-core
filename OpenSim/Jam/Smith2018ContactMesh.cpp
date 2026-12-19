/* -------------------------------------------------------------------------- *
 *                      Smith2018ContactMesh.cpp                              *
 * -------------------------------------------------------------------------- *
 * The OpenSim API is a toolkit for musculoskeletal modeling and simulation.  *
 * See http://opensim.stanford.edu and the NOTICE file for more information.  *
 * OpenSim is developed at Stanford University and supported by the US        *
 * National Institutes of Health (U54 GM072970, R24 HD065690) and by DARPA    *
 * through the Warrior Web program.                                           *
 *                                                                            *
 * Author(s): Colin Smith                                                     *
 *                                                                            *
 * Licensed under the Apache License, Version 2.0 (the "License"); you may    *
 * not use this file except in compliance with the License. You may obtain a  *
 * copy of the License at http://www.apache.org/licenses/LICENSE-2.0.         *
 *                                                                            *
 * Unless required by applicable law or agreed to in writing, software        *
 * distributed under the License is distributed on an "AS IS" BASIS,          *
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.   *
 * See the License for the specific language governing permissions and        *
 * limitations under the License.                                             *
 * -------------------------------------------------------------------------- */

#include "Smith2018ContactMesh.h"
#include <OpenSim/Common/Logger.h>
#include <OpenSim/Common/Object.h>
#include <OpenSim/Common/ScaleSet.h>
#include <OpenSim/Simulation/Model/Model.h>
#include <OpenSim/Simulation/Model/ModelVisualizer.h>
#include <OpenSim/Simulation/Model/PhysicalOffsetFrame.h>
#include <OpenSim/Simulation/SimbodyEngine/Body.h>
#include <simmath/internal/ContactGeometry.h>
#include <simmath/internal/OBBTree.h>
#include <simmath/internal/OrientedBoundingBox.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <set>

using namespace OpenSim;

//=============================================================================
// CONSTRUCTORS
//=============================================================================
Smith2018ContactMesh::Smith2018ContactMesh() {
    setNull();
    constructProperties();
    _mesh_is_cached = false;
}

Smith2018ContactMesh::Smith2018ContactMesh(const std::string& name,
    const std::string& mesh_file, const PhysicalFrame& parent_frame)
    : ContactGeometry(parent_frame) {
    setNull();
    constructProperties();
    _mesh_is_cached = false;

    setName(name);
    set_mesh_file(mesh_file);
    updSocket<PhysicalFrame>("scale_frame").connect(parent_frame);
}

Smith2018ContactMesh::Smith2018ContactMesh(const std::string& name,
    const std::string& mesh_file, const PhysicalFrame& frame,
    const SimTK::Vec3& location, const SimTK::Vec3& orientation)
    : ContactGeometry(location, orientation, frame) {
    setNull();
    constructProperties();
    _mesh_is_cached = false;

    setName(name);
    set_mesh_file(mesh_file);
    updSocket<PhysicalFrame>("scale_frame").connect(frame);
}

Smith2018ContactMesh::Smith2018ContactMesh(const std::string& name,
    const std::string& mesh_file, const PhysicalFrame& frame,
    const SimTK::Vec3& location, const SimTK::Vec3& orientation,
    bool use_variable_thickness,
    const std::string& mesh_back_file,
    double min_thickness, double max_thickness)
    : Smith2018ContactMesh(name, mesh_file, frame, location, orientation) {
    set_use_variable_thickness(use_variable_thickness);
    set_mesh_back_file(mesh_back_file);
    set_min_thickness(min_thickness);
    set_max_thickness(max_thickness);
}

void Smith2018ContactMesh::setNull() {
    setAuthors("Colin Smith");
    setReferences(
        "Smith, C. R., Won Choi, K., Negrut, D., & Thelen, D. G. (2018). "
        "Efficient computation of cartilage contact pressures within dynamic "
        "simulations of movement. Computer Methods in Biomechanics and "
        "Biomedical Engineering: Imaging & Visualization, 6(5), 491-498.");
}

void Smith2018ContactMesh::constructProperties() {
    constructProperty_mesh_file("");
    constructProperty_elastic_modulus(1000000.0);
    constructProperty_poissons_ratio(0.5);
    constructProperty_thickness(0.005);
    constructProperty_use_variable_thickness(false);
    constructProperty_mesh_back_file("");
    constructProperty_min_thickness(0.001);
    constructProperty_max_thickness(0.01);
    constructProperty_scale_factors(SimTK::Vec3(1.0));
}

void Smith2018ContactMesh::extendScale(
    const SimTK::State& s, const ScaleSet& scaleSet) {
    Super::extendScale(s, scaleSet);
    SimTK::Vec3 scale_factors = getScaleFactors(
        scaleSet, getConnectee<PhysicalFrame>("scale_frame"));

    set_scale_factors(scale_factors);
    _mesh_is_cached = false;
}

void Smith2018ContactMesh::extendFinalizeFromProperties() {
    Super::extendFinalizeFromProperties();
    if (!_mesh_is_cached && !get_mesh_file().empty()) {
        initializeMesh();
    } else if (_mesh_is_cached && !isObjectUpToDateWithProperties()) {
        // The geometry cache survives copies (the flag is copied with the
        // object), so refresh the per-triangle material arrays here or a
        // changed elastic_modulus/thickness/poissons_ratio is ignored.
        updateTriangleMaterialProperties();
    }

    if (!_full_mesh_file_path.empty() && !isObjectUpToDateWithProperties()) {
        _decorative_mesh.reset(
            new SimTK::DecorativeMeshFile(_full_mesh_file_path.c_str()));
        _decorative_mesh->setScaleFactors(get_scale_factors());
    }
}

void Smith2018ContactMesh::extendConnectToModel(Model& model) {
    Super::extendConnectToModel(model);

    if (!hasComponent("mesh_frame")) {
        auto* mesh_frame =
            new PhysicalOffsetFrame(getFrame(), SimTK::Transform());
        mesh_frame->setName("mesh_frame");
        mesh_frame->set_translation(get_location());
        mesh_frame->set_orientation(get_orientation());

        adoptSubcomponent(mesh_frame);
        setNextSubcomponentInSystem(*mesh_frame);
    } else {
        auto& mesh_frame = updComponent<PhysicalOffsetFrame>("mesh_frame");
        mesh_frame.setParentFrame(getFrame());
        mesh_frame.set_translation(get_location());
        mesh_frame.set_orientation(get_orientation());
    }
}

std::string Smith2018ContactMesh::findMeshFile(const std::string& file) {
    const Component* rootModel = nullptr;
    if (!hasOwner()) {
        log_error("Smith2018ContactMesh {} not connected to model...ignoring",
            getName());
        OPENSIM_THROW(Exception,
            "Smith2018ContactMesh '" + getName() + "' is not connected to a Model.");
    }
    const Component* owner = &getOwner();
    while (owner != nullptr) {
        if (dynamic_cast<const Model*>(owner) != nullptr) {
            rootModel = owner;
            break;
        }
        if (owner->hasOwner()) {
            owner = &(owner->getOwner());
        } else {
            break;
        }
    }

    if (rootModel == nullptr) {
        log_error("Smith2018ContactMesh {} not connected to model...ignoring",
            getName());
        OPENSIM_THROW(Exception,
            "Smith2018ContactMesh '" + getName() + "' has no owning Model.");
    }

    if (file.empty() || file.compare(PropertyStr::getDefaultStr()) == 0) {
        log_error("No mesh_file property defined in Smith2018ContactMesh: {}",
            getName());
        OPENSIM_THROW(Exception,
            "No mesh_file property defined in Smith2018ContactMesh '" + getName() + "'.");
    }

    bool isAbsolutePath;
    std::string directory, fileName, extension;
    SimTK::Pathname::deconstructPathname(
        file, isAbsolutePath, directory, fileName, extension);
    const std::string lowerExtension = SimTK::String::toLower(extension);
    if (lowerExtension != ".vtp" && lowerExtension != ".obj" &&
        lowerExtension != ".stl") {
        log_error("Smith2018ContactMesh ignoring '{}'; only .vtp, .stl, and "
                  ".obj files currently supported.", file);
        OPENSIM_THROW(Exception,
            "Unsupported mesh file extension for '" + file + "'.");
    }

    SimTK::Array_<std::string> attempts;
    const Model& model = dynamic_cast<const Model&>(*rootModel);
    bool foundIt = ModelVisualizer::findGeometryFile(
        model, file, isAbsolutePath, attempts);

    if (!foundIt) {
        log_error("Couldn't find file '{}'.", file);
        log_error("The following locations were tried:");
        for (unsigned i = 0; i < attempts.size(); ++i) {
            log_error("{}", attempts[i]);
        }
        if (!isAbsolutePath &&
            !SimTK::Pathname::environmentVariableExists("OPENSIM_HOME")) {
            log_debug("Set environment variable OPENSIM_HOME to search "
                      "$OPENSIM_HOME/Geometry.");
        }
        OPENSIM_THROW(Exception,
            "Smith2018ContactMesh couldn't find mesh file '" + file + "'.");
    }

    try {
        std::ifstream objFile;
        objFile.open(attempts.back().c_str());
    } catch (const std::exception& e) {
        log_warn("Smith2018ContactMesh couldn't open {} because: {}",
            attempts.back(), e.what());
        OPENSIM_THROW(Exception,
            "Failed to open mesh file '" + attempts.back() + "'.");
    }

    return attempts.back();
}

void Smith2018ContactMesh::initializeMesh() {
    _mesh_is_cached = true;
    _mesh.clear();
    _mesh_back.clear();

    _obb = OBBTreeNode();
    _back_obb = OBBTreeNode();

    _full_mesh_file_path = findMeshFile(get_mesh_file());
    _mesh.loadFile(_full_mesh_file_path);

    // Scale Mesh
    const SimTK::Real xscale = get_scale_factors()(0);
    const SimTK::Real yscale = get_scale_factors()(1);
    const SimTK::Real zscale = get_scale_factors()(2);

    SimTK::Rotation scale_rot;
    scale_rot.set(0, 0, xscale);
    scale_rot.set(1, 1, yscale);
    scale_rot.set(2, 2, zscale);
    SimTK::Transform scale_transform(scale_rot, SimTK::Vec3(0.0));
    _mesh.transformMesh(scale_transform);

    // Allocate space
    _tri_center.resize(_mesh.getNumFaces());
    _tri_normal.resize(_mesh.getNumFaces());
    _tri_area.resize(_mesh.getNumFaces());
    _tri_thickness.resize(_mesh.getNumFaces());
    _tri_elastic_modulus.resize(_mesh.getNumFaces());
    _tri_poissons_ratio.resize(_mesh.getNumFaces());

    _vertex_locations.resize(_mesh.getNumVertices());
    _face_vertex_locations.resize(_mesh.getNumFaces(), 3);

    _regional_tri_ind.assign(6, std::vector<int>{});
    _regional_n_tri.assign(6, 0);

    // Compute Mesh Properties
    for (int i = 0; i < _mesh.getNumFaces(); ++i) {
        int v1_i = _mesh.getFaceVertex(i, 0);
        int v2_i = _mesh.getFaceVertex(i, 1);
        int v3_i = _mesh.getFaceVertex(i, 2);

        SimTK::Vec3 v1 = _mesh.getVertexPosition(v1_i);
        SimTK::Vec3 v2 = _mesh.getVertexPosition(v2_i);
        SimTK::Vec3 v3 = _mesh.getVertexPosition(v3_i);

        // Triangle Center
        _tri_center(i) = (v1 + v2 + v3) / 3.0;

        // Triangle Normal
        SimTK::Vec3 e1 = v3 - v1;
        SimTK::Vec3 e2 = v2 - v1;
        SimTK::Vec3 cross = SimTK::cross(e1, e2);
        double mag = cross.norm();

        for (int j = 0; j < 3; ++j) {
            _tri_normal(i).set(j, -cross[j] / mag);
        }

        // Triangle Area (Heron's formula)
        double s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (int j = 0; j < 3; ++j) {
            s1 += (v2[j] - v1[j]) * (v2[j] - v1[j]);
            s2 += (v3[j] - v2[j]) * (v3[j] - v2[j]);
            s3 += (v1[j] - v3[j]) * (v1[j] - v3[j]);
        }
        s1 = std::sqrt(s1);
        s2 = std::sqrt(s2);
        s3 = std::sqrt(s3);
        double s = (s1 + s2 + s3) / 2.0;
        _tri_area[i] = std::sqrt(std::max(0.0, s * (s - s1) * (s - s2) * (s - s3)));

        // Regional triangle indices
        for (int j = 0; j < 3; ++j) {
            if (_tri_center(i)(j) < 0.0) {
                _regional_tri_ind[j * 2].push_back(i);
                _regional_n_tri[j * 2]++;
            } else {
                _regional_tri_ind[j * 2 + 1].push_back(i);
                _regional_n_tri[j * 2 + 1]++;
            }
        }
    }

    // Vertex Locations
    for (int i = 0; i < _mesh.getNumVertices(); ++i) {
        _vertex_locations(i) = _mesh.getVertexPosition(i);
    }

    // Face Vertex Locations
    for (int i = 0; i < _mesh.getNumFaces(); ++i) {
        for (int j = 0; j < 3; ++j) {
            int v_ind = _mesh.getFaceVertex(i, j);
            _face_vertex_locations(i, j) = _mesh.getVertexPosition(v_ind);
        }
    }

    // Vertex Connectivity
    std::vector<std::vector<int>> ver_tri_ind(_mesh.getNumVertices());
    std::vector<int> ver_nTri(_mesh.getNumVertices(), 0);

    for (int i = 0; i < _mesh.getNumFaces(); ++i) {
        for (int j = 0; j < 3; ++j) {
            int ver = _mesh.getFaceVertex(i, j);
            ver_tri_ind[ver].push_back(i);
            ver_nTri[ver]++;
        }
    }

    // Triangle Neighbors
    _tri_neighbors.assign(_mesh.getNumFaces(), std::set<int>{});

    for (int i = 0; i < _mesh.getNumFaces(); ++i) {
        for (int j = 0; j < 3; ++j) {
            int ver = _mesh.getFaceVertex(i, j);
            for (int k = 0; k < ver_nTri[ver]; ++k) {
                int tri = ver_tri_ind[ver][k];
                if (tri == i) {
                    continue;
                }
                _tri_neighbors[i].insert(tri);
            }
        }
    }

    // Construct OBB Tree
    SimTK::Array_<int> allFaces(_mesh.getNumFaces());
    for (int i = 0; i < _mesh.getNumFaces(); ++i) {
        allFaces[i] = i;
    }
    createObbTree(_obb, _mesh, allFaces);

    updateTriangleMaterialProperties();
}

void Smith2018ContactMesh::updateTriangleMaterialProperties() {
    if (get_use_variable_thickness()) {
        computeVariableThickness();
    } else {
        _tri_thickness = get_thickness();
    }
    _tri_elastic_modulus = get_elastic_modulus();
    _tri_poissons_ratio = get_poissons_ratio();
}

void Smith2018ContactMesh::computeVariableThickness() {
    const double min_thickness = get_min_thickness();
    const double max_thickness = get_max_thickness();

    std::string file = findMeshFile(get_mesh_back_file());
    _mesh_back.loadFile(file);

    const SimTK::Real xscale = get_scale_factors()(0);
    const SimTK::Real yscale = get_scale_factors()(1);
    const SimTK::Real zscale = get_scale_factors()(2);

    SimTK::Rotation scale_rot;
    scale_rot.set(0, 0, xscale);
    scale_rot.set(1, 1, yscale);
    scale_rot.set(2, 2, zscale);
    SimTK::Transform scale_transform(scale_rot, SimTK::Vec3(0.0));
    _mesh_back.transformMesh(scale_transform);

    SimTK::Array_<int> allFaces(_mesh_back.getNumFaces());
    for (int i = 0; i < _mesh_back.getNumFaces(); ++i) {
        allFaces[i] = i;
    }
    createObbTree(_back_obb, _mesh_back, allFaces);

    for (int i = 0; i < _mesh.getNumFaces(); ++i) {
        int tri = -1;
        SimTK::Vec3 intersection_point;
        double depth = 0.0;

        if (_back_obb.rayIntersectOBB(_mesh_back,
                _tri_center(i), -_tri_normal(i), tri, intersection_point, depth)) {
            if (depth < min_thickness) {
                depth = min_thickness;
            } else if (depth > max_thickness) {
                depth = min_thickness;
            }
        } else {
            depth = min_thickness;
        }
        _tri_thickness(i) = depth;
    }
}

void Smith2018ContactMesh::generateDecorations(
    bool fixed, const ModelDisplayHints& hints, const SimTK::State& state,
    SimTK::Array_<SimTK::DecorativeGeometry>& geometry) const {
    Super::generateDecorations(fixed, hints, state, geometry);

    if (fixed) { return; }
    if (!get_Appearance().get_visible()) { return; }
    if (!hints.get_show_contact_geometry()) { return; }

    if (_decorative_mesh.get() == nullptr) {
        return;
    }

    try {
        _decorative_mesh->getMesh();
    } catch (const std::exception& e) {
        log_warn("Visualizer couldn't open {} because: {}",
            get_mesh_file(), e.what());
        _decorative_mesh.reset();
        return;
    }

    const auto& X_BF = getFrame().findTransformInBaseFrame();
    const auto& X_FP = getTransform();
    const auto X_BP = X_BF * X_FP;

    _decorative_mesh->setTransform(X_BP);
    _decorative_mesh->setBodyId(getFrame().getMobilizedBodyIndex());
    _decorative_mesh->setColor(get_Appearance().get_color());
    _decorative_mesh->setOpacity(get_Appearance().get_opacity());

    if (get_Appearance().get_visible()) {
        _decorative_mesh->setRepresentation(
            static_cast<VisualRepresentation>(
                get_Appearance().get_representation()));
    } else {
        _decorative_mesh->setRepresentation(SimTK::DecorativeGeometry::Hide);
    }

    geometry.push_back(*_decorative_mesh);
}

void Smith2018ContactMesh::createObbTree(
    OBBTreeNode& node, const SimTK::PolygonalMesh& mesh,
    const SimTK::Array_<int>& faceIndices) {
    node._numTriangles = static_cast<int>(faceIndices.size());

    std::set<int> vertexIndices;
    for (int i = 0; i < static_cast<int>(faceIndices.size()); ++i) {
        for (int j = 0; j < 3; ++j) {
            vertexIndices.insert(mesh.getFaceVertex(faceIndices[i], j));
        }
    }
    SimTK::Vector_<SimTK::Vec3> points(static_cast<int>(vertexIndices.size()));
    int index = 0;
    for (int vIdx : vertexIndices) {
        points[index++] = mesh.getVertexPosition(vIdx);
    }
    node._bounds = SimTK::OrientedBoundingBox(points);

    if (faceIndices.size() > 3) {
        int axisOrder[3];
        const SimTK::Vec3& size = node._bounds.getSize();
        if (size[0] > size[1]) {
            if (size[0] > size[2]) {
                axisOrder[0] = 0;
                if (size[1] > size[2]) {
                    axisOrder[1] = 1;
                    axisOrder[2] = 2;
                } else {
                    axisOrder[1] = 2;
                    axisOrder[2] = 1;
                }
            } else {
                axisOrder[0] = 2;
                axisOrder[1] = 0;
                axisOrder[2] = 1;
            }
        } else if (size[0] > size[2]) {
            axisOrder[0] = 1;
            axisOrder[1] = 0;
            axisOrder[2] = 2;
        } else {
            if (size[1] > size[2]) {
                axisOrder[0] = 1;
                axisOrder[1] = 2;
            } else {
                axisOrder[0] = 2;
                axisOrder[1] = 1;
            }
            axisOrder[2] = 0;
        }

        for (int i = 0; i < 3; ++i) {
            SimTK::Array_<int> child1Indices, child2Indices;
            splitObbAxis(mesh, faceIndices, child1Indices, child2Indices,
                axisOrder[i]);
            if (child1Indices.size() > 0 && child2Indices.size() > 0) {
                node._child1 = new OBBTreeNode();
                node._child2 = new OBBTreeNode();
                createObbTree(*node._child1, mesh, child1Indices);
                createObbTree(*node._child2, mesh, child2Indices);
                return;
            }
        }
    }

    node._triangles.insert(
        node._triangles.begin(), faceIndices.begin(), faceIndices.end());
}

void Smith2018ContactMesh::splitObbAxis(
    const SimTK::PolygonalMesh& mesh, const SimTK::Array_<int>& parentIndices,
    SimTK::Array_<int>& child1Indices, SimTK::Array_<int>& child2Indices,
    int axis) {
    SimTK::Vector minExtent(static_cast<int>(parentIndices.size()));
    SimTK::Vector maxExtent(static_cast<int>(parentIndices.size()));
    SimTK::Array_<int> vertexIndices(3);

    for (int i = 0; i < static_cast<int>(parentIndices.size()); ++i) {
        for (int j = 0; j < 3; ++j) {
            vertexIndices[j] = mesh.getFaceVertex(parentIndices[i], j);
        }
        SimTK::Real minVal = mesh.getVertexPosition(vertexIndices[0])(axis);
        SimTK::Real maxVal = mesh.getVertexPosition(vertexIndices[0])(axis);
        minVal = std::min(minVal, mesh.getVertexPosition(vertexIndices[1])(axis));
        maxVal = std::max(maxVal, mesh.getVertexPosition(vertexIndices[1])(axis));
        minExtent[i] =
            std::min(minVal, mesh.getVertexPosition(vertexIndices[2])(axis));
        maxExtent[i] =
            std::max(maxVal, mesh.getVertexPosition(vertexIndices[2])(axis));
    }

    SimTK::Real split = (SimTK::median(minExtent) + SimTK::median(maxExtent)) / 2;

    for (int i = 0; i < static_cast<int>(parentIndices.size()); ++i) {
        if (maxExtent[i] <= split) {
            child1Indices.push_back(parentIndices[i]);
        } else if (minExtent[i] >= split) {
            child2Indices.push_back(parentIndices[i]);
        } else if (0.5 * (minExtent[i] + maxExtent[i]) <= split) {
            child1Indices.push_back(parentIndices[i]);
        } else {
            child2Indices.push_back(parentIndices[i]);
        }
    }
}

bool Smith2018ContactMesh::rayIntersectMesh(
    const SimTK::Vec3& origin, const SimTK::UnitVec3& direction,
    const double& min_proximity, const double& max_proximity,
    int& tri, SimTK::Vec3& intersection_point, SimTK::Real& distance) const {
    if (_obb.rayIntersectOBB(
            _mesh, origin, direction, tri, intersection_point, distance)) {
        if ((distance > min_proximity) && (distance < max_proximity)) {
            return true;
        }
    }

    if (min_proximity < 0.0) {
        if (_obb.rayIntersectOBB(
                _mesh, origin, -direction, tri, intersection_point, distance)) {
            distance = -distance;
            if ((distance > min_proximity) && (distance < max_proximity)) {
                return true;
            }
        }
    }

    distance = -1.0;
    intersection_point = SimTK::Vec3(-1.0);
    return false;
}

void Smith2018ContactMesh::printMeshDebugInfo() const {
    log_trace("Mesh Properties: {}", getName());
    log_trace("{:<10} {:<15} {:<15} {:<15} {:<15} {:<35} {:<35}",
        "Tri #", "Area", "Thickness", "Elastic Modulus", "Poissons Ratio",
        "Center", "Normal");

    const SimTK::Vector& area = getTriangleAreas();
    const SimTK::Vector_<SimTK::Vec3>& center = getTriangleCenters();
    const SimTK::Vector_<SimTK::UnitVec3>& normal = getTriangleNormals();

    for (int i = 0; i < getNumFaces(); ++i) {
        log_trace("{:<10} {:<15} {:<15} {:<15} {:<15} {:<35} {:<35}",
            i, area(i), getTriangleThickness(i), getTriangleElasticModulus(i),
            getTrianglePoissonsRatio(i), center(i), SimTK::Vec3(normal(i)));
    }
}

//=============================================================================
//               Smith2018ContactMesh :: OBBTreeNode
//=============================================================================
Smith2018ContactMesh::OBBTreeNode::OBBTreeNode(const OBBTreeNode& copy)
    : _bounds(copy._bounds), _triangles(copy._triangles),
      _numTriangles(copy._numTriangles) {
    if (copy._child1 == nullptr) {
        _child1 = nullptr;
        _child2 = nullptr;
    } else {
        _child1 = new OBBTreeNode(*copy._child1);
        _child2 = new OBBTreeNode(*copy._child2);
    }
}

Smith2018ContactMesh::OBBTreeNode&
Smith2018ContactMesh::OBBTreeNode::operator=(const OBBTreeNode& copy) {
    if (this == &copy) {
        return *this;
    }
    delete _child1;
    delete _child2;
    _child1 = nullptr;
    _child2 = nullptr;

    _bounds = copy._bounds;
    _triangles = copy._triangles;
    _numTriangles = copy._numTriangles;

    if (copy._child1 != nullptr) {
        _child1 = new OBBTreeNode(*copy._child1);
        _child2 = new OBBTreeNode(*copy._child2);
    }
    return *this;
}

Smith2018ContactMesh::OBBTreeNode::~OBBTreeNode() {
    delete _child1;
    delete _child2;
}

bool Smith2018ContactMesh::OBBTreeNode::rayIntersectOBB(
    const SimTK::PolygonalMesh& mesh,
    const SimTK::Vec3& origin, const SimTK::UnitVec3& direction,
    int& tri_index, SimTK::Vec3& intersection_point, double& distance) const {
    if (_child1 != nullptr) {
        SimTK::Real child1distance = 0.0, child2distance = 0.0;
        bool child1intersects =
            _child1->_bounds.intersectsRay(origin, direction, child1distance);
        bool child2intersects =
            _child2->_bounds.intersectsRay(origin, direction, child2distance);

        if (child1intersects) {
            if (child2intersects) {
                if (child1distance < child2distance) {
                    child1intersects = _child1->rayIntersectOBB(mesh, origin,
                        direction, tri_index, intersection_point, child1distance);
                    if (!child1intersects || child2distance < child1distance) {
                        child2intersects = _child2->rayIntersectOBB(mesh, origin,
                            direction, tri_index, intersection_point, child2distance);
                    }
                } else {
                    child2intersects = _child2->rayIntersectOBB(mesh, origin,
                        direction, tri_index, intersection_point, child2distance);
                    if (!child2intersects || child1distance < child2distance) {
                        child1intersects = _child1->rayIntersectOBB(mesh, origin,
                            direction, tri_index, intersection_point, child1distance);
                    }
                }
            } else {
                child1intersects = _child1->rayIntersectOBB(mesh, origin,
                    direction, tri_index, intersection_point, child1distance);
            }
        } else if (child2intersects) {
            child2intersects = _child2->rayIntersectOBB(mesh, origin,
                direction, tri_index, intersection_point, child2distance);
        }

        if (child1intersects) {
            if (!child2intersects || child1distance < child2distance) {
                distance = child1distance;
                return true;
            }
        }
        if (child2intersects) {
            distance = child2distance;
            return true;
        }
        return false;
    }

    for (int i = 0; i < static_cast<int>(_triangles.size()); ++i) {
        if (rayIntersectTri(mesh, origin, direction, _triangles[i],
                intersection_point, distance)) {
            tri_index = _triangles[i];
            return true;
        }
    }
    return false;
}

bool Smith2018ContactMesh::OBBTreeNode::rayIntersectTri(
    const SimTK::PolygonalMesh& mesh,
    SimTK::Vec3 origin, SimTK::Vec3 direction,
    int tri_index,
    SimTK::Vec3& intersection_pt, double& distance) const {
    const int v0_ind = mesh.getFaceVertex(tri_index, 0);
    const int v1_ind = mesh.getFaceVertex(tri_index, 1);
    const int v2_ind = mesh.getFaceVertex(tri_index, 2);

    const SimTK::Vec3 v0 = mesh.getVertexPosition(v0_ind);
    const SimTK::Vec3 v1 = mesh.getVertexPosition(v1_ind);
    const SimTK::Vec3 v2 = mesh.getVertexPosition(v2_ind);

    const SimTK::Vec3 e1 = v1 - v0;
    const SimTK::Vec3 e2 = v2 - v0;

    const SimTK::Vec3 h = SimTK::cross(direction, e2);
    const double a = SimTK::dot(e1, h);

    if (a > -1.0e-8 && a < 1.0e-8) {
        return false;
    }

    const double f = 1.0 / a;
    const SimTK::Vec3 s = origin - v0;

    const double u = f * SimTK::dot(s, h);
    if (u < 0.0 || u > 1.0) {
        return false;
    }

    const SimTK::Vec3 q = SimTK::cross(s, e1);
    const double v = f * SimTK::dot(direction, q);
    const double w = 1.0 - u - v;

    if (v < 0.0 || w < 0.0) {
        return false;
    }

    intersection_pt = w * v0 + u * v1 + v * v2;
    distance = f * SimTK::dot(e2, q);
    return true;
}

const SimTK::OrientedBoundingBox&
Smith2018ContactMesh::OBBTreeNode::getBounds() const {
    return _bounds;
}

bool Smith2018ContactMesh::OBBTreeNode::isLeafNode() const {
    return (_child1 == nullptr);
}

const Smith2018ContactMesh::OBBTreeNode
Smith2018ContactMesh::OBBTreeNode::getFirstChildNode() const {
    SimTK_ASSERT_ALWAYS(_child1, "Called getFirstChildNode() on a leaf node");
    return OBBTreeNode(*_child1);
}

const Smith2018ContactMesh::OBBTreeNode
Smith2018ContactMesh::OBBTreeNode::getSecondChildNode() const {
    SimTK_ASSERT_ALWAYS(_child2, "Called getSecondChildNode() on a leaf node");
    return OBBTreeNode(*_child2);
}

const SimTK::Array_<int>&
Smith2018ContactMesh::OBBTreeNode::getTriangles() const {
    SimTK_ASSERT_ALWAYS(_child2 == nullptr,
        "Called getTriangles() on a non-leaf node");
    return _triangles;
}

int Smith2018ContactMesh::OBBTreeNode::getNumTriangles() const {
    return _numTriangles;
}
