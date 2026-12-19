#ifndef OPENSIM_SMITH2018_CONTACT_MESH_H_
#define OPENSIM_SMITH2018_CONTACT_MESH_H_
/* -------------------------------------------------------------------------- *
 *                           Smith2018ContactMesh.h                           *
 * -------------------------------------------------------------------------- *
 * The OpenSim API is a toolkit for musculoskeletal modeling and simulation.  *
 * See http://opensim.stanford.edu and the NOTICE file for more information.  *
 * OpenSim is developed at Stanford University and supported by the US        *
 * National Institutes of Health (U54 GM072970, R24 HD065690) and by DARPA    *
 * through the Warrior Web program.                                           *
 *                                                                            *
 * Copyright (c) 2005-2017 Stanford University and the Authors                *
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

#include "osimJamDLL.h"
#include <OpenSim/Simulation/Model/ContactGeometry.h>
#include <OpenSim/Simulation/Model/PhysicalOffsetFrame.h>
#include <set>
#include <string>
#include <vector>

namespace OpenSim {

/**
 * Triangulated articular contact surface mesh for use with
 * Smith2018ArticularContactForce (ported from opensim-jam-org/jam-plugin
 * to OpenSim 4.6).
 *
 * Reads a triangle mesh (.stl, .vtp, .obj), precomputes triangle centroids,
 * outward unit normals, areas, vertex-sharing neighbors, regional indices,
 * optional variable thickness from a subchondral bone mesh, and an Oriented
 * Bounding Box (OBB) hierarchy for fast ray-mesh collision queries.
 */
class OSIMJAM_API Smith2018ContactMesh : public ContactGeometry {
    OpenSim_DECLARE_CONCRETE_OBJECT(Smith2018ContactMesh, ContactGeometry);

public:
    class OBBTreeNode;

    //=========================================================================
    // PROPERTIES
    //=========================================================================
    OpenSim_DECLARE_PROPERTY(mesh_file, std::string,
        "Path to triangle mesh geometry file representing the contact surface "
        "(supports .obj, .stl, .vtp).");

    OpenSim_DECLARE_PROPERTY(elastic_modulus, double,
        "Uniform Elastic Modulus value for every triangle in mesh. "
        "The default value is 1000000.0 Pa.");

    OpenSim_DECLARE_PROPERTY(poissons_ratio, double,
        "Uniform Poissons Ratio value for every triangle in mesh. "
        "The default value is 0.5.");

    OpenSim_DECLARE_PROPERTY(thickness, double,
        "Uniform thickness of elastic layer for entire mesh. "
        "The default value is 0.005 meters.");

    OpenSim_DECLARE_PROPERTY(use_variable_thickness, bool,
        "Compute the local thickness for each triangle in mesh_file by "
        "calculating the distance along a normal ray cast from the center of "
        "each triangle in the mesh_file to intersection with the "
        "mesh_back_file. If use_variable_thickness is true, mesh_back_file "
        "must be defined and the 'thickness' property value is not used. "
        "The default value is false.");

    OpenSim_DECLARE_OPTIONAL_PROPERTY(mesh_back_file, std::string,
        "Path to triangle mesh geometry file representing the backside of "
        "contact surface elastic layer (bone / backside of artificial "
        "component) mesh geometry file (supports .obj, .stl, .vtp).");

    OpenSim_DECLARE_OPTIONAL_PROPERTY(min_thickness, double,
        "Minimum thickness threshold for elastic layer [m] when calculating "
        "variable thickness for each triangle.");

    OpenSim_DECLARE_OPTIONAL_PROPERTY(max_thickness, double,
        "Maximum thickness threshold for elastic layer [m] when calculating "
        "variable thickness for each triangle.");

    OpenSim_DECLARE_PROPERTY(scale_factors, SimTK::Vec3,
        "[x,y,z] scale factors applied to vertex locations of the mesh_file "
        "and mesh_back_file meshes.");

    //=========================================================================
    // SOCKETS
    //=========================================================================
    OpenSim_DECLARE_SOCKET(scale_frame, PhysicalFrame,
        "When using the ScaleTool, the scale factors from this frame will be "
        "used to scale the mesh.");

    //=========================================================================
    // CONSTRUCTORS
    //=========================================================================
    Smith2018ContactMesh();

    Smith2018ContactMesh(const std::string& name,
        const std::string& mesh_file, const PhysicalFrame& frame);

    Smith2018ContactMesh(const std::string& name,
        const std::string& mesh_file, const PhysicalFrame& frame,
        const SimTK::Vec3& location, const SimTK::Vec3& orientation);

    Smith2018ContactMesh(const std::string& name,
        const std::string& mesh_file, const PhysicalFrame& frame,
        const SimTK::Vec3& location, const SimTK::Vec3& orientation,
        bool use_variable_thickness,
        const std::string& mesh_back_file,
        double min_thickness, double max_thickness);

    //=========================================================================
    // ACCESSORS
    //=========================================================================
    const SimTK::PolygonalMesh& getPolygonalMesh() const {
        return _mesh;
    }

    int getNumFaces() const {
        return _mesh.getNumFaces();
    }

    int getNumVertices() const {
        return _mesh.getNumVertices();
    }

#ifndef SWIG
    const std::set<int>& getNeighborTris(int tri) const {
        return _tri_neighbors[tri];
    }

    const std::vector<std::vector<int>>& getRegionalTriangleIndices() const {
        return _regional_tri_ind;
    }
#endif

    const double& getTriangleThickness(int i) const {
        return _tri_thickness(i);
    }

    const double& getTriangleElasticModulus(int i) const {
        return _tri_elastic_modulus(i);
    }

    const double& getTrianglePoissonsRatio(int i) const {
        return _tri_poissons_ratio(i);
    }

    const SimTK::Vector& getTriangleAreas() const {
        return _tri_area;
    }

    const SimTK::Vector_<SimTK::Vec3>& getTriangleCenters() const {
        return _tri_center;
    }

    const SimTK::Vector_<SimTK::UnitVec3>& getTriangleNormals() const {
        return _tri_normal;
    }

    const SimTK::Matrix_<SimTK::Vec3>& getFaceVertexLocations() const {
        return _face_vertex_locations;
    }

    const SimTK::Vector_<SimTK::Vec3>& getVertexLocations() const {
        return _vertex_locations;
    }

#ifndef SWIG
    const OBBTreeNode& getOBBTreeNode() const {
        return _obb;
    }

    int getOBBNumTriangles() const {
        return _obb._numTriangles;
    }

    bool rayIntersectMesh(
        const SimTK::Vec3& origin, const SimTK::UnitVec3& direction,
        const double& min_proximity, const double& max_proximity,
        int& tri, SimTK::Vec3& intersection_point,
        SimTK::Real& distance) const;
#endif

    void generateDecorations(bool fixed, const ModelDisplayHints& hints,
        const SimTK::State& s,
        SimTK::Array_<SimTK::DecorativeGeometry>& geometry) const override;

    const PhysicalFrame& getMeshFrame() const {
        return getComponent<PhysicalOffsetFrame>("mesh_frame");
    }

    void printMeshDebugInfo() const;

protected:
    // OpenSim 4.6 ContactGeometry interface
    SimTK::ContactGeometry createSimTKContactGeometryImpl() const override {
        return SimTK::ContactGeometry();
    }

private:
    void setNull();
    void constructProperties();

    void extendFinalizeFromProperties() override;
    void extendScale(const SimTK::State& s, const ScaleSet& scaleSet) override;
    void extendConnectToModel(Model& model) override;

    void initializeMesh();
    std::string findMeshFile(const std::string& file);

    void createObbTree(OBBTreeNode& node, const SimTK::PolygonalMesh& mesh,
        const SimTK::Array_<int>& faceIndices);

    void splitObbAxis(const SimTK::PolygonalMesh& mesh,
        const SimTK::Array_<int>& parentIndices,
        SimTK::Array_<int>& child1Indices,
        SimTK::Array_<int>& child2Indices, int axis);

    void computeVariableThickness();
    void updateTriangleMaterialProperties();

    // Member Variables
    SimTK::PolygonalMesh _mesh;
    SimTK::PolygonalMesh _mesh_back;
    std::string _full_mesh_file_path;
    SimTK::Vector_<SimTK::Vec3> _tri_center;
    SimTK::Vector_<SimTK::UnitVec3> _tri_normal;
    SimTK::Vector _tri_area;
    std::vector<std::vector<int>> _regional_tri_ind;
    std::vector<int> _regional_n_tri;
    std::vector<std::set<int>> _tri_neighbors;
    SimTK::Vector_<SimTK::Vec3> _vertex_locations;
    SimTK::Matrix_<SimTK::Vec3> _face_vertex_locations;
    SimTK::Vector _tri_thickness;
    SimTK::Vector _tri_elastic_modulus;
    SimTK::Vector _tri_poissons_ratio;
    bool _mesh_is_cached;

    mutable SimTK::ResetOnCopy<std::unique_ptr<SimTK::DecorativeMeshFile>>
        _decorative_mesh;

#ifndef SWIG
public:
    class OSIMJAM_API OBBTreeNode {
    public:
        OBBTreeNode()
            : _child1(nullptr), _child2(nullptr), _numTriangles(0) {}
        OBBTreeNode(const OBBTreeNode& copy);
        OBBTreeNode& operator=(const OBBTreeNode& copy);
        ~OBBTreeNode();

        bool rayIntersectOBB(
            const SimTK::PolygonalMesh& mesh,
            const SimTK::Vec3& origin,
            const SimTK::UnitVec3& direction,
            int& tri_index, SimTK::Vec3& intersection_point,
            double& distance) const;

        bool rayIntersectTri(
            const SimTK::PolygonalMesh& mesh,
            SimTK::Vec3 origin, SimTK::Vec3 direction,
            int tri_index,
            SimTK::Vec3& intersection_pt, double& distance) const;

        const SimTK::OrientedBoundingBox& getBounds() const;
        bool isLeafNode() const;
        const OBBTreeNode getFirstChildNode() const;
        const OBBTreeNode getSecondChildNode() const;
        const SimTK::Array_<int>& getTriangles() const;
        int getNumTriangles() const;

        SimTK::OrientedBoundingBox _bounds;
        OBBTreeNode* _child1;
        OBBTreeNode* _child2;
        SimTK::Array_<int> _triangles;
        int _numTriangles;
    };

    OBBTreeNode _obb;
    OBBTreeNode _back_obb;
#endif // SWIG
};

} // namespace OpenSim

#endif // OPENSIM_SMITH2018_CONTACT_MESH_H_
