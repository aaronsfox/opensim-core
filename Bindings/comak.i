// COMAK tools ported from OpenSim-JAM (opensim-jam-org/opensim-core, OpenSim/JAM).
%include <OpenSim/Comak/osimComakDLL.h>

%include <OpenSim/Comak/COMAKSettings.h>
%template(SetCOMAKSecondaryCoordinates) OpenSim::Set<OpenSim::COMAKSecondaryCoordinate, OpenSim::Object>;
%template(SetCOMAKCostFunctionParameters) OpenSim::Set<OpenSim::COMAKCostFunctionParameter, OpenSim::Object>;
%include <OpenSim/Comak/COMAKSettingsSet.h>

%include <OpenSim/Comak/COMAKInverseKinematicsTool.h>
%include <OpenSim/Comak/COMAKTool.h>
%include <OpenSim/Comak/ForsimTool.h>

%include <OpenSim/Comak/JointMechanicsSettings.h>
%template(SetJointMechanicsFrameTransforms) OpenSim::Set<OpenSim::JointMechanicsFrameTransform, OpenSim::Object>;
%include <OpenSim/Comak/JointMechanicsSettingsSet.h>
%include <OpenSim/Comak/JointMechanicsTool.h>
