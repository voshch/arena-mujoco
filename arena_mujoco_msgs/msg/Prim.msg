string name
geometry_msgs/Pose pose
Scale scale
# mesh file in any format trimesh reads, empty => box sized from scale
string mesh_path
# look of a box, empty name and path => the plain default
Material material
# further visuals of a mesh prim, each also a collider
PrimVisual[] visuals
# mesh or pieces files it collides with, empty => its own meshes
string[] colliders
# world-frame velocity of a moving box, read when is_static is false
geometry_msgs/Vector3 velocity
# false spawns a gravity-free body moving at velocity
bool is_static true
# static box moving boxes pass through, an escalator comb plate
bool comb
# a door leaf or cabin panel, hidden like a wall by a viewport cutaway
bool in_wall
bool dynamic   # free rigid body physics moves, poses on /mujoco/object_poses
float64 mass   # kg of a dynamic prim
