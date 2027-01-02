# arena_mujoco

MuJoCo simulation backend for Arena-Rosnav. Selects with `sim:=mujoco`.

![Hospital ward in MuJoCo](https://arena-rosnav.org/static/media/docs/sims/mujoco.webp)

This repository is the optional MuJoCo feature, a submodule of Arena. Install it with `arena feature mujoco install`, which checks it out, installs its system dependencies through rosdep and VirtualGL, syncs its Python dependencies into the venv and rebuilds. Installing or updating the `gazebo` or `isaac` feature installs it too, since both can run on its physics (`sim.physics:=mujoco`). `arena feature mujoco uninstall` removes it again, and refuses while `gazebo` or `isaac` is installed.

Two packages live here:

| Package | Role |
| --- | --- |
| `arena_mujoco/` | Out-of-process MuJoCo server node (`run_mujoco`) and all service handlers |
| `arena_mujoco_msgs/` | Custom message and service types for the server interface |

---

## Architecture

```
arena_runtime (per-env)                 arena_mujoco process
  MujocoHost (SimLifecycle)            ┌─────────────────────────────────┐
    pause / unpause / cleanup ────────►│  MujocoController (rclpy node)  │
                                       │  step loop: 50 Hz wall-clock    │
  MujocoSimulator (per env_id)         │  or explicit Step service       │
    SpawnUrdf / SpawnPrims / ─────────►│  /clock publisher               │
    SpawnWalls / SpawnCeilings /       │                                 │
    SpawnFloors / SpawnPedestrians /   │  SceneStore                     │
    EditPrims / DeletePrims /          │    _EnvScene (per env_id)       │
    MovePedestrians / UpdatePeds /     │      MjSpec / MjModel / MjData  │
    DeletePedestrians / ResetWorld /   │      body name registry         │
    Step                               │      mocap pool (64 slots/env)  │
                                       └───────────┬─────────────────────┘
                                                   │ hooks (per robot spawn)
                                        ┌──────────┼──────────────────┐
                                        │          │                  │
                                   control.py  odom.py          sensors/
                                   pre_compile  post_spawn       pre_compile
                                   post_spawn   pump (~50 Hz)    post_spawn
                                   pump                          pump
                                   JointState subs/pub      LaserScan / Image /
                                   data.ctrl write          CameraInfo / IMU /
                                                            Contact publishers
```

**SceneStore** owns one `_EnvScene` per numeric `env_id`. Each scene holds a live `MjSpec`, compiled `MjModel`, and `MjData`. Adding or removing a body marks the scene dirty; `recompile()` rebuilds model and data, carrying joint state forward by name. Every service call that adds geometry ends with a `recompile` for that env. Sibling envs are never touched.

**Hooks** (`arena_mujoco.hooks`) decouple the control, odom, and sensor subsystems from `SpawnUrdf` and the step loop. Four hook types:

- `pre_compile(env_id, spec, robot_root_body, robot_entry, joint_names)` - mutates the spec before recompile (add actuators, cameras, sites).
- `post_spawn(env_id, name, robot_entry, joint_names)` - runs after recompile when model and data are live; creates ROS publishers and subscribers.
- `despawn(env_id, robot_entry)` - runs when a robot's body is deleted (by name, by env prefix or by `ResetWorld`); destroys the publishers and subscriptions `post_spawn` created.
- `pre_step()` - called right before every tick's step; applies the joint commands that have arrived, so a command received while the sim is held acts in the next step.
- `pump()` - called once per tick of sim time; drains staged commands and publishes sensor data.

Modules register themselves at import time (`control.py`, `odom.py`, `sensors/__init__.py`).

---

## Physics step loop

`MujocoController._advance(n)` is the one stepping path. It works through `n` physics steps (`dt.physics`, default 0.002 s, `SceneStore.rates`) in ticks of `dt.ros / dt.physics` steps (10 by default), and after each tick drains the pumps (control commands, joint states, odom and TF, sensors). `/clock` goes out from the store clock after every tick, so a sim-time timer at the `dt.ros` period fires on every tick of a lockstep window. Odom and TF go out on every tick, the transforms of all robots that share a TF topic in one message (a message per robot made publishing the server's main cost at 8 envs), including the short last tick of a lockstep window, so the clock never runs ahead of the latest transform. A consumer that looks a transform up at `now()` would otherwise wait in sim time while the held sim waits for that consumer. A robot's TF topic is the `tf_topic` field of its `SpawnUrdf` request, `/tf` when empty, and arena_runtime sends the topic its env node resolves `/tf` to. Sensors and odom rate-limit on sim time, so their cadence is the same at any real-time factor.

- Free-running: a wall timer at `dt.ros` (default 20 ms, 50 Hz) calls `_advance` for one tick, real-time factor 1. The server starts at `dt.physics` 0.002, `dt.ros` 0.02 and `dt.render` 0.02, and arena_runtime sets them through `mujoco/SetLoopRates` from the `sim.dt` launch keys. The service rejects non-positive periods and a `dt.ros` or `dt.render` that is not a whole multiple of its base, changing nothing, and on success retimes every env model, the tick timer and the camera gating.
- Paused: the pause publishes `/clock` once, then the timer only drains the pumps, so joint states keep flowing to the controller_manager while the clock stands still.
- Lockstep: `mujoco/Step n` calls `_advance(n)` regardless of the pause flag and answers the clock it reached. `MujocoHost.step_seconds` drives it, so `arena lockstep` and the benchmark runner step MuJoCo like the other simulators.
- Socket step link: the server listens on `/tmp/arena-step-<ROS_DOMAIN_ID>.sock` unless `ARENA_STEP_LINK=ros`. The runtime (`ARENA_STEP_LINK` unset or `auto`) waits for `mujoco/Step`, then takes the socket if the server answers a zero-step request on it within 7 s, else `mujoco/Step`, and logs its choice once. `ARENA_STEP_LINK=socket` forces the socket, `ros` the service. Each socket request runs as a guard condition callback on the executor thread (`OnExecutor`), so a step never overlaps a service, the timer or a subscription, renders on the thread that holds the GL contexts, and follows the subscriptions ready in the same wait like the `mujoco/Step` service did. The socket is `StepSocket` of `arena_rclpy_mixins.step_socket`, shared with flatsim. At start it replaces a stale socket file, waits up to 5 s for a server that still answers on the path to close it (a restart overlapping the old server's shutdown) and then takes the path over, and `close()` removes the path only while it still names its own socket.

---

## Service surface

All services are on the global `/mujoco/` namespace. `env_id` selects the target env; the server calls `ensure_env(env_id)` on first contact. Every service keeps 1000 requests (`services/utils.SERVICE_QOS`): the server answers on one thread, and with the default depth of ten the requests of several envs starting at once were dropped while it was busy.

### Lifecycle (registered directly on the node)

| Service | Type | Description |
| --- | --- | --- |
| `mujoco/PauseSimulation` | `std_srvs/Trigger` | Halt step loop |
| `mujoco/UnpauseSimulation` | `std_srvs/Trigger` | Resume step loop |
| `mujoco/Step` | `arena_mujoco_msgs/Step` | Advance all envs by `n` steps (RL determinism) |
| `mujoco/SetLoopRates` | `arena_mujoco_msgs/SetLoopRates` | Set the physics, ROS tick and camera frame periods |
| `mujoco/ResetWorld` | `arena_mujoco_msgs/ResetWorld` | Give `env_id` an empty scene, its lights included |
| `mujoco/DeletePrims` | `arena_mujoco_msgs/DeletePrims` | Delete named bodies. Trailing `/` triggers prefix delete, `env_<id>/` empties the env like `ResetWorld` |

### World content (via `services` registry)

| Service | Type | Description |
| --- | --- | --- |
| `mujoco/SpawnUrdf` | `arena_mujoco_msgs/SpawnUrdf` | Load URDF, attach into env spec, fire hooks |
| `mujoco/SpawnPrims` | `arena_mujoco_msgs/SpawnPrims` | Spawn box or mesh obstacles |
| `mujoco/EditPrims` | `arena_mujoco_msgs/EditPrims` | Update pose, scale and velocity of existing prims |
| `mujoco/SpawnArticulated` | `arena_mujoco_msgs/SpawnArticulated` | Spawn an articulated object as one body tree: root fixed at the pose, each link a body on a damped hinge or slide joint with friction, armature and an optional spring, explicit inertia, its meshes and convex pieces like a prim at its material's friction and, with a restitution, a contact `solref` of that bounce (`bounce_damping`: the damping ratio of a push-only contact at 160 rad/s, weighted over the other geom's contact by `solmix`), a position actuator per joint with its gains off, contacts excluded within the object and with the world body |
| `mujoco/DriveArticulated` | `arena_mujoco_msgs/DriveArticulated` | Per object, set placed joints onto their reference at rest, switch each drive on toward its reference or off (gains written to the compiled model and the spec, so a recompile keeps them), return every joint's `qpos` |
| `mujoco/SpawnWalls` | `arena_mujoco_msgs/SpawnWalls` | Spawn oriented box walls from start/end points |
| `mujoco/SpawnFloors` | `arena_mujoco_msgs/SpawnFloors` | Spawn flat floor slabs |
| `mujoco/SpawnCeilings` | `arena_mujoco_msgs/SpawnCeilings` | Spawn flat ceiling slabs (2 cm thick) |
| `mujoco/SpawnLights` | `arena_mujoco_msgs/SpawnLights` | Add world lights to the env's light table, no recompile |
| `mujoco/SetLights` | `arena_mujoco_msgs/SetLights` | Per light, set level and the per-fixture alive mask, or place it at a position turned by a yaw |
| `mujoco/DeleteLights` | `arena_mujoco_msgs/DeleteLights` | Remove lights by name |
| `mujoco/SetMapOffset` | `arena_mujoco_msgs/SetMapOffset` | Translate a robot's `map -> odom` transform, identity until set |
| `mujoco/AttachPrim` | `arena_mujoco_msgs/AttachPrim` | Carry the nearest candidate prim within `reach` of a robot's gripper hand until detached, answer the prim attached (empty when none) |
| `mujoco/DetachPrim` | `arena_mujoco_msgs/DetachPrim` | Stop carrying what a robot's gripper hand holds, answer the body ids released |

### Pedestrians (reuse `arena_people_msgs`)

| Service | Type | Description |
| --- | --- | --- |
| `mujoco/SpawnPedestrians` | `arena_people_msgs/SpawnPedestrians` | Assign mocap pool slots, set initial pose |
| `mujoco/MovePedestrians` | `arena_people_msgs/MovePedestrians` | Teleport to explicit pose, restarts the clip |
| `mujoco/UpdatePedestrians` | `arena_people_msgs/UpdatePedestrians` | Continuous pose update (twist ignored) |
| `mujoco/DeletePedestrians` | `arena_people_msgs/DeletePedestrians` | Park mocap body, recycle handle |

**env_id routing for pedestrians.** `SpawnPedestrians` carries no `env_id` field (inherited from `arena_people_msgs`). The server parses the `env_N/` prefix from each pedestrian name to derive the target env.

---

## How entities are realized

### Robots (URDF)

`SpawnUrdf`:

1. Rewrites the URDF for MuJoCo compatibility: reads the `<gazebo reference><sensor>` declarations (`UrdfSensor`: kind, link, pose, rate, camera fov, resolution and clip range), then drops `ros2_control`, `transmission`, and `gazebo` subtrees; folds dash-hostile link/joint names to underscores; points every `<mesh>` at the first part of `mesh_parts(file)`; injects `<mujoco><compiler discardvisual="false" fusestatic="false" strippath="false"/></mujoco>`.
2. Drops any `<visual>` or `<collision>` whose mesh cannot be read, with a warning, as Gazebo does. A link that loses all its visuals that way shows its collision shapes in their place, so a robot without its mesh files stays visible to cameras and lidars. Parses the cleaned URDF with `MjSpec.from_file`, then gives each mesh geom the material of its file and adds a sibling geom per further material of that file. Collision shapes go into geom group 3 (key `3` in the viewer), rollers included, which cameras and lidars skip as they do an obstacle's. A link whose URDF has a collision shape and no visual is therefore seen by nothing, among the default robots the hips of a1 and go1 and the wheel links of rbkairos and rbrobout, whose wheel meshes sit on links of their own.
3. Lowers the collision geoms of every link whose `<gazebo>` friction is the same both ways to that coefficient, with a contact priority over the floor, so a caster declared frictionless slides as it does under Gazebo's lower-of-two rule (`rollers.py`). Gives every wheel whose `<gazebo>` friction grips more along `fdir1` than across it, or the reverse, rollers (`rollers.py`): the link's sphere or cylinder collision is switched off and 12 passive hinge bodies of 2 equal spheres each take over around the rim, their axes along the grip direction where they touch the ground. MuJoCo has no friction that is directional in a body frame, so the rollers are what lets such a robot strafe, and what lets a skid-steer wheel slide sideways as it does in Gazebo. A wheel sliding across at a tenth of its grip or less (the mecanum declaration Gazebo reads) gets free-spinning rollers. Any other wheel's roller hinges hold against the lower coefficient times an even share of the robot's weight at the roller's contact, a dry friction loss with the wheel's mass at the contact as armature, while the wheel stands. Once its rim rolls faster than 0.05 m/s they resist sliding in proportion to its speed instead, reaching that same force at 0.3 m/s and staying there, switched at every control tick (`switch_rollers`), so a skid-steer robot turns at one share of its wheel speeds on any curve. They carry a quarter of the wheel's mass, get no actuator and stay out of `joint_states`.
4. Attaches the robot spec under the env worldbody via `attach_body(prefix)`, which rewrites all ids to `<prefix><id>`. If `localization=True`, a freejoint is added to the base link so `set_body_pose` can drive it, and a weld (`SceneStore.hold_body`) holds the base at its spawn pose until its first teleport.
5. Fires `pre_compile` hooks (actuator wiring, sensor element injection), then `recompile`, then `post_spawn` hooks (ROS publishers and subscribers). A robot whose sensor elements or model do not compile is rolled back, including the actuators and sensors that referenced its bodies, and the response carries an empty `path`.

Each joint whose ros2_control position state interface has an `initial_value` starts there, its position servo commanded to it. `EditPrims` with `pose` and `stand` on a robot commands those servos to the initial positions again before the teleport, which arena_runtime asks for on an episode reset, and with `pose` alone the servos keep their targets. Teleporting a free body (`SceneStore.place_body`) zeroes the velocity of every joint at and below it, puts every single-DOF joint a position servo drives at the servo's target and releases the spawn weld.

The `MujocoSimulator` side additionally generates a bridge URDF with `TopicBasedSystem` hw-plugin entries before calling `SpawnUrdf`, so the external `controller_manager` reads the same topic names as the server.

### Obstacles

`SpawnPrims` dispatches on `prim.mesh_path`:

- Non-empty path: `add_mesh_body` adds one `mjGEOM_MESH` geom per material of the file, with that material's color or diffuse texture. Those geoms are visual only (`contype = conaffinity = 0`): cameras and ray casts see them, physics does not. Physics collides with the file's convex decomposition instead (see below), so a robot fits under a table but not through its legs.
- Empty path: `add_box_body` with `scale` as full extents (halved to MuJoCo half-extents internally, 1 mm at least per side). Boxes collide.

`prim.visuals` carries the further mesh visuals of a model, each added the same way, visual geoms plus convex colliders. A visual named `glow_<material>` gets materials of its own per placement, named `<prim>:glow_<material>/<part>`, for its light to set the emission of.

A non-static prim (`is_static` false) is a moving body: a free joint with gravity compensation and 1000 kg, whose free-joint velocity the store sets to that world-frame velocity, without spin, before every physics step, so friction carries what stands on it.

`prim.dynamic` makes the prim a free rigid body of `prim.mass` kg (a mass of 0 or less is refused with an error), whatever `is_static` and `velocity` say. It has a free joint and no gravity compensation, so gravity, contacts and the carry move it, and it collides with static and other dynamic bodies through its box geom or its convex pieces, while the visual geoms stay non-colliding. Its inertia is an explicit solid box over the bounding box of the colliding geoms, centered on it, so the visual geoms weigh nothing. A recompile keeps its pose and velocity. The body frame is the frame `prim.pose` places, the box center of a box prim. Each env's dynamic poses go out on `/mujoco/object_poses` (`tf2_msgs/TFMessage`, reliable, depth 10, `object_poses.py`): one message per env and tick, `world` to the name the prim was spawned under, stamped with the sim time. A body is sent when it first appears, when it moved more than 0.1 mm or turned (quaternion dot below `1 - 1e-7`) and 0.03 s of sim time have passed since its last send, and at least once a second. An env without dynamic bodies publishes nothing.

`MujocoSimulator.obstacle_spawn` and `obstacle_delete` send every obstacle of a call in one request: a service client keeps ten requests, so a burst of per-obstacle calls loses some and each lost one waits out its timeout. Per obstacle it takes the model's OBJ, else every mesh its SDF visuals point at (the asset database ships SDF plus DAE, with each glow material in a visual and DAE of its own), else the annotated bounding box as a box, and skips with a warning when the asset has none of them. `optim.obstacles:=bbox` prefers the bounding box.

`EditPrims` with `scale` resizes a prim in place: a box takes the scale as its side lengths, mesh geoms switch to their file at that scale. `EditPrims` with `pose` writes the pose into the spec as well as the model, so a moved obstacle stays moved across later recompiles, and teleports a moving prim, which keeps its velocity. `EditPrims` with `velocity` replaces the velocity of a moving prim and answers false for any other.

### Collision pieces (`mesh_mat.collision_pieces`)

An obstacle collides as the [convex pieces](../arena_assets/README.md#collision-pieces) of its collision mesh, in geom group 3 (key `3` in the viewer). `MujocoSimulator` has them cut before the spawn and names their files in `Prim.colliders` and `ArticulatedLink.colliders`, the server only loads them. A mesh without pieces collides as one hull, and so does an object new in a running episode until the next one.

### Meshes (`mesh_mat.mesh_parts`)

MuJoCo reads OBJ, MSH and STL up to 200000 faces itself. Every other file goes through trimesh once: the scene is scaled to meters by the `<unit>` a COLLADA file declares, split per material into `<stem>_<digest>_<n>.obj` parts (plus a PNG per textured part, 1024 px at most) under `$ARENA_DATA_DIR/cache/mujoco/<digest>/`, keyed by the content of the file and the images beside it, with a `parts.json` manifest that later processes reuse. `arena_mujoco.prepare` converts meshes and pedestrian rigs in processes of its own before the spawn asks for them, and drops entries nobody read for 30 days. A file above 200000 faces is thinned out to that number, its textured parts excepted, since every env holds its own copy of each mesh. Parts keep the diffuse color the file declares, sRGB encoded, since .dae and .glb state it linear and Gazebo draws it so. A file that declares none (plain STL) leaves the geom's own color alone, so a URDF `<material>` still applies.

### When the scene recompiles

Every structural change needs a fresh `MjModel`, and each compile also rebuilds the camera renderers and reloads the viewer. `DeletePrims` and box-only `SpawnPrims` therefore only edit the spec. The next tick, step or pose query compiles once for the whole burst (`SceneStore.compile_dirty`), so removing a world's 143 obstacles is one compile, not 143. Boxes sent one by one while the sim is paused, such as door leaves, wait until none has come for 0.25 s before a tick compiles, unless the last compile took under 0.1 s. A step in a paused sim compiles only the envs in which something has a joint, so a robot starting up in one env does not make the others compile after every box they load. Robots spawned together while the sim is paused share one compile (`gather.py`). It runs once none has come for a tenth of the last compile (10 to 250 ms), or before the next other request, step or unpause, and their answers follow it. When it fails, all of them leave the spec and each is compiled on its own, so only the robot that caused it is refused. `EditPrims` scale changes wait for that compile too. Requests that can fail on their assets (mesh prims, walls, floors, ceilings, robots, pedestrian skins) compile before they answer. A deleted body turns invisible and untouchable in the running model at once and leaves the spec with the next addition or compile, all deleted bodies together, with the state and the asset names it had. While the sim is paused that compile waits until 0.5 s after the last deletion or until the next addition, so a world switch does not compile after every batch it deletes. Meshes stay outside the spec (`AssetCache.meshes`) and enter only the copy that is compiled. A compile that follows deletions first frees the meshes, materials and textures nothing uses any more. Every compile ends by handing the memory it freed back to the system (`malloc_trim`).

### Rollback

`SceneStore.recompile` drops the bodies and assets added since the last successful compile when the spec no longer compiles, recompiles, and raises `RejectedBodies`. `SpawnPrims` then retries its prims one at a time so one bad asset costs one obstacle. The wall, floor, ceiling and robot services report the batch as failed. The server keeps running either way.

### Walls, floors, ceilings

All three use `add_box_body`. Walls are built from start/end points: length from XY distance, height from Z span, center and yaw-quaternion derived inline. Floors and ceilings are thin slabs (2 cm) centered on the supplied XY position. A floor slab's top face sits at `floor.pos.z`. The ground plane lies at z = -3 m, below the stair and escalator wells, so level floors are what robots stand on.

### Materials (`arena_mujoco_msgs/Material`)

`ensure_material(spec, cache, mat_msg)` in `mesh_mat.py` turns the `.mdl` file at `path` into one tiled material, cached per env:

1. the image in its OmniPBR `diffuse_texture` slot,
2. else a referenced image whose name ends in `diff`, `diffuse`, `albedo` or `basecolor`,
3. else the diffuse color the file declares (`diffuse_tint = color(...)`),
4. else, with a warning, a muted color derived from the material name.

Textures are bound by file, so MuJoCo applies its own image and UV conventions. Only the albedo is used, normal and roughness maps are not.

### Lighting

Each env spec carries a shadowless directional light from above plus a raised headlight ambient term. Ceilings would otherwise put every indoor camera frame in shadow. An env that never gets a light renders with exactly that.

World lights (`lights.py`) live in a table per env, outside the model, so spawning, switching, dimming and moving them never recompiles. MuJoCo's renderer shades each vertex with the headlight plus at most seven lights and casts no shadows from point lights, so the table is reduced per view:

- **Declared lights replace the default lighting.** The headlight keeps only an ambient term, half of each dome's light. Lights that objects carry (`intrinsic`) leave the default lighting in place.
- **Dome and sun.** A dome is that ambient half plus a directional light straight down with the other half. A sun is a directional light along its direction. 400 lux (`REFERENCE_LUX`) of sun shows a material at its full albedo, a dome counts 0.6 (`DOME_GAIN`).
- **Fixtures.** A spot shines into its cone, a `bulb` all around, every other fixture into the half space it faces, at its lumens over that solid angle, softened by 1 m so nothing blows out next to it. Ceiling rig fixtures shine at 1.3 times their lumens (`RIG_GAIN`). The ceiling above a fixture stays dark, as on the other backends.
- **Room fill.** A ceiling rig adds the light its room reflects, computed as in the Gazebo backend (40 % reflectance over the surfaces of the room the rig spans) and doubled (`FILL_GAIN`), while the camera stands over the rig's floor plan. As in the Gazebo backend it is a lamp at half height over the rig's center that does not weaken with distance, so walls facing the room's center get all of it and corridor walls seen edge-on little, and it takes one of the seven slots. On the robot camera the lit_rooms hall with its rig on reads 105 against 106 on Gazebo and 114 on Isaac, and the lit hospital's central hallway 85 against 82 and 77 at rig level 1, 44 against 58 and 46 at level 0.5 and 60 against 81 and 45 with a 400 lux dome alone, and its patient ward 81 against 70 and 112 at rig level 1. MuJoCo has no tone mapping, so its brightness follows the level linearly where the other backends compress it.
- **Reduction.** Fixtures form a binary tree, halved at the median of their widest axis. A view takes the slots left after domes, suns and the fill and splits the node that looks largest from its eye until the slots are used, so fixtures near the camera stay apart and a far wing of a building is one lamp at its center carrying the sum of its light.
- **Where it is applied.** Robot cameras and viewport captures rewrite the lights of their scene after each `update_scene`, each from its own eye. The viewer builds its scene itself, so the view from its camera is written into the model's seven lights (`sun` plus six spares every env spec carries) when it changes.

- **Glow.** A light whose object names a `glow` material makes that material of its placement emit the light's color at the level raised to 0.65 (`GLOW_RESPONSE`, the Gazebo backend's response), and gives it back its own color with no emission while the light is off. The value is written into the model before each `update_scene` and into the viewer's model, and kept per model, so a recompile gets it again.

Shading per vertex leaves a spot dark when its cone falls between the corners of a wall or floor box, so every env spec draws box faces with `numquads` 64 (`_BOX_FACE_QUADS` in `scene.py`). In a room of six boxes this costs 27 % of the frame rate at 640x480 and 8 % at 1920x1080. Above 192 the renderer slows down by two orders of magnitude.

Light does not stop at walls, so a dark room next to a lit one still gets some of its light.

### Doors, elevators and semantic kinds

Every semantic kind attaches under `sim:=mujoco`. Doors and elevator cabins are static boxes that the shared mechanism tick moves through `move_box` (`EditPrims`), so they open for robots and pedestrians as on the other backends, a gate keeps its door shut while locked, a pressure plate drives its door, an occupancy cap counts the agents in its zone, an elevator carries its riders to the destination cabin, and a light follows its `light_on` regime. A moving door edits the compiled model in place, so while the passive viewer is open each animation frame hands it the whole model: in hospital_1 the viewer drops from 60 to a median of 44 fps while a door moves.

### Pedestrians (kinematic mocap pool)

On first pedestrian spawn for an env, `alloc_mocap(env_id, 64)` pre-creates 64 capsule mocap bodies parked at `(0, 0, -1000)` and compiles once. Spawn and delete reuse handles from the free list. `set_mocap_pose` writes `data.mocap_pos/quat` directly, heading included; no physics integration, no recompile.

Each `/mujoco/arena_peds` message is an `arena_people_msgs/PedestrianFrame` that names every pedestrian's actor SDF in `model_uri`, the same field Gazebo's skeleton plugin reads. A `SpawnPedestrians` request that names the actors dresses all its pedestrians in one compile, together with the pool of bodies when it is the first. Its `parked` list keeps one dressed body per entry aside, as far as the pool of 64 reaches, so that people who join during an episode find one in their skin. These bodies are kept across episodes. The first time a name carries one, `humans.actor_rig` loads the actor's skinned COLLADA mesh and its clips with pycollada and caches the result as `rig.npz` in the mesh cache: one skin part per material (512 px textures, parts whose texture is mostly transparent are dropped, and so are triangles that lie on a clear area of it, such as the cornea over an eye), the vertices and weights each bone moves, and per clip the pose of every bone at every key. The pooled body then gets one mocap body per bone (31 for the shipped actors), each sitting at its joint, and one MuJoCo skin per part bound to them, and its capsule moves to group 4, which costs one recompile. A released body keeps its skins, so a roster that repeats recompiles nothing. Deleting a pooled body deletes its bones and skins.

| Element | Cameras | Lidar rays | Contacts |
| --- | --- | --- | --- |
| capsule without skins (group 0) | yes | yes | no |
| capsule under skins (group 4) | no | yes | no |
| skins | yes | no | no |

**Animation from the wire's body pose.** Every `/mujoco/arena_peds` row carries the pedestrian's body rig pose in `joints` and `body_rotations`, a NaN rotation leaving the joint at its stance (the env node fills it from its gait and gesture layer, the stream Isaac renders): parent-relative rotations of the Arena body joints and a root offset. The `.rig` beside the actor SDF (`rig/<name>.rig`, read once per actor) maps each Arena joint to its skin bones with each bone's world rotation at the zero pose. `humans.joint_poses` composes the joint rotations down the parents, sets each mapped bone's world rotation to its joint's times that offset (a spread joint gives each of its bones a weight share of the joint's angle about its axis) and adds the root offset to the top bone. Bones the file does not name hold the neutral stance, which is the first key of the actor's `neutral` (else `idle`) clip with the root joint at rest. Forward kinematics through the actor's skeleton then gives every bone's world pose. `driven_name` and `driven_position` carry only the bundle's driven joints (wheels, joystick), each turning its bone about the driver's axis. Every pose then stands on its lowest sole point: the rig keeps a heel and a toe point per foot (the lowest shoe vertices behind and ahead of the foot's middle, within 1 cm of its lowest bind vertex) on the bones the `soles/joints` of the `.rig` map to, and the whole skeleton moves along the wire pose's up axis until the lowest of them is level with the pose, so the body bobs with the gait and a seated or lying body keeps its seat. A rig with a `distance` driver has no sole points and keeps its SDF ground offset. Pedestrians of one skeleton layout are posed in one batch.

**Animation from clips.** A pedestrian whose message has no `body.joints` (a `MovePedestrians` teleport, a publisher that sends poses only), or whose actor has no `.rig` with joints (one warning naming `rig_human` per file), plays its actor's clips instead, like Gazebo's skeleton plugin: `walk` when it covers ground at 0.05 m/s or more, with the cursor advanced by the distance covered over the clip's own stride (1.475 m in 6.17 s for the shipped actors) so the feet stay planted, else `idle` in sim time. The root joint keeps its clip rotation and bob while its steady advance over the clip is removed, since the pose on the wire already carries it. `MovePedestrians` restarts the clip.

---

## Attach on grasp

A gripper closing on a world object carries it until the next open. The fingers of a Tiago open about 9 cm and an office box is 39 cm wide, so no physical grasp can hold it: the carry is kinematic.

`AttachPrim` names a robot (the root body id `SpawnUrdf` answered), the gripper's cap joint by its URDF name, candidate prim names and a `reach`. The hand is the parent body of the body carrying that joint (`control.find_robot(...).mjcf_joints` maps the URDF name to the MJCF joint). `SceneStore.attach` measures `mj_geomDistance` between every geom of the hand's subtree and every geom of each registered candidate, takes the nearest one closer than `reach` and stores its pose in the hand frame. A body already carried, a robot or joint that is unknown and a candidate out of reach attach nothing.

Before every `mj_step`, `_step_scene` puts each carried body at its pose in the hand frame. A jointless body (every world prim) is carried through `model.body_pos` and `body_quat` and counted as a model edit, a free-joint body through `qpos` with zero velocity. While carried, the body's geoms have contype and conaffinity 0 (body level too), so it neither collides with the robot nor pushes anything. A recompile mirrors the carried pose of jointless bodies into the spec, rebinds the carry to the new model and switches the collision off again.

`DetachPrim` restores the collision bits and leaves each body where the hand left it, with no drop simulation. A dynamic prim is a free-joint body like a moving one: it needs no velocity entry, and once released it falls from where the hand left it. Carries are forgotten when the carried body or the robot is deleted, on `ResetWorld`, and when the hand body no longer exists after a recompile.

---

## ros2_control bridge wire format

The `control.py` module wires per-joint position, velocity and effort actuators into the MjSpec before each robot recompile:

- Position actuator: `gaintype=FIXED`, `biastype=AFFINE [0, -kp, -kv]`, with the kp and kv `drives.joint_drives` reads from the `kp` and `kd` params of the served URDF's ros2_control joint, which arena_robots derives. With kv = kp/20 the servo drives the joint toward its target at 20 times the error per second, its force clamped to the effort, the velocity loop gz_ros2_control's position mode runs at proportional gain 0.1 and a 200 Hz controller manager. A position joint without params keeps kp 1000 and kv 100. `_mujoco_compat` drops the `<dynamics damping>` of position-commanded joints, as arena_isaac does, so it cannot resist the servo (TIAGo's `arm_2_joint` damping of 40 N m s/rad alone would take 78 N m at its speed limit, beyond its 43 N m effort).
- Drive train: the `armature` and `frictionloss` params of a ros2_control joint, when present, set that joint's armature and friction loss. A joint without an `armature` param gets at least 0.2, or its force limit over 50 when that is smaller, and the spawn logs one warning per robot naming the position-driven joints that fell back to it.
- Effort actuator: a joint whose ros2_control command interface is `effort` gets a motor (`gaintype=FIXED 1`, no bias, force range +-the `effort` param) named `<joint>_eff`, applies the commanded effort raw and has no velocity actuator. Its position actuator holds the spawn pose with the joint's `kp` and `kd` until the first finite effort command, then its gains are zeroed in the live model.
- Velocity actuator: `gaintype=FIXED kv=100`, `biastype=AFFINE [0, 0, -kv]` (damped velocity servo).
- Joint without a command interface: a hinge without position limits (a caster's swivel or wheel) gets no actuator and turns freely, any other joint is held at rest by a velocity actuator.
- No gravity compensation, as in arena_isaac and Gazebo: a payload sags against the P gain by its load over kp (under 2 mm for a sized prismatic joint), and a legged robot's feet carry its whole weight.
- Mimic joints: a URDF `<mimic joint= multiplier= offset=>` becomes a joint equality (`follower = offset + multiplier * leader`, named `<follower>_mimic`) and the follower gets no actuator. It is published in `joint_states` like any other joint and follows the leader's command.

ROS topics (per-robot, under the robot's namespace):

| Topic | Direction | Type | Description |
| --- | --- | --- | --- |
| `<ns>/mujoco/joint_commands_velocity` | in | `sensor_msgs/JointState` | Velocity setpoints; `.velocity` fields written to velocity actuator `data.ctrl` |
| `<ns>/mujoco/joint_commands_position` | in | `sensor_msgs/JointState` | Position setpoints; `.position` fields written to position actuator `data.ctrl` |
| `<ns>/mujoco/joint_commands_effort` | in | `sensor_msgs/JointState` | Effort commands; `.effort` fields written to effort actuator `data.ctrl` |
| `<ns>/mujoco/joint_states` | out | `sensor_msgs/JointState` | `qpos`, `qvel`, `qfrc_actuator` for every URDF joint, mimic followers included, from the live model, published at ~100 Hz |

The external `controller_manager` (launched by `MujocoSimulator._launch_robot_stack`) provides the actual control law. The server side only reads setpoints from the command topics and exposes actuation state back to the bridge.

---

## Sensors

`sensors/core.py` provides `SensorPublisher` (abstract base) and the `@register_sensor(type_str)` decorator. Concrete publishers self-register at import:

| Module | Type key | MuJoCo element added | ROS output |
| --- | --- | --- | --- |
| `sensors/laser.py` | `laserscan`, `pointcloud` | named site on the sensor frame's body | `sensor_msgs/LaserScan`, or the same fan as `sensor_msgs/PointCloud2`, via `mj_multiRay` |
| `sensors/camera.py` | `image`, `depth`, `camera_info`, camera-backed `pointcloud` | one `<camera>` per backing URDF sensor | `sensor_msgs/Image` (`rgb8`, `32FC1` planar meters), `sensor_msgs/CameraInfo`, `sensor_msgs/PointCloud2` |
| `sensors/imu.py` | `imu` | site plus framequat, gyro and accelerometer sensors | `sensor_msgs/Imu` |
| `sensors/contact.py` | `contact` | site marking the frame's body | `ros_gz_interfaces/Contacts` |

`SpawnUrdf` carries the robot's effective sensor list (`RobotView.effective_sensors` of its assembly request, so `jackal[top=camera/oakd_rgbd]` brings the camera's sensors) with topics already resolved. The framework adds each sensor's MuJoCo elements to the spec at pre-compile time, then instantiates publishers in post-spawn. A name that repeats in the list (an assembly part declaring `imu` next to the base's own) gets a `_1`, `_2` suffix for its elements. Elements are named `<robot root body>_sensor_<name>_...` and looked up by that exact name, so two robots in one env keep their own sensors. A recompile renumbers every model element, so the pump calls `rebind()` on a publisher before the first publish against a new model.

**Mounting.** Every sensor sits at the `<pose>` of its backing URDF `<sensor>` on that element's `<gazebo reference>` link (the child link when the reference names a joint), which is where Gazebo measures from. Without a backing element it sits at the origin of its `SensorSpec.frame` link, and on the robot root when the model has no such body. Messages are stamped with `SensorSpec.frame` and sim time.

**Rates.** The pump runs once per `dt.ros` tick (20 ms by default) and publishes a sensor when its next due time has passed, so the average rate is exact (a 30 Hz camera alternates 20 and 40 ms gaps) and nothing publishes above the tick rate. Camera sensors publish only on every `dt.render / dt.ros`-th tick (every tick by default).

**Lidar.** Each lidar takes its own beam count, angle limits (both ends included), ring elevations, range limits and rate from its URDF sensor element, and falls back to the robot's `caps/mobile.yaml` `laser:` block and then to a 360 beam ring. `LaserScan` carries the ring `ros_gz_bridge` picks from a multi-ring scan (index `rings // 2`). `PointCloud2` carries every ring, cast only while subscribed. Ranges follow REP 117: `+inf` without a return inside the maximum, `-inf` below the minimum. The lidar does not see the robot that carries it: for the cast it moves that robot's geoms into geom group 5, which the ray mask skips together with group 2 (ceilings) and group 3 (collision hulls). Other robots, pedestrian capsules and obstacle meshes stay visible. Before publishing, the pump collects the rays of every due sensor through its `ray_fan` hook (`None` for a sensor that casts none and for a `pointcloud` without subscribers), and `cast_fans` (`sensors/rays.py`) casts them together: the fans are grouped per env and per set of hidden geoms, and each round casts one group of every env on a shared pool of up to 8 threads. A group gets its share of the threads, at most one per 512 rays, each casting on its own copy of the `MjData` (`mj_multiRay` keeps scratch memory there), and a group left with one thread casts on the env's data directly: the jackal's 10240 rays against 30 hospital meshes take 8 ms instead of 32 ms.

**Cameras.** Specs that share a `sensor:` share one MuJoCo camera and one render per sim time. A `pointcloud` spec is camera-backed when its `sensor:` also carries an image, depth or camera-info spec, or names a URDF camera sensor. The camera looks along +x of its mounting pose with z up, the Gazebo convention, and takes resolution, horizontal fov, clip range and rate from the URDF element (640x480, 60 degrees, 0.1 to 100 m, 30 Hz without one). The renderer's near plane is fixed at 1 cm (`stat.extent` is pinned, parked pedestrian bodies would otherwise push it out to a meter). Depth is `+inf` past the far clip and `-inf` before the near clip. The cloud holds the finite depth pixels in body axes (x forward, y left, z up), matching Gazebo's rgbd `points`. Image, depth and cloud render only while subscribed. The camera sees its own robot. The renderer pool (`_RendererPool`) holds one offscreen `mujoco.Renderer` per env and resolution, rebuilt when a recompile swaps the model. A GL failure degrades to no images rather than crashing the server. `MUJOCO_GL` defaults to `egl`.

**Contact.** `ros_gz_interfaces/Contacts`, the type `ros_gz_bridge` gives a Gazebo contact sensor: one `Contact` per pair of a geom of the frame's link (with the bodies welded to it through fixed joints, the ones Gazebo lumps into the link) and a penetrating geom outside the robot's own kinematic tree, floor included, with world positions, normals pointing into the link's geom, penetration depths and a `JointWrench` per point carrying the world-frame contact force on the link and its opposite. The list is empty while the link touches nothing.

---

## Launch

```bash
arena launch sim:=mujoco
```

The `arena_runtime` launch wires `run_mujoco.launch.py` when `sim:=mujoco`. To start the server alone:

```bash
ros2 launch arena_mujoco run_mujoco.launch.py [headless:=True] [anon:=true] [render_only:=true] [viewport:=false] [viewport.resolution:=WxH] [log_level:=info]
```

`--headless False` (the default) attempts to open MuJoCo's window on env 0 after it is first compiled (`viewport/window.py`). The window draws on its own thread, straight from the compiled model and from a copy of the data: a renderer that cannot keep up skips frames instead of holding the sim. Its title is `MuJoCo : Arena`, without the name under `anon:=true`. Its camera frames everything standing in the env after each recompile until the user moves it.

The sim thread copies env 0's data for the viewer at the end of a tick, at most 30 times per wall second, under the window's lock. In-place edits of the model (moved static bodies, lights, glow) show without a copy. A recompile loads the new model on a thread of its own, and the sim's data is not copied until that is done. The window runs in MuJoCo's managed mode with nobody stepping it, because `mujoco.viewer.launch_passive` copies every model it loads and frees none of them before it closes (MuJoCo 4.0.0, `Simulate::LoadOnRenderThread`), 1 GB per recompile of hospital_1. Its pause, step and history keys therefore act on the viewer's copy of the data only, until the next one arrives.

When the display renders GL in software (llvmpipe under xrdp, VNC or `ssh -X`) and VirtualGL reaches a GPU, the launch runs the server under `vglrun -d egl`: GL renders on the GPU and VirtualGL copies the finished frames into the window. A local display with GPU GLX, a machine without a GPU, `headless:=True` and `render_only:=true` start the server as is. `arena feature mujoco install` installs VirtualGL 3.1.5 from its release `.deb`.

`render_only:=true` (`--render_only` of `run_mujoco`) starts a `RenderController` (`render_only.py`) in place of `MujocoController`, which draws the cameras of robots another simulator moves. It keeps the scene services and the sensors, and has no physics step, `/clock`, viewer, viewport camera, step socket, control or odom, and of the lifecycle services only `ResetWorld` and `DeletePrims`. Each `tf2_msgs/TFMessage` on `mujoco/render/poses` sets the sim time to the stamp of its first transform, places every body it names (a `world` parent names the robot root or a body, any other parent the link `<parent>_<child>`), puts every joint other than a free joint at its `qpos0`, recomputes the kinematics and publishes the sensors due up to half a period early. `mujoco/render/cameras` (transient local) carries a JSON list of the camera image and laser scan publishers with their `topic`, `type`, `period` and `depth`, republished when it changes.

---

## Viewport camera

The server advertises the viewport contract `arena cam` drives on every sim, under `/arena/viewport` (`viewport/surface.py`): `set_view`, `set_reference_frame`, `set_projection`, `set_cutaway` and `capture` services, the `cmd_view` keyframe stream and the `camera_pose` topic (10 Hz, `map` frame). It is a free camera over env 0 with poses in body axes (forward +X, up +Z), driven by the same drive model as the Isaac backend (`viewport/controller.py`). `viewport:=false` leaves the namespace to the window of the simulator that shows this server's physics. Without that window this server answers, and its captures show MuJoCo's own rendering of the scene.

- **Capture** renders offscreen at 1920x1080 (`viewport.resolution:=WxH` sets it) at the exact requested pose, roll and horizontal field of view included, so `arena cam ... --sim --record` also works with `headless:=True`. A request with `min_sim_time` is answered once the sim clock reaches it (15 s wall at most), which is what `--lockstep` takes rely on. Ceilings are hidden, as in the viewer.
- **Viewer.** While the viewer is open its free camera follows the driven pose, without roll and with the viewer's own lens. Moving the viewer camera by hand hands the view back and releases a tracked entity.
- **Tracked entities** resolve as a body of env 0 by its ROS name first (`env_0/jackal/base_link` is the body `env_0_jackal_base_link`), else as a TF frame against `map`. The TF listener is created on the first entity that is not a body.
- **Wall cutaway** (`set_cutaway`, `viewport/cutaway.py`) hides the first `depth` walls between the camera and the floor, picked by `viewport_cutaway.hidden_walls` from the boxes of the wall bodies (`Walls/wall_<n>_<i>` and `Walls/wall_<n>_obj_<i>` are one wall, a door leaf or cabin panel spawned with `Prim.in_wall` is one of its own). Captures move the geoms out of sight in the updated scene. The viewer's walls move out of sight in its copy of the data (`park`). The data and the model the sensors and the physics see never change.
- **Orthographic** projection keeps the horizontal field of view's width at the ground plane (10 m ahead when the view never meets the ground).

## Debugging

`kill -USR1 <run_mujoco pid>` prints every thread's Python stack to the server's stderr without stopping it.

## Tests

`tests/unit/` runs on real MuJoCo models:

- `test_scene.py`: name resolution, prefix deletes, state carry across a recompile, moved static bodies staying moved, the shared clock, the pedestrian pool and its lidar-height capsule, rollback of uncompilable additions.
- `test_sensors.py`: URDF sensor parsing (joint references included), lidar layout from its URDF element, ray casts that skip the carrier and follow REP 117, a fan cast across threads, camera orientation, depth range and clipping, sensor pose pitch, cloud axes, one shared camera per backing sensor, the fixed near plane, contact pairs, the welded bodies a contact sensor covers and the contact message with its wrenches. The render tests skip without an offscreen GL context.
- `test_meshes.py`: per-material mesh parts, texture size limit, mesh bodies colliding as convex pieces (a ball rests on a table top and stays under it), rays passing through colliders, prim rescaling, the STL face limit, robot rollback, the material albedo order, one compile per delete burst.
- `test_lights.py`: default lighting kept or replaced, dome and sun, panels lighting only the half space they face, the room fill of a rig as an unattenuated lamp at its center, a large rig reduced to the slots without losing light, finer lamps near the eye, dead fixtures and levels, spot cones and moved lights, the model lights a viewer gets, rendered floor brightness against the fixture's illuminance, a spot pool on a wall box between its corners, the three light services, each lamp's glow following its own light and level across a recompile, a glowing shade rendering its light's color in the dark and black when off, the glow material a light names.
- `test_grasp.py`: the nearest candidate within reach attached, nothing beyond it, a static and a free body following the hand through steps and turns, collision off while carried and back after, a detached body staying where the hand left it, the carry surviving a recompile, carried bodies and hands being deleted, detaching by hand prefix.
- `test_window.py`: the viewer window holding no model it showed before, a window that fails or closes before its first load raising, and a closed one taking no model. All skip without a display.
- `test_step_socket.py`: socket steps running on the thread that spins the server, and `/clock` going out at every `dt.ros` of a step window.
- `test_render_only.py`: a pose packet placing a robot root and its link, with and without a free joint, and skipping bodies the scene does not hold.
- `test_floors.py`: the top face of a floor slab at its level.
- `test_stamp.py`: sim time rounded to the nanosecond in a message stamp, with the nanoseconds below one second.
- `test_odom.py`: the `map -> odom` transform per robot, identity until `SetMapOffset` translates it, and false for an unknown robot. The odometry twist is in the body frame.
- `test_humans.py`: actor SDF parsing, clip keys, bone poses per clip with the root advance removed, body poses setting bone world rotations through a `.rig` (a two-bone chain, a spread joint, unmapped bones holding the neutral stance, a driver bone, soles found through the `.rig`), the skin a spawned pedestrian wears as the renderer draws it, rays hitting the capsule under it, a wire body pose taking precedence over clips, a missing or jointless rig playing its clips, the walk clip advancing by distance and idle when standing, bones and skins leaving with their body.

Run with `arena test arena_mujoco`.
