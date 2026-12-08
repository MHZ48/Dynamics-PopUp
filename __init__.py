# SPDX-License-Identifier: GPL-3.0-or-later
import bpy
import bmesh
import random
from time import perf_counter
from bpy.props import BoolProperty, BoolVectorProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty
from mathutils import Matrix, Vector

CONVERTIBLE = {'MESH', 'CURVE', 'SURFACE', 'FONT', 'META'}


def snapshot(source, context):
    """Keep the evaluated appearance of the model and its modeled children."""
    graph = context.evaluated_depsgraph_get()
    parts = []
    meshes = []
    complete = False
    try:
        for obj in (source, *source.children_recursive):
            if obj.type not in CONVERTIBLE or obj.hide_render:
                continue
            evaluated = obj.evaluated_get(graph)
            mesh = bpy.data.meshes.new_from_object(
                evaluated, preserve_all_data_layers=True, depsgraph=graph)
            meshes.append(mesh)
            if not mesh.polygons:
                continue
            for index, slot in enumerate(evaluated.material_slots):
                if index < len(mesh.materials) and slot.material:
                    mesh.materials[index] = slot.material.original
            mesh.transform(evaluated.matrix_world)
            if evaluated.matrix_world.to_3x3().determinant() < 0:
                mesh.flip_normals()
            parts.append((obj.name, mesh))
        if not parts:
            raise ValueError("Select a model with renderable mesh surfaces.")
        from array import array
        low = Vector((float('inf'),) * 3)
        high = -low
        for _, mesh in parts:
            coordinates = array('f', [0.0]) * (3 * len(mesh.vertices))
            mesh.vertices.foreach_get("co", coordinates)
            for axis in range(3):
                values = coordinates[axis::3]
                low[axis] = min(low[axis], min(values))
                high[axis] = max(high[axis], max(values))
        center = (low + high) * 0.5
        size = high - low
        if min(size) < 1e-6:
            raise ValueError("Give the model thickness before generating balloons.")
        for _, mesh in parts:
            mesh.transform(Matrix.Translation(-center))
            mesh.update()
        complete = True
        return parts, size, center
    finally:
        for mesh in meshes:
            if not complete or not any(mesh == part for _, part in parts):
                bpy.data.meshes.remove(mesh)


BODY_FIELDS = ("mass", "dynamic", "animated", "shape", "mesh_source", "friction", "bounce",
               "use_margin", "margin", "layers")


def rigid_enum(name, excluded=()):
    return [(item.identifier, item.name, item.description)
            for item in bpy.types.RigidBodyObject.bl_rna.properties[name].enum_items
            if item.identifier not in excluded]


def collision_mesh(parts, context, center, stage):
    # Keep frozen geometry for each source so rig updates also work in a separate scene.
    deform_types = {'ARMATURE', 'CAST', 'CORRECTIVE_SMOOTH', 'CURVE', 'DISPLACE', 'HOOK',
                    'LAPLACIANDEFORM', 'LAPLACIANSMOOTH', 'LATTICE', 'MESH_DEFORM',
                    'SHRINKWRAP', 'SIMPLE_DEFORM', 'SMOOTH', 'SURFACE_DEFORM', 'WARP',
                    'WAVE', 'CLOTH', 'SOFT_BODY'}
    bm = bmesh.new()
    try:
        for name, final_mesh in parts:
            obj = bpy.data.objects.get(name)
            if stage == 'FINAL' or not obj or obj.type != 'MESH':
                bm.from_mesh(final_mesh)
                continue
            pose = Matrix.Translation(-center) @ obj.matrix_world
            if stage == 'BASE':
                mesh = obj.data.copy()
            else:
                copy = obj.copy()
                context.scene.collection.objects.link(copy)
                try:
                    for modifier in list(copy.modifiers):
                        if modifier.type not in deform_types:
                            copy.modifiers.remove(modifier)
                    graph = context.evaluated_depsgraph_get()
                    mesh = bpy.data.meshes.new_from_object(copy.evaluated_get(graph), depsgraph=graph)
                finally:
                    bpy.data.objects.remove(copy, do_unlink=True)
            try:
                mesh.transform(pose)
                bm.from_mesh(mesh)
            finally:
                bpy.data.meshes.remove(mesh)
        result = bpy.data.meshes.new("Balloon collision " + stage.title())
        bm.to_mesh(result)
        return result
    finally:
        bm.free()


def preview_hull(mesh):
    """Select outer support points for Bullet, preserving all six axis extremes."""
    import math
    import numpy as np

    coordinates = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", coordinates)
    coordinates.shape = (-1, 3)
    directions = list(np.eye(3)) + list(-np.eye(3))
    for i in range(64):
        z = 1 - 2 * (i + 0.5) / 64
        radius = math.sqrt(1 - z * z)
        angle = i * math.pi * (3 - math.sqrt(5))
        directions.append((radius * math.cos(angle), radius * math.sin(angle), z))
    indices = {int(np.argmax(np.einsum('ij,j->i', coordinates, direction)))
               for direction in directions}
    bm = bmesh.new()
    try:
        vertices = [bm.verts.new(coordinates[i]) for i in sorted(indices)]
        if len(vertices) < 4:
            return None
        bmesh.ops.convex_hull(bm, input=vertices)
        if not bm.faces:
            return None
        proxy = bpy.data.meshes.new("Temporary convex proxy")
        bm.to_mesh(proxy)
        return proxy
    finally:
        bm.free()


def key(obj, prop, value, frame):
    setattr(obj, prop, value)
    obj.keyframe_insert(data_path=prop, frame=frame)


def population(settings):
    count = settings.count
    if settings.pattern == 'DOUBLE':
        return min(count, 1 << min(settings.rounds, (count - 1).bit_length()))
    return count


def schedule(settings):
    count = population(settings)
    # Local simulation frames start at one, regardless of the output timeline.
    length = settings.end - settings.start + 1
    if length < 2:
        raise ValueError("End Frame must be later than Start Frame.")
    last_birth = 1 + round((length - 2) * 0.48)
    first_exit = min(length, max(last_birth + 1, 1 + round((length - 1) * 0.62)))
    if settings.pattern == 'DOUBLE':
        rounds = (count - 1).bit_length()
        starts = [1]
        for step in range(1, rounds + 1):
            frame = 1 + round((last_birth - 1) * step / rounds)
            starts.extend([frame] * min(len(starts), count - len(starts)))
    else:
        rng = random.Random(settings.seed)
        gaps = sorted((rng.random() ** 2 + 0.02 for _ in range(count - 1)), reverse=True)
        total = sum(gaps)
        elapsed = 0
        starts = [1]
        for gap in gaps:
            elapsed += gap
            starts.append(1 + round((last_birth - 1) * elapsed / total))
    exits = [first_exit + round((length - first_exit) * i / max(1, count - 1))
             for i in range(count)] if count > 1 else [length]
    if not settings.disappear:
        exits = [length + 1] * count
    return starts, exits


def curves_for(obj):
    data = obj.animation_data
    action = data.action
    if hasattr(action, 'layers') and action.layers:
        return action.layers[0].strips[0].channelbag(data.action_slot).fcurves
    return action.fcurves


def write_motion(pivot, samples, first_frame):
    if not samples:
        return
    key(pivot, 'location', samples[0][:3], first_frame)
    key(pivot, 'rotation_quaternion', samples[0][3:], first_frame)
    for curve in curves_for(pivot):
        points = curve.keyframe_points
        component = curve.array_index + (3 if curve.data_path == 'rotation_quaternion' else 0)
        points.add(len(samples) - 1)
        coordinates = [value for i, sample in enumerate(samples)
                       for value in (first_frame + i, sample[component])]
        points.foreach_set('co', coordinates)
        # Linear segments interpolate the per-frame physics samples without overshoot.
        for point in points:
            point.interpolation = 'LINEAR'
        curve.update()


def physics_keys(body, start, end, settings):
    for frame, live in ((start - 1, False), (start, True), (end, False)):
        key(body.rigid_body, 'enabled', live and settings.dynamic, frame)
        key(body.rigid_body, 'collision_collections',
            tuple(settings.layers) if live else (False,) * 20, frame)


def collider_candidates(settings):
    if settings.collider_mode == 'OBJECT':
        objects = [settings.collider_object] if settings.collider_object else []
    else:
        objects = list(settings.collider_collection.all_objects) if settings.collider_collection else []
    return [obj for obj in objects if obj.type == 'MESH' and not rig_control(obj)]


def prepare_colliders(context, settings, world_to_rig, colliders):
    for obj in collider_candidates(settings):
        scene = context.scene if obj.name in context.scene.objects else next(iter(obj.users_scene), None)
        if scene is None:
            raise ValueError(f"Collider {obj.name} must belong to a scene.")
        # New-scene rigs can reference the original scene's floor.
        frame, subframe = scene.frame_current, scene.frame_subframe
        with context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
            try:
                scene.frame_set(settings.start)
                graph = context.evaluated_depsgraph_get()
                evaluated = obj.evaluated_get(graph)
                mesh = bpy.data.meshes.new_from_object(evaluated, depsgraph=graph)
                if not mesh.polygons:
                    bpy.data.meshes.remove(mesh)
                    continue
                local = world_to_rig @ evaluated.matrix_world
                pose = Matrix.Translation(local.translation) @ local.to_quaternion().to_matrix().to_4x4()
                mesh.transform(pose.inverted() @ local)
                rb = obj.rigid_body
                passive = rb and rb.type == 'PASSIVE'
                shape = rb.collision_shape if passive else 'MESH'
                colliders.append((mesh, pose, shape if shape != 'COMPOUND' else 'MESH',
                                  rb.friction if passive else 0.5, rb.restitution if passive else 0.0,
                                  rb.collision_margin if passive and rb.use_margin else 0.001,
                                  tuple(rb.collision_collections) if passive else (True,) + (False,) * 19))
            finally:
                scene.frame_set(frame, subframe=subframe)
    picked = settings.collider_object if settings.collider_mode == 'OBJECT' else settings.collider_collection
    if picked and not colliders:
        raise ValueError("Select a mesh collider or a collection containing mesh colliders.")


def add_colliders(context, scene, colliders):
    for mesh, pose, shape, friction, bounce, margin, layers in colliders:
        proxy = bpy.data.objects.new("Balloon passive collider", mesh)
        scene.collection.objects.link(proxy)
        proxy.matrix_world = pose
        context.view_layer.objects.active = proxy
        proxy.select_set(True)
        bpy.ops.rigidbody.object_add(type='PASSIVE')
        proxy.select_set(False)
        rb = proxy.rigid_body
        rb.collision_shape = shape
        rb.friction = friction
        rb.restitution = bounce
        rb.use_margin = True
        rb.collision_margin = margin
        rb.collision_collections = layers


def simulate(context, scene, hull, size, settings, starts, exits, field_samples, colliders):
    bpy.ops.rigidbody.world_add()
    world = scene.rigidbody_world
    world.enabled = False
    world.substeps_per_frame = 12
    world.solver_iterations = 20
    world.use_split_impulse = True
    world.point_cache.frame_end = exits[-1]
    scene.gravity = (0, 0, -9.81 if settings.use_gravity else 0)
    diameter = max(size)
    handle = bpy.data.objects.new("Force control", None)
    scene.collection.objects.link(handle)
    handle.empty_display_type = 'SINGLE_ARROW'
    for kind, strength in [('FORCE', -250 * settings.pull / 6), ('TURBULENCE', 50)]:
        bpy.ops.object.effector_add(type=kind, location=(0, 0, 0))
        obj = context.object
        obj.field.strength = strength * diameter / 2
        if kind == 'FORCE':
            obj.field.falloff_power = 0.0
            obj.parent = handle
            for frame, position, power in field_samples:
                key(handle, 'location', position, frame)
                key(obj.field, 'strength', -250 * power / 6 * diameter / 2, frame)
        else:
            obj.field.size = diameter * 0.1
        obj.select_set(False)
    add_colliders(context, scene, colliders)
    bodies = []
    rng = random.Random(settings.seed)
    for i, start in enumerate(starts):
        if i == 0:
            body = bpy.data.objects.new("Pop simulation body", hull)
            body.display_type = 'BOUNDS'
            scene.collection.objects.link(body)
            context.view_layer.objects.active = body
            body.select_set(True)
            bpy.ops.rigidbody.object_add()
            body.select_set(False)
            rb = body.rigid_body
            rb.collision_shape = settings.shape
            rb.mesh_source = settings.mesh_source
            rb.kinematic = settings.animated
            rb.mass = settings.mass
            rb.use_margin = settings.use_margin
            rb.collision_margin = settings.margin
            rb.linear_damping = 0.55
            rb.angular_damping = 0.65
            rb.restitution = settings.bounce
            rb.friction = settings.friction
        else:
            body = bodies[0].copy()
            body.animation_data_clear()
            scene.collection.objects.link(body)
            if body.name not in world.collection.objects:
                world.collection.objects.link(body)
        body.scale = (rng.uniform(.65, 1.35),) * 3
        physics_keys(body, start, exits[i], settings)
        bodies.append(body)
        yield f"Preparing bodies {i + 1}/{len(starts)}"
    world.enabled = True
    if not settings.disappear:
        return bodies, exits
    for frame in range(1, exits[0]):
        scene.frame_set(frame)
        yield f"Calculating exit order {frame}/{exits[0] - 1}"
    ranked = sorted(range(len(bodies)), key=lambda i: bodies[i].matrix_world.translation.length_squared)
    scene.frame_set(1)
    ends = list(exits)
    for index, end in zip(ranked, exits):
        ends[index] = end
        for curve in curves_for(bodies[index]):
            point = curve.keyframe_points[-1]
            point.co.x = end
            curve.update()
    return bodies, ends


class BalloonSettings(bpy.types.PropertyGroup):
    lightweight_hull: BoolProperty(name="Lightweight Convex Hull", default=True,
                                       description="Use a reduced collision hull for meshes over 128 vertices")
    mass: FloatProperty(name="Mass", unit='MASS', default=1, min=0.001)
    dynamic: BoolProperty(name="Dynamic", default=True)
    animated: BoolProperty(name="Animated", description="Use animation to drive the balloon collision body", default=False)
    shape: EnumProperty(name="Shape", items=rigid_enum("collision_shape", {"COMPOUND"}), default='CONVEX_HULL')
    mesh_source: EnumProperty(name="Source", items=rigid_enum("mesh_source"), default='DEFORM')
    friction: FloatProperty(name="Friction", default=.5, min=0, max=1)
    bounce: FloatProperty(name="Bounciness", default=0, min=0, max=1)
    use_margin: BoolProperty(name="Collision Margin", default=False)
    margin: FloatProperty(name="Margin", unit='LENGTH', default=.04, min=0)
    layers: BoolVectorProperty(name="Collision Collections", size=20,
                               default=(True,) + (False,) * 19, subtype='LAYER')
    destination: EnumProperty(name="Scene", items=[
        ('EXISTING', "Existing Scene", "Add the animation to this scene"),
        ('NEW', "New Scene", "Create a separate scene for the balloon animation")], default='NEW')
    collider_mode: EnumProperty(name="Collider Source", items=[
        ('OBJECT', "Object", "Use one mesh as a passive collider"),
        ('COLLECTION', "Collection", "Use meshes in a collection and its child collections")])
    collider_object: PointerProperty(name="Collider Object", type=bpy.types.Object,
                                     poll=lambda self, obj: obj.type == 'MESH' and not rig_control(obj))
    collider_collection: PointerProperty(name="Collider Collection", type=bpy.types.Collection)
    use_gravity: BoolProperty(name="Use Gravity", default=False,
                              description="Apply downward gravity to the balloons during simulation")
    disappear: BoolProperty(name="Disappear at End", default=False,
                            description="Remove balloons in sequence after they have appeared")
    start: IntProperty(name="Start Frame", description="First balloon appears on this frame", default=1, min=0, max=1048573)
    end: IntProperty(name="End Frame", description="Final frame of simulated motion", default=249, min=1, max=1048574)
    count: IntProperty(name="Balloon Count", default=50, min=1)
    pattern: EnumProperty(name="Animation", items=[
        ('RANDOM', "Random (Slow to Fast)", "Randomized gaps that shorten as the cluster grows"),
        ('DOUBLE', "Doubling", "Start with one balloon and double each round up to Balloon Count")])
    rounds: IntProperty(name="Doubling Rounds", default=6, min=0, max=31)
    seed: IntProperty(name="Random Seed", default=3072, min=0)
    pull: FloatProperty(name="Force Power", default=6, min=0, soft_max=100)


def rig_control(obj):
    while obj:
        if obj.get("balloon_force_control"):
            return obj
        if obj.get("balloon_rig"):
            return next((child for child in obj.children if child.get("balloon_force_control")), None)
        obj = obj.parent
    return None


def sample_field(scene, arrow, settings):
    original_frame, subframe = scene.frame_current, scene.frame_subframe
    samples = []
    try:
        for frame in range(settings.start, settings.end + 1):
            scene.frame_set(frame)
            position = arrow.parent.matrix_world.inverted_safe() @ arrow.matrix_world.translation
            samples.append((frame - settings.start + 1, position.copy(), arrow["Force Power"]))
            yield f"Reading force animation {frame}/{settings.end}"
    finally:
        scene.frame_set(original_frame, subframe=subframe)
    return samples


class BALLOON_OT_generate(bpy.types.Operator):
    bl_idname = "balloon.generate"
    bl_label = "Generate Balloon Animation"
    bl_options = {'REGISTER', 'UNDO', 'BLOCKING'}

    @classmethod
    def poll(cls, context):
        return context.mode == 'OBJECT' and context.active_object is not None

    def execute(self, context):
        self._steps = self._generate(context)
        if bpy.app.background:
            try:
                while True:
                    next(self._steps)
            except StopIteration as result:
                return result.value
        self._timer = context.window_manager.event_timer_add(0.02, window=context.window)
        context.window_manager.modal_handler_add(self)
        context.workspace.status_text_set("Dynamics PopUp | Preparing animation | Esc to cancel")
        return {'RUNNING_MODAL'}

    def _finish_timer(self, context):
        context.window_manager.event_timer_remove(self._timer)
        context.workspace.status_text_set(None)

    def cancel(self, context):
        try:
            self._steps.close()
        finally:
            self._finish_timer(context)

    def modal(self, context, event):
        if event.type == 'ESC':
            self.cancel(context)
            return {'CANCELLED'}
        if event.type == 'TIMER':
            deadline = perf_counter() + 0.035
            try:
                while True:
                    status = next(self._steps)
                    if perf_counter() >= deadline:
                        context.workspace.status_text_set(f"Dynamics PopUp | {status} | Esc to cancel")
                        break
            except StopIteration as result:
                self._finish_timer(context)
                return result.value
            except Exception as exc:
                self.cancel(context)
                self.report({'ERROR'}, str(exc))
                return {'CANCELLED'}
        return {'RUNNING_MODAL'}

    def _generate(self, context):
        original = context.scene
        original_frame, subframe = original.frame_current, original.frame_subframe
        source = context.active_object
        arrow = rig_control(source)
        updating = arrow is not None
        settings = arrow.balloon_settings if updating else original.balloon_settings
        try:
            starts, exits = schedule(settings)
        except ValueError as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        scratch = target = group = None
        parts = []
        colliders = []
        geometry = {}
        hull = proxy_hull = None
        done = False
        try:
            if updating:
                root = arrow.parent
                old_tracks = [obj for obj in root.children if obj.get("balloon_track")]
                parts = [(skin.get("pop_part", skin.name), skin.data) for skin in old_tracks[0].children]
                source_name = root.get("pop_source_name")
                if not source_name:
                    collection_name = arrow.users_collection[0].name
                    prefix, separator, label = collection_name.partition(" • ")
                    source_name = label if separator and prefix in {"Dynamics PopUp", "Balloon Pop"} else parts[0][0]
                size = Vector(root["pop_size"])
                field_samples = yield from sample_field(original, arrow, settings)
            else:
                source_name = source.name
                parts, size, center = snapshot(source, context)
                field_samples = [(1, (0, 0, 0), settings.pull)]
            if collider_candidates(settings) and updating:
                frame, subframe = original.frame_current, original.frame_subframe
                try:
                    original.frame_set(settings.start)
                    world_to_rig = root.matrix_world.inverted_safe()
                finally:
                    original.frame_set(frame, subframe=subframe)
            else:
                world_to_rig = Matrix.Translation(-center) if not updating else Matrix.Identity(4)
            prepare_colliders(context, settings, world_to_rig, colliders)
            if updating:
                hull = root.get("pop_collision_" + settings.mesh_source)
                if hull is None:
                    # Older rigs retain only the final display meshes.
                    hull = collision_mesh(parts, context, None, 'FINAL')
            else:
                for stage in ('BASE', 'DEFORM', 'FINAL'):
                    yield f"Preparing {stage.lower()} collision geometry"
                    geometry[stage] = collision_mesh(parts, context, center, stage)
                hull = geometry[settings.mesh_source]
            if settings.shape == 'CONVEX_HULL' and settings.lightweight_hull and len(hull.vertices) > 128:
                yield "Building lightweight collision hull"
                proxy_hull = preview_hull(hull)
            scratch = bpy.data.scenes.new("Balloon Physics Preview")
            scratch.render.fps = original.render.fps
            scratch.render.fps_base = original.render.fps_base
            scratch.frame_end = settings.end - settings.start + 1
            context.window.scene = scratch
            bodies, ends = yield from simulate(context, scratch, proxy_hull or hull, size, settings, starts, exits, field_samples, colliders)
            target = original if updating or settings.destination == 'EXISTING' else bpy.data.scenes.new("Dynamics PopUp • " + source.name)
            group = bpy.data.collections.new("Dynamics PopUp • " + source.name)
            target.collection.children.link(group)
            if not updating:
                root = bpy.data.objects.new("Dynamics PopUp • Control", None)
                group.objects.link(root)
                root.empty_display_type = 'CUBE'
                root.empty_display_size = max(size) * .65
                root.location = center
                root["balloon_rig"] = True
                root["pop_size"] = tuple(size)
                for stage, mesh in geometry.items():
                    root["pop_collision_" + stage] = mesh
                arrow = bpy.data.objects.new("Dynamics PopUp • Force", None)
                group.objects.link(arrow)
                arrow.empty_display_type = 'SINGLE_ARROW'
                arrow.empty_display_size = max(size) * 1.5
                arrow.show_in_front = True
                arrow.parent = root
                arrow["balloon_force_control"] = True
                arrow["Force Power"] = float(settings.pull)
                arrow.id_properties_ui("Force Power").update(min=0.0, soft_max=100.0)
                for prop in ('start','end','count','rounds','pattern','seed','pull','use_gravity','disappear','collider_mode','collider_object','collider_collection', 'lightweight_hull', *BODY_FIELDS):
                    setattr(arrow.balloon_settings, prop, getattr(settings, prop))
            offsets = settings.start - 1
            tracks = []
            for i, (body, birth, death) in enumerate(zip(bodies, starts, ends)):
                pivot = bpy.data.objects.new("Pop track", None)
                group.objects.link(pivot)
                pivot["balloon_track"] = True
                pivot.parent = root
                pivot.empty_display_size = max(size) * .035
                pivot.rotation_mode = 'QUATERNION'
                pivot.scale = body.scale
                tracks.append(pivot)
                for name, mesh in parts:
                    skin = bpy.data.objects.new(f"{name} • {i+1:03d}", mesh)
                    group.objects.link(skin)
                    skin["pop_part"] = name
                    skin.parent = pivot
                    events = [(birth - 1, True), (birth, False)]
                    if settings.disappear:
                        events.append((death, True))
                    for prop in ('hide_viewport', 'hide_render'):
                        for frame, hidden in events:
                            key(skin, prop, hidden, frame + offsets)
                yield f"Creating copies {i + 1}/{len(starts)}"
            motion = [[] for _ in bodies]
            previous = [None] * len(bodies)
            for frame in range(1, exits[-1]):
                scratch.frame_set(frame)
                for i, (body, pivot) in enumerate(zip(bodies, tracks)):
                    if not starts[i] <= frame < ends[i]:
                        continue
                    pos, rot, _ = body.matrix_world.decompose()
                    if previous[i] is not None:
                        rot.make_compatible(previous[i])
                    previous[i] = rot
                    motion[i].append((*pos, *rot))
                    if i % 32 == 0:
                        yield f'Baking frame {frame}/{exits[-1] - 1}'
                yield f'Baking frame {frame}/{exits[-1] - 1}'
            for i, pivot in enumerate(tracks):
                write_motion(pivot, motion[i], starts[i] + offsets)
                motion[i].clear()
                yield f"Writing animation {i + 1}/{len(tracks)}"
            if target != original:
                target.world = original.world
                target.render.fps = original.render.fps
                target.render.fps_base = original.render.fps_base
                target.frame_start = settings.start
                target.frame_end = settings.end
            context.window.scene = target
            target.frame_start = min(target.frame_start, settings.start)
            target.frame_end = max(target.frame_end, settings.end)
            target.frame_set(settings.start)
            for obj in context.selected_objects:
                obj.select_set(False)
            if updating:
                collection = arrow.users_collection[0]
                for obj in list(group.objects):
                    collection.objects.link(obj)
                bpy.data.collections.remove(group)
                group = None
                for pivot in old_tracks:
                    for obj in (*pivot.children, pivot):
                        action = obj.animation_data.action if obj.animation_data else None
                        bpy.data.objects.remove(obj, do_unlink=True)
                        if action and not action.users:
                            bpy.data.actions.remove(action)
            # Assign final names after removing the old tracks so repeat updates keep their numbering.
            root["pop_source_name"] = source_name
            for number, pivot in enumerate(tracks, start=1):
                suffix = f" Empty {number:03d}"
                prefix = source_name.encode("utf-8")[:63 - len(suffix)].decode("utf-8", errors="ignore")
                pivot.name = prefix + suffix
            selected = arrow if updating else root
            selected.select_set(True)
            context.view_layer.objects.active = selected
            done = True
        except Exception as exc:
            self.report({'ERROR'}, str(exc))
        finally:
            if not done:
                context.window.scene = original
                if group:
                    for obj in list(group.objects):
                        action = obj.animation_data.action if obj.animation_data else None
                        bpy.data.objects.remove(obj, do_unlink=True)
                        if action and not action.users:
                            bpy.data.actions.remove(action)
                    bpy.data.collections.remove(group)
                if target and target != original:
                    for obj in list(target.objects):
                        bpy.data.objects.remove(obj, do_unlink=True)
                    bpy.data.scenes.remove(target)
            if not done:
                original.frame_set(original_frame, subframe=subframe)
                context.view_layer.objects.active = source
            if scratch:
                objects = list(scratch.objects)
                actions = [o.animation_data.action for o in objects if o.animation_data and o.animation_data.action]
                rb_collection = scratch.rigidbody_world.collection if scratch.rigidbody_world else None
                bpy.data.scenes.remove(scratch)
                for obj in objects:
                    bpy.data.objects.remove(obj, do_unlink=True)
                if rb_collection and not rb_collection.users:
                    bpy.data.collections.remove(rb_collection)
                for action in actions:
                    if not action.users:
                        bpy.data.actions.remove(action)
            if proxy_hull and not proxy_hull.users:
                bpy.data.meshes.remove(proxy_hull)
            for mesh in [item[0] for item in colliders] + [m for _, m in parts] + (list(geometry.values()) if geometry else ([hull] if hull else [])):
                if not mesh.users:
                    bpy.data.meshes.remove(mesh)
        if not done:
            return {'CANCELLED'}
        self.report({'INFO'}, f"Created {len(starts)} balloons from frame {settings.start} to {settings.end}.")
        return {'FINISHED'}


def panel_section(layout, identifier, title, icon, closed=False):
    header, body = layout.panel("balloon_pop_" + identifier, default_closed=closed)
    header.label(text=title, icon=icon)
    if body is not None:
        body.use_property_split = True
        body.use_property_decorate = False
    return body


class BALLOON_PT_panel(bpy.types.Panel):
    bl_label = "Dynamics PopUp"
    bl_idname = "BALLOON_PT_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Dynamics PopUp"

    def draw(self, context):
        layout = self.layout
        arrow = rig_control(context.active_object)
        settings = arrow.balloon_settings if arrow else context.scene.balloon_settings

        if arrow:
            layout.label(text=arrow.parent.name, icon='EMPTY_DATA')
        else:
            layout.prop(settings, 'destination', expand=True)
        action = layout.row()
        action.scale_y = 1.2
        action.operator("balloon.generate",
                        text="Update Simulation" if arrow else "Generate Balloon Animation",
                        icon='FILE_REFRESH' if arrow else 'PLAY')

        animation = panel_section(layout, "animation", "Animation", 'TIME')
        if animation is not None:
            animation.prop(settings, 'start')
            animation.prop(settings, 'end')
            animation.prop(settings, 'count')
            animation.prop(settings, 'pattern', text="Pattern")
            if settings.pattern == 'DOUBLE':
                animation.prop(settings, 'rounds')
                animation.label(text=f"Peak count: {population(settings)}")
            animation.prop(settings, 'seed')
            animation.prop(settings, 'disappear')

        forces = panel_section(layout, "forces", "Forces", 'FORCE_FORCE')
        if forces is not None:
            if arrow:
                forces.prop(arrow, '["Force Power"]', text="Force Power")
            else:
                forces.prop(settings, 'pull')
            forces.prop(settings, 'use_gravity')

        colliders = panel_section(layout, "obstacles", "Scene Colliders", 'MOD_PHYSICS')
        if colliders is not None:
            selector = colliders.row(align=True)
            selector.use_property_split = False
            selector.prop(settings, 'collider_mode', expand=True)
            if settings.collider_mode == 'OBJECT':
                colliders.prop(settings, 'collider_object', text="Object")
            else:
                colliders.prop(settings, 'collider_collection', text="Collection")

        body = panel_section(layout, "rigid_body", "Balloon Rigid Body", 'PHYSICS', closed=True)
        if body is not None:
            body.prop(settings, 'mass')
            body.prop(settings, 'dynamic')
            body.prop(settings, 'animated')
            body.separator()
            body.prop(settings, 'shape')
            if settings.shape == 'CONVEX_HULL':
                body.prop(settings, 'lightweight_hull')
            if arrow and "pop_collision_BASE" not in arrow.parent:
                body.label(text="Source: Final (saved rig mesh)")
            else:
                body.prop(settings, 'mesh_source')

        surface = panel_section(layout, "contact", "Surface Response & Margin", 'MATERIAL', closed=True)
        if surface is not None:
            surface.prop(settings, 'friction')
            surface.prop(settings, 'bounce')
            surface.separator()
            surface.prop(settings, 'use_margin')
            value = surface.row()
            value.enabled = settings.use_margin
            value.prop(settings, 'margin')

        groups = panel_section(layout, "collision_groups", "Collision Groups", 'GROUP', closed=True)
        if groups is not None:
            groups.use_property_split = False
            groups.prop(settings, 'layers', text="")


classes = (BalloonSettings, BALLOON_OT_generate, BALLOON_PT_panel)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Object.balloon_settings = PointerProperty(type=BalloonSettings)
    bpy.types.Scene.balloon_settings = PointerProperty(type=BalloonSettings)


def unregister():
    del bpy.types.Object.balloon_settings
    del bpy.types.Scene.balloon_settings
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
