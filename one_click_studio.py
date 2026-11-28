"""
One-Click Studio — Blender Render Optimization Addon
=====================================================
Author  : Revant
Version : 1.5.1
Blender : 4.0+ (tested on 4.2 LTS and 5.3)

KEY PROBLEM THIS SOLVES:
  If you wait hours for small review renders on a 4-core / 8 GB RAM machine,
  use the "Draft Preview" button. It renders in seconds instead of hours,
  good enough to review lighting, composition, and colours. Switch to
  "Restore Final Settings" when you are ready for the real render.

Features:
  1. Draft Preview     — 25% resolution, 16 samples, Simplify on → renders in seconds
  2. Auto-Optimize     — reads your CPU/RAM/GPU and tunes Blender for your machine
  3. Render Presets    — Fast / Balanced / Quality manual overrides
  4. Studio Lighting   — Key + Fill + Rim soft-box rig
  5. Scene Cleanup     — orphan data purge

v1.5.1 fixes:
  - FIX: "Restore Final Settings" now restores every setting Draft changed
    (bounces, noise threshold, Fast GI, clamping, persistent data, device ...);
    before, final renders silently kept 2 bounces and a 10x noisier threshold
  - FIX: Draft Preview pressed twice no longer overwrites the saved final settings
  - FIX: GPU detection checks each backend on its own and ignores stale entries
  - FIX: RAM is detected on macOS (was always reported as 4 GB)
  - FIX: the panel no longer rescans GPUs on every redraw

v1.5.0 additions:
  - FIX: Draft preview no longer destroys UV maps/displacement (subdiv floor is 1)
  - FIX: Addon no longer permanently overwrites your custom Color Management
  - NEW: Cycles Light Tree, Fast GI, and Firefly Clamping dramatically improve low-sample quality
"""

bl_info = {
    "name":        "One-Click Studio",
    "author":      "Revant",
    "version":     (1, 5, 1),
    "blender":     (4, 0, 0),
    "location":    "View3D > Sidebar > Studio",
    "description": "Draft preview + auto-tuned rendering + studio lighting",
    "warning":     "",
    "doc_url":     "",
    "category":    "Render",
}

import os
import platform
import bpy
from bpy.types import Operator, Panel
from bpy.utils import register_class, unregister_class
from bpy.props import EnumProperty, IntProperty


# ===========================================================================
# System Detection
# ===========================================================================
def _get_cpu_cores() -> int:
    return os.cpu_count() or 4


def _get_ram_gb() -> tuple:
    """(total_gb, available_gb) — cross-platform, no psutil."""
    total_gb, avail_gb = 4.0, 2.0
    try:
        if platform.system() == "Windows":
            import ctypes
            class _MEM(ctypes.Structure):
                _fields_ = [
                    ("dwLength",                 ctypes.c_ulong),
                    ("dwMemoryLoad",             ctypes.c_ulong),
                    ("ullTotalPhys",             ctypes.c_ulonglong),
                    ("ullAvailPhys",             ctypes.c_ulonglong),
                    ("ullTotalPageFile",         ctypes.c_ulonglong),
                    ("ullAvailPageFile",         ctypes.c_ulonglong),
                    ("ullTotalVirtual",          ctypes.c_ulonglong),
                    ("ullAvailVirtual",          ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            s = _MEM(); s.dwLength = ctypes.sizeof(s)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
            total_gb = s.ullTotalPhys / (1024 ** 3)
            avail_gb = s.ullAvailPhys / (1024 ** 3)
        elif platform.system() == "Linux":
            with open("/proc/meminfo") as f:
                d = {k: int(v.split()[0]) for k, v in
                     (l.split(":", 1) for l in f if ":" in l)}
            total_gb = d.get("MemTotal",     4 * 1048576) / 1048576
            avail_gb = d.get("MemAvailable", 2 * 1048576) / 1048576
        else:  # macOS and other POSIX systems have no /proc/meminfo
            total_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024 ** 3)
            avail_gb = total_gb  # free memory is not exposed portably; show total
    except Exception:
        pass
    return round(total_gb, 1), round(avail_gb, 1)


_GPU_BACKENDS = ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI")
_gpu_cache = None   # (backend or None), filled on first use; scanning is slow


def _find_gpu_backend(refresh: bool = False):
    """
    Return the first Cycles backend that has a usable GPU, or None.
    Each backend is queried on its own: cp.devices also keeps entries for
    backends and GPUs that are no longer present, so it can't be trusted alone.
    Scanning drivers is slow, so the answer is cached until refresh=True.
    """
    global _gpu_cache
    if _gpu_cache is not None and not refresh:
        return _gpu_cache[0]
    backend = None
    try:
        cp = bpy.context.preferences.addons["cycles"].preferences
        for dt in _GPU_BACKENDS:
            try:
                if any(d.type == dt for d in cp.get_devices_for_type(dt)):
                    backend = dt
                    break
            except Exception:
                pass
    except (KeyError, AttributeError):
        pass
    _gpu_cache = (backend,)
    return backend


def _has_gpu(refresh: bool = False) -> bool:
    return _find_gpu_backend(refresh) is not None


def _classify_machine(cores, ram, gpu) -> str:
    if gpu:            return "QUALITY"
    if cores <= 4 or ram <= 8: return "FAST"
    if cores <= 8 or ram <= 16: return "BALANCED"
    return "QUALITY"


def _recommended_threads(cores: int) -> int:
    if cores <= 2: return 1
    if cores <= 4: return cores - 1
    return cores - 2


def _recommended_memory_cache_mb(total_gb: float) -> int:
    return max(512, min(int(total_gb * 1024 * 0.40), 16384))


def _recommended_tile_size(cores: int, gpu: bool) -> int:
    if gpu:       return 256
    if cores <= 4: return 32
    if cores <= 8: return 64
    return 128


# ===========================================================================
# Draft settings snapshot key — stored in scene custom properties
# ===========================================================================
_DRAFT_KEY = "ocs_saved_final_settings"


# ===========================================================================
# Render Preset Definitions
# ===========================================================================
_RENDER_PRESETS = {
    # ── DRAFT  ──────────────────────────────────────────────────────────────
    # 16 samples + AI denoiser + 25% res + Simplify = seconds per render
    # Purpose: check composition, lighting, colour grading — NOT final quality
    # NOTE: simplify_subdivision floor is 1 (enforced in _apply_preset_settings)
    #       so UV maps and displacement texture detail are preserved.
    "DRAFT": {
        "res_pct":                       25,
        "cycles_samples":                16,
        "cycles_adaptive_threshold":     0.1,
        "cycles_use_adaptive_sampling":  True,
        "cycles_use_denoising":          True,
        "cycles_use_light_tree":         True,    # Faster multi-light sampling
        "cycles_use_fast_gi":            True,    # Fast AO bounce approx
        "cycles_sample_clamp_direct":    0.0,
        "cycles_sample_clamp_indirect":  10.0,    # Kill fireflies aggressively
        "cycles_max_bounces":            2,
        "cycles_diffuse_bounces":        1,
        "cycles_glossy_bounces":         1,
        "cycles_transmission_bounces":   2,
        "cycles_transparent_max_bounces":2,
        "cycles_caustics_reflective":    False,
        "cycles_caustics_refractive":    False,
        "cycles_volume_step_rate":       2.0,
        "use_simplify":                  True,
        "simplify_subdivision":          1,   # floor 1 keeps UVs/displacement intact
        "simplify_child_particles":      0.0,
        "eevee_taa_render_samples":      8,
        "eevee_shadow_cube_size":        "256",
        "eevee_shadow_cascade_size":     "256",
        "eevee_use_ssr":                 False,
        "eevee_use_bloom":               False,
        "eevee_use_volumetric_lights":   False,
        "eevee_use_motion_blur":         False,
        "eevee_use_gtao":                False,
    },
    # ── FAST ────────────────────────────────────────────────────────────────
    "FAST": {
        "res_pct":                       50,      # Renders 1/4 the pixels of full 1080p
        "cycles_samples":                16,      # Absolute minimum for AI Denoiser
        "cycles_adaptive_threshold":     0.1,     # Stop early on clean areas
        "cycles_use_adaptive_sampling":  True,
        "cycles_use_denoising":          True,
        "cycles_use_light_tree":         True,
        "cycles_use_fast_gi":            True,
        "cycles_sample_clamp_direct":    0.0,
        "cycles_sample_clamp_indirect":  1.0,     # Extreme clamping, zero firefly calculation
        "cycles_max_bounces":            2,       # Bare minimum light transport
        "cycles_diffuse_bounces":        0,       # Fast GI AO completely fakes diffuse
        "cycles_glossy_bounces":         0,       # Only direct reflections, no bounced reflections
        "cycles_transmission_bounces":   2,
        "cycles_transparent_max_bounces":2,
        "cycles_caustics_reflective":    False,
        "cycles_caustics_refractive":    False,
        "cycles_volume_step_rate":       2.0,     # Very low quality volumes
        "use_simplify":                  True,
        "simplify_subdivision":          1,       # Keep UVs, discard all dense geo
        "simplify_child_particles":      0.0,     # No child particles rendered
        "eevee_taa_render_samples":      16,
        "eevee_shadow_cube_size":        "512",
        "eevee_shadow_cascade_size":     "512",
        "eevee_use_ssr":                 False,
        "eevee_use_bloom":               False,
        "eevee_use_volumetric_lights":   False,
        "eevee_use_motion_blur":         False,
        "eevee_use_gtao":                True,
    },
    # ── BALANCED ────────────────────────────────────────────────────────────
    "BALANCED": {
        "res_pct":                       100,
        "cycles_samples":                128,     # Reduced from 256 for speed
        "cycles_adaptive_threshold":     0.02,
        "cycles_use_adaptive_sampling":  True,
        "cycles_use_denoising":          True,
        "cycles_use_light_tree":         True,
        "cycles_use_fast_gi":            True,    # Speedup: rely on AO for deep bounces
        "cycles_sample_clamp_direct":    0.0,
        "cycles_sample_clamp_indirect":  10.0,
        "cycles_max_bounces":            6,       # Reduced from 8
        "cycles_diffuse_bounces":        3,
        "cycles_glossy_bounces":         3,
        "cycles_transmission_bounces":   6,
        "cycles_transparent_max_bounces":6,
        "cycles_caustics_reflective":    False,
        "cycles_caustics_refractive":    False,
        "cycles_volume_step_rate":       1.0,
        "use_simplify":                  True,    # Speedup: cap subdivs
        "simplify_subdivision":          3,
        "simplify_child_particles":      1.0,
        "eevee_taa_render_samples":      64,
        "eevee_shadow_cube_size":        "1024",
        "eevee_shadow_cascade_size":     "1024",
        "eevee_use_ssr":                 True,
        "eevee_use_bloom":               True,
        "eevee_use_volumetric_lights":   True,
        "eevee_use_motion_blur":         True,
        "eevee_use_gtao":                True,
    },
    # ── QUALITY ─────────────────────────────────────────────────────────────
    "QUALITY": {
        "res_pct":                       100,
        "cycles_samples":                512,     # Reduced from 1024
        "cycles_adaptive_threshold":     0.005,
        "cycles_use_adaptive_sampling":  True,
        "cycles_use_denoising":          True,
        "cycles_use_light_tree":         True,
        "cycles_use_fast_gi":            True,    # Significant speed boost even for final
        "cycles_sample_clamp_direct":    0.0,
        "cycles_sample_clamp_indirect":  15.0,    # Light clamping adds speed, saves samples
        "cycles_max_bounces":            8,       # Reduced from 12
        "cycles_diffuse_bounces":        4,
        "cycles_glossy_bounces":         4,
        "cycles_transmission_bounces":   8,
        "cycles_transparent_max_bounces":8,
        "cycles_caustics_reflective":    False,   # Caustics are extremely slow on CPU
        "cycles_caustics_refractive":    False,
        "cycles_volume_step_rate":       0.1,
        "use_simplify":                  False,
        "simplify_subdivision":          6,
        "simplify_child_particles":      1.0,
        "eevee_taa_render_samples":      128,
        "eevee_shadow_cube_size":        "2048",
        "eevee_shadow_cascade_size":     "2048",
        "eevee_use_ssr":                 True,
        "eevee_use_bloom":               True,
        "eevee_use_volumetric_lights":   True,
        "eevee_use_motion_blur":         True,
        "eevee_use_gtao":                True,
    },
}

# ---------------------------------------------------------------------------
# Studio light definitions
# ---------------------------------------------------------------------------
_STUDIO_LIGHTS = [
    {"name": "OCS_Key_Light",  "energy": 800, "color": (1.0, 0.97, 0.92),
     "size": 2.0, "size_y": 1.2, "location": (4.0, -4.0, 6.0)},
    {"name": "OCS_Fill_Light", "energy": 300, "color": (0.88, 0.92, 1.0),
     "size": 3.0, "size_y": 1.8, "location": (-4.0, -3.0, 3.5)},
    {"name": "OCS_Rim_Light",  "energy": 500, "color": (1.0, 1.0, 1.0),
     "size": 1.5, "size_y": 0.9, "location": (0.5, 5.5, 5.0)},
]
_RIG_EMPTY_NAME    = "OCS_Studio_Rig"
_TARGET_EMPTY_NAME = "OCS_Rig_Target"


# ===========================================================================
# Helpers
# ===========================================================================

def _set_agx_if_default(scene) -> None:
    """
    Only switch to AgX if the scene is still using the Blender-default
    'Standard' transform. Never override a user's intentional choice.
    Silently does nothing if AgX is not available.
    """
    current = scene.view_settings.view_transform
    # Do not touch color management if user has made a choice
    if current not in ("Standard", "Raw"):
        return
    try:
        scene.view_settings.view_transform = "AgX"
    except TypeError:
        pass  # AgX not available — leave whatever is set


def _enable_gpu_in_prefs() -> bool:
    """Select the detected GPU backend and enable its GPUs (CPU left as the user set it)."""
    dt = _find_gpu_backend()
    if dt is None:
        return False
    try:
        cp = bpy.context.preferences.addons["cycles"].preferences
        cp.compute_device_type = dt
        for d in cp.get_devices_for_type(dt):
            if d.type == dt:
                d.use = True
        return True
    except (KeyError, AttributeError, TypeError):
        return False


def _purge_orphans() -> None:
    try:
        bpy.ops.outliner.orphans_purge(
            do_local_ids=True, do_linked_ids=True, do_recursive=True)
    except TypeError:
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True)
    except RuntimeError:
        for col in (bpy.data.meshes, bpy.data.materials, bpy.data.textures,
                    bpy.data.images, bpy.data.node_groups,
                    bpy.data.curves, bpy.data.cameras, bpy.data.lights):
            for block in list(col):
                if block.users == 0:
                    col.remove(block)


def _remove_rig_objects() -> bool:
    names = {_RIG_EMPTY_NAME, _TARGET_EMPTY_NAME} | {l["name"] for l in _STUDIO_LIGHTS}
    removed = False
    for obj in list(bpy.data.objects):
        if obj.name in names:
            data = getattr(obj, "data", None)
            bpy.data.objects.remove(obj, do_unlink=True)
            if data and data.users == 0:
                try: bpy.data.lights.remove(data)
                except Exception: pass
            removed = True
    return removed


def _rig_exists() -> bool:
    return _RIG_EMPTY_NAME in bpy.data.objects


def _is_draft_active() -> bool:
    """True if draft mode has been activated (snapshot key exists)."""
    return _DRAFT_KEY in bpy.context.scene


# Every scene setting the presets or system tuning can change, so that
# "Restore Final Settings" puts all of them back, not just a few.
_SNAPSHOT_ATTRS = {
    "render": (
        "engine", "resolution_percentage", "use_simplify", "simplify_subdivision",
        "simplify_child_particles", "use_lock_interface", "use_persistent_data",
        "threads_mode", "threads", "tile_x", "tile_y",
    ),
    "cycles": (
        "samples", "adaptive_threshold", "use_adaptive_sampling", "use_denoising",
        "denoiser", "max_bounces", "diffuse_bounces", "glossy_bounces",
        "transmission_bounces", "transparent_max_bounces", "sample_clamp_direct",
        "sample_clamp_indirect", "use_light_tree", "use_fast_gi",
        "caustics_reflective", "caustics_refractive", "volume_step_rate",
        "use_preview_denoising", "device",
    ),
    "eevee": (
        "taa_render_samples", "use_gtao", "gtao_distance", "use_motion_blur",
        "use_bloom", "use_ssr", "use_ssr_refraction", "use_volumetric_lights",
        "shadow_cube_size", "shadow_cascade_size",
    ),
    "view_settings": ("view_transform", "look"),
}


def _snapshot_final_settings(scene) -> None:
    """Store current settings so we can restore them after draft preview."""
    import json
    snap = {}
    for group, attrs in _SNAPSHOT_ATTRS.items():
        owner = getattr(scene, group, None)
        if owner is None:
            continue
        values = {}
        for attr in attrs:
            if hasattr(owner, attr):
                value = getattr(owner, attr)
                if isinstance(value, (bool, int, float, str)):
                    values[attr] = value
        snap[group] = values
    scene[_DRAFT_KEY] = json.dumps(snap)


def _restore_final_settings(scene) -> None:
    """Restore settings saved before draft mode was activated."""
    import json
    raw = scene.get(_DRAFT_KEY)
    if not raw:
        return
    try:
        snap = json.loads(raw)
    except Exception:
        return
    # Engine first: some settings only accept values valid for the active engine.
    for group in ("render", "cycles", "eevee", "view_settings"):
        owner = getattr(scene, group, None)
        if owner is None:
            continue
        for attr, value in snap.get(group, {}).items():
            try:
                setattr(owner, attr, value)
            except (AttributeError, TypeError, ValueError):
                pass   # property renamed/removed in this Blender version
    del scene[_DRAFT_KEY]


# ---------------------------------------------------------------------------
# Core apply functions
# ---------------------------------------------------------------------------
def _apply_preset_settings(scene, cfg: dict) -> None:
    """Apply preset dict to scene (no system tuning — that's done separately)."""
    # Force Cycles as the primary optimized engine
    scene.render.engine = "CYCLES"
    engine = scene.render.engine

    # Resolution
    scene.render.resolution_percentage = cfg.get("res_pct", 100)

    # Simplify — big speedup for complex geometry/particles.
    # We NEVER set subdivision below 1 so UV maps and displacement stay intact.
    scene.render.use_simplify = cfg.get("use_simplify", False)
    if hasattr(scene.render, "simplify_subdivision"):
        subiv = max(1, cfg.get("simplify_subdivision", 6))   # floor at 1
        scene.render.simplify_subdivision     = subiv
    if hasattr(scene.render, "simplify_child_particles"):
        scene.render.simplify_child_particles = cfg.get("simplify_child_particles", 1.0)

    # Lock interface during render: all CPU cycles go to rendering
    scene.render.use_lock_interface = True

    # Color management: only touch it if user is on a raw/default transform
    _set_agx_if_default(scene)

    # Universal
    scene.render.use_persistent_data = True

    if engine == "CYCLES":
        _apply_cycles(scene, cfg)
    elif engine in {"BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"}:
        _apply_eevee(scene, cfg)


def _apply_system_tuning(scene, cores, total_ram, gpu) -> None:
    """Hardware-specific tuning on top of the preset."""
    threads  = _recommended_threads(cores)
    cache_mb = _recommended_memory_cache_mb(total_ram)
    tile     = _recommended_tile_size(cores, gpu)

    scene.render.threads_mode = "FIXED"
    scene.render.threads      = threads
    bpy.context.preferences.system.memory_cache_limit = cache_mb

    if hasattr(scene.render, "tile_x"):   # Blender < 3.0
        scene.render.tile_x = tile
        scene.render.tile_y = tile

    if scene.render.engine == "CYCLES":
        if gpu and _enable_gpu_in_prefs():
            scene.cycles.device = "GPU"
        else:
            scene.cycles.device = "CPU"


def _apply_cycles(scene, cfg: dict) -> None:
    c = scene.cycles
    c.use_adaptive_sampling   = cfg["cycles_use_adaptive_sampling"]
    c.adaptive_threshold      = cfg["cycles_adaptive_threshold"]
    c.samples                 = cfg["cycles_samples"]
    c.use_denoising           = cfg["cycles_use_denoising"]
    
    # Bounces
    c.max_bounces             = cfg["cycles_max_bounces"]
    c.diffuse_bounces         = cfg["cycles_diffuse_bounces"]
    c.glossy_bounces          = cfg["cycles_glossy_bounces"]
    c.transmission_bounces    = cfg["cycles_transmission_bounces"]
    c.transparent_max_bounces = cfg["cycles_transparent_max_bounces"]
    
    # Advanced Noise Reduction
    c.sample_clamp_direct     = cfg["cycles_sample_clamp_direct"]
    c.sample_clamp_indirect   = cfg["cycles_sample_clamp_indirect"]
    if hasattr(c, "use_light_tree"):
        c.use_light_tree      = cfg["cycles_use_light_tree"]
    if hasattr(c, "use_fast_gi"):
        c.use_fast_gi         = cfg["cycles_use_fast_gi"]
        
    try:   c.denoiser = "OPENIMAGEDENOISE"
    except TypeError: pass
    if hasattr(c, "use_caustics_reflective"):
        c.use_caustics_reflective = cfg["cycles_caustics_reflective"]
    if hasattr(c, "use_caustics_refractive"):
        c.use_caustics_refractive = cfg["cycles_caustics_refractive"]
    if hasattr(c, "volume_step_rate"):
        c.volume_step_rate = cfg["cycles_volume_step_rate"]
    # Viewport denoising for faster interactive feedback
    if hasattr(c, "use_preview_denoising"):
        c.use_preview_denoising = True


def _apply_eevee(scene, cfg: dict) -> None:
    e = scene.eevee
    def _s(attr, val):
        if hasattr(e, attr): setattr(e, attr, val)
    _s("taa_render_samples",    cfg["eevee_taa_render_samples"])
    _s("use_gtao",              cfg["eevee_use_gtao"])
    _s("gtao_distance",         0.2)
    _s("use_motion_blur",       cfg["eevee_use_motion_blur"])
    _s("use_bloom",             cfg["eevee_use_bloom"])
    _s("use_ssr",               cfg["eevee_use_ssr"])
    _s("use_ssr_refraction",    cfg["eevee_use_ssr"])
    _s("use_volumetric_lights", cfg["eevee_use_volumetric_lights"])
    _s("shadow_cube_size",      cfg["eevee_shadow_cube_size"])
    _s("shadow_cascade_size",   cfg["eevee_shadow_cascade_size"])


# ===========================================================================
# OPERATOR 1 — Draft Preview  ★ KEY FEATURE
# ===========================================================================
class OCS_OT_DraftPreview(Operator):
    """
    Enable Draft Preview mode: 25% resolution, 16 samples, Simplify on.
    Your current settings are saved so you can restore them later.
    Renders take seconds instead of hours — ideal for checking changes.
    """
    bl_idname  = "ocs.draft_preview"
    bl_label   = "Enable Draft Preview"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        scene = context.scene
        # Save current settings before touching anything, but only once:
        # a second press must not replace the final settings with draft ones.
        if not _is_draft_active():
            _snapshot_final_settings(scene)
        # Apply draft preset
        cfg = _RENDER_PRESETS["DRAFT"]
        _apply_preset_settings(scene, cfg)
        # Also apply system tuning for maximum draft speed
        cores, (total_ram, avail_ram) = _get_cpu_cores(), _get_ram_gb()
        gpu = _has_gpu()
        _apply_system_tuning(scene, cores, total_ram, gpu)

        self.report(
            {"INFO"},
            "DRAFT mode ON — 25% res, 16 samples, Simplify, AI denoise. "
            "Click 'Restore Final' when done reviewing.",
        )
        return {"FINISHED"}


# ===========================================================================
# OPERATOR 2 — Restore Final Settings  ★ KEY FEATURE
# ===========================================================================
class OCS_OT_RestoreFinal(Operator):
    """Restore render settings saved before Draft Preview was activated."""
    bl_idname  = "ocs.restore_final"
    bl_label   = "Restore Final Settings"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        if not _is_draft_active():
            self.report({"WARNING"}, "No draft snapshot found — nothing to restore.")
            return {"CANCELLED"}
        _restore_final_settings(context.scene)
        self.report({"INFO"}, "Final render settings restored.")
        return {"FINISHED"}


# ===========================================================================
# OPERATOR 3 — Auto-Optimize
# ===========================================================================
class OCS_OT_AutoOptimize(Operator):
    """Detect system hardware and apply the best render settings automatically."""
    bl_idname  = "ocs.auto_optimize"
    bl_label   = "Auto-Optimize for This Machine"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        scene                    = context.scene
        cores                    = _get_cpu_cores()
        total_ram, avail_ram     = _get_ram_gb()
        gpu                      = _has_gpu(refresh=True)
        preset_key               = _classify_machine(cores, total_ram, gpu)
        cfg                      = _RENDER_PRESETS[preset_key]

        _apply_preset_settings(scene, cfg)
        _apply_system_tuning(scene, cores, total_ram, gpu)

        threads  = _recommended_threads(cores)
        cache_mb = _recommended_memory_cache_mb(total_ram)
        tile     = _recommended_tile_size(cores, gpu)

        self.report(
            {"INFO"},
            f"Auto-Optimized [{preset_key}] | "
            f"{threads}/{cores} threads | {cache_mb} MB cache | "
            f"Tile {tile}px | {'GPU' if gpu else 'CPU'}",
        )
        return {"FINISHED"}


# ===========================================================================
# OPERATOR 4 — Manual Preset
# ===========================================================================
class OCS_OT_OptimizeRender(Operator):
    """Apply a manually chosen render quality preset."""
    bl_idname  = "ocs.optimize_render"
    bl_label   = "Apply Render Preset"
    bl_options = {"REGISTER", "UNDO"}

    preset: EnumProperty(
        name="Preset",
        items=[
            ("FAST",     "Fast (CPU/Old Machine)", "Reduced settings + AI denoise"),
            ("BALANCED", "Balanced",               "Good defaults for mid-range machines"),
            ("QUALITY",  "Quality (Final Render)", "High-fidelity — needs GPU or patience"),
        ],
        default="BALANCED",
    )

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=300)

    def draw(self, context):
        layout = self.layout
        layout.use_property_split    = True
        layout.use_property_decorate = False
        layout.prop(self, "preset", expand=True)
        if self.preset == "FAST":
            col = layout.column()
            col.alert = True
            col.label(text="AI denoiser compensates for low sample count.", icon="INFO")

    def execute(self, context):
        scene = context.scene
        cfg   = _RENDER_PRESETS[self.preset]
        _apply_preset_settings(scene, cfg)
        cores, (total_ram, _) = _get_cpu_cores(), _get_ram_gb()
        _apply_system_tuning(scene, cores, total_ram, _has_gpu())
        self.report({"INFO"}, f"[{self.preset}] preset applied.")
        return {"FINISHED"}


# ===========================================================================
# OPERATOR 5 — Add Studio Lighting
# ===========================================================================
class OCS_OT_AddStudioLighting(Operator):
    """Add a 3-point Key+Fill+Rim area-light rig."""
    bl_idname  = "ocs.add_studio_lighting"
    bl_label   = "Add Studio Lighting"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        _remove_rig_objects()
        bpy.ops.object.empty_add(type="PLAIN_AXES", location=(0.0, 0.0, 0.0))
        rig_root = context.active_object
        rig_root.name = _RIG_EMPTY_NAME

        bpy.ops.object.empty_add(type="SPHERE", location=(0.0, 0.0, 1.0))
        target = context.active_object
        target.name = _TARGET_EMPTY_NAME
        target.empty_display_size = 0.3
        target.parent = rig_root

        for ld in _STUDIO_LIGHTS:
            bpy.ops.object.light_add(type="AREA", location=ld["location"])
            obj = context.active_object
            obj.name = ld["name"]
            d = obj.data
            d.energy = ld["energy"]; d.color = ld["color"]; d.size = ld["size"]
            if hasattr(d, "shape"):
                d.shape = "RECTANGLE"; d.size_y = ld["size_y"]
            if hasattr(d, "shadow_soft_size"):
                d.shadow_soft_size = ld["size"]
            con = obj.constraints.new(type="TRACK_TO")
            con.target = target; con.track_axis = "TRACK_NEGATIVE_Z"
            con.up_axis = "UP_Y"; obj.parent = rig_root

        self.report({"INFO"}, "Studio rig added. Move 'OCS_Studio_Rig' to reposition.")
        return {"FINISHED"}


# ===========================================================================
# OPERATOR 6 — Remove Studio Lighting
# ===========================================================================
class OCS_OT_RemoveStudioLighting(Operator):
    """Remove the OCS studio lighting rig."""
    bl_idname  = "ocs.remove_studio_lighting"
    bl_label   = "Remove Studio Lighting"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        if _remove_rig_objects():
            self.report({"INFO"}, "Studio lighting rig removed.")
        else:
            self.report({"INFO"}, "No OCS rig found.")
        return {"FINISHED"}


# ===========================================================================
# OPERATOR 7 — Clean Scene
# ===========================================================================
class OCS_OT_CleanScene(Operator):
    """Remove all unused data blocks (with confirmation)."""
    bl_idname  = "ocs.clean_scene"
    bl_label   = "Clean Scene"
    bl_options = {"REGISTER", "UNDO"}

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        _purge_orphans()
        self.report({"INFO"}, "Scene cleaned — orphan data blocks purged.")
        return {"FINISHED"}


# ===========================================================================
# UI PANEL
# ===========================================================================
class OCS_PT_MainPanel(Panel):
    bl_label       = "One-Click Studio"
    bl_idname      = "OCS_PT_MainPanel"
    bl_space_type  = "VIEW_3D"
    bl_region_type = "UI"
    bl_category    = "Studio"

    def draw(self, context):
        layout = self.layout
        scene  = context.scene
        engine = scene.render.engine

        # ── DRAFT PREVIEW ─────────────────────────────────────────────────
        box = layout.box()
        col = box.column(align=True)

        in_draft = _is_draft_active()
        if in_draft:
            col.alert = True
            col.label(text="● DRAFT MODE ACTIVE", icon="HIDE_OFF")
            col.label(text="25% res · 16 samples · Simplified", icon="BLANK1")
            col.separator(factor=0.3)
            row = col.row()
            row.scale_y = 1.5
            row.alert   = False
            row.operator("ocs.restore_final", icon="RECOVER_LAST",
                         text="Restore Final Settings")
        else:
            col.label(text="Quick Preview (Seconds)", icon="RENDER_STILL")
            col.label(text="Check changes without full render", icon="BLANK1")
            col.separator(factor=0.3)
            row = col.row()
            row.scale_y = 1.6
            row.operator("ocs.draft_preview", icon="HIDE_OFF",
                         text="Enable Draft Preview")

        layout.separator(factor=0.5)

        # ── SYSTEM INFO ────────────────────────────────────────────────────
        box = layout.box()
        col = box.column(align=True)
        col.label(text="System Info", icon="DESKTOP")

        cores              = _get_cpu_cores()
        total_ram, avail_ram = _get_ram_gb()
        gpu                = _has_gpu()
        preset             = _classify_machine(cores, total_ram, gpu)

        col.label(text=f"CPU: {cores} cores  |  "
                       f"RAM: {avail_ram:.1f}/{total_ram:.1f} GB free",
                  icon="PARTICLE_POINT")
        col.label(text=f"GPU: {'Detected' if gpu else 'Not found'}",
                  icon="GPU" if gpu else "X")
        col.label(text=f"Auto-preset: {preset}  |  "
                       f"Threads: {_recommended_threads(cores)}/{cores}",
                  icon="PRESET")

        row = col.row()
        row.scale_y = 1.4
        row.operator("ocs.auto_optimize", icon="SHADERFX",
                     text="Auto-Optimize This Machine")

        layout.separator(factor=0.5)

        # ── RENDER SETTINGS ────────────────────────────────────────────────
        box = layout.box()
        col = box.column(align=True)
        col.label(text="Render Settings", icon="SCENE")
        eng_label = engine.replace("BLENDER_", "").replace("_", " ")
        col.label(text=f"Engine: {eng_label}", icon="RESTRICT_RENDER_OFF")
        if engine == "CYCLES":
            dev = getattr(scene.cycles, "device", "CPU")
            col.label(text=f"Device: {dev}",
                      icon="GPU" if dev == "GPU" else "DESKTOP")

        # Resolution percentage slider (useful for quick downsizing)
        col.separator(factor=0.3)
        col.prop(scene.render, "resolution_percentage", text="Resolution %")

        col.separator(factor=0.3)
        for pid, lbl, icn in (
            ("FAST",     "Fast  (Old/CPU)", "SORTTIME"),
            ("BALANCED", "Balanced",        "MODIFIER"),
            ("QUALITY",  "Quality",         "SHADING_RENDERED"),
        ):
            op = col.operator("ocs.optimize_render", text=lbl, icon=icn)
            op.preset = pid

        layout.separator(factor=0.5)

        # ── STUDIO LIGHTING ────────────────────────────────────────────────
        box = layout.box()
        col = box.column(align=True)
        col.label(text="Studio Lighting", icon="LIGHT")
        rig = _rig_exists()
        col.label(text="Rig: Active"       if rig else "Rig: Not present",
                  icon="CHECKMARK"         if rig else "X")
        row = col.row()
        row.scale_y = 1.3
        row.operator("ocs.add_studio_lighting", icon="LIGHT_AREA",
                     text="Add / Replace Rig")
        if rig:
            row2 = col.row()
            row2.alert = True
            row2.operator("ocs.remove_studio_lighting", icon="TRASH",
                          text="Remove Rig")

        layout.separator(factor=0.5)

        # ── SCENE CLEANUP ──────────────────────────────────────────────────
        box = layout.box()
        col = box.column(align=True)
        col.label(text="Scene Cleanup", icon="BRUSH_DATA")
        row = col.row()
        row.scale_y = 1.3
        row.alert   = True
        row.operator("ocs.clean_scene", icon="TRASH")


# ===========================================================================
# Registration
# ===========================================================================
_classes = (
    OCS_OT_DraftPreview,
    OCS_OT_RestoreFinal,
    OCS_OT_AutoOptimize,
    OCS_OT_OptimizeRender,
    OCS_OT_AddStudioLighting,
    OCS_OT_RemoveStudioLighting,
    OCS_OT_CleanScene,
    OCS_PT_MainPanel,
)


def register():
    for cls in _classes:
        register_class(cls)


def unregister():
    for cls in reversed(_classes):
        unregister_class(cls)


if __name__ == "__main__":
    register()
