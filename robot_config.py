"""
NeuroThread-R1: Neuralink-Inspired Automated Cortical Electrode Implantation Robot
===================================================================================
Complete mechanical, actuator, optical/OCT, W-25Re needle, and polyimide thread
specifications, positioning error budget, BOM, and kinematic utilities.

Coordinate Frame Convention (World / Stereotactic Frame):
  - Origin O: Nominal craniotomy cortical center (Ø22 mm craniotomy)
  - +X: Anterior-Posterior (mm), +Y: Medio-Lateral (mm), +Z: Superior/Upward (mm)
  - Insertion proceeds along local cortical surface normal (-n_cortex ~ -Z).
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
import math
from typing import Dict, List, Tuple


@dataclass
class StageAxisSpec:
    name: str
    role: str
    actuator_type: str
    guide_type: str
    encoder_type: str
    travel_mm: float
    resolution_um: float
    repeatability_um: float
    accuracy_um: float
    max_speed_mm_s: float
    max_accel_m_s2: float
    moving_mass_kg: float
    rated_force_n: float
    cogging_pct: float = 0.0


@dataclass
class GimbalAxisSpec:
    name: str
    role: str
    actuator_type: str
    travel_deg: Tuple[float, float]
    resolution_arcsec: float
    repeatability_arcsec: float
    max_speed_deg_s: float
    rated_torque_nm: float


@dataclass
class NeedleSpec:
    material: str = "W-25Re (75% Tungsten / 25% Rhenium)"
    youngs_modulus_gpa: float = 430.0
    poissons_ratio: float = 0.28
    yield_strength_mpa: float = 2200.0
    density_kg_m3: float = 19700.0
    upper_shank_diam_um: float = 40.0
    taper_start_from_tip_mm: float = 4.2
    etched_distal_length_mm: float = 3.5
    distal_diam_um: float = 24.0
    total_needle_length_mm: float = 16.0
    unsupported_length_no_pincher_mm: float = 6.0
    unsupported_length_with_pincher_mm: float = 1.45
    bevel_half_angle_deg: float = 12.0
    tip_flat_radius_um: float = 1.5
    hook_notch_width_um: float = 16.0
    hook_notch_depth_um: float = 12.0
    surface_friction_coeff: float = 0.14


@dataclass
class PincherSpec:
    material: str = "W (Tungsten wire, polished + DLC low-friction sleeve)"
    wire_diam_um: float = 50.0
    guide_collar_diam_um: float = 180.0
    axial_stroke_mm: float = 10.0
    rotary_range_deg: Tuple[float, float] = (-180.0, 180.0)
    axial_resolution_um: float = 0.5
    rotary_resolution_deg: float = 0.05
    guide_lateral_stiffness_n_m: float = 1800.0
    peel_force_limit_mn: float = 1.5


@dataclass
class PolyimideThreadSpec:
    substrate_material: str = "Polyimide (PI-2611)"
    trace_material: str = "Ti/Au/Pt thin-film + IrOx / PEDOT:PSS sites"
    youngs_modulus_gpa: float = 3.5
    poissons_ratio: float = 0.34
    tensile_strength_mpa: float = 230.0
    thickness_um: float = 4.0
    width_distal_um: float = 12.0
    width_proximal_um: float = 20.0
    width_mean_um: float = 16.0
    length_mm: float = 20.0
    target_implant_depth_mm: float = 3.0
    capture_loop_inner_um: Tuple[float, float] = (16.0, 50.0)
    num_threads: int = 64
    sites_per_thread: int = 16
    total_channels: int = 1024


@dataclass
class OpticalOCTSpec:
    stereo_cameras: int = 5
    camera_resolution_px: Tuple[int, int] = (2448, 2048)
    illuminations_nm: Tuple[int, int, int] = (405, 525, 630)
    vision_fov_mm: float = 24.0
    vision_pixel_size_um: float = 4.2
    oct_type: str = "Coaxial Swept-Source OCT (1310 nm)"
    oct_axial_res_um: float = 10.0
    oct_lateral_res_um: float = 12.0
    oct_penetration_mm: float = 2.0
    oct_surface_rate_hz: float = 200.0
    oct_sensor_noise_rms_um: float = 3.2
    vessel_keepout_margin_um: float = 150.0


@dataclass
class BrainTissueSpec:
    pia_thickness_um: float = 25.0
    pia_youngs_modulus_kpa: float = 1150.0
    pia_poisson: float = 0.45
    pia_crit_stress_kpa: float = 420.0
    gray_thickness_um: float = 2475.0
    gray_shear_modulus_kpa: float = 1.20
    gray_poisson: float = 0.465
    white_shear_modulus_kpa: float = 2.00
    white_poisson: float = 0.465
    prony_g1: float = 0.85
    prony_tau_s: float = 0.25
    cardiac_freq_hz: float = 1.20
    cardiac_amp_um: float = 140.0
    respiratory_freq_hz: float = 0.25
    respiratory_amp_um: float = 220.0


@dataclass
class NeuroThreadR1Config:
    robot_name: str = "NeuroThread-R1"
    reference_system: str = "Neuralink R1 Surgical Robot (JMIR 2019 / N1 Implant)"
    craniotomy_diam_mm: float = 22.0
    gantry_envelope_mm: Tuple[float, float, float] = (540.0, 520.0, 480.0)
    head_mass_kg: float = 1.45
    cycle_time_target_s: float = 1.50

    stage_axes: List[StageAxisSpec] = field(default_factory=lambda: [
        StageAxisSpec(
            name="X-Axis (Macro Anterior-Posterior)",
            role="Global cortical targeting",
            actuator_type="Ironless 3-Phase Linear Motor (0% cogging)",
            guide_type="THK Cross-Roller Guide (preloaded zero-backlash)",
            encoder_type="Renishaw 0.1 um Optical Linear Scale",
            travel_mm=400.0, resolution_um=0.1, repeatability_um=2.2,
            accuracy_um=6.5, max_speed_mm_s=180.0, max_accel_m_s2=6.0,
            moving_mass_kg=4.20, rated_force_n=120.0, cogging_pct=0.0,
        ),
        StageAxisSpec(
            name="Y-Axis (Macro Medio-Lateral)",
            role="Global cortical targeting",
            actuator_type="Ironless 3-Phase Linear Motor (0% cogging)",
            guide_type="THK Cross-Roller Guide (preloaded zero-backlash)",
            encoder_type="Renishaw 0.1 um Optical Linear Scale",
            travel_mm=400.0, resolution_um=0.1, repeatability_um=2.2,
            accuracy_um=6.5, max_speed_mm_s=180.0, max_accel_m_s2=6.0,
            moving_mass_kg=2.85, rated_force_n=95.0, cogging_pct=0.0,
        ),
        StageAxisSpec(
            name="Z-Axis (Macro Vertical Coarse)",
            role="Head positioning & optical focus",
            actuator_type="Ironless Linear Motor + Pneumatic Gravity Counterbalance",
            guide_type="Dual Cross-Roller Rail",
            encoder_type="Renishaw 0.1 um Optical Linear Scale",
            travel_mm=150.0, resolution_um=0.1, repeatability_um=2.5,
            accuracy_um=7.0, max_speed_mm_s=120.0, max_accel_m_s2=5.0,
            moving_mass_kg=1.45, rated_force_n=85.0, cogging_pct=0.0,
        ),
        StageAxisSpec(
            name="Zn-Axis (Micro Needle Inserter)",
            role="High-speed pial puncture & OCT motion tracking",
            actuator_type="Ironless Moving-Coil Voice Coil Actuator (VCA)",
            guide_type="Aerostatic / Flexure Low-Friction Guide",
            encoder_type="0.05 um Laser/Optical Scale + 0.01 mN Strain Load Cell",
            travel_mm=12.0, resolution_um=0.05, repeatability_um=0.4,
            accuracy_um=1.2, max_speed_mm_s=50.0, max_accel_m_s2=25.0,
            moving_mass_kg=0.0082, rated_force_n=4.5, cogging_pct=0.0,
        ),
        StageAxisSpec(
            name="Zp-Axis (Pincher Axial Drive)",
            role="Thread peeling, shaft buckling support & loop release",
            actuator_type="Miniature Piezo / Coreless Linear Micro-Stage",
            guide_type="Precision Miniature Ball Spline",
            encoder_type="0.5 um Magnetic/Optical Micro-Scale",
            travel_mm=10.0, resolution_um=0.5, repeatability_um=1.5,
            accuracy_um=3.0, max_speed_mm_s=35.0, max_accel_m_s2=12.0,
            moving_mass_kg=0.0045, rated_force_n=2.2, cogging_pct=0.0,
        ),
    ])

    gimbal_axes: List[GimbalAxisSpec] = field(default_factory=lambda: [
        GimbalAxisSpec(
            name="J4 Yaw (psi, Vertical Rotary Turret)",
            role="Spherical azimuth alignment & 12-deg bevel/micro-hook orientation",
            actuator_type="Slotless Frameless Torque Motor (1:1 Direct Drive)",
            travel_deg=(-180.0, 180.0), resolution_arcsec=1.5,
            repeatability_arcsec=4.0, max_speed_deg_s=180.0, rated_torque_nm=0.45,
        ),
        GimbalAxisSpec(
            name="J5 Pitch (theta, Cortical-Normal Tilt Clevis)",
            role="Tilt needle normal to local cortical gyrus slope",
            actuator_type="Slotless Frameless Torque Motor (1:1 Direct Drive)",
            travel_deg=(-25.0, 25.0), resolution_arcsec=1.5,
            repeatability_arcsec=4.0, max_speed_deg_s=90.0, rated_torque_nm=0.45,
        ),
    ])

    needle: NeedleSpec = field(default_factory=NeedleSpec)
    pincher: PincherSpec = field(default_factory=PincherSpec)
    thread: PolyimideThreadSpec = field(default_factory=PolyimideThreadSpec)
    optics: OpticalOCTSpec = field(default_factory=OpticalOCTSpec)
    tissue: BrainTissueSpec = field(default_factory=BrainTissueSpec)


def compute_error_budget(cfg: NeuroThreadR1Config) -> Dict[str, float]:
    """Compute root-sum-square (RSS) lateral targeting & axial depth error budgets (um)."""
    lateral_terms_um = {
        "macro_xy_repeatability": 2.2,
        "gimbal_abbe_error": 1.8,          # 4 arcsec * 90 mm lever arm -> ~1.75 um
        "cartridge_swap_datum": 2.5,       # Kinematic 3-ball magnetic mount
        "vision_oct_coregistration": 4.2,  # 1 pixel stereo/OCT calibration
        "oct_pulsation_tracking_res": 3.5, # Residual after 2 kHz Kalman tracking
        "needle_lateral_deflection": 1.4,  # Under pincher support (5 deg slope)
    }
    rss_lateral = math.sqrt(sum(v * v for v in lateral_terms_um.values()))

    axial_terms_um = {
        "macro_z_repeatability": 2.5,
        "voice_coil_zn_accuracy": 1.2,
        "oct_axial_resolution_3sigma": 5.0,
        "tissue_pulsation_residual": 3.8,
        "dimpling_recoil_uncertainty": 8.0,
    }
    rss_axial = math.sqrt(sum(v * v for v in axial_terms_um.values()))

    return {
        **lateral_terms_um,
        "rss_lateral_targeting_um": round(rss_lateral, 2),
        "rss_axial_depth_um": round(rss_axial, 2),
        "target_global_precision_um": 10.0,
        "safety_margin_vs_vessel_keepout_um": round(cfg.optics.vessel_keepout_margin_um - 3.0 * rss_lateral, 2),
    }


def compute_cycle_time_breakdown(cfg: NeuroThreadR1Config) -> Dict[str, float]:
    """Single-thread automated insertion cycle time breakdown (seconds)."""
    steps = {
        "stage_xy_transit_and_settle_s": 0.24,
        "gimbal_normal_align_s": 0.12,
        "pincher_peel_and_engage_loop_s": 0.22,
        "oct_surface_lock_and_approach_s": 0.16,
        "insert_3mm_at_2mm_s_plus_puncture_s": 0.42,  # fast approach 15 mm/s -> 2 mm/s puncture/insert
        "pincher_release_and_needle_retract_s": 0.26,
    }
    # Note: 3.0 mm insertion at 8 mm/s nominal (slowing to 2 mm/s across pia) -> ~0.42 s
    total_s = sum(steps.values())
    steps["total_per_thread_s"] = round(total_s, 3)
    steps["total_64_threads_s"] = round(total_s * cfg.thread.num_threads, 2)
    steps["total_64_threads_min"] = round(total_s * cfg.thread.num_threads / 60.0, 2)
    return steps


def compute_bom_summary(cfg: NeuroThreadR1Config) -> List[Dict[str, str]]:
    """Return structured mechanical/optical/consumable BOM entries."""
    return [
        {"subsys": "Macro Stage X/Y", "component": "Ironless Linear Motor + THK Cross-Roller + 0.1um Scale", "qty": "2", "spec": "400x400 mm, ±2.2 um, 0% cogging"},
        {"subsys": "Macro Stage Z", "component": "Ironless Linear Motor + Pneumatic Counterbalance", "qty": "1", "spec": "150 mm, ±2.5 um, 1.45 kg payload"},
        {"subsys": "Yaw & Pitch Head", "component": "Slotless Frameless Direct-Drive Yaw (±180°) + Pitch (±25°)", "qty": "2", "spec": "±180°/±25°, 0.15 arcsec, 0.45 N·m"},
        {"subsys": "Needle Drive Zn", "component": "8.2 g Low-Mass Voice Coil + 0.05 um Encoder + Load Cell", "qty": "1", "spec": "12 mm stroke, 0.1–50 mm/s, 0.01 mN"},
        {"subsys": "Pincher Drive Zp/θp", "component": "Coaxial Piezo Linear + Hollow Coreless Rotary", "qty": "1", "spec": "10 mm / ±180 deg, Ø50 um W-wire"},
        {"subsys": "Sterile Cartridge", "component": "Laser-Milled & Etched W-25Re Needle + Kinematic Mount", "qty": "1 (swap <5s)", "spec": "Ø40->Ø24 um tip, 12 deg bevel, 16 um hook"},
        {"subsys": "Optical/OCT Stack", "component": "5-Cam Multi-λ Vision (405/525/630 nm) + 1310 nm SS-OCT", "qty": "1", "spec": "200 Hz OCT, 10 um axial, 4.2 um/px"},
        {"subsys": "N1-Class Implant", "component": "64-Thread Polyimide Array + Titanium ASIC Hermetic Can", "qty": "1", "spec": "4x16 um x 20 mm, 1,024 IrOx channels"},
    ]


def export_config_dict(cfg: NeuroThreadR1Config) -> Dict:
    return {
        "robot": asdict(cfg),
        "error_budget": compute_error_budget(cfg),
        "cycle_time": compute_cycle_time_breakdown(cfg),
        "bom": compute_bom_summary(cfg),
    }


if __name__ == "__main__":
    cfg = NeuroThreadR1Config()
    print(f"=== {cfg.robot_name} Configuration Summary ===")
    print("Error budget:", compute_error_budget(cfg))
    print("Cycle time:", compute_cycle_time_breakdown(cfg))
