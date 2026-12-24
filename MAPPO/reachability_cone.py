"""
Reachability cone computation for UAV swarm motion planning.

Computes the cone of feasible position updates for an agent moving with 
a given velocity while maintaining distance constraints from a target.
"""

import numpy as np
from typing import Tuple, Dict, Optional
from dataclasses import dataclass
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


@dataclass
class ReachabilityCone:
    """
    Represents a cone of reachable positions.
    
    Attributes:
        apex: Center point of the cone (starting position x_1)
        axis: Direction vector of the cone axis (normalized)
        half_angle: Half-angle of the cone in radians
        max_distance: Maximum distance reachable along the cone axis
        reachable_sphere_radius: Radius of the sphere of all reachable positions
    """
    apex: np.ndarray
    axis: np.ndarray
    half_angle: float
    max_distance: float
    reachable_sphere_radius: float


def compute_reachability_cone(
    x_1: np.ndarray,
    x_2: np.ndarray,
    v_1: np.ndarray,
    v_2: np.ndarray,
    delta_t: float,
    range_limit: float
) -> ReachabilityCone:
    """
    Compute the reachable region for x_1 while maintaining a distance constraint.
    
    Agent 1 at x_1 can move in any direction with speed |v_1| for time delta_t,
    reaching any position on a sphere of radius travel_distance centered at x_1.
    The constraint is that final position must be within range_limit of x_2_future.
    
    Returns parameters for sampling: the full reachable region is the intersection
    of the reachable sphere (centered at x_1) with the range sphere (centered at x_2_future).
    """
    # Input validation
    x_1 = np.asarray(x_1, dtype=float).flatten()
    x_2 = np.asarray(x_2, dtype=float).flatten()
    v_1 = np.asarray(v_1, dtype=float).flatten()
    v_2 = np.asarray(v_2, dtype=float).flatten()
    
    if x_1.shape != (3,) or x_2.shape != (3,):
        raise ValueError("Positions x_1 and x_2 must be 3D vectors")
    if v_1.shape != (3,) or v_2.shape != (3,):
        raise ValueError("Velocities v_1 and v_2 must be 3D vectors")
    
    # Compute speed
    speed_1 = np.linalg.norm(v_1)
    if speed_1 == 0:
        raise ValueError("v_1 must be non-zero")
    
    # Distance agent 1 can travel
    travel_distance = speed_1 * delta_t
    
    # Future position of target
    x_2_future = x_2 + delta_t * v_2
    
    # Distance from x_1 to x_2_future
    to_target = x_2_future - x_1
    dist_to_target = np.linalg.norm(to_target)
    
    # Axis points toward target (or any direction if at target)
    if dist_to_target > 1e-10:
        axis_direction = to_target / dist_to_target
    else:
        axis_direction = v_1 / speed_1
    
    # Check if entire reachable sphere is within range sphere
    if dist_to_target + travel_distance <= range_limit:
        # Entire sphere is reachable - full sphere
        half_angle = np.pi
    else:
        # Partial sphere - compute the half-angle of the reachable cone
        # Using law of cosines for the boundary of intersection
        if travel_distance > 0 and dist_to_target > 0:
            cos_half_angle = (travel_distance**2 + dist_to_target**2 - range_limit**2) / (2 * travel_distance * dist_to_target)
            cos_half_angle = np.clip(cos_half_angle, -1, 1)
            half_angle = np.arccos(cos_half_angle)
        else:
            half_angle = 0
    
    # Cap half_angle at π (full sphere in both directions)
    half_angle = np.clip(half_angle, 0, np.pi)
    
    return ReachabilityCone(
        apex=x_1.copy(),
        axis=axis_direction,
        half_angle=half_angle,
        max_distance=min(travel_distance, dist_to_target + range_limit),
        reachable_sphere_radius=travel_distance
    )


def sample_from_reachability_cone(cone: ReachabilityCone, n_samples: int = 100) -> np.ndarray:
    """
    Generate sample positions uniformly distributed within the reachability cone.
    
    Samples are constrained to lie within the intersection of:
    1. The reachable sphere (radius = cone.reachable_sphere_radius)
    2. The cone defined by the half-angle
    
    Args:
        cone: ReachabilityCone object
        n_samples: Number of samples to generate
        
    Returns:
        Array of shape (n_samples, 3) containing sampled positions
    """
    samples = []
    
    # Create two orthogonal vectors to the cone axis for local coordinates
    if np.abs(cone.axis[2]) < 0.9:
        perp1 = np.array([-cone.axis[1], cone.axis[0], 0])
    else:
        perp1 = np.array([0, -cone.axis[2], cone.axis[1]])
    perp1 = perp1 / np.linalg.norm(perp1)
    perp2 = np.cross(cone.axis, perp1)
    perp2 = perp2 / np.linalg.norm(perp2)
    
    for _ in range(n_samples):
        # For a cone with half-angle α:
        # Sample uniformly within the cone by:
        # 1. Sample distance uniformly up to sphere radius (but accounting for cone shape)
        # 2. Sample angle uniformly within cone half-angle
        # 3. Sample azimuth uniformly around axis
        
        # Sample azimuth angle (around cone axis)
        azimuth = 2 * np.pi * np.random.uniform(0, 1)
        
        # Sample polar angle within cone half-angle
        # For uniform distribution in a cone: θ sampled such that cos(θ) is uniform
        cos_theta = np.cos(cone.half_angle) + np.random.uniform(0, 1) * (1 - np.cos(cone.half_angle))
        theta = np.arccos(np.clip(cos_theta, -1, 1))
        
        # Sample distance from apex (uniform within sphere, but respecting cone constraint)
        # We use cube root for uniform volume sampling within a sphere
        r = cone.reachable_sphere_radius * (np.random.uniform(0, 1) ** (1/3))
        
        # Construct direction vector at angle theta from cone axis
        direction = (np.cos(theta) * cone.axis + 
                    np.sin(theta) * np.cos(azimuth) * perp1 +
                    np.sin(theta) * np.sin(azimuth) * perp2)
        direction = direction / (np.linalg.norm(direction) + 1e-10)
        
        position = cone.apex + r * direction
        samples.append(position)
    
    return np.array(samples)


def plot_reachability_cone(x_1, x_2, v_1, v_2, delta_t, range_limit):
    """Plot reachability cone in 3D."""
    cone = compute_reachability_cone(x_1, x_2, v_1, v_2, delta_t, range_limit)
    x_1_future = x_1 + delta_t * v_1
    x_2_future = x_2 + delta_t * v_2
    
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')
    
    # Sample reachable positions from cone
    samples = sample_from_reachability_cone(cone, n_samples=2000)
    ax.scatter(samples[:, 0], samples[:, 1], samples[:, 2], 
              c='cyan', s=10, alpha=0.3, label='Reachable positions')
    
    # Range constraint sphere (semi-transparent)
    u = np.linspace(0, 2 * np.pi, 40)
    v = np.linspace(0, np.pi, 30)
    x_range = x_2_future[0] + range_limit * np.outer(np.cos(u), np.sin(v))
    y_range = x_2_future[1] + range_limit * np.outer(np.sin(u), np.sin(v))
    z_range = x_2_future[2] + range_limit * np.outer(np.ones(np.size(u)), np.cos(v))
    ax.plot_surface(x_range, y_range, z_range, alpha=0.05, color='red')
    
    
    # Cone axis
    ax.plot([x_1[0], x_2_future[0]], 
            [x_1[1], x_2_future[1]], 
            [x_1[2], x_2_future[2]], 
            'g--', linewidth=2, label='Cone axis', zorder=9)
    
    # Start and end positions with smaller markers
    ax.scatter(*x_1, color='green', s=50, marker='o', zorder=15)
    ax.text(x_1[0], x_1[1], x_1[2], '  1', fontsize=10, color='green', weight='bold')
    
    ax.scatter(*x_1_future, color='green', s=50, marker='o', zorder=15)
    ax.text(x_1_future[0], x_1_future[1], x_1_future[2], '  1*', fontsize=10, color='green', weight='bold')
    
    ax.scatter(*x_2, color='red', s=50, marker='o', zorder=15)
    ax.text(x_2[0], x_2[1], x_2[2], '  2', fontsize=10, color='red', weight='bold')
    
    ax.scatter(*x_2_future, color='red', s=50, marker='o', zorder=15)
    ax.text(x_2_future[0], x_2_future[1], x_2_future[2], '  2*', fontsize=10, color='red', weight='bold')
    
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title('Reachability Cone - Positions Reachable by Agent 1 after Δt')
    ax.legend(fontsize=10, loc='upper left')
    ax.grid(True, alpha=0.3)
    
    return fig, ax


if __name__ == "__main__":
    # Example usage
    x_1 = np.array([0, 0, 0])
    x_2 = np.array([8.5, 0, 0])
    v_1 = np.array([1, 0, 0])  # Moving toward target
    v_2 = np.array([1, 1, 0])  # Stationary target
    delta_t = 1.0
    range_limit = 10.0
    
    cone = compute_reachability_cone(x_1, x_2, v_1, v_2, delta_t, range_limit)
    
    print(f"Cone apex: {cone.apex}")
    print(f"Cone axis: {cone.axis}")
    print(f"Cone half-angle (degrees): {np.degrees(cone.half_angle):.2f}")
    print(f"Max reachable distance: {cone.max_distance:.4f}")
    print(f"Reachable sphere radius: {cone.reachable_sphere_radius:.4f}")
    
    # Sample positions from cone
    samples = sample_from_reachability_cone(cone, n_samples=10)
    print(f"\nSample positions from cone:")
    print(samples)
    
    print("\n" + "="*70)
    print("GENERATING 3D VISUALIZATION")
    print("="*70)
    
    # Generate 3D plot
    fig, ax = plot_reachability_cone(x_1, x_2, v_1, v_2, delta_t, range_limit)
    plt.savefig('/Users/dhananjaytiwari/Documents/MERL/UAV_Swarm_Motion_Planning_and_Networking/reachability_cone_3d_plot.png', dpi=150, bbox_inches='tight')
    print("✓ 3D plot saved as 'reachability_cone_3d_plot.png'")
    plt.show()
