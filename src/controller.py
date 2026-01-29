"""
Compliant Cartesian Controller for GenCHiP
Uses MuJoCo's IK and sensor data - NO custom force computation.
"""
import numpy as np
import mujoco
from typing import Callable, Tuple, Dict, Optional


class CompliantController:
    """
    Compliant position controller with conditional termination.
    
    Implementation (Option A):
    - Low-gain position control (kp=100 vs typical 500+)
    - Incremental Cartesian steps (1mm)
    - Force-based termination via MuJoCo sensors
    - Compliance via gain scaling
    """
    
    def __init__(self, env):
        """
        Initialize controller.
        
        Args:
            env: FMBPegInsertionEnv instance (with MuJoCo model/data)
        """
        self.env = env
        self.model = env.model
        self.data = env.data
        
        # Control parameters
        self.step_size = 0.001  # 1mm Cartesian steps
        self.control_freq = 50  # Hz (matches GenCHiP paper)
        self.dt = self.model.opt.timestep
        
        # Compliance via actuator gains (already set in XML: kp=100)
        self.base_kp = 100.0  # Low gain for compliance
        self.high_kp = 500.0  # High gain for stiff mode
        
        # Get site ID for end-effector
        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, 'ee_site')
        
        print("✓ Compliant Controller initialized")
        print(f"  - Step size: {self.step_size*1000:.1f} mm")
        print(f"  - Control frequency: {self.control_freq} Hz")
        print(f"  - Base stiffness (kp): {self.base_kp}")
    
    def get_ee_pose(self) -> np.ndarray:
        """Get end-effector position from MuJoCo."""
        return self.data.site_xpos[self.ee_site_id].copy()
    
    def ik_step(self, target_pos: np.ndarray, current_qpos: np.ndarray) -> np.ndarray:
        """
        Compute one IK step towards target using MuJoCo's Jacobian.
        
        Args:
            target_pos: Target Cartesian position [x, y, z]
            current_qpos: Current joint positions
        
        Returns:
            Joint position delta
        """
        # Get current EE position
        current_pos = self.get_ee_pose()
        
        # Position error
        pos_error = target_pos - current_pos
        
        # Get Jacobian from MuJoCo
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.ee_site_id)
        
        # Use only position Jacobian for first 7 joints
        J = jacp[:, 0:7]
        
        # Damped least squares IK
        lambda_damping = 0.01
        J_pinv = J.T @ np.linalg.inv(J @ J.T + lambda_damping * np.eye(3))
        
        # Joint velocity to achieve position error
        dq = J_pinv @ pos_error
        
        # Scale down for stability
        max_dq = 0.1  # rad
        dq_mag = np.linalg.norm(dq)
        if dq_mag > max_dq:
            dq = dq * (max_dq / dq_mag)
        
        return dq
    
    def move_compliant(
        self,
        target_pos: np.ndarray,
        stiffness: float = 0.3,
        constraint: Optional[Callable[[np.ndarray, np.ndarray], bool]] = None,
        max_steps: int = 200,
        verbose: bool = False
    ) -> Tuple[bool, str, Dict]:
        """
        Execute compliant Cartesian move with conditional termination.
        
        This is the core GenCHiP API exposed to LLM-generated code.
        
        Args:
            target_pos: Target Cartesian position [x, y, z]
            stiffness: Stiffness factor (0=soft, 1=stiff)
            constraint: Callable(force, torque) -> bool for termination
            max_steps: Maximum control steps
            verbose: Print debug info
        
        Returns:
            (success, reason, info)
        """
        # Adjust actuator gains for compliance
        # Note: In real MuJoCo Playground, would modify actuator gains dynamically
        # For now, gains are pre-set in XML to low values (kp=100)
        
        # Get current state
        current_pos = self.get_ee_pose()
        current_qpos = self.data.qpos[0:7].copy()
        
        # Compute trajectory
        direction = target_pos - current_pos
        distance = np.linalg.norm(direction)
        
        if distance < 1e-6:
            return True, "already_at_target", {}
        
        direction = direction / distance
        
        # Incremental motion
        num_increments = int(distance / self.step_size)
        actual_steps = min(num_increments, max_steps)
        
        trajectory = []
        force_history = []
        
        for step in range(actual_steps):
            # Get current force from MuJoCo sensor
            force, torque = self.env.get_force_torque()
            
            # Check constraint
            if constraint is not None:
                if constraint(force, torque):
                    info = {
                        'steps': step,
                        'final_pos': self.get_ee_pose(),
                        'final_force': force,
                        'trajectory': np.array(trajectory),
                        'force_history': np.array(force_history)
                    }
                    if verbose:
                        print(f"  ✓ Constraint met at step {step}, force: {force}")
                    return True, "constraint_met", info
            
            # Compute intermediate target
            alpha = (step + 1) / actual_steps
            intermediate_target = current_pos + alpha * direction * distance
            
            # IK step
            dq = self.ik_step(intermediate_target, self.data.qpos[0:7])
            
            # Apply control command
            q_target = self.data.qpos[0:7] + dq
            self.data.ctrl[0:7] = q_target
            
            # Step physics (MuJoCo)
            steps_per_control = int((1.0 / self.control_freq) / self.dt)
            for _ in range(steps_per_control):
                mujoco.mj_step(self.model, self.data)
            
            # Record
            trajectory.append(self.get_ee_pose().copy())
            force_history.append(force.copy())
            
            # Update environment step counter
            self.env.step_count += 1
            
            # Check environment termination
            _, info = self.env._check_termination()
            if info.get('reason') in ['excessive_force', 'peg_dropped']:
                return False, info['reason'], {
                    'steps': step,
                    'trajectory': np.array(trajectory),
                    'force_history': np.array(force_history)
                }
        
        # Max steps reached
        force, torque = self.env.get_force_torque()
        info = {
            'steps': actual_steps,
            'final_pos': self.get_ee_pose(),
            'final_force': force,
            'trajectory': np.array(trajectory),
            'force_history': np.array(force_history)
        }
        
        if verbose:
            print(f"  → Max steps reached ({actual_steps})")
        
        return False, "max_steps", info
    
    def set_stiffness(self, stiffness: float):
        """
        Adjust controller stiffness.
        
        Note: In full MuJoCo Playground, would modify actuator kp dynamically.
        For this demo, kp is pre-set in XML.
        """
        # Placeholder - would modify model.actuator_gainprm in full implementation
        pass


# Helper for LLM-generated code
def parse_constraint(constraint_str: str) -> Callable:
    """
    Parse force constraint string into callable.
    
    Examples:
        'force.z > 2' -> lambda f, t: f[2] > 2
        'force.x < 3' -> lambda f, t: f[0] < 3
    """
    parts = constraint_str.strip().split()
    if len(parts) != 3:
        raise ValueError(f"Invalid constraint: {constraint_str}")
    
    var, op, threshold = parts
    threshold = float(threshold)
    
    if '.' in var:
        sensor, axis = var.split('.')
        axis_map = {'x': 0, 'y': 1, 'z': 2}
        axis_idx = axis_map[axis]
        
        if sensor == 'force':
            if op == '>':
                return lambda f, t: f[axis_idx] > threshold
            elif op == '<':
                return lambda f, t: f[axis_idx] < threshold
            elif op == '>=':
                return lambda f, t: f[axis_idx] >= threshold
            elif op == '<=':
                return lambda f, t: f[axis_idx] <= threshold
        elif sensor == 'torque':
            if op == '>':
                return lambda f, t: t[axis_idx] > threshold
            elif op == '<':
                return lambda f, t: t[axis_idx] < threshold
    
    raise ValueError(f"Cannot parse: {constraint_str}")


print("✓ Compliant Controller loaded (MuJoCo IK + sensor-based termination)")
