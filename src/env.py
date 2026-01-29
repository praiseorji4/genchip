"""
GenCHiP MuJoCo Playground Environment
Real MuJoCo physics - NO custom physics code.
"""
import numpy as np
import mujoco
from typing import Dict, Tuple, Optional


class FMBPegInsertionEnv:
    """
    Real MuJoCo Playground environment for FMB peg insertion.
    
    Uses:
    - mujoco.MjModel for scene definition
    - mujoco.MjData for state
    - mujoco.mj_step for physics
    - data.sensordata for forces
    """
    
    def __init__(self, xml_path: str, render_mode: Optional[str] = None):
        """
        Initialize MuJoCo environment.
        
        Args:
            xml_path: Path to MJCF scene file
            render_mode: 'human' for viewer, None for headless
        """
        # Load MuJoCo model
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        
        # Rendering
        self.render_mode = render_mode
        self.viewer = None
        
        # Get sensor IDs
        self.force_sensor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, 'ee_force')
        self.torque_sensor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, 'ee_torque')
        self.ee_pos_sensor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, 'ee_pos')
        self.peg_pos_sensor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, 'peg_pos')
        
        # Get body IDs
        self.peg_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'peg_circle')
        self.board_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'fmb_board')
        
        # Get joint IDs
        self.joint_names = [f'panda_joint{i}' for i in range(1, 8)]
        self.joint_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name) 
                         for name in self.joint_names]
        
        # Get actuator IDs
        self.actuator_ids = list(range(7))  # 7 actuators
        
        # Home configuration (from Panda specs)
        self.home_qpos = np.array([0, -0.785, 0, -2.356, 0, 1.571, 0.785])
        
        # Success criteria
        self.insertion_depth_threshold = 0.018  # 18mm
        self.lateral_tolerance = 0.002  # 2mm
        self.max_force = 10.0  # 10N
        
        # Episode tracking
        self.step_count = 0
        self.max_steps = 1000
        
        print(f"✓ MuJoCo Environment loaded")
        print(f"  - Model timestep: {self.model.opt.timestep}s")
        print(f"  - DOF: {self.model.nv}")
        print(f"  - Actuators: {self.model.nu}")
        print(f"  - Sensors: {self.model.nsensor}")
    
    def reset(self) -> Dict[str, np.ndarray]:
        """
        Reset environment to initial state.
        
        Returns:
            observation: Dict with robot state, peg pose, forces
        """
        # Reset MuJoCo data
        mujoco.mj_resetData(self.model, self.data)
        
        # Set robot to home position
        self.data.qpos[0:7] = self.home_qpos
        
        # Set peg position (slightly randomized, above circle hole)
        peg_qpos_adr = self.model.jnt_qposadr[mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, 'peg_free')]
        peg_qvel_adr = self.model.jnt_dofadr[mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, 'peg_free')]
        
        # Board is at x=0.5, circle hole at x_offset=-0.08
        # So hole is at x=0.42, y=0.0
        hole_pos = np.array([0.42, 0.0, 0.02])  # Circle hole position
        
        # Place peg 3cm above hole with small lateral offset
        noise = np.random.uniform(-0.002, 0.002, size=2)  # ±2mm lateral
        base_pos = hole_pos + np.array([noise[0], noise[1], 0.03])  # 3cm above
        
        # Set peg position and orientation
        self.data.qpos[peg_qpos_adr:peg_qpos_adr+3] = base_pos
        self.data.qpos[peg_qpos_adr+3:peg_qpos_adr+7] = np.array([1, 0, 0, 0])  # Identity quaternion
        
        # Zero peg velocities (critical!)
        self.data.qvel[peg_qvel_adr:peg_qvel_adr+6] = 0.0
        
        # Forward kinematics to update derived quantities
        mujoco.mj_forward(self.model, self.data)
        
        # Debug: Verify peg position
        actual_peg_pos = self.data.xpos[self.peg_body_id]
        # print(f"  DEBUG: Set peg qpos to {base_pos}, actual xpos: {actual_peg_pos}")
        
        # Reset tracking
        self.step_count = 0
        
        return self._get_observation()
    
    def step(self, action: Optional[np.ndarray] = None) -> Tuple[Dict, float, bool, Dict]:
        """
        Step the environment.
        
        Args:
            action: Joint position commands (7D). If None, holds current position.
        
        Returns:
            observation, reward, done, info
        """
        # Apply action if provided
        if action is not None:
            self.data.ctrl[:] = action
        
        # Step MuJoCo physics
        mujoco.mj_step(self.model, self.data)
        
        # Get observation
        obs = self._get_observation()
        
        # Check termination
        done, info = self._check_termination()
        
        # Compute reward
        reward = self._compute_reward(info)
        
        self.step_count += 1
        
        return obs, reward, done, info
    
    def _get_observation(self) -> Dict[str, np.ndarray]:
        """
        Get current observation from MuJoCo state.
        
        Uses only MuJoCo data - NO manual computation.
        """
        # Joint states
        qpos = self.data.qpos[0:7].copy()
        qvel = self.data.qvel[0:7].copy()
        
        # End-effector position from sensor
        ee_pos = self.data.sensordata[self.ee_pos_sensor_id:self.ee_pos_sensor_id+3].copy()
        
        # Peg position from sensor
        peg_pos = self.data.sensordata[self.peg_pos_sensor_id:self.peg_pos_sensor_id+3].copy()
        
        # Forces and torques from sensor
        force = self.data.sensordata[self.force_sensor_id:self.force_sensor_id+3].copy()
        torque = self.data.sensordata[self.torque_sensor_id:self.torque_sensor_id+3].copy()
        
        # Hole position (known from scene)
        board_pos = self.data.xpos[self.board_body_id].copy()
        hole_pos = board_pos + np.array([-0.08, 0, 0])  # Circle hole offset
        
        return {
            'qpos': qpos,
            'qvel': qvel,
            'ee_pos': ee_pos,
            'peg_pos': peg_pos,
            'hole_pos': hole_pos,
            'peg_to_hole': hole_pos - peg_pos,
            'force': force,
            'torque': torque,
        }
    
    def _check_termination(self) -> Tuple[bool, Dict]:
        """
        Check if episode should terminate.
        
        Uses MuJoCo sensor data for all checks.
        """
        obs = self._get_observation()
        info = {'success': False, 'reason': ''}
        
        # Get insertion metrics
        peg_to_hole = obs['peg_to_hole']
        lateral_error = np.linalg.norm(peg_to_hole[:2])
        insertion_depth = -peg_to_hole[2]  # Positive when inserted below hole
        
        # Check success
        if insertion_depth >= self.insertion_depth_threshold and lateral_error < self.lateral_tolerance:
            info['success'] = True
            info['reason'] = 'insertion_complete'
            return True, info
        
        # Check max steps
        if self.step_count >= self.max_steps:
            info['reason'] = 'max_steps'
            return True, info
        
        # Check excessive force
        force_mag = np.linalg.norm(obs['force'])
        if force_mag > self.max_force:
            info['reason'] = 'excessive_force'
            return True, info
        
        # Check if peg fell
        if obs['peg_pos'][2] < -0.1:
            info['reason'] = 'peg_dropped'
            return True, info
        
        return False, info
    
    def _compute_reward(self, info: Dict) -> float:
        """Compute shaped reward."""
        obs = self._get_observation()
        
        reward = 0.0
        
        # Success bonus
        if info['success']:
            reward += 100.0
        
        # Distance to hole
        peg_to_hole = obs['peg_to_hole']
        lateral_dist = np.linalg.norm(peg_to_hole[:2])
        reward -= lateral_dist * 10.0
        
        # Insertion depth
        insertion_depth = max(0, -peg_to_hole[2])
        reward += insertion_depth * 50.0
        
        # Penalize excessive force
        force_mag = np.linalg.norm(obs['force'])
        if force_mag > 5.0:
            reward -= (force_mag - 5.0) * 2.0
        
        return reward
    
    def get_force_torque(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get force-torque sensor readings.
        
        CRITICAL: Uses MuJoCo sensordata - NOT manual computation.
        """
        force = self.data.sensordata[self.force_sensor_id:self.force_sensor_id+3].copy()
        torque = self.data.sensordata[self.torque_sensor_id:self.torque_sensor_id+3].copy()
        return force, torque
    
    def render(self):
        """Render using MuJoCo viewer."""
        if self.render_mode == 'human':
            if self.viewer is None:
                self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self.viewer.sync()
    
    def close(self):
        """Close viewer."""
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None


print("✓ MuJoCo Playground Environment loaded (REAL MuJoCo physics)")