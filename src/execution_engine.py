"""
Execution Engine for GenCHiP
Safely executes LLM-generated code in a sandboxed environment.
"""
import numpy as np
from typing import Dict, Tuple, Optional, Callable
import sys
import os

# Import controller
sys.path.append(os.path.dirname(__file__))
from controller import CompliantController, parse_constraint


class ExecutionEngine:
    """
    Executes LLM-generated policy code in a safe sandbox.
    
    Provides the move() API to generated code and tracks execution.
    """
    
    def __init__(self, controller: CompliantController, verbose: bool = True):
        """
        Initialize execution engine.
        
        Args:
            controller: CompliantController instance
            verbose: Print execution details
        """
        self.controller = controller
        self.verbose = verbose
        
        # Execution tracking
        self.execution_log = []
        self.total_steps = 0
        self.success = False
        self.termination_reason = ""
        
    def reset_tracking(self):
        """Reset execution tracking."""
        self.execution_log = []
        self.total_steps = 0
        self.success = False
        self.termination_reason = ""
    
    def move(
        self,
        translation: list,
        constraint: str,
        stiffness: float
    ) -> bool:
        """
        move() API exposed to LLM-generated code.
        
        This is the function that generated code calls.
        
        Args:
            translation: [dx, dy, dz] relative motion in meters
            constraint: Force/torque constraint string (e.g., "force.z > 2.0")
            stiffness: Compliance (0.0=soft, 1.0=stiff)
        
        Returns:
            success: True if constraint met, False if max steps reached
        """
        # Convert translation to numpy array
        translation_np = np.array(translation, dtype=np.float32)
        
        # Get current end-effector position
        current_pos = self.controller.get_ee_pose()
        
        # Compute target position
        target_pos = current_pos + translation_np
        
        # Parse constraint string into callable
        constraint_fn = parse_constraint(constraint)
        
        if self.verbose:
            print(f"\n  [move] translation={translation}, constraint='{constraint}', stiffness={stiffness}")
        
        # Execute compliant move
        success, reason, info = self.controller.move_compliant(
            target_pos=target_pos,
            stiffness=stiffness,
            constraint=constraint_fn,
            max_steps=200,
            verbose=self.verbose
        )
        
        # Log execution
        self.execution_log.append({
            'translation': translation,
            'constraint': constraint,
            'stiffness': stiffness,
            'success': success,
            'reason': reason,
            'steps': info.get('steps', 0),
            'final_force': info.get('final_force', np.zeros(3))
        })
        
        self.total_steps += info.get('steps', 0)
        
        if self.verbose:
            print(f"    → Result: {reason} (steps: {info.get('steps', 0)})")
        
        return success
    
    def execute_code(
        self,
        code: str,
        timeout_steps: int = 2000
    ) -> Tuple[bool, str, Dict]:
        """
        Execute LLM-generated code in sandboxed environment.
        
        Args:
            code: Python code string (only move() calls)
            timeout_steps: Maximum total simulation steps
        
        Returns:
            (success, reason, execution_info)
        """
        self.reset_tracking()
        
        if self.verbose:
            print("\n" + "="*70)
            print("Executing LLM-generated policy:")
            print("-"*70)
            print(code)
            print("="*70)
        
        # Create sandboxed namespace with only move() function
        sandbox = {
            'move': self.move,
            '__builtins__': {},  # No built-in functions
        }
        
        try:
            # Execute code
            exec(code, sandbox)
            
            # Check if we exceeded timeout
            if self.total_steps >= timeout_steps:
                self.success = False
                self.termination_reason = "timeout"
            else:
                # Check environment termination
                _, env_info = self.controller.env._check_termination()
                self.success = env_info.get('success', False)
                self.termination_reason = env_info.get('reason', 'completed')
            
            execution_info = {
                'total_steps': self.total_steps,
                'num_moves': len(self.execution_log),
                'execution_log': self.execution_log,
                'success': self.success,
                'reason': self.termination_reason
            }
            
            if self.verbose:
                print("\n" + "="*70)
                print("Execution Summary:")
                print(f"  Total steps: {self.total_steps}")
                print(f"  Number of move() calls: {len(self.execution_log)}")
                print(f"  Success: {self.success}")
                print(f"  Reason: {self.termination_reason}")
                print("="*70)
            
            return self.success, self.termination_reason, execution_info
            
        except Exception as e:
            if self.verbose:
                print(f"\n✗ Execution error: {e}")
            
            return False, f"execution_error: {e}", {
                'total_steps': self.total_steps,
                'num_moves': len(self.execution_log),
                'execution_log': self.execution_log,
                'error': str(e)
            }
    
    def get_trajectory(self) -> np.ndarray:
        """Get trajectory from execution log."""
        if not self.execution_log:
            return np.array([])
        
        trajectory = []
        for log_entry in self.execution_log:
            # Each move has a trajectory in controller
            # For now, just return start/end positions
            pass
        
        return np.array(trajectory)


print("✓ Execution Engine loaded (safe code sandbox)")
