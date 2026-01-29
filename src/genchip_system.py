"""
GenCHiP Phase 2: Complete LLM Integration
End-to-end system for generating and executing robot policies.
"""
import numpy as np
import sys
import os
from typing import Dict, Tuple, Optional, List

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from env import FMBPegInsertionEnv
from controller import CompliantController
from llm_provider import create_llm_provider, LLMProvider
from prompt_builder import GenCHiPPromptBuilder
from code_validator import CodeValidator
from execution_engine import ExecutionEngine


class GenCHiPSystem:
    """
    Complete GenCHiP system integrating:
    - MuJoCo environment
    - LLM code generation
    - Code validation
    - Safe execution
    """
    
    def __init__(
        self,
        xml_path: str,
        llm_provider: str = "gemini",
        llm_model: Optional[str] = None,
        api_key: Optional[str] = None,
        verbose: bool = True
    ):
        """
        Initialize GenCHiP system.
        
        Args:
            xml_path: Path to MJCF scene file
            llm_provider: 'gemini', 'openai', or 'anthropic'
            llm_model: Optional model override
            api_key: Optional API key override
            verbose: Print detailed output
        """
        self.verbose = verbose
        
        # Initialize environment
        if verbose:
            print("\n" + "="*70)
            print("GenCHiP System Initialization")
            print("="*70)
        
        self.env = FMBPegInsertionEnv(xml_path, render_mode=None)
        
        # Initialize controller
        self.controller = CompliantController(self.env)
        
        # Initialize LLM provider
        try:
            self.llm = create_llm_provider(
                provider=llm_provider,
                model=llm_model,
                api_key=api_key
            )
            cost_info = self.llm.get_cost_info()
            if verbose:
                print(f"  LLM cost: ${cost_info['input_cost_per_1k']:.4f}/1K input, "
                      f"${cost_info['output_cost_per_1k']:.4f}/1K output")
        except Exception as e:
            if verbose:
                print(f"✗ Failed to initialize LLM provider: {e}")
                print("  Continuing without LLM (manual policies only)")
            self.llm = None
        
        # Initialize prompt builder
        self.prompt_builder = GenCHiPPromptBuilder()
        
        # Initialize code validator
        self.validator = CodeValidator()
        
        # Initialize execution engine
        self.execution_engine = ExecutionEngine(self.controller, verbose=verbose)
        
        if verbose:
            print("✓ GenCHiP system ready")
            print("="*70)
    
    def generate_policy(
        self,
        peg_type: str,
        mode: str = "few-shot",
        num_examples: int = 2,
        temperature: float = 0.0,
        max_attempts: int = 3
    ) -> Tuple[bool, str, Dict]:
        """
        Generate policy code using LLM.
        
        Args:
            peg_type: 'circular', 'star', or 'halfpipe'
            mode: 'zero-shot' or 'few-shot'
            num_examples: Number of examples (for few-shot)
            temperature: LLM temperature
            max_attempts: Maximum generation attempts
        
        Returns:
            (success, code, metadata)
        """
        if self.llm is None:
            return False, "", {"error": "LLM not initialized"}
        
        if self.verbose:
            print(f"\n{'='*70}")
            print(f"Generating policy: {peg_type} peg ({mode} mode)")
            print('='*70)
        
        # Build prompt
        if mode == "zero-shot":
            prompt = self.prompt_builder.build_zero_shot_prompt(peg_type)
        else:
            prompt = self.prompt_builder.build_few_shot_prompt(
                peg_type=peg_type,
                num_examples=num_examples
            )
        
        if self.verbose:
            print(f"\nPrompt length: {len(prompt)} characters")
        
        # Try multiple attempts
        for attempt in range(max_attempts):
            if self.verbose:
                print(f"\nAttempt {attempt + 1}/{max_attempts}...")
            
            try:
                # Generate code
                response = self.llm.generate_code(prompt, temperature=temperature)
                
                if self.verbose:
                    print(f"  LLM response length: {len(response)} characters")
                
                # Validate code
                valid, errors, cleaned_code = self.validator.validate(response)
                
                if valid:
                    num_moves = self.validator.count_move_calls(cleaned_code)
                    if self.verbose:
                        print(f"  ✓ Valid code generated ({num_moves} move calls)")
                    
                    return True, cleaned_code, {
                        'attempt': attempt + 1,
                        'num_moves': num_moves,
                        'prompt_length': len(prompt),
                        'response_length': len(response)
                    }
                else:
                    if self.verbose:
                        print(f"  ✗ Validation failed: {errors}")
                    
                    # On last attempt, return anyway with error
                    if attempt == max_attempts - 1:
                        return False, cleaned_code, {
                            'attempt': attempt + 1,
                            'errors': errors,
                            'prompt_length': len(prompt),
                            'response_length': len(response)
                        }
            
            except Exception as e:
                if self.verbose:
                    print(f"  ✗ Generation error: {e}")
                
                if attempt == max_attempts - 1:
                    return False, "", {
                        'attempt': attempt + 1,
                        'error': str(e)
                    }
        
        return False, "", {"error": "Max attempts reached"}
    
    def execute_policy(
        self,
        code: str,
        peg_type: str = "circular"
    ) -> Tuple[bool, Dict]:
        """
        Execute policy code.
        
        Args:
            code: Python policy code
            peg_type: Type of peg (for environment setup)
        
        Returns:
            (success, execution_info)
        """
        # Reset environment
        obs = self.env.reset()
        
        if self.verbose:
            print(f"\nInitial state:")
            print(f"  Peg position: {obs['peg_pos']}")
            print(f"  Hole position: {obs['hole_pos']}")
            print(f"  Distance: {np.linalg.norm(obs['peg_to_hole']):.4f} m")
        
        # Execute code
        success, reason, exec_info = self.execution_engine.execute_code(code)
        
        # Get final state
        final_obs = self.env._get_observation()
        
        # Compute metrics
        insertion_depth = final_obs['hole_pos'][2] - final_obs['peg_pos'][2]
        lateral_error = np.linalg.norm(final_obs['peg_to_hole'][:2])
        
        exec_info.update({
            'initial_distance': np.linalg.norm(obs['peg_to_hole']),
            'final_distance': np.linalg.norm(final_obs['peg_to_hole']),
            'insertion_depth': insertion_depth,
            'lateral_error': lateral_error,
            'final_force': final_obs['force'],
        })
        
        if self.verbose:
            print(f"\nFinal state:")
            print(f"  Insertion depth: {insertion_depth*1000:.2f} mm")
            print(f"  Lateral error: {lateral_error*1000:.2f} mm")
            print(f"  Final force: {final_obs['force']}")
        
        return success, exec_info
    
    def run_trial(
        self,
        peg_type: str,
        mode: str = "few-shot",
        num_examples: int = 2,
        generate_code: bool = True,
        manual_code: Optional[str] = None
    ) -> Dict:
        """
        Run complete trial: generate policy and execute.
        
        Args:
            peg_type: 'circular', 'star', or 'halfpipe'
            mode: 'zero-shot' or 'few-shot'
            num_examples: Number of examples for few-shot
            generate_code: If False, use manual_code
            manual_code: Manual policy code (if generate_code=False)
        
        Returns:
            Trial results dict
        """
        results = {
            'peg_type': peg_type,
            'mode': mode,
            'num_examples': num_examples,
        }
        
        # Step 1: Generate or use manual code
        if generate_code:
            gen_success, code, gen_info = self.generate_policy(
                peg_type=peg_type,
                mode=mode,
                num_examples=num_examples
            )
            
            results['generation'] = {
                'success': gen_success,
                'code': code,
                **gen_info
            }
            
            if not gen_success:
                results['execution'] = {'success': False, 'reason': 'generation_failed'}
                return results
        else:
            code = manual_code
            results['generation'] = {
                'success': True,
                'code': code,
                'manual': True
            }
        
        # Step 2: Execute policy
        exec_success, exec_info = self.execute_policy(code, peg_type)
        
        results['execution'] = {
            'success': exec_success,
            **exec_info
        }
        
        return results
    
    def run_evaluation(
        self,
        peg_types: List[str],
        num_trials: int = 10,
        mode: str = "few-shot"
    ) -> Dict:
        """
        Run evaluation across multiple peg types and trials.
        
        Args:
            peg_types: List of peg types to evaluate
            num_trials: Number of trials per peg type
            mode: 'zero-shot' or 'few-shot'
        
        Returns:
            Evaluation results
        """
        if self.verbose:
            print("\n" + "="*70)
            print(f"GenCHiP Evaluation: {mode} mode")
            print(f"Peg types: {peg_types}")
            print(f"Trials per type: {num_trials}")
            print("="*70)
        
        results = {
            'mode': mode,
            'num_trials': num_trials,
            'peg_types': {},
        }
        
        for peg_type in peg_types:
            if self.verbose:
                print(f"\n{'='*70}")
                print(f"Evaluating: {peg_type} peg")
                print('='*70)
            
            peg_results = {
                'trials': [],
                'success_count': 0,
                'success_rate': 0.0,
            }
            
            for trial in range(num_trials):
                if self.verbose:
                    print(f"\nTrial {trial + 1}/{num_trials}")
                
                trial_result = self.run_trial(
                    peg_type=peg_type,
                    mode=mode
                )
                
                peg_results['trials'].append(trial_result)
                
                if trial_result['execution']['success']:
                    peg_results['success_count'] += 1
            
            peg_results['success_rate'] = peg_results['success_count'] / num_trials
            
            if self.verbose:
                print(f"\n{peg_type} results:")
                print(f"  Success: {peg_results['success_count']}/{num_trials} "
                      f"({peg_results['success_rate']*100:.1f}%)")
            
            results['peg_types'][peg_type] = peg_results
        
        return results


print("✓ GenCHiP Phase 2 Integration loaded")
