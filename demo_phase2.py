"""
GenCHiP Phase 2 Demo
Complete demonstration of LLM-based policy generation and execution.
"""
import sys
import os
import argparse
import mujoco
import mujoco.viewer

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from genchip_system import GenCHiPSystem


def demo_manual_policies():
    """
    Demo 1: Test execution engine with manual policies.
    This validates the system without requiring LLM API access.
    """
    print("\n" + "="*70)
    print("DEMO 1: Manual Policy Execution (No LLM)")
    print("="*70)
    
    xml_path = os.path.join(os.path.dirname(__file__), 'assets/fmb_scene.xml')
    system = GenCHiPSystem(xml_path, llm_provider="gemini", verbose=True)
    
    # Launch viewer to see the robot
    print("\nLaunching MuJoCo viewer...")
    print("(Viewer will show robot and peg during execution)")
    
    viewer = mujoco.viewer.launch_passive(system.env.model, system.env.data)
    viewer.cam.distance = 1.2
    viewer.cam.azimuth = 135
    viewer.cam.elevation = -15
    
    # Manual policies from GenCHiP paper examples
    policies = {
        'circular': '''move([0.0, 0.0, -0.01], "force.z > 2.0", 0.3)
move([0.0, 0.0, -0.015], "force.z > 5.0", 0.2)''',
        
        'star': '''move([0.005, 0.0, 0.0], "force.x > 3.0", 0.2)
move([-0.005, 0.0, 0.0], "force.x < -3.0", 0.2)
move([0.0, 0.0, -0.01], "force.z > 2.0", 0.3)''',
        
        'halfpipe': '''move([0.005, 0.0, 0.0], "force.x > 4.0", 0.2)
move([-0.010, 0.0, 0.0], "force.x < -4.0", 0.2)
move([0.005, 0.0, 0.0], "force.x > 2.0", 0.25)
move([0.0, 0.0, -0.010], "force.z > 2.5", 0.25)'''
    }
    
    results = {}
    
    for peg_type, code in policies.items():
        print(f"\n{'='*70}")
        print(f"Testing {peg_type} peg with manual policy")
        print('='*70)
        
        result = system.run_trial(
            peg_type=peg_type,
            generate_code=False,
            manual_code=code
        )
        
        # Sync viewer to show current state
        for _ in range(50):
            viewer.sync()
        
        results[peg_type] = result
        
        print(f"\nResult for {peg_type}:")
        print(f"  Success: {result['execution']['success']}")
        print(f"  Reason: {result['execution']['reason']}")
        print(f"  Insertion depth: {result['execution'].get('insertion_depth', 0)*1000:.2f} mm")
        print(f"  Lateral error: {result['execution'].get('lateral_error', 0)*1000:.2f} mm")
    
    # Hold final state
    print("\nHolding final state in viewer (3 seconds)...")
    for _ in range(300):
        viewer.sync()
    
    viewer.close()
    
    # Summary
    print("\n" + "="*70)
    print("DEMO 1 SUMMARY")
    print("="*70)
    success_count = sum(1 for r in results.values() if r['execution']['success'])
    print(f"Manual policies executed: {len(results)}")
    print(f"Successful: {success_count}/{len(results)}")
    
    return results


def demo_llm_generation(provider: str = "gemini"):
    """
    Demo 2: LLM policy generation.
    Requires API key in environment.
    """
    print("\n" + "="*70)
    print(f"DEMO 2: LLM Policy Generation ({provider.upper()})")
    print("="*70)
    
    xml_path = os.path.join(os.path.dirname(__file__), 'assets/fmb_scene.xml')
    
    try:
        system = GenCHiPSystem(xml_path, llm_provider=provider, verbose=True)
    except Exception as e:
        print(f"\n✗ Cannot initialize LLM: {e}")
        print("\nTo run this demo, set API key in environment:")
        print(f"  export {provider.upper()}_API_KEY='your-key-here'")
        return None
    
    # Test circular peg (easiest)
    peg_type = 'circular'
    
    print(f"\nGenerating policy for {peg_type} peg...")
    
    result = system.run_trial(
        peg_type=peg_type,
        mode='few-shot',
        num_examples=2,
        generate_code=True
    )
    
    print("\n" + "="*70)
    print("GENERATED CODE:")
    print("-"*70)
    print(result['generation']['code'])
    print("="*70)
    
    print("\nExecution result:")
    print(f"  Generation success: {result['generation']['success']}")
    print(f"  Execution success: {result['execution']['success']}")
    print(f"  Reason: {result['execution'].get('reason', 'N/A')}")
    
    if result['execution']['success']:
        print(f"  Insertion depth: {result['execution'].get('insertion_depth', 0)*1000:.2f} mm")
        print(f"  Lateral error: {result['execution'].get('lateral_error', 0)*1000:.2f} mm")
    
    return result


def demo_comparison():
    """
    Demo 3: Compare zero-shot vs few-shot.
    """
    print("\n" + "="*70)
    print("DEMO 3: Zero-Shot vs Few-Shot Comparison")
    print("="*70)
    
    xml_path = os.path.join(os.path.dirname(__file__), 'assets/fmb_scene.xml')
    
    try:
        system = GenCHiPSystem(xml_path, llm_provider="gemini", verbose=False)
    except Exception as e:
        print(f"\n✗ Cannot initialize LLM: {e}")
        return None
    
    peg_type = 'circular'
    
    results = {}
    
    for mode in ['zero-shot', 'few-shot']:
        print(f"\n{'='*70}")
        print(f"Testing {mode} mode")
        print('='*70)
        
        result = system.run_trial(
            peg_type=peg_type,
            mode=mode,
            num_examples=2 if mode == 'few-shot' else 0,
            generate_code=True
        )
        
        results[mode] = result
        
        print(f"\n{mode} result:")
        print(f"  Generation success: {result['generation']['success']}")
        print(f"  Execution success: {result['execution']['success']}")
        
        if result['generation']['success']:
            print(f"\n  Generated code:")
            print("  " + "\n  ".join(result['generation']['code'].split('\n')))
    
    # Compare
    print("\n" + "="*70)
    print("COMPARISON SUMMARY")
    print("="*70)
    
    for mode in ['zero-shot', 'few-shot']:
        r = results[mode]
        print(f"\n{mode}:")
        print(f"  Code valid: {r['generation']['success']}")
        print(f"  Execution success: {r['execution']['success']}")
        if r['execution']['success']:
            print(f"  Insertion depth: {r['execution']['insertion_depth']*1000:.2f} mm")
    
    return results


def demo_evaluation(provider: str = "gemini", num_trials: int = 3):
    """
    Demo 4: Full evaluation on multiple peg types.
    """
    print("\n" + "="*70)
    print(f"DEMO 4: Full Evaluation ({num_trials} trials per peg)")
    print("="*70)
    
    xml_path = os.path.join(os.path.dirname(__file__), 'assets/fmb_scene.xml')
    
    try:
        system = GenCHiPSystem(xml_path, llm_provider=provider, verbose=False)
    except Exception as e:
        print(f"\n✗ Cannot initialize LLM: {e}")
        return None
    
    results = system.run_evaluation(
        peg_types=['circular', 'star', 'halfpipe'],
        num_trials=num_trials,
        mode='few-shot'
    )
    
    # Print summary table
    print("\n" + "="*70)
    print("EVALUATION RESULTS")
    print("="*70)
    print(f"\n{'Peg Type':<15} {'Success Rate':<15} {'Avg Depth (mm)':<20}")
    print("-"*70)
    
    for peg_type, peg_results in results['peg_types'].items():
        success_rate = peg_results['success_rate'] * 100
        
        # Compute average insertion depth
        depths = [
            t['execution'].get('insertion_depth', 0) * 1000
            for t in peg_results['trials']
            if t['execution']['success']
        ]
        avg_depth = sum(depths) / len(depths) if depths else 0
        
        print(f"{peg_type:<15} {success_rate:>6.1f}%{' '*8} {avg_depth:>8.2f}")
    
    return results


def main():
    """Main demo entry point."""
    parser = argparse.ArgumentParser(description="GenCHiP Phase 2 Demo")
    parser.add_argument(
        '--demo',
        type=int,
        default=1,
        choices=[1, 2, 3, 4],
        help="Demo number (1=manual, 2=llm, 3=comparison, 4=evaluation)"
    )
    parser.add_argument(
        '--provider',
        type=str,
        default='gemini',
        choices=['gemini', 'openai', 'anthropic'],
        help="LLM provider"
    )
    parser.add_argument(
        '--trials',
        type=int,
        default=3,
        help="Number of trials for evaluation demo"
    )
    
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("GenCHiP Phase 2: LLM Integration Demo")
    print("="*70)
    
    if args.demo == 1:
        demo_manual_policies()
    elif args.demo == 2:
        demo_llm_generation(provider=args.provider)
    elif args.demo == 3:
        demo_comparison()
    elif args.demo == 4:
        demo_evaluation(provider=args.provider, num_trials=args.trials)
    
    print("\n" + "="*70)
    print("Demo complete!")
    print("="*70)


if __name__ == "__main__":
    main()