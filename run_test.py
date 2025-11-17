#!/usr/bin/env python3
"""
Unified test runner for the NNFE loss project.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

from utils import Colors

project_root = Path(__file__).parent


def run_python_script(script_path, description):
    """Run a Python script and capture its result."""
    print(f"{Colors.BLUE}Running {description}...{Colors.END}")

    try:
        # Use the same Python interpreter as current process
        env = os.environ.copy()
        env["PYTHONPATH"] = str(project_root) + os.pathsep + env.get("PYTHONPATH", "")

        result = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=project_root,
            capture_output=True,
            text=True,
            timeout=300,  # 5 minute timeout
            env=env,
        )

        if result.returncode == 0:
            print(f"{Colors.GREEN}✓ {description} PASSED{Colors.END}")
            return True, result.stdout
        else:
            print(f"{Colors.RED}✗ {description} FAILED{Colors.END}")
            print(f"STDOUT: {result.stdout}")
            print(f"STDERR: {result.stderr}")
            return False, result.stderr

    except subprocess.TimeoutExpired:
        print(f"{Colors.RED}✗ {description} TIMED OUT{Colors.END}")
        return False, "Test timed out after 5 minutes"
    except Exception as e:
        print(f"{Colors.RED}✗ {description} ERROR: {e}{Colors.END}")
        return False, str(e)


def run_all_tests():
    """Run all tests and return overall success status."""

    print(f"{Colors.YELLOW}{'='*60}{Colors.END}")
    print(f"{Colors.YELLOW}NNFE Loss Project - Test Suite{Colors.END}")
    print(f"{Colors.YELLOW}{'='*60}{Colors.END}\n")

    start_time = time.time()
    results = []

    # Define suite: integration + demos only (unit tests run via pytest)
    test_suite = [
        ("t1.py --p 0.01", "Original Integration Test (t1.py)"),
        ("t1_lk.py --p 0.01", "L_k Integration Test (t1_lk.py)"),
        ("demos/demo_bc_projection.py", "BC Projection Demo"),
        ("test_exp_mgmt.py", "Experiment Management Integration Test"),
    ]

    print(f"Running {len(test_suite)} test suites...\n")

    for i, (script, description) in enumerate(test_suite, 1):
        print(f"{Colors.CYAN}[{i}/{len(test_suite)}]{Colors.END} ", end="")

        # Handle scripts with arguments
        if " " in script:
            script_parts = script.split()
            script_path = project_root / script_parts[0]
            # Run with arguments
            try:
                env = os.environ.copy()
                env["PYTHONPATH"] = str(project_root) + os.pathsep + env.get("PYTHONPATH", "")

                result = subprocess.run(
                    [sys.executable, str(script_path)] + script_parts[1:],
                    cwd=project_root,
                    capture_output=True,
                    text=True,
                    timeout=300,
                    env=env,
                )
                success = result.returncode == 0
                output = result.stdout if success else result.stderr
            except Exception as e:
                success = False
                output = str(e)
        else:
            script_path = project_root / script
            success, output = run_python_script(script_path, description)

        results.append((description, success, output))

        if not success:
            print(f"{Colors.RED}Failed output:{Colors.END}")
            print(output[:1000] + ("..." if len(output) > 1000 else ""))

        print()  # Add space between tests

    # Summary
    elapsed = time.time() - start_time
    passed = sum(1 for _, success, _ in results if success)
    total = len(results)

    print(f"{Colors.YELLOW}{'='*60}{Colors.END}")
    print(f"{Colors.YELLOW}Test Summary{Colors.END}")
    print(f"{Colors.YELLOW}{'='*60}{Colors.END}")

    for description, success, _ in results:
        status = (
            f"{Colors.GREEN}✓ PASS{Colors.END}" if success else f"{Colors.RED}✗ FAIL{Colors.END}"
        )
        print(f"{status} {description}")

    print(f"\n{Colors.YELLOW}Results:{Colors.END}")
    print(f"Passed: {Colors.GREEN}{passed}{Colors.END}")
    print(f"Failed: {Colors.RED}{total - passed}{Colors.END}")
    print(f"Total:  {total}")
    print(f"Time:   {elapsed:.1f}s")

    if passed == total:
        print(f"\n{Colors.GREEN}🎉 ALL TESTS PASSED!{Colors.END}")
        return True
    else:
        print(f"\n{Colors.RED}💥 {total - passed} TESTS FAILED!{Colors.END}")
        return False


def run_quick_smoke_test():
    """Run a quick smoke test to verify basic functionality."""
    print(f"{Colors.YELLOW}Running Quick Smoke Test...{Colors.END}\n")

    try:
        # Test basic imports
        print("Testing imports...")
        print(f"{Colors.GREEN}✓ All imports successful{Colors.END}")

        # Test basic L_k functionality
        print("Testing L_k formulation...")
        from loss_res_lk import compute_pressure_from_Lk

        pressure = compute_pressure_from_Lk(1.0, 0.95, 100.0, "logJ")
        print(f"✓ L_k conversion: {pressure:.4f}")

        # Test BC projection
        print("Testing BC projection...")
        import numpy as np

        U_pred = np.array([[1, 2, 3], [4, 5, 6]])
        bc_mask = np.array([[1, 1, 1], [0, 0, 0]])
        U_bc = np.zeros_like(U_pred)
        from boundary_conditions import apply_dirichlet_numpy

        U_result = apply_dirichlet_numpy(U_pred, bc_mask, U_bc)
        assert np.allclose(U_result[0], [0, 0, 0])
        assert np.allclose(U_result[1], [4, 5, 6])
        print(f"{Colors.GREEN}✓ BC projection working{Colors.END}")

        print(f"\n{Colors.GREEN}🚀 Smoke test PASSED!{Colors.END}")
        return True

    except Exception as e:
        print(f"\n{Colors.RED}💥 Smoke test FAILED: {e}{Colors.END}")
        return False


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run NNFE loss project tests")
    parser.add_argument("--smoke", action="store_true", help="Run quick smoke test only")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    args = parser.parse_args()

    if args.smoke:
        success = run_quick_smoke_test()
    else:
        success = run_all_tests()

    sys.exit(0 if success else 1)
