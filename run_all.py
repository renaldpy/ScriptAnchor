# run_all.py
"""
Master script to run all build scripts in sequence.
Includes error handling, logging, and timing.
"""

import subprocess
import sys
import os
import time
from datetime import datetime
from pathlib import Path

def run_script(script_name: str, log_file: str = None) -> bool:
    """
    Run a Python script and return True if successful.
    
    Args:
        script_name: Name of the script to run
        log_file: Optional log file path
        
    Returns:
        bool: True if script ran successfully, False otherwise
    """
    print(f"\n{'='*60}")
    print(f"📄 Running: {script_name}")
    print(f"⏰ Started at: {datetime.now().strftime('%H:%M:%S')}")
    print('='*60)
    
    start_time = time.time()
    
    try:
        # Run with output capture for logging
        result = subprocess.run(
            [sys.executable, script_name],
            check=True,
            capture_output=True,
            text=True
        )
        
        # Print output
        if result.stdout:
            print(result.stdout)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        
        elapsed = time.time() - start_time
        print(f"✅ Successfully completed: {script_name} ({elapsed:.2f}s)")
        return True
        
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - start_time
        print(f"❌ Error running {script_name} after {elapsed:.2f}s")
        print(f"Exit code: {e.returncode}")
        if e.stdout:
            print("STDOUT:", e.stdout)
        if e.stderr:
            print("STDERR:", e.stderr)
        return False
        
    except FileNotFoundError:
        print(f"❌ Script not found: {script_name}")
        return False

def main():
    """Run all build scripts in sequence."""
    scripts = [
        "run_build_master_database.py",
        "run_build_segment_metadata.py",
        "run_build_segment_alignment.py"
    ]
    
    print("\n" + "="*60)
    print("🚀 STARTING BUILD PIPELINE")
    print(f"📅 Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"📂 Directory: {os.getcwd()}")
    print("="*60)
    
    total_start = time.time()
    
    for i, script in enumerate(scripts, 1):
        print(f"\n📌 Step {i}/{len(scripts)}")
        if not run_script(script):
            print(f"\n❌ Pipeline FAILED at step {i}: {script}")
            print(f"⏱️  Total time: {time.time() - total_start:.2f}s")
            sys.exit(1)
    
    total_elapsed = time.time() - total_start
    print("\n" + "="*60)
    print("✅ ALL SCRIPTS COMPLETED SUCCESSFULLY!")
    print(f"⏱️  Total time: {total_elapsed:.2f}s")
    print("="*60)

if __name__ == "__main__":
    main()