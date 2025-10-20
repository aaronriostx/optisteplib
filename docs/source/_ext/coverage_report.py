# docs/_ext/coverage_report.py
import subprocess
import os
import shutil

def run_coverage_and_generate_rst(app, config):
    """Run pytest coverage and generate RST file"""

    # Get project root directory
    project_root = os.path.join(app.srcdir, '../..') # Project root (../../optisteplib/)
    
    # Run pytest with coverage
    print("Running pytest with coverage...")
    try:
        subprocess.run(
            ["pytest", "--cov=optistep", "--cov-report=html", "--cov-report=term", "tests/"],
            cwd=project_root, 
            check=True,
            capture_output=True,
            text=True
        )
    except subprocess.CalledProcessError as e:
        print(f"Warning: Coverage failed: {e}")
        return
    
    # Move htmlcov to docs/_build/
    htmlcov_src = os.path.join(project_root, 'htmlcov')
    htmlcov_dst = os.path.join(app.outdir, 'htmlcov')
    
    if os.path.exists(htmlcov_src):
        # Remove old coverage report if it exists
        if os.path.exists(htmlcov_dst):
            shutil.rmtree(htmlcov_dst)
        
        # Copy htmlcov to build directory
        shutil.copytree(htmlcov_src, htmlcov_dst)
        print(f"Coverage HTML report moved to {htmlcov_dst}")
        
        # Optionally remove the original htmlcov from project root
        shutil.rmtree(htmlcov_src)
        print(f"Removed {htmlcov_src}")
    
    # Parse coverage results
    result = subprocess.run(
        ["coverage", "report"],
        cwd=os.path.join(app.srcdir, '..'),
        capture_output=True,
        text=True
    )
    print(result.stdout)
    coverage_output = result.stdout
    
    # Generate RST file
    rst_content = f"""

OptiStepLib Coverage Report
===========================

This coverage report is automatically generated when building the documentation.

Coverage Summary
----------------

.. code-block:: text

{coverage_output}

Detailed Coverage Report
-------------------------

View the detailed interactive `HTML coverage report <../html/coverage.html>`_.

.. note::
   Coverage is automatically calculated from the test suite on each documentation build.

"""
    
    # Write RST file
    rst_path = os.path.join(app.srcdir, 'coverage.rst')
    with open(rst_path, 'w') as f:
        f.write(rst_content)
    
    print(f"Coverage report generated at {rst_path}")

def setup(app):
    app.connect('config-inited', run_coverage_and_generate_rst)
    
    return {
        'version': '0.1',
        'parallel_read_safe': True,
        'parallel_write_safe': True,
    }