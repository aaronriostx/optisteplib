# docs/_ext/coverage_report.py
import subprocess
import os

def run_coverage_and_generate_rst(app, config):
    """Run pytest coverage and generate RST file"""
    
    # Run pytest with coverage
    print("Running pytest with coverage...")
    try:
        subprocess.run(
            ["pytest", "--cov=optistep", "--cov-report=html", "--cov-report=term", "tests/"],
            cwd=os.path.join(app.srcdir, '../..'),  # Run from project root (../../optisteplib/)
            check=True,
            capture_output=True,
            text=True
        )
    except subprocess.CalledProcessError as e:
        print(f"Warning: Coverage failed: {e}")
        return
    
    # Parse coverage results
    result = subprocess.run(
        ["coverage", "report"],
        cwd=os.path.join(app.srcdir, '..'),
        capture_output=True,
        text=True
    )
    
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