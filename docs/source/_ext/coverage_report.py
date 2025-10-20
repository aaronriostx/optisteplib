# docs/_ext/coverage_report.py
import subprocess
import os
import shutil

def run_coverage_and_generate_rst(app, config):
    """Run pytest coverage and generate RST file"""

    # Get project root directory
    project_root = os.path.join(app.srcdir, '../..') # Project root (../../optisteplib/)

    # Get build directory
    build_dir = os.path.join(app.srcdir, '../build/') # Project root (../../optisteplib/)
    
    # Run pytest with coverage
    print("Running pytest with coverage...")
    try:
        result = subprocess.run(
                    ["pytest", "--cov=optistep", "--cov-report=html", "--cov-report=term", "../../tests/"],
                    cwd=build_dir, 
                    check=True,
                    capture_output=True,
                    text=True
                )

        # Get coverage output from pytest stdout
        coverage_output = result.stdout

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

    # Extract just the coverage table from output
    # pytest --cov outputs the table at the end
    lines = coverage_output.split('\n')
    
    # Find the coverage table (starts with dashes or "Name")
    table_start = None
    for i, line in enumerate(lines):
        if 'Name' in line and 'Stmts' in line:
            table_start = i
            break
    
    if table_start is not None:
        # Get the table and a few lines after
        coverage_table = '\n'.join(lines[table_start:])
    else:
        coverage_table = coverage_output
    
    # Generate RST file
    rst_content = f"""

Coverage Report
===========================

.. note::
   Coverage is automatically calculated from the test suite on each documentation build.

.. raw:: html

   <div style="border: 1px solid #ddd; border-radius: 8px; overflow: hidden; margin: 20px 0;">
       <iframe src="htmlcov/index.html" 
               style="width: 100%; height: 800px; border: none;"
               title="Coverage Report">
       </iframe>
   </div>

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