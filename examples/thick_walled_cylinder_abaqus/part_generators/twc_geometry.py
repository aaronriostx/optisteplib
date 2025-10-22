import argparse
import sys
import os

from abaqus import *
from abaqusConstants import *
from caeModules import *
from driverUtils import executeOnCaeStartup

def main(r1, r2, model_name='thick-walled-cylinder'):
    executeOnCaeStartup()

    sketch = mdb.models['Model-1'].ConstrainedSketch(name=model_name, sheetSize=200.0)
    g, v, d, c = sketch.geometry, sketch.vertices, sketch.dimensions, sketch.constraints

    sketch.setPrimaryObject(option=STANDALONE)

    r1 = float(r1)
    r2 = float(r2)

    # Create arc for internal radius
    x1, y1 = 0.0, 0.0
    x2, y2 = 0.0, r1
    x3, y3 = r1, 0.0
    sketch.ArcByCenterEnds(center=(x1, y1), point1=(x2, y2), point2=(x3, y3), 
        direction=CLOCKWISE)

    # Create arc for internal radius
    x1, y1 = 0.0, 0.0
    x4, y4 = 0.0, r2
    x5, y5 = r2, 0.0
    sketch.ArcByCenterEnds(center=(x1, y1), point1=(x4, y4), point2=(x5, y5), 
        direction=CLOCKWISE)

    # Connect arcs
    sketch.Line(point1=(x2, y2), point2=(x4, y4))
    sketch.Line(point1=(x3, y3), point2=(x5, y5))

    # Extrude
    p = mdb.models['Model-1'].Part(name=model_name, 
        dimensionality=THREE_D, type=DEFORMABLE_BODY)
    p = mdb.models['Model-1'].parts[model_name]
    p.BaseSolidExtrude(sketch=sketch, depth=10.0)

    # Save as .cae file
    output_file = os.path.splitext(model_name)[0] + ".cae"
    mdb.saveAs(pathName=output_file)

    return 0

if __name__ == "__main__":
   r1 = sys.argv[-2]
   r2 = sys.argv[-1]

   main(r1, r2)
