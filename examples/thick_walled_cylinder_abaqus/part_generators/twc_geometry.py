import argparse
import sys

from abaqus import *
from abaqusConstants import *
from caeModules import *
from driverUtils import executeOnCaeStartup

executeOnCaeStartup()

sketch = mdb.models['Model-1'].ConstrainedSketch(name='test', sheetSize=200.0)
g, v, d, c = sketch.geometry, sketch.vertices, sketch.dimensions, sketch.constraints

sketch.setPrimaryObject(option=STANDALONE)

# Create arc for internal radius
x1, y1 = 0.0, 0.0
x2, y2 = 0.0, 10.0
x3, y3 = 10.0, 0.0
sketch.ArcByCenterEnds(center=(x1, y1), point1=(x2, y2), point2=(x3, y3), 
    direction=CLOCKWISE)

# Create arc for internal radius
x1, y1 = 0.0, 0.0
x4, y4 = 0.0, 20.0
x5, y5 = 20.0, 0.0
sketch.ArcByCenterEnds(center=(x1, y1), point1=(x4, y4), point2=(x5, y5), 
    direction=CLOCKWISE)

# Connect arcs
sketch.Line(point1=(x2, y2), point2=(x4, y4))
sketch.Line(point1=(x3, y3), point2=(x5, y5))

# Extrude
p = mdb.models['Model-1'].Part(name='thick-walled-cylinder', 
    dimensionality=THREE_D, type=DEFORMABLE_BODY)
p = mdb.models['Model-1'].parts['thick-walled-cylinder']
p.BaseSolidExtrude(sketch=sketch, depth=10.0)

# Save as .cae file
mdb.saveAs(pathName='/home/tib859/temp/thick-walled-cylinder-TEST')
