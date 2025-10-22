import argparse
import sys

from abaqus import *
from abaqusConstants import *
from caeModules import *
from driverUtils import executeOnCaeStartup

executeOnCaeStartup()

# Open the CAE file
openMdb(pathName='/home/tib859/temp/thick-walled-cylinder-TEST.cae')

# Set the model and assembly instance
p = mdb.models['Model-1'].parts['thick-walled-cylinder']
a = mdb.models['Model-1'].rootAssembly
a.Instance(name='thick-walled-cylinder-1', part=p, dependent=ON)

# Get all the faces and export as a set
faces = p.faces
p.Set(faces=faces, name='ALL')

# Define Bottom Surface from face
f = p.faces
faces = f.getSequenceFromMask(mask=('[#2 ]', ), )
p.Set(faces=faces, name='BOTTOM-SURFACE')

# Define Top Surface from face
f = p.faces
faces = f.getSequenceFromMask(mask=('[#8 ]', ), )
p.Set(faces=faces, name='TOP-SURFACE')

# Define Internal Surface from face
f = p.faces
faces = f.getSequenceFromMask(mask=('[#4 ]', ), )
p.Set(faces=faces, name='INTERNAL-SURFACE')

# Define External Surface from face
f = p.faces
faces = f.getSequenceFromMask(mask=('[#1 ]', ), )
p.Set(faces=faces, name='EXTERNAL-SURFACE')

# Define Bottom Edge Nodes
e = p.edges
edges = e.getSequenceFromMask(mask=('[#10 ]', ), )
p.Set(edges=edges, name='BOTTOM-EDGE')

# Mesh part with structured mesh
p.seedPart(size=3.0, deviationFactor=0.1, minSizeFactor=0.1)
p = mdb.models['Model-1'].parts['thick-walled-cylinder']
p.generateMesh()

# Assign element type
c = p.cells
cells = c.getSequenceFromMask(mask=('[#1 ]', ), )
pickedRegions =(cells, )
elemType1 = mesh.ElemType(elemCode=C3D8R, elemLibrary=STANDARD, 
    kinematicSplit=AVERAGE_STRAIN, secondOrderAccuracy=OFF, 
    hourglassControl=DEFAULT, distortionControl=DEFAULT)
p.setElementType(regions=pickedRegions, elemTypes=(elemType1,))

# Create a dummy job and write to input file
mdb.Job(name='twc-mesh', model='Model-1', description='', type=ANALYSIS, 
    atTime=None, waitMinutes=0, waitHours=0, queue=None, memory=90, 
    memoryUnits=PERCENTAGE, getMemoryFromAnalysis=True, 
    explicitPrecision=SINGLE, nodalOutputPrecision=SINGLE, echoPrint=OFF, 
    modelPrint=OFF, contactPrint=OFF, historyPrint=OFF, userSubroutine='', 
    scratch='', resultsFormat=ODB, numDomains=1, activateLoadBalancing=False, 
    numThreadsPerMpiProcess=1, multiprocessingMode=DEFAULT, numCpus=1, 
    numGPUs=0)
mdb.jobs['twc-mesh'].writeInput(consistencyChecking=OFF)

# Open the twc-mesh.inp and remove filter out *Assembly
with open("twc-mesh.inp", "r") as input_file:
    lines = input_file.readlines()

keep_lines = []
inside_part = False
for line in lines:
    if line.strip().startswith("*Part"):
        inside_part = True
    if inside_part:
        keep_lines.append(line)
    if line.strip().startswith("*End Part"):
        inside_part = False

with open("twc-mesh.inp", "w") as fout:
    fout.writelines(keep_lines)

