import argparse
import sys
import os

from abaqus import *
from abaqusConstants import *
from caeModules import *
from driverUtils import executeOnCaeStartup

def main(cae_file, global_seed, mesh_name='twc-mesh', element_type='C3D8R', model_name='thick-walled-cylinder'):

    executeOnCaeStartup()

    # Ensure datatype before processing
    cae_file = str(cae_file)
    global_seed = float(global_seed)

    # Open the CAE file
    openMdb(pathName=cae_file)

    # Set the model and assembly instance
    p = mdb.models['Model-1'].parts[model_name]
    a = mdb.models['Model-1'].rootAssembly
    a.Instance(name=model_name+"-1", part=p, dependent=ON)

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
    p.seedPart(size=global_seed, deviationFactor=0.1, minSizeFactor=0.1)
    p = mdb.models['Model-1'].parts[model_name]
    p.generateMesh()

    # Assign element type
    c = p.cells
    cells = c.getSequenceFromMask(mask=('[#1 ]', ), )
    pickedRegions =(cells, )
    elemType1 = mesh.ElemType(elemCode=element_type, elemLibrary=STANDARD, 
        kinematicSplit=AVERAGE_STRAIN, secondOrderAccuracy=OFF, 
        hourglassControl=DEFAULT, distortionControl=DEFAULT)
    p.setElementType(regions=pickedRegions, elemTypes=(elemType1,))

    # Create a dummy job and write to input file
    mdb.Job(name=mesh_name, model='Model-1')
    mdb.jobs[mesh_name].writeInput(consistencyChecking=OFF)

    # Open the twc-mesh.inp and remove filter out *Assembly
    with open(mesh_name+".inp", "r") as input_file:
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

    with open(mesh_name+".inp", "w") as fout:
        fout.writelines(keep_lines)

    return 0

if __name__ == "__main__":
   cae_file = sys.argv[-2]
   global_seed = sys.argv[-1]

   main(cae_file, global_seed)
