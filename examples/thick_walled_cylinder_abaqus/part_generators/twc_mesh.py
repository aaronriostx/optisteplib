import argparse
import inspect
import os
import sys

from abaqus import *
from abaqusConstants import *
from caeModules import *
from driverUtils import executeOnCaeStartup

def main(cae_file, ri, ro, mesh_name='twc-mesh', element_type='C3D8R', model_name='thick-walled-cylinder'):

    executeOnCaeStartup()

    # Ensure datatype before processing
    cae_file = str(cae_file)
    global_seed = (ro-ri)/20

    # Open the CAE file
    openMdb(pathName=cae_file)

    # Set the model and assembly instance
    p = mdb.models['Model-1'].parts[model_name]
    a = mdb.models['Model-1'].rootAssembly
    a.Instance(name=model_name+"-1", part=p, dependent=ON)

    # Get all the faces and export as a set
    cells = p.cells
    p.Set(cells=cells, name='ALL')

    # Define Front and Back Faces
    f = p.faces
    faces = f.getSequenceFromMask(mask=('[#30 ]', ), )
    p.Set(faces=faces, name='FRONT-AND-BACK-FACE')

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
    p.Surface(side1Faces=faces, name='INTERNAL-SURFACE')

    # Define External Surface from face
    f = p.faces
    faces = f.getSequenceFromMask(mask=('[#1 ]', ), )
    p.Set(faces=faces, name='EXTERNAL-SURFACE')
    p.Surface(side1Faces=faces, name='EXTERNAL-SURFACE')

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
        if line.strip().startswith("*Node"):
            inside_part = True
        if inside_part and not line.strip().startswith("*End Part"):
            keep_lines.append(line)
        if line.strip().startswith("*End Part"):
            inside_part = False

    with open(mesh_name+".inp", "w") as fout:
        fout.writelines(keep_lines)

    return 0

def get_parser():
    filename = inspect.getfile(lambda: None)
    basename = os.path.basename(filename)
    prog = "abaqus cae -noGui {} --".format(basename)
    cli_description = "Generates the thick-walled-cylinder mesh file"
    parser=argparse.ArgumentParser(description=cli_description, prog=prog)

    parser.add_argument('--cae_file', type=str, required=True,
        help="The cae file")
    parser.add_argument('--ri', type=float, required=True,
        help="The inner radius value")
    parser.add_argument('--ro', type=float, required=True,
        help="The outer radius value")
    return parser


if __name__ == '__main__':
    parser = get_parser()

    # Abaqus does not strip the CAE options, so we have to skip the unknown options related to the CAE CLI.
    try:
        args, unknown = parser.parse_known_args()
    except SystemExit as err:
        sys.exit(err.code)
    # Check for typos in expected arguments. Assumes all arguments use ``--option`` syntax, which is unused by Abaqus.
    possible_typos = [argument for argument in unknown if argument.startswith("--")]
    if len(possible_typos) > 0:
        raise RuntimeError("Found possible typos in CLI option(s) {}".format(possible_typos))

    sys.exit(main(cae_file=args.cae_file,
                  ri=args.ri,
                  ro=args.ro
                  ))
