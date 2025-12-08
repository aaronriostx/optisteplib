import argparse
import inspect
import os
import sys

from abaqus import *
from abaqusConstants import *
from caeModules import *
from driverUtils import executeOnCaeStartup

def main(ri, ro, model_name='thick-walled-cylinder'):
    executeOnCaeStartup()

    sketch = mdb.models['Model-1'].ConstrainedSketch(name=model_name, sheetSize=200.0)
    g, v, d, c = sketch.geometry, sketch.vertices, sketch.dimensions, sketch.constraints

    sketch.setPrimaryObject(option=STANDALONE)

    # Create arc for internal radius
    x1, y1 = 0.0, 0.0
    x2, y2 = 0.0, ri
    x3, y3 = ri, 0.0
    sketch.ArcByCenterEnds(center=(x1, y1), point1=(x2, y2), point2=(x3, y3), 
        direction=CLOCKWISE)

    # Create arc for internal radius
    x1, y1 = 0.0, 0.0
    x4, y4 = 0.0, ro
    x5, y5 = ro, 0.0
    sketch.ArcByCenterEnds(center=(x1, y1), point1=(x4, y4), point2=(x5, y5), 
        direction=CLOCKWISE)

    # Connect arcs
    sketch.Line(point1=(x2, y2), point2=(x4, y4))
    sketch.Line(point1=(x3, y3), point2=(x5, y5))

    # Extrude
    p = mdb.models['Model-1'].Part(name=model_name, 
        dimensionality=THREE_D, type=DEFORMABLE_BODY)
    p = mdb.models['Model-1'].parts[model_name]
    wall_depth = ro-ri
    p.BaseSolidExtrude(sketch=sketch, depth=wall_depth)

    # Save as .cae file
    output_file = os.path.splitext(model_name)[0] + ".cae"
    mdb.saveAs(pathName=output_file)

    return 0

def get_parser():
    filename = inspect.getfile(lambda: None)
    basename = os.path.basename(filename)
    prog = "abaqus cae -noGui {} --".format(basename)
    cli_description = "Builds the thick-walled-cylinder CAE file"
    parser=argparse.ArgumentParser(description=cli_description, prog=prog)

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

    sys.exit(main(ri=args.ri,
                  ro=args.ro
                  ))