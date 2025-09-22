import argparse
import os
import sys
import inspect

import numpy as np

from abaqus import *
from abaqusConstants import *
from odbAccess import *
from caeModules import *
from driverUtils import executeOnCaeStartup

def main(odb_file, QOI_index, step_name, output_file):

    # Open ODB
    odb = openOdb(path=odb_file)

    # Get the QOI value at the last frame
    lastFrame = odb.steps[step_name].frames[-1]
    fieldOutput = lastFrame.fieldOutputs['S']

    # Extract all the stress components
    data = []
    for value in fieldOutput.values:
        data.append(value.data)
    print(data)
    
    # Extract just the QOI and return it
    numpy_array = data[0][QOI_index]

    # Save as npz file
    np.savez(output_file, QOI_data=numpy_array)

    return 0

def get_parser():
    filename = inspect.getfile(lambda: None)
    basename = os.path.basename(filename)
    prog = "abaqus cae -noGui {} --".format(basename)
    cli_description = "Extracts ODB results and constructs a Numpy (.npz) file"
    parser=argparse.ArgumentParser(description=cli_description, prog=prog)

    parser.add_argument('--odb_file', type=str, required=True,
        help="The ODB file that will be processed")
    parser.add_argument('--QOI_index', type=int, required=True,
        help="Index of QOI")
    parser.add_argument('--step_name', type=str, required=True,
        help="Name of analysis step")
    parser.add_argument('--output_file', type=str, required=True,
        help="Name of output file")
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

    sys.exit(main(odb_file=args.odb_file,
                  QOI_index=args.QOI_index,
                  step_name=args.step_name,
                  output_file=args.output_file
                  ))
