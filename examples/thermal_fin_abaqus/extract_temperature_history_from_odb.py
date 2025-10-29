import argparse
import inspect
import os
import sys
import timeit

from odbAccess import *
import numpy as np

def main(odb_file, output_npz_filename, fin_node_ID=2):
    """Generates the Numpy (.npz) file from the Abaqus output database (ODB) file

    :param str odb_file: The odb file that will be processed.
    :param str output_npz_filename: Name of the output (.npz) file

    :returns: The Numpy (.npz) file that contains nodal displacements at each time step
    """

    # Set formatting options
    np.set_printoptions(precision=16,linewidth=120)
    tocmd = sys.__stdout__

    # Start time
    start_time = timeit.default_timer()

    # Set local variables to read user arguments
    sessionName  = odb_file
    var_oi = 'NT11'
    reportName   = output_npz_filename
    tocmd

    # Print pre-processing information
    print('\n\n---------------\nOpening ODB file ' + sessionName)
    print('\nto export results  to ' + reportName)

    # Open the odb
    odb = openOdb(path=sessionName)  # open the ODB
    print('\nProcessing ODB:\n')
    print(odb)

    # Get step.
    stepName = 'HEAT-TRANSFER'
    step = odb.steps[stepName]
    print('\nProcessing '+stepName+'\n')
    print(step)

    # Initialize object
    results_np = []

    # Initialize frames
    ndofs = 1 # DOFs per node
    nframes = len(step.frames)
    frameValues = np.zeros(nframes)
    fin_node_temp_history = np.zeros(nframes)

    # Loop through frames
    for i in range(nframes):

        # Print frame information
        print( '\n    Processing frame : '+ str(i) + "/" + str(nframes) )

        # Get DOF of interest.
        frame = step.frames[i].fieldOutputs[var_oi]

        # Get temperature at fin node
        fin_node_temp_history[i] = frame.values[fin_node_ID - 1].dataDouble

        # Transform to cylindrical coordinates
        frameValues[i] = step.frames[i].frameValue
    
    # Interpolate to get temperature history equally spaced
    time_end = frameValues[-1]
    time_step = 1
    time = np.arange(0, time_end+time_step, time_step)
    fin_node_temp_history_interp = np.interp(time, frameValues, fin_node_temp_history)

    # Save results to file
    np.savez(output_npz_filename, time=time, NT11=fin_node_temp_history_interp)
    end_time = timeit.default_timer()

    # Print process information to console
    print( '\n-----------------------------')
    print( 'Successfully generated '+reportName+'.npz')
    print( 'Elapsed time: '+str(end_time - start_time)+' seconds')
    print( '-----------------------------\n\n')

    return 0

def get_parser():
    filename = inspect.getfile(lambda: None)
    basename = os.path.basename(filename)
    prog = "abaqus cae -noGui {} --".format(basename)
    cli_description = "Extracts ODB results and constructs a Numpy (.npz) file"
    parser=argparse.ArgumentParser(description=cli_description, prog=prog)

    parser.add_argument('--odb_file', type=str, required=True,
        help="The ODB file that will be processed into a .npz file")
    parser.add_argument('--output_npz_filename', type=str, required=True,
        help="The name of the output .npz file")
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
                  output_npz_filename=args.output_npz_filename
                  ))
