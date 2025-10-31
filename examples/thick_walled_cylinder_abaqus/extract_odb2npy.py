import argparse
import inspect
import os
import sys
import timeit

from odbAccess import *
import numpy as np

def main(odb_file, output_npz_filename):
    """Generates the Numpy (.npz) file from the Abaqus output database (ODB) file

    Orginially by Mauricio Aristizabal, PhD,
       - University of Texas at San Antonio
       - 08/23/2022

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
    var_oi = 'U'
    reportName   = output_npz_filename
    tocmd

    # Print pre-processing information
    print('\n\n---------------\nOpening ODB file ' + sessionName)
    print('\nto export results  to ' + reportName)

    # Open the odb
    odb = openOdb(path=sessionName)  # open the ODB
    print('\nProcessing ODB:\n')
    print(odb)

    # Define cylindrical coordinate system (TEST)
    coordSys = odb.rootAssembly.DatumCsysByThreePoints(name='CSYS-1',
        coordSysType=CYLINDRICAL, origin=(0,0,0),
        point1=(1.0, 0.0, 0.0), point2=(0.0, 1.0, 0.0) )

    # Get step.
    stepName = 'Step-1'
    step = odb.steps[stepName]
    print('\nProcessing '+stepName+'\n')
    print(step)

    # Initialize object
    results_np = []

    # Initialize frames
    ndofs = 3 # DOFs per node. (For thermal its 1, for displacement its 3)
    nframes = len(step.frames)
    frameValues = np.zeros(nframes)

    # Loop through frames
    for i in range(nframes):

        # Print frame information
        print( '\n    Processing frame : '+ str(i) + "/" + str(nframes) )

        # Get DOF of interest.
        frame = step.frames[i].fieldOutputs[var_oi]

        # Transform to cylindrical coordinates
        cylindricalDisp = frame.getTransformedField(datumCsys=coordSys)
        frameValues[i] = step.frames[i].frameValue
        arr = np.zeros((len(cylindricalDisp.values),ndofs))

        for j in range(len(cylindricalDisp.values)):
            arr[j,:] =  cylindricalDisp.values[j].dataDouble #dataDouble

        # Append results
        results_np.append(arr)

    # Combine the results
    results_combined = np.array(results_np)

    # Print results to console
    print(results_combined)

    # Save results to file
    np.savez(output_npz_filename, time = frameValues, U=results_combined)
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
