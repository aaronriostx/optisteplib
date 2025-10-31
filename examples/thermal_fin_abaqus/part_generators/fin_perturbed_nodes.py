import argparse
import inspect
import os
import sys
import pathlib

import numpy as np
import pandas as pd

def b_fin_pertubation(x_coords, b_fin, pc):

    # Initialize array
    factors = []

    # Loop through each radius
    for x in x_coords:

        if x >= (1-pc)*b_fin:
            factors.append((1/(pc*b_fin) * (x - (1-pc)*b_fin)))
        else:
            factors.append(0)

    # Convert to numpy array
    factors = np.array(factors)

    return factors

def main(b_fin, nodes_file='fin-nodes.inp', output_filename='fin-nodes.inp', pc=1.0, b_fin_nominal=51*(10**(-3))):

    # Import the mesh data from .inp file
    nodes = np.loadtxt(nodes_file, delimiter=',')
    node_ids = nodes[:, 0]
    x_coords = nodes[:, 1]
    y_coords = nodes[:, 2]

    # Compute the perturbation step
    h_b_fin = b_fin - b_fin_nominal

    # Compute scale factors
    factors = b_fin_pertubation(x_coords, b_fin_nominal, pc)

    # Computed perturbed x-coords
    x_coords_perturbed = (factors*h_b_fin) + x_coords

    # Arrange new node array
    new_nodes = np.array([node_ids, x_coords_perturbed, y_coords]).T

    # Write to mesh file
    np.savetxt(output_filename, new_nodes, delimiter=',', fmt=['%d', '%.8f', '%.8f'])

    return 0

def get_parser():
    script_name = pathlib.Path(__file__)
    prog = f"python {script_name.name} "
    cli_description = "Applies perturbation to orphan mesh and writes out an overwritten Abaqus sub-input nodes file"
    parser=argparse.ArgumentParser(description=cli_description, prog=prog)

    parser.add_argument('--b_fin', type=float, required=True,
        help="The fin length (b)")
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

    sys.exit(main(b_fin=args.b_fin,
                  ))