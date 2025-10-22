import argparse
import inspect
import os
import sys
import pathlib

import numpy as np
import pandas as pd

def inner_radius_pertubation(radius_array, ri, ro, pc):

    # Initialize array
    factors = []

    # Loop through each radius
    for r in radius_array:
        if r >= (ro - ((1-pc)*(ro-ri))):
            factors.append(0)
        else:
            factors.append(1 - (r-ri)/(pc*(ro-ri)))

    # Convert to numpy array
    factors = np.array(factors)

    return factors

def outer_radius_pertubation(radius_array, ri, ro, pc):
    # Initialize array
    factors = []

    # Loop through each radius
    for r in radius_array:
        if r <= (pc*ri + (1-pc)*ro):
            factors.append(0)
        else:
            factors.append((r - (pc*ri) - (1-pc)*ro)/(pc*(ro-ri)))

    # Convert to numpy array
    factors = np.array(factors)

    return factors

def main(ri, ro, nodes_file='twc-nodes.inp', output_filename='twc_mesh.inp', pc=1.0):

    # Import the mesh data from .inp file
    nodes = np.loadtxt(nodes_file, delimiter=',')
    node_ids = nodes[:, 0]
    x_coords = nodes[:, 1]
    y_coords = nodes[:, 2]
    z_coords = nodes[:, 3]

    # Compute theta = arctan(y/x) and convert to degrees
    theta = np.arctan(y_coords/x_coords)

    # Compute radius
    radius = np.sqrt((x_coords)**2 + (y_coords)**2)

    # Hard-coded values
    ri_nominal = 10.0
    ro_nominal = 20.0

    h_ri = np.abs(ri - ri_nominal)
    h_ro = np.abs(ro - ro_nominal)

    # Compute scale factors
    ri_factors = inner_radius_pertubation(radius, ri, ro, pc)
    ro_factors = outer_radius_pertubation(radius, ri, ro, pc)

    # Compute perturbed radius
    if (h_ri != 0) and (h_ro == 0.0):
        perturbed_radius = (ri_factors*h_ri) + radius
        x_coords_perturbed = perturbed_radius*np.cos(theta)
        y_coords_perturbed = perturbed_radius*np.sin(theta)
    elif (h_ro != 0) and (h_ri == 0.0):
        perturbed_radius = (ro_factors*h_ro) + radius
        x_coords_perturbed = perturbed_radius*np.cos(theta)
        y_coords_perturbed = perturbed_radius*np.sin(theta)
    
    # Arrange new node array
    new_nodes = np.array([node_ids, x_coords_perturbed, y_coords_perturbed, z_coords]).T

    # Write to mesh file
    np.savetxt(output_filename, new_nodes, delimiter=',', fmt=['%d', '%.8f', '%.8f', '%.8f'])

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