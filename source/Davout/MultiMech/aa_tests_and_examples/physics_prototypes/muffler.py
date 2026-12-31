# Routine to build the mesh of a muffler

from .....Davout.CuboidGmsh.solids import cuboid_prisms as prisms

from .....Davout.CuboidGmsh.tool_box import meshing_tools as tools

from .....Davout.PythonicUtilities.path_tools import get_parent_path_of_file

from .....Davout.PythonicUtilities.tensor_and_math_tools import tridimensional_rotation_tensor

import numpy as np

from copy import deepcopy

########################################################################
#  Defines a code that generates the geometry of an acoustic muffler   #
########################################################################

# Defines a function that uses the Cuboid from Davout to generate an a-
# coustic muffler. The arguments are the inlet radius, the outler radius,
# the outer radius, the radius of the hole in each barrier, the wall 
# thickness, the thickness of each barrier, the distance between barri-
# ers, and the number of barriers

def generate_muffler_geometry(inlet_radius, outlet_radius, outer_radius, 
inner_hole_radius, wall_thickness, barrier_thickness, muffler_length,
number_of_barriers, mesh_file_name, inner_cube_size_ratio=0.6, 
n_points_per_edge=100, circumferential_transfinite=5, 
barrier_thickness_transfinite=2, cavity_length_transfinite=4,
inner_radial_transfinite=3, cavity_radial_transfinite=5, 
wall_radial_transfinite=2, centroid_position=np.zeros(3), verbose=True): 

    # Verifies the consistency of the given arguments

    if outer_radius==(wall_thickness+inner_hole_radius):

        raise ValueError("At 'generate_muffler_geometry', the given 'o"+
        "uter_radius' is '"+str(outer_radius)+"', the 'inner_hole_radi"+
        "us' is '"+str(inner_hole_radius)+"', and the 'wall_thickness'"+
        " is '"+str(wall_thickness)+". The 'outer_radius' cannot be eq"+
        "ual to the sum of the 'inner_hole_radius' and the 'wall_thick"+
        "ness'. In other words, the internal barriers cannot be flushe"+
        "d so that the muffler degenerates into a hollow cylinder")

    elif outer_radius<(wall_thickness+inner_hole_radius):

        raise ValueError("At 'generate_muffler_geometry', the given 'o"+
        "uter_radius' is '"+str(outer_radius)+"', the 'inner_hole_radi"+
        "us' is '"+str(inner_hole_radius)+"', and the 'wall_thickness'"+
        " is '"+str(wall_thickness)+". The 'outer_radius' cannot be sm"+
        "aller than the sum of the 'inner_hole_radius' and the 'wall_t"+
        "hickness'")

    # Computes the radius of the inner cavity

    maximum_cavity_radius = outer_radius-wall_thickness

    # Computes the semilength of the inner cube in the hole

    inner_cube_side_semilength = ((inner_cube_size_ratio/np.sqrt(2.0))*
    np.min(np.array([inner_hole_radius, inlet_radius, outlet_radius])))

    # Computes the distance between barriers

    distance_between_barriers = (muffler_length-((number_of_barriers+2)*
    barrier_thickness))/(number_of_barriers+1)

    # Sets the names of the physical regions

    surfaces_regions_names = ["bottom", "front", "inlet", "outlet", 
    "outerwall", "vibroacoustic interface"]

    volumes_regions_names = ["solid", "fluid"]

    # Initializes the RVE mesh

    geometric_data = tools.gmsh_initialization(surface_regionsNames=
    surfaces_regions_names, volume_regionsNames=volumes_regions_names)

    ####################################################################
    #                          Inlet barrier                           #
    ####################################################################

    # Creates the inlet barrier

    barrier_wall(inlet_radius, inlet_radius, maximum_cavity_radius, 
    outer_radius, barrier_thickness, inner_cube_side_semilength, 
    centroid_position, geometric_data, circumferential_transfinite, 
    inner_radial_transfinite, cavity_radial_transfinite, 
    wall_radial_transfinite, barrier_thickness_transfinite, 
    n_points_per_edge, inlet_flag=True, internal_barrier_flag=True)

    ####################################################################
    #                  Internal barriers and cavities                  #
    ####################################################################

    # Iterates over the number of barriers. Adds one to the number of 
    # barriers to create the last cavity and the front barrier (outlet)

    for i in range(number_of_barriers+1):

        print("\nGenerates the "+str(i+1)+"-th pair of cavity and barr"+
        "ier")

        # Sets the inlet of the cavity

        cavity_inlet_radius = deepcopy(inner_hole_radius)

        # If this is the first cavity, the inlet radius must match that
        # of the muffler

        if i==0:

            cavity_inlet_radius = deepcopy(inlet_radius)

        # Sets the outlet of the cavity

        cavity_outlet_radius = deepcopy(inner_hole_radius)

        # If this is the last cavity, the outlet radius must match the
        # radius of the muffler's outlet

        if i==number_of_barriers:

            cavity_outlet_radius = deepcopy(outlet_radius)

        # Sets the cavity centroid position

        cavity_centroid = deepcopy(centroid_position)

        cavity_centroid[2] += barrier_thickness+(i*(barrier_thickness+
        distance_between_barriers))

        # Creates the fluid cavity surrounded by the wall

        barrier_wall(cavity_inlet_radius, cavity_outlet_radius, 
        maximum_cavity_radius, outer_radius, distance_between_barriers, 
        inner_cube_side_semilength, cavity_centroid, geometric_data, 
        circumferential_transfinite, inner_radial_transfinite, 
        cavity_radial_transfinite, wall_radial_transfinite, 
        cavity_length_transfinite, n_points_per_edge, inlet_flag=False, 
        internal_barrier_flag=False)

        # Computes the inlet radius of the next cavity

        next_cavity_inlet_radius = deepcopy(inner_hole_radius)

        if i==number_of_barriers:

            next_cavity_inlet_radius = deepcopy(outlet_radius)

        # Computes the centroid of the incoming facet of this barrier

        barrier_centroid = deepcopy(centroid_position)

        barrier_centroid[2] += barrier_thickness+(i*(barrier_thickness+
        distance_between_barriers))+distance_between_barriers

        # Creates the barrier next to the cavity

        barrier_wall(cavity_outlet_radius, next_cavity_inlet_radius, 
        maximum_cavity_radius, outer_radius, barrier_thickness, 
        inner_cube_side_semilength, barrier_centroid, geometric_data, 
        circumferential_transfinite, inner_radial_transfinite, 
        cavity_radial_transfinite, wall_radial_transfinite, 
        barrier_thickness_transfinite, n_points_per_edge, inlet_flag=
        False, internal_barrier_flag=True, outlet_flag=(i==(
        number_of_barriers)))

    ####################################################################
    #                          Mesh generation                         #
    ####################################################################
    
    tools.gmsh_finalize(geometric_data = geometric_data, file_name = 
    mesh_file_name, file_directory="", verbose=verbose)

########################################################################
#                              Utilities                               #
########################################################################

# Defines a function to generate a barrier

def barrier_wall(inlet_hole_radius, outlet_hole_radius,
maximum_cavity_radius, outer_radius, barrier_thickness, 
inner_cube_side_semilength, outer_facet_centroid, geometric_data, 
circumferential_transfinite, inner_radial_transfinite,
cavity_radial_transfinite, wall_radial_transfinite, 
barrier_thickness_transfinite, n_points_per_edge, inlet_flag=False, 
outlet_flag=False, internal_barrier_flag=False):

    # If the inlet or outlet flags are true, then the flag for a barrier
    # must be True as well

    if inlet_flag or outlet_flag:

        internal_barrier_flag = True

    # If the internal barrier flag is true, the cavity physical group
    # must be solid

    cavity_physical_group = None

    if internal_barrier_flag:

        cavity_physical_group = "solid"

    # Otherwise, it is part of the fluid

    else:

        cavity_physical_group = "fluid"

    # Evaluates the half of the square root of 2

    half_sqrt_two = 0.5*np.sqrt(2.0)

    # Makes the inner cube

    corner_points = outer_facet_centroid+np.array([
    [-inner_cube_side_semilength, -inner_cube_side_semilength, 0.0],
    [inner_cube_side_semilength, -inner_cube_side_semilength, 0.0],
    [inner_cube_side_semilength, inner_cube_side_semilength, 0.0],
    [-inner_cube_side_semilength, inner_cube_side_semilength, 0.0],
    [-inner_cube_side_semilength, -inner_cube_side_semilength, 
    barrier_thickness],
    [inner_cube_side_semilength, -inner_cube_side_semilength, 
    barrier_thickness],
    [inner_cube_side_semilength, inner_cube_side_semilength, 
    barrier_thickness],
    [-inner_cube_side_semilength, inner_cube_side_semilength, 
    barrier_thickness]])

    # Creates the dictionary of physical groups for the surfaces

    explicit_surface_physical_group_name = {}

    if inlet_flag:

        explicit_surface_physical_group_name[1] = "inlet"

    elif outlet_flag:

        explicit_surface_physical_group_name[6] = "outlet"

    else:

        # If it is neither inlet, nor outlet, makes the dictionary None

        explicit_surface_physical_group_name = None

    geometric_data = prisms.hexahedron_from_corners(corner_points, 
    transfinite_directions = [circumferential_transfinite, 
    circumferential_transfinite, barrier_thickness_transfinite], 
    geometric_data=geometric_data, explicit_volume_physical_group_name=
    "fluid", explicit_surface_physical_group_name=
    explicit_surface_physical_group_name)

    # Builds the upper flare of the inlet disc

    corner_points = outer_facet_centroid+np.array([
    [inner_cube_side_semilength, -inner_cube_side_semilength, 0.0],
    [inlet_hole_radius*half_sqrt_two, -inlet_hole_radius*half_sqrt_two, 0.0],
    [inlet_hole_radius*half_sqrt_two, inlet_hole_radius*half_sqrt_two, 0.0],
    [inner_cube_side_semilength, inner_cube_side_semilength, 0.0],
    [inner_cube_side_semilength, -inner_cube_side_semilength, 
    barrier_thickness],
    [outlet_hole_radius*half_sqrt_two, -outlet_hole_radius*half_sqrt_two, 
    barrier_thickness],
    [outlet_hole_radius*half_sqrt_two, outlet_hole_radius*half_sqrt_two, 
    barrier_thickness],
    [inner_cube_side_semilength, inner_cube_side_semilength, 
    barrier_thickness]])

    # Marks the surface of interaction between fluid and solid if this
    # is indeed an internal barrier

    if internal_barrier_flag:

        if explicit_surface_physical_group_name is None:

            explicit_surface_physical_group_name = {}

        explicit_surface_physical_group_name[3] = ("vibroacoustic inte"+
        "rface")

    geometric_data = prisms.hexahedron_from_corners(corner_points, 
    transfinite_directions = [circumferential_transfinite, 
    inner_radial_transfinite, barrier_thickness_transfinite], 
    geometric_data=geometric_data, explicit_volume_physical_group_name=
    "fluid", explicit_surface_physical_group_name=
    explicit_surface_physical_group_name, edges_points={2: 
    cylindrical_to_rectangular_coordinates(inlet_hole_radius, 
    outer_facet_centroid, -45.0, 45.0, n_points_per_edge), 6:
    cylindrical_to_rectangular_coordinates(outlet_hole_radius, 
    outer_facet_centroid+np.array([0.0, 0.0, barrier_thickness]), -45.0, 
    45.0, n_points_per_edge)})

    # Builds the right flare of the inlet disc

    corner_points_2 = np.einsum('ij,kj->ki', 
    tridimensional_rotation_tensor(np.array([0.0, 0.0, 90.0*(np.pi/180)]
    )), corner_points)

    geometric_data = prisms.hexahedron_from_corners(corner_points_2, 
    transfinite_directions = [circumferential_transfinite, 
    inner_radial_transfinite, barrier_thickness_transfinite], 
    geometric_data=geometric_data, explicit_volume_physical_group_name=
    "fluid", explicit_surface_physical_group_name=
    explicit_surface_physical_group_name, edges_points={2: 
    cylindrical_to_rectangular_coordinates(inlet_hole_radius, 
    outer_facet_centroid, 45.0, 135.0, n_points_per_edge), 6:
    cylindrical_to_rectangular_coordinates(outlet_hole_radius, 
    outer_facet_centroid+np.array([0.0, 0.0, barrier_thickness]), 45.0, 
    135.0, n_points_per_edge)})

    # Builds the lower flare of the inlet disc

    corner_points_2 = np.einsum('ij,kj->ki', 
    tridimensional_rotation_tensor(np.array([0.0, 0.0, 180.0*(np.pi/180)]
    )), corner_points)

    geometric_data = prisms.hexahedron_from_corners(corner_points_2, 
    transfinite_directions = [circumferential_transfinite, 
    inner_radial_transfinite, barrier_thickness_transfinite], 
    geometric_data=geometric_data, explicit_volume_physical_group_name=
    "fluid", explicit_surface_physical_group_name=
    explicit_surface_physical_group_name, edges_points={2: 
    cylindrical_to_rectangular_coordinates(inlet_hole_radius, 
    outer_facet_centroid, 135.0, 225.0, n_points_per_edge), 6:
    cylindrical_to_rectangular_coordinates(outlet_hole_radius, 
    outer_facet_centroid+np.array([0.0, 0.0, barrier_thickness]), 135.0, 
    225.0, n_points_per_edge)})

    # Builds the left flare of the inlet disc

    corner_points_2 = np.einsum('ij,kj->ki', 
    tridimensional_rotation_tensor(np.array([0.0, 0.0, 270.0*(np.pi/180)]
    )), corner_points)

    geometric_data = prisms.hexahedron_from_corners(corner_points_2, 
    transfinite_directions = [circumferential_transfinite, 
    inner_radial_transfinite, barrier_thickness_transfinite], 
    geometric_data=geometric_data, explicit_volume_physical_group_name=
    "fluid", explicit_surface_physical_group_name=
    explicit_surface_physical_group_name, edges_points={2: 
    cylindrical_to_rectangular_coordinates(inlet_hole_radius, 
    outer_facet_centroid, 225.0, 315.0, n_points_per_edge), 6:
    cylindrical_to_rectangular_coordinates(outlet_hole_radius, 
    outer_facet_centroid+np.array([0.0, 0.0, barrier_thickness]), 225.0, 
    315.0, n_points_per_edge)})

    # Builds the upper quarter of the barrier wall
    
    corner_points = outer_facet_centroid+np.array([
    [inlet_hole_radius*half_sqrt_two, -inlet_hole_radius*half_sqrt_two, 0.0],
    [maximum_cavity_radius*half_sqrt_two, -(maximum_cavity_radius*
    half_sqrt_two), 0.0],
    [maximum_cavity_radius*half_sqrt_two, (maximum_cavity_radius*
    half_sqrt_two), 0.0],
    [inlet_hole_radius*half_sqrt_two, inlet_hole_radius*half_sqrt_two, 0.0],
    [outlet_hole_radius*half_sqrt_two, -outlet_hole_radius*half_sqrt_two, 
    barrier_thickness],
    [maximum_cavity_radius*half_sqrt_two, -(maximum_cavity_radius*
    half_sqrt_two), barrier_thickness],
    [maximum_cavity_radius*half_sqrt_two, (maximum_cavity_radius*
    half_sqrt_two), barrier_thickness],
    [outlet_hole_radius*half_sqrt_two, outlet_hole_radius*half_sqrt_two,
    barrier_thickness]])

    # Resets the dictionary of surface physical groups

    explicit_surface_physical_group_name = {}

    if inlet_flag:
    
        explicit_surface_physical_group_name[1] = "bottom"

        explicit_surface_physical_group_name[6] = ("vibroacoustic inte"+
        "rface")

    elif outlet_flag:
    
        explicit_surface_physical_group_name[6] = "front"

    # If this is an internal cavity, marks the vibroacoustic interface
    # both to the next barrier and to the outerwall

    elif not internal_barrier_flag:

        explicit_surface_physical_group_name[3] = ("vibroacoustic inte"+
        "rface")

        explicit_surface_physical_group_name[6] = ("vibroacoustic inte"+
        "rface")

    # Otherwise, sets the vibroacoustic interface

    else:

        explicit_surface_physical_group_name[6] = ("vibroacoustic inte"+
        "rface")

    geometric_data = prisms.hexahedron_from_corners(corner_points, 
    transfinite_directions = [circumferential_transfinite, 
    cavity_radial_transfinite, barrier_thickness_transfinite], 
    geometric_data=geometric_data, explicit_volume_physical_group_name=
    cavity_physical_group, explicit_surface_physical_group_name=
    explicit_surface_physical_group_name, edges_points={2: 
    cylindrical_to_rectangular_coordinates(maximum_cavity_radius, 
    outer_facet_centroid, -45.0, 45.0, n_points_per_edge), 6:
    cylindrical_to_rectangular_coordinates(maximum_cavity_radius, 
    outer_facet_centroid+np.array([0.0, 0.0, barrier_thickness]), -45.0, 
    45.0, n_points_per_edge)})

    # Builds the right quarter of the barrier wall
    
    corner_points_2 = np.einsum('ij,kj->ki', 
    tridimensional_rotation_tensor(np.array([0.0, 0.0, 90.0*(np.pi/180)]
    )), corner_points)

    geometric_data = prisms.hexahedron_from_corners(corner_points_2, 
    transfinite_directions = [circumferential_transfinite, 
    cavity_radial_transfinite, barrier_thickness_transfinite], 
    geometric_data=geometric_data, explicit_volume_physical_group_name=
    cavity_physical_group, explicit_surface_physical_group_name=
    explicit_surface_physical_group_name, edges_points={2: 
    cylindrical_to_rectangular_coordinates(maximum_cavity_radius, 
    outer_facet_centroid, 45.0, 135.0, n_points_per_edge), 6:
    cylindrical_to_rectangular_coordinates(maximum_cavity_radius, 
    outer_facet_centroid+np.array([0.0, 0.0, barrier_thickness]), 45.0, 
    135.0, n_points_per_edge)})

    # Builds the lower quarter of the barrier wall
    
    corner_points_2 = np.einsum('ij,kj->ki', 
    tridimensional_rotation_tensor(np.array([0.0, 0.0, 180.0*(np.pi/180)]
    )), corner_points)

    geometric_data = prisms.hexahedron_from_corners(corner_points_2, 
    transfinite_directions = [circumferential_transfinite, 
    cavity_radial_transfinite, barrier_thickness_transfinite], 
    geometric_data=geometric_data, explicit_volume_physical_group_name=
    cavity_physical_group, explicit_surface_physical_group_name=
    explicit_surface_physical_group_name, edges_points={2: 
    cylindrical_to_rectangular_coordinates(maximum_cavity_radius, 
    outer_facet_centroid, 135.0, 225.0, n_points_per_edge), 6:
    cylindrical_to_rectangular_coordinates(maximum_cavity_radius, 
    outer_facet_centroid+np.array([0.0, 0.0, barrier_thickness]), 135.0, 
    225.0, n_points_per_edge)})

    # Builds the left quarter of the barrier wall
    
    corner_points_2 = np.einsum('ij,kj->ki', 
    tridimensional_rotation_tensor(np.array([0.0, 0.0, 270.0*(np.pi/180)]
    )), corner_points)

    geometric_data = prisms.hexahedron_from_corners(corner_points_2, 
    transfinite_directions = [circumferential_transfinite, 
    cavity_radial_transfinite, barrier_thickness_transfinite], 
    geometric_data=geometric_data, explicit_volume_physical_group_name=
    cavity_physical_group, explicit_surface_physical_group_name=
    explicit_surface_physical_group_name, edges_points={2: 
    cylindrical_to_rectangular_coordinates(maximum_cavity_radius, 
    outer_facet_centroid, 225.0, 315.0, n_points_per_edge), 6:
    cylindrical_to_rectangular_coordinates(maximum_cavity_radius, 
    outer_facet_centroid+np.array([0.0, 0.0, barrier_thickness]), 225.0, 
    315.0, n_points_per_edge)})

    # Builds the upper quarter of the thickness of the wall
    
    corner_points = outer_facet_centroid+np.array([
    [maximum_cavity_radius*half_sqrt_two, -(maximum_cavity_radius*
    half_sqrt_two), 0.0],
    [outer_radius*half_sqrt_two, -(outer_radius*half_sqrt_two), 0.0],
    [outer_radius*half_sqrt_two, (outer_radius*half_sqrt_two), 0.0],
    [maximum_cavity_radius*half_sqrt_two, (maximum_cavity_radius*
    half_sqrt_two), 0.0],
    [maximum_cavity_radius*half_sqrt_two, -(maximum_cavity_radius*
    half_sqrt_two), barrier_thickness],
    [outer_radius*half_sqrt_two, -(outer_radius*half_sqrt_two), 
    barrier_thickness],
    [outer_radius*half_sqrt_two, (outer_radius*half_sqrt_two), 
    barrier_thickness],
    [maximum_cavity_radius*half_sqrt_two, (maximum_cavity_radius*
    half_sqrt_two), barrier_thickness]])

    # Resets the dictionary of surface physical groups

    explicit_surface_physical_group_name = {3: "outerwall"}

    if inlet_flag:

        explicit_surface_physical_group_name[1] = "bottom"

    elif outlet_flag:

        explicit_surface_physical_group_name[6] = "front"

    geometric_data = prisms.hexahedron_from_corners(corner_points, 
    transfinite_directions = [circumferential_transfinite, 
    wall_radial_transfinite, barrier_thickness_transfinite], 
    geometric_data=geometric_data, explicit_volume_physical_group_name=
    "solid", explicit_surface_physical_group_name=
    explicit_surface_physical_group_name, edges_points={2: 
    cylindrical_to_rectangular_coordinates(outer_radius, 
    outer_facet_centroid, -45.0, 45.0, n_points_per_edge), 6:
    cylindrical_to_rectangular_coordinates(outer_radius, 
    outer_facet_centroid+np.array([0.0, 0.0, barrier_thickness]), -45.0, 
    45.0, n_points_per_edge)})

    # Builds the right quarter of the thickness of the lateral wall
    
    corner_points_2 = np.einsum('ij,kj->ki', 
    tridimensional_rotation_tensor(np.array([0.0, 0.0, 90.0*(np.pi/180)]
    )), corner_points)

    geometric_data = prisms.hexahedron_from_corners(corner_points_2, 
    transfinite_directions = [circumferential_transfinite, 
    wall_radial_transfinite, barrier_thickness_transfinite], 
    geometric_data=geometric_data, explicit_volume_physical_group_name=
    "solid", explicit_surface_physical_group_name=
    explicit_surface_physical_group_name, edges_points={2: 
    cylindrical_to_rectangular_coordinates(outer_radius, 
    outer_facet_centroid, 45.0, 135.0, n_points_per_edge), 6:
    cylindrical_to_rectangular_coordinates(outer_radius, 
    outer_facet_centroid+np.array([0.0, 0.0, barrier_thickness]), 45.0, 
    135.0, n_points_per_edge)})

    # Builds the lower quarter of the thickness of the lateral wall
    
    corner_points_2 = np.einsum('ij,kj->ki', 
    tridimensional_rotation_tensor(np.array([0.0, 0.0, 180.0*(np.pi/180)]
    )), corner_points)

    geometric_data = prisms.hexahedron_from_corners(corner_points_2, 
    transfinite_directions = [circumferential_transfinite, 
    wall_radial_transfinite, barrier_thickness_transfinite], 
    geometric_data=geometric_data, explicit_volume_physical_group_name=
    "solid", explicit_surface_physical_group_name=
    explicit_surface_physical_group_name, edges_points={2: 
    cylindrical_to_rectangular_coordinates(outer_radius, 
    outer_facet_centroid, 135.0, 225.0, n_points_per_edge), 6:
    cylindrical_to_rectangular_coordinates(outer_radius, 
    outer_facet_centroid+np.array([0.0, 0.0, barrier_thickness]), 135.0, 
    225.0, n_points_per_edge)})

    # Builds the left quarter of the thickness of the lateral wall
    
    corner_points_2 = np.einsum('ij,kj->ki', 
    tridimensional_rotation_tensor(np.array([0.0, 0.0, 270.0*(np.pi/180)]
    )), corner_points)

    geometric_data = prisms.hexahedron_from_corners(corner_points_2, 
    transfinite_directions = [circumferential_transfinite, 
    wall_radial_transfinite, barrier_thickness_transfinite], 
    geometric_data=geometric_data, explicit_volume_physical_group_name=
    "solid", explicit_surface_physical_group_name=
    explicit_surface_physical_group_name, edges_points={2: 
    cylindrical_to_rectangular_coordinates(outer_radius, 
    outer_facet_centroid, 225.0, 315.0, n_points_per_edge), 6:
    cylindrical_to_rectangular_coordinates(outer_radius, 
    outer_facet_centroid+np.array([0.0, 0.0, barrier_thickness]), 225.0, 
    315.0, n_points_per_edge)})

    # Returns the updated geometric_data

    return geometric_data

# Defines a function that transform the cylindrical coordinates in rec-
# tangular coordinates

def cylindrical_to_rectangular_coordinates(radius, centroid, 
initial_angle, final_angle, n_points):
    
    theta = np.linspace(initial_angle*(np.pi/180), final_angle*(np.pi/180
    ), n_points)

    x = radius*np.cos(theta)+centroid[0]

    y = radius*np.sin(theta)+centroid[1]

    z = centroid[2]*np.ones_like(x)

    # Stacks the cartesian coordinates

    return np.column_stack((x, y, z))

# Testing block

if __name__=="__main__":

    # Defines the geometric properties of the muffler

    muffler_length = 0.10

    inlet_radius = 0.010
    
    outlet_radius = 0.010
    
    outer_radius = 0.050

    inner_hole_radius = 0.020 
    
    wall_thickness = 0.002 
    
    barrier_thickness = 0.002
    
    number_of_barriers = 3 
    
    mesh_file_name = get_parent_path_of_file()+"//muffler"

    generate_muffler_geometry(inlet_radius, outlet_radius, outer_radius, 
    inner_hole_radius, wall_thickness, barrier_thickness, muffler_length,
    number_of_barriers, mesh_file_name)