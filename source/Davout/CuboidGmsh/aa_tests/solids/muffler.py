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
inner_hole_radius, wall_thickness, barrier_thickness, 
distance_between_barriers, number_of_barriers, mesh_file_name, 
inner_cube_size_ratio=0.6, n_points_per_edge=100, circumferential_transfinite=5, 
barrier_thickness_transfinite=2, inner_radial_transfinite=3, 
cavity_radial_transfinite=5,
bias_radial=1.0, bias_x=1.0, bias_y=1.0, bias_z=1.0, p_exponent=2.0, 
mapping_matrix=np.eye(3), centroid_position=np.zeros(3), verbose=True): 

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

    # Sets the names of the physical regions

    surfaces_regions_names = ["bottom", "front", "inlet", "outlet", 
    "outerwall", "vibroacoustic interface"]

    volumes_regions_names = ["solid", "fluid"]

    # Initializes the RVE mesh

    geometric_data = tools.gmsh_initialization(surface_regionsNames=
    surfaces_regions_names, volume_regionsNames=volumes_regions_names)

    ####################################################################
    #                 Cuboid (00-01-02-03|04-05-06-07)                 #
    ####################################################################

    # Creates the inlet barrier

    barrier_wall(inlet_radius, maximum_cavity_radius, outer_radius,
    barrier_thickness, inner_cube_side_semilength, centroid_position,
    geometric_data, circumferential_transfinite, 
    inner_radial_transfinite, cavity_radial_transfinite, 
    barrier_thickness_transfinite, n_points_per_edge, inlet_flag=True)

    ####################################################################
    #                 Cuboid (01-08-09-02|05-11-12-06)                 #
    ####################################################################

    """# Creates the points for the lines of this cuboid

    line_points_09_08 = linear_interpolation_in_spherical_coordinates(
    9, 8, vertices_spherical_coordinates, n_points_per_edge, p_exponent,
    mapping_matrix, centroid_position)

    line_points_08_11 = linear_interpolation_in_spherical_coordinates(
    8, 11, vertices_spherical_coordinates, n_points_per_edge, p_exponent,
    mapping_matrix, centroid_position)

    line_points_09_12 = linear_interpolation_in_spherical_coordinates(
    9, 12, vertices_spherical_coordinates, n_points_per_edge, p_exponent,
    mapping_matrix, centroid_position)

    # For these lines, calculates phi as a function of theta to get the
    # intersection of the plane -x+z=0 with the sphere

    line_points_12_11 = linear_interpolation_in_spherical_coordinates(
    12, 11, vertices_spherical_coordinates, n_points_per_edge, 
    p_exponent, mapping_matrix, centroid_position, 
    function_to_get_phi_from_theta=lambda theta: np.arctan(np.cos(theta
    )))

    # Generates this cuboid

    geometric_data = prisms.hexahedron_from_corners(get_corner_points(
    1, 8, 9, 2, 5, 11, 12, 6, vertices_cartesian_coordinates), 
    transfinite_directions = [transfinite_y, transfinite_radial, 
    transfinite_z], geometric_data = geometric_data, 
    edges_points = {2: line_points_09_08, 6: line_points_12_11,
    10: line_points_08_11, 11: line_points_09_12}, 
    explicit_volume_physical_group_name = "volume", 
    explicit_surface_physical_group_name = {3: "front"},
    bias_directions = {"x": -bias_y, "y": bias_radial, "z": bias_z})"""

    ####################################################################
    #                          Mesh generation                         #
    ####################################################################
    
    tools.gmsh_finalize(geometric_data = geometric_data, file_name = 
    mesh_file_name, file_directory="", verbose=verbose)

########################################################################
#                              Utilities                               #
########################################################################

# Defines a function to generate a barrier

def barrier_wall(inner_hole_radius, maximum_cavity_radius, outer_radius,
barrier_thickness, inner_cube_side_semilength, outer_facet_centroid,
geometric_data, circumferential_transfinite, inner_radial_transfinite,
cavity_radial_transfinite, barrier_thickness_transfinite, 
n_points_per_edge, inlet_flag=False, outlet_flag=False):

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
    [inner_hole_radius*half_sqrt_two, -inner_hole_radius*half_sqrt_two, 0.0],
    [inner_hole_radius*half_sqrt_two, inner_hole_radius*half_sqrt_two, 0.0],
    [inner_cube_side_semilength, inner_cube_side_semilength, 0.0],
    [inner_cube_side_semilength, -inner_cube_side_semilength, 
    barrier_thickness],
    [inner_hole_radius*half_sqrt_two, -inner_hole_radius*half_sqrt_two, 
    barrier_thickness],
    [inner_hole_radius*half_sqrt_two, inner_hole_radius*half_sqrt_two, 
    barrier_thickness],
    [inner_cube_side_semilength, inner_cube_side_semilength, 
    barrier_thickness]])

    # Marks the surface of interaction between fluid and solid

    explicit_surface_physical_group_name[3] = "vibroacoustic interface"

    geometric_data = prisms.hexahedron_from_corners(corner_points, 
    transfinite_directions = [circumferential_transfinite, 
    inner_radial_transfinite, barrier_thickness_transfinite], 
    geometric_data=geometric_data, explicit_volume_physical_group_name=
    "fluid", explicit_surface_physical_group_name=
    explicit_surface_physical_group_name, edges_points={2: 
    cylindrical_to_rectangular_coordinates(inner_hole_radius, 
    outer_facet_centroid, -45.0, 45.0, n_points_per_edge), 6:
    cylindrical_to_rectangular_coordinates(inner_hole_radius, 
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
    cylindrical_to_rectangular_coordinates(inner_hole_radius, 
    outer_facet_centroid, 45.0, 135.0, n_points_per_edge), 6:
    cylindrical_to_rectangular_coordinates(inner_hole_radius, 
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
    cylindrical_to_rectangular_coordinates(inner_hole_radius, 
    outer_facet_centroid, 135.0, 225.0, n_points_per_edge), 6:
    cylindrical_to_rectangular_coordinates(inner_hole_radius, 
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
    cylindrical_to_rectangular_coordinates(inner_hole_radius, 
    outer_facet_centroid, 225.0, 315.0, n_points_per_edge), 6:
    cylindrical_to_rectangular_coordinates(inner_hole_radius, 
    outer_facet_centroid+np.array([0.0, 0.0, barrier_thickness]), 225.0, 
    315.0, n_points_per_edge)})

    # Builds the upper quarter of the barrier wall
    
    corner_points = outer_facet_centroid+np.array([
    [inner_hole_radius*half_sqrt_two, -inner_hole_radius*half_sqrt_two, 0.0],
    [maximum_cavity_radius*half_sqrt_two, -(maximum_cavity_radius*
    half_sqrt_two), 0.0],
    [maximum_cavity_radius*half_sqrt_two, (maximum_cavity_radius*
    half_sqrt_two), 0.0],
    [inner_hole_radius*half_sqrt_two, inner_hole_radius*half_sqrt_two, 0.0],
    [inner_hole_radius*half_sqrt_two, -inner_hole_radius*half_sqrt_two, 
    barrier_thickness],
    [maximum_cavity_radius*half_sqrt_two, -(maximum_cavity_radius*
    half_sqrt_two), barrier_thickness],
    [maximum_cavity_radius*half_sqrt_two, (maximum_cavity_radius*
    half_sqrt_two), barrier_thickness],
    [inner_hole_radius*half_sqrt_two, inner_hole_radius*half_sqrt_two,
    barrier_thickness]])

    # Resets the dictionary of surface physical groups

    explicit_surface_physical_group_name = {6: "vibroacoustic interface"}

    geometric_data = prisms.hexahedron_from_corners(corner_points, 
    transfinite_directions = [circumferential_transfinite, 
    cavity_radial_transfinite, barrier_thickness_transfinite], 
    geometric_data=geometric_data, explicit_volume_physical_group_name=
    "solid", explicit_surface_physical_group_name=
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
    "solid", explicit_surface_physical_group_name=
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
    "solid", explicit_surface_physical_group_name=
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
    "solid", explicit_surface_physical_group_name=
    explicit_surface_physical_group_name, edges_points={2: 
    cylindrical_to_rectangular_coordinates(maximum_cavity_radius, 
    outer_facet_centroid, 225.0, 315.0, n_points_per_edge), 6:
    cylindrical_to_rectangular_coordinates(maximum_cavity_radius, 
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

# Defines a function that generates a numpy array of shape (n_points,3)
# such that each column is a linear interpolation between two bounds.
# This function receives the start and end points in spherical coordinates
# and automatically interpolate them

def linear_interpolation_in_spherical_coordinates(start_index, end_index,
points_matrix, n_points, p_exponent, mapping_matrix, centroid_position,
fix_r=None, fix_theta=None, fix_phi=None, function_to_get_phi_from_theta=
None):

    # Recovers the start and end points

    start_point = points_matrix[start_index,:]

    end_point = points_matrix[end_index,:]

    # Gets the lower and upper bounds for each spherical coordinates

    lower_r = start_point[0]

    lower_theta = start_point[1]

    lower_phi = start_point[2]

    upper_r = end_point[0]

    upper_theta = end_point[1]

    upper_phi = end_point[2]

    # If fixed variables are given

    if isinstance(fix_r, list):

        lower_r = deepcopy(fix_r[0])

        upper_r = deepcopy(fix_r[1])

    elif fix_r is not None:

        lower_r = deepcopy(fix_r)

        upper_r = deepcopy(fix_r)

    if isinstance(fix_theta, list):

        lower_theta = deepcopy(fix_theta[0])

        upper_theta = deepcopy(fix_theta[1])
    
    elif fix_theta is not None:

        lower_theta = deepcopy(fix_theta)

        upper_theta = deepcopy(fix_theta)

    if isinstance(fix_phi, list):

        lower_phi = deepcopy(fix_phi[0])

        upper_phi = deepcopy(fix_phi[1])

    elif fix_phi is not None:

        lower_phi = deepcopy(fix_phi)

        upper_phi = deepcopy(fix_phi)

    # Generates the column for each spherical coordinates

    r = np.linspace(lower_r, upper_r, num=n_points)

    theta = np.linspace(lower_theta, upper_theta, num=n_points)

    phi = None

    # If phi is to be obtained as a function from theta

    if function_to_get_phi_from_theta is not None:

        # Applies the given function directly to the vector of theta

        phi = function_to_get_phi_from_theta(theta)

    else:

        phi = np.linspace(lower_phi, upper_phi, num=n_points)

    # Stacks the columns into a matrix. Converts the matrices from sphe-
    # rical to cartesian coordinates

    spherical_matrix = np.column_stack((r, theta, phi))

    return cylindrical_to_rectangular_coordinates(spherical_matrix,
    p_exponent, mapping_matrix, centroid_position)

# Defines a function to get the corner points from the points matrix

def get_corner_points(vertex_1, vertex_2, vertex_3, vertex_4, vertex_5, 
vertex_6, vertex_7, vertex_8, points_matrix):

    # Gets the corners using the given indices

    corner_1 = points_matrix[vertex_1,:]

    corner_2 = points_matrix[vertex_2,:]

    corner_3 = points_matrix[vertex_3,:]

    corner_4 = points_matrix[vertex_4,:]

    corner_5 = points_matrix[vertex_5,:]

    corner_6 = points_matrix[vertex_6,:]

    corner_7 = points_matrix[vertex_7,:]

    corner_8 = points_matrix[vertex_8,:]

    # Returns a single numpy array (8,3)

    corners_matrix = np.row_stack((corner_1, corner_2, corner_3, corner_4, 
    corner_5, corner_6, corner_7, corner_8))

    return corners_matrix

# Testing block

if __name__=="__main__":

    # Defines the geometric properties of the muffler

    inlet_radius = 0.010
    
    outlet_radius = 0.010
    
    outer_radius = 0.050

    inner_hole_radius = 0.020 
    
    wall_thickness = 0.002 
    
    barrier_thickness = 0.002

    distance_between_barriers = 0.010 
    
    number_of_barriers = 3 
    
    mesh_file_name = get_parent_path_of_file()+"//muffler"

    generate_muffler_geometry(inlet_radius, outlet_radius, outer_radius, 
    inner_hole_radius, wall_thickness, barrier_thickness, 
    distance_between_barriers, number_of_barriers, mesh_file_name)