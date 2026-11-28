# Routine to generate an interchangeble mesh both for thrird medium
# contact and for notch-based crack propagation.
#
# Mesh made by Bianca Grahl Reyes in 2026

import h5py

import numpy as np

from .....Davout.CuboidGmsh.solids import cuboid_prisms as prisms

from .....Davout.CuboidGmsh.tool_box import meshing_tools as tools

from .....Davout.PythonicUtilities.path_tools import get_parent_path_of_file

# Defines a function to generate the mesh from a set of geometrical pa-
# rametres. Lp is the length of the plate, Wp is the width of the plate, Hp is
# the height of the indenter, Lb is the lenght of the cube, Wi is the width of the
#cube, and Hi is the height of the cube. C is the height of the third medium.

def generate_mesh(Lp, Wp, Hp, Lb, Wi, Hi, C,
    transfinite_m_z, transfinite_m_x, transfinite_m_y, mesh_file_name,
    transfinite_s_z, transfinite_s_x, transfinite_s_y, bias_x, bias_y,
    bias_z, include_extra_drittes=True, verbose=True):

    # Defines the surfaces and volumes regions names for imposition of
    # boundary conditions and integration of constitutive models

    surfaces_regions_names = ["top indenter", "front plate", "front_dr"+
    "ittes", "back plate", "back_drittes", "bottom plate", "right plat"+
    "e", "right_drittes", "left plate", "left_drittes"]

    volumes_regions_names = ["third medium", "plate", "indenter"]

    # Initializes the mesh 

    geometric_data = tools.gmsh_initialization(surface_regionsNames= 
    surfaces_regions_names, volume_regionsNames=volumes_regions_names)

    ####################################################################
    #                       Plate corner points                        #
    ####################################################################

    # Creates the region 1 of the plate
    
        # Sets the corner points
    
    corner_points = np.array([[0.0, 0.0, 0.0], [(Lp-Lb)/2, 0.0, 0.0],
        [(Lp-Lb)/2, 0.0, (Wp-Wi)/2], [0.0, 0.0, (Wp-Wi)/2],
        [0.0, Hp, 0.0], [(Lp-Lb)/2, Hp, 0.0],
        [(Lp-Lb)/2, Hp, (Wp-Wi)/2], [0.0, Hp, (Wp-Wi)/2]])
    
        # Generates this cuboid
    
    geometric_data = prisms.hexahedron_from_corners(corner_points, 
        transfinite_directions = [transfinite_s_z, transfinite_s_x, 
        transfinite_s_y], geometric_data=geometric_data,  
        explicit_volume_physical_group_name = "plate", 
        explicit_surface_physical_group_name = {5: "back plate", 2:"right plate", 1: "bottom plate"})

    # Creates the region 2 of the plate
    
        # Sets the corner points
    
    corner_points = np.array([[(Lp-Lb)/2, 0.0, 0.0], [(Lp+Lb)/2, 0.0, 0.0],
    [(Lp+Lb)/2, 0.0, (Wp-Wi)/2], [(Lp-Lb)/2, 0.0, (Wp-Wi)/2],
    [(Lp-Lb)/2, Hp, 0.0], [(Lp+Lb)/2, Hp, 0.0],
    [(Lp+Lb)/2, Hp, (Wp-Wi)/2], [(Lp-Lb)/2, Hp, (Wp-Wi)/2]])
    
        # Generates this cuboid
    
    geometric_data = prisms.hexahedron_from_corners(corner_points, 
        transfinite_directions = [transfinite_s_z, transfinite_s_x, 
        transfinite_s_y], geometric_data=geometric_data,  
        explicit_volume_physical_group_name = "plate", 
        explicit_surface_physical_group_name = {2: "right plate", 1: "bottom plate"})

    # Creates the region 3 of the plate
    
        # Sets the corner points
    
    corner_points = np.array([[(Lp+Lb)/2, 0.0, 0.0], [Lp, 0.0, 0.0],
    [Lp, 0.0, (Wp-Wi)/2], [(Lp+Lb)/2, 0.0, (Wp-Wi)/2],
    [(Lp+Lb)/2, Hp, 0.0], [Lp, Hp, 0.0],
    [Lp, Hp, (Wp-Wi)/2], [(Lp+Lb)/2, Hp, (Wp-Wi)/2]])
    
        # Generates this cuboid
    
    geometric_data = prisms.hexahedron_from_corners(corner_points, 
        transfinite_directions = [transfinite_s_z, transfinite_s_x, 
        transfinite_s_y], geometric_data=geometric_data,  
        explicit_volume_physical_group_name = "plate", 
        explicit_surface_physical_group_name = {2: "right plate", 3:"front plate", 1: "bottom plate"})

    # Creates the region 4 of the plate
    
        # Sets the corner points
    
    corner_points = np.array([[0.0, 0.0, (Wp-Wi)/2], [(Lp-Lb)/2, 0.0, (Wp-Wi)/2],
        [(Lp-Lb)/2, 0.0, (Wp+Wi)/2], [0.0, 0.0, (Wp+Wi)/2],
        [0.0, Hp, (Wp-Wi)/2], [(Lp-Lb)/2, Hp, (Wp-Wi)/2],
        [(Lp-Lb)/2, Hp, (Wp+Wi)/2], [0.0, Hp, (Wp+Wi)/2]])
    
        # Generates this cuboid
    
    geometric_data = prisms.hexahedron_from_corners(corner_points, 
        transfinite_directions = [transfinite_s_z, transfinite_s_x, 
        transfinite_s_y], geometric_data=geometric_data,  
        explicit_volume_physical_group_name = "plate", 
        explicit_surface_physical_group_name = {5: "back plate", 1: "bottom plate"})

    # Creates the region 5 of the plate
    
        # Sets the corner points
    
    corner_points = np.array([[(Lp-Lb)/2, 0.0, (Wp-Wi)/2], [(Lp+Lb)/2, 0.0, (Wp-Wi)/2],
    [(Lp+Lb)/2, 0.0, (Wp+Wi)/2], [(Lp-Lb)/2, 0.0, (Wp+Wi)/2],
    [(Lp-Lb)/2, Hp, (Wp-Wi)/2], [(Lp+Lb)/2, Hp, (Wp-Wi)/2],
    [(Lp+Lb)/2, Hp, (Wp+Wi)/2], [(Lp-Lb)/2, Hp, (Wp+Wi)/2]])
    
        # Generates this cuboid
    
    geometric_data = prisms.hexahedron_from_corners(corner_points, 
        transfinite_directions = [transfinite_s_z, transfinite_s_x, 
        transfinite_s_y], geometric_data=geometric_data,  
        explicit_volume_physical_group_name = "plate", 
        explicit_surface_physical_group_name = {1: "bottom plate"})

    # Creates the region 6 of the plate
        
            # Sets the corner points
        
    corner_points = np.array([[(Lp+Lb)/2, 0.0, (Wp-Wi)/2], [Lp, 0.0, (Wp-Wi)/2],
        [Lp, 0.0, (Wp+Wi)/2], [(Lp+Lb)/2, 0.0, (Wp+Wi)/2],
        [(Lp+Lb)/2, Hp, (Wp-Wi)/2], [Lp, Hp, (Wp-Wi)/2],
        [Lp, Hp, (Wp+Wi)/2], [(Lp+Lb)/2, Hp, (Wp+Wi)/2]])
        
            # Generates this cuboid
        
    geometric_data = prisms.hexahedron_from_corners(corner_points, 
        transfinite_directions = [transfinite_s_z, transfinite_s_x, 
        transfinite_s_y], geometric_data=geometric_data,  
        explicit_volume_physical_group_name = "plate", 
        explicit_surface_physical_group_name = {3:"front plate", 1: "bottom plate"})

    # Creates the region 7 of the plate
    
        # Sets the corner points
    
    corner_points = np.array([[0.0, 0.0, (Wp+Wi)/2], [(Lp-Lb)/2, 0.0, (Wp+Wi)/2],
        [(Lp-Lb)/2, 0.0, Wp], [0.0, 0.0, Wp],
        [0.0, Hp, (Wp+Wi)/2], [(Lp-Lb)/2, Hp, (Wp+Wi)/2],
        [(Lp-Lb)/2, Hp, Wp], [0.0, Hp, Wp]])

        # Generates this cuboid
    
    geometric_data = prisms.hexahedron_from_corners(corner_points, 
        transfinite_directions = [transfinite_s_z, transfinite_s_x, 
        transfinite_s_y], geometric_data=geometric_data,  
        explicit_volume_physical_group_name = "plate", 
        explicit_surface_physical_group_name = {5: "back plate", 4:"left plate", 1: "bottom plate"})

    # Creates the region 8 of the plate
    
        # Sets the corner points
    
    corner_points = np.array([[(Lp-Lb)/2, 0.0, (Wp+Wi)/2], [(Lp+Lb)/2, 0.0, (Wp+Wi)/2],
    [(Lp+Lb)/2, 0.0, Wp], [(Lp-Lb)/2, 0.0, Wp],
    [(Lp-Lb)/2, Hp, (Wp+Wi)/2], [(Lp+Lb)/2, Hp, (Wp+Wi)/2],
    [(Lp+Lb)/2, Hp, Wp], [(Lp-Lb)/2, Hp, Wp]])
    
        # Generates this cuboid
    
    geometric_data = prisms.hexahedron_from_corners(corner_points, 
        transfinite_directions = [transfinite_s_z, transfinite_s_x, 
        transfinite_s_y], geometric_data=geometric_data,  
        explicit_volume_physical_group_name = "plate", 
        explicit_surface_physical_group_name = {4:"left plate", 1: "bottom plate"})

    # Creates the region 9 of the plate
        
            # Sets the corner points
        
    corner_points = np.array([[(Lp+Lb)/2, 0.0, (Wp+Wi)/2], [Lp, 0.0, (Wp+Wi)/2],
        [Lp, 0.0, Wp], [(Lp+Lb)/2, 0.0, Wp],
        [(Lp+Lb)/2, Hp, (Wp+Wi)/2], [Lp, Hp, (Wp+Wi)/2],
        [Lp, Hp, Wp], [(Lp+Lb)/2, Hp, Wp]])
        
            # Generates this cuboid
        
    geometric_data = prisms.hexahedron_from_corners(corner_points, 
        transfinite_directions = [transfinite_s_z, transfinite_s_x, 
        transfinite_s_y], geometric_data=geometric_data,  
        explicit_volume_physical_group_name = "plate", 
        explicit_surface_physical_group_name = {4:"left plate",3:"front plate", 1: "bottom plate"})

    ####################################################################
    #                   Third medium corner points                     #
    ####################################################################

    # Creates the region 1 of the third medium

        # Sets the corner points

    corner_points = np.array([[0.0, Hp, 0.0], [(Lp-Lb)/2, Hp, 0.0],
        [(Lp-Lb)/2, Hp, (Wp-Wi)/2], [0.0, Hp, (Wp-Wi)/2],
        [0.0, C+Hp, 0.0], [(Lp-Lb)/2, C+Hp, 0.0],
        [(Lp-Lb)/2, C+Hp, (Wp-Wi)/2], [0.0, C+Hp, (Wp-Wi)/2]])

        # Generates this cuboid

    if include_extra_drittes:

        geometric_data = prisms.hexahedron_from_corners(corner_points, 
        transfinite_directions = [transfinite_m_z, transfinite_m_x, 
        transfinite_m_y], geometric_data=geometric_data,  
        explicit_volume_physical_group_name = "third medium", 
        explicit_surface_physical_group_name = {5: "back_drittes", 2:"right_drittes"})

    # Creates the region 2 of the third medium

        # Sets the corner points

    corner_points = np.array([[(Lp-Lb)/2, Hp, 0.0], [(Lp+Lb)/2, Hp, 0.0],
        [(Lp+Lb)/2, Hp, (Wp-Wi)/2], [(Lp-Lb)/2, Hp, (Wp-Wi)/2],
        [(Lp-Lb)/2, C+Hp, 0.0], [(Lp+Lb)/2, C+Hp, 0.0],
        [(Lp+Lb)/2, C+Hp, (Wp-Wi)/2], [(Lp-Lb)/2, C+Hp, (Wp-Wi)/2]])

        # Generates this cuboid

    if include_extra_drittes:

        geometric_data = prisms.hexahedron_from_corners(corner_points, 
        transfinite_directions = [transfinite_m_z, transfinite_m_x, 
        transfinite_m_y], geometric_data=geometric_data,  
        explicit_volume_physical_group_name = "third medium", 
        explicit_surface_physical_group_name = {2: "right_drittes"})

    # Creates the region 3 of the third medium

        # Sets the corner points

    corner_points = np.array([[(Lp+Lb)/2, Hp, 0.0], [Lp, Hp, 0.0],
        [Lp, Hp, (Wp-Wi)/2], [(Lp+Lb)/2, Hp, (Wp-Wi)/2],
        [(Lp+Lb)/2, C+Hp, 0.0], [Lp, C+Hp, 0.0],
        [Lp, C+Hp, (Wp-Wi)/2], [(Lp+Lb)/2, C+Hp, (Wp-Wi)/2]])

        # Generates this cuboid

    if include_extra_drittes:

        geometric_data = prisms.hexahedron_from_corners(corner_points, 
        transfinite_directions = [transfinite_m_z, transfinite_m_x, 
        transfinite_m_y], geometric_data=geometric_data,  
        explicit_volume_physical_group_name = "third medium", 
        explicit_surface_physical_group_name = {2: "right_drittes", 3:"front_drittes"})

    # Creates the region 4 of the third medium

        # Sets the corner points

    corner_points = np.array([[0.0, Hp, (Wp-Wi)/2], [(Lp-Lb)/2, Hp, (Wp-Wi)/2],
        [(Lp-Lb)/2, Hp, (Wp+Wi)/2], [0.0, Hp, (Wp+Wi)/2],
        [0.0, C+Hp, (Wp-Wi)/2], [(Lp-Lb)/2, C+Hp, (Wp-Wi)/2],
        [(Lp-Lb)/2, C+Hp, (Wp+Wi)/2], [0.0, C+Hp, (Wp+Wi)/2]])

        # Generates this cuboid

    if include_extra_drittes:

        geometric_data = prisms.hexahedron_from_corners(corner_points, 
        transfinite_directions = [transfinite_m_z, transfinite_m_x, 
        transfinite_m_y], geometric_data=geometric_data,  
        explicit_volume_physical_group_name = "third medium", 
        explicit_surface_physical_group_name = {5: "back_drittes"})

    # Creates the region 5 of the third medium

        # Sets the corner points

    corner_points = np.array([[(Lp-Lb)/2, Hp, (Wp-Wi)/2], [(Lp+Lb)/2, Hp, (Wp-Wi)/2],
        [(Lp+Lb)/2, Hp, (Wp+Wi)/2], [(Lp-Lb)/2, Hp, (Wp+Wi)/2],
        [(Lp-Lb)/2, C+Hp, (Wp-Wi)/2], [(Lp+Lb)/2, C+Hp, (Wp-Wi)/2],
        [(Lp+Lb)/2, C+Hp, (Wp+Wi)/2], [(Lp-Lb)/2, C+Hp, (Wp+Wi)/2]])

        # Generates this cuboid

    geometric_data = prisms.hexahedron_from_corners(corner_points, 
        transfinite_directions = [transfinite_m_z, transfinite_m_x, 
        transfinite_m_y], geometric_data=geometric_data,  
        explicit_volume_physical_group_name = "third medium", 
        explicit_surface_physical_group_name = {})

    # Creates the region 6 of the third medium

            # Sets the corner points

    corner_points = np.array([[(Lp+Lb)/2, Hp, (Wp-Wi)/2], [Lp, Hp, (Wp-Wi)/2],
        [Lp, Hp, (Wp+Wi)/2], [(Lp+Lb)/2, Hp, (Wp+Wi)/2],
        [(Lp+Lb)/2, C+Hp, (Wp-Wi)/2], [Lp, C+Hp, (Wp-Wi)/2],
        [Lp, C+Hp, (Wp+Wi)/2], [(Lp+Lb)/2, C+Hp, (Wp+Wi)/2]])

            # Generates this cuboid
        
    if include_extra_drittes:
        geometric_data = prisms.hexahedron_from_corners(corner_points, 
        transfinite_directions = [transfinite_m_z, transfinite_m_x, 
        transfinite_m_y], geometric_data=geometric_data,  
        explicit_volume_physical_group_name = "third medium", 
        explicit_surface_physical_group_name = {3:"front_drittes"})

    # Creates the region 7 of the third medium

        # Sets the corner points

    corner_points = np.array([[0.0, Hp, (Wp+Wi)/2], [(Lp-Lb)/2, Hp, (Wp+Wi)/2],
        [(Lp-Lb)/2, Hp, Wp], [0.0, Hp, Wp],
        [0.0, C+Hp, (Wp+Wi)/2], [(Lp-Lb)/2, C+Hp, (Wp+Wi)/2],
        [(Lp-Lb)/2, C+Hp, Wp], [0.0, C+Hp, Wp]])

        # Generates this cuboid

    if include_extra_drittes:

        geometric_data = prisms.hexahedron_from_corners(corner_points, 
        transfinite_directions = [transfinite_m_z, transfinite_m_x, 
        transfinite_m_y], geometric_data=geometric_data,  
        explicit_volume_physical_group_name = "third medium", 
        explicit_surface_physical_group_name = {5: "back_drittes", 4:"left_drittes"})

    # Creates the region 8 of the third medium

        # Sets the corner points

    corner_points = np.array([[(Lp-Lb)/2, Hp, (Wp+Wi)/2], [(Lp+Lb)/2, Hp, (Wp+Wi)/2],
        [(Lp+Lb)/2, Hp, Wp], [(Lp-Lb)/2, Hp, Wp],
        [(Lp-Lb)/2, C+Hp, (Wp+Wi)/2], [(Lp+Lb)/2, C+Hp, (Wp+Wi)/2],
        [(Lp+Lb)/2, C+Hp, Wp], [(Lp-Lb)/2, C+Hp, Wp]])

        # Generates this cuboid

    if include_extra_drittes:

        geometric_data = prisms.hexahedron_from_corners(corner_points, 
        transfinite_directions = [transfinite_m_z, transfinite_m_x, 
        transfinite_m_y], geometric_data=geometric_data,  
        explicit_volume_physical_group_name = "third medium", 
        explicit_surface_physical_group_name = {4:"left_drittes"})

    # Creates the region 9 of the third medium

            # Sets the corner points

    corner_points = np.array([[(Lp+Lb)/2, Hp, (Wp+Wi)/2], [Lp, Hp, (Wp+Wi)/2],
        [Lp, Hp, Wp], [(Lp+Lb)/2, Hp, Wp],
        [(Lp+Lb)/2, C+Hp, (Wp+Wi)/2], [Lp, C+Hp, (Wp+Wi)/2],
        [Lp, C+Hp, Wp], [(Lp+Lb)/2, C+Hp, Wp]])

            # Generates this cuboid
        
    if include_extra_drittes:

        geometric_data = prisms.hexahedron_from_corners(corner_points, 
        transfinite_directions = [transfinite_m_z, transfinite_m_x, 
        transfinite_m_y], geometric_data=geometric_data,  
        explicit_volume_physical_group_name = "third medium", 
        explicit_surface_physical_group_name = {4:"left_drittes",3:"front_drittes"})

    ####################################################################
    #                   Cube corner points                     #
    ####################################################################

    # Creates the cube

        # Sets the corner points

    corner_points = np.array([[(Lp-Lb)/2, C+Hp, (Wp-Wi)/2], [(Lp+Lb)/2, C+Hp, (Wp-Wi)/2],
        [(Lp+Lb)/2, C+Hp, (Wp+Wi)/2], [(Lp-Lb)/2, C+Hp, (Wp+Wi)/2], [(Lp-Lb)/2, C+Hp+Hi,
         (Wp-Wi)/2], [(Lp+Lb)/2, C+Hp+Hi, (Wp-Wi)/2], [(Lp+Lb)/2, C+Hp+Hi, (Wp+Wi)/2], 
         [(Lp-Lb)/2, C+Hp+Hi, (Wp+Wi)/2]])

        # Generates this cuboid

    geometric_data = prisms.hexahedron_from_corners(corner_points, 
        transfinite_directions = [transfinite_s_z, transfinite_s_x, 
        transfinite_s_y], geometric_data=geometric_data,  
        explicit_volume_physical_group_name = "indenter", 
        explicit_surface_physical_group_name = {6:"top indenter"})

    ####################################################################
    #                          Mesh generation                         #
    ####################################################################
    
    tools.gmsh_finalize(geometric_data=geometric_data, file_name=
    mesh_file_name, file_directory="", verbose=verbose)

# Testing block

if __name__ == "__main__":

    # Example parameters for the mesh generation

    Lp = 30.0

    Wp = 30.0
    
    Hp = 3.0
    
    Lb = 10.0
    
    Wi = 10.0
        
    Hi = 3.0

    C = 2.0
    
    # Sets the number of elements of each direction in the solid

    transfinite_s_z = 2

    transfinite_s_x = 3

    transfinite_s_y = 4

    # Sets the number of elements of each direction in the third medium

    transfinite_m_z = 3
    
    transfinite_m_x = 3

    transfinite_m_y = 2

    # Sets the bias factors. When the bias is 1.0, nothing happens and
    # the finite elements are uniformly distributed

    bias_x = 1.1

    bias_y = 1.2

    bias_z = 1.0

    # Defines the name of the mesh and appends the whole path to it.
    # Uses a function from Davout to automatically retrieve the path to
    # this file (notch_mesh.py)

    mesh_file_name = get_parent_path_of_file()+"//indenter_mesh"

    #sets a flag to add ot not the extra elements of the third medium

    include_extra_drittes = True

    # Calls the mesh generation function 

    generate_mesh(Lp, Wp, Hp, Lb, Wi, Hi, C,
    transfinite_m_z, transfinite_m_x, transfinite_m_y, mesh_file_name,
    transfinite_s_z, transfinite_s_x, transfinite_s_y, bias_x, bias_y,
    bias_z, include_extra_drittes=True, verbose=True)