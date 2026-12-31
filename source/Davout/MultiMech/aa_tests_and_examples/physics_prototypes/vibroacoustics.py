# Routine to test Vorwerk's formulation of third medium contact

from dolfin import *

import ufl_legacy as ufl

import numpy as np

from .....Davout.PythonicUtilities.path_tools import get_parent_path_of_file

from .....Davout.MultiMech.constitutive_models.hyperelasticity.infinitesimal_elasticity import LinearIsotropicElastic

from .....Davout.MultiMech.tool_box import functional_tools

from .....Davout.MultiMech.tool_box import variational_tools

from .....Davout.MultiMech.tool_box.mesh_handling_tools import read_mshMesh

from .....Davout.MultiMech.tool_box.newton_raphson_tools import NewtonRaphson

from .....Davout.MultiMech.tool_box.read_write_tools import write_field_to_xdmf

from .muffler import generate_muffler_geometry

# Sets the solid material parameters

young_modulus = 120E9

poisson_ratio = 0.4

# Sets the air material parameters

air_bulk_modulus = 1E6

# Sets the measurements of the muffer in meters

muffler_length = 0.10

inlet_radius = 0.010

outlet_radius = 0.010

outer_radius = 0.050

inner_hole_radius = 0.020 

wall_thickness = 0.002 

barrier_thickness = 0.002

number_of_barriers = 3 

mesh_file_name = get_parent_path_of_file()+"//muffler"

# Generates the mesh of the indenter onto a plate

generate_muffler_geometry(inlet_radius, outlet_radius, outer_radius, 
inner_hole_radius, wall_thickness, barrier_thickness, muffler_length,
number_of_barriers, mesh_file_name, verbose=False)

# Reads the mesh

mesh_data_class = read_mshMesh(mesh_file_name)

# Sets the constitutive model of the solid 

constitutive_models = {}

constitutive_models["solid"] = LinearIsotropicElastic({"E": 
young_modulus, "nu": poisson_ratio})

# Checks the constitutive models

for constitutive_model in constitutive_models.values():

    constitutive_model.check_model({})

# Sets the function space

functional_data_class = functional_tools.construct_monolithicFunctionSpace(
{"Displacement": {"field type": "vector", "interpolation function": "C"+
"G", "polynomial degree": 2, "subdomain": "solid"}, "acoustic potential": 
{"field type": "scalar", "interpolation function": "CG", "polynomial d"+
"egree": 1, "subdomain": "fluid"}}, mesh_data_class)

# Dirichlet boundary conditions

(bc, dirichlet_loads, functional_data_class, elements_dictionary, 
variational_form, post_processes, post_processesSubmesh, solution_name) = (
functional_tools.construct_DirichletBCs({"bottom": {"BC case": 
"FixedSupportDirichletBC", "sub_fieldsToApplyBC": "Displacement"}}, 
functional_data_class, mesh_data_class))

# Gets the variational form of the inner work

internal_work = 0.0

for physical_group, constitutive_model in constitutive_models.items():

    print("\nUpdates the constitutive model at '"+str(physical_group)+
    "'")

    # Gets the Cauchy stress tensor from the linear elastic constitutive
    # relation and gets the variational of the internal work

    sigma = constitutive_model.cauchy_stress(
    functional_data_class.solution_fields["Displacement"])

    internal_work += (inner(sigma, sym(grad(
    functional_data_class.variation_fields["Displacement"])))*
    mesh_data_class.dx(mesh_data_class.domain_physicalGroupsNameToTag[
    physical_group]))

"""# Adds the contribution of the linearization of the constraint between
# the deformation gradient and the field theta with respect to the vari-
# ation of the displacement field

internal_work_displacement += p_theta_constant*inner(F-functional_data_class.solution_fields[
"Theta"], grad(functional_data_class.variation_fields["Displacement"])
)*mesh_data_class.dx(mesh_data_class.domain_physicalGroupsNameToTag[
"third medium"])

# Gets the contribution of the variations of the regularization on the
# gradient of the auxiliary field theta

internal_work_theta = alpha_r_constant*inner(grad(functional_data_class.solution_fields[
"Theta"]), grad(functional_data_class.variation_fields["Theta"])
)*mesh_data_class.dx(mesh_data_class.domain_physicalGroupsNameToTag[
"third medium"])

# Adds the contribution of the variations of the constraint on the equa-
# lity constraint between the deformation gradient and the auxiliary 
# field theta with respect to the variation of the theta field

internal_work_theta += p_theta_constant*inner(functional_data_class.solution_fields[
"Theta"]-F, functional_data_class.variation_fields["Theta"]
)*mesh_data_class.dx(mesh_data_class.domain_physicalGroupsNameToTag[
"third medium"])

# Defines a function to update the variational form

verbose = True

def variational_form_update_function(pseudo_time, 
flag_newton_raphson_iteration, verbose=verbose):

    # Update the load class

    local_verbose = not flag_newton_raphson_iteration
    
    dirichlet_loads[0].update_load(pseudo_time, verbose=local_verbose)

# Defines a class to perform post-processes. In this case, simply sa-
# ving the output field

class PostProcesses:

    def __init__(self, visualization_copy):

        self.xdmf_file = None

        self.visualization_copy_file = None

        self.visualization_copy = visualization_copy

    def __call__(self, pseudo_time, time_step):

        # Saves this pseudo-time step in a xdmf file

        if self.visualization_copy:

            self.xdmf_file, self.visualization_copy_file = write_field_to_xdmf(
            functional_data_class, explicit_file_name=
            get_parent_path_of_file()+"//displacement_vorwerk_third_me"+
            "dium.xdmf", file=self.xdmf_file, time=pseudo_time, 
            time_step=time_step, visualization_copy=
            self.visualization_copy, visualization_copy_file=
            self.visualization_copy_file, flag_read_copy=True, 
            close_file=False, field_name="Displacement")

        else:

            self.xdmf_file = write_field_to_xdmf(functional_data_class, 
            explicit_file_name=get_parent_path_of_file()+"//displaceme"+
            "nt_vorwerk_third_medium.xdmf", file=self.xdmf_file, time=
            pseudo_time, time_step=time_step, field_name="Displacement")

post_processes = PostProcesses(True)
    
# Sets the Newton-Raphson solver

newton_raphson_class = NewtonRaphson(pseudotime_points=pseudotime_points, 
variational_form=[internal_work_displacement, internal_work_theta], 
functional_data_class=functional_data_class, boundary_conditions_list=bc, 
variational_form_update_function=variational_form_update_function, 
post_processing_function=post_processes, use_custom_newton=True, 
inspect_tangent_matrix=False)

# Calls the loading procedure

newton_raphson_class()"""