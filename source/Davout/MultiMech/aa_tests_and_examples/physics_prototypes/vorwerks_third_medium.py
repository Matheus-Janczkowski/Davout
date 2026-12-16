# Routine to test Vorwerk's formulation of third medium contact

from dolfin import *

import ufl_legacy as ufl

import numpy as np

from .....Davout.PythonicUtilities.path_tools import get_parent_path_of_file

from .....Davout.MultiMech.constitutive_models.hyperelasticity.isotropic_hyperelasticity import NeoHookean

from .....Davout.MultiMech.tool_box import functional_tools

from .....Davout.MultiMech.tool_box import variational_tools

from .....Davout.MultiMech.tool_box.mesh_handling_tools import read_mshMesh

from .....Davout.MultiMech.tool_box.newton_raphson_tools import NewtonRaphson

from .....Davout.MultiMech.tool_box.read_write_tools import write_field_to_xdmf

from .indenter_mesh import generate_mesh

# Sets the maximum prescribed displacement

maximum_load_fraction_of_gap = -1.95

# Sets the time points

contact_time_point = (-1.0/maximum_load_fraction_of_gap)

pseudotime_points = [np.linspace(0.0, contact_time_point-1E-3, 20), 
np.linspace(contact_time_point, 1.0, 50)]

pseudotime_points = np.concatenate(pseudotime_points)

# Sets the third medium parameters

gamma = 1E-2

alpha_r = 1.0

p_theta = 1.0

E_third_medium = 1E6

nu_third_medium = 0.3

mu_third_medium = E_third_medium/(2*(1+nu_third_medium))

K_third_medium = E_third_medium/(3.0-(6.0*nu_third_medium))

# Sets the sizes of the plate

L_plate = 10.0

W_plate = 10.0

H_plate = 0.5

# Sets the sizes of the indenter

L_indenter = 4.0

W_indenter = 4.0

H_indenter = 0.5

# Sets the gap height

gap_height = 1.0

# Sets the transfinite number of divisions of the third medium

transfinite_third_medium_z = 3

transfinite_third_medium_x = 3

transfinite_third_medium_y = 3

# Sets the transfinite number of divisions of the solid plate

transfinite_plate_z = 3

transfinite_plate_x = 3 

transfinite_plate_y = 4

# Sets the name of the mesh

mesh_file_name = get_parent_path_of_file()+"//indenter_mesh"

# Generates the mesh of the indenter onto a plate

generate_mesh(L_plate, W_plate, H_plate, L_indenter, W_indenter, 
H_indenter, gap_height, transfinite_third_medium_z, 
transfinite_third_medium_x, transfinite_third_medium_y, mesh_file_name,
transfinite_plate_z, transfinite_plate_x, transfinite_plate_y, None, 
None, None, include_extra_drittes=True, verbose=False)

# Reads the mesh

mesh_data_class = read_mshMesh(mesh_file_name)

# Sets the constitutive model of the solid plate

E = 1E6

poisson = 0.3

constitutive_models = {}

constitutive_models["plate"] = NeoHookean({"E": E, "nu": poisson})

constitutive_models["indenter"] = NeoHookean({"E": E, "nu": poisson})

# Checks the constitutive models

for constitutive_model in constitutive_models.values():

    constitutive_model.check_model({})

# Sets the function space

functional_data_class = functional_tools.construct_monolithicFunctionSpace(
{"Displacement": {"field type": "vector", "interpolation function": "C"+
"G", "polynomial degree": 2}, "Theta": {"field type": "tensor", "inter"+
"polation function": "DG", "polynomial degree": 2, "subdomain": "third"+
" medium"}}, mesh_data_class)

# Dirichlet boundary conditions

(bc, dirichlet_loads, functional_data_class, elements_dictionary, 
variational_form, post_processes, post_processesSubmesh, solution_name) = (
functional_tools.construct_DirichletBCs({"front plate": {"BC case": 
"FixedSupportDirichletBC", "sub_fieldsToApplyBC": "Displacement"},
"back plate": {"BC case": "FixedSupportDirichletBC", 
"sub_fieldsToApplyBC": "Displacement"},
"right plate": {"BC case": "FixedSupportDirichletBC", 
"sub_fieldsToApplyBC": "Displacement"},
"left plate": {"BC case": "FixedSupportDirichletBC", 
"sub_fieldsToApplyBC": "Displacement"}, 
"top indenter": {"BC case": "PrescribedDirichletBC", "bc_informationsD"+
"ict": {"load_function": "SurfaceTranslationAndRotation", "translation": 
[0.0, maximum_load_fraction_of_gap*gap_height, 0.0], "in_planeSpinDire"+
"ction": [0.0, 0.0, 0.0], "in_planeSpin": 0.0, "normal_toPlaneSpin": 0.0, 
"parametric_load_curve": "linear", "sub_fieldsToApplyBC": "Displa"+
"cement"}}}, functional_data_class, mesh_data_class))

# Gets the variational form of the inner work

internal_work_displacement = variational_tools.hyperelastic_internalWorkFirstPiola(
"Displacement", functional_data_class, constitutive_models, 
mesh_data_class)

# Adds the contribution of the volume constraint

I = Identity(3)

F_variable = variable(grad(functional_data_class.solution_fields["Disp"+
"lacement"])+I)

C = F_variable.T*F_variable

J = det(F_variable)

F = grad(functional_data_class.solution_fields["Displacement"])+I

# Converts the coefficients of the third medium formulation to dolfin
# constant objects to speed up compilation

gamma_constant = Constant(gamma)

alpha_r_constant = Constant(alpha_r)

p_theta_constant = Constant(p_theta)

# Adds the Neo-Hookean contribution of the third medium

phi_vol = 0.5*K_third_medium*(ufl.ln(J)**2)

phi_iso = (0.5*mu_third_medium*(((J**(-2.0/3.0))*ufl.tr(C))-3.0))

phi = gamma_constant*(phi_iso+phi_vol)

P = diff(phi, F_variable)

internal_work_displacement += inner(P, grad(functional_data_class.variation_fields[
"Displacement"]))*mesh_data_class.dx(
mesh_data_class.domain_physicalGroupsNameToTag["third medium"])

# Adds the contribution of the linearization of the constraint between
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

newton_raphson_class()