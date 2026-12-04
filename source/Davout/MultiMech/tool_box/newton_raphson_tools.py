# Routine to store methods to perform custom Newton-Raphson procedures

from dolfin import *

import multiphenics

import numpy as np

from ...MultiMech.tool_box.functional_tools import set_nonlinearProblem

from ...PythonicUtilities.dictionary_tools import verify_obligatory_and_optional_keys

from ...PythonicUtilities.programming_tools import TerminalColor

# Defines a class to perform the classical Newton-Raphson procedure

class NewtonRaphson:

    def __init__(self, n_load_steps=None, solver=None, variational_form=
    None, functional_data_class=None, boundary_conditions_list=None,
    solver_parameters=None, variational_form_update_function=None,
    post_processing_function=None, use_custom_newton=False,
    variational_form_for_differentiation=None, inspect_tangent_matrix=
    False, pseudotime_points=None):

        self.pseudotime_points = pseudotime_points

        # Checks if the number of load steps can be retrieved from the 
        # pseudo time stpes

        if self.pseudotime_points is not None:

            if isinstance(self.pseudotime_points, list):

                self.n_load_steps = len(self.pseudotime_points)

            elif isinstance(self.pseudotime_points, np.ndarray):

                self.n_load_steps = self.pseudotime_points.shape[0]

        # If the pseudotime points were not given, the number of load
        # steps cannot be None

        elif n_load_steps is None:

            raise ValueError("'pseudotime_points' and 'n_load_steps' a"+
            "re None in 'NewtonRaphson' class. One or the other must b"+
            "e given by the user")

        else:

            self.n_load_steps = n_load_steps

        self.variational_form_update_function = (
        variational_form_update_function)

        self.post_processing_function = post_processing_function

        self.inspect_tangent_matrix = inspect_tangent_matrix

        self.flag_multiblock_variational_problem = False

        # Checks whether the multiblock structure can be verified from
        # the functional data class

        if (functional_data_class is not None) and (
        (functional_data_class.flag_fields_restricted_to_subdomains
        ) is not None):

            self.flag_multiblock_variational_problem = (
            functional_data_class.flag_fields_restricted_to_subdomains)

            # In case functional data class indicates a multiblock struc-
            # ture, the variational form must be a list

            if self.flag_multiblock_variational_problem and (((
            variational_form is not None) and (not isinstance(
            variational_form, list))) or ((
            variational_form_for_differentiation is not None) and (
            not isinstance(variational_form_for_differentiation, list)))):

                raise ValueError("'functional_data_class' shows that t"+
                "he problem has a multiblock structure, because some f"+
                "ield is defined in a subdomain of the mesh. In that c"+
                "ase 'variational_form' or 'variational_form_for_diffe"+
                "rentiation' must be lists, where each component is th"+
                "e weak form projected to a single field's test functi"+
                "on")

        # If the variational form is a list, automatically uses the cus-
        # tom Newton-Raphson, since it is a multiphenics implementation

        if ((variational_form is not None) and isinstance(
        variational_form, list)) or ((
        variational_form_for_differentiation is not None) and isinstance(
        variational_form_for_differentiation, list)):

            use_custom_newton = True

            # Updates the flag for multiblock variational problem

            self.flag_multiblock_variational_problem = True

        # Instantiates the class of colors in the terminal

        self.terminal_colors_class = TerminalColor()

        # If no solver parameters were given, just put default values

        if solver_parameters is None:

            solver_parameters = {"newton_relative_tolerance": 1E-4, "n"+
            "ewton_absolute_tolerance": 1E-4, "newton_maximum_iteratio"+
            "ns": 25, "linear_solver": "mumps"}

        # Verifies if the solver was not previously built

        if (solver is None) and (not use_custom_newton):

            # Saves the flag for custom solver as false

            self.use_custom_newton = False

            # Checks if the functional data class, variational form, and
            # the list of boundary conditions was given

            if (variational_form is None) or (functional_data_class is (
            None)) or (boundary_conditions_list is None):

                raise ValueError("'solver' in 'NewtonRaphson' was prov"+
                "ided as None, but so was 'variational_form', 'functio"+
                "nal_data_class', or 'boundary_conditions_list'. In ca"+
                "se 'solver' is not provided, the other three have to "+
                "be")

            # Builds the solver

            self.solver = set_nonlinearProblem(variational_form, 
            functional_data_class, boundary_conditions_list, 
            solver_parameters=solver_parameters,
            special_residual_form_for_consistent_derivation=
            variational_form_for_differentiation)

            self.solver_method = self.solver.solve

        # If a custom Newton-Raphson algorithm is to be preferred

        elif use_custom_newton:

            # Saves the flag for custom solver as True

            self.use_custom_newton = True

            # Checks if the functional data class, variational form, and
            # the list of boundary conditions was given

            if (variational_form is None) or (functional_data_class is (
            None)) or (boundary_conditions_list is None):

                raise ValueError("'solver' in 'NewtonRaphson' was prov"+
                "ided as None, but so was 'variational_form', 'functio"+
                "nal_data_class', or 'boundary_conditions_list'. In ca"+
                "se 'solver' is not provided or 'use_custom_newton' is"+
                " True, the other three have to be")

            # Checks if the solver parameters have the necessary keys

            verify_obligatory_and_optional_keys(solver_parameters, ["n"+
            "ewton_relative_tolerance", "newton_absolute_tolerance",
            "newton_maximum_iterations", "linear_solver"], [], "solver"+
            "_parameters", "NewtonRaphson", check_not_expected_keys=
            False)

            self.solver_parameters = solver_parameters

            self.boundary_conditions_list = boundary_conditions_list

            self.functional_data_class = functional_data_class

            self.variational_form = variational_form

            # If there is a special residual form for the evaluation of
            # the jacobian of the residual, such in cases of dissipative
            # phenomena

            if variational_form_for_differentiation is not None:

                # Computes the Gateaux derivative of the variational 
                # form

                self.gateaux_derivative = self.get_jacobian_derivative(
                variational_form_for_differentiation, 
                functional_data_class)

            # Otherwise, simply differentiates the same variational form

            else:

                # Computes the Gateaux derivative of the variational 
                # form

                self.gateaux_derivative = self.get_jacobian_derivative(
                variational_form, functional_data_class)

            # Sets the method that solves the system of equations 

            self.solver_method = self.custom_newton_solver

        # Otherwise, just saves the solver object

        else:

            # Saves the flag for custom solver as false

            self.use_custom_newton = False

            self.solver = solver

            self.solver_method = self.solver.solve

    def __call__(self):

        # Iterates over the load steps

        for i in range(self.n_load_steps):

            print("\n#################################################"+
            "########################\n#                       Starts "+
            "the "+str(i+1)+"-th load step                       #\n##"+
            "#########################################################"+
            "##############\n")

            # Evaluates the current pseudo time

            if self.pseudotime_points is None:

                if self.n_load_steps>1:

                    self.pseudo_time = (i/(self.n_load_steps-1))

                else:

                    self.pseudo_time = 0.0

            # Otherwise, retrieves the time point directly

            else:

                self.pseudo_time = self.pseudotime_points[i]

            # Update the variational form

            if (self.variational_form_update_function is not None) and (
            not self.use_custom_newton):

                # The second argument is a flag that informs that this
                # is an iteration outside of the Newton-Raphson procedure

                self.variational_form_update_function(self.pseudo_time,
                flag_newton_raphson_iteration=False)

            # Calls the solver

            self.solver_method()

            # Calls the function that carries out post-processing

            if self.post_processing_function is not None:

                self.post_processing_function(self.pseudo_time, i)

        # Informs which solver was used

        if self.use_custom_newton:

            print("\nThe custom Newton-Raphson implementation was used")

        else:

            print("\nThe custom Newton-Raphson implementation was not "+
            "used. Instead, the FEniCS NonlinearVariationalProblem was"+
            " deployed")

    # Defines a method to compute the Newton-Raphson iterations for a
    # single load-step

    def custom_newton_solver(self):

        # Creates a function for the temporary field used for updating
        # the desired field

        delta_u = None 

        # If the problem has a multiblock structure, uses a multiphenics
        # function object
        
        if self.flag_multiblock_variational_problem:

            delta_u = multiphenics.BlockFunction(
            self.functional_data_class.monolithic_function_space)

        # Otherwise, creates an ordinary dolfin function object

        else:

            delta_u = Function(
            self.functional_data_class.monolithic_function_space)

        initial_residual_norm = None

        # Creates a list of homogeneous boundary conditions for the so-
        # lution field, since the boundary conditions will be applied to
        # the incremental correction

        self.homogeneous_boundary_conditions = []

        for bc in self.boundary_conditions_list:

            # Initializes the homogeneous boundary condition object

            homogeneous_bc = None

            # If this problem has a multiblock structure

            if self.flag_multiblock_variational_problem:

                # Initializes a list of homogeneous boundary conditions
                # for each field. Then, iterates along the fields

                homogeneous_field_bcs = []

                for field_bcs in bc.bcs:

                    # Initializes a list of copied boundary conditions.
                    # One for each field

                    copied_field_bcs = []

                    for field_bc in field_bcs:

                        # Copies the individual BC while preserving its
                        # multiphenics block metadata

                        copied_field_bc = multiphenics.DirichletBC(
                        field_bc)

                        # Homogenizes only the copy then append to the
                        # list of copies

                        copied_field_bc.homogenize()

                        copied_field_bcs.append(copied_field_bc)

                    # Appends the copy to the list of homogeneous boun-
                    # dary conditions across all fields

                    homogeneous_field_bcs.append(copied_field_bcs)

                # Reconstructs the homogenous block boundary condition

                homogeneous_bc = multiphenics.BlockDirichletBC(
                homogeneous_field_bcs, block_function_space=
                bc._block_function_space)

            # Otherwise, uses the ordinary dolfin class to copy the Di-
            # richlet boundary condition and homogenize the copy

            else:

                homogeneous_bc = DirichletBC(bc)

                homogeneous_bc.homogenize()

            # Appends the list of homogeneous boundary conditions

            self.homogeneous_boundary_conditions.append(homogeneous_bc)

        # Iterates over the Newton-Raphson iterations

        for i in range(self.solver_parameters["newton_maximum_iteratio"+
        "ns"]):

            # Updates the constitutive internal variables. The same 
            # function is used to update the variational form and even-
            # tual algorithmic tangent modulus. Boundary conditions and
            # other "externally" controlled stuff will not be modified
            # here since the pseudo time will be the same

            if self.variational_form_update_function is not None:

                # If this is the first iteration of the Newton-Raphson
                # procedure, internal variables are allowed to be upda-
                # ted and saved

                flag_newton_raphson_iteration = True 

                if i==0:

                    flag_newton_raphson_iteration = False

                # The second argument is a flag that informs that this
                # is a Newton-Raphson iteration

                self.variational_form_update_function(self.pseudo_time,
                flag_newton_raphson_iteration=
                flag_newton_raphson_iteration)

            # Imposes boundary conditions to the solution vector

            solution_vector = None

            # Check if this is a multiblock problem

            if self.flag_multiblock_variational_problem:

                solution = self.functional_data_class.monolithic_solution

                # Iterates over the boundary conditions to apply them

                for bc in self.boundary_conditions_list:

                    bc.apply(solution.block_vector())

                solution.apply("to subfunctions")

            # Otherwise, just picks the vector

            else:

                solution_vector = (
                self.functional_data_class.monolithic_solution.vector())

                # Iterates over the boundary conditions to apply them

                for bc in self.boundary_conditions_list:

                    bc.apply(solution_vector)

            # Assembles the residual and Jacobian

            (residual_vector, tangent_matrix
            ) = self.assemble_residual_vector_and_tangent_matrix()

            # If the tangent matrix is to be inspected

            if self.inspect_tangent_matrix:

                # Gets the diagonal of the tangent matrix

                petsc_matrix = as_backend_type(tangent_matrix).mat()

                # Creates a vector compatible with the matrix row layout

                diagonal_vector = petsc_matrix.createVecLeft()

                # Extracts the diagonal

                petsc_matrix.getDiagonal(diagonal_vector)

                # Converts the local portion of the PETSc vector to NumPy
                
                diagonal = diagonal_vector.getArray(readonly=True).copy()

                print("\nThe minimum absolute diagonal component is: "+
                format(np.min(np.abs(diagonal)), '.5e')+"\nThe maximum"+
                " absolute diagonal component is: "+format(np.max(
                np.abs(diagonal)), '.5e')+"\nThe number of nearly zero"+
                " diagonal components is: "+str(np.sum(np.abs(diagonal
                )<1E-14))+"\n")

            # Evaluates the residual vector's norm

            residual_norm = residual_vector.norm("l2")
            
            if not np.isfinite(residual_norm):

                raise RuntimeError("Newton-Raphson iteration diverged,"+
                " since NaN or Inf number were detected in the residua"+
                "l.")

            # Evaluates the relative residual norm

            if initial_residual_norm is None:

                initial_residual_norm = max(residual_norm, 1E-30)

            relative_residual = residual_norm/initial_residual_norm

            # Saves the maximum residual yet

            self.maximum_residual_norm = np.maximum(float(initial_residual_norm), 
            residual_norm)

            # Gets the magnitude orders of the maximum residual norm,
            # the absolute tolerance, and of the current residual norm

            maximum_residual_magnitude_order = self.get_magnitude_order(
            self.maximum_residual_norm)

            absolute_tolerance_magnitude_order = self.get_magnitude_order(
            self.solver_parameters["newton_absolute_tolerance"])

            current_residual_magnitude_order = self.get_magnitude_order(
            residual_norm)

            # Prints convergence information. Prints the residual on the
            # terminal using a cool-warm tint. The color value is a li-
            # near interpolation between the order of magnitude in the
            # interval [-1,1]

            color_value = ((2.0*((current_residual_magnitude_order-
            absolute_tolerance_magnitude_order)/max(
            maximum_residual_magnitude_order-
            absolute_tolerance_magnitude_order, 1.0)))-1.0)

            print("Newton iteration "+str(i)+": "+
            self.terminal_colors_class.coolwarm("r (abs) = "+str(format(
            residual_norm, '.3e')), color_value)+" (tol = "+str(format(
            self.solver_parameters["newton_absolute_tolerance"], '.3e'))
            +") "+self.terminal_colors_class.coolwarm("r (rel) = "+str(
            format(relative_residual, '.3e')), color_value)+" (tol = "+
            str(format(self.solver_parameters["newton_relative_toleran"+
            "ce"], '.3e'))+")")

            # Checks convergence

            if residual_norm<self.solver_parameters["newton_absolute_t"+
            "olerance"] or relative_residual<self.solver_parameters["n"+
            "ewton_relative_tolerance"]:
                
                return i, True

            # Solves the Newton-Raphson system. But checks first if this
            # is a case of a problem with multiblock structure

            if self.flag_multiblock_variational_problem:

                # Initializes the block increment of the solution field

                delta_u.block_vector().zero()

                # Solves the block linear system

                multiphenics.block_solve(tangent_matrix, 
                delta_u.block_vector(), residual_vector, 
                self.solver_parameters["linear_solver"])

                # Updates the block solution

                self.functional_data_class.monolithic_solution.block_vector(
                ).axpy(1.0, delta_u.block_vector())

            else:

                # Initializes the increment of the solution field to ze-
                # ro, then solves the linear system of algebraic equa-
                # tions

                delta_u.vector().zero()

                solve(tangent_matrix, delta_u.vector(), residual_vector, 
                self.solver_parameters["linear_solver"])

                # Updates the solution vector

                self.functional_data_class.monolithic_solution.vector(
                ).axpy(1.0, delta_u.vector())

        raise ValueError("The custom Newton-Raphson solver tried to mi"+
        "nimize the residual for "+str(self.solver_parameters["newton_"+
        "maximum_iterations"])+" iterations to no avail")

    # Defines a function to compute the magnitude order

    def get_magnitude_order(self, value):

        value_in_log_scale = np.log10(np.abs(value))

        # Eliminates what is above the order of magnitude

        return np.floor(value_in_log_scale)

    # Defines a function to get the Jacobian of the variational form

    def get_jacobian_derivative(self, variational_form, 
    functional_data_class):

        # Checks whether the variational form is in fact a list, which
        # indicates it is a block residual form

        if isinstance(variational_form, list):

            # Uses multiphenics block derivative
            
            return multiphenics.block_derivative(variational_form, 
            functional_data_class.monolithic_solution, 
            functional_data_class.trial_functions)

        # Otherwise, it must be a plain fenics variational form

        else:

            return derivative(variational_form, 
            functional_data_class.monolithic_solution, 
            functional_data_class.trial_functions)

    # Defines a method to assemble the residual vector and the tangent
    # matrix 

    def assemble_residual_vector_and_tangent_matrix(self):

        # Initializes the residual vector and the tangent matrix

        residual_vector = None 

        tangent_matrix = None 

        # If the problem has multiple block

        if self.flag_multiblock_variational_problem:

            residual_vector = -multiphenics.block_assemble(
            self.variational_form) 

            tangent_matrix = multiphenics.block_assemble(
            self.gateaux_derivative)

        # Otherwise, if it is a conventional dolfin variational problem

        else:

            residual_vector = assemble(self.variational_form)
        
            residual_vector *= -1.0

            tangent_matrix = assemble(self.gateaux_derivative)

        # Applies boundary conditions

        for bc in self.homogeneous_boundary_conditions:

            bc.apply(tangent_matrix, residual_vector)

        return residual_vector, tangent_matrix