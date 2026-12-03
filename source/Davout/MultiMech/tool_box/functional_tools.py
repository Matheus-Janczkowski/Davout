# Routine to store functions to help with functional analysis tasks and
# programmatic tools

from dolfin import *

import multiphenics

import numpy as np

from copy import deepcopy

from abc import ABC, abstractmethod

from petsc4py import PETSc

from ..tool_box import numerical_tools

from ..tool_box import boundary_conditions_tools as bc_tools

from ..tool_box import dirichlet_load_tools as dirichlet_tools

from ..tool_box import weak_boundary_conditions_tools as weak_bcs_tools

from ...PythonicUtilities import file_handling_tools as file_tools

from ...PythonicUtilities import programming_tools

from ...PythonicUtilities.dictionary_tools import delete_dictionary_keys

########################################################################
#                     Boundary conditions selector                     #
########################################################################

# Defines a function to get from a dictionary of dictionaries the boun-
# dary conditions. The key is the physical group, whereas the value is a
# dictionary of information to construct the boundary condition using o-
# ne of the methods below

@programming_tools.optional_argumentsInitializer({'boundary_conditions':
lambda: [], 'dirichlet_loads': lambda: []})

def construct_DirichletBCs(boundary_conditionsDict, 
functional_data_class, mesh_dataClass, boundary_conditions=None,
dirichlet_loads=None, verbose=False, elements_dictionary=None, 
variational_form=0.0, t=0.0, t_final=1.0, post_processes=None, 
post_processesSubmesh=None, solution_name=None):
    
    print("###########################################################"+
    "#############\n#                    Boundary conditions will be s"+
    "et                   #\n#########################################"+
    "###############################\n")

    # Initializes a dictionary of functions that generate boundary con-
    # ditions

    bcs_functionsDict = programming_tools.dispatch_functions([], 
    bc_tools)[1]

    # Initializes a dictionary of functions that generate special cases
    # of fancier boundary conditions

    complex_bcsFunctionsDict = programming_tools.dispatch_functions([], 
    dirichlet_tools)[1]

    # Initializes a dictionary of functions that generate cases of boun-
    # dary conditions that need Lagrange multipliers

    weak_bcs_functions_dict = programming_tools.dispatch_functions([],
    weak_bcs_tools)[1]

    # Initializes a dictionary with common arguments to the boundary 
    # condition generation functions

    method_arguments = {"mesh_dataClass": mesh_dataClass,"complex_bcsF"+
    "unctionsDict": complex_bcsFunctionsDict, "t": t, "t_initial": t,
    "t_final": t_final}

    # Initializes a dictionary of strongly-imposed boundary conditions

    strong_boundary_conditions_dict = {}

    # Initializes a list of instances of classes of the generators of
    # weakly imposed boundary conditions. These instances will be used 
    # to update the variational form once the functional data class is
    # finally created with the updated dictionary of finite elements

    weakly_imposed_BCs_classes = []

    # Gets the fields that were set up before the imposition of weak BCs

    initial_fields_names = None

    if isinstance(elements_dictionary, dict):

        initial_fields_names = list(elements_dictionary.keys())

    # Verifies if any of the boundary conditions are weakly imposed

    for physical_group, bc_dictionary in boundary_conditionsDict.items():

        # Initializes a flag to inform if the boundary condition is in-
        # deed weak or strong

        strong_boundary_condition = True

        # If the boundary condition is a dictionary

        if isinstance(bc_dictionary, dict):

            # Verifies if it has the key 'BC case'

            if not ("BC case" in bc_dictionary):

                raise KeyError("The dictionary of information for cons"+
                "tructing boundary conditions does not have the key 'B"+
                "C case'. It must have this key to find the appropriat"+
                "e method to generate the Dirichlet boundary condition")
            
            # Gets the BC case

            BC_case = bc_dictionary["BC case"]

            # Verifies if this case is one of the available methods for
            # for generating weakly imposed boundary conditions

            if BC_case in weak_bcs_functions_dict:

                # Updates the flag to tell that this BC is indeed weakly
                # imposed

                strong_boundary_condition = False

                # Gets the user-given data

                user_data = dict()

                for key, value in bc_dictionary.items():

                    if key!="BC case":

                        user_data[key] = value

                # Adds the physical_group to the dictionary of arguments,
                # and also the current list of boundary conditions

                method_arguments["boundary_physicalGroups"] = physical_group

                method_arguments["boundary_conditions"] = boundary_conditions

                # Adds the list of classes that control the applica-
                # tion of displacements along the time steps

                method_arguments["dirichtlet_loads"] = dirichlet_loads

                # Updates the dictionary of finite elements

                method_arguments["elements_dictionary"] = elements_dictionary

                # Gets the boundary conditions list and (if necessa-
                # ry) the loading parameter

                result = programming_tools.dispatch_functions(
                BC_case, None, fixed_inputVariablesDict=
                method_arguments, second_sourceFixedArguments=
                user_data, methods_functionsDict=weak_bcs_functions_dict, 
                return_list=True, return_singleFunction=True,
                all_argumentsFixed=True)[0]()

                # Verifies if the result is a tuple of length 3

                if len(result)==3:

                    # Appends the class to update the variational form

                    weakly_imposed_BCs_classes.append(result[0])

                    dirichlet_loads.append(result[1])

                    elements_dictionary = result[2]

                # If the result has just two outputs

                elif len(result)==2:

                    # Appends the class to update the variational form

                    weakly_imposed_BCs_classes.append(result[0])

                    elements_dictionary = result[1]

                # If the result has just one output

                else:

                    n_outputs = 1

                    if isinstance(result, tuple):

                        n_outputs = len(result)

                    raise IndexError("The weak BC generator '"+str(
                    BC_case)+"' was not properly implemented, because "+
                    "it yields "+str(n_outputs)+" outputs. However, it"+
                    " should have 3 outputs (boundary condition class "+
                    "with the method to update the variational form, D"+
                    "irichlet load, and dictionary of finite elements)"+
                    ", or 2 outputs (boundary condition class with the"+
                    " method to update the variational form, and dicti"+
                    "onary of finite elements)")
                
        # If the boundary condition is strongly imposed, updates the 
        # dictionary of strong boundary conditions

        if strong_boundary_condition:

            strong_boundary_conditions_dict[physical_group] = (
            bc_dictionary)

    # If the functional data class is None, builds it

    if (functional_data_class is None):
        
        print("Updates the dictionary of finite elements and the class"+
        " of functional\ndata to weakly impose boundary conditions\n")

        # Verifies if the dictionary of elements was given

        if elements_dictionary is None:

            raise ValueError("'functional_data_class' was not given, n"+
            "either was 'elements_dictionary'. When the functional dat"+
            "a class is not provided, the dictionary of elements must "+
            "to execute 'construct_DirichletBCs'")
        
        # Creates the class with functional information, such as function
        # spaces

        functional_data_class = construct_monolithicFunctionSpace(
        elements_dictionary, mesh_dataClass, verbose=verbose)

    # Updates post-processes and solution name if weakly imposed BCs are
    # present

    if len(weakly_imposed_BCs_classes)>0:

        # Verifies if the list of initial fields' names is empty

        if initial_fields_names is None:

            raise ValueError("The dictionary of finite elements 'eleme"+
            "nts_dictionary' was given as None, but new finite element"+
            "s have been added due to weakly-imposed boundary conditio"+
            "ns. Something is wrong with the implementation of the phy"+
            "sics")

        # Verifies if the post-processes are dictionaries, which means
        # they were defined for a single-field problem

        if isinstance(post_processes, dict) and len(initial_fields_names
        )==1:
            
            print("Updates the dictionary of post-processes to a list "+
            "due to the addition of new fields for weakly-imposed boun"+
            "dary conditions. The new 'post_processes' is:\n"+str(
            post_processes)+"\n")

            post_processes = [[initial_fields_names[0], post_processes]]

        if isinstance(post_processesSubmesh, dict) and len(
        initial_fields_names)==1:
            
            print("Updates the dictionary of post-processes of the sub"+
            "mesh to a list due to the addition of new fields for weak"+
            "ly-imposed boundary conditions. The new 'post_processesSu"+
            "bmesh' is:\n"+str(post_processesSubmesh)+"\n")

            post_processesSubmesh = [[initial_fields_names[0], 
            post_processesSubmesh]]

        # Updates the solution name if the names given are exclusively
        # the initial ones (except the newly added ones for the weak BCs)

        if isinstance(solution_name, list) and (len(solution_name)==len(
        initial_fields_names) or isinstance(solution_name[0], str)):
            
            # If just one field has been given, encapsulates the infor-
            # mation into a sublist

            if isinstance(solution_name[0], str):

                solution_name = [solution_name]
            
            # Iterates through all fields
            
            for field_name in elements_dictionary.keys():

                # Verifies if this field is not in the initial list of
                # fields' names

                if not (field_name in initial_fields_names):

                    solution_name.append([field_name, "DNS"])

    # Iterates through the list of classes to update the variational 
    # form considering weakly-imposed boundary conditions

    for weak_BC_class in weakly_imposed_BCs_classes:

        # Uses the corresponding method in the class

        variational_form += weak_BC_class.variational_form_update(
        functional_data_class)

    # Concatenates the dictionary of weakly-imposed BCs generators to 
    # the dictionary of BCs generators to enable the verifier ahead to
    # point to non-existing methods. This way, the weakly-imposed BCs 
    # methods can be suggested as well

    bcs_functionsDict.update(weak_bcs_functions_dict)
    
    # Gets the function space information
    
    fields_namesDict = functional_data_class.fields_names_dict
    
    monolithic_functionSpace = functional_data_class.monolithic_function_space

    # Updates the dictionary of common arguments of the BCs generators
    # with function space information

    method_arguments["field_functionSpace"] = monolithic_functionSpace

    method_arguments["fields_namesDict"] = fields_namesDict
    
    method_arguments["functional_data_class"] = functional_data_class

    method_arguments["flag_multiblock_structure"
    ] = functional_data_class.flag_fields_restricted_to_subdomains

    # Iterates through the physical groups

    for physical_group, bc_dictionary in strong_boundary_conditions_dict.items():

        # Initializes the name of the field that is being constrained

        constrained_field_name = None

        # Verifies if the bc_dictionary is in fact a list, thus, adding 
        # multiple boundary conditions to a single physical group

        if isinstance(bc_dictionary, list):

            # Iterates through the boundary conditions

            for nested_bcDict in bc_dictionary:
                
                # Checks if this component is a dictionary

                if isinstance(nested_bcDict, dict):

                    # Verifies if it has the key 'BC case'

                    if not ("BC case" in nested_bcDict):

                        raise KeyError("The dictionary of information "+
                        "for constructing boundary conditions does not"+
                        " have the key 'BC case'. It must have this ke"+
                        "y to find the appropriate method to generate "+
                        "the Dirichlet boundary condition")

                    # Checks if this boundary condition is applied to a 
                    # specific field

                    if "sub_fieldsToApplyBC" in nested_bcDict:

                        constrained_field_name = nested_bcDict["sub_fi"+
                        "eldsToApplyBC"]
                    
                    # Gets the BC case

                    BC_case = nested_bcDict["BC case"]

                    # Gets the user-given data

                    user_data = dict()

                    for key, value in nested_bcDict.items():

                        if key!="BC case":

                            user_data[key] = value

                    # Adds the physical_group to the dictionary of argu-
                    # emnts, and also the current list of boundary con-
                    # ditions

                    method_arguments["boundary_physicalGroups"] = physical_group

                    method_arguments["boundary_conditions"] = boundary_conditions

                    # Adds the list of classes that control the applica-
                    # tion of displacements along the time steps

                    method_arguments["dirichtlet_loads"] = dirichlet_loads

                    # Gets the boundary conditions list and (if necessa-
                    # ry) the loading parameter

                    result = programming_tools.dispatch_functions(
                    BC_case, None, fixed_inputVariablesDict=
                    method_arguments, second_sourceFixedArguments=
                    user_data, methods_functionsDict=bcs_functionsDict, 
                    return_list=True, return_singleFunction=True,
                    all_argumentsFixed=True)[0]()

                    # Verifies if the result is a tuple

                    if isinstance(result, tuple):

                        boundary_conditions = result[0]

                        dirichlet_loads = result[1]

                    else:

                        boundary_conditions = result

                # Verifies if it is a DirichletBC instance

                elif isinstance(nested_bcDict, DirichletBC):

                    # Appends to the list of boundary conditions

                    boundary_conditions.append(nested_bcDict)

                else:

                    raise TypeError("The information to construct a bo"+
                    "undary condition must be a dictionary or a direct"+
                    " instance of DirichletBC fenics class. Whereas th"+
                    "e given value is "+str(nested_bcDict))

                # Checks if this problem has multiblock structure
                
                if functional_data_class.flag_fields_restricted_to_subdomains:
    
                    # Calls the function to update the last added boun-
                    # dary condition object to the block structure re-
                    # quired by multiphenics
    
                    boundary_conditions = update_boundary_condition_to_multiblock_structure(
                    physical_group, boundary_conditions, 
                    constrained_field_name, functional_data_class)

        # If the bc_dictioanry is not a list, updates the boundary con-
        # dition list directly

        else:

            print("BC dictionary: "+str(bc_dictionary))
            
            # Checks if this component is a dictionary

            if isinstance(bc_dictionary, dict):

                print("\nDictionary it is")

                # Checks if this boundary condition is applied to a spe-
                # cific field

                if "sub_fieldsToApplyBC" in bc_dictionary:

                    print("\Subfields found")

                    constrained_field_name = bc_dictionary["sub_fields"+
                    "ToApplyBC"]

                # Or if it is in a key 'bc_informationsDict'

                elif ("bc_informationsDict" in bc_dictionary) and (
                isinstance(bc_dictionary["bc_informationsDict"], dict)
                ) and ("sub_fieldsToApplyBC" in bc_dictionary["bc_info"+
                "rmationsDict"]):

                    constrained_field_name = bc_dictionary["bc_informa"+
                    "tionsDict"]["sub_fieldsToApplyBC"]
                
                # Gets the BC case

                BC_case = bc_dictionary["BC case"]

                # Gets the user-given data

                user_data = dict()

                for key, value in bc_dictionary.items():

                    if key!="BC case":

                        user_data[key] = value

                # Adds the physical_group to the dictionary of arguments,
                # and also the current list of boundary conditions

                method_arguments["boundary_physicalGroups"] = physical_group

                method_arguments["boundary_conditions"] = boundary_conditions

                # Adds the list of classes that control the applica-
                # tion of displacements along the time steps

                method_arguments["dirichtlet_loads"] = dirichlet_loads

                # Gets the boundary conditions list and (if necessa-
                # ry) the loading parameter

                result = programming_tools.dispatch_functions(
                BC_case, None, fixed_inputVariablesDict=
                method_arguments, second_sourceFixedArguments=
                user_data, methods_functionsDict=bcs_functionsDict, 
                return_list=True, return_singleFunction=True,
                all_argumentsFixed=True)[0]()

                # Verifies if the result is a tuple

                if isinstance(result, tuple):

                    boundary_conditions = result[0]

                    dirichlet_loads = result[1]

                else:

                    boundary_conditions = result

            # Verifies if it is a DirichletBC instance

            elif isinstance(bc_dictionary, DirichletBC):

                # Appends to the list of boundary conditions

                boundary_conditions.append(bc_dictionary)

            # Verifies if it is a float

            elif isinstance(bc_dictionary, float) or isinstance(
            bc_dictionary, np.ndarray):

                boundary_conditions.append(DirichletBC(
                monolithic_functionSpace, Constant(bc_dictionary),
                mesh_dataClass.boundary_meshFunction, 
                mesh_dataClass.boundary_physicalGroupsNameToTag[
                physical_group]))

            else:

                raise TypeError("The information to construct a bounda"+
                "ry condition must be a dictionary or a direct instanc"+
                "e of DirichletBC fenics class. It can also be a float"+
                " or a numpy array if the boundary condition is extrem"+
                "ely simple. Whereas the given value is "+str(
                bc_dictionary))

            # Checks if this problem has multiblock structure

            if functional_data_class.flag_fields_restricted_to_subdomains:

                # Calls the function to update the last added boundary 
                # condition object to the block structure required by 
                # multiphenics

                boundary_conditions = update_boundary_condition_to_multiblock_structure(
                physical_group, boundary_conditions, 
                constrained_field_name, functional_data_class)
    
    # Returns the boundary conditions' list and the list of controlling
    # Dirichlet boundary conditions loads

    return (boundary_conditions, dirichlet_loads, functional_data_class,
    elements_dictionary, variational_form, post_processes,
    post_processesSubmesh, solution_name)

# Defines a function to update the last boundary condition to the multi-
# block structure of multiphenics if a field was defined on a subdomain

def update_boundary_condition_to_multiblock_structure(physical_group,
boundary_conditions, constrained_field_name, functional_data_class):

    # Checks if a field was prescribed
    
    if constrained_field_name is None:

        raise ValueError("'functional_data_class' shows that the probl"+
        "em has a multiblock structure, because some field is defined "+
        "in a subdomain of the mesh. In that case, boundary conditions"+
        " must be prescribed to fields. The current Dirichlet boundary"+
        " conditions imposed at physical group '"+str(physical_group)+
        "' does not have a key 'sub_fieldsToApplyBC'")

    # Checks if this field name is a valid field name

    if not (constrained_field_name in functional_data_class.fields_names):

        available_names_string = ""

        for field_name in functional_data_class.fields_names:

            available_names_string += "\n'"+str(field_name)+"'"

        raise ValueError("The given field name at 'sub_fieldsToApplyBC"+
        "' for the Dirichlet boundary condition on the physical group "+
        "'"+str(physical_group)+"' is '"+str(constrained_field_name)+
        "'. But this is not a valid field name. Check the available na"+
        "mes:"+available_names_string)

    # Gets the last added boundary condition

    last_bc_object = boundary_conditions[-1]

    # Constructs the list of BCs to be incorporated into the multiphe-
    # phenics BC. Each slot is meant for a field

    BC_per_field = []

    for checked_field_name in functional_data_class.fields_names:

        # If the constrained field is this one

        if constrained_field_name==checked_field_name:

            # Appends the BC object

            BC_per_field.append(last_bc_object)

        # Otherwise, adds None

        else:

            BC_per_field.append(None)

    # Substitute the block boundary condition into the corresponding
    # slot in the list of boundary conditions

    boundary_conditions[-1] = multiphenics.BlockDirichletBC(
    BC_per_field)

    return boundary_conditions

########################################################################
#                            Solver setting                            #
########################################################################

# Defines a function to set the nonlinear problem from the residual and
# the Gateaux derivative

def set_nonlinearProblem(residual_form, functional_data_class, 
boundary_conditions, solver_parameters=None, 
special_residual_form_for_consistent_derivation=None):
    
    # Gets the entities from the functional class

    monolithic_solution = functional_data_class.monolithic_solution

    trial_functions = functional_data_class.trial_functions
    
    # Evaluates the Gateaux derivative of the residue form

    residual_derivative = None 

    # If a special residual form is provided for the evaluation of the
    # Gateaux derivative (such as in plasticity)

    if special_residual_form_for_consistent_derivation is not None:

        residual_derivative = derivative(
        special_residual_form_for_consistent_derivation, 
        monolithic_solution, trial_functions)

    # Otherwise, simply uses the same residual form as the one used to
    # compute the residual norm

    else:
    
        residual_derivative = derivative(residual_form, monolithic_solution, 
        trial_functions)

    # Sets the nonlinear variational problem

    Res = NonlinearVariationalProblem(residual_form, monolithic_solution, 
    boundary_conditions, J=residual_derivative)

    # Sets the solver to this problem

    return create_solverClass(Res, solver_parameters, 
    functional_data_class.fields_names_dict)

# Defines a function to create a class of NonlinearVariationalSolver 
# with extra features taken from the solver_parameters dictionary

def create_solverClass(non_linearProblem, solver_parameters, 
fields_names_dict):

    if solver_parameters is None:

        return NonlinearVariationalSolver(non_linearProblem)
        
    # Verifies if solver_parameters is not a dictionary

    elif not isinstance(solver_parameters, dict):

        raise TypeError("solver_parameters is not a dictionary, thus i"+
        "t cannot be used to set the parameters of the solver")
    
    # Gets the admissible keys for the custom solver

    custom_parameters = give_customSolverParametersKeys()

    # Selects the parameters that are not native to fenics implementation

    non_nativeParameters = dict()

    for name, value in solver_parameters.items():

        if name in custom_parameters:

            # Adds this parameters

            non_nativeParameters[name] = value

    # If there is no non native parameters, creates the solver

    if len(non_nativeParameters.keys())==0:

        # Verifies if the solver parameters dictionary asks for PETSc options
        # to be used

        if "solver framework" in solver_parameters:

            # If the value is PETSc, sets the options before creating the
            # solver object

            if solver_parameters["solver framework"]=="PETSc":

                set_petsc_options(solver_parameters, fields_names_dict)

                return NonlinearVariationalSolver(non_linearProblem)

        return set_solverParameters(NonlinearVariationalSolver(
        non_linearProblem), solver_parameters)
    
    raise NotImplementedError("The custom solver has not been implemented yet")

    # Eliminates the keys that are for the custom solver

    for name in non_nativeParameters.keys():

        solver_parameters.pop(name)

    # Defines the class of the custom solver

    class CustomSolver:

        def __init__(self, problem):
            
            # Receives the NonlinearVariationalProblem and sets some de-
            # fault parameters

            self.problem = problem

            self.parameters = {"nonlinear_solver": "newton", "newton_s"+
            "olver": dict()}

            self.parameters["newton_solver"] = {"maximum_iterations": 25, 
            "relative_tolerance": 1e-8, "absolute_tolerance": 1e-8, "r"+
            "eport": True, "error_on_nonconvergence": True, "linear_so"+
            "lver": "lu"}

        def solve(self):
            
            # Gets the solution, the residual,the Gateaux derivative, 
            # and boundary conditions

            u = self.problem.u

            F_form = self.problem.F

            J_form = self.problem.J

            bcs = self.problem.bcs

            if J_form is None:

                du = TrialFunction(u.function_space())

                J_form = derivative(F_form, u, du)

            # Initializes the residual vector and the solution update
            # step

            residual_vector = None

            du = Function(u.function_space())

            # Gets some parameters

            max_iter = self.parameters["newton_solver"]["maximum_iterations"]

            a_tol = self.parameters["newton_solver"]["absolute_tolerance"]

            r_tol = self.parameters["newton_solver"]["relative_tolerance"]

            report = self.parameters["newton_solver"]["report"]

            error_on_nonconvergence = self.parameters["newton_solver"]["error_on_nonconvergence"]

            linear_solver = self.parameters["newton_solver"]["linear_solver"]

            converged = False

            initial_residual = None

            for k in range(1, max_iter+1):

                # Assembles residual

                residual_vector = assemble(F_form)

                for bc in bcs:

                    bc.apply(residual_vector, u.vector())

                res_norm = residual_vector.norm("l2")

                if k==1:

                    initial_residual = res_norm*1.0

                if report:

                    print(f"  Newton iteration {k}: r (norm) = {res_norm:.6e}")

                if not np.isfinite(res_norm):

                    raise RuntimeError("Newton solver diverged: residu"+
                    "al is NaN or Inf")
                
                elif res_norm>non_nativeParameters["maximum_residual"]:

                    raise RuntimeError("Newton solver diverged: residu"+
                    "al is "+str(res_norm)+", which is larger than the"+
                    " tolerance of "+str(non_nativeParameters["maximum"+
                    "_residual"]))

                if res_norm < a_tol:

                    converged = True

                    break

                elif (res_norm/initial_residual)<r_tol:

                    converged = True

                    break

                # Assembles Jacobian

                J = assemble(J_form)

                for bc in bcs:

                    bc.apply(J)

                # Solves for update

                solve(J, du.vector(), residual_vector, linear_solver)

                # Update solution

                u.vector().axpy(-1.0, du.vector())

                u.vector().apply("insert")

            if not converged:

                msg = f"Newton solver did not converge after {max_iter} iterations."

                if error_on_nonconvergence:

                    raise RuntimeError(msg)
                
                else:

                    print(msg)

            elif report:

                print(f"  Newton solver converged in {k} iterations.\n")
        
    # Instantiates the new class and sets the parameters

    return set_solverParameters(CustomSolver(non_linearProblem), 
    solver_parameters)

# Defines a function to give the parameters for the upgrade of the Newton
# implementation native to fenics

def give_customSolverParametersKeys():

    return ["maximum_residual"]

# Defines a function to update solver parameters

def set_solverParameters(solver, solver_parameters):

    # Sets a list of implemented solver parameters

    admissible_keys = ["nonlinear_solver", "linear_solver", "newton_re"+
    "lative_tolerance", "newton_absolute_tolerance", "newton_maximum_i"+
    "terations", "preconditioner", "krylov_absolute_tolerance", "krylo"+
    "v_relative_tolerance", "krylov_maximum_iterations", "krylov_monit"+
    "or_convergence", "petsc_options"]

    # Gets the keys of the solver parameters dictionary

    parameter_types = solver_parameters.keys()

    # Iterates the keys of the solver parameters to verify if any of 
    # them is not admissible

    for key in parameter_types:

        if not (key in admissible_keys):

            raise NameError("The key "+str(key)+" is not an admissible"+
            " key to set solver parameters. Check the admissible keys:"+
            "\n"+str(admissible_keys)+"\nand the parameters for the cu"+
            "stom solver:\n"+str(give_customSolverParametersKeys())+
            "\n\nCheck options from fenics for Newton solver:\n"+str(
            solver.parameters["newton_solver"].keys())+"\n\nCheck opti"+
            "ons from fenics for SNES solver:\n"+str(
            solver.parameters["snes_solver"].keys()))
        
    # Sets the solver parameters

    if "nonlinear_solver" in parameter_types:

        solver.parameters["nonlinear_solver"] = solver_parameters["non"+
        "linear_solver"]

    else:

        solver.parameters["nonlinear_solver"] = "newton"

    if "linear_solver" in parameter_types:

        solver.parameters["newton_solver"]["linear_solver"] = (
        solver_parameters["linear_solver"])

    if "newton_relative_tolerance" in parameter_types:

        solver.parameters["newton_solver"]["relative_tolerance"] = (
        solver_parameters["newton_relative_tolerance"])

    if "newton_absolute_tolerance" in parameter_types:

        solver.parameters["newton_solver"]["absolute_tolerance"] = (
        solver_parameters["newton_absolute_tolerance"])

    if "newton_maximum_iterations" in parameter_types:

        solver.parameters["newton_solver"]["maximum_iterations"] = (
        solver_parameters["newton_maximum_iterations"])

    if "preconditioner" in parameter_types:

        solver.parameters["newton_solver"]["preconditioner"] = (
        solver_parameters["preconditioner"])

    if "krylov_absolute_tolerance" in parameter_types:

        solver.parameters['newton_solver']['krylov_solver']['absolute_'+
        'tolerance'] = solver_parameters["krylov_absolute_tolerance"]

    if "krylov_relative_tolerance" in parameter_types:

        solver.parameters['newton_solver']['krylov_solver']['relative_'+
        'tolerance'] = solver_parameters["krylov_relative_tolerance"]

    if "krylov_maximum_iterations" in parameter_types:

        solver.parameters['newton_solver']['krylov_solver']['maximum_i'+
        'terations'] = solver_parameters["krylov_maximum_iterations"]

    if "krylov_monitor_convergence" in parameter_types:

        solver.parameters['newton_solver']['krylov_solver']['monitor_c'+
        'onvergence'] = solver_parameters["krylov_monitor_convergence"]

    # Returns the updated solver

    return solver

# Defines a function to set PTSC options

def set_petsc_options(solver_parameters, fields_names_dict):

    opts = PETSc.Options()

    # Sets the obligatory and optional keys of the dictionary

    obligatory_keys = ["snes_type", "snes_rtol", "snes_atol", "ksp_type",
    "ksp_rtol", "ksp_atol", "ksp_max_it", "pc_type"]

    optional_keys = ["snes_linesearch_type", "snes_monitor", "ksp_moni"+
    "tor", "pc_fieldsplit_type", "pc_fieldsplit_schur_factorization_ty"+
    "pe", "pc_fieldsplit_schur_precondition", "solver per field", "sne"+
    "s_view", "ksp_view"]

    # Verifies if the nonlinear solver was selected

    if obligatory_keys[0] in solver_parameters:

        opts["snes_type"] = solver_parameters["snes_type"]

        # Deletes this key to make sure the dictionary of parameters get
        # empty at the end of this function

        solver_parameters = delete_dictionary_keys(solver_parameters,
        "snes_type")

    else:

        obligatory_keys = "\n".join(key for key in obligatory_keys)

        optional_keys = "\n".join(key for key in optional_keys)

        raise ValueError("PETSc options were selected as solver parame"+
        "ters, but no key 'snes_type' was provided. One value option f"+
        "or such key 'newtonls', which means Newton-Raphson solver wit"+
        "h line-search.\n\nThe obligatory keys are:\n"+str(obligatory_keys
        )+"\n\nThe optional keys are:\n"+str(optional_keys))
    
    # Verifies if a line search option was given

    if optional_keys[0] in solver_parameters:

        opts["snes_linesearch_type"] = solver_parameters["snes_linesea"+
        "rch_type"]

        # Deletes this key to make sure the dictionary of parameters get
        # empty at the end of this function

        solver_parameters = delete_dictionary_keys(solver_parameters,
        "snes_linesearch_type")

    # Verifies if the tolerances for the nonlinear solver were given

    if obligatory_keys[1] in solver_parameters:

        opts["snes_rtol"] = solver_parameters["snes_rtol"]

        # Deletes this key to make sure the dictionary of parameters get
        # empty at the end of this function

        solver_parameters = delete_dictionary_keys(solver_parameters,
        "snes_rtol")
        
    else:

        obligatory_keys = "\n".join(key for key in obligatory_keys)

        optional_keys = "\n".join(key for key in optional_keys)

        raise ValueError("PETSc options were selected as solver parame"+
        "ters, but no key 'snes_rtol' was provided. This key is respon"+
        "sible for the relative tolerance of the nonlinear solver\n\nT"+
        "he obligatory keys are:\n"+str(obligatory_keys)+"\n\nThe option"+
        "al keys are:\n"+str(optional_keys))
    
    if obligatory_keys[2] in solver_parameters:

        opts["snes_atol"] = solver_parameters["snes_atol"]

        # Deletes this key to make sure the dictionary of parameters get
        # empty at the end of this function

        solver_parameters = delete_dictionary_keys(solver_parameters,
        "snes_atol")
        
    else:

        obligatory_keys = "\n".join(key for key in obligatory_keys)

        optional_keys = "\n".join(key for key in optional_keys)

        raise ValueError("PETSc options were selected as solver parame"+
        "ters, but no key 'snes_atol' was provided. This key is respon"+
        "sible for the absolute tolerance of the nonlinear solver\n\nT"+
        "he obligatory keys are:\n"+str(obligatory_keys)+"\n\nThe option"+
        "al keys are:\n"+str(optional_keys))
    
    # Verifies if a convergence monitor is to be plotted

    if optional_keys[1] in solver_parameters:

        opts["snes_monitor"] = solver_parameters["snes_monitor"]

        # Deletes this key to make sure the dictionary of parameters get
        # empty at the end of this function

        solver_parameters = delete_dictionary_keys(solver_parameters,
        "snes_monitor")

    else:

        # Defaults to True

        opts["snes_monitor"] = None

    # Verifies the method for the linear system

    if obligatory_keys[3] in solver_parameters:

        opts["ksp_type"] = solver_parameters["ksp_type"]

        # Deletes this key to make sure the dictionary of parameters get
        # empty at the end of this function

        solver_parameters = delete_dictionary_keys(solver_parameters,
        "ksp_type")
        
    else:

        obligatory_keys = "\n".join(key for key in obligatory_keys)

        optional_keys = "\n".join(key for key in optional_keys)

        raise ValueError("PETSc options were selected as solver parame"+
        "ters, but no key 'ksp_type' was provided. This key is respons"+
        "ible for the method to solving the linear sistem of algebraic"+
        "equations\n\nThe obligatory keys are:\n"+str(obligatory_keys)+
        "\n\nThe optional keys are:\n"+str(optional_keys))
    
    # Verifies the tolerances of the linear system
    
    if obligatory_keys[4] in solver_parameters:

        opts["ksp_rtol"] = solver_parameters["ksp_rtol"]

        # Deletes this key to make sure the dictionary of parameters get
        # empty at the end of this function

        solver_parameters = delete_dictionary_keys(solver_parameters,
        "ksp_rtol")
        
    else:

        obligatory_keys = "\n".join(key for key in obligatory_keys)

        optional_keys = "\n".join(key for key in optional_keys)

        raise ValueError("PETSc options were selected as solver parame"+
        "ters, but no key 'ksp_rtol' was provided. This key is respons"+
        "ible for the relative tolerance for the residual of the linea"+
        "r sistem of algebraic equations\n\nThe obligatory keys are:\n"+
        str(obligatory_keys)+"\n\nThe optional keys are:\n"+str(
        optional_keys))
    
    if obligatory_keys[5] in solver_parameters:

        opts["ksp_atol"] = solver_parameters["ksp_atol"]

        # Deletes this key to make sure the dictionary of parameters get
        # empty at the end of this function

        solver_parameters = delete_dictionary_keys(solver_parameters,
        "ksp_atol")
        
    else:

        obligatory_keys = "\n".join(key for key in obligatory_keys)

        optional_keys = "\n".join(key for key in optional_keys)

        raise ValueError("PETSc options were selected as solver parame"+
        "ters, but no key 'ksp_atol' was provided. This key is respons"+
        "ible for the relative tolerance for the residual of the linea"+
        "r sistem of algebraic equations\n\nThe obligatory keys are:\n"+
        str(obligatory_keys)+"\n\nThe optional keys are:\n"+str(
        optional_keys))
    
    # Verifies the maximum number of iterations of the linear solver

    if obligatory_keys[6] in solver_parameters:

        opts["ksp_max_it"] = solver_parameters["ksp_max_it"]

        # Deletes this key to make sure the dictionary of parameters get
        # empty at the end of this function

        solver_parameters = delete_dictionary_keys(solver_parameters,
        "ksp_max_it")
        
    else:

        obligatory_keys = "\n".join(key for key in obligatory_keys)

        optional_keys = "\n".join(key for key in optional_keys)

        raise ValueError("PETSc options were selected as solver parame"+
        "ters, but no key 'ksp_max_it' was provided. This key is respo"+
        "nsible for the maximum number of iterations of the method to "+
        "solving the linear system of algebraic equations\n\nThe oblig"+
        "atory keys are:\n"+str(obligatory_keys)+"\n\nThe optional keys "+
        "are:"+str(optional_keys))
    
     # Verifies if a convergence monitor for the linear solver is to be 
     # plotted

    if optional_keys[2] in solver_parameters:

        opts["ksp_monitor"] = solver_parameters["ksp_monitor"]

        # Deletes this key to make sure the dictionary of parameters get
        # empty at the end of this function

        solver_parameters = delete_dictionary_keys(solver_parameters,
        "ksp_monitor")

    # Verifies the preconditioner options

    if obligatory_keys[7] in solver_parameters:

        opts["pc_type"] = solver_parameters["pc_type"]

        # Deletes this key to make sure the dictionary of parameters get
        # empty at the end of this function

        solver_parameters = delete_dictionary_keys(solver_parameters,
        "pc_type")
        
    else:

        obligatory_keys = "\n".join(key for key in obligatory_keys)

        optional_keys = "\n".join(key for key in optional_keys)

        raise ValueError("PETSc options were selected as solver parame"+
        "ters, but no key 'pc_type' was provided. This key is responsi"+
        "ble for selecting the preconditioner\n\nThe obligatory keys a"+
        "re:"+str(obligatory_keys)+"\n\nThe optional keys are:\n"+str(
        optional_keys))
    
    # Verifies options concerning field split

    if optional_keys[3] in solver_parameters:

        opts["pc_fieldsplit_type"] = solver_parameters["pc_fieldsplit_"+
        "type"]

        # Deletes this key to make sure the dictionary of parameters get
        # empty at the end of this function

        solver_parameters = delete_dictionary_keys(solver_parameters,
        "pc_fieldsplit_type")
        
    if optional_keys[4] in solver_parameters:

        opts["pc_fieldsplit_schur_factorization_type"] = solver_parameters[
        "pc_fieldsplit_schur_factorization_type"]

        # Deletes this key to make sure the dictionary of parameters get
        # empty at the end of this function

        solver_parameters = delete_dictionary_keys(solver_parameters,
        "pc_fieldsplit_schur_factorization_type")

    if optional_keys[5] in solver_parameters:

        opts["pc_fieldsplit_schur_precondition"] = solver_parameters[
        "pc_fieldsplit_schur_precondition"]

        # Deletes this key to make sure the dictionary of parameters get
        # empty at the end of this function

        solver_parameters = delete_dictionary_keys(solver_parameters,
        "pc_fieldsplit_schur_precondition")
        
    # Verifies if there is a dictionary to select preconditioners per
    # field

    if optional_keys[6] in solver_parameters:

        # Verifies if the value is another dictionary

        solvers_dict = solver_parameters["solver per field"]

        if isinstance(solvers_dict, dict):

            for field_name, solver_field in solvers_dict.items():

                if not isinstance(solver_field, list):

                    raise ValueError("PETSc options were selected as s"+
                    "olver parameters. The key 'solvers per field' was"+
                    " provided by the user. The corresponding value, a"+
                    " dictionary, has a key '"+str(field_name)+"', and"+
                    " the corresponding value is not a list. It must b"+
                    "e a list ['linear solver name', 'preconditioner']")

                if field_name in fields_names_dict:

                    opts["fieldsplit_"+str(fields_names_dict[field_name]
                    )+"_ksp_type"] = solver_field[0]

                    opts["fieldsplit_"+str(fields_names_dict[field_name]
                    )+"_pc_type"] = solver_field[1]

                else:

                    raise ValueError("PETSc options were selected as s"+
                    "olver parameters. The key 'solvers per field' was"+
                    " provided by the user, but the corresponding valu"+
                    "e, a dictionary, has a key '"+str(field_name)+"',"+
                    " and it is not a field of the problem. Check the "+
                    "available fields: "+str(list(fields_names_dict.keys(
                    ))))

        else:

            raise ValueError("PETSc options were selected as solver pa"+
            "rameters. The key 'preconditioners per field' was provide"+
            "d by the user, but the corresponding value is not a dicti"+
            "onary. It must be a dictionary where the keys are the nam"+
            "es of the fields and the values are the preconditioners")
        
        # Deletes this key to make sure the dictionary of parameters get
        # empty at the end of this function

        solver_parameters = delete_dictionary_keys(solver_parameters,
        "solver per field")

    # Verifies if snes is to be viewed

    if optional_keys[7] in solver_parameters:

        opts["snes_view"] = solver_parameters["snes_view"]

        # Deletes this key to make sure the dictionary of parameters get
        # empty at the end of this function

        solver_parameters = delete_dictionary_keys(solver_parameters,
        "snes_view")

    else:

        opts["snes_view"] = None

    # Verifies if ksp is to be viewed

    if optional_keys[8] in solver_parameters:

        opts["ksp_view"] = solver_parameters["ksp_view"]

        # Deletes this key to make sure the dictionary of parameters get
        # empty at the end of this function

        solver_parameters = delete_dictionary_keys(solver_parameters,
        "ksp_view")

    else:

        opts["ksp_view"] = None

    # Deletes the key that asks for PETSc framework

    solver_parameters = delete_dictionary_keys(solver_parameters, "sol"+
    "ver framework")
        
    # Verifies if the dictionary of solver parameters is empty, otherwi-
    # se the user defined keys that are meaningless or were not imple-
    # mented yet

    if len(solver_parameters.keys())>0:

        obligatory_keys = "\n".join(key for key in obligatory_keys)

        optional_keys = "\n".join(key for key in optional_keys)

        raise ValueError("PETSc options were selected as solver parame"+
        "ters. The following keys were not used. These keys are either"+
        " meaningless for PETSc, or they were not implemented in Multi"+
        "Mech yet. The list of unused keys is: "+str(list(
        solver_parameters.keys()))+"\n\nThe obligatory keys are:\n"+str(
        obligatory_keys)+"\n\nThe optional keys are:\n"+str(optional_keys))

########################################################################
#                       Finite element creation                        #
########################################################################

# Defines a class for the functional data

class FunctionalData:

    def __init__(self, monolithic_functionSpace, monolithic_solution, 
    fields_names, solution_fields, variation_fields, trial_functions, 
    fields_namesDict, mixed_element, mesh_file=None, mesh_data_class=
    None, elements_dictionary_copy=None, fields_tensor_dimensions_dict=
    None, flag_fields_restricted_to_subdomains=None):
        
        # Saves the parameters of finite elements and function spaces

        self.monolithic_function_space = monolithic_functionSpace
        
        self.monolithic_solution = monolithic_solution
        
        self.fields_names = fields_names
        
        self.solution_fields = solution_fields

        self.variation_fields = variation_fields
        
        self.trial_functions = trial_functions 

        self.fields_names_dict = fields_namesDict
        
        self.mixed_element = mixed_element

        self.mesh_file = mesh_file

        self.mesh_data_class = mesh_data_class

        self.elements_dictionary_copy = elements_dictionary_copy

        self.fields_tensor_dimensions_dict = fields_tensor_dimensions_dict

        self.flag_fields_restricted_to_subdomains = (
        flag_fields_restricted_to_subdomains)

# Defines a function to select a field from a list of fields

def select_fields(split_fieldsList, required_fieldsNames, 
fields_namesDict):
    
    # Tests the solution is a list

    if not isinstance(split_fieldsList, list):

        # If not, simply gives the field

        return split_fieldsList

    # Initializes a list of fields that will be used

    retrieved_fields = []

    # Iterates through the required fields' names

    for name in required_fieldsNames:

        # Verifies if this name is in the dictionary of fields' names 
        # that came from the generation of the finite elements

        if not (name in fields_namesDict):
                
            raise NameError("The field '"+str(name)+"' is required in "+
            "this post-process, but it is not in the list of names of "+
            "fields, that is: "+str(fields_namesDict.keys()))
        
        # Appends the field by its name

        retrieved_fields.append(split_fieldsList[fields_namesDict[name]])

    # Returns the list of fields

    if len(retrieved_fields)==1:

        return retrieved_fields[0]

    return retrieved_fields

# Defines a function to construct a function space given a dictionary of
# instructions to create finite elements

def construct_monolithicFunctionSpace(original_elements_dictionary, 
mesh_dataClass, verbose=False, function_only=False, 
all_data_must_be_provided=False, use_fenics_split_method=True,
do_not_modify_dictionary_in_place=False):
    
    # Makes a copy of the dictionary of elements or not

    elements_dictionary = None 

    elements_dictionary_copy = deepcopy(original_elements_dictionary)

    if do_not_modify_dictionary_in_place:

        elements_dictionary = deepcopy(original_elements_dictionary)

    else:

        elements_dictionary = original_elements_dictionary
    
    # Transforms the dictionary of instructions into real finite elements
    # and get the names of the fields

    (elements_dictionary, fields_names, fields_tensor_dimensions_dict,
    field_per_subdomain_dict) = construct_elementsDictionary(
    elements_dictionary, mesh_dataClass, all_data_must_be_provided=
    all_data_must_be_provided, get_dimension_of_each_field=True, 
    get_dictionary_of_field_per_subdomain=True)

    # Initializes the mixed element and the monolithic function space.
    # As well as the lists of functions and variations

    mixed_element = None 

    monolithic_functionSpace = None

    monolithic_solution = None

    flag_fields_restricted_to_subdomains = False

    trial_functions = None 

    solution_functions = []

    variation_functions = []

    # Checks if there are fields defined only in some particular subdo-
    # main 

    if len(list(field_per_subdomain_dict.keys()))>0:

        # Updates the flag that tells whether there are fields restricted
        # to subdomains

        flag_fields_restricted_to_subdomains = True

        # Calls the function to build a list of mesh restrictions

        mesh_restrictions_list = construct_mesh_restrictions_list(
        field_per_subdomain_dict, fields_names, mesh_dataClass)

        # Sets the object mixed element as a list of finite element ob-
        # jects

        mixed_element = [elements_dictionary[field_name] for (field_name
        ) in fields_names]

        # Constructs a list of finite element spaces from the dictionary
        # of elements

        function_spaces_list = [FunctionSpace(mesh_dataClass.mesh,
        elements_dictionary[field_name]) for field_name in fields_names]

        # Constructs the monolithic function space with the mesh res-
        # trictions

        monolithic_functionSpace = multiphenics.BlockFunctionSpace(
        function_spaces_list, restrict=mesh_restrictions_list)

        # Gets the monolithic trial and test functions

        monolithic_solution = multiphenics.BlockFunction(
        monolithic_functionSpace)

        # Splits the monolithic solution into a list of function objects

        solution_functions = list(multiphenics.block_split(
        monolithic_solution))

        # If not only the function is required, creates the trial and
        # test functions

        if not function_only:
        
            trial_functions = multiphenics.BlockTrialFunction(
            monolithic_functionSpace)

            test_functions = multiphenics.BlockTestFunction(
            monolithic_functionSpace)

            # Splits the test functions into a list of variations

            variation_functions = list(multiphenics.block_split(
            test_functions))

    else:

        # Constructs the mixed element

        if len(fields_names)>1:

            mixed_element = MixedElement([elements_dictionary[field_name
            ] for field_name in (fields_names)])

        else:

            mixed_element = elements_dictionary[fields_names[0]]

        # Constructs the monolithic function space using the finite el-
        # ement or the set of finite elements, which were previously 
        # created

        monolithic_functionSpace = FunctionSpace(mesh_dataClass.mesh, 
        mixed_element)

        # Creates the function for the updated solution, i.e. the vector 
        # of parameters. Then, splits into the individual fields. As the 
        # monolithic function space has an specific order of fields, re-
        # trieves the individual fields following this order. Does the 
        # same for the variations

        if not function_only:

            trial_functions = TrialFunction(monolithic_functionSpace)

        monolithic_solution = Function(monolithic_functionSpace)

        if len(fields_names)>1:

            # If the monolithic solution is to be split using conventio-
            # nal fenics's split method

            if use_fenics_split_method:

                solution_functions = split(monolithic_solution)

            # Otherwise

            else:

                # Gets each individual field as a function with a view 
                # to the parent monolithic function. This is important 
                # to modify DOFs values of a particular field

                solution_functions = [monolithic_solution.sub(i, 
                deepcopy=True) for i in range(len(fields_names))]

            if not function_only:

                variation_functions = split(TestFunction(
                monolithic_functionSpace))

        else:

            solution_functions = [monolithic_solution]

            if not function_only:

                variation_functions = [TestFunction(
                monolithic_functionSpace)]

    # Organizes them into dictionaries

    solution_fields = dict()

    variation_fields = dict()

    fields_namesDict = dict()

    for i in range(len(fields_names)):

        field_name = fields_names[i]

        # Retrives the individual field and its variation

        solution_fields[field_name] = solution_functions[i]

        if not function_only:

            variation_fields[field_name] = variation_functions[i]

        fields_namesDict[field_name] = i

    if verbose:

        # Gets the maximum number of characters in the names of the 
        # fields

        maximum_number_of_characters = len("Field name")

        for field_name in fields_names:

            maximum_number_of_characters = max(len(field_name),
            maximum_number_of_characters)

        # Gets the number of DOFs

        number_of_dofs_string = "\nField name "
        
        if maximum_number_of_characters>len("Field name"):

            for _ in range(maximum_number_of_characters-len("Field name"
            )):
            
                number_of_dofs_string += " "
           
        number_of_dofs_string += "  | Number of DOFs\n"

        # If there are more than a single field

        if len(fields_names)>1:

            for field_index, field_name in enumerate(fields_names):

                # Sets the white space

                white_space = ""

                for _ in range(maximum_number_of_characters-len(
                field_name)):

                    white_space += " "

                # Adds the information
            
                number_of_dofs_string += ("'"+str(field_name)+"'"+
                white_space+" |  "+str(monolithic_functionSpace.sub(
                field_index).dim())+" DOFs\n")

        # If there is a single field

        else:

            # Sets the white space
            
            white_space = ""

            for _ in range(maximum_number_of_characters-len(
            fields_names[0])):

                white_space += " "
            
            number_of_dofs_string += ("'"+str(fields_names[0])+"'"+
            white_space+" |  "+str(monolithic_functionSpace.dim())+" D"+
            "OFs\n")

        print("Finishes creating the function spaces. Check mesh infor"+
        "mation below\n"+number_of_dofs_string)

    return FunctionalData(monolithic_functionSpace, monolithic_solution, 
    fields_names, solution_fields, variation_fields, trial_functions, 
    fields_namesDict, mixed_element, mesh_file=mesh_dataClass.mesh_file,
    elements_dictionary_copy=elements_dictionary_copy,
    fields_tensor_dimensions_dict=fields_tensor_dimensions_dict,
    mesh_data_class=mesh_dataClass, flag_fields_restricted_to_subdomains=
    flag_fields_restricted_to_subdomains)

# Defines a function to construct a dictionary of elements from a dic-
# tionary of finite elements' instructions

def construct_elementsDictionary(elements_dictionary, mesh_dataClass,
all_data_must_be_provided=False, get_dimension_of_each_field=False,
get_dictionary_of_field_per_subdomain=False):

    # Sets a list of allowed interpolation functions

    allowed_interpolationFunction = ["CG", "DG", "Lagrange", "Real", 
    "Quadrature"]

    # Sets a list of allowed keys for each element dictionary

    allowed_keys = ["field type", "interpolation function", "polynomia"+
    "l degree",  "subdomain", "dimension", "symmetry", "variant", "ten"+
    "sor order"]

    # Initializes a list of names of the fields

    fields_names = []

    # Initializes a dictionary of fields that are defined in subdomains

    field_per_subdomain_dict = {}

    # Initializes a dictionary of field names and their corresponding
    # tensor dimension. Example, if the field is a second-order tensor
    # in 3D space, the tensor dimension will be (3,3)

    fields_tensor_dimensions_dict = {}

    # Gets the dimension of the space

    space_dimension = mesh_dataClass.mesh.topology().dim()

    # Recovers the quadrature degree and the quadrature scheme of the 
    # mesh data class

    quadrature_degree = mesh_dataClass.quadrature_degree

    quadrature_scheme = mesh_dataClass.quadrature_scheme

    # Iterates through the dictionary of elements
    
    for field_name, element_dictionary in elements_dictionary.items():

        # Updated the tensor dimension to the space dimension

        tensor_dimension = int(space_dimension)

        # Verifies if this is already a fenics element. Tests by veri-
        # fying if has a cell attribute

        if hasattr(element_dictionary, "cell"):

            # Updates the list of fields' names

            fields_names.append(field_name)

        # If not, it must be a dictionary with finite element's informa-
        # tion

        else:

            # Verifies if the element is in fact a function space

            if isinstance(element_dictionary, FunctionSpace):

                # Gets the element from the function space

                elements_dictionary[field_name] = (
                element_dictionary.ufl_element())

                fields_tensor_dimensions_dict[field_name] = (
                elements_dictionary[field_name].value_shape())

            # Otherwise, creates the element

            else:

                if not isinstance(element_dictionary, dict):

                    raise TypeError("The dictionary to construct the f"+
                    "inite element of the field '"+str(field_name)+"' "
                    "is not a dictionary. Check out: "+str(
                    element_dictionary))

                # Checks the keys of the element dictionary

                for key_of_element in element_dictionary.keys():

                    if not (key_of_element in allowed_keys):

                        allowed_keys_string = ""

                        for valid_key in allowed_keys:

                            allowed_keys_string += "\n'"+str(valid_key
                            )+"'"

                        raise ValueError("The key '"+str(key_of_element
                        )+"' is not a valid key for the dictionary of "+
                        "the finite element for the field '"+str(
                        field_name)+"'. Check the list of accepted key"+
                        "s:"+allowed_keys_string)
                
                # Gets the polynomial degree. Uses second degree polyno-
                # mial as default

                polynomial_degree = 2

                if "polynomial degree" in element_dictionary:

                    polynomial_degree = element_dictionary["polynomial"+
                    " degree"]

                elif all_data_must_be_provided:

                    raise KeyError("The dictionary to construct a func"+
                    "tion space does not have the key 'polynomial degr"+
                    "ee', but this information is obligatory. Check ou"+
                    "t the provided dictionary: "+str(element_dictionary
                    ))
                
                # Gets the interpolation function

                interpolation_function = ""

                if "interpolation function" in element_dictionary:

                    interpolation_function = element_dictionary["inter"+
                    "polation function"]

                    # Verifies if this interpolation function is one of 
                    # the admissible ones

                    if not (interpolation_function in (
                    allowed_interpolationFunction)):
                        
                        raise NameError("The interpolation function '"+
                        str(interpolation_function)+"' is not one of t"+
                        "he admissible functions. Check the list ahead"+
                        ": "+str(allowed_interpolationFunction)+"\nChe"+
                        "ck out the provided dictionary: "+str(
                        element_dictionary))

                elif all_data_must_be_provided:

                    raise KeyError("The dictionary to construct a func"+
                    "tion space does not have the key 'interpolation f"+
                    "unction', but this information is obligatory. Che"+
                    "ck out the provided dictionary: "+str(
                    element_dictionary))
                    
                else:

                    # Uses continuous Galerkin as default

                    interpolation_function = "CG"

                # Checks whether a subdomain was given to this field

                if get_dictionary_of_field_per_subdomain and (
                "subdomain" in element_dictionary):

                    # Gets the subdomain key or integer tag

                    field_per_subdomain_dict[field_name
                    ] = element_dictionary["subdomain"]

                # Initializes a dictionary of keyword arguments for ins-
                # tantiating the classes of finite elements

                keyword_arguments = {}

                # If the interpolation function is 'Quadrature', checks
                # some information

                if interpolation_function=="Quadrature":

                    # The degree must be equal to the quadrature degree

                    if polynomial_degree!=quadrature_degree:

                        raise ValueError("The dictionary to construct "+
                        "the finite-element space for the field '"+str(
                        field_name)+"' asks for a 'Quadrature' as inte"+
                        "rpolation function. In this case 'polynomial_"+
                        "degree' must be equal to the 'quadrature_degr"+
                        "ee'.\nCurrently, 'polynomial_degree' is "+str(
                        polynomial_degree)+" and 'quadrature_degree', "+
                        "given during mesh reading, is "+str(
                        quadrature_degree))

                    # Adds the quadrature scheme to the dictionary of
                    # keyword arguments

                    keyword_arguments["quad_scheme"] = quadrature_scheme

                # Checks if the dimension was given, i.e. the number of
                # components in a vector element
                
                if "dimension" in element_dictionary:

                    dimension = element_dictionary["dimension"]

                    # Checks if the field type is 'vector'

                    if ("field type" in element_dictionary) and (
                    element_dictionary["field type"]!="vector") and (
                    element_dictionary["field type"]!="tensor"):

                        raise ValueError("'dimension' equal to "+str(
                        dimension)+" in the dictionary for the finite "+
                        "element of the field '"+str(field_name)+"'. Bu"+
                        "t the 'field type' of this field is '"+str(
                        element_dictionary["field type"])+"'. The param"+
                        "eter 'dimension' is allowed only when 'field "+
                        "type' is 'vector' or 'tensor'")

                    # If the field type is vector

                    if element_dictionary["field type"]=="vector":

                        # Adds the dimension to the dictionary of keyword
                        # arguments

                        keyword_arguments["dim"] = dimension

                    # Otherwise, it will be a tensor and, thus, the di-
                    # mension will be inserted into the space dimension

                    else: 

                        tensor_dimension = int(dimension)

                # Checks if the symmetry flag was given, i.e. whether a
                # tensor interpolated by this element should be symme-
                # tric or not
                
                if "symmetry" in element_dictionary:

                    symmetry = element_dictionary["symmetry"]

                    # Checks if the field type is 'tensor'

                    if ("field type" in element_dictionary) and (
                    element_dictionary["field type"]!="tensor"):

                        raise ValueError("'symmetry' equal to "+str(
                        symmetry)+" in the dictionary for the finite "+
                        "element of the field '"+str(field_name)+". Bu"+
                        "t the 'field type' of this field is '"+str(
                        element_dictionary["field type"])+". The param"+
                        "eter 'symmetry' is allowed only when 'field t"+
                        "ype' is 'tensor'")

                    # Adds the symmetry flag to the dictionary of key-
                    # word arguments

                    keyword_arguments["symmetry"] = symmetry

                # Checks if the keyword for the distribution of the no-
                # des of the element, 'variant', was given 
                
                if "variant" in element_dictionary:

                    variant = element_dictionary["variant"]

                    # Adds the variant to the dictionary of keyword ar-
                    # guments

                    keyword_arguments["variant"] = variant

                # Gets the element type (scalar, vector, tensor...)

                if "field type" in element_dictionary:

                    element_type = element_dictionary["field type"]

                    # If the field is a scalar-valued field

                    if element_type=="scalar":

                        # Creates the element

                        elements_dictionary[field_name] = FiniteElement(
                        interpolation_function, 
                        mesh_dataClass.mesh.ufl_cell(), 
                        polynomial_degree, **keyword_arguments)

                        # Adds the dimension as an empty tuple

                        fields_tensor_dimensions_dict[field_name] = ()

                    # If the field is a vector-valued field

                    elif element_type=="vector":

                        # Creates the element

                        elements_dictionary[field_name] = VectorElement(
                        interpolation_function, 
                        mesh_dataClass.mesh.ufl_cell(), 
                        polynomial_degree, **keyword_arguments)

                        # Adds the dimension as a single tuple

                        if "dim" in keyword_arguments:

                            fields_tensor_dimensions_dict[field_name] = (
                            keyword_arguments["dim"],)

                        else:

                            fields_tensor_dimensions_dict[field_name] = (
                            space_dimension,)

                    # If the field is a tensor-valued field

                    elif element_type=="tensor":

                        # If the tensor order is given

                        if "tensor order" in element_dictionary:

                            tensor_order = element_dictionary["tensor "+
                            "order"]

                            # Verifies if it is an integer

                            if not isinstance(tensor_order, int):

                                raise TypeError("'tensor order' in the"+
                                " dictionary of the element for field "+
                                "'"+str(field_name)+"' must be an inte"+
                                "ger. Currently, it is:\n"+str(
                                tensor_order))
                            
                            # Creates the dimension tuple

                            dimension_tuple = [tensor_dimension for (
                            index) in range(tensor_order)]

                            # Creates the element

                            elements_dictionary[field_name] = TensorElement(
                            interpolation_function, 
                            mesh_dataClass.mesh.ufl_cell(), 
                            polynomial_degree, tuple(dimension_tuple), 
                            **keyword_arguments)

                            # Adds the dimension as the dimension tuple

                            fields_tensor_dimensions_dict[field_name] = tuple(
                            dimension_tuple)

                        # Otherwise

                        else:

                            # Creates the element

                            elements_dictionary[field_name] = TensorElement(
                            interpolation_function, 
                            mesh_dataClass.mesh.ufl_cell(), 
                            polynomial_degree, **keyword_arguments)

                            # Adds the dimension as the default second-
                            # order tensor

                            fields_tensor_dimensions_dict[field_name] = (
                            tensor_dimension, tensor_dimension)

                    else:

                        raise NameError("There is no '"+str(element_type
                        )+"' field implemented. A field can be either "+
                        "'scalar', 'vector', or 'tensor' for the eleme"+
                        "nt to be dynamically generated")
                    
                else:

                    raise KeyError("There is no key 'field type' in th"+
                    "e dictionary to create finite elements.")
                
            # Updates the list of fields' names

            fields_names.append(field_name)
        
    # Returns the finite elements dictionary

    return_tuple = [elements_dictionary, fields_names]

    if get_dimension_of_each_field:

        return_tuple.append(fields_tensor_dimensions_dict)

    if get_dictionary_of_field_per_subdomain:

        return_tuple.append(field_per_subdomain_dict)

    return tuple(return_tuple)

# Defines a function to build a list of mesh restrictions to define
# fields only in a subdomain or a collection of them. For multifield 
# problems, fields that are present everywhere in the domain receive a
# restriction None

def construct_mesh_restrictions_list(field_per_subdomain_dict, 
fields_names, mesh_data_class):

    # Recovers the domain mesh function and the dictionary of physical
    # groups names to tags

    domain_mesh_function = mesh_data_class.domain_meshFunction

    physical_groups_name_to_tag = (
    mesh_data_class.domain_physicalGroupsNameToTag)

    mesh_object = mesh_data_class.mesh

    # Initializes the list of restrictions

    restrictions_list = []

    # Iterates over the list of fields names

    for field_name in fields_names:

        # Checks if this field is in the dictionary of restricted fields

        if field_name in field_per_subdomain_dict:

            # Gets the subdomain of the list of subdomains

            subdomain = field_per_subdomain_dict[field_name]

            # If the subdomain is a string or an integer, makes it a list

            if isinstance(subdomain, str):

                # Checks if it is a valid physical group name
                
                if not (subdomain in physical_groups_name_to_tag.keys()):

                    valid_physical_groups_names = ""

                    for key in physical_groups_name_to_tag.keys():

                        valid_physical_groups_names += "\n'"+str(key)+"'"

                    raise ValueError("The subdomain for the field '"+
                    str(field_name)+"' is a string, but it is not a va"+
                    "lid physical group name. Check the valid physical"+
                    " groups names:"+valid_physical_groups_names+"\n\n"+
                    "Currently, the given name is: "+str(subdomain))

                # Retrieves the tag

                subdomain = physical_groups_name_to_tag[subdomain]

            # Checks if the subdomain is an integer

            if isinstance(subdomain, int):

                # Checks if it is a valid physical group tag
                                
                if not (subdomain in physical_groups_name_to_tag.values(
                )):

                    valid_physical_groups_names = ""

                    for key in physical_groups_name_to_tag.values():

                        valid_physical_groups_names += "\n'"+str(key)+"'"

                    raise ValueError("The subdomain for the field '"+
                    str(field_name)+"' is an integer, but it is not a "+
                    "valid physical group tag. Check the valid physica"+
                    "l groups tags:"+valid_physical_groups_names+"\n\n"+
                    "Currently, the given tag is: "+str(subdomain))

                # Otherwise, constructs the mesh restriction and appends
                # to the list of mesh restrictions

                multiphenics_restriction = construct_mesh_restriction_from_physical_groups_tags(
                mesh_object, domain_mesh_function, subdomain)

                restrictions_list.append(multiphenics_restriction)

            # Checks if the subdomain is a list

            elif not isinstance(subdomain, list):

                raise TypeError("The key 'subdomain' to define a field"+
                " in a subdomain of the mesh, or in a collection of th"+
                "em, must be a string with the physical group's name, "+
                "or an integer with this physical group's tag; or a li"+
                "st of either options. Currently, 'subdomain' values: "+
                str(subdomain)+", whose type is "+str(type(subdomain)))

            # If it is a list, builds a new mesh function

            else:

                # Initializes a list of tags of the physical groups where
                # this field is defined

                physical_groups_tags = []

                # Iterates over the subdomains

                for subdomain_index, individual_subdomain in enumerate(
                subdomain):

                    # If it is a string, uses the dictionary of physical
                    # groups

                    if isinstance(individual_subdomain, str):

                        # Checks if it is a valid physical group name

                        if not (individual_subdomain in (
                        physical_groups_name_to_tag.keys())):

                            valid_physical_groups_names = ""

                            for key in physical_groups_name_to_tag.keys():

                                valid_physical_groups_names += "\n'"+str(
                                key)+"'"

                            raise ValueError("The "+str(subdomain_index+
                            1)+"-th name of the subdomain for the fiel"+
                            "d '"+str(field_name)+"' is a string, but "+
                            "it is not a valid physical group name. Ch"+
                            "eck the valid physical groups name:"+
                            valid_physical_groups_names+"\n\nCurrently"+
                            ", the given name is: "+str(
                            individual_subdomain))

                        # Retrieves the tag

                        physical_groups_tags.append(
                        physical_groups_name_to_tag[individual_subdomain])

                    # Otherwise, checks if it is an integer

                    elif isinstance(individual_subdomain, int):

                        # Checks if it is a valid physical group tag

                        if not (individual_subdomain in (
                        physical_groups_name_to_tag.values())):

                            valid_physical_groups_names = ""
                            
                            for key in physical_groups_name_to_tag.values():

                                valid_physical_groups_names += "\n'"+str(
                                key)+"'"

                            raise ValueError("The "+str(subdomain_index+
                            1)+"-th value of the subdomain for the fie"+
                            "ld '"+str(field_name)+"' is an integer, b"+
                            "ut it is not a valid physical group tag. "+
                            "Check the valid physical groups tags:"+
                            valid_physical_groups_names+"\n\nCurrently"+
                            ", the given tag is: "+str(
                            individual_subdomain))

                        # Saves the tag

                        physical_groups_tags.append(individual_subdomain)

                    # Otherwise, throws a type error

                    else:

                        valid_physical_groups_names = ""
                        
                        for key in physical_groups_name_to_tag.keys():

                            valid_physical_groups_names += "\n'"+str(key
                            )+"'"

                        raise ValueError("The "+str(subdomain_index+1)+
                        "-th value of the subdomain for the field '"+
                        str(field_name)+"' is not a string, nor an int"+
                        "eger. Thus, it is not a valid physical group "+
                        "reference. Check the valid physical groups na"+
                        "mes:"+valid_physical_groups_names+"\n\nCurren"+
                        "tly, the given value is: "+str(
                        individual_subdomain)+", whose type is "+str(
                        type(individual_subdomain)))

                # Creates and appends the mesh restrcition

                multiphenics_restriction = construct_mesh_restriction_from_physical_groups_tags(
                mesh_object, domain_mesh_function, physical_groups_tags)

                restrictions_list.append(multiphenics_restriction)

        # Otherwise, adds None as restriction

        else:

            restrictions_list.append(None)

    # Returns the list of restrictions

    return restrictions_list

# Defines a function to build mesh restrictions from physical groups 
# tags

def construct_mesh_restriction_from_physical_groups_tags(mesh_object,
domain_mesh_function, physical_groups_tags):

    # Gets the topological dimension of the mesh

    mesh_dimension = mesh_object.topology().dim()

    # Checks whether physical groups tags is a list

    physical_groups_tags_list = None

    if isinstance(physical_groups_tags, list):

        physical_groups_tags_list = physical_groups_tags 

    # Otherwise, makes it a list

    else:

        physical_groups_tags_list = [physical_groups_tags]

    # Initializes the multiphenics restriction

    multiphenics_restriction = multiphenics.MeshRestriction(mesh_object, 
    None)

    # Creates a boolean MeshFunction for each topological dimension

    for dimension in range(mesh_dimension+1):

        mesh_function = MeshFunction("bool", mesh_object, dimension)

        mesh_function.set_all(False)

        multiphenics_restriction.append(mesh_function)

    # Marks the entities belonging to the selected physical groups

    for element_index in cells(mesh_object):

        # If this element belongs to this physical group or list of phy-
        # sical groups

        if domain_mesh_function[element_index
        ] in physical_groups_tags_list:

            # Marks the cell

            multiphenics_restriction[mesh_dimension][element_index
            ] = True

            # Marks its lower-dimensional entities as well

            for dimension in range(mesh_dimension):

                for entity in entities(element_index, dimension):

                    multiphenics_restriction[dimension][entity] = True

    return multiphenics_restriction

########################################################################
#                        Time stepping classes                         #
########################################################################

# Defines an abstract class as template for the time-stepping algorithms

class TimeSteppingClasses(ABC):

    @abstractmethod

    # The following methods have the pass argument only because they 
    # will be defined in the child classes

    def update(self, time_value):

        pass

# Defines a class to store macroquantities as constants, then, it is up-
# dated during the time-stepping algorithm. This class retrieves the da-
# ta from txt files, convert them to lists and, then, uses them to as-
# sign to FEniCS constants

class MacroQuantitiesInTime(TimeSteppingClasses):

    def __init__(self, dictionary_VariablesToFiles, time_tolerance=1E-5):

        # Stores the dictionary of variables

        self.variables = dictionary_VariablesToFiles

        # Initializes a list of time keys. All the macro quantities must
        # have the same time points

        self.time_keys = []

        # Iterates through the dictionary of file names to read them in-
        # to lists

        for variable, file_name in self.variables.items():

            # Converts the lists into dictionaries

            self.variables[variable] = (file_tools.list_toDict(
            file_tools.txt_toList(file_name)))

            # Updates the time keys

            if len(self.time_keys)==0:

                self.time_keys = list(self.variables[variable].keys())

            # Otherwise, checks if the time keys are equal given a tole-
            # rance

            else:

                test_timeKeysConsistency(self.time_keys, list(
                self.variables[variable].keys()), time_tolerance=
                time_tolerance, variable_name=variable)

            # Initializes the variable in the class data structure to u-
            # se it after as class.variable. Uses FEniCS constant, so it
            # might be just assigned later to spare compilation time

            setattr(self, variable, Constant(self.variables[variable][
            self.time_keys[0]]))

    # Defines a function to update the macro quantitites given the cur-
    # rent time value

    def update(self, time_value):
        
        # Iterates through the variables

        for variable, variable_dataDict in self.variables.items():

            # Gets the keys of the variable data dictionary

            data_keys = list(variable_dataDict.keys())

            # Gets the closest key to the given time value

            time_key = numerical_tools.closest_numberInList(time_value,
            data_keys)

            # Gets the data value for this time step to the variable 
            # contained in this class with this variable's name. Uses 
            # the assign method, since this variables has already been
            # created as a fenics Constant

            getattr(self, variable).assign(Constant(variable_dataDict[
            time_key]))

            # Deletes this key-data pair from the data dictionary

            variable_dataDict.pop(time_key)

# Defines a function to test if the time keys are the same comparing the
# standard with a given set

def test_timeKeysConsistency(standard_timeKeys, compared_timeKeys, 
variable_name="NoGivenName", time_tolerance=1E-5):

    # Checks if it has the same number of points as the first
    # one

    if len(compared_timeKeys)!=len(standard_timeKeys):

        raise ValueError("All the macro quantities must have the same "+
        "number of time points. The first macro quantity had "+str(len(
        standard_timeKeys))+" time points, whereas quantity "+str(
        variable_name)+" has "+str(len(compared_timeKeys)+" time points"))
    
    # If they have the same number of time points, checks if
    # they are the same points

    for i in range(len(standard_timeKeys)):

        if (abs(standard_timeKeys[i]-compared_timeKeys[i])>
        time_tolerance):
            
            raise ValueError("The time points must be equal for all ma"+
            "cro quantities. The "+str(i)+"-th point of the first quan"+
            "tity is "+str(standard_timeKeys[i])+" whereas the same po"+
            "int in the "+str(variable_name)+" macro quantity is "+str(
            compared_timeKeys[i]))

# Defines a function to transform a key to ascii pattern

def convert_stringToASCII(string_toConvert):

    # Initializes the converted string

    converted_string = ""

    # Iterates through the characters

    for character in string_toConvert:

        # Checks if it is a space

        if character==" " or character==' ':

            # Substitutes the blank space for an underline

            converted_string += "_"

        # Checks if it is ascii. If the character encoding is larger
        # than 128, just ignore it, for it's not ascii

        elif ord(character)<128:

            converted_string += character

    # If the converted string is empty, returns a basic string

    if len(converted_string)==0:

        return "foo_variable"

    # Returns the string

    return converted_string

########################################################################
#     Creation and pre-evaluation of discontinuous function spaces     #
########################################################################

# Defines a function to create a R^3 -> R discontinuous function space
# and populates it with values using physical groups information. The 
# keys are the physical groups tags and the values are the values of the
# property to be interpolated using a function space

def physical_groupToDGSpace(physical_dictionary, mesh, mesh_function):

    # Creates a discontinuous Galerkin function space

    DG_functionSpace = FunctionSpace(mesh, "DG", 0)

    # Creates the function with parameters vector

    DG_function = Function(DG_functionSpace)

    # Iterates through the elements of the mesh

    for cell in cells(mesh):

        # Gets the physical group tag (numerical) to which this element 
        # belongs

        physical_groupTag = mesh_function[cell]

        # Iterates through the keys (physical groups numerical tags) and
        # the values of the physical dictionary

        #flag_test = True

        try:

            DG_function.vector()[cell.index()] = physical_dictionary[
            physical_groupTag]
            
        except:

            raise ValueError("The dictionary of properties "+str(
            physical_dictionary)+" does not contain the physical group"+
            " tag "+str(physical_groupTag))
            
    # Returns the function

    return DG_function