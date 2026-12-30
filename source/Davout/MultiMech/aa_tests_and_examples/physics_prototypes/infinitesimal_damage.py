# Routine to test a damage model in one-dimensional vector space

import numpy as np

from .....Davout.GraphUtilities.plotting_tools import plane_plot

from .....Davout.PythonicUtilities.path_tools import get_parent_path_of_file

# Defines a class for an infinitesimal 1D damage model

class InfinitesimalOneDimensionalDamage:

    def __init__(self, softening_function, initial_strain, young_modulus, 
    equivalent_stress, failure_tolerance=1E-6, implicit_parameters_theta=
    0.0, newton_raphson_maximum_iterations=100, dissipation_potential=
    None):

        self.young_modulus = young_modulus

        self.dissipation_potential = dissipation_potential

        self.failure_tolerance = failure_tolerance

        self.newton_raphson_maximum_iterations = (
        newton_raphson_maximum_iterations)

        self.implicit_parameters_theta = implicit_parameters_theta

        self.softening_function = softening_function

        # Initializes the damage strain and the maximum strain as the
        # initiation strain

        self.damage_strain = 0.0

        self.maximum_strain = None

        self.last_strain = initial_strain

        self.equivalent_stress = equivalent_stress

        self.beta = 1.0

        self.maximum_available_energy = (initial_strain*
        self.young_modulus*initial_strain)

    # Defines a function to update the internal variables and give the
    # stress

    def get_stress_and_update_variables(self, current_strain):

        # Gets the strain update direction

        strain_update_direction = 1.0*current_strain 

        if self.maximum_strain is not None:

            strain_update_direction -= self.maximum_strain

        # Suppose that the strain increment is purely within the elastic
        # regime. Thus, the damage strain is supposed to be the same as
        # the last available value

        undamaged_stress = self.young_modulus*current_strain

        undamaged_equivalent_stress, dq_dsigma = self.equivalent_stress(
        undamaged_stress)

        # Checks the failure function

        phi = ((self.beta*undamaged_equivalent_stress)-
        self.softening_function(self.damage_strain)[0])

        # If the failure function is less or equal to zero, returns the
        # stress

        if phi<=self.failure_tolerance:

            print("\nThe strain value of "+str(current_strain)+" is el"+
            "astic")

            self.last_strain = current_strain

            return self.beta*undamaged_stress 

        # Otherwise, the damage strain must be updated using a predictor-
        # corrector algorithm

        else:

            # If the maximum strain before damage is not evaluated yet,
            # calculate it

            if self.maximum_strain is None:

                L = 0.0

                for i in range(self.newton_raphson_maximum_iterations):

                    # Computes the stress

                    stress = self.young_modulus*(L*
                    strain_update_direction)

                    # Computes the equivalent stress

                    equivalent_stress, dq_dsigma = self.equivalent_stress(
                    stress)

                    # Computes the failure function

                    phi = ((self.beta*equivalent_stress)-
                    self.softening_function(self.damage_strain)[0])

                    if np.abs(phi)<self.failure_tolerance:

                        self.maximum_strain = (L*strain_update_direction)

                        print("\nThe maximum strain was found in "+str(i+1)+
                        " iterations of the previous Newton-Raphson scheme"+
                        ". The maximum strain is "+str(self.maximum_strain))

                        break

                    # Updates the length L

                    L -= phi/(self.beta*dq_dsigma*self.young_modulus*
                    strain_update_direction)

                # Updates the maximum strain

                self.maximum_strain = (L*strain_update_direction)

            # Iterates over the Newton-Raphson scheme to update the da-
            # mage strain delta

            delta_gamma = 0.0

            last_delta_gamma = 0.0

            new_beta = 1.0*self.beta

            flag_converged = False

            for i in range(self.newton_raphson_maximum_iterations):

                # Computes the current value of the maximum strain 

                current_maximum_strain = self.maximum_strain+(
                delta_gamma*strain_update_direction)

                # Computes the damage strain delta

                damage_strain_delta = np.sqrt(current_maximum_strain*
                current_maximum_strain)-np.sqrt(self.maximum_strain*
                self.maximum_strain)

                # Computes the damage strain

                current_damage_strain = (self.damage_strain+
                damage_strain_delta)

                print("dq_dsigma: "+str(dq_dsigma)+", damage_strain_de"+
                "lta: "+str(damage_strain_delta)+", maximum_strain: "+
                str(current_maximum_strain)+", damage_strain: "+str(
                current_damage_strain)+", delta_gamma: "+str(delta_gamma
                )+", strain_update: "+str(strain_update_direction))

                # Computes the last updated maximum strain

                last_maximum_strain = self.maximum_strain+(
                last_delta_gamma*self.implicit_parameters_theta*
                strain_update_direction)

                # Computes the last maximum stress

                last_maximum_stress = (new_beta*self.young_modulus*
                last_maximum_strain)

                # Computes the beta factor

                new_beta = (last_maximum_stress*current_maximum_strain
                )/(current_maximum_strain*self.young_modulus*
                current_maximum_strain)

                # Computes the maximum stress and the equivalent stress
                # for the beta calculation

                maximum_stress, dS_dAlpha = self.softening_function(
                current_damage_strain)

                equivalent_stress, dq_dsigma = self.equivalent_stress(
                self.young_modulus*current_maximum_strain) 

                # Computes the current value of the failure function

                phi = (new_beta*undamaged_equivalent_stress
                )-maximum_stress

                # If the failure function is less than the tolerance,
                # exits the Newton-Raphson procedure

                if phi<=self.failure_tolerance:

                    flag_converged = True

                    print("\nThe Newton-Raphson procedure to update th"+
                    "e damage strain was terminated in "+str(i+1)+" it"+
                    "erations\nThe current strain is "+str(
                    current_strain)+", and damage_strain_delta is "+str(
                    damage_strain_delta))

                    break 

                # Computes the derivative of the beta coefficient with 
                # respect to the delta gamma

                dBeta_dDelta_gamma = ((last_maximum_stress*
                strain_update_direction)/(current_maximum_strain*
                self.young_modulus*current_maximum_strain))

                dBeta_dDelta_gamma -= (2*((last_maximum_stress*
                current_maximum_strain)/((current_maximum_strain*
                self.young_modulus*current_maximum_strain)**2))*(
                strain_update_direction*self.young_modulus*
                current_maximum_strain))

                print("dBeta_dDelta_gamma: "+str(dBeta_dDelta_gamma))

                dS_dDelta_gamma = dS_dAlpha*(((self.maximum_strain*
                strain_update_direction)+(delta_gamma*
                strain_update_direction*strain_update_direction))/
                np.sqrt(current_maximum_strain*current_maximum_strain))

                print("dS_dAlpha: "+(str(dS_dAlpha)))

                print("dS_dDelta_gamma: "+str(dS_dDelta_gamma))

                # Assembles the derivative of the failure function

                dphi_dDelta_gamma = (undamaged_equivalent_stress*
                dBeta_dDelta_gamma)-dS_dDelta_gamma

                print("dphi_dDelta_gamma: "+str(dphi_dDelta_gamma))

                # Updates delta gamma using Newton-Raphson and stores the
                # last delta gamma

                last_delta_gamma = delta_gamma*1.0

                delta_gamma -= (phi/dphi_dDelta_gamma)

            # If the Newton-Raphson scheme did not converge, prints this
            # information

            if not flag_converged:

                print("\nThe Newton-Raphson procedure failed to conver"+
                "ge to update the damage strain in "+str(
                self.newton_raphson_maximum_iterations)+" iterations")

            # Otherwise, updates the damage strain and the maximum strain

            else:

                last_maximum_strain = self.maximum_strain*1.0

                self.maximum_strain += ((delta_gamma)*
                strain_update_direction)

                self.damage_strain += (np.sqrt(self.maximum_strain*
                self.maximum_strain)-np.sqrt(last_maximum_strain*
                last_maximum_strain))

            # Updates the beta coefficient

            self.beta = new_beta

            # Recomputes the stress
            
            stress = new_beta*undamaged_stress

            # Returns the stress

            self.last_strain = current_strain

            return stress

    # Defines a function to update the internal variables and give the
    # stress using dissipation potential

    def get_stress_and_update_variables_using_dissipation_potential(
    self, current_strain):

        # Gets the strain update direction

        strain_update_direction = 1.0*current_strain 

        if self.maximum_strain is not None:

            strain_update_direction -= self.maximum_strain

        # Suppose that the strain increment is purely within the elastic
        # regime. Thus, the damage strain is supposed to be the same as
        # the last available value

        undamaged_stress = self.young_modulus*current_strain

        maximum_elastic_energy = undamaged_stress*current_strain

        # Checks the failure function

        phi = ((self.beta*maximum_elastic_energy)-
        self.maximum_available_energy)

        # If the failure function is less or equal to zero, returns the
        # stress

        if phi<=self.failure_tolerance:

            print("\nThe strain value of "+str(current_strain)+" is el"+
            "astic")

            self.last_strain = current_strain

            return self.beta*undamaged_stress 

        # Otherwise, the damage strain must be updated using a predictor-
        # corrector algorithm

        else:

            # If the maximum strain before damage is not evaluated yet,
            # calculate it

            if self.maximum_strain is None:

                L = 0.0

                for i in range(self.newton_raphson_maximum_iterations):

                    # Computes the stress

                    stress = self.young_modulus*(L*
                    strain_update_direction)

                    # Computes the equivalent stress

                    equivalent_stress, dq_dsigma = self.equivalent_stress(
                    stress)

                    # Computes the failure function

                    phi = ((self.beta*equivalent_stress)-
                    self.softening_function(self.damage_strain)[0])

                    if np.abs(phi)<self.failure_tolerance:

                        self.maximum_strain = (L*strain_update_direction)

                        print("\nThe maximum strain was found in "+str(i+1)+
                        " iterations of the previous Newton-Raphson scheme"+
                        ". The maximum strain is "+str(self.maximum_strain))

                        break

                    # Updates the length L

                    L -= phi/(self.beta*dq_dsigma*self.young_modulus*
                    strain_update_direction)

                # Updates the maximum strain

                self.maximum_strain = (L*strain_update_direction)

            # Calculates the energy as if the material has not been da-
            # maged

            maximum_elastic_energy = (0.5*current_strain*
            self.young_modulus*current_strain)

            print("current_strain: "+str(current_strain))

            # Calculates the dissipation potential as a function of the
            # maximum energy

            dissipated_energy = self.dissipation_potential(
            maximum_elastic_energy)

            self.maximum_available_energy = (maximum_elastic_energy
            -dissipated_energy)

            # Updates the beta coefficient

            self.beta = 1.0-(dissipated_energy/maximum_elastic_energy)

            print("beta: "+str(self.beta))

            # Recomputes the stress
            
            stress = self.beta*undamaged_stress

            print("stress: "+str(stress)+"\n")

            # Returns the stress

            self.last_strain = current_strain

            return stress

# Test block

if __name__=="__main__":

    # Sets the failure criterion (equivalent stress) and the softening 
    # function

    def absolute_value_stress(stress):

        # Computes the derivative of the equivalent stress with res-
        # pect to the stress argument

        dq_dStress = 1.0

        if stress<0.0:

            dq_dStress = -1.0

        return np.abs(stress), dq_dStress

    def maximum_positive_stress(stress):

        # Computes the derivative of the equivalent stress with res-
        # pect to the stress argument

        dq_dStress = 1.0

        if stress<0.0:

            dq_dStress = 0.0

        return np.maximum(stress, 0.0), dq_dStress

    # Sets the initiation strain and the softening function

    initiation_strain = 2E-3

    young_modulus = 0.5E9

    initiation_stress = initiation_strain*young_modulus

    a_sensibility = 400.0

    softening_function = lambda x: (initiation_stress*np.exp(
    -a_sensibility*x), -a_sensibility*initiation_stress*np.exp(
    -a_sensibility*x))

    # Defines a function to compute the dissipation potential as a 
    # function of the maximum elastic energy density

    def dissipation_potential(maximum_elastic_energy):

        # Computes the initial maximum elastic energy

        print("young modulus: "+str(young_modulus))

        initial_maximum_elastic_energy = (0.5*initiation_strain*
        young_modulus*initiation_strain)

        # Computes the delta energy

        energy_delta = 2.0*((maximum_elastic_energy-
        initial_maximum_elastic_energy)/young_modulus)

        print("energy_delta: "+str(energy_delta))

        # Computes the accumulated strain

        alpha = np.sqrt((initiation_strain**2)+energy_delta
        )-initiation_strain

        print("alpha: "+str(alpha))

        print("softening_function: "+str(softening_function(alpha)[0]))

        # Computes the dissipation potential

        dissipated_energy = maximum_elastic_energy-(0.5*(
        softening_function(alpha)[0]*(initiation_strain+alpha)))

        print("dissipated_energy: "+str(dissipated_energy)+"\n")

        return dissipated_energy

    damage_class = InfinitesimalOneDimensionalDamage(softening_function,
    initiation_strain, young_modulus, absolute_value_stress, 
    dissipation_potential=dissipation_potential)

    # Gets some values of strain

    strain_points = np.concatenate([np.linspace(0.0, 4E-3, 10)])#, np.linspace(0.0, -4E-3, 10), 
    #np.linspace(-4E-3, -8E-3, 10), np.linspace(-8E-3, 0.0, 10)])

    # Gets the stress for each strain point

    stress_points = []

    for strain in strain_points:

        stress_points.append(
        damage_class.get_stress_and_update_variables_using_dissipation_potential(
        strain))

    # Converts the stress points to megapascals

    stress_points = (1.0E-6)*np.array(stress_points)

    # Plots the graph

    plane_plot(x_data=strain_points, y_data=stress_points, 
    highlight_points=True, file_name="damage_stress_strain.png",
    parent_path=get_parent_path_of_file(), x_label="$\\varepsilon$",
    y_label="$\\sigma\\;\\Brackets{\\mathrm{MPa}}$", latex_package=
    "LaTeXUtilities")

    print("\nThe softening function evaluated at the strain point "+str(
    4E-3)+" is "+str(softening_function(4E-3-initiation_strain)[0]))