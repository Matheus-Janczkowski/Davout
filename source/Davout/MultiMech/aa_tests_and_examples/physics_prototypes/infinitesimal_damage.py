# Routine to test a damage model in one-dimensional vector space

import numpy as np

from .....Davout.GraphUtilities.plotting_tools import plane_plot

from .....Davout.PythonicUtilities.path_tools import get_parent_path_of_file

# Defines a class for an infinitesimal 1D damage model

class InfinitesimalOneDimensionalDamage:

    def __init__(self, softening_function, initiation_strain, 
    failure_tolerance=1E-6, newton_raphson_maximum_iterations=100):

        self.failure_tolerance = failure_tolerance

        self.newton_raphson_maximum_iterations = (
        newton_raphson_maximum_iterations)

        self.initiation_strain = initiation_strain

        self.softening_function = softening_function

        # Initializes the damage strain

        self.damage_strain = 0.0

        # Defines the equivalent stress as the absolute value

        def absolute_value_stress(stress):

            # Computes the derivative of the equivalent stress with res-
            # pect to the stress argument

            dq_dStress = 1.0

            if stress<0.0:

                dq_dStress = -1.0

            return np.abs(stress), dq_dStress

        self.equivalent_stress = absolute_value_stress

        # Sets the Young modulus as a function of the maximum stress and
        # the initiation strain

        def stress_based_young_modulus(damage_strain):

            # Gets the maximum stress and its derivative with respect to
            # the damage strain

            maximum_stress, dS_dEpsilonDamage = self.softening_function(
            damage_strain)

            # Computes the equivalent Young modulus

            young_modulus = maximum_stress/(self.initiation_strain+
            damage_strain)

            # Computes the derivative of the Young modulus with respect
            # to the damage strain

            dYoung_dEpsilonDamage = (dS_dEpsilonDamage/(damage_strain+
            self.initiation_strain))-(maximum_stress/((damage_strain+
            self.initiation_strain)**2))

            return young_modulus, dYoung_dEpsilonDamage

        self.young_modulus = stress_based_young_modulus

    # Defines a function to update the internal variables and give the
    # stress

    def get_stress_and_update_variables(self, current_strain):

        # Suppose that the strain increment is purely within the elastic
        # regime. Thus, the damage strain is supposed to be the same as
        # the last available value

        current_young_modulus, _ = self.young_modulus(self.damage_strain)

        stress = current_young_modulus*(current_strain)

        equivalent_stress, _ = self.equivalent_stress(stress)

        # Checks the failure function

        phi = equivalent_stress-self.softening_function(
        self.damage_strain)[0]

        # If the failure function is less or equal to zero, returns the
        # stress

        if phi<=self.failure_tolerance:

            print("\nThe strain value of "+str(current_strain)+" is el"+
            "astic")

            return stress 

        # Otherwise, the damage strain must be updated using a predictor-
        # corrector algorithm

        else:

            # Initializes the damage strain update step

            damage_strain_delta = 0.0

            # Iterates over the Newton-Raphson scheme to update the da-
            # mage strain delta

            flag_converged = False

            for i in range(self.newton_raphson_maximum_iterations):

                # Computes the current value of the failure function

                young_modulus, dYoung = self.young_modulus(
                self.damage_strain+damage_strain_delta)

                maximum_stress, dS = self.softening_function(
                self.damage_strain+damage_strain_delta)

                equivalent_stress, dq_dsigma = self.equivalent_stress(
                young_modulus*current_strain)

                phi = equivalent_stress-maximum_stress

                # If the failure function is less than the tolerance,
                # exits the Newton-Raphson procedure

                if phi<=self.failure_tolerance:

                    flag_converged = True

                    print("\nThe Newton-Raphson procedure to update th"+
                    "e damage strain was terminated in "+str(i+1)+" it"+
                    "erations\nThe current strain is "+str(
                    current_strain))

                    break 

                # Otherwise, uses the Newton-Raphson approximation

                damage_strain_delta += phi/(dS-(dq_dsigma*dYoung*
                current_strain))

            # If the Newton-Raphson scheme did not converge, prints this
            # information

            if not flag_converged:

                print("\nThe Newton-Raphson procedure failed to conver"+
                "ge to update the damage strain in "+str(
                self.newton_raphson_maximum_iterations)+" iterations")

            # Otherwise, updates the damage strain

            else:

                self.damage_strain += damage_strain_delta

            # Recomputes the stress

            current_young_modulus, _ = self.young_modulus(
            self.damage_strain)
            
            stress = current_young_modulus*(current_strain)

            # Returns the stress

            return stress

# Test block

if __name__=="__main__":

    # Sets the initiation strain and the softening function

    initiation_strain = 2E-3

    softening_function = lambda x: (1E6*np.exp(-200.0*x), -200E6*np.exp(
    -200.0*x))

    damage_class = InfinitesimalOneDimensionalDamage(softening_function,
    initiation_strain)

    # Gets some values of strain

    strain_points = np.concatenate([np.linspace(0.0, 4E-3, 10),
    np.linspace(4E-3, 0.0, 10)])

    # Gets the stress for each strain point

    stress_points = []

    for strain in strain_points:

        stress_points.append(
        damage_class.get_stress_and_update_variables(strain))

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