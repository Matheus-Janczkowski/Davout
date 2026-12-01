# Routine to get a subset of columns of the Schur decomposition using 
# optimization on the Stiefel manifold

import numpy as np

from slepc4py import SLEPc

from time import time

import tensorflow as tf

import tensorflow_probability as tfp

from .....Davout.DeepMech.tool_box.SVD_tools import HouseholderChainOperator, FakeLinearOperator

from .....Davout.GraphUtilities.plotting_tools import plane_plot

from .....Davout.PythonicUtilities.path_tools import get_parent_path_of_file

# Defines a class to test the concept of building a subset of columns of
# the Schur transformation matrix

class PartialSchurDecomposition:

    def __init__(self, matrix_to_be_decomposed, 
    triangularized_subspace_dimension, p_norm_exponent=2, dtype="float"+
    "64", n_iterations=10000, gradient_tolerance=1E-3, results_path=
    None, gradient_maximum_component_tolerance=1E-5, plot_loss_history=
    False, optimizer=None, learning_rate=1E-5, f_absolute_tolerance=1E-5):

        self.dtype = tf.as_dtype(dtype)

        self.matrix_to_be_decomposed = tf.constant(
        matrix_to_be_decomposed, dtype=self.dtype)

        self.p_norm_exponent = p_norm_exponent

        self.n_iterations = n_iterations

        self.gradient_tolerance = gradient_tolerance

        self.gradient_maximum_component_tolerance = (
        gradient_maximum_component_tolerance)

        self.f_absolute_tolerance = f_absolute_tolerance

        self.plot_loss_history = plot_loss_history

        if results_path is None:

            results_path = get_parent_path_of_file(
            function_calls_to_retrocede=1)

        self.results_path = results_path

        # Sets the optimizer
        
        if optimizer is None:

            self.optimizer = tf.keras.optimizers.Adam(learning_rate=
            learning_rate)

        else:

            self.optimizer = optimizer

        # Gets the original dimension

        self.original_dimension = self.matrix_to_be_decomposed.shape[0]

        # Checks if the dimension of the triangularized subspace is less
        # than the original vector space

        if triangularized_subspace_dimension>self.original_dimension:

            raise IndexError("'triangularized_subspace_dimension' is e"+
            "qual to "+str(triangularized_subspace_dimension)+". Where"+
            "as the original 'matrix_to_be_decomposed' has "+str(
            self.original_dimension)+" rows in 'PartialSchurDecomposit"+
            "ion'. 'triangularized_subspace_dimension' must be equal o"+
            "r less than that number of rows")

        self.triangularized_subspace_dimension = (
        triangularized_subspace_dimension)

        # Initializes the tensor of trainable variables. Each column
        # corresponds to a Householder vector

        self.trainable_householder_vectors = tf.Variable(
        tf.random.normal(shape=(self.triangularized_subspace_dimension,
        self.original_dimension), mean=0.0, stddev=1.0, dtype=self.dtype
        ))

        # Instantiates the class of the chain of Householder reflectors

        #self.chain_of_householder_reflectors_class = HouseholderChainOperator(
        #self.trainable_householder_vectors)

        self.chain_of_householder_reflectors_class = FakeLinearOperator(
        self.trainable_householder_vectors)

        """
        optimizer = tfp.optimizer.lbfgs_minimize(self.training_step,
        initial_position=initial_position,
        tolerance=1e-10,
        max_iterations=1000
        )"""

    # Defines a function to use the chain of Householder reflectors to
    # get the lower triangular matrix from the matrix to be decomposed

    def get_lower_triangular_matrix(self):

        # Multiplies the matrix to be diagonalized by the transposed 
        # orthogonal matrix to the left

        QtA_multiplication = self.chain_of_householder_reflectors_class.matmul(
        self.matrix_to_be_decomposed, adjoint=True)[
        :self.triangularized_subspace_dimension]

        # Multiplies by the factor to the right transposed to get a lower
        # triangular matrix

        return self.chain_of_householder_reflectors_class.matmul(
        tf.transpose(QtA_multiplication), adjoint=True)[
        :self.triangularized_subspace_dimension]

    def get_lower_triangular_matrix_from_transformation(self):

        # Gets the transformation matrix

        Q = self.get_transformation_matrix()

        AQ = tf.matmul(self.matrix_to_be_decomposed, Q)

        return tf.matmul(Q, AQ, adjoint_a=True)

    # Defines a function to get the transformation matrix

    def get_transformation_matrix(self):

        # Gets the transformation matrix by multiplying the chain of
        # Householder reflectors by the identity matrix

        return self.chain_of_householder_reflectors_class.matmul(
        tf.eye(self.original_dimension, num_columns=
        self.triangularized_subspace_dimension, dtype=self.dtype))

    # Defines a function to evaluate the loss function

    def evaluate_loss(self):

        # Gets the lower triangular matrix given by the partial Schur
        # decomposition 

        lower_triangular_matrix = self.get_lower_triangular_matrix_from_transformation()

        # Computes the norm of the upper triangular section of that ma-
        # trix. Excludes the diagonal 

        upper_triangular_part = (tf.linalg.band_part(
        lower_triangular_matrix, 0, -1)-tf.linalg.band_part(
        lower_triangular_matrix, 0, 0))

        upper_triangular_norm = tf.reduce_sum(tf.abs(
        upper_triangular_part)**self.p_norm_exponent)**(1.0/
        self.p_norm_exponent)

        return upper_triangular_norm

    # Defines a function to compute the gradient of  the loss function

    @tf.function
    def training_step(self):

        # Computes the gradient tape

        with tf.GradientTape() as tape:

            # Computes the loss function

            loss = self.evaluate_loss()

        # Computes the gradients

        dloss_dH = tape.gradient(loss, 
        self.trainable_householder_vectors)

        # Applies the gradient vector to the optimizer

        self.optimizer.apply_gradients([(dloss_dH, 
        self.trainable_householder_vectors)])

        return loss, dloss_dH

    # Defines a function for the optimization loop using ADAM

    def optimization_loop(self):

        self.gradient_norm = None
        
        self.gradient_maximum_component = None

        # Sets a flag to tell if the iteration process converged

        self.converged_optimization = False

        # Iterates over the iterations of the optimization procedure

        for i in range(self.n_iterations):

            # Computes the loss and the gradient

            loss, gradient = self.training_step()

            # Appends the loss history

            self.loss_history.append(loss.numpy())

            # Checks the gradient tolerances

            self.gradient_norm = tf.linalg.norm(gradient).numpy()

            self.gradient_maximum_component = tf.reduce_max(tf.abs(
            gradient)).numpy()

            if self.gradient_norm<self.gradient_tolerance or (
            self.gradient_maximum_component<(
            self.gradient_maximum_component_tolerance)):

                self.converged_optimization = i+1

                print("\nThe parameters of the quadratic approximation"+
                " were fit in "+str(i+1)+" iterations. The gradient no"+
                "rm is "+str(self.gradient_norm)+"; whereas the maximu"+
                "m component of the gradient is "+str(
                self.gradient_maximum_component))

                break

        # Sets the range of iterations to be plotted

        self.plot_range_of_iterations = np.arange(start=1, stop=
        self.converged_optimization+1)

    # Defines the optimization loop using L-BFGS

    def optimization_loop_lbfgs(self):

        # Computes the loss before optimization
        
        loss, _ = self.training_step()
        
        # Appends the loss history

        self.loss_history.append(loss.numpy())

        # Defines the objective and gradient function

        @tf.function
        def value_and_gradients_function(parameters):

            return self.value_and_gradients_function(parameters)

        # Gets the initial parameter vector

        initial_position = tf.reshape(self.trainable_householder_vectors,
        [-1])

        # Runs the L-BFGS optimization

        results = tfp.optimizer.lbfgs_minimize(
        value_and_gradients_function=value_and_gradients_function, 
        initial_position=initial_position, tolerance=
        self.gradient_tolerance, max_iterations=self.n_iterations,
        num_correction_pairs=10, f_absolute_tolerance=
        self.f_absolute_tolerance)

        # Updates the trainable Householder vectors with the final
        # optimization parameters

        final_householder_vectors = tf.reshape(results.position,
        self.trainable_householder_vectors.shape)

        self.trainable_householder_vectors.assign(
        final_householder_vectors)

        # Gets the final loss and gradient

        final_loss = results.objective_value

        final_gradient = results.objective_gradient

        # Stores the final loss

        self.loss_history.append(final_loss.numpy())

        # Gets the optimization information

        n_iterations = results.num_iterations.numpy()

        self.gradient_norm = tf.linalg.norm(final_gradient).numpy()

        self.gradient_maximum_component = tf.reduce_max(tf.abs(
        final_gradient)).numpy()

        if n_iterations==self.n_iterations:

            self.converged_optimization = False 

        else:

            self.converged_optimization = n_iterations

        # Sets the range of iterations to be plotted

        self.plot_range_of_iterations = np.arange(start=1, stop=3)

    # Defines a function to fit the parameters using an optimization 
    # problem

    def get_schur_vectors_using_optimization(self):

        # Measures the running time

        initial_time = time()

        # Initializes a vector of the loss

        self.loss_history = []

        # Calls the optimization loop

        #self.optimization_loop()

        self.optimization_loop_lbfgs()

        # If the maximum number of iterations was used

        if self.converged_optimization==False:
        
            print("\nThe parameters of the partial Schur triangulariza"+
            "tion were fit using the maximum number of iterations, "+str(
            self.n_iterations)+".\nThe gradient norm is "+str(
            self.gradient_norm)+"; whereas the maximum omponent of the"+
            " gradient is "+str(self.gradient_maximum_component)+"\nNe"+
            "ither tolerances were met")

            # Updates thes converged optimization to the maximum number 
            # of iterations

            self.converged_optimization = self.n_iterations

        print("\nThe initial loss was "+str(self.loss_history[0])+"\nA"+
        "fter "+str(self.converged_optimization)+" iterations the fina"+
        "l loss was "+str(self.loss_history[-1])+"\n"+str(
        self.triangularized_subspace_dimension)+" vectors were used fo"+
        "r triangularization")

        # Saves the triangular matrix into the class, but transposes it
        # to become upper triangular

        self.upper_triangular_matrix = tf.transpose(
        self.get_lower_triangular_matrix())

        print("\nThe shape of the triangularized matrix is: "+str(
        self.upper_triangular_matrix.shape))

        # Also saves into the class the orthogonal transformation matrix
        # given by the chain of Householder reflectors

        self.transformation_matrix = self.get_transformation_matrix()

        print("\nThe scheme to get the partial Schur decomposition usi"+
        "ng an optimization problem took "+str(time()-initial_time)+" "+
        "seconds")

        # Plots the loss history

        if self.plot_loss_history:

            plane_plot("partial_schur_loss_history.png", x_data=
            self.plot_range_of_iterations, y_data=self.loss_history, 
            parent_path=self.results_path)

    # Defines a function to get the loss function and the gradient vector
    # as a flat tensor

    def value_and_gradients_function(self, parameters):

        # Reshapes the parameter vector into the original Householder
        # vectors matrix

        householder_vectors = tf.reshape(parameters,
        self.trainable_householder_vectors.shape)

        # Updates the trainable parameters

        self.trainable_householder_vectors.assign(householder_vectors)

        # Computes the loss and its gradients

        with tf.GradientTape() as tape:

            loss = self.evaluate_loss()

        gradient = tape.gradient(loss, 
        self.trainable_householder_vectors)

        # Flattens the gradient

        gradient = tf.reshape(gradient, [-1])

        return loss, gradient

# Testing block

if __name__=="__main__":

    # Gets a matrix 

    n = 200

    triangularized_subspace_dimension = 4

    B = tf.random.normal((n, n), dtype=tf.float64)

    A = tf.matmul(B, B, adjoint_a=True)+(1E-6*tf.eye(n, dtype=
    tf.float64))

    # Instantiates the class for the partial Schur decomposition using
    # an optimization problem in the Stiefel manifold

    partial_schur_class = PartialSchurDecomposition(A, 
    triangularized_subspace_dimension, plot_loss_history=True, 
    learning_rate=1E-4, p_norm_exponent=6)

    # Calls the optimization procedure

    """
    partial_schur_class.get_schur_vectors_using_optimization()

    print("\nThe triangularized matrix is:\n"+str(
    partial_schur_class.upper_triangular_matrix.numpy()))

    # Gets the eigenvalues of the original matrix

    A_eigenvalues = np.sort(np.linalg.eigvals(A))[0:partial_schur_class.triangularized_subspace_dimension]

    print("\nThe eigenvalues of A are:\n"+str(A_eigenvalues.tolist()))

    from petsc4py import PETSc
    from slepc4py import SLEPc

    # Convert the TensorFlow tensor into a NumPy array
    A_numpy = np.asarray(
        A.numpy(),
        dtype=PETSc.ScalarType,
        order="F"
    )

    # Convert the NumPy array into a PETSc dense matrix
    A_petsc = PETSc.Mat().createDense(
        A_numpy.shape,
        array=A_numpy,
        comm=PETSc.COMM_SELF
    )

    # Configure the SLEPc eigensolver
    eps = SLEPc.EPS().create(comm=PETSc.COMM_SELF)

    eps.setOperators(A_petsc)
    eps.setProblemType(SLEPc.EPS.ProblemType.NHEP)
    eps.setType(SLEPc.EPS.Type.KRYLOVSCHUR)

    eps.setDimensions(nev=partial_schur_class.triangularized_subspace_dimension)
    eps.setWhichEigenpairs(SLEPc.EPS.Which.SMALLEST_MAGNITUDE)

    eps.solve()

    from scipy.linalg import schur

    invariant_subspace = eps.getInvariantSubspace()

    # Assemble the orthonormal basis as a NumPy matrix
    V = np.column_stack([
        vector.getArray(readonly=True).copy()
        for vector in invariant_subspace
    ])

    print("Invariant subspace shape:", V.shape)

    # Reduced matrix
    A_reduced = V.conj().T @ A_numpy @ V

    A_reduced_string = "["

    for row in A_reduced:

        A_reduced_string += str(row.tolist())+"\n"

    A_reduced_string = A_reduced_string[0:-1]+"]"

    #print("\nA_reduced:\n"+A_reduced_string)

    # Schur decomposition of the reduced matrix
    T_k, Z = schur(
        A_reduced,
        output="real" if np.isrealobj(A_numpy) else "complex"
    )

    # Transformation matrix associated with the triangularized form
    Q_k = V @ Z"""

    import numpy as np
    from scipy.linalg import solve_sylvester,sqrtm

    n = 300

    n_iterations = 15

    K_bar = np.random.randn(n,n)

    K_bar = np.einsum('ik,jk->ij', K_bar, K_bar)

    C_bar = np.random.randn(n,n)

    C_bar = 1E-5*np.einsum('ik,jk->ij', C_bar, C_bar)

    C_bar_norm = np.linalg.norm(C_bar)

    K_bar_norm = np.linalg.norm(K_bar)

    zero_matrix = np.zeros_like(C_bar)

    coef = 0.5*(np.emath.sqrt((C_bar_norm**2)-(4*K_bar_norm)))

    initial_time = time()

    X = (0.5*C_bar)+(0.5*sqrtm(np.einsum('ik,jk->ij', C_bar, C_bar)-(4.0*K_bar)))

    #X = (coef*np.eye(K_bar.shape[0]))+(0.5*C_bar)

    for i in range(n_iterations):

        residual = np.einsum('ik,kj->ij', X, (X-C_bar))+K_bar

        if np.max(np.abs(residual))<1E-4:

            print("\nFinished in "+str(i+1)+" iterations")

            break

        delta_X = solve_sylvester(X, X-C_bar, -residual)

        X += delta_X

    print("\nTime: "+str(time()-initial_time))

    print("Residual:", residual)

    print("\nThe residual of np.real(X)-0.5*C_bar: "+str(np.max(np.abs(
    np.real(X)-(0.5*C_bar)))))