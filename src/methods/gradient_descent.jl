using LinearAlgebra
using Random

include("../utils/Utils.jl")
include("../utils/good_ensembles.jl")
include("pgm.jl")

# This is the script for gradient descent algorithm 

# d - dimension of the system, i.e. here qubits
# N - number of states in a set
# k - amount of copies available of each state
const d = 2
const N = 4
const k = 2

# paramaters - an array containing measurements and states in vectorized format:
# Example: 
# M_i = [m11 + i*m'11 m12 + i*m'12 m13 + i*m'13; 
#        m21 + i*m'21 m22 + i*m'22 m23 + i*m'23;
#        m31 + i*m'31 m32 + i*m'32 m33 + i*m'33]
# rho_i = [r11 + i*r'11 r12 + i*r'12 r13 + i*r'13;
#          r21 + i*r'21 m22 + i*r'22 m23 + i*r'23;
#          r31 + i*r'31 r32 + i*r'32 m33 + i*r'33]
# paramaters = [Re(M_1) Img(M_1) Re(M_2) Img(M_2) ... Re(M_N) Img(M_N)
#               Re(rho_1) Img(rho_1) Re(rho_2) Img(rho_2) ... Re(rho_N) Img(rho_N)]
# parameters = [m11 m12 m13 m21 m22 m23 m13 m23 m33 m'11 m'12 m'13 m'21 m'22 m'23 m'13 m'23 m'33 ...
#               r11 r12 r13 r21 r22 r23 r13 r23 r33 r'11 r'12 r'13 r'21 r'22 r'23 r'13 r'23 r'33 ...]
# if states are real states can have only Re(rho) part
# if states are pure enough to have d length array for Re(|psi>) and Img(|psi>)
# length_parameters - the total length of parameters array
# offset_state - index in the paramaters where states begin
const length_parameters = N * 2 * d^k * d^k + N * 2 * d * d
const offset_state = d^k * d^k * 2 * N

# extract_object - extract object (measurement/state) from paramaters array
function extract_object(parameters::Vector{Float64}, index::Int64, offset::Int64, length::Int64)
    return [
        parameters[offset + (index - 1) * 2 * length * length + 1 : offset + (2 * index - 1) * length * length],
        parameters[offset + (2 * index - 1) * length * length + 1 : offset + index * 2 * length * length]
    ]
end

# upd_object - update object (measurement/state) in paramaters array
function upd_object(object::Vector{Vector{Float64}}, parameters::Vector{Float64}, index::Int64, offset::Int64, length::Int64)
    parameters[offset + (index - 1) * 2 * length * length + 1 : offset + (2 * index - 1) * length * length] = object[1]
    parameters[offset + (2 * index - 1) * length * length + 1 : offset + index * 2 * length * length] = object[2]
    return parameters
end

# valid POVM is
# M_i >= 0 for every i
# for i=1 to N sum(M_i) = I 
function make_valid_povm(parameters::Vector{Float64})
    sum_meas = zeros(ComplexF64, d^k, d^k)
    for i in 1:N
        meas_real, meas_img = extract_object(parameters, i, 0, d^k)
        meas = meas_real + im * meas_img

        matrix_meas = reshape(meas, d^k, d^k)' * reshape(meas, d^k, d^k)    # guarante PSD
        meas = vec(matrix_meas)

        parameters = upd_object([real(meas), imag(meas)], parameters, i, 0, d^k)

        sum_meas += matrix_meas
    end

    eigval_max = maximum(real(eigvals(sum_meas)))

    for i in 1:N    # guarante sum(M_i) <= I
        meas_real, meas_img = extract_object(parameters, i, 0, d^k)
        meas_real ./= eigval_max
        meas_img ./= eigval_max
        parameters = upd_object([meas_real, meas_img], parameters, i, 0, d^k)
    end
    return parameters
end

# valid quantum states are:
# rho_i >= 0 for every i
# Tr(rho_i) = 1 for every i
# if states are pure: vec_real, vec_img = extract_object(parameters, i, offset_state, d)
# psi = vec_real + im * vec_img
# psi ./= norm(psi) to guarantee <psi|psi> = 1
function make_valid_states(parameters::Vector{Float64})
    for i in 1:N
        state_real, state_img = extract_object(parameters, i, offset_state, d)
        state = state_real + im * state_img

        matrix_state = reshape(state, d, d)
        matrix_state = matrix_state' * matrix_state # guarante PSD
        matrix_state ./= tr(matrix_state)   # guarante Tr(rho) = 1
        state = vec(matrix_state) 

        parameters = upd_object([real(state), imag(state)], parameters, i, offset_state, d)
    end

    return parameters
end

# compute the objective function
# discr({rho_i}, k) = (1/N) * sum(M_i * rho_i^k) for i=1 to N
function objective_function(raw_parameters::Vector{Float64})

    parameters = make_valid_povm(copy(raw_parameters))
    parameters = make_valid_states(parameters)
    
    prior = [1/N for _ in 1:N]

    probability_success = 0

    sum_meas = zeros(ComplexF64, d^k, d^k)

    for i in 1:N
        meas_real, meas_img = extract_object(parameters, i, 0, d^k)
        meas_state = reshape(meas_real + im * meas_img, d^k, d^k)

        sum_meas += meas_state
        
        state_real, state_img = extract_object(parameters, i, offset_state, d)
        matrix_state = reshape(state_real + im * state_img, d, d)
        k_fold_matrix_state = kron_k_times(matrix_state, k)
        k_fold_state = vec(k_fold_matrix_state)

        probability_success += prior[i] * real(tr(meas_state * k_fold_matrix_state))
    end

    # enforces sum(M_i) to be as close to I as possible
    return probability_success * minimum(real(eigvals(sum_meas)))   
end

function finite_difference(parameters::Vector{Float64}; h=1e-10)
    gradient = zeros(Float64, length(parameters))
    for i in 1:length(parameters)
        parameters[i] += h
        func_next_value = objective_function(parameters)
        parameters[i] -= 2*h
        func_prev_value = objective_function(parameters)
        gradient[i] = (func_next_value - func_prev_value) / (2 * h) 

        parameters[i] += h
    end

    # the way of fixing one of the states
    # gradient = upd_object([[1.0, 0.0, 0.0, 0.0],[0.0, 0.0, 0.0, 0.0]], gradient, 1, offset_state, d)
    # gradient = upd_object([[0.5, 0.0, 0.0, 0.5],[0.0, 0.0, 0.0, 0.0]], gradient, 1, offset_state, d)

    return gradient
end

# probability from PGM measurement for comparison
function good_prob()
    pgm_meas = pgm_measurements([state.density_matrix for state in triangle()], [1/N for _ in 1:N], k)
    kstates = [kron_k_times(state.density_matrix, k) for state in triangle()]
    pgm_prob = pgm_success_probability(kstates, [1/N for _ in 1:N], pgm_meas)
    return pgm_prob
end 

function gradient_ascent()
    parameters = randn(Float64, length_parameters)

    # parameters = upd_object([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], parameters, 1, offset_state, d)
    # parameters = upd_object([[0.5, 0.0, 0.0, 0.5], [0.0, 0.0, 0.0, 0.0]], parameters, 1, offset_state, d)

    learning_rate = 0.1
    mean = zeros(Float64, length_parameters)
    variance = zeros(Float64, length_parameters)
    mean_bias_corrected = zeros(Float64, length_parameters)
    variance_bias_corrected = zeros(Float64, length_parameters)
    precision = 1e-8

    exp_decay_rate_mean = 0.9
    exp_decay_rate_variance = 0.999

    num_iterations = 10000

    optimal_objective = 0
    optimal_parameters = zeros(Float64, length_parameters)

    # good_probability = good_prob()

    # the treshold after which learning rate decreases for more precise numerical results
    threshold_learning_rate = 3 / 4 * num_iterations
    for i in 1:num_iterations
        grad = finite_difference(parameters)

        mean .= exp_decay_rate_mean .* mean .+ (1 - exp_decay_rate_mean) .* grad
        variance .= exp_decay_rate_variance .* variance .+ (1 - exp_decay_rate_variance) .* (grad .^ 2) 
        mean_bias_corrected .= mean ./ (1 - (exp_decay_rate_mean)^i)
        variance_bias_corrected .= variance ./ (1 - (exp_decay_rate_variance)^i)

        # correction factor for reducing learning rate for more precision
        correction_factor = 1
        if (i >= threshold_learning_rate)
            correction_factor = (1 - (i - threshold_learning_rate)/(num_iterations - threshold_learning_rate))^2
        end
        
        # updating parameters according to adam's upd rule (t is the iteration of algo): 
        # parameters[t] ← parameters[t-1] − learning_rate * mean_bias_corrected / (sqrt(variance_bias_corrected) + precision)
        parameters .= parameters .+ correction_factor .* learning_rate .* mean_bias_corrected ./ 
            (sqrt.(variance_bias_corrected) .+ precision)
        
        # update optimal values if needed
        objective = objective_function(parameters)
        if (objective > optimal_objective)
            optimal_objective = objective
            optimal_parameters = parameters
        end

        # outputing current result
        if (i % 100 == 0)
            println("iteration ", i, ", probability: ", optimal_objective)
        end

        # possible optimization of sropping out from checking bad samples:
        # if after half of iterations probability of sample is more than 15% below the PGM probability benchmark -> abandon
        # if (i >= 1 / 2 * num_iterations && abs(optimal_objective - good_probability) >= 0.15 * good_probability)
        #     println("not good sample, probability: ", optimal_objective)
        #     break
        # end
    end

    return [optimal_objective, optimal_parameters]
end

function bloch_angles(density_matrix)
    x = 2 * real(density_matrix[1,2])
    y = -2 * imag(density_matrix[1,2])
    z = real(density_matrix[1,1] - density_matrix[2,2])

    r = sqrt(x^2 + y^2 + z^2)

    polar = acos(clamp(z / r, -1, 1))
    azimuthal = atan(y, x)

    return r, polar, azimuthal
end

function run_samples()
    optimal_parameters = zeros(Float64, length_parameters)
    optimal_objective = 0

    amount_samples = 5

    for i in 1:amount_samples
        objective, parameters = gradient_ascent()

        if objective > optimal_objective
            optimal_parameters = parameters
            optimal_objective = objective
        end

        println(i, "/", amount_samples, " optimal for the moment: ", optimal_objective)
        println()

        optimal_parameters = make_valid_povm(optimal_parameters)
        optimal_parameters = make_valid_states(optimal_parameters)

        for j in 1 : N 
            meas_real, meas_img = extract_object(optimal_parameters, j, 0, d^k)
            # println("meas ", j)
            # show(stdout, "text/plain", round.(reshape(meas_real + im * meas_img, d^k, d^k), digits=4))
            # println()

            state_real, state_img = extract_object(optimal_parameters, j, offset_state, d)
            matrix_state = reshape(state_real + im * state_img, d, d)
            println("state ", j)
            show(stdout, "text/plain", round.(matrix_state, digits=4))
            println()

            radius, polar, azimuthal = bloch_angles(matrix_state)
            println(round.(radius, digits=4), " ", round.(polar / Float64(pi), digits=4), " ", round.(azimuthal / Float64(pi), digits=4))
        end
        println()
    end

    return [optimal_objective, optimal_parameters]
end

# run GD
optimal_objective, optimal_parameters = run_samples()

optimal_parameters = make_valid_povm(optimal_parameters)
optimal_parameters = make_valid_states(optimal_parameters)

# printing out the results
println("parameters in the end ", round.(optimal_parameters, digits = 4))
sum_meas = zeros(ComplexF64, d^k, d^k)
for j in 1 : N 
    meas_real, meas_img = extract_object(optimal_parameters, j, 0, d^k)
    println("meas ", j)
    show(stdout, "text/plain", round.(reshape(meas_real + im * meas_img, d^k, d^k), digits=4))
    println()
    println(round.(eigvals(reshape(meas_real + im * meas_img, d^k, d^k)), digits = 4))
    global sum_meas += reshape(meas_real + im * meas_img, d^k, d^k)

    state_real, state_img = extract_object(optimal_parameters, j, offset_state, d)
    matrix_state = reshape(state_real + im * state_img, d, d)
    println("state ", j)
    show(stdout, "text/plain", round.(matrix_state, digits=4))
    println()
    println(round.(eigvals(matrix_state), digits = 4))

    radius, polar, azimuthal = bloch_angles(matrix_state)
    println(round.(radius, digits=4), " ", round.(polar / Float64(pi), digits=4), " ", round.(azimuthal / Float64(pi), digits=4))
end
println()

println("prob in the end: ", optimal_objective)
