using LinearAlgebra
using Combinatorics

# function for computing PGM (pretty good measurements/square-root measurements) for a given set of states
# Construction:
# rho_avg = sum(prior[i] * rho_i^k) for i=1 to N
# M_i = rho_avg^(-1/2) * prior[i] * rho_i^k * rho_avg^(-1/2)
function pgm_measurements(states::Vector{Matrix{ComplexF64}}, prior::Vector{Float64}, k::Int64)
    k_times_states = [kron_k_times(state, k) for state in states]

    avg_states = zeros(ComplexF64, size(k_times_states[1]))
    for (prob, state) in zip(prior, k_times_states)
        avg_states += prob * state
    end

    vals, vecs = eigen(Hermitian(avg_states))
    vals = max.(vals, 1e-8)
    inv_sqrt_vals = Diagonal([1/sqrt(val) for val in vals])
    avg_states_inv_sqrt = vecs * inv_sqrt_vals * vecs'
    
    POVM = Matrix{ComplexF64}[]
    for (prob, state) in zip(prior, k_times_states)
        meas = avg_states_inv_sqrt * prob * state * avg_states_inv_sqrt
        push!(POVM, meas)
    end

    return POVM
end

function pgm_success_probability(states::Vector{Matrix{ComplexF64}}, prior::Vector{Float64}, POVM::Vector{Matrix{ComplexF64}})
    total = 0.0
    for (prob, state, meas) in zip(prior, states, POVM)
        total += prob * real(tr(meas * state))
    end
    return total
end