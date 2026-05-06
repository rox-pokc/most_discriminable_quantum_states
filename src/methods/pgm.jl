using LinearAlgebra
using Combinatorics

function pgm_measurements(states::Vector{Matrix{ComplexF64}}, prior::Vector{Float64}, k::Int64)
    k_times_states = [kron_k_times(state, k) for state in states]

    prob_sum = zeros(ComplexF64, size(k_times_states[1]))
    for (prob, state) in zip(prior, k_times_states)
        prob_sum += prob * state
    end

    vals, vecs = eigen(Hermitian(prob_sum))
    vals = max.(vals, 1e-8)
    inv_sqrt_vals = Diagonal([1/sqrt(val) for val in vals])
    prob_sum_inv_sqrt = vecs * inv_sqrt_vals * vecs'
    
    POVM = Matrix{ComplexF64}[]
    for (prob, state) in zip(prior, k_times_states)
        meas = prob_sum_inv_sqrt * prob * state * prob_sum_inv_sqrt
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