using JuMP
using MosekTools
using LinearAlgebra

include("../utils/Utils.jl")

# for a given set of states find discr(set, k) using SDP
# objective function: maximize sum(prior[i] * M_i * rho_i^k) for i=1 to N
# constraints: POVM {M_i}
#   M_i >= 0 for every i
#   for i=1 to N sum(M_i) = I 
function find_discriminability_sdp(set::Vector{Matrix{ComplexF64}}, prior::Vector{Float64}, d::Int64, N::Int64, k::Int64)
    model = Model(Mosek.Optimizer)
    set_optimizer_attribute(model, "LOG", 0)
    
    POVM = [@variable(model, [1:d^k, 1:d^k] in HermitianPSDCone()) for _ in 1:N]
    @constraint(model, sum(POVM[i] for i in 1:N) == I(d^k))
    @objective(model, Max, sum(prior[i] * real(dot(POVM[i], kron_k_times(set[i], k))) for i in 1:N))
    optimize!(model)

    measurements = [value.(POVM[i]) for i in 1:N]
   
    return objective_value(model), measurements
end

# dual to the previous SDP
# objective function: minimize Tr(Y)
# constraints: 
#   Y >= prior[i] * rho_i^k for every i
function find_discriminability_dual_sdp(set::Vector{Matrix{ComplexF64}}, prior::Vector{Float64}, d::Int64, N::Int64, k::Int64)
    model = Model(Mosek.Optimizer)
    set_silent(model) 

    D = d^k

    @variable(model, Y[1:D, 1:D] in HermitianPSDCone())
    @objective(model, Min, sum(real(Y[t, t]) for t in 1:D))

    for i in eachindex(set)
        A = prior[i] * kron_k_times(set[i], k)
        A = Hermitian((A + A') / 2)
        @constraint(model, Y - A in HermitianPSDCone())
    end

    optimize!(model)

    return value.(Y)
end

# Gram matrix N X N matrix with entries
#   G_ij = <psi_i|psi_j>^k
function construct_gram_matrix(states::Vector{Vector{ComplexF64}}, k::Int64)
    gram = zeros(ComplexF64, length(states), length(states))
    for i in 1:length(states)
        for j in 1:length(states)
            gram[i, j] = (states[i]' * states[j])^k
        end
    end
    return gram
end

# for a given set of states find discr(set, k) using SDP with Gram matrix
# objective function: maximize sum(prior[i] * <psi_i|W_i|psi_i>) for i=1 to N
# constraints:
#   W_i >= 0 for every i
#   for i=1 to N sum(W_i) = G (sum up to Gram matrix)
function find_discriminability_gram_matrix_sdp(set::Vector{Vector{ComplexF64}}, prior::Vector{Float64}, d::Int64, N::Int64, k::Int64)
    model = Model(Mosek.Optimizer)
    set_optimizer_attribute(model, "LOG", 0)

    gram_matrix = construct_gram_matrix(set, k)

    W = [@variable(model, [1:N, 1:N] in HermitianPSDCone()) for _ in 1:N]
    @constraint(model, sum(W[i] for i in 1:N) == gram_matrix)
    @objective(model, Max, real(sum(prior[i] * W[i][i, i] for i in 1:N)))
    optimize!(model)
   
    return objective_value(model), value.(W)
end

# dual to the previous SDP
# objective function: minimize Tr(X*G)
# constraints: 
#   X >= prior[i] * |psi_i><psi_i| for every i
function find_discriminability_dual_gram_matrix_sdp(set::Vector{Matrix{ComplexF64}}, prior::Vector{Float64}, d::Int64, N::Int64, k::Int64)
    model = Model(Mosek.Optimizer)
    set_optimizer_attribute(model, "LOG", 0)
    
    gram_matrix = construct_gram_matrix(set, k)

    @variable(model, X[1:N, 1:N] in HermitianMatrixSpace())
    for i in 1:N
        A_i = zeros(ComplexF64, N, N)
        A_i[i, i] = prior[i]
        @constraint(model, Hermitian(X - A_i) in HermitianPSDCone())
    end
    @objective(model, Min, real(tr(X * gram_matrix)))

    optimize!(model)
   
    return objective_value(model), value.(X)
end