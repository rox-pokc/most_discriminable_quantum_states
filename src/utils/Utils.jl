include("State.jl")

function threshold_zero(A::AbstractArray, ϵ=1e-5)
    return map(x -> abs(x) < ϵ ? 0.0 : x, A)
end

struct DiscriminationResult
    p_success::Float64
    ensemble::Vector{State}                  
    measurements::Vector{Matrix{ComplexF64}}
end

function add_pair!(groups, a::State, b::State, third::State)
    key  = (a, b)
    rkey = (b, a)

    if haskey(groups, key)
        push!(groups[key], third)
    elseif haskey(groups, rkey)
        push!(groups[rkey], third)
    else
        groups[key] = Set([third])
    end
end

function post_process(best_results::Vector{DiscriminationResult})
    groups = Dict{Tuple{State, State}, Set{State}}()

    for res in best_results
        s1 = res.ensemble[1]
        s2 = res.ensemble[2]
        s3 = res.ensemble[3]

        add_pair!(groups, s1, s2, s3)
        add_pair!(groups, s1, s3, s2)
        add_pair!(groups, s2, s3, s1)
    end

    return groups
end

function kron_k_times(density_matrix::Matrix{ComplexF64}, k::Integer)
    tensor_product = density_matrix
    for i in 1:k-1
        tensor_product = kron(tensor_product, density_matrix)
    end
    return tensor_product
end

function fidelity(first::State, second::State)
    return abs(dot(first.vector, second.vector))^2
end

function sym_spaces_bound(d::Int64, N::Int64, k::Int64)
    return binomial(k + d - 1, k) / N
end

function bsb_bound(d::Int64, N::Int64, k::Int64)
    bound = 0
    for i in 0:k
        bound += binomial(k, i) * ((k - i) / k)^(k - i) * (i / k)^i
    end
    return bound / N
end

function swap_operator(d)
    F = zeros(ComplexF64, d^2, d^2)

    for i in 1:d
        for j in 1:d
            row = (j - 1) * d + i
            col = (i - 1) * d + j
            F[row, col] = 1
        end
    end

    return F
end