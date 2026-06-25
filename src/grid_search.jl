using Random
using Combinatorics

include("utils/Utils.jl")
include("utils/good_ensembles.jl")
include("methods/min_error_discrimination.jl")
include("methods/pgm.jl")

# This is the script for grid search algorithm 

# d - dimension of the system, i.e. here qubits
# N - number of states in a set
# k - amount of copies available of each state
d = 2
N = 4
k = 2

# generate search field of possible sets of states
# for pure states in each set first state can be fixed as ket zero for reducing repetitive sets up to rotation
function generate_ensembles(states::Vector{State}, N::Int64; ket_zero_fixed = false)
    if ket_zero_fixed
        return [
            [states[1]; combo]
            for combo in combinations(states[2:end], N-1)
        ]
    else
        return collect(combinations(states, N))
    end
end

# run SDP for search field
function process_ensembles(ensembles::Vector{Vector{State}}, d::Int64, N::Int64, k::Int64)
    prior = [1/N for _ in 1:N]

    results = Vector{DiscriminationResult}()
    i = 0
    # run SDP for each candidate set of states
    for ensemble in ensembles
        # p_success, measurements = find_discriminability_sdp([state.density_matrix for state in ensemble], prior, d, N, k)
        p_success, measurements = find_discriminability_gram_matrix_sdp([state.vector for state in ensemble], prior, d, N, k)
        push!(results, DiscriminationResult(p_success, ensemble, measurements))

        if (i % 1000 == 0)
            println("processed ", i, " out of ", length(ensembles))
        end

        i += 1
    end

    p_success_max = maximum(result.p_success for result in results)
    precision = 1e-6
    return [result for result in results if abs(p_success_max - result.p_success) <= precision]
end

function output_results(results::Vector{DiscriminationResult}, N::Int64, k::Int64, file)
    println(file, "amount of results: ", length(results))
    for result in first(results, 10)
        println(file, "p_success ", round.(result.p_success, digits=8))
        for state in result.ensemble
            println(file, round.(state.radius, digits=4), " ", round.(state.polar / Float64(pi), digits=4), " ", round.(state.azimuthal / Float64(pi), digits=4))
        end
        for meas in result.measurements
            show(file, "text/plain", round.(threshold_zero(meas), digits=6))
            println(file)
        end
        # for comparison: PGM vs Optimal
        # pgm_meas = pgm_measurements([state.density_matrix for state in result.ensemble], [1/N for _ in 1:N], k)
        # kstates = [kron_k_times(state.density_matrix, k) for state in result.ensemble]
        # pgm_prob = pgm_success_probability(kstates, [1/N for _ in 1:N], pgm_meas)
        # println(file, "pgm_success_probability ", round.(pgm_prob, digits=8))
        # for (i, M) in enumerate(pgm_meas)
        #     show(file, "text/plain", round.(threshold_zero(M), digits=8))
        #     println(file)

        # end
        println(file)
    end
end

file = stdout

states = generate_all_qubits()
println(file, "amount of states: ", length(states))
ensembles = generate_ensembles(states, N, ket_zero_fixed = true)
println(file, "amount of ensembles: ", length(ensembles))
best_results = process_ensembles(ensembles, d, N, k)
output_results(best_results, N, k, file)
