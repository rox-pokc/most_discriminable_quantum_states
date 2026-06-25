import Base: ==

struct State
    radius::Float64
    polar::Float64
    azimuthal::Float64
    density_matrix::Matrix{ComplexF64}
    bloch_vector::Vector{Float64} # only for pure qubits
    vector::Vector{ComplexF64} # only for pure
end

function State(radius::Float64, polar::Float64, azimuthal::Float64)
    density_matrix = get_density_matrix(radius, polar, azimuthal)
    bloch_vector = get_bloch_vector(polar, azimuthal)
    vector = get_vector(polar, azimuthal)
    return State(radius, polar, azimuthal, density_matrix, bloch_vector, vector)
end

function get_density_matrix(radius::Float64, polar::Float64, azimuthal::Float64)
    cos_polar = cos(polar)
    sin_polar = sin(polar)
    exp_pos_azimuthal  = cos(azimuthal) + im * sin(azimuthal)
    exp_neg_azimuthal = cos(azimuthal) - im * sin(azimuthal)

    return 1 / 2 * [
        1 + radius * cos_polar  radius * exp_neg_azimuthal * sin_polar;
        radius * exp_pos_azimuthal * sin_polar  1 - radius * cos_polar
    ]
end

function get_bloch_vector(polar::Float64, azimuthal::Float64)
    cos_polar = cos(polar)
    sin_polar = sin(polar)
    cos_azimuthal = cos(azimuthal)
    sin_azimuthal = sin(azimuthal)

    return [
        sin_polar * cos_azimuthal,
        sin_polar * sin_azimuthal,
        cos_polar
    ]
end

function get_vector(polar::Float64, azimuthal::Float64)
    cos_polar = cos(polar / 2)
    sin_polar = sin(polar / 2)
    cos_azimuthal = cos(azimuthal)
    sin_azimuthal = sin(azimuthal)

    return [
        cos_polar,
        (cos_azimuthal + im * sin_azimuthal) * sin_polar
    ]
end

function ==(a::State, b::State)
    return a.radius == b.radius &&
           a.polar == b.polar &&
           a.azimuthal == b.azimuthal
end

Base.hash(x::State, h::UInt) = hash((x.radius, x.polar, x.azimuthal), h)

function generate(radius_step::Int64, polar_step::Int64, azithumal_step::Int64)
    states = Vector{State}()

    if (radius_step == 1)
        start_radius = 1
    else
        start_radius = 0
    end

    for r in start_radius:radius_step #radius
        for i in 0:polar_step #polar
            for j in 0:azithumal_step #azimuthal
                state = State(Float64(1) * r / radius_step, i * Float64(pi) / polar_step, j * Float64(2 * pi) / azithumal_step)
                exists = false
                for existing_state in states 
                    if isapprox(state.density_matrix, existing_state.density_matrix)     
                        exists = true
                    end
                end
                if !exists
                    push!(states, state)
                end
            end
        end
    end

    return states
end

# GENERATING STATES WITH BLOCH SPHERE REPRESENTATION
function generate_all_qubits(; is_pure=true)
    if is_pure
        radius_step = 1
        polar_step = 5
        azithumal_step = 5
    else
        radius_step = 2
        polar_step = 4
        azithumal_step = 3
    end

    return generate(radius_step, polar_step, azithumal_step)
end

# GENERATING STATES IN XZ-PLANE - REBITS
function generate_rebits(; is_pure=true)
    if is_pure
        radius_step = 1
        polar_step = 20
    else
        radius_step = 2
        polar_step = 4
    end
    azithumal_step = 2

    return generate(radius_step, polar_step, azithumal_step)
end

# GENERATING STATES ON |0>-|1> - LINE - CLASSICAL STATES DIAGONALE IN Z-BASIS
function generate_classical_states(N::Int64)
    radius_step = 7
    polar_step = 1
    azithumal_step = 1

    return generate(radius_step, polar_step, azithumal_step)
end

# GENERATING EQUIDISTANT STATES ON |0>-|1> - LINE
function generate_classical_eq_dist_states(N::Int64)
    states = Vector{State}()

    radius = Float64(1)

    step = N 

    if N % 2 == 1
        push!(states, State(Float64(0), Float64(0), Float64(0)))
        for i in 1:N/2
            push!(states, State(i * 2 / (N - 1), Float64(0), Float64(0)))
            push!(states, State(i * 2 / (N - 1), Float64(pi), Float64(0)))
        end
    else
        push!(states, State(1 / (N - 1), Float64(0), Float64(0)))
        push!(states, State(1 / (N - 1), Float64(pi), Float64(0)))
        for i in 1:N / 2 - 1
            push!(states, State((1 + i * 2) / (N - 1), Float64(0), Float64(0)))
            push!(states, State((1 + i * 2) / (N - 1), Float64(pi), Float64(0)))
        end
    end

    return states
end