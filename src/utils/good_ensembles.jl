include("Utils.jl")

fully_mixed = State(Float64(0), Float64(0), Float64(0))

ket_zero = State(Float64(1), Float64(0), Float64(0))
ket_one = State(Float64(1), Float64(pi), Float64(0))

function triangle()
    a = State(Float64(1), Float64(0), Float64(0))
    b = State(Float64(1), 2 * Float64(pi) / 3, Float64(0))
    c = State(Float64(1), 2 * Float64(pi) / 3, Float64(pi))
    return [a, b, c]
end

function square()
    a = State(Float64(1), Float64(0), Float64(0))
    b = State(Float64(1), 1 * Float64(pi) / 2, Float64(0))
    c = State(Float64(1), Float64(pi), Float64(0))
    d = State(Float64(1), 1 * Float64(pi) / 2, Float64(pi))
    return [a, b, c, d]
end

function pentagon()
    a = State(Float64(1), Float64(0), Float64(0))
    b = State(Float64(1), 2 * Float64(pi) / 5, Float64(0))
    c = State(Float64(1), 4 * Float64(pi) / 5, Float64(0))
    d = State(Float64(1), 2 * Float64(pi) / 5, Float64(pi))
    e = State(Float64(1), 4 * Float64(pi) / 5, Float64(pi))
    return [a, b, c, d, e]
end


function hexagon()
    a = State(Float64(1), Float64(0), Float64(0))
    b = State(Float64(1), 1 * Float64(pi) / 3, Float64(0))
    c = State(Float64(1), 2 * Float64(pi) / 3, Float64(0))
    d = State(Float64(1), Float64(pi), Float64(0))
    e = State(Float64(1), 1 * Float64(pi) / 3, Float64(pi))
    f = State(Float64(1), 2 * Float64(pi) / 3, Float64(pi))
    return [a, b, c, d, e, f]
end

function seven_gon()
    a = State(Float64(1), Float64(0), Float64(0))
    b = State(Float64(1), 2 * Float64(pi) / 7, Float64(0))
    c = State(Float64(1), 4 * Float64(pi) / 7, Float64(0))
    d = State(Float64(1), 6 * Float64(pi) / 7, Float64(0))
    e = State(Float64(1), 2 * Float64(pi) / 7, Float64(pi))
    f = State(Float64(1), 4 * Float64(pi) / 7, Float64(pi))
    g = State(Float64(1), 6 * Float64(pi) / 7, Float64(pi))
    return [a, b, c, d, e, f, g]
end

function tetrahedron()
    a = State(Float64(1), Float64(0), Float64(0))
    b = State(Float64(1), 2 * acos(1/sqrt(3)), Float64(0))
    c = State(Float64(1), 2 * acos(1/sqrt(3)), 2 * Float64(pi) / 3)
    d = State(Float64(1), 2 * acos(1/sqrt(3)), 4 * Float64(pi) / 3)
    return [a, b, c, d]
end

function bipyramid()
    a = State(Float64(1), Float64(0), Float64(0))
    b = State(Float64(1), 1 * Float64(pi) / 2, Float64(0))
    c = State(Float64(1), 1 * Float64(pi) / 2, 2 * Float64(pi) / 3)
    d = State(Float64(1), 1 * Float64(pi) / 2, 4 * Float64(pi) / 3)
    e = State(Float64(1), Float64(pi), Float64(0))
    return [a, b, c, d, e]
end

function octahedron()
    a = State(Float64(1), Float64(0), Float64(0))
    b = State(Float64(1), 1 * Float64(pi) / 2, Float64(0))
    c = State(Float64(1), 1 * Float64(pi) / 2, 1 * Float64(pi) / 2)
    d = State(Float64(1), 1 * Float64(pi) / 2, Float64(pi))
    e = State(Float64(1), 1 * Float64(pi) / 2, 3 * Float64(pi) / 2)
    f = State(Float64(1), Float64(pi), Float64(0))
    return [a, b, c, d, e, f]
end

function pentagonal_bipyramid()
    a = State(Float64(1), Float64(0), Float64(0))
    b = State(Float64(1), 1 * Float64(pi) / 2, Float64(0))
    c = State(Float64(1), 1 * Float64(pi) / 2, 1 * Float64(pi) / 5)
    d = State(Float64(1), 1 * Float64(pi) / 2, 2 * Float64(pi) / 5)
    e = State(Float64(1), 1 * Float64(pi) / 2, 3 * Float64(pi) / 5)
    f = State(Float64(1), 1 * Float64(pi) / 2, 4 * Float64(pi) / 5)
    g = State(Float64(1), Float64(pi), Float64(0))
    return [a, b, c, d, e, f, g]
end