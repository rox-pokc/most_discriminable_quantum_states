## Codebase for [The most discriminable quantum states in the multicopy regime](https://arxiv.org/abs/2604.26927)

#### Maria Kvashchuk, Polina Chernyshova, Lucas E. A. Porto, Ties-A. Ohst, Lucas B. Vieira and Marco Túlio Quintino

This repository contains implementation of the lower bounds proposed in the paper.

The code is written in [Julia](https://julialang.org/) and uses [MOSEK](https://www.mosek.com) solver (can be substituted by any other).

Main algorithms:

- [Minimum-error state discrimination SDP](src/methods/min_error_discrimination.jl)  
    Implements primal and dual SDP formulations for computing the $k$-copy discriminability of a given set of $N$ qudit states.

    Main functions:
    - `find_discriminability_sdp(set, prior, d, N, k)`
    - `find_discriminability_dual_sdp(set, prior, d, N, k)`

- [Minimum-error state discrimination Gram matrix SDP approach](src/methods/min_error_discrimination.jl)  
    Implements primal and dual SDP formulations based on the Gram matrix representation for computing the $k$-copy discriminability of a given set of $N$ pure qudit states.
    Main functions:
    - `find_discriminability_gram_matrix_sdp(set, prior, d, N, k)`
    - `find_discriminability_dual_gram_matrix_sdp(set, prior, d, N, k)`

- [Gradient descent](src/methods/gradient_descent.jl)   
    Provided script yields numerical lower bounds on the maximal $k$-copy discriminability for specified values of $(d, N, k)$.

- [Grid search with SDP](src/grid_search.jl)    
    Provided script yields numerical lower bounds on the maximal $k$-copy discriminability for specified values of $(d, N, k)$.