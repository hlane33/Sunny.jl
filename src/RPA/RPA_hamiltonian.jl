
function lor(x, Γ)
    return (Γ/2) / (π*(x^2+(Γ/2)^2))
end

function get_bound_from_tol(tol,Γ)
    return sqrt(2Γ -π*(Γ^2)*tol)/(2*sqrt(tol*π))
end

function fermi(E, μ, kT)
    return 1 / (exp((E - μ) / kT) + 1)
end


"""
    MeanFieldTheory(sys::ElectronicSystem; filling=nothing, electrons_per_cell=nothing,
                    kT, dq=0.01, init=:random, mixing=0.5, tol=1e-8, maxiters=1000,
                    verbose=false)

Solve the Hartree mean-field equations for the Hubbard model defined on `sys`
by [`set_hopping!`](@ref), [`set_onsite_potential!`](@ref) and
[`set_hubbard!`](@ref). The interaction ``U n_{i↑} n_{i↓}`` is decoupled as
``U (⟨n_{i↓}⟩ n_{i↑} + ⟨n_{i↑}⟩ n_{i↓})``, and the densities
``⟨n_{iσ}⟩`` are iterated to self-consistency at fixed electron count.

Specify exactly one of `filling`, the mean number of electrons per site (from 0
to 2), or `electrons_per_cell`, the number of electrons per chemical cell. The
chemical potential is solved at temperature `kT > 0`.

Brillouin-zone integrals use a regular grid with spacing `dq` in reciprocal
lattice units of the system cell, along directions with hopping. The level
spacing near the Fermi energy should be small compared to `kT`; otherwise
occupations become quantized and the iteration can stall in a spurious state.

The initial guess is selected by `init`: `:random` (seeded from the system
RNG), `:uniform` (paramagnetic, unpolarized), or `:system` (the values set with
[`set_mean_field!`](@ref)). Ordered states with a supercell may require a
symmetry-breaking guess. Each iteration keeps a fraction `mixing` of the new
densities; reduce it if the iteration oscillates.

The results are stored in fields `mean_fields` (an array matching
`sys.mean_fields`, each entry ``(⟨n_↑⟩, ⟨n_↓⟩)``), `μ`, `converged` and
`residual`. Bands are available from [`dispersion`](@ref).
"""
struct MeanFieldTheory
    sys         :: ElectronicSystem  # Flattened system, dims = (1, 1, 1)
    qs          :: Vector{Vec3}      # Integration grid, RLU of flattened cell
    nelec       :: Float64           # Electrons per flattened cell
    kT          :: Float64
    μ           :: Float64
    mean_fields :: Array{Vec2, 4}    # Same layout as the user's system
    converged   :: Bool
    iterations  :: Int
    residual    :: Float64
end

function Base.show(io::IO, ::MIME"text/plain", mft::MeanFieldTheory)
    status = mft.converged ? "converged in $(mft.iterations) iterations" : "NOT converged (residual $(mft.residual))"
    Na = nsites(mft.sys)
    println(io, "MeanFieldTheory, $Na site$(Na == 1 ? "" : "s"), $(mft.nelec) electrons, kT = $(mft.kT)")
    print(io, "μ = $(mft.μ), $status")
end

# Regular grid in RLU of the flattened cell, sampling only directions along
# which some hopping wraps the cell boundary.
function mean_field_q_grid(sys::ElectronicSystem, dq)
    n = round(Int, 1 / dq, RoundUp)
    wraps = [false, false, false]
    for int in sys.interactions_union, coupling in int.pair
        @. wraps = wraps || !iszero(coupling.bond.n)
    end
    qα = [w ? (0:n-1) / n : [0.0] for w in wraps]
    return vec([Vec3(q) for q in Iterators.product(qα...)])
end

# Total electron count per cell for chemical potential μ
function electron_count(Es, μ, kT)
    return sum(E -> fermi(E, μ, kT), Es) / size(Es, 3)
end

# Electron count is monotonic in μ: bisection is robust
function bisect_chemical_potential(Es, nelec, kT)
    lo = minimum(Es) - 20kT - 1
    hi = maximum(Es) + 20kT + 1
    for _ in 1:200
        mid = (lo + hi) / 2
        electron_count(Es, mid, kT) < nelec ? (lo = mid) : (hi = mid)
        hi - lo < 1e-13 * max(1, abs(mid)) && break
    end
    return (lo + hi) / 2
end

# In a gap the electron count is flat to machine precision, and bisection would
# stop at an arbitrary point. Instead, return the midpoint of the interval where
# the count matches. For a metal the interval is negligibly small.
function solve_chemical_potential(Es, nelec, kT)
    δ = 1e-9 * max(1, nelec)
    μ1 = bisect_chemical_potential(Es, nelec - δ, kT)
    μ2 = bisect_chemical_potential(Es, nelec + δ, kT)
    return (μ1 + μ2) / 2
end

function MeanFieldTheory(sys::ElectronicSystem; filling=nothing, electrons_per_cell=nothing,
                         kT, dq=0.01, init=:random, mixing=0.5, tol=1e-8, maxiters=1000,
                         verbose=false)
    kT > 0 || error("Temperature kT must be positive.")
    0 < mixing <= 1 || error("Require 0 < mixing ≤ 1.")

    # Flatten into a single cell with dims (1, 1, 1), preserving the linear
    # site order. The q-grid and all Hamiltonians refer to this cell.
    flat = reshape_supercell_aux(sys, resize_and_flatten_crystal(sys.crystal, sys.dims), (1, 1, 1))
    Na = nsites(flat)

    nelec = if !isnothing(filling) && isnothing(electrons_per_cell)
        filling * Na
    elseif isnothing(filling) && !isnothing(electrons_per_cell)
        electrons_per_cell * ncells(flat)
    else
        error("Specify exactly one of `filling` or `electrons_per_cell`.")
    end
    0 <= nelec <= 2Na || error("Electron count $nelec out of range [0, $(2Na)] for $Na sites.")

    # Initial guess, normalized to the target electron count
    n = if init == :random
        [Vec2(rand(flat.rng), rand(flat.rng)) for _ in 1:Na]
    elseif init == :uniform
        fill(Vec2(1, 1), Na)
    elseif init == :system
        vec(copy(flat.mean_fields))
    else
        error("Unknown init `$init`. Use :random, :uniform, or :system.")
    end
    total = sum(sum, n)
    n = iszero(total) ? fill(Vec2(nelec/2Na, nelec/2Na), Na) : n * (nelec / total)

    qs = mean_field_q_grid(flat, dq)
    Nq = length(qs)
    ints = interactions_homog(flat)

    Hs = (zeros(ComplexF64, Na, Na), zeros(ComplexF64, Na, Na))
    Es = zeros(Na, 2, Nq)      # Eigenvalues [band, spin, q]
    Ws = zeros(Na, Na, 2, Nq)  # Weights |ψ_band(site)|² [site, band, spin, q]

    μ = 0.0
    residual = Inf
    iters = 0
    for iter in 1:maxiters
        iters = iter
        for (iq, q) in enumerate(qs)
            mean_field_hamiltonians!(Hs..., ints, n, q)
            for s in 1:2
                F = eigen!(Hermitian(Hs[s]))
                Es[:, s, iq] .= F.values
                Ws[:, :, s, iq] .= abs2.(F.vectors)
            end
        end

        μ = solve_chemical_potential(Es, nelec, kT)

        n_new = zeros(Vec2, Na)
        for iq in 1:Nq, b in 1:Na
            f = Vec2(fermi(Es[b, 1, iq], μ, kT), fermi(Es[b, 2, iq], μ, kT))
            for i in 1:Na
                n_new[i] += Vec2(Ws[i, b, 1, iq], Ws[i, b, 2, iq]) .* f
            end
        end
        n_new ./= Nq

        residual = maximum(norm.(n_new - n))
        verbose && println("Iteration $iter: μ = $μ, residual = $residual")
        if residual < tol
            n = n_new
            break
        end
        n = @. (1 - mixing) * n + mixing * n_new
    end

    converged = residual < tol
    converged || @warn "Mean-field iteration not converged after $maxiters iterations (residual $residual). Try reducing `mixing`, increasing `maxiters`, or changing `init`."

    flat.mean_fields[:] .= n
    mean_fields = reshape(copy(n), size(sys.mean_fields))
    return MeanFieldTheory(flat, qs, nelec, kT, μ, mean_fields, converged, iters, residual)
end

"""
    dispersion(mft::MeanFieldTheory, qpts)

Mean-field band energies for each wavevector in `qpts`, given in reciprocal
lattice units of the original chemical cell. Returns a named tuple `(; up,
down)` of arrays indexed as `[band, q_index]`, with one band per site of the
system.
"""
function dispersion(mft::MeanFieldTheory, qpts)
    qpts = convert(AbstractQPoints, qpts)
    Na = nsites(mft.sys)
    up = zeros(Na, length(qpts.qs))
    down = zeros(Na, length(qpts.qs))
    for (iq, q) in enumerate(qpts.qs)
        Hup, Hdown = mean_field_hamiltonians(mft, q)
        up[:, iq] .= eigvals(Hermitian(Hup))
        down[:, iq] .= eigvals(Hermitian(Hdown))
    end
    return (; up=reshape(up, Na, size(qpts.qs)...), down=reshape(down, Na, size(qpts.qs)...))
end

"""
    mean_field_hamiltonians(mft::MeanFieldTheory, q)

The spin-up and spin-down mean-field Hamiltonians ``H_σ(𝐪)`` at the
self-consistent densities. The wavevector `q` is in reciprocal lattice units of
the original chemical cell.
"""
function mean_field_hamiltonians(mft::MeanFieldTheory, q)
    Na = nsites(mft.sys)
    Hup = zeros(ComplexF64, Na, Na)
    Hdown = zeros(ComplexF64, Na, Na)
    q_reshaped = to_reshaped_rlu(mft.sys, Vec3(q))
    return mean_field_hamiltonians!(Hup, Hdown, interactions_homog(mft.sys), vec(mft.sys.mean_fields), q_reshaped)
end

function to_reshaped_rlu(sys::ElectronicSystem, q)
    return sys.crystal.recipvecs \ (orig_crystal(sys).recipvecs * q)
end

"""
    set_mean_field!(sys::ElectronicSystem, n, site)

Set the densities `n = (n_up, n_down)` at `site`. Used as the initial guess of
[`MeanFieldTheory`](@ref) with `init=:system`.
"""
function set_mean_field!(sys::ElectronicSystem, n, site)
    length(n) == 2 || error("Mean field must be a pair (n_up, n_down).")
    sys.mean_fields[to_cartesian(site)] = Vec2(n)
end

# Mean-field Hamiltonians for a flattened system (dims = (1, 1, 1)), with
# q_reshaped in RLU of that cell
function mean_field_hamiltonians!(Hup, Hdown, ints, mean_fields, q_reshaped::Vec3)
    Hup .= 0.0
    Hdown .= 0.0
    @assert length(ints) == length(mean_fields) == size(Hup, 1)
    for (i, int) in enumerate(ints)

        # Pair interactions
        for coupling in int.pair
            (; isculled, bond) = coupling
            isculled && break

            @assert i == bond.i
            j = bond.j

            phase = exp(2π*im * dot(q_reshaped, bond.n)) # Phase associated with periodic wrapping

            if !iszero(coupling.hopping)
                t = coupling.hopping
                Hup[i, j] += -t * phase
                Hdown[i, j] += -t * phase
                Hup[j, i] += conj(-t) * conj(phase)
                Hdown[j, i] += conj(-t) * conj(phase)
            end
        end
        # Hubbard term couples each spin to the opposite-spin density;
        # onsite potential is spin-resolved (V_up, V_down)
        U = int.hubbard
        Hup[i,i] += U*mean_fields[i][2] + int.onsite[1]
        Hdown[i,i] += U*mean_fields[i][1] + int.onsite[2]
    end
    # H must be hermitian up to round-off errors
    @assert diffnorm2(Hup, Hup') < 1e-12
    @assert diffnorm2(Hdown, Hdown') < 1e-12

    # Make H exactly hermitian
    hermitianpart!(Hup)
    hermitianpart!(Hdown)

    return Hup, Hdown
end
