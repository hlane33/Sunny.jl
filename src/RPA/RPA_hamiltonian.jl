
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

Solve the Hartree-Fock mean-field equations for the tight-binding model defined
on `sys` by [`set_hopping!`](@ref), [`set_onsite_potential!`](@ref),
[`set_hubbard!`](@ref) and [`set_kanamori!`](@ref). The state is collinear,
with spin quantized along ``z``. The onsite density matrices ``ρ_σ[a, b] =
⟨c^†_{aσ} c_{bσ}⟩`` are iterated to self-consistency at fixed electron count.
For one orbital per site, this reduces to the Hartree decoupling ``U
(⟨n_↓⟩ n_↑ + ⟨n_↑⟩ n_↓)``.

Specify exactly one of `filling`, the mean number of electrons per site (from 0
to 2 times the number of orbitals; vacancies from [`set_vacancy_at!`](@ref) are
not counted), or `electrons_per_cell`, the number of
electrons per chemical cell. The chemical potential is solved at temperature `kT
> 0`.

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
`sys.mean_fields`, each entry the spin-resolved site occupations ``(⟨n_↑⟩,
⟨n_↓⟩)``, summed over orbitals), `densities` (the full onsite density matrices
``(ρ_↑, ρ_↓)`` with the same layout), `μ`, `converged` and `residual`. Bands are
available from [`dispersion`](@ref).
"""
struct MeanFieldTheory
    sys         :: ElectronicSystem        # Flattened system, dims = (1, 1, 1)
    qs          :: Vector{Vec3}            # Integration grid, RLU of flattened cell
    nelec       :: Float64                 # Electrons per flattened cell
    kT          :: Float64
    μ           :: Float64
    mean_fields :: Array{Vec2, 4}          # Site occupations (n_up, n_down), user layout
    densities   :: Array{SpinDensity, 4}   # Onsite density matrices, user layout
    converged   :: Bool
    iterations  :: Int
    residual    :: Float64
end

function Base.show(io::IO, ::MIME"text/plain", mft::MeanFieldTheory)
    status = mft.converged ? "converged in $(mft.iterations) iterations" : "NOT converged (residual $(mft.residual))"
    Na = nsites(mft.sys)
    No = sum(int.norb for int in interactions_homog(mft.sys))
    orbs = No == Na ? "" : ", $No orbitals"
    println(io, "MeanFieldTheory, $Na site$(Na == 1 ? "" : "s")$orbs, $(mft.nelec) electrons, kT = $(mft.kT)")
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

# Index ranges of each site's orbitals within the Bloch Hamiltonian
function orbital_ranges(ints)
    ranges = UnitRange{Int}[]
    offset = 0
    for int in ints
        push!(ranges, offset .+ (1:int.norb))
        offset += int.norb
    end
    return ranges
end

# Spin-resolved occupation (n_up, n_down) of a density matrix pair
site_occupation(ρ::SpinDensity) = Vec2(real(tr(ρ[1])), real(tr(ρ[2])))

# Hartree-Fock potentials (Σ_up, Σ_down) on each site for onsite densities ρs
function hartree_fock_potentials(ints, Ws, ρs)
    return map(ints, Ws, ρs) do int, W, ρ
        n = int.norb
        # Full density in the spin-orbital basis; collinear, so spin-diagonal
        ρfull = zeros(ComplexF64, 2n, 2n)
        ρfull[1:n, 1:n] .= ρ[1]
        ρfull[n+1:2n, n+1:2n] .= ρ[2]
        Σ = zeros(ComplexF64, 2n, 2n)
        for α in 1:2n, γ in 1:2n, β in 1:2n, δ in 1:2n
            Σ[α, γ] += W[α, β, γ, δ] * ρfull[β, δ]
        end
        # A collinear state generates no spin-flip potential
        @assert norm(Σ[1:n, n+1:2n]) < 1e-10 * max(1, norm(Σ))
        (Σ[1:n, 1:n], Σ[n+1:2n, n+1:2n])
    end
end

# Normalize a list of densities to a total electron count
function normalize_densities(ρs, nelec)
    total = sum(ρ -> sum(site_occupation(ρ)), ρs)
    if iszero(total)
        No = sum(ρ -> size(ρ[1], 1), ρs)
        return [(Matrix{ComplexF64}(nelec/2No * I, size(ρ[1])), Matrix{ComplexF64}(nelec/2No * I, size(ρ[1]))) for ρ in ρs]
    end
    return [ρ .* (nelec / total) for ρ in ρs]
end

# Onsite density matrices ρ_σ[a, b] = ⟨c†_a c_b⟩ = (1/Nq) Σ_{q,n} f_n conj(ψ_n[a]) ψ_n[b]
# for each site, from Bloch states ψs[orbital, band, spin, q]. A separate
# function keeps the inner loop type-stable.
function onsite_densities(ints, ranges::Vector{UnitRange{Int}}, Es::Array{Float64, 3}, ψs::Array{ComplexF64, 4}, μ, kT)
    No, _, _, Nq = size(ψs)
    ρs = [zero_density(int.norb) for int in ints]
    @inbounds for iq in 1:Nq, s in 1:2, band in 1:No
        f = fermi(Es[band, s, iq], μ, kT)
        f < 1e-15 && continue
        for (i, r) in enumerate(ranges)
            ρ = ρs[i][s]
            for (b, rb) in enumerate(r)
                fψb = f * ψs[rb, band, s, iq]
                for (a, ra) in enumerate(r)
                    ρ[a, b] += conj(ψs[ra, band, s, iq]) * fψb
                end
            end
        end
    end
    for ρ in ρs, s in 1:2
        ρ[s] ./= Nq
        hermitianpart!(ρ[s])  # Remove round-off
    end
    return ρs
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
    ints = interactions_homog(flat)
    ranges = orbital_ranges(ints)
    No = last(last(ranges))  # Orbitals per spin in flattened cell

    Nocc = count(int -> int.norb > 0, ints)  # Sites that are not vacancies
    Nocc > 0 || error("System has no orbitals.")
    nelec = if !isnothing(filling) && isnothing(electrons_per_cell)
        filling * Nocc
    elseif isnothing(filling) && !isnothing(electrons_per_cell)
        electrons_per_cell * ncells(flat)
    else
        error("Specify exactly one of `filling` or `electrons_per_cell`.")
    end
    0 <= nelec <= 2No || error("Electron count $nelec out of range [0, $(2No)] for $No orbitals.")

    # Initial guess, normalized to the target electron count
    ρs = if init == :random
        [Tuple(Matrix{ComplexF64}(Diagonal(rand(flat.rng, int.norb))) for _ in 1:2) for int in ints]
    elseif init == :uniform
        [Tuple(Matrix{ComplexF64}(I, int.norb, int.norb) for _ in 1:2) for int in ints]
    elseif init == :system
        [copy.(ρ) for ρ in vec(flat.mean_fields)]
    else
        error("Unknown init `$init`. Use :random, :uniform, or :system.")
    end
    ρs = normalize_densities(ρs, nelec)

    qs = mean_field_q_grid(flat, dq)
    Nq = length(qs)
    Ws = hartree_fock_vertex.(ints)

    Hs = (zeros(ComplexF64, No, No), zeros(ComplexF64, No, No))
    Es = zeros(No, 2, Nq)          # Eigenvalues [band, spin, q]
    ψs = zeros(ComplexF64, No, No, 2, Nq) # Eigenvectors [orbital, band, spin, q]

    μ = 0.0
    residual = Inf
    iters = 0
    for iter in 1:maxiters
        iters = iter
        Σs = hartree_fock_potentials(ints, Ws, ρs)
        for (iq, q) in enumerate(qs)
            mean_field_hamiltonians!(Hs..., ints, ranges, Σs, q)
            for s in 1:2
                F = eigen!(Hermitian(Hs[s]))
                Es[:, s, iq] .= F.values
                ψs[:, :, s, iq] .= F.vectors
            end
        end

        μ = solve_chemical_potential(Es, nelec, kT)

        ρs_new = onsite_densities(ints, ranges, Es, ψs, μ, kT)

        residual = maximum(maximum(norm(ρn[s] - ρ[s], Inf) for s in 1:2) for (ρn, ρ) in zip(ρs_new, ρs))
        verbose && println("Iteration $iter: μ = $μ, residual = $residual")
        if residual < tol
            ρs = ρs_new
            break
        end
        ρs = [(1 - mixing) .* ρ .+ mixing .* ρn for (ρ, ρn) in zip(ρs, ρs_new)]
    end

    converged = residual < tol
    converged || @warn "Mean-field iteration not converged after $maxiters iterations (residual $residual). Try reducing `mixing`, increasing `maxiters`, or changing `init`."

    flat.mean_fields[:] .= [copy.(ρ) for ρ in ρs]
    densities = reshape([copy.(ρ) for ρ in ρs], size(sys.mean_fields))
    mean_fields = map(site_occupation, densities)
    return MeanFieldTheory(flat, qs, nelec, kT, μ, mean_fields, densities, converged, iters, residual)
end

"""
    dispersion(mft::MeanFieldTheory, qpts)

Mean-field band energies for each wavevector in `qpts`, given in reciprocal
lattice units of the original chemical cell. Returns a named tuple `(; up,
down)` of arrays indexed as `[band, q_index]`, with one band per orbital of the
system.
"""
function dispersion(mft::MeanFieldTheory, qpts)
    qpts = convert(AbstractQPoints, qpts)
    No = sum(int.norb for int in interactions_homog(mft.sys))
    up = zeros(No, length(qpts.qs))
    down = zeros(No, length(qpts.qs))
    for (iq, q) in enumerate(qpts.qs)
        Hup, Hdown = mean_field_hamiltonians(mft, q)
        up[:, iq] .= eigvals(Hermitian(Hup))
        down[:, iq] .= eigvals(Hermitian(Hdown))
    end
    return (; up=reshape(up, No, size(qpts.qs)...), down=reshape(down, No, size(qpts.qs)...))
end

"""
    density_of_states(mft::MeanFieldTheory, energies; kernel, dq=nothing,
                      sites=nothing, orbitals=nothing)

Spin-resolved density of states of the mean-field bands at each energy in
`energies`, broadened with `kernel`, for example [`lorentzian`](@ref) or
[`gaussian`](@ref). Returns a named tuple `(; energies, up, down, μ)`, where `μ`
is the chemical potential.

Brillouin-zone sums use the integration grid of `mft`. For a smoother result,
pass a smaller `dq`, the grid spacing in reciprocal lattice units of the system
cell.

By default the result is per chemical cell, and each spin integrates to the
number of orbitals per cell. To project onto part of the system, give `sites`, a
list of [`Site`](@ref)s of the original `ElectronicSystem`. The result is then
summed over those sites, and each spin integrates to the number of their
orbitals. To keep only some orbitals, give `orbitals`, a list of orbital indices
within each site.
"""
function density_of_states(mft::MeanFieldTheory, energies; kernel::AbstractBroadening,
                           dq=nothing, sites=nothing, orbitals=nothing)
    energies = collect(Float64, energies)
    sys = mft.sys
    ints = interactions_homog(sys)
    ranges = orbital_ranges(ints)
    No = last(last(ranges))
    qs = isnothing(dq) ? mft.qs : mean_field_q_grid(sys, dq)

    # Orbitals of the flattened system to project onto, if any. Sites of the
    # user's system map to the flattened system in linear order.
    project = !isnothing(sites) || !isnothing(orbitals)
    sel = Int[]
    if project
        linear = LinearIndices(size(mft.mean_fields))
        site_list = isnothing(sites) ? collect(1:length(ranges)) : [linear[to_cartesian(site)] for site in sites]
        for i in site_list, (a, ra) in enumerate(ranges[i])
            (isnothing(orbitals) || a in orbitals) && push!(sel, ra)
        end
        if !isnothing(orbitals)
            maxorb = maximum(i -> length(ranges[i]), site_list; init=0)
            all(a -> 1 <= a <= maxorb, orbitals) || error("Orbital indices must be in 1:$maxorb.")
        end
    end
    # Without projection, normalize per chemical cell
    scale = project ? 1.0 : 1.0 / ncells(sys)

    dos = (zeros(length(energies)), zeros(length(energies)))
    for q in qs
        Hs = mean_field_hamiltonians(sys, q)
        for s in 1:2
            if project
                F = eigen(Hermitian(Hs[s]))
                for n in 1:No
                    w = sum(abs2, view(F.vectors, sel, n); init=0.0)
                    iszero(w) && continue
                    @. dos[s] += w * kernel(F.values[n], energies)
                end
            else
                for ε in eigvals(Hermitian(Hs[s]))
                    @. dos[s] += kernel(ε, energies)
                end
            end
        end
    end
    up, down = (d .* (scale / length(qs)) for d in dos)
    return (; energies, up, down, μ=mft.μ)
end

"""
    mean_field_hamiltonians(mft::MeanFieldTheory, q)

The spin-up and spin-down mean-field Hamiltonians ``H_σ(𝐪)`` at the
self-consistent densities. The wavevector `q` is in reciprocal lattice units of
the original chemical cell. Rows and columns index the orbitals of each site of
the flattened system, in order.
"""
function mean_field_hamiltonians(mft::MeanFieldTheory, q)
    q_reshaped = to_reshaped_rlu(mft.sys, Vec3(q))
    return mean_field_hamiltonians(mft.sys, q_reshaped)
end

# Mean-field Hamiltonians of a flattened system at the densities stored in it,
# with q_reshaped in RLU of that cell
function mean_field_hamiltonians(sys::ElectronicSystem, q_reshaped)
    ints = interactions_homog(sys)
    ranges = orbital_ranges(ints)
    No = last(last(ranges))
    Σs = hartree_fock_potentials(ints, hartree_fock_vertex.(ints), vec(sys.mean_fields))
    Hup = zeros(ComplexF64, No, No)
    Hdown = zeros(ComplexF64, No, No)
    return mean_field_hamiltonians!(Hup, Hdown, ints, ranges, Σs, q_reshaped)
end

function to_reshaped_rlu(sys::ElectronicSystem, q)
    return sys.crystal.recipvecs \ (orig_crystal(sys).recipvecs * q)
end

"""
    set_mean_field!(sys::ElectronicSystem, n, site)

Set the onsite densities at `site`, used as the initial guess of
[`MeanFieldTheory`](@ref) with `init=:system`. The argument is a pair `(n_up,
n_down)`. Each entry is either a number, the total occupation of that spin
shared equally among the orbitals, a vector of orbital occupations, or a full
density matrix ``ρ_σ[a, b] = ⟨c^†_{aσ} c_{bσ}⟩``.
"""
function set_mean_field!(sys::ElectronicSystem, n, site)
    length(n) == 2 || error("Mean field must be a pair (n_up, n_down).")
    norb = norb_at(sys, site)
    if iszero(norb)
        all(iszero, n) || error("Site $(Tuple(to_cartesian(site))) is vacant; its mean field must be zero.")
        return
    end
    function to_density(x)
        if x isa Number
            return Matrix{ComplexF64}(x / norb * I, norb, norb)
        elseif x isa AbstractVector
            length(x) == norb || error("Expected $norb orbital occupations.")
            return Matrix{ComplexF64}(Diagonal(x))
        else
            return to_orbital_matrix(x, norb, norb; hermitian=true, what="Density matrix")
        end
    end
    sys.mean_fields[to_cartesian(site)] = (to_density(n[1]), to_density(n[2]))
    return
end

# Mean-field Hamiltonians for a flattened system (dims = (1, 1, 1)), with
# q_reshaped in RLU of that cell. The Hartree-Fock potentials Σs are onsite.
function mean_field_hamiltonians!(Hup, Hdown, ints, ranges, Σs, q_reshaped::Vec3)
    Hup .= 0.0
    Hdown .= 0.0
    @assert length(ints) == length(Σs) == length(ranges)
    @assert last(last(ranges)) == size(Hup, 1)
    for (i, int) in enumerate(ints)
        ri = ranges[i]

        # Hopping between orbitals of neighboring sites
        for coupling in int.pair
            (; isculled, bond) = coupling
            isculled && break

            @assert i == bond.i
            rj = ranges[bond.j]
            T = coupling.hopping

            phase = exp(2π*im * dot(q_reshaped, bond.n)) # Phase associated with periodic wrapping
            for (a, ra) in enumerate(ri), (b, rb) in enumerate(rj)
                h = -T[a, b] * phase
                Hup[ra, rb] += h
                Hdown[ra, rb] += h
                Hup[rb, ra] += conj(h)
                Hdown[rb, ra] += conj(h)
            end
        end

        # Onsite potential and Hartree-Fock potential
        for (a, ra) in enumerate(ri), (b, rb) in enumerate(ri)
            Hup[ra, rb] += int.onsite[1][a, b] + Σs[i][1][a, b]
            Hdown[ra, rb] += int.onsite[2][a, b] + Σs[i][2][a, b]
        end
    end
    # H must be hermitian up to round-off errors
    @assert diffnorm2(Hup, Hup') < 1e-12
    @assert diffnorm2(Hdown, Hdown') < 1e-12

    # Make H exactly hermitian
    hermitianpart!(Hup)
    hermitianpart!(Hdown)

    return Hup, Hdown
end
