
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
                    kT, dq=0.01, init=:random, noncollinear=false, mixing=0.5,
                    tol=1e-8, maxiters=1000, verbose=false)

Solve the Hartree-Fock mean-field equations for the tight-binding model defined
on `sys` by [`set_hopping!`](@ref), [`set_onsite_potential!`](@ref),
[`set_hubbard!`](@ref) and [`set_kanamori!`](@ref). The onsite density matrices
``ρ[α, β] = ⟨c^†_α c_β⟩``, over the spin-orbitals ``α = (a, σ)`` of each site,
are iterated to self-consistency at fixed electron count, including all Hartree
and Fock terms. For one orbital per site and a collinear state, this reduces to
the Hartree decoupling ``U (⟨n_↓⟩ n_↑ + ⟨n_↑⟩ n_↓)``.

By default the state is collinear, with spin quantized along ``z``, and each
spin has its own Bloch Hamiltonian. With `noncollinear=true`, the densities may
mix spins, and the Bloch Hamiltonian is a spinor matrix over both spins. This
allows any noncollinear order that fits in the system cell, for example the
120° state of the triangular lattice in a ``3×3`` supercell. It costs about
four times more per iteration. Seed noncollinear states with
[`set_mean_field!`](@ref) and `init=:system`, or use `init=:random`.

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
RNG; with `noncollinear=true`, also random spin directions), `:uniform`
(paramagnetic, unpolarized), or `:system` (the values set with
[`set_mean_field!`](@ref)). Ordered states with a supercell may require a
symmetry-breaking guess. Each iteration keeps a fraction `mixing` of the new
densities; reduce it if the iteration oscillates. A converged solution is
stationary, not necessarily the ground state: compare solutions with
[`free_energy`](@ref).

The results are stored in fields
  - `spins`: the expected spin ``⟨𝐒⟩`` of each site, summed over orbitals, in an
    array matching `sys.mean_fields`;
  - `spin_densities`: the onsite density matrices over spin-orbitals, ordered as
    (orbitals ↑, orbitals ↓);
  - `mean_fields` and `densities`: the spin-diagonal parts, ``(⟨n_↑⟩, ⟨n_↓⟩)``
    summed over orbitals, and the blocks ``(ρ_↑, ρ_↓)``;
  - `μ`, `converged`, `iterations` and `residual`.
Bands are available from [`dispersion`](@ref).
"""
struct MeanFieldTheory
    sys            :: ElectronicSystem        # Flattened system, dims = (1, 1, 1)
    qs             :: Vector{Vec3}            # Integration grid, RLU of flattened cell
    nelec          :: Float64                 # Electrons per flattened cell
    kT             :: Float64
    μ              :: Float64
    noncollinear   :: Bool
    spins          :: Array{Vec3, 4}          # ⟨𝐒⟩ of each site, user layout
    spin_densities :: Array{Matrix{ComplexF64}, 4} # Spin-orbital density matrices, user layout
    mean_fields    :: Array{Vec2, 4}          # Site occupations (n_up, n_down), user layout
    densities      :: Array{SpinDensity, 4}   # Spin-diagonal blocks (ρ_up, ρ_down), user layout
    converged      :: Bool
    iterations     :: Int
    residual       :: Float64
end

function Base.show(io::IO, ::MIME"text/plain", mft::MeanFieldTheory)
    status = mft.converged ? "converged in $(mft.iterations) iterations" : "NOT converged (residual $(mft.residual))"
    Na = nsites(mft.sys)
    No = sum(int.norb for int in interactions_homog(mft.sys))
    orbs = No == Na ? "" : ", $No orbitals"
    kind = mft.noncollinear ? " (noncollinear)" : ""
    println(io, "MeanFieldTheory$kind, $Na site$(Na == 1 ? "" : "s")$orbs, $(mft.nelec) electrons, kT = $(mft.kT)")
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

# Indices of each site's spin-orbitals (orbitals ↑, orbitals ↓) within a spinor
# Bloch Hamiltonian, ordered as (all orbitals ↑, all orbitals ↓)
function spin_orbital_indices(ranges, No)
    return [[collect(r); collect(No .+ r)] for r in ranges]
end

# Spin-resolved occupation (n_up, n_down) of a density matrix pair
site_occupation(ρ::SpinDensity) = Vec2(real(tr(ρ[1])), real(tr(ρ[2])))

# Spin-diagonal blocks of a spin-orbital matrix, and the reverse
function spin_blocks(ρ::AbstractMatrix)
    n = size(ρ, 1) ÷ 2
    return (ρ[1:n, 1:n], ρ[n+1:2n, n+1:2n])
end
function spin_block_diagonal(ρ::SpinDensity)
    n = size(ρ[1], 1)
    ret = zeros(ComplexF64, 2n, 2n)
    ret[1:n, 1:n] .= ρ[1]
    ret[n+1:2n, n+1:2n] .= ρ[2]
    return ret
end
spin_flip_norm(ρ::AbstractMatrix) = (n = size(ρ, 1) ÷ 2; norm(view(ρ, 1:n, n+1:2n)))

# Expected spin ⟨𝐒⟩ = ½ Σ_a Σ_σσ' τ_σσ' ⟨c†_{aσ} c_{aσ'}⟩ of a spin-orbital density
function spin_expectation(ρ::AbstractMatrix)
    n = size(ρ, 1) ÷ 2
    up_dn = sum(a -> ρ[a, n+a], 1:n; init=zero(ComplexF64))
    nup = real(sum(a -> ρ[a, a], 1:n; init=zero(ComplexF64)))
    ndn = real(sum(a -> ρ[n+a, n+a], 1:n; init=zero(ComplexF64)))
    # ⟨S^x⟩ = Re⟨c†↑c↓⟩, ⟨S^y⟩ = Im⟨c†↑c↓⟩ with ρ[↑, ↓] = ⟨c†↑ c↓⟩
    return Vec3(real(up_dn), imag(up_dn), (nup - ndn) / 2)
end

# Hartree-Fock potential Σ[α, γ] = Σ_βδ W[α, β, γ, δ] ρ[β, δ] over spin-orbitals
function hartree_fock_potential(W, ρ::AbstractMatrix)
    m = size(ρ, 1)
    Σ = zeros(ComplexF64, m, m)
    for δ in 1:m, β in 1:m
        x = ρ[β, δ]
        iszero(x) && continue
        for γ in 1:m, α in 1:m
            Σ[α, γ] += W[α, β, γ, δ] * x
        end
    end
    return Σ
end

# Collinear Hartree-Fock potentials (Σ_up, Σ_down) on each site for onsite
# densities ρs = (ρ_up, ρ_down)
function hartree_fock_potentials(ints, Ws, ρs)
    return map(ints, Ws, ρs) do int, W, ρ
        Σ = hartree_fock_potential(W, spin_block_diagonal(ρ))
        # A collinear state generates no spin-flip potential
        @assert spin_flip_norm(Σ) < 1e-10 * max(1, norm(Σ))
        spin_blocks(Σ)
    end
end

# Normalize spin-orbital densities to a total electron count
function normalize_densities(ρs, nelec)
    total = sum(ρ -> real(tr(ρ)), ρs; init=0.0)
    if iszero(total)
        Nso = sum(ρ -> size(ρ, 1), ρs)
        return [Matrix{ComplexF64}(nelec / Nso * I, size(ρ)) for ρ in ρs]
    end
    return [ρ .* (nelec / total) for ρ in ρs]
end

# Random initial spin-orbital density. Collinear: independent random orbital
# occupations for each spin. Noncollinear: random occupation and spin direction
# for each orbital.
function random_spin_density(rng, norb, noncollinear)
    if !noncollinear
        return spin_block_diagonal(Tuple(Matrix{ComplexF64}(Diagonal(rand(rng, norb))) for _ in 1:2))
    end
    ρ = zeros(ComplexF64, 2norb, 2norb)
    for a in 1:norb
        n = rand(rng)
        m = n * rand(rng) * normalize(randn(rng, 3))
        block = (n * I + m[1] * [0 1; 1 0] + m[2] * [0 -im; im 0] + m[3] * [1 0; 0 -1]) / 2
        idx = [a, norb + a]
        ρ[idx, idx] .= block
    end
    return ρ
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

# Spinor version: spin-orbital density matrices from spinor Bloch states
# ψs[spin-orbital, band, 1, q], with site indices `so`
function onsite_spin_densities(so::Vector{Vector{Int}}, Es::Array{Float64, 3}, ψs::Array{ComplexF64, 4}, μ, kT)
    Nso, _, _, Nq = size(ψs)
    ρs = [zeros(ComplexF64, length(r), length(r)) for r in so]
    @inbounds for iq in 1:Nq, band in 1:Nso
        f = fermi(Es[band, 1, iq], μ, kT)
        f < 1e-15 && continue
        for (i, r) in enumerate(so)
            ρ = ρs[i]
            for (b, rb) in enumerate(r)
                fψb = f * ψs[rb, band, 1, iq]
                for (a, ra) in enumerate(r)
                    ρ[a, b] += conj(ψs[ra, band, 1, iq]) * fψb
                end
            end
        end
    end
    for ρ in ρs
        ρ ./= Nq
        hermitianpart!(ρ)  # Remove round-off
    end
    return ρs
end

# Spinor Bloch Hamiltonian over (all orbitals ↑, all orbitals ↓), from the
# spin-diagonal blocks built by `mean_field_hamiltonians!` plus the spin-flip
# parts of the Hartree-Fock potentials Σs (full spin-orbital matrices).
function spinor_hamiltonian!(H, Hup, Hdown, ints, ranges, Σcol, Σs, q_reshaped::Vec3)
    No = size(Hup, 1)
    mean_field_hamiltonians!(Hup, Hdown, ints, ranges, Σcol, q_reshaped)
    H .= 0
    H[1:No, 1:No] .= Hup
    H[No+1:2No, No+1:2No] .= Hdown
    for (i, r) in enumerate(ranges)
        n = length(r)
        Σ = Σs[i]
        for (b, rb) in enumerate(r), (a, ra) in enumerate(r)
            H[ra, No + rb] += Σ[a, n + b]
            H[No + ra, rb] += Σ[n + a, b]
        end
    end
    return H
end

# Spin-diagonal blocks of full potentials, as expected by mean_field_hamiltonians!
collinear_part(Σs) = [spin_blocks(Σ) for Σ in Σs]

# Self-consistency for a collinear state; ρs are (ρ_up, ρ_down) per site
function solve_collinear(ints, ranges, Ws, ρs, nelec, kT, qs, mixing, tol, maxiters, verbose)
    No = last(last(ranges))
    Nq = length(qs)
    Hs = (zeros(ComplexF64, No, No), zeros(ComplexF64, No, No))
    Es = zeros(No, 2, Nq)                  # Eigenvalues [band, spin, q]
    ψs = zeros(ComplexF64, No, No, 2, Nq)  # Eigenvectors [orbital, band, spin, q]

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

        residual = maximum(maximum(norm(ρn[s] - ρ[s], Inf) for s in 1:2) for (ρn, ρ) in zip(ρs_new, ρs); init=0.0)
        verbose && println("Iteration $iter: μ = $μ, residual = $residual")
        if residual < tol
            ρs = ρs_new
            break
        end
        ρs = [(1 - mixing) .* ρ .+ mixing .* ρn for (ρ, ρn) in zip(ρs, ρs_new)]
    end
    return ρs, μ, iters, residual
end

# Self-consistency for a general (noncollinear) state; ρs are spin-orbital
# density matrices per site
function solve_noncollinear(ints, ranges, Ws, ρs, nelec, kT, qs, mixing, tol, maxiters, verbose)
    No = last(last(ranges))
    so = spin_orbital_indices(ranges, No)
    Nq = length(qs)
    Hup, Hdown = zeros(ComplexF64, No, No), zeros(ComplexF64, No, No)
    H = zeros(ComplexF64, 2No, 2No)
    Es = zeros(2No, 1, Nq)                    # Eigenvalues [band, 1, q]
    ψs = zeros(ComplexF64, 2No, 2No, 1, Nq)   # Eigenvectors [spin-orbital, band, 1, q]

    μ = 0.0
    residual = Inf
    iters = 0
    for iter in 1:maxiters
        iters = iter
        Σs = [hartree_fock_potential(W, ρ) for (W, ρ) in zip(Ws, ρs)]
        Σcol = collinear_part(Σs)
        for (iq, q) in enumerate(qs)
            spinor_hamiltonian!(H, Hup, Hdown, ints, ranges, Σcol, Σs, q)
            F = eigen!(Hermitian(H))
            Es[:, 1, iq] .= F.values
            ψs[:, :, 1, iq] .= F.vectors
        end

        μ = solve_chemical_potential(Es, nelec, kT)
        ρs_new = onsite_spin_densities(so, Es, ψs, μ, kT)

        residual = maximum(norm(ρn - ρ, Inf) for (ρn, ρ) in zip(ρs_new, ρs); init=0.0)
        verbose && println("Iteration $iter: μ = $μ, residual = $residual")
        if residual < tol
            ρs = ρs_new
            break
        end
        ρs = [(1 - mixing) .* ρ .+ mixing .* ρn for (ρ, ρn) in zip(ρs, ρs_new)]
    end
    return ρs, μ, iters, residual
end

function MeanFieldTheory(sys::ElectronicSystem; filling=nothing, electrons_per_cell=nothing,
                         kT, dq=0.01, init=:random, noncollinear=false, mixing=0.5, tol=1e-8,
                         maxiters=1000, verbose=false)
    kT > 0 || error("Temperature kT must be positive.")
    0 < mixing <= 1 || error("Require 0 < mixing ≤ 1.")

    # Flatten into a single cell with dims (1, 1, 1), preserving the linear
    # site order. The q-grid and all Hamiltonians refer to this cell.
    flat = reshape_supercell_aux(sys, resize_and_flatten_crystal(sys.crystal, sys.dims), (1, 1, 1))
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

    # Initial guess, as spin-orbital densities normalized to the electron count
    ρs = if init == :random
        [random_spin_density(flat.rng, int.norb, noncollinear) for int in ints]
    elseif init == :uniform
        [Matrix{ComplexF64}(I, 2int.norb, 2int.norb) for int in ints]
    elseif init == :system
        [copy(ρ) for ρ in vec(flat.mean_fields)]
    else
        error("Unknown init `$init`. Use :random, :uniform, or :system.")
    end
    if !noncollinear && any(ρ -> spin_flip_norm(ρ) > 1e-12, ρs)
        error("The initial mean fields mix spins. Use `noncollinear=true`, or a collinear guess.")
    end
    ρs = normalize_densities(ρs, nelec)

    qs = mean_field_q_grid(flat, dq)
    Ws = hartree_fock_vertex.(ints)

    if noncollinear
        ρs, μ, iters, residual = solve_noncollinear(ints, ranges, Ws, ρs, nelec, kT, qs, mixing, tol, maxiters, verbose)
    else
        ρt, μ, iters, residual = solve_collinear(ints, ranges, Ws, spin_blocks.(ρs), nelec, kT, qs, mixing, tol, maxiters, verbose)
        ρs = spin_block_diagonal.(ρt)
    end

    converged = residual < tol
    converged || @warn "Mean-field iteration not converged after $maxiters iterations (residual $residual). Try reducing `mixing`, increasing `maxiters`, or changing `init`."

    flat.mean_fields[:] .= copy.(ρs)
    spin_densities = reshape(copy.(ρs), size(sys.mean_fields))
    densities = map(spin_blocks, spin_densities)
    mean_fields = map(site_occupation, densities)
    spins = map(spin_expectation, spin_densities)
    return MeanFieldTheory(flat, qs, nelec, kT, μ, noncollinear, spins, spin_densities,
                           mean_fields, densities, converged, iters, residual)
end

# Bloch states of the flattened system at its stored mean fields, for each
# wavevector in RLU of the flattened cell. Collinear: Es[band, spin, k] and
# ψs[orbital, band, spin, k]. Noncollinear: a single spinor channel,
# Es[band, 1, k] and ψs[spin-orbital, band, 1, k].
function bloch_states(sys::ElectronicSystem, ks_reshaped; noncollinear::Bool)
    ints = interactions_homog(sys)
    ranges = orbital_ranges(ints)
    No = last(last(ranges))
    Σs = [hartree_fock_potential(hartree_fock_vertex(int), ρ) for (int, ρ) in zip(ints, vec(sys.mean_fields))]
    Σcol = collinear_part(Σs)
    Nk = length(ks_reshaped)
    if noncollinear
        Hup, Hdown = zeros(ComplexF64, No, No), zeros(ComplexF64, No, No)
        H = zeros(ComplexF64, 2No, 2No)
        Es = zeros(2No, 1, Nk)
        ψs = zeros(ComplexF64, 2No, 2No, 1, Nk)
        for (ik, k) in enumerate(ks_reshaped)
            spinor_hamiltonian!(H, Hup, Hdown, ints, ranges, Σcol, Σs, k)
            F = eigen!(Hermitian(H))
            Es[:, 1, ik] .= F.values
            ψs[:, :, 1, ik] .= F.vectors
        end
    else
        Hs = (zeros(ComplexF64, No, No), zeros(ComplexF64, No, No))
        Es = zeros(No, 2, Nk)
        ψs = zeros(ComplexF64, No, No, 2, Nk)
        for (ik, k) in enumerate(ks_reshaped)
            mean_field_hamiltonians!(Hs..., ints, ranges, Σcol, k)
            for s in 1:2
                F = eigen!(Hermitian(Hs[s]))
                Es[:, s, ik] .= F.values
                ψs[:, :, s, ik] .= F.vectors
            end
        end
    end
    return Es, ψs
end

"""
    free_energy(mft::MeanFieldTheory)

The Hartree-Fock free energy per chemical cell, ``F = Σ_n [ε_n f_n - k_B T
s(f_n)] - \\frac{1}{2} \\sum_i \\sum_{αγ} Σ_i[α, γ] ρ_i[α, γ]``, at the fixed
electron count of `mft`. Here ``ε_n`` are the mean-field band energies with
occupations ``f_n``, ``s(f) = -f \\ln f - (1-f) \\ln(1-f)`` is the electronic
entropy, and the last term removes the double counting of the interaction. Use
it to compare self-consistent solutions, e.g. collinear and noncollinear orders
obtained from different initial guesses: the one with lower ``F`` is preferred.
"""
function free_energy(mft::MeanFieldTheory)
    sys = mft.sys
    kT = mft.kT
    ints = interactions_homog(sys)
    ρs = vec(sys.mean_fields)
    Es, _ = bloch_states(sys, mft.qs; noncollinear=mft.noncollinear)
    μ = solve_chemical_potential(Es, mft.nelec, kT)
    xlogx(x) = x > 0 ? x * log(x) : 0.0
    band = sum(Es; init=0.0) do ε
        f = fermi(ε, μ, kT)
        ε * f + kT * (xlogx(f) + xlogx(1 - f))
    end / length(mft.qs)
    double_counting = sum(zip(ints, ρs); init=0.0) do (int, ρ)
        Σ = hartree_fock_potential(hartree_fock_vertex(int), ρ)
        real(sum(Σ .* ρ)) / 2
    end
    return (band - double_counting) / ncells(sys)
end

"""
    dispersion(mft::MeanFieldTheory, qpts)

Mean-field band energies for each wavevector in `qpts`, given in reciprocal
lattice units of the original chemical cell, as arrays indexed `[band,
q_index]`. For a collinear state, returns a named tuple `(; up, down, bands)`,
with one band per orbital for each spin, and `bands` holding both spins in
ascending order. For a noncollinear state, spin is not a good quantum number,
and the result is `(; bands)` with two bands per orbital.
"""
function dispersion(mft::MeanFieldTheory, qpts)
    qpts = convert(AbstractQPoints, qpts)
    No = sum(int.norb for int in interactions_homog(mft.sys))
    nq = length(qpts.qs)
    if mft.noncollinear
        bands = zeros(2No, nq)
        for (iq, q) in enumerate(qpts.qs)
            bands[:, iq] .= eigvals(Hermitian(mean_field_hamiltonians(mft, q)))
        end
        return (; bands=reshape(bands, 2No, size(qpts.qs)...))
    end
    up = zeros(No, nq)
    down = zeros(No, nq)
    for (iq, q) in enumerate(qpts.qs)
        Hup, Hdown = mean_field_hamiltonians(mft, q)
        up[:, iq] .= eigvals(Hermitian(Hup))
        down[:, iq] .= eigvals(Hermitian(Hdown))
    end
    bands = sort(vcat(up, down); dims=1)
    shape = size(qpts.qs)
    return (; up=reshape(up, No, shape...), down=reshape(down, No, shape...), bands=reshape(bands, 2No, shape...))
end

"""
    density_of_states(mft::MeanFieldTheory, energies; kernel, dq=nothing,
                      sites=nothing, orbitals=nothing)

Spin-resolved density of states of the mean-field bands at each energy in
`energies`, broadened with `kernel`, for example [`lorentzian`](@ref) or
[`gaussian`](@ref). Returns a named tuple `(; energies, up, down, μ)`, where `μ`
is the chemical potential. For a noncollinear state, `up` and `down` are the
projections onto spin up and down along ``z``.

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
    else
        sel = collect(1:No)
    end
    # Without projection, normalize per chemical cell
    scale = project ? 1.0 : 1.0 / ncells(sys)

    dos = (zeros(length(energies)), zeros(length(energies)))
    Es, ψs = bloch_states(sys, qs; noncollinear=mft.noncollinear)
    for iq in eachindex(qs)
        if mft.noncollinear
            # Weights of each spinor band on the selected orbitals, by spin
            for n in axes(Es, 1)
                for (s, idx) in ((1, sel), (2, No .+ sel))
                    w = sum(abs2, view(ψs, idx, n, 1, iq); init=0.0)
                    iszero(w) && continue
                    @. dos[s] += w * kernel(Es[n, 1, iq], energies)
                end
            end
        else
            for s in 1:2, n in 1:No
                w = project ? sum(abs2, view(ψs, sel, n, s, iq); init=0.0) : 1.0
                iszero(w) && continue
                @. dos[s] += w * kernel(Es[n, s, iq], energies)
            end
        end
    end
    up, down = (d .* (scale / length(qs)) for d in dos)
    return (; energies, up, down, μ=mft.μ)
end

"""
    mean_field_hamiltonians(mft::MeanFieldTheory, q)

The mean-field Bloch Hamiltonians at the self-consistent densities. The
wavevector `q` is in reciprocal lattice units of the original chemical cell.
For a collinear state, returns the pair ``(H_↑(𝐪), H_↓(𝐪))``, whose rows and
columns index the orbitals of each site of the flattened system, in order. For
a noncollinear state, returns one spinor matrix, ordered as (all orbitals ↑,
all orbitals ↓).
"""
function mean_field_hamiltonians(mft::MeanFieldTheory, q)
    q_reshaped = to_reshaped_rlu(mft.sys, Vec3(q))
    return mean_field_hamiltonians(mft.sys, q_reshaped; mft.noncollinear)
end

# Mean-field Hamiltonians of a flattened system at the densities stored in it,
# with q_reshaped in RLU of that cell
function mean_field_hamiltonians(sys::ElectronicSystem, q_reshaped; noncollinear=false)
    ints = interactions_homog(sys)
    ranges = orbital_ranges(ints)
    No = last(last(ranges))
    Σs = [hartree_fock_potential(hartree_fock_vertex(int), ρ) for (int, ρ) in zip(ints, vec(sys.mean_fields))]
    Σcol = collinear_part(Σs)
    Hup = zeros(ComplexF64, No, No)
    Hdown = zeros(ComplexF64, No, No)
    if noncollinear
        H = zeros(ComplexF64, 2No, 2No)
        return spinor_hamiltonian!(H, Hup, Hdown, ints, ranges, Σcol, Σs, Vec3(q_reshaped))
    end
    return mean_field_hamiltonians!(Hup, Hdown, ints, ranges, Σcol, Vec3(q_reshaped))
end

function to_reshaped_rlu(sys::ElectronicSystem, q)
    return sys.crystal.recipvecs \ (orig_crystal(sys).recipvecs * q)
end

"""
    set_mean_field!(sys::ElectronicSystem, n, site)
    set_mean_field!(sys::ElectronicSystem, site; n, S)

Set the onsite densities at `site`, used as the initial guess of
[`MeanFieldTheory`](@ref) with `init=:system`.

In the first form, `n` is a pair `(n_up, n_down)` for spins along ``z``. Each
entry is either a number, the total occupation of that spin shared equally among
the orbitals, a vector of orbital occupations, or a full density matrix
``ρ_σ[a, b] = ⟨c^†_{aσ} c_{bσ}⟩``. Alternatively, `n` may be the full density
matrix over spin-orbitals, ordered as (orbitals ↑, orbitals ↓).

The second form sets `n` electrons with expected spin `S`, a 3-vector in any
direction with ``|𝐒| ≤ n/2``, shared equally among the orbitals. Spins that
are not all parallel to ``z`` require `noncollinear=true` in
[`MeanFieldTheory`](@ref).
"""
function set_mean_field!(sys::ElectronicSystem, n, site)
    norb = norb_at(sys, site)
    site = to_cartesian(site)
    if n isa AbstractMatrix
        sys.mean_fields[site] = to_orbital_matrix(n, 2norb, 2norb; hermitian=true, what="Spin-orbital density matrix")
        return
    end
    length(n) == 2 || error("Mean field must be a pair (n_up, n_down) or a $(2norb)×$(2norb) density matrix.")
    if iszero(norb)
        all(iszero, n) || error("Site $(Tuple(site)) is vacant; its mean field must be zero.")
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
    sys.mean_fields[site] = spin_block_diagonal((to_density(n[1]), to_density(n[2])))
    return
end

function set_mean_field!(sys::ElectronicSystem, site; n, S)
    norb = norb_at(sys, site)
    site = to_cartesian(site)
    S = Vec3(S)
    if iszero(norb)
        iszero(n) && iszero(S) || error("Site $(Tuple(site)) is vacant; its mean field must be zero.")
        return
    end
    norm(S) <= n / 2 + 1e-12 || error("Require |S| ≤ n/2.")
    # Each orbital carries n/norb electrons and spin S/norb. With ρ[α, β] =
    # ⟨c†_α c_β⟩, the 2×2 block is the transpose of (n/norb + 2𝐒·τ/norb)/2.
    block = (n / 2norb) * I + transpose(S[1] * [0 1; 1 0] + S[2] * [0 -im; im 0] + S[3] * [1 0; 0 -1]) / norb
    ρ = zeros(ComplexF64, 2norb, 2norb)
    for a in 1:norb
        idx = [a, norb + a]
        ρ[idx, idx] .= block
    end
    sys.mean_fields[site] = ρ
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
