"""
    RPA(mft::MeanFieldTheory; measure)

Random phase approximation for the dynamical spin structure factor of the
multi-orbital Hubbard-Kanamori model, about the self-consistent Hartree-Fock
state `mft`. Intensities are calculated with [`intensities`](@ref) using the
same syntax as [`SpinWaveTheory`](@ref). The `measure` is built on the original
`ElectronicSystem`, e.g., with [`ssf_perp`](@ref) or [`ssf_trace`](@ref). The
spin of a site is summed over its orbitals.

The mean-field state is collinear with moments along ``z``. Bare particle-hole
bubbles ``χ_0`` of the onsite operators ``c^†_{iaσ} c_{ibσ'}`` are evaluated on
the integration grid of `mft`, and dressed as ``χ = (1 - χ_0 Γ)^{-1} χ_0``. The
vertex ``Γ`` is the derivative of the Hartree-Fock potential with respect to
the densities, which makes the RPA consistent with the mean-field state (e.g.,
Goldstone modes are gapless). Spin conservation decouples three sectors:

  - Longitudinal, ``σ' = σ``: yields ``\\mathcal{S}^{zz}``. For one orbital, the
    vertex is ``U`` between opposite spins.
  - Transverse, ``(σ, σ') = (↑, ↓)`` and ``(↓, ↑)``: yields
    ``\\mathcal{S}^{xx}``, ``\\mathcal{S}^{yy}``, ``\\mathcal{S}^{xy}`` and, in
    an ordered state, the magnon modes. For one orbital, the vertex is ``-U``.

For a noncollinear state (`noncollinear=true` in [`MeanFieldTheory`](@ref)),
spin is not conserved by the mean field, and all operators ``c^†_{iα} c_{iβ}``
over spin-orbitals form one sector, with the same vertex ``Γ``. This yields all
nine components ``\\mathcal{S}^{αβ}`` and costs roughly 16 times more per
``(𝐪, ω)``.

The structure factor follows from the fluctuation-dissipation theorem at the
electronic temperature `mft.kT`. The normalization is per chemical cell, as
for [`SpinWaveTheory`](@ref).
"""
struct RPA
    mft     :: MeanFieldTheory
    measure :: MeasureSpec
    μ       :: Float64                 # Chemical potential, consistent with states below
    Es      :: Array{Float64, 3}       # Energies [band, spin, k]
    ψs      :: Array{ComplexF64, 4}    # Bloch states [orbital, band, spin, k]
    ranges  :: Vector{Vector{Int}}     # Orbital (collinear) or spin-orbital (noncollinear) indices of each site
    pairidx :: Vector{Matrix{Int}}     # pairidx[i][a, b] indexes operator c†_{ia} c_{ib}
    Γ       :: NamedTuple              # Vertices for sectors L (longitudinal), pm, mp; or `full`
    proj    :: Matrix{Float64}         # Collinear: sums orbital-diagonal operators of each site
    spinproj :: Matrix{ComplexF64}     # Noncollinear: rows (μ, i) give S^μ_i in terms of the operators
end

# Indexing of the onsite operators c†_{ia} c_{ib}, one block of n² per site,
# where n is the number of orbitals (collinear) or spin-orbitals (noncollinear)
pair_indices(ints) = pair_indices_for_sizes([int.norb for int in ints])
function pair_indices_for_sizes(sizes)
    pairidx = Matrix{Int}[]
    offset = 0
    for n in sizes
        push!(pairidx, offset .+ [(a - 1) * n + b for a in 1:n, b in 1:n])
        offset += n^2
    end
    return pairidx, offset
end

# RPA vertex Γ[ν, μ] for operators O_ν = c†_γ c_α in spin sector (s1, s2) and
# O_μ = c†_β c_δ in sector (t1, t2). The induced Hartree-Fock potential is
# δΣ[α, γ] = Σ_βδ W[α, β, γ, δ] δ⟨c†_β c_δ⟩, which couples to c†_α c_γ = O_ν†.
# Hence Γ[(γ, α), (β, δ)] = W[α, β, γ, δ].
function rpa_vertex(ints, pairidx, M, (s1, s2), (t1, t2))
    Γ = zeros(ComplexF64, M, M)
    for (i, int) in enumerate(ints)
        n = int.norb
        W = hartree_fock_vertex(int)
        so(a, s) = spin_orbital(a, s, n)
        idx = pairidx[i]
        for c in 1:n, a in 1:n, b in 1:n, d in 1:n
            Γ[idx[c, a], idx[b, d]] = W[so(a, s2), so(b, t1), so(c, s1), so(d, t2)]
        end
    end
    return Γ
end

function RPA(mft::MeanFieldTheory; measure::MeasureSpec)
    if size(measure.observables)[2:5] != size(mft.mean_fields)
        error("Size mismatch. Check that measure is built using the original ElectronicSystem.")
    end
    eltype(measure.observables) == Vec3 || error("Measure must contain dipole observables.")

    mft.noncollinear && return noncollinear_rpa(mft, measure)

    ints = interactions_homog(mft.sys)
    ranges = collect.(orbital_ranges(ints))
    pairidx, M = pair_indices(ints)

    # Vertices of the three spin sectors. Longitudinal operators are ordered
    # as (↑↑ block, ↓↓ block).
    L = [rpa_vertex(ints, pairidx, M, (1, 1), (1, 1)) rpa_vertex(ints, pairidx, M, (1, 1), (2, 2));
         rpa_vertex(ints, pairidx, M, (2, 2), (1, 1)) rpa_vertex(ints, pairidx, M, (2, 2), (2, 2))]
    pm = rpa_vertex(ints, pairidx, M, (1, 2), (1, 2))
    mp = rpa_vertex(ints, pairidx, M, (2, 1), (2, 1))

    # Spin operators of site i sum the orbital-diagonal operators c†_{ia} c_{ia}
    proj = zeros(length(ints), M)
    for (i, int) in enumerate(ints), a in 1:int.norb
        proj[i, pairidx[i][a, a]] = 1
    end

    Es, ψs = bloch_states(mft.sys, mft.qs; noncollinear=false)
    # Recompute μ for the final mean fields, so that χ₀ is exactly consistent
    # with the self-consistency condition (required for Goldstone modes).
    μ = solve_chemical_potential(Es, mft.nelec, mft.kT)
    return RPA(mft, measure, μ, Es, ψs, ranges, pairidx, (; L, pm, mp), proj, zeros(ComplexF64, 0, 0))
end

# RPA about a noncollinear state: one sector of operators O = c†_{iα} c_{iβ}
# over spin-orbitals α = (a, σ), with vertex Γ[(γ, α), (β, δ)] = W[α, β, γ, δ].
function noncollinear_rpa(mft::MeanFieldTheory, measure::MeasureSpec)
    ints = interactions_homog(mft.sys)
    ranges = orbital_ranges(ints)
    No = last(last(ranges))
    so = spin_orbital_indices(ranges, No)
    pairidx, M = pair_indices_for_sizes([2int.norb for int in ints])

    Γ = zeros(ComplexF64, M, M)
    for (i, int) in enumerate(ints)
        W = hartree_fock_vertex(int)
        idx = pairidx[i]
        m = 2int.norb
        for δ in 1:m, β in 1:m, α in 1:m, γ in 1:m
            Γ[idx[γ, α], idx[β, δ]] = W[α, β, γ, δ]
        end
    end

    # S^μ_i = ½ Σ_a Σ_σσ' τ^μ_σσ' c†_{iaσ} c_{iaσ'}. Row (μ - 1) Na + i.
    Na = length(ints)
    τ = ([0 1; 1 0], [0 -im; im 0], [1 0; 0 -1])
    spinproj = zeros(ComplexF64, 3Na, M)
    for (i, int) in enumerate(ints), a in 1:int.norb, μ in 1:3, σ in 1:2, σ′ in 1:2
        n = int.norb
        spinproj[(μ - 1) * Na + i, pairidx[i][spin_orbital(a, σ, n), spin_orbital(a, σ′, n)]] = τ[μ][σ, σ′] / 2
    end

    Es, ψs = bloch_states(mft.sys, mft.qs; noncollinear=true)
    μ = solve_chemical_potential(Es, mft.nelec, mft.kT)
    return RPA(mft, measure, μ, Es, ψs, so, pairidx, (; full=Γ), zeros(0, 0), spinproj)
end

function Base.show(io::IO, ::MIME"text/plain", rpa::RPA)
    printstyled(io, "RPA\n"; bold=true, color=:underline)
    print(io, "  ", nsites(rpa.mft.sys), " sites, ", length(rpa.mft.qs), " k-points, kT = ", rpa.mft.kT)
end

# Particle-hole pairs for the bubble χ₀(q, ω) = (1/Nk) Σₚ wₚ vₚ vₚ† / (ω - Δₚ + iη)
# associated with the onsite operators Σ_k c†_{k,ia,s1} c_{k+q,ib,s2}, indexed
# by `rpa.pairidx`.
function particle_hole_pairs(rpa::RPA, Es_kq, ψs_kq, s1, s2)
    (; μ, Es, ψs, ranges, pairidx) = rpa
    kT = rpa.mft.kT
    No, _, _, Nk = size(ψs)
    M = sum(length, pairidx; init=0)
    V = zeros(ComplexF64, M, Nk * No^2)
    ws = zeros(Float64, Nk * No^2)
    Δs = zeros(Float64, Nk * No^2)
    P = 0
    @inbounds for ik in 1:Nk, n in 1:No, m in 1:No
        w = fermi(Es[n, s1, ik], μ, kT) - fermi(Es_kq[m, s2, ik], μ, kT)
        abs(w) < 1e-14 && continue
        P += 1
        for (i, r) in enumerate(ranges), (a, ra) in enumerate(r), (b, rb) in enumerate(r)
            V[pairidx[i][a, b], P] = conj(ψs[ra, n, s1, ik]) * ψs_kq[rb, m, s2, ik]
        end
        ws[P] = w
        Δs[P] = Es_kq[m, s2, ik] - Es[n, s1, ik]
    end
    V = V[:, 1:P]
    return (; V, Vc=similar(V), ws=resize!(ws, P), Δs=resize!(Δs, P), Nk)
end

# Accumulate χ₀(ω) = V diag(c) V† / Nk in place, with cₚ = wₚ / (ω - Δₚ + iη).
# The number of operators M is small and the number of pairs P large, so the
# cost is dominated by one BLAS matrix product of size M × P × M.
function bare_susceptibility!(χ0, pairs, ω, η)
    (; V, Vc, ws, Δs, Nk) = pairs
    M = size(V, 1)
    @inbounds for p in eachindex(ws)
        c = ws[p] / (ω - Δs[p] + im * η)
        for i in 1:M
            Vc[i, p] = V[i, p] * c
        end
    end
    mul!(χ0, Vc, V', 1 / Nk, false)
    return χ0
end

# Sublattice-resolved, RPA-dressed 3×3 spin susceptibility χ^{αβ}_{ij}
function rpa_susceptibility!(χ, pairs, Γ, proj, ω, η)
    M = size(proj, 2)
    (pairs_uu, pairs_dd, pairs_ud, pairs_du) = pairs
    u, d = 1:M, M+1:2M

    # Longitudinal sector: operators c†_{a↑} c_{b↑} and c†_{a↓} c_{b↓}
    χ0L = zeros(ComplexF64, 2M, 2M)
    bare_susceptibility!(view(χ0L, u, u), pairs_uu, ω, η)
    bare_susceptibility!(view(χ0L, d, d), pairs_dd, ω, η)
    χL = (I - χ0L * Γ.L) \ χ0L

    # Transverse sectors: c†_{a↑} c_{b↓} (summing to S⁺) and c†_{a↓} c_{b↑} (S⁻)
    χ0pm = bare_susceptibility!(zeros(ComplexF64, M, M), pairs_ud, ω, η)
    χ0mp = bare_susceptibility!(zeros(ComplexF64, M, M), pairs_du, ω, η)
    χpm = proj * ((I - χ0pm * Γ.pm) \ χ0pm) * proj'
    χmp = proj * ((I - χ0mp * Γ.mp) \ χ0mp) * proj'

    # Site-resolved n↑ and n↓ correlations
    χuu = proj * χL[u, u] * proj'
    χdd = proj * χL[d, d] * proj'
    χud = proj * χL[u, d] * proj'
    χdu = proj * χL[d, u] * proj'

    fill!(χ, 0)
    @. χ[1, 1, :, :] = (χpm + χmp) / 4
    @. χ[2, 2, :, :] = (χpm + χmp) / 4
    @. χ[1, 2, :, :] = (χmp - χpm) / 4im
    @. χ[2, 1, :, :] = (χpm - χmp) / 4im
    @. χ[3, 3, :, :] = (χuu + χdd - χud - χdu) / 4
    return χ
end

# Noncollinear version: a single sector over all spin-orbital operators.
# χ^{μν}_{ij} = Σ P^μ_i χ P^ν_j†, with P = `spinproj`.
function rpa_susceptibility_noncollinear!(χ, pairs, Γ, P, ω, η)
    M = size(P, 2)
    Na = size(χ, 3)
    χ0 = bare_susceptibility!(zeros(ComplexF64, M, M), pairs, ω, η)
    χr = (I - χ0 * Γ) \ χ0
    C = P * χr * P'
    for j in 1:Na, ν in 1:3, i in 1:Na, μ in 1:3
        χ[μ, ν, i, j] = C[(μ - 1) * Na + i, (ν - 1) * Na + j]
    end
    return χ
end

# Thermal factor 1 + n_B(ω), with sign. Singular at ω = 0.
function bose_prefactor(ω, kT)
    return -1 / expm1(-ω / kT)
end

# Energy-dependent damping. A constant iη would give χ''(ω = 0) ≠ 0, which the
# thermal factor ~ kT/ω then turns into a spurious 1/ω divergence of S(ω). The
# damping η(ω) = η |tanh(ω/η)| stays positive (retarded) but makes χ'' ∝ |ω|
# near zero, so S remains bounded. For |ω| ≫ η the broadening is unchanged.
damping(ω, η) = η * abs(tanh(ω / η))

# Structure factor matrix for the observables at a single energy ω ≠ 0
function rpa_structure_factor!(Sobs, χ, A, pairs, rpa::RPA, ω, η, kT, Ncells)
    if rpa.mft.noncollinear
        rpa_susceptibility_noncollinear!(χ, only(pairs), rpa.Γ.full, rpa.spinproj, ω, damping(ω, η))
    else
        rpa_susceptibility!(χ, pairs, rpa.Γ, rpa.proj, ω, damping(ω, η))
    end
    Na = size(χ, 3)
    Nobs = size(A, 1)

    # Contract with observables: χ^{μν} = Σ A^μ_{αi} χ^{αβ}_{ij} conj(A^ν_{βj})
    fill!(Sobs, 0)
    for i in 1:Na, j in 1:Na, α in 1:3, β in 1:3
        iszero(χ[α, β, i, j]) && continue
        for μ in 1:Nobs, ν in 1:Nobs
            Sobs[μ, ν] += A[μ, α, i] * χ[α, β, i, j] * conj(A[ν, β, j])
        end
    end

    # Fluctuation-dissipation: S = -(1 + n_B) / π × (χ - χ†) / 2i
    Sobs .= (-bose_prefactor(ω, kT) / (π * Ncells)) .* (Sobs .- Sobs') ./ 2im
    return Sobs
end

# Points per reciprocal lattice vector of the mean-field k-grid, along each axis
# of the flattened cell. Axes without hopping carry only k = 0 and return 0: the
# bands do not disperse there, so any q is equivalent to a grid point.
function k_grid_divisions(mft::MeanFieldTheory)
    return ntuple(3) do α
        n = length(unique(round(k[α]; digits=12) for k in mft.qs))
        n == 1 ? 0 : n
    end
end

# Whether k + q maps the k-grid onto itself. Off-grid q breaks the exact
# cancellation between χ₀ and the mean-field exchange splitting that keeps
# Goldstone modes gapless, so soft modes acquire spurious, possibly negative,
# weight at small q.
function on_k_grid(q_reshaped, divisions; atol=1e-6)
    return all(1:3) do α
        n = divisions[α]
        iszero(n) || abs(q_reshaped[α] * n - round(q_reshaped[α] * n)) < atol
    end
end

# Intensities at the q points with indices `iqs`. Returns the extremes of the
# diagonal S^{μμ} (to detect instability) and the number of off-grid q.
function rpa_intensities_chunk!(data, rpa::RPA, qpts, iqs, energies, η, divisions)
    (; mft, measure) = rpa
    sys = mft.sys
    kT = mft.kT
    cryst = orig_crystal(sys)
    rs_global = global_positions(sys)
    Na = nsites(sys)
    Ncells = Na / natoms(cryst)
    sites = CartesianIndices(size(mft.mean_fields))

    Nobs = num_observables(measure)
    corrbuf = zeros(ComplexF64, num_correlations(measure))
    χ = zeros(ComplexF64, 3, 3, Na, Na)
    A = zeros(ComplexF64, Nobs, 3, Na) # Observable amplitudes with phases
    Sobs = zeros(ComplexF64, Nobs, Nobs)
    Stmp = zeros(ComplexF64, Nobs, Nobs)
    δ = 1e-3 * min(kT, η) # Regularization scale near ω = 0
    Smin = Smax = 0.0
    noffgrid = 0

    for iq in iqs
        q = qpts.qs[iq]
        q_global = cryst.recipvecs * q
        q_reshaped = to_reshaped_rlu(sys, q)
        noffgrid += !on_k_grid(q_reshaped, divisions)

        for i in 1:Na, μ in 1:Nobs
            ff = get_swt_formfactor(measure, μ, i)
            pref = exp(-im * dot(q_global, rs_global[i])) * compute_form_factor(ff, norm2(q_global))
            A[μ, :, i] .= pref * measure.observables[μ, sites[i]]
        end

        Es_kq, ψs_kq = bloch_states(sys, [k + q_reshaped for k in mft.qs]; mft.noncollinear)
        pairs = if mft.noncollinear
            (particle_hole_pairs(rpa, Es_kq, ψs_kq, 1, 1),)
        else
            (particle_hole_pairs(rpa, Es_kq, ψs_kq, 1, 1),
             particle_hole_pairs(rpa, Es_kq, ψs_kq, 2, 2),
             particle_hole_pairs(rpa, Es_kq, ψs_kq, 1, 2),
             particle_hole_pairs(rpa, Es_kq, ψs_kq, 2, 1))
        end

        for (iω, ω) in enumerate(energies)
            if abs(ω) < δ
                # At ω = 0 the thermal factor diverges as kT/ω while χ''
                # vanishes linearly. Their product is smooth, so average
                # symmetric evaluations rather than amplify roundoff.
                rpa_structure_factor!(Sobs, χ, A, pairs, rpa, δ, η, kT, Ncells)
                Stmp .= Sobs
                rpa_structure_factor!(Sobs, χ, A, pairs, rpa, -δ, η, kT, Ncells)
                Sobs .= (Sobs .+ Stmp) ./ 2
            else
                rpa_structure_factor!(Sobs, χ, A, pairs, rpa, ω, η, kT, Ncells)
            end

            # Skip ω = 0, where a Goldstone pole at q = 0 makes S ill-defined
            if abs(ω) >= δ
                for μ in 1:Nobs
                    Smin = min(Smin, real(Sobs[μ, μ]))
                    Smax = max(Smax, real(Sobs[μ, μ]))
                end
            end

            map!(corrbuf, measure.corr_pairs) do (μ, ν)
                Sobs[μ, ν]
            end
            data[iω, iq] = measure.combiner(q_global, corrbuf)
        end
    end
    return (Smin, Smax, noffgrid)
end

function intensities(rpa::RPA, qpts; energies, kernel::AbstractBroadening)
    qpts = convert(AbstractQPoints, qpts)
    data = zeros(eltype(rpa.measure), length(energies), size(qpts.qs)...)
    return intensities!(data, rpa, qpts; energies, kernel)
end

function intensities!(data, rpa::RPA, qpts; energies, kernel::AbstractBroadening)
    qpts = convert(AbstractQPoints, qpts)
    @assert size(data) == (length(energies), size(qpts.qs)...)
    if !(kernel isa Broadening && kernel.name == "Lorentzian")
        error("RPA requires `kernel = lorentzian(; fwhm)`. Its width sets the iη broadening of all excitations.")
    end
    η = kernel.fwhm / 2
    cryst = orig_crystal(rpa.mft.sys)
    divisions = k_grid_divisions(rpa.mft)

    # Distribute q points over Julia threads, each with its own buffers. BLAS
    # runs single-threaded meanwhile, to avoid oversubscribing the cores.
    iqs = vec(collect(CartesianIndices(qpts.qs)))
    nchunks = min(Threads.nthreads(), length(iqs))
    chunks = [iqs[c:nchunks:end] for c in 1:nchunks]
    blas_threads = BLAS.get_num_threads()
    nchunks > 1 && BLAS.set_num_threads(1)
    stats = try
        tasks = map(chunks) do chunk
            Threads.@spawn rpa_intensities_chunk!(data, rpa, qpts, chunk, energies, η, divisions)
        end
        fetch.(tasks)
    finally
        nchunks > 1 && BLAS.set_num_threads(blas_threads)
    end
    Smin = minimum(first, stats; init=0.0)
    Smax = maximum(x -> x[2], stats; init=0.0)
    noffgrid = sum(last, stats; init=0)

    if noffgrid > 0
        spacing = join((iszero(n) ? "any" : "1/$n" for n in divisions), ", ")
        @warn "$noffgrid of $(length(qpts.qs)) q points are not on the mean-field k-grid \
               (spacing $spacing in RLU of the cell used by the mean field). Off-grid q gives \
               discretization errors that are largest for soft modes at small q, and can \
               produce negative intensities. Use q at multiples of the grid spacing, or a \
               smaller `dq`."
    end

    # A stable state has S^{μμ}(q, ω) ≥ 0. Large negative values signal that
    # the mean-field state is not a local minimum, e.g. 1 + U χ₀(q, 0) < 0.
    if Smin < -1e-3 * Smax
        cause = noffgrid > 0 ?
            "Some q points are off the k-grid (see above), which can cause this; check with \
             on-grid q or a smaller `dq` before concluding the state is unstable." :
            "The mean-field state is likely unstable to spin fluctuations; try other parameters \
             or a different mean-field solution."
        @warn "RPA intensities are negative (min $(round(Smin; sigdigits=3)) vs max $(round(Smax; sigdigits=3))). $cause"
    end

    return Intensities(cryst, qpts, collect(Float64, energies), data)
end
