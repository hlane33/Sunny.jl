"""
    RPA(mft::MeanFieldTheory; measure)

Random phase approximation for the dynamical spin structure factor of the
Hubbard model, about the self-consistent mean-field state `mft`. Intensities
are calculated with [`intensities`](@ref) using the same syntax as
[`SpinWaveTheory`](@ref). The `measure` is built on the original
`ElectronicSystem`, e.g., with [`ssf_perp`](@ref) or [`ssf_trace`](@ref).

The mean-field state is collinear with moments along ``z``. Bare particle-hole
bubbles ``χ_0`` are evaluated on the integration grid of `mft`, and dressed by
the Hubbard interaction in two decoupled channels:

  - Longitudinal: spin-resolved densities ``(n_↑, n_↓)``, with vertex ``U``
    between opposite spins, ``χ = (1 - χ_0 V)^{-1} χ_0``. This yields
    ``\\mathcal{S}^{zz}``.
  - Transverse: spin flips ``S^±``, with vertex ``-U``, ``χ^{+-} = (1 + χ_0^{+-}
    U)^{-1} χ_0^{+-}``. This yields ``\\mathcal{S}^{xx}``, ``\\mathcal{S}^{yy}``,
    ``\\mathcal{S}^{xy}`` and, in an ordered state, the magnon modes.

The structure factor follows from the fluctuation-dissipation theorem at the
electronic temperature `mft.kT`. The normalization is per chemical cell, as
for [`SpinWaveTheory`](@ref).
"""
struct RPA
    mft     :: MeanFieldTheory
    measure :: MeasureSpec
    μ       :: Float64              # Chemical potential, consistent with states below
    Es      :: Array{Float64, 3}    # Energies [band, spin, k]
    ψs      :: Array{ComplexF64, 4} # Bloch states [site, band, spin, k]
end

function RPA(mft::MeanFieldTheory; measure::MeasureSpec)
    if size(measure.observables)[2:5] != size(mft.mean_fields)
        error("Size mismatch. Check that measure is built using the original ElectronicSystem.")
    end
    eltype(measure.observables) == Vec3 || error("Measure must contain dipole observables.")

    Es, ψs = bloch_states(mft.sys, mft.qs)
    # Recompute μ for the final mean fields, so that χ₀ is exactly consistent
    # with the self-consistency condition (required for Goldstone modes).
    μ = solve_chemical_potential(Es, mft.nelec, mft.kT)
    return RPA(mft, measure, μ, Es, ψs)
end

function Base.show(io::IO, ::MIME"text/plain", rpa::RPA)
    printstyled(io, "RPA\n"; bold=true, color=:underline)
    print(io, "  ", nsites(rpa.mft.sys), " sites, ", length(rpa.mft.qs), " k-points, kT = ", rpa.mft.kT)
end

# Diagonalize the mean-field Hamiltonians at each wavevector in RLU of the
# flattened cell
function bloch_states(sys::ElectronicSystem, ks_reshaped)
    Na = nsites(sys)
    ints = interactions_homog(sys)
    n = vec(sys.mean_fields)
    Hs = (zeros(ComplexF64, Na, Na), zeros(ComplexF64, Na, Na))
    Es = zeros(Na, 2, length(ks_reshaped))
    ψs = zeros(ComplexF64, Na, Na, 2, length(ks_reshaped))
    for (ik, k) in enumerate(ks_reshaped)
        mean_field_hamiltonians!(Hs..., ints, n, k)
        for s in 1:2
            F = eigen!(Hermitian(Hs[s]))
            Es[:, s, ik] .= F.values
            ψs[:, :, s, ik] .= F.vectors
        end
    end
    return Es, ψs
end

# Particle-hole pairs for the bubble χ₀(q, ω) = (1/Nk) Σₚ wₚ vₚ vₚ† / (ω - Δₚ + iη)
# associated with operators Σ_k c†_{k,i,s1} c_{k+q,i,s2} on each site i.
function particle_hole_pairs(rpa::RPA, Es_kq, ψs_kq, s1, s2)
    (; μ, Es, ψs) = rpa
    kT = rpa.mft.kT
    Na, _, _, Nk = size(ψs)
    V = zeros(ComplexF64, Na, Nk * Na^2)
    ws = zeros(Float64, Nk * Na^2)
    Δs = zeros(Float64, Nk * Na^2)
    P = 0
    @inbounds for ik in 1:Nk, a in 1:Na, b in 1:Na
        w = fermi(Es[a, s1, ik], μ, kT) - fermi(Es_kq[b, s2, ik], μ, kT)
        abs(w) < 1e-14 && continue
        P += 1
        for i in 1:Na
            V[i, P] = conj(ψs[i, a, s1, ik]) * ψs_kq[i, b, s2, ik]
        end
        ws[P] = w
        Δs[P] = Es_kq[b, s2, ik] - Es[a, s1, ik]
    end
    return (; V=V[:, 1:P], ws=resize!(ws, P), Δs=resize!(Δs, P), Nk)
end

# Accumulate χ₀(ω) in place. The number of sites Na is typically small, while
# the number of pairs P is large, so loop over pairs without allocation.
function bare_susceptibility!(χ0, pairs, ω, η)
    (; V, ws, Δs, Nk) = pairs
    Na = size(V, 1)
    fill!(χ0, 0)
    @inbounds for p in eachindex(ws)
        c = ws[p] / (ω - Δs[p] + im * η)
        for j in 1:Na
            cv = c * conj(V[j, p])
            for i in 1:Na
                χ0[i, j] += V[i, p] * cv
            end
        end
    end
    χ0 ./= Nk
    return χ0
end

# Sublattice-resolved, RPA-dressed 3×3 spin susceptibility χ^{αβ}_{ij}
function rpa_susceptibility!(χ, pairs, Us, ω, η)
    Na = length(Us)
    (pairs_uu, pairs_dd, pairs_ud, pairs_du) = pairs
    u, d = 1:Na, Na+1:2Na

    # Longitudinal channel in basis (i↑, i↓). Interaction couples opposite spins.
    χ0L = zeros(ComplexF64, 2Na, 2Na)
    bare_susceptibility!(view(χ0L, u, u), pairs_uu, ω, η)
    bare_susceptibility!(view(χ0L, d, d), pairs_dd, ω, η)
    VL = [zeros(Na, Na) Diagonal(Us); Diagonal(Us) zeros(Na, Na)]
    χL = (I - χ0L * VL) \ χ0L

    # Transverse channels: S⁺ = c†↑ c↓ and S⁻ = c†↓ c↑, with vertex -U
    χ0pm = bare_susceptibility!(zeros(ComplexF64, Na, Na), pairs_ud, ω, η)
    χ0mp = bare_susceptibility!(zeros(ComplexF64, Na, Na), pairs_du, ω, η)
    χpm = (I + χ0pm * Diagonal(Us)) \ χ0pm
    χmp = (I + χ0mp * Diagonal(Us)) \ χ0mp

    fill!(χ, 0)
    @. χ[1, 1, :, :] = (χpm + χmp) / 4
    @. χ[2, 2, :, :] = (χpm + χmp) / 4
    @. χ[1, 2, :, :] = (χmp - χpm) / 4im
    @. χ[2, 1, :, :] = (χpm - χmp) / 4im
    @. χ[3, 3, :, :] = (χL[u, u] + χL[d, d] - χL[u, d] - χL[d, u]) / 4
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
function rpa_structure_factor!(Sobs, χ, A, pairs, Us, ω, η, kT, Ncells)
    rpa_susceptibility!(χ, pairs, Us, ω, damping(ω, η))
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

    (; mft, measure) = rpa
    sys = mft.sys
    kT = mft.kT
    cryst = orig_crystal(sys)
    rs_global = global_positions(sys)
    Na = nsites(sys)
    Ncells = Na / natoms(cryst)
    Us = [int.hubbard for int in interactions_homog(sys)]
    sites = CartesianIndices(size(mft.mean_fields))

    Nobs = num_observables(measure)
    corrbuf = zeros(ComplexF64, num_correlations(measure))
    χ = zeros(ComplexF64, 3, 3, Na, Na)
    A = zeros(ComplexF64, Nobs, 3, Na) # Observable amplitudes with phases
    Sobs = zeros(ComplexF64, Nobs, Nobs)
    Stmp = zeros(ComplexF64, Nobs, Nobs)
    δ = 1e-3 * min(kT, η) # Regularization scale near ω = 0
    Smin = Smax = 0.0     # Extremes of the diagonal S^{μμ}, used to detect instability

    for (iq, q) in pairs(qpts.qs)
        q_global = cryst.recipvecs * q
        q_reshaped = to_reshaped_rlu(sys, q)

        for i in 1:Na, μ in 1:Nobs
            ff = get_swt_formfactor(measure, μ, i)
            pref = exp(-im * dot(q_global, rs_global[i])) * compute_form_factor(ff, norm2(q_global))
            A[μ, :, i] .= pref * measure.observables[μ, sites[i]]
        end

        Es_kq, ψs_kq = bloch_states(sys, [k + q_reshaped for k in mft.qs])
        pairs = (particle_hole_pairs(rpa, Es_kq, ψs_kq, 1, 1),
                 particle_hole_pairs(rpa, Es_kq, ψs_kq, 2, 2),
                 particle_hole_pairs(rpa, Es_kq, ψs_kq, 1, 2),
                 particle_hole_pairs(rpa, Es_kq, ψs_kq, 2, 1))

        for (iω, ω) in enumerate(energies)
            if abs(ω) < δ
                # At ω = 0 the thermal factor diverges as kT/ω while χ''
                # vanishes linearly. Their product is smooth, so average
                # symmetric evaluations rather than amplify roundoff.
                rpa_structure_factor!(Sobs, χ, A, pairs, Us, δ, η, kT, Ncells)
                Stmp .= Sobs
                rpa_structure_factor!(Sobs, χ, A, pairs, Us, -δ, η, kT, Ncells)
                Sobs .= (Sobs .+ Stmp) ./ 2
            else
                rpa_structure_factor!(Sobs, χ, A, pairs, Us, ω, η, kT, Ncells)
            end

            for μ in 1:Nobs
                Smin = min(Smin, real(Sobs[μ, μ]))
                Smax = max(Smax, real(Sobs[μ, μ]))
            end

            map!(corrbuf, measure.corr_pairs) do (μ, ν)
                Sobs[μ, ν]
            end
            data[iω, iq] = measure.combiner(q_global, corrbuf)
        end
    end

    # A stable state has S^{μμ}(q, ω) ≥ 0. Large negative values signal that
    # the mean-field state is not a local minimum, e.g. 1 + U χ₀(q, 0) < 0.
    if Smin < -1e-3 * Smax
        @warn "RPA intensities are negative (min $(round(Smin; sigdigits=3)) vs max $(round(Smax; sigdigits=3))). \
               The mean-field state is likely unstable to spin fluctuations; try other parameters \
               or a different mean-field solution."
    end

    return Intensities(cryst, qpts, collect(Float64, energies), data)
end
