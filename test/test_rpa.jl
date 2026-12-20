@testitem "Stoner ferromagnet" begin
    # 1D Hubbard chain at quarter filling (n = 1/2 per site). Mean-field Stoner
    # criterion: ferromagnetism when U ρ(E_F) > 1, with per-spin DOS
    # ρ(E_F) = 1 / (2π t sin k_F) and k_F = π/4, giving U_c ≈ 4.44 t.
    # Orthorhombic cell so that hopping does not propagate by symmetry to y.
    function stoner_mean_fields(U)
        cryst = Crystal(lattice_vectors(1, 2, 10, 90, 90, 90), [[0, 0, 0]])
        sys = ElectronicSystem(cryst; seed=1)
        set_hopping!(sys, 1, Bond(1, 1, [1, 0, 0]))
        set_hubbard!(sys, U, 1)
        # q-grid level spacing near E_F (~0.018 t) must be small compared to kT
        mft = MeanFieldTheory(sys; filling=0.5, kT=0.05, dq=0.002)
        @test mft.converged
        return mft.mean_fields[1]
    end

    # Below U_c: paramagnet, equal spin populations
    nup, ndn = stoner_mean_fields(2)
    @test isapprox(nup + ndn, 0.5; atol=1e-8)
    @test isapprox(nup, ndn; atol=1e-6)

    # Far above U_c: fully polarized ferromagnet (either spin direction)
    nup, ndn = stoner_mean_fields(10)
    @test isapprox(nup + ndn, 0.5; atol=1e-8)
    @test isapprox(abs(nup - ndn), 0.5; atol=1e-8)
end

@testitem "Hubbard antiferromagnet" begin
    # Half-filled chain in a two-site supercell. Hartree bands are
    # E(k) = U/2 ± √(ε_k² + Δ²) with ε_k = -2t cos k and Δ = U |n↑ - n↓| / 2.
    cryst = Crystal(lattice_vectors(1, 2, 10, 90, 90, 90), [[0, 0, 0]])
    sys = ElectronicSystem(cryst; dims=(2, 1, 1), seed=1)
    t, U = 1.0, 4.0
    set_hopping!(sys, t, Bond(1, 1, [1, 0, 0]))
    set_hubbard!(sys, U, 1)
    set_mean_field!(sys, (0.6, 0.4), (1, 1, 1, 1))
    set_mean_field!(sys, (0.4, 0.6), (2, 1, 1, 1))
    mft = MeanFieldTheory(sys; filling=1, kT=0.05, dq=0.002, init=:system)
    @test mft.converged
    @test size(mft.mean_fields) == size(sys.mean_fields)

    (n1up, n1dn), (n2up, n2dn) = mft.mean_fields[1], mft.mean_fields[2]
    @test isapprox(n1up + n1dn, 1; atol=1e-8)
    @test isapprox(n1up, n2dn; atol=1e-8)
    @test abs(n1up - n1dn) > 0.5
    @test isapprox(mft.μ, U/2; atol=1e-8)

    # Bands at q in RLU of the original chemical cell
    Δ = U * abs(n1up - n1dn) / 2
    qs = [[q, 0, 0] for q in range(-0.5, 0.5, 11)]
    bands = dispersion(mft, qs)
    for (iq, q) in enumerate(qs)
        εk = -2t * cos(2π * q[1])
        @test isapprox(bands.up[:, iq], U/2 .+ [-1, 1] * sqrt(εk^2 + Δ^2); atol=1e-10)
        @test isapprox(bands.down[:, iq], bands.up[:, iq]; atol=1e-10)
    end
end

@testitem "Mean-field filling conventions" begin
    # Two inequivalent atoms per cell; staggered potential
    cryst = Crystal(lattice_vectors(2, 3, 10, 90, 90, 90), [[0, 0, 0], [1/2, 0, 0]], 1)
    sys = ElectronicSystem(cryst; seed=0)
    set_hopping!(sys, 1, Bond(1, 2, [0, 0, 0]))
    set_hopping!(sys, 1, Bond(2, 1, [1, 0, 0]))
    set_onsite_potential!(sys, 0.5, 1)
    set_hubbard!(sys, 1, 1)
    set_hubbard!(sys, 1, 2)
    kw = (; kT=0.1, dq=0.01, init=:uniform)
    mft1 = MeanFieldTheory(sys; filling=0.75, kw...)
    mft2 = MeanFieldTheory(sys; electrons_per_cell=1.5, kw...)
    @test mft1.converged && mft2.converged
    @test isapprox(sum(sum, mft1.mean_fields), 1.5; atol=1e-8)
    @test isapprox(mft1.mean_fields, mft2.mean_fields; atol=1e-8)
    # Higher potential on atom 1 depletes it
    @test sum(mft1.mean_fields[1]) < sum(mft1.mean_fields[2])

    # Same physics in a supercell: electrons_per_cell refers to the chemical cell
    sys2 = repeat_periodically(sys, (2, 1, 1))
    mft3 = MeanFieldTheory(sys2; electrons_per_cell=1.5, kw...)
    @test isapprox(mft3.μ, mft1.μ; atol=1e-6)
    @test isapprox(mft3.mean_fields[1, 1, 1, :], mft1.mean_fields[1, 1, 1, :]; atol=1e-6)
end

@testitem "RPA paramagnet spin isotropy" begin
    # Without magnetic order, the RPA structure factor must be rotationally
    # invariant: Sˣˣ = Sʸʸ = Sᶻᶻ, with vanishing off-diagonal components. This
    # checks consistency of the longitudinal and transverse channels.
    cryst = Crystal(lattice_vectors(1, 2, 10, 90, 90, 90), [[0, 0, 0]])
    sys = ElectronicSystem(cryst; seed=0)
    set_hopping!(sys, 1, Bond(1, 1, [1, 0, 0]))
    set_hubbard!(sys, 2, 1)
    mft = MeanFieldTheory(sys; filling=0.5, kT=0.05, dq=0.005, init=:uniform)
    rpa = RPA(mft; measure=ssf_custom((q, ssf) -> ssf, sys))
    res = intensities(rpa, [[0.2, 0, 0], [0.35, 0, 0]]; energies=range(-1, 4, 26), kernel=lorentzian(fwhm=0.2))
    S = res.data
    Smax = maximum(s -> abs(s[3, 3]), S)
    @test Smax > 0.05
    @test all(s -> isapprox(s[1, 1], s[3, 3]; atol=1e-12 * Smax), S)
    @test all(s -> isapprox(s[2, 2], s[3, 3]; atol=1e-12 * Smax), S)
    @test all(s -> abs(s[1, 3]) + abs(s[2, 3]) + abs(s[1, 2]) < 1e-12 * Smax, S)
    @test all(s -> real(s[3, 3]) > -1e-10 * Smax, S)
end

@testitem "RPA magnons of Hubbard antiferromagnet" begin
    # At large U, the half-filled Hubbard chain maps to a spin-1/2 Heisenberg
    # chain with J = 4t²/U. RPA magnons should reproduce linear spin wave theory
    # up to corrections of order (t/U)².
    t, U, kT = 1.0, 20.0, 0.02
    cryst = Crystal(lattice_vectors(1, 2, 10, 90, 90, 90), [[0, 0, 0]])
    sys = ElectronicSystem(cryst; dims=(2, 1, 1), seed=0)
    set_hopping!(sys, t, Bond(1, 1, [1, 0, 0]))
    set_hubbard!(sys, U, 1)
    set_mean_field!(sys, (0.9, 0.1), (1, 1, 1, 1))
    set_mean_field!(sys, (0.1, 0.9), (2, 1, 1, 1))
    mft = MeanFieldTheory(sys; filling=1, kT, dq=0.01, init=:system)
    rpa = RPA(mft; measure=ssf_trace(sys))
    qs = [[0.1, 0, 0], [0.25, 0, 0], [0.4, 0, 0]]
    energies = range(0.002, 0.3, 1500)
    res = intensities(rpa, qs; energies, kernel=lorentzian(fwhm=0.004))

    sys_spin = System(cryst, [1 => Moment(s=1/2, g=2)], :dipole; dims=(2, 1, 1))
    set_exchange!(sys_spin, 4t^2/U, Bond(1, 1, [1, 0, 0]))
    set_dipole!(sys_spin, [0, 0, 1], (1, 1, 1, 1))
    set_dipole!(sys_spin, [0, 0, -1], (2, 1, 1, 1))
    swt = SpinWaveTheory(sys_spin; measure=ssf_trace(sys_spin; apply_g=false))
    bands = intensities_bands(swt, qs; kT)

    for iq in eachindex(qs)
        col = res.data[:, iq]
        ϵ = maximum(bands.disp[:, iq])
        weight = sum(bands.data[:, iq][bands.disp[:, iq] .> 0])
        @test isapprox(energies[argmax(col)], ϵ; atol=2step(energies))
        @test isapprox(sum(col) * step(energies), weight; rtol=0.05)
    end
end

@testitem "RPA ferromagnet positivity and Goldstone mode" begin
    # Fully polarized, stable Hubbard chain ferromagnet. The transverse
    # structure factor must be non-negative, including at ω = 0 where the
    # thermal factor is singular. The magnon is gapless at q = 0 and quadratic
    # at small q.
    cryst = Crystal(lattice_vectors(1, 2, 10, 90, 90, 90), [[0, 0, 0]])
    sys = ElectronicSystem(cryst; seed=0)
    set_hopping!(sys, 1, Bond(1, 1, [1, 0, 0]))
    set_hubbard!(sys, 10, 1)
    set_mean_field!(sys, (0.4, 0.1), (1, 1, 1, 1))
    mft = MeanFieldTheory(sys; filling=0.5, kT=0.05, dq=0.002, init=:system)
    @test mft.converged
    measure = ssf_custom((q, ssf) -> real(ssf[1, 1] + ssf[2, 2]), sys)
    rpa = RPA(mft; measure)
    qs = [[0.1, 0, 0], [0.2, 0, 0]]
    energies = range(-0.5, 1.5, 801)
    res = intensities(rpa, qs; energies, kernel=lorentzian(fwhm=0.01))
    @test minimum(res.data) > -1e-6 * maximum(res.data)
    ω1, ω2 = [energies[argmax(res.data[:, iq] .* (energies .> 0))] for iq in 1:2]
    @test 0 < ω1 < ω2
    @test isapprox(ω2 / ω1, 4; rtol=0.15) # ω ≈ D q² at small q
end

@testitem "RPA detailed balance and instability warning" begin
    using LinearAlgebra
    cryst = Crystal(lattice_vectors(1, 2, 10, 90, 90, 90), [[0, 0, 0]])

    # Zeeman-split chain. The chiral channel Im S^{xy} has no ω ↔ -ω cancellation,
    # so a constant iη broadening would make it diverge as 1/ω.
    sys = ElectronicSystem(cryst; seed=0)
    set_hopping!(sys, 1, Bond(1, 1, [1, 0, 0]))
    set_onsite_potential!(sys, (-0.5, 0.5), 1)
    set_hubbard!(sys, 1.0, 1)
    kT = 0.05
    mft = MeanFieldTheory(sys; filling=0.6, kT, dq=0.002, init=:uniform)
    energies = [-0.3, -0.1, -1e-4, 1e-4, 0.1, 0.3]
    kernel = lorentzian(fwhm=0.2)
    chiral = intensities(RPA(mft; measure=ssf_custom((q, s) -> imag(s[1, 2]), sys)), [[0.1, 0, 0]]; energies, kernel).data[:, 1]
    @test maximum(abs, chiral) < 0.05
    for (name, f) in (("xx+yy", s -> real(s[1, 1] + s[2, 2])), ("zz", s -> real(s[3, 3])))
        d = intensities(RPA(mft; measure=ssf_custom((q, s) -> f(s), sys)), [[0.1, 0, 0]]; energies, kernel).data[:, 1]
        @test all(≥(0), d)
        # S(-ω) = exp(-ω/kT) S(ω)
        @test d[2] ≈ exp(-0.1/kT) * d[5] rtol=1e-6
        @test d[1] ≈ exp(-0.3/kT) * d[6] rtol=1e-6
    end

    # A fully polarized chain at U = 6 has negative spin stiffness, so RPA must warn.
    sys = ElectronicSystem(cryst; seed=0)
    set_hopping!(sys, 1, Bond(1, 1, [1, 0, 0]))
    set_hubbard!(sys, 6.0, 1)
    set_mean_field!(sys, (0.6, 0.0), (1, 1, 1, 1))
    mft = MeanFieldTheory(sys; filling=0.6, kT=0.05, dq=0.002, init=:system)
    rpa = RPA(mft; measure=ssf_custom((q, s) -> real(s[1, 1] + s[2, 2]), sys))
    @test_logs (:warn, r"unstable") intensities(rpa, [[0.05, 0, 0]]; energies=range(0.01, 1, 50), kernel=lorentzian(fwhm=0.05))
end

@testitem "RPA intensities on a q-space grid" begin
    cryst = Crystal(lattice_vectors(1, 1, 10, 90, 90, 90), [[0, 0, 0]])
    sys = ElectronicSystem(cryst; seed=0)
    set_hopping!(sys, 1, Bond(1, 1, [1, 0, 0]))
    set_hopping!(sys, 1, Bond(1, 1, [0, 1, 0]))
    set_hubbard!(sys, 1.0, 1)
    mft = MeanFieldTheory(sys; filling=0.4, kT=0.1, dq=0.05, init=:uniform)
    rpa = RPA(mft; measure=ssf_trace(sys))
    energies = [0.5, 1.0]
    kernel = lorentzian(fwhm=0.2)
    grid = q_space_grid(cryst, [1, 0, 0], range(0, 0.5, 3), [0, 1, 0], range(0, 0.5, 4))
    res = intensities(rpa, grid; energies, kernel)
    @test size(res.data) == (2, 3, 4)
    ref = intensities(rpa, vec(grid.qs); energies, kernel)
    @test vec(res.data) ≈ vec(ref.data)
end
