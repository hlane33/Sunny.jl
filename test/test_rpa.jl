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

    # q off the k-grid (spacing 1/500 along the chain) warns. The chain has no
    # hopping along y or z, so any q component there is on the grid.
    rpa = RPA(mft; measure=ssf_custom((q, s) -> real(s[3, 3]), sys))
    @test_logs intensities(rpa, [[0.1, 0.37, 0.2]]; energies=[0.1], kernel)
    @test_logs (:warn, r"1 of 2 q points are not on the mean-field k-grid") intensities(rpa, [[0.1, 0, 0], [0.1003, 0, 0]]; energies=[0.1], kernel)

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
    grid = q_space_grid(cryst, [1, 0, 0], range(0, 0.5, 3), [0, 1, 0], range(0, 0.45, 4))
    res = intensities(rpa, grid; energies, kernel)
    @test size(res.data) == (2, 3, 4)
    ref = intensities(rpa, vec(grid.qs); energies, kernel)
    @test vec(res.data) ≈ vec(ref.data)
end

@testitem "Kanamori interaction tensor" begin
    using LinearAlgebra

    # Exact two-electron spectrum of one atom with two orbitals. Jordan-Wigner
    # fermions on the four spin-orbitals, indexed as Sunny.spin_orbital.
    function two_electron_spectrum(U, Up, J, Jp)
        V = Sunny.kanamori_tensor(2, U, Up, J, Jp)
        n = 4
        a = [0 1; 0 0]; Z = Diagonal([1, -1]); Id = Matrix(I, 2, 2)
        c = [kron([k < j ? Z : k == j ? a : Id for k in 1:n]...) for j in 1:n]
        H = zeros(2^n, 2^n)
        for α in 1:n, β in 1:n, γ in 1:n, δ in 1:n
            iszero(V[α, β, γ, δ]) && continue
            H += V[α, β, γ, δ] / 2 * c[α]' * c[β]' * c[δ] * c[γ]
        end
        N = sum(cj' * cj for cj in c)
        two = findall(≈(2), diag(N))
        return sort(eigvals(Hermitian(H[two, two])))
    end

    # General Kanamori: triplet U′-J, inter-orbital singlet U′+J, and
    # intra-orbital pairs U ± J′
    U, Up, J, Jp = 4.0, 2.5, 0.7, 0.5
    @test two_electron_spectrum(U, Up, J, Jp) ≈ sort([Up-J, Up-J, Up-J, Up+J, U-Jp, U+Jp])

    # Rotationally invariant case: U-3J (×3), U-J (×2), U+J
    U, J = 4.0, 0.7
    @test two_electron_spectrum(U, U-2J, J, J) ≈ [U-3J, U-3J, U-3J, U-J, U-J, U+J]

    # Hartree-Fock potential for orbital-diagonal densities:
    # Σ_{a↑} = U n_{a↓} + U′ n_{b↓} + (U′-J) n_{b↑}, b ≠ a
    cryst = Crystal(lattice_vectors(1, 1, 10, 90, 90, 90), [[0, 0, 0]])
    sys = ElectronicSystem(cryst; orbitals=2)
    set_kanamori!(sys, 1; U, J=0.7, Up=2.5, Jp=0.5)
    ints = Sunny.interactions_homog(sys)
    nup, ndn = [0.3, 0.6], [0.2, 0.1]
    ρ = (ComplexF64.(diagm(nup)), ComplexF64.(diagm(ndn)))
    Σup, Σdn = only(Sunny.hartree_fock_potentials(ints, Sunny.hartree_fock_vertex.(ints), [ρ]))
    J, Up = 0.7, 2.5
    @test diag(Σup) ≈ [U*ndn[1] + Up*ndn[2] + (Up-J)*nup[2], U*ndn[2] + Up*ndn[1] + (Up-J)*nup[1]]
    @test diag(Σdn) ≈ [U*nup[1] + Up*nup[2] + (Up-J)*ndn[2], U*nup[2] + Up*nup[1] + (Up-J)*ndn[1]]
    @test norm(Σup - Diagonal(Σup)) < 1e-14
end

@testitem "Multi-orbital mean field" begin
    using LinearAlgebra

    # Two decoupled orbitals on one atom are equivalent to two atoms without
    # hopping between them.
    latvecs = lattice_vectors(1, 2, 10, 90, 90, 90)
    sys_orb = ElectronicSystem(Crystal(latvecs, [[0, 0, 0]]); orbitals=2)
    set_hopping!(sys_orb, Diagonal([1.0, 0.6]), Bond(1, 1, [1, 0, 0]))
    set_onsite_potential!(sys_orb, Diagonal([0.0, 0.3]), 1)
    set_hubbard!(sys_orb, 2.0, 1)

    sys_at = ElectronicSystem(Crystal(latvecs, [[0, 0, 0], [0, 0, 1/2]], 1))
    set_hopping!(sys_at, 1.0, Bond(1, 1, [1, 0, 0]))
    set_hopping!(sys_at, 0.6, Bond(2, 2, [1, 0, 0]))
    set_onsite_potential!(sys_at, 0.3, 2)
    set_hubbard!(sys_at, 2.0, 1)
    set_hubbard!(sys_at, 2.0, 2)

    opts = (; electrons_per_cell=1.2, kT=0.05, dq=0.005, init=:uniform)
    mft_orb = MeanFieldTheory(sys_orb; opts...)
    mft_at = MeanFieldTheory(sys_at; opts...)
    @test mft_orb.μ ≈ mft_at.μ atol=1e-8
    ρup, ρdn = only(mft_orb.densities)
    @test real(diag(ρup)) ≈ [mft_at.mean_fields[1][1], mft_at.mean_fields[2][1]] atol=1e-8
    @test sum(only(mft_orb.mean_fields)) ≈ 1.2
    qs = [[0.1, 0, 0], [0.37, 0, 0]]
    @test dispersion(mft_orb, qs).up ≈ dispersion(mft_at, qs).up atol=1e-8

    # Hund's coupling drives ferromagnetism. For two degenerate orbitals, the
    # exchange splitting is (U + J) m, so U + J replaces U in the Stoner
    # criterion of the chain at quarter filling per orbital (U_c ≈ 4.44).
    function magnetizations(U, J)
        sys = ElectronicSystem(Crystal(latvecs, [[0, 0, 0]]); orbitals=2)
        set_hopping!(sys, 1.0, Bond(1, 1, [1, 0, 0]))
        set_kanamori!(sys, 1; U, J)
        set_mean_field!(sys, ([0.4, 0.4], [0.1, 0.1]), (1, 1, 1, 1))
        mft = MeanFieldTheory(sys; filling=1.0, kT=0.05, dq=0.002, init=:system)
        ρup, ρdn = only(mft.densities)
        return real(diag(ρup) - diag(ρdn))
    end
    @test all(m -> abs(m) < 1e-6, magnetizations(4.0, 0.0))
    m = magnetizations(4.0, 1.0)
    @test all(>(0.2), m)

    # Hopping matrices on a bond reversed by symmetry must be Hermitian
    cryst = Crystal(latvecs, [[0, 0, 0]])
    T = [1.0 0.3; -0.2 0.5]
    @test_throws "must be Hermitian" set_hopping!(ElectronicSystem(cryst; orbitals=2), T, Bond(1, 1, [1, 0, 0]))

    # Without symmetry, any matrix is allowed, and the reverse hop is T†
    sys = ElectronicSystem(Crystal(latvecs, [[0, 0, 0]], 1); orbitals=2)
    set_hopping!(sys, T, Bond(1, 1, [1, 0, 0]))
    mft = MeanFieldTheory(sys; filling=1.0, kT=0.1, dq=0.05, init=:uniform)
    k = 0.23
    Hup, _ = Sunny.mean_field_hamiltonians(mft, [k, 0, 0])
    @test Hup ≈ -T * cis(2π*k) - T' * cis(-2π*k)
end

@testitem "Multi-orbital RPA" begin
    using LinearAlgebra
    latvecs = lattice_vectors(1, 2, 10, 90, 90, 90)

    # Two decoupled orbitals on one atom give the same spectrum as two atoms
    # without hopping between them. The atoms are offset along c, so phases
    # agree for in-plane q.
    sys_orb = ElectronicSystem(Crystal(latvecs, [[0, 0, 0]]); orbitals=2)
    set_hopping!(sys_orb, Diagonal([1.0, 0.6]), Bond(1, 1, [1, 0, 0]))
    set_onsite_potential!(sys_orb, Diagonal([0.0, 0.3]), 1)
    set_hubbard!(sys_orb, 2.0, 1)

    sys_at = ElectronicSystem(Crystal(latvecs, [[0, 0, 0], [0, 0, 1/2]], 1))
    set_hopping!(sys_at, 1.0, Bond(1, 1, [1, 0, 0]))
    set_hopping!(sys_at, 0.6, Bond(2, 2, [1, 0, 0]))
    set_onsite_potential!(sys_at, 0.3, 2)
    set_hubbard!(sys_at, 2.0, 1)
    set_hubbard!(sys_at, 2.0, 2)

    opts = (; electrons_per_cell=1.2, kT=0.05, dq=0.01, init=:uniform)
    qs = [[0.1, 0, 0], [0.37, 0, 0]]
    energies = [0.2, 0.7, 1.5]
    kernel = lorentzian(fwhm=0.1)
    res_orb = intensities(RPA(MeanFieldTheory(sys_orb; opts...); measure=ssf_trace(sys_orb)), qs; energies, kernel)
    res_at = intensities(RPA(MeanFieldTheory(sys_at; opts...); measure=ssf_trace(sys_at)), qs; energies, kernel)
    @test res_orb.data ≈ res_at.data rtol=1e-8

    # Hund's ferromagnet with hybridized orbitals, in a Zeeman field h. By
    # Larmor's theorem, the uniform S⁺ mode sits exactly at ω = h, and S⁻ at -h.
    # This requires the RPA vertex to be consistent with Hartree-Fock.
    h = 0.3
    sys = ElectronicSystem(Crystal(latvecs, [[0, 0, 0]]); orbitals=2, seed=0)
    set_hopping!(sys, [1.0 0.2; 0.2 0.6], Bond(1, 1, [1, 0, 0]))
    ε = Diagonal([0.0, 0.3])
    set_onsite_potential!(sys, (ε - h/2*I, ε + h/2*I), 1)
    set_kanamori!(sys, 1; U=4.0, J=0.7)
    set_mean_field!(sys, ([0.4, 0.3], [0.2, 0.1]), (1, 1, 1, 1))
    mft = MeanFieldTheory(sys; filling=1.0, kT=0.05, dq=0.002, init=:system, tol=1e-12, maxiters=5000)
    rpa = RPA(mft; measure=ssf_trace(sys))
    M = size(rpa.proj, 2)
    smallest_sv(s1, s2, Γ, ω) = begin
        pairs = Sunny.particle_hole_pairs(rpa, rpa.Es, rpa.ψs, s1, s2)
        χ0 = Sunny.bare_susceptibility!(zeros(ComplexF64, M, M), pairs, ω, 0.0)
        minimum(svdvals(I - χ0 * Γ))
    end
    @test smallest_sv(1, 2, rpa.Γ.pm, h) < 1e-9
    @test smallest_sv(2, 1, rpa.Γ.mp, -h) < 1e-9
    @test smallest_sv(1, 2, rpa.Γ.pm, 0.0) > 0.05

    # Without the field, the magnon is a gapless Goldstone mode with quadratic
    # dispersion, and the spectrum is non-negative. (At smaller U and J, e.g.
    # U = 4 and J = 1, the ferromagnet is unstable and RPA intensities are
    # negative.)
    sys = ElectronicSystem(Crystal(latvecs, [[0, 0, 0]]); orbitals=2, seed=0)
    set_hopping!(sys, [1.0 0.2; 0.2 0.6], Bond(1, 1, [1, 0, 0]))
    set_onsite_potential!(sys, ε, 1)
    set_kanamori!(sys, 1; U=8.0, J=2.0)
    set_mean_field!(sys, ([0.4, 0.3], [0.2, 0.1]), (1, 1, 1, 1))
    mft = MeanFieldTheory(sys; filling=1.0, kT=0.05, dq=0.002, init=:system)
    rpa = RPA(mft; measure=ssf_custom((q, s) -> real(s[1, 1] + s[2, 2]), sys))
    energies = range(0.002, 0.15, 300)
    res = intensities(rpa, [[0.05, 0, 0], [0.1, 0, 0]]; energies, kernel=lorentzian(fwhm=0.004))
    @test minimum(res.data) > -1e-8
    ω1, ω2 = energies[argmax(res.data[:, 1])], energies[argmax(res.data[:, 2])]
    @test ω2 / ω1 ≈ 4 rtol=0.1
end

@testitem "Slater-Koster hoppings" begin
    using LinearAlgebra

    # Matrix elements against entries of the Slater-Koster table, for a
    # random bond direction with direction cosines (l, m, n)
    ps = (; Vssσ=-0.7, Vspσ=0.9, Vppσ=1.1, Vppπ=-0.4, Vsdσ=-0.5, Vpdσ=-0.8, Vpdπ=0.3, Vddσ=-1.2, Vddπ=0.6, Vddδ=-0.1)
    r = [0.3, -1.1, 0.7]
    l, m, n = normalize(r)
    E = Sunny.slater_koster_matrix([:s, :p, :d], [:s, :p, :d], r, ps)
    s, x, y, z, z2, xz, yz, xy, x2y2 = 1:9
    @test E[s, s] ≈ ps.Vssσ
    @test E[s, x] ≈ l * ps.Vspσ
    @test E[x, x] ≈ l^2 * ps.Vppσ + (1 - l^2) * ps.Vppπ
    @test E[x, y] ≈ l * m * (ps.Vppσ - ps.Vppπ)
    @test E[s, xy] ≈ √3 * l * m * ps.Vsdσ
    @test E[x, xy] ≈ √3 * l^2 * m * ps.Vpdσ + m * (1 - 2l^2) * ps.Vpdπ
    @test E[x, x2y2] ≈ (√3/2) * l * (l^2 - m^2) * ps.Vpdσ + l * (1 - l^2 + m^2) * ps.Vpdπ
    @test E[z, z2] ≈ n * (n^2 - (l^2 + m^2)/2) * ps.Vpdσ + √3 * n * (l^2 + m^2) * ps.Vpdπ
    @test E[xy, xy] ≈ 3l^2*m^2 * ps.Vddσ + (l^2 + m^2 - 4l^2*m^2) * ps.Vddπ + (n^2 + l^2*m^2) * ps.Vddδ
    @test E[xy, yz] ≈ 3l*m^2*n * ps.Vddσ + l*n*(1 - 4m^2) * ps.Vddπ + l*n*(m^2 - 1) * ps.Vddδ
    @test E[z2, z2] ≈ (n^2 - (l^2 + m^2)/2)^2 * ps.Vddσ + 3n^2*(l^2 + m^2) * ps.Vddπ + (3/4)*(l^2 + m^2)^2 * ps.Vddδ
    @test E[x2y2, x2y2] ≈ (3/4)*(l^2 - m^2)^2 * ps.Vddσ + (l^2 + m^2 - (l^2 - m^2)^2) * ps.Vddπ + (n^2 + (l^2 - m^2)^2/4) * ps.Vddδ

    # Hermiticity: the reversed bond, with shells swapped, carries E†
    E12 = Sunny.slater_koster_matrix([:s, :p], [:d], r, ps)
    E21 = Sunny.slater_koster_matrix([:d], [:s, :p], -r, ps)
    @test E21 ≈ E12'

    # Symmetry propagation in a triangular crystal matches setting each bond
    # explicitly in space group 1
    latvecs = lattice_vectors(1, 1, 10, 90, 90, 120)
    bands(sys, k) = eigvals(Hermitian(first(Sunny.mean_field_hamiltonians(sys, Sunny.Vec3(k)))))
    sk = (; Vddσ=-1.2, Vddπ=0.6, Vddδ=-0.1)
    sys1 = ElectronicSystem(Crystal(latvecs, [[0, 0, 0]]); orbitals=5)
    set_slater_koster!(sys1, Bond(1, 1, [1, 0, 0]); shells=:d, sk...)
    sys2 = ElectronicSystem(Crystal(latvecs, [[0, 0, 0]], 1); orbitals=5)
    for b in ([1, 0, 0], [0, 1, 0], [1, 1, 0])
        set_slater_koster!(sys2, Bond(1, 1, b); shells=:d, sk...)
    end
    for k in ([0.1, 0.27, 0], [1/3, 1/3, 0], [0.5, 0.1, 0.3])
        @test bands(sys1, k) ≈ bands(sys2, k)
    end
    @test_throws "Unknown Slater-Koster parameter" set_slater_koster!(sys1, Bond(1, 1, [1, 0, 0]); shells=:d, Vddx=1)
    @test_throws "give 3 orbitals" set_slater_koster!(sys1, Bond(1, 1, [1, 0, 0]); shells=:p, Vppσ=1)

    # A flat list of shells applies to every atom; the error suggests the
    # per-atom form
    cuo2 = Crystal(lattice_vectors(1, 1, 10, 90, 90, 90), [[0, 0, 0], [1/2, 0, 0], [0, 1/2, 0]])
    sys3 = ElectronicSystem(cuo2; orbitals=[5, 3, 3])
    @test_throws "use [[:d], [:p], [:p]]" set_slater_koster!(sys3, Bond(1, 2, [0, 0, 0]); shells=[:d, :p, :p], Vpdσ=1)
    set_slater_koster!(sys3, Bond(1, 2, [0, 0, 0]); shells=[[:d], [:p], [:p]], Vpdσ=1)
    @test length(Sunny.interactions_homog(sys3)[1].pair) == 4
end

@testitem "Crystal field" begin
    using LinearAlgebra
    onsite(sys, j) = real(Sunny.interactions_homog(sys)[j].onsite[1])

    # Square lattice with p orbitals at the edge centers (1/2, 0, 0) and
    # (0, 1/2, 0), related by a C4 rotation that swaps px and py
    latvecs = lattice_vectors(1, 1, 2, 90, 90, 90)
    cryst = Crystal(latvecs, [[1/2, 0, 0]], 123)
    @test cryst.positions ≈ [[1/2, 0, 0], [0, 1/2, 0]]
    sys = ElectronicSystem(cryst; orbitals=3)
    set_crystal_field!(sys, 1, Diagonal([1.0, 2.0, 3.0]); shells=:p)
    @test onsite(sys, 1) ≈ Diagonal([1, 2, 3])
    @test onsite(sys, 2) ≈ Diagonal([2, 1, 3])

    # A px-py mixing term breaks the y → -y mirror of the site
    @test_throws "breaks its site symmetry" set_crystal_field!(sys, 1, [1.0 0.5 0; 0.5 2 0; 0 0 3]; shells=:p)

    # Local frame rotated by 90° about z: local x is global y
    F = [0 -1 0; 1 0 0; 0 0 1]
    set_crystal_field!(sys, 1, Diagonal([1.0, 2.0, 3.0]); shells=:p, frame=F)
    @test onsite(sys, 1) ≈ Diagonal([2, 1, 3])

    # Symmetric crystal with one call each agrees with space group 1, where
    # every bond and atom is set explicitly
    sk = (; Vppσ=0.8, Vppπ=-0.3)
    set_crystal_field!(sys, 1, Diagonal([1.0, 2.0, 3.0]); shells=:p)
    set_slater_koster!(sys, Bond(1, 2, [0, 0, 0]); shells=:p, sk...)
    sys1 = ElectronicSystem(Crystal(latvecs, [[1/2, 0, 0], [0, 1/2, 0]], 1); orbitals=3)
    set_onsite_potential!(sys1, Diagonal([1.0, 2.0, 3.0]), 1)
    set_onsite_potential!(sys1, Diagonal([2.0, 1.0, 3.0]), 2)
    for n in ([0, 0, 0], [1, 0, 0], [0, -1, 0], [1, -1, 0])
        set_slater_koster!(sys1, Bond(1, 2, n); shells=:p, sk...)
    end
    bands(sys, k) = eigvals(Hermitian(first(Sunny.mean_field_hamiltonians(sys, Sunny.Vec3(k)))))
    for k in ([0.1, 0.27, 0], [1/2, 0, 0], [0.3, 0.45, 0.2])
        @test bands(sys, k) ≈ bands(sys1, k)
    end

    # d orbitals on a triangular site (D6h): z², (xz, yz), (xy, x²-y²)
    cryst = Crystal(lattice_vectors(1, 1, 10, 90, 90, 120), [[0, 0, 0]])
    sys = ElectronicSystem(cryst; orbitals=5)
    set_crystal_field!(sys, 1, Diagonal([0.3, 0.1, 0.1, -0.2, -0.2]); shells=:d)
    @test onsite(sys, 1) ≈ Diagonal([0.3, 0.1, 0.1, -0.2, -0.2])
    @test_throws "breaks its site symmetry" set_crystal_field!(sys, 1, Diagonal([0.3, 0.1, 0.2, -0.2, -0.2]); shells=:d)
end

@testitem "Electronic vacancies" begin
    using LinearAlgebra

    # Two-orbital square lattice in a 2×2 supercell. One site is removed with
    # `set_vacancy_at!`, or by hand: hoppings cut and its levels pushed far up.
    cryst = Crystal(lattice_vectors(1, 1, 10, 90, 90, 90), [[0, 0, 0]])
    T = [1.0 0.2; 0.2 0.7]
    vac = (1, 1, 1, 1)
    function build(; mode)
        sys = ElectronicSystem(cryst; orbitals=2, dims=(2, 2, 1), seed=0)
        set_hopping!(sys, T, Bond(1, 1, [1, 0, 0]))
        set_onsite_potential!(sys, Diagonal([0.0, 0.3]), 1)
        set_kanamori!(sys, 1; U=3.0, J=0.6)
        sys = to_inhomogeneous(sys)
        if mode == :vacancy
            set_vacancy_at!(sys, vac)
        elseif mode == :manual
            for nb in ((2, 1, 1, 1), (1, 2, 1, 1))
                set_hopping_at!(sys, zeros(2, 2), vac, nb; offset=[1, 0, 0] .* (nb[1] - 1) .+ [0, 1, 0] .* (nb[2] - 1))
                set_hopping_at!(sys, zeros(2, 2), vac, nb; offset=-([1, 0, 0] .* (nb[1] - 1) .+ [0, 1, 0] .* (nb[2] - 1)))
            end
            set_onsite_potential_at!(sys, 100.0, vac)
            set_kanamori_at!(sys, vac; U=0.0, J=0.0)
        end
        for site in Sunny.eachsite(sys)
            Tuple(site) == vac && mode != :manual && continue
            set_mean_field!(sys, Tuple(site) == vac ? (0, 0) : ([0.5, 0.3], [0.2, 0.1]), site)
        end
        return sys
    end

    sys = build(; mode=:vacancy)
    @test Sunny.norb_at(sys, vac) == 0
    @test all(isempty(Sunny.interactions_inhomog(sys)[site].pair) == (Tuple(site) == vac) for site in Sunny.eachsite(sys))
    @test all(Sunny.bonded_site(site, pc.bond, sys.dims) != CartesianIndex(vac) for site in Sunny.eachsite(sys) for pc in Sunny.interactions_inhomog(sys)[site].pair)
    @test_throws "is vacant" set_hubbard_at!(sys, 1.0, vac)
    @test_throws "is vacant" set_onsite_potential_at!(sys, 1.0, vac)
    @test_throws "is vacant" set_hopping_at!(sys, 1.0, vac, (2, 1, 1, 1))
    @test_throws "must be zero" set_mean_field!(sys, (0.1, 0), vac)

    # Filling counts only occupied sites: 3 sites × 1.4 electrons
    kw = (; kT=0.05, dq=1/8, init=:system, mixing=0.4, maxiters=3000)
    mft = MeanFieldTheory(sys; filling=1.4, kw...)
    @test mft.converged
    @test mft.nelec ≈ 3 * 1.4
    @test mft.mean_fields[vac...] == Sunny.Vec2(0, 0)

    # Same state and spectrum as the hand-made vacancy
    mft2 = MeanFieldTheory(build(; mode=:manual); electrons_per_cell=3 * 1.4 / 4, kw...)
    @test mft2.converged
    @test mft.μ ≈ mft2.μ atol=1e-6
    @test isapprox(mft.mean_fields, mft2.mean_fields; atol=1e-6)

    qs = [[1/8, 0, 0], [3/8, 1/4, 0]]
    energies = range(0.05, 4, 20)
    kernel = lorentzian(; fwhm=0.1)
    res1 = intensities(RPA(mft; measure=ssf_trace(sys)), qs; energies, kernel)
    res2 = intensities(RPA(mft2; measure=ssf_trace(build(; mode=:manual))), qs; energies, kernel)
    @test isapprox(res1.data, res2.data; rtol=1e-5, atol=1e-8)
end

@testitem "Density of states" begin
    using LinearAlgebra

    # Two-orbital ferromagnetic chain in a supercell of two cells
    cryst = Crystal(lattice_vectors(1, 2, 10, 90, 90, 90), [[0, 0, 0]])
    sys = ElectronicSystem(cryst; orbitals=2, dims=(2, 1, 1), seed=0)
    set_hopping!(sys, [1.0 0.2; 0.2 0.6], Bond(1, 1, [1, 0, 0]))
    set_onsite_potential!(sys, Diagonal([0.0, 0.3]), 1)
    set_kanamori!(sys, 1; U=8.0, J=2.0)
    for site in Sunny.eachsite(sys)
        set_mean_field!(sys, ([0.4, 0.3], [0.2, 0.1]), site)
    end
    kT = 0.05
    mft = MeanFieldTheory(sys; filling=1.0, kT, dq=1/100, init=:system)
    @test mft.converged

    energies = range(-12, 12, 4801)
    dE = step(energies)
    kernel = gaussian(fwhm=0.1)
    dos = density_of_states(mft, energies; kernel)
    @test dos.μ == mft.μ

    # Each spin integrates to the orbitals per chemical cell; the occupied part
    # reproduces the mean-field occupations
    @test sum(dos.up) * dE ≈ 2 atol=1e-6
    @test sum(dos.down) * dE ≈ 2 atol=1e-6
    f = @. 1 / (exp((energies - mft.μ) / kT) + 1)
    nup, ndn = mft.mean_fields[1]
    @test sum(dos.up .* f) * dE ≈ nup atol=2e-3
    @test sum(dos.down .* f) * dE ≈ ndn atol=2e-3

    # Projections: one site of two carries the per-cell DOS by translation
    # symmetry, and orbitals sum to their site
    site = density_of_states(mft, energies; kernel, sites=[(1, 1, 1, 1)])
    @test site.up ≈ dos.up
    o1 = density_of_states(mft, energies; kernel, sites=[(1, 1, 1, 1)], orbitals=[1])
    o2 = density_of_states(mft, energies; kernel, sites=[(1, 1, 1, 1)], orbitals=[2])
    @test o1.up + o2.up ≈ site.up
    @test sum(o1.up .* f) * dE ≈ real(mft.densities[1][1][1, 1]) atol=2e-3
    @test_throws "Orbital indices" density_of_states(mft, energies; kernel, orbitals=[3])

    # A finer grid keeps the sum rule
    fine = density_of_states(mft, energies; kernel, dq=1/200)
    @test sum(fine.up) * dE ≈ 2 atol=1e-6
end

@testitem "Noncollinear mean field and RPA" begin
    using LinearAlgebra

    # A collinear state solved with spinor Hamiltonians must reproduce the
    # collinear solver, and rotating its seed must rotate the spectrum.
    chain = Crystal(lattice_vectors(1, 2, 10, 90, 90, 90), [[0, 0, 0]])
    function hund(S)
        sys = ElectronicSystem(chain; orbitals=2, seed=0)
        set_hopping!(sys, [1.0 0.2; 0.2 0.6], Bond(1, 1, [1, 0, 0]))
        set_onsite_potential!(sys, Diagonal([0.0, 0.3]), 1)
        set_kanamori!(sys, 1; U=8.0, J=2.0)
        set_mean_field!(sys, (1, 1, 1, 1); n=1.0, S)
        return sys
    end
    kw = (; filling=1.0, kT=0.05, dq=1/100, init=:system, tol=1e-10, maxiters=5000)
    sysz, sysx = hund([0, 0, 0.3]), hund([0.3, 0, 0])
    @test_throws "mix spins" MeanFieldTheory(sysx; kw...)
    mc = MeanFieldTheory(sysz; kw...)
    mz = MeanFieldTheory(sysz; noncollinear=true, kw...)
    mx = MeanFieldTheory(sysx; noncollinear=true, kw...)
    @test mc.converged && mz.converged && mx.converged
    @test mc.spins[1] ≈ [0, 0, 0.5] atol=1e-8
    @test mz.spin_densities[1] ≈ mc.spin_densities[1] atol=1e-9
    @test mx.spins[1] ≈ [0.5, 0, 0] atol=1e-8
    @test free_energy(mz) ≈ free_energy(mc) atol=1e-9
    @test free_energy(mx) ≈ free_energy(mc) atol=1e-9
    @test length(dispersion(mz, [[0.1, 0, 0]]).bands) == 4

    qs = [[3/100, 0, 0], [30/100, 0, 0]]
    E = range(0.02, 6, 30)
    kernel = lorentzian(fwhm=0.1)
    spectrum(m, sys, f) = intensities(RPA(m; measure=ssf_custom(f, sys)), qs; energies=E, kernel).data
    for f in ((q, s) -> real(s[1, 1]), (q, s) -> real(s[3, 3]), (q, s) -> imag(s[1, 2]))
        @test isapprox(spectrum(mz, sysz, f), spectrum(mc, sysz, f); rtol=1e-8, atol=1e-8)
    end
    @test isapprox(spectrum(mx, sysx, (q, s) -> real(s[1, 1])), spectrum(mc, sysz, (q, s) -> real(s[3, 3])); rtol=1e-6)
    @test isapprox(spectrum(mx, sysx, (q, s) -> real(s[2, 2] + s[3, 3])), spectrum(mc, sysz, (q, s) -> real(s[1, 1] + s[2, 2])); rtol=1e-6)

    # Free energy: dF/dN = μ and dF/dU = ⟨n↑⟩⟨n↓⟩ - |⟨c†↑ c↓⟩|² (Hubbard, J = 0)
    function hub(U)
        sys = ElectronicSystem(chain; seed=0)
        set_hopping!(sys, 1.0, Bond(1, 1, [1, 0, 0]))
        set_hubbard!(sys, U, 1)
        set_mean_field!(sys, (1, 1, 1, 1); n=0.6, S=[0.1, 0.05, 0.02])
        return sys
    end
    # At kT = 0.3 the state is partially polarized and tilted, so every term of
    # the interaction energy contributes
    m(U, f) = MeanFieldTheory(hub(U); filling=f, kT=0.3, dq=1/200, init=:system, noncollinear=true, tol=1e-12, maxiters=20000)
    m0 = m(5.0, 0.6)
    @test 0.15 < norm(m0.spins[1]) < 0.25
    @test abs(m0.spin_densities[1][1, 2]) > 0.15
    ρ = m0.spin_densities[1]
    h = 1e-4
    @test (free_energy(m(5.0 + h, 0.6)) - free_energy(m(5.0 - h, 0.6))) / 2h ≈ real(ρ[1, 1] * ρ[2, 2] - ρ[1, 2] * ρ[2, 1]) atol=1e-6
    @test (free_energy(m(5.0, 0.6 + h)) - free_energy(m(5.0, 0.6 - h))) / 2h ≈ m0.μ atol=1e-6

    # Half-filled triangular Hubbard model: the 120° state has the lowest free
    # energy, and at large U its RPA magnons approach spin-wave theory for the
    # Heisenberg model with J = 4t²/U (corrections of relative order t²/U²).
    tri = Crystal(lattice_vectors(1, 1, 10, 90, 90, 120), [[0, 0, 0]])
    θ(x, y) = 2π * (x + y) / 3
    function triangular(U, order)
        sys = ElectronicSystem(tri; dims=(3, 3, 1), seed=0)
        set_hopping!(sys, 1.0, Bond(1, 1, [1, 0, 0]))
        set_hubbard!(sys, U, 1)
        for x in 1:3, y in 1:3
            S = order == :spiral ? 0.3 * [cos(θ(x, y)), sin(θ(x, y)), 0] : [0, 0, 0.3 * (order == :ferro ? 1 : (-1)^x)]
            set_mean_field!(sys, (x, y, 1, 1); n=1.0, S)
        end
        return sys
    end
    kw = (; filling=1.0, kT=0.02, dq=1/8, init=:system, mixing=0.3, maxiters=4000)
    F(order) = free_energy(MeanFieldTheory(triangular(10.0, order); noncollinear=(order == :spiral), kw...))
    @test F(:spiral) < F(:stripe) - 0.1
    @test F(:spiral) < F(:ferro) - 0.1

    U = 32.0
    sys = triangular(U, :spiral)
    mft = MeanFieldTheory(sys; noncollinear=true, kw...)
    @test mft.converged
    S = vec(mft.spins)
    @test norm(sum(S)) < 1e-8
    @test all(s -> norm(s) ≈ norm(S[1]), S)
    @test dot(S[1], S[2]) / (norm(S[1]) * norm(S[2])) ≈ -1/2 atol=1e-8

    qs = [[8/24, 0, 0], [12/24, 0, 0]]
    E = range(0.001, 0.6, 1200) .* (16 / U)
    kernel = lorentzian(fwhm=0.01 * 16 / U)
    res = intensities(RPA(mft; measure=ssf_trace(sys)), qs; energies=E, kernel)
    @test minimum(res.data) > -1e-6 * maximum(res.data)

    spins = System(tri, [1 => Moment(s=1/2, g=2)], :dipole; dims=(3, 3, 1))
    set_exchange!(spins, 4 / U, Bond(1, 1, [1, 0, 0]))
    for x in 1:3, y in 1:3
        set_dipole!(spins, [cos(θ(x, y)), sin(θ(x, y)), 0], (x, y, 1, 1))
    end
    lswt = intensities(SpinWaveTheory(spins; measure=ssf_trace(spins)), qs; energies=E, kernel)
    peaks(c) = [E[i] for i in 2:length(c)-1 if c[i] > c[i-1] && c[i] >= c[i+1] && c[i] > 0.05maximum(c)]
    for iq in 1:2
        a, b = peaks(res.data[:, iq]), peaks(lswt.data[:, iq])
        @test length(a) == length(b)
        @test all(r -> 0.94 < r < 1.0, a ./ b)
    end
end
