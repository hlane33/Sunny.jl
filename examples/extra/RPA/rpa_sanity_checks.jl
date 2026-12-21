# # Sanity checks for the electronic mean-field and RPA code
#
# A script, not a test suite: each section compares the code against something
# computed independently (analytic bands and densities of states, a hand-coded
# RPA pole equation, sum rules) or against an exact symmetry (spin rotation,
# translation, choice of supercell, origin, or chemical cell). It prints PASS
# or FAIL with the measured discrepancy, and a summary at the end. A section
# that throws is reported as a failure and the script continues.
#
# Runtime is a few minutes with `julia -t 8`.

using Sunny, LinearAlgebra, Logging, Printf

# ### Helpers

results = Tuple{String, Bool, String}[]

function check(name, ok; detail="")
    push!(results, (name, ok, detail))
    @printf("  %s  %s%s\n", ok ? "PASS" : "FAIL", name, isempty(detail) ? "" : "  [$detail]")
end

function section(f, title)
    println("\n## ", title)
    t0 = time()
    try
        f()
    catch e
        check("$title: no exception", false; detail=first(sprint(showerror, e), 300))
    end
    @printf("  (%.1f s)\n", time() - t0)
end

relerr(a, b) = maximum(abs, a - b) / max(maximum(abs, b), 1e-300)
fmt(x) = @sprintf("%.2e", x)

# Run `f` and return its result with any warnings it logged
function with_warnings(f)
    io = IOBuffer()
    ret = with_logger(f, SimpleLogger(io, Logging.Warn))
    return ret, String(take!(io))
end

fermi(E, μ, kT) = 1 / (exp((E - μ) / kT) + 1)

# Structure-factor components, from the 3×3 matrix of correlations
Sxx(sys) = ssf_custom((q, s) -> real(s[1, 1]), sys)
Syy(sys) = ssf_custom((q, s) -> real(s[2, 2]), sys)
Szz(sys) = ssf_custom((q, s) -> real(s[3, 3]), sys)
Sperp(sys) = ssf_custom((q, s) -> real(s[1, 1] + s[2, 2]), sys)

# One-band chain along 𝐚₁. The orthorhombic cell keeps symmetry from copying
# the [1,0,0] hopping onto other directions.
chain_cryst = Crystal(lattice_vectors(1, 2, 10, 90, 90, 90), [[0, 0, 0]])

function chain(; U=0.0, t=1.0, dims=(1, 1, 1), polarize=nothing)
    sys = ElectronicSystem(chain_cryst; dims, seed=0)
    set_hopping!(sys, t, Bond(1, 1, [1, 0, 0]))
    set_hubbard!(sys, U, 1)
    if !isnothing(polarize)
        for site in Sunny.eachsite(sys)
            set_mean_field!(sys, polarize, site)
        end
    end
    return sys
end

# Square lattice with t and t′, the stable ferromagnet of the Stoner example
square_cryst = Crystal(lattice_vectors(1, 1, 10, 90, 90, 90), [[0, 0, 0]])

function square(; U=3.0, dims=(1, 1, 1))
    sys = ElectronicSystem(square_cryst; dims, seed=0)
    set_hopping!(sys, 1.0, Bond(1, 1, [1, 0, 0]))
    set_hopping!(sys, -0.45, Bond(1, 1, [1, 1, 0]))
    set_hubbard!(sys, U, 1)
    return sys
end

function polarize!(sys, n)
    for site in Sunny.eachsite(sys)
        Sunny.norb_at(sys, site) > 0 && set_mean_field!(sys, n, site)
    end
    return sys
end

# ### 1. Bands, chemical potential, and density of states (U = 0)
#
# Chain bands are ``ε(q) = -2t \cos 2πq``. At filling 0.5 per site, each spin
# fills the quarter of the zone with ``|q| < 1/8``, so ``μ = -2t \cos(π/4)``.
# The DOS per spin and site is ``1/(π \sqrt{4t^2 - E^2})``.

section("Non-interacting chain") do
    mft = MeanFieldTheory(chain(); filling=0.5, kT=0.005, dq=1/800, init=:uniform)
    qs = [[q, 0, 0] for q in range(-0.5, 0.5, 41)]
    bands = dispersion(mft, qs)
    exact = [-2cos(2π * q[1]) for q in qs]
    check("bands = -2t cos 2πq", relerr(bands.up[1, :], exact) < 1e-12 && bands.up == bands.down;
          detail=fmt(relerr(bands.up[1, :], exact)))
    check("μ = -√2 t at filling 1/2", abs(mft.μ + √2) < 5e-3; detail="μ = $(mft.μ)")
    check("occupations (1/4, 1/4)", all(≈(0.25; atol=1e-6), mft.mean_fields[1]); detail="$(mft.mean_fields[1])")

    Es = [0.0, -1.0, 1.5]
    dos = density_of_states(mft, Es; kernel=gaussian(fwhm=0.01), dq=1/20000)
    exact = [1 / (π * sqrt(4 - E^2)) for E in Es]
    check("DOS = 1/(π√(4t² - E²))", relerr(dos.up, exact) < 2e-3; detail=fmt(relerr(dos.up, exact)))
end

# ### 2. Complex hoppings
#
# A complex hopping on a bond reversed by inversion is not consistent with
# symmetry and must be refused. In P1 it is allowed, and the documented
# convention ``H(k) = -T e^{ik} - T^† e^{-ik}`` gives ``ε(q) = -2 \cos(2πq + φ)``.

section("Complex hopping") do
    sys = ElectronicSystem(chain_cryst)
    refused = try
        set_hopping!(sys, cis(0.4), Bond(1, 1, [1, 0, 0])); false
    catch
        true
    end
    check("complex hopping refused on inversion-symmetric bond", refused)

    φ = 0.4
    cryst = Crystal(lattice_vectors(1, 2, 10, 90, 90, 90), [[0, 0, 0]], 1)
    sys = ElectronicSystem(cryst)
    set_hopping!(sys, cis(φ), Bond(1, 1, [1, 0, 0]))
    mft = MeanFieldTheory(sys; filling=0.5, kT=0.01, dq=1/200, init=:uniform)
    qs = [[q, 0, 0] for q in range(-0.5, 0.5, 41)]
    bands = dispersion(mft, qs).up[1, :]
    exact = [-2cos(2π * q[1] + φ) for q in qs]
    check("ε(q) = -2 cos(2πq + φ) in P1", relerr(bands, exact) < 1e-12; detail=fmt(relerr(bands, exact)))
end

# ### 3. Mean-field invariances
#
# A supercell must reproduce the chemical-cell solution when the k-grids sample
# the same points. Reversing the seed polarization must give the spin-flipped
# state. The electron count must be conserved.

section("Mean-field invariances") do
    for (label, U, pol, init) in (("paramagnet U=2", 2.0, nothing, :uniform), ("ferromagnet U=12", 12.0, (0.3, 0.2), :system))
        m1 = MeanFieldTheory(chain(; U, polarize=pol); filling=0.5, kT=0.02, dq=1/200, init)
        m4 = MeanFieldTheory(chain(; U, polarize=pol, dims=(4, 1, 1)); filling=0.5, kT=0.02, dq=1/50, init)
        err = maximum(norm(m - m1.mean_fields[1]) for m in m4.mean_fields)
        check("$label: 4-cell supercell = chemical cell", err < 1e-8 && abs(m1.μ - m4.μ) < 1e-8;
              detail="Δn = $(fmt(err)), Δμ = $(fmt(abs(m1.μ - m4.μ)))")
        n = sum(sum, m4.mean_fields)
        check("$label: electron count conserved", abs(n - 0.5 * 4) < 1e-8; detail="N = $n")
    end
    up = MeanFieldTheory(chain(; U=12, polarize=(0.3, 0.2)); filling=0.5, kT=0.02, dq=1/200, init=:system)
    dn = MeanFieldTheory(chain(; U=12, polarize=(0.2, 0.3)); filling=0.5, kT=0.02, dq=1/200, init=:system)
    check("reversed seed gives spin-flipped state", up.mean_fields[1] ≈ reverse(dn.mean_fields[1]) && up.μ ≈ dn.μ;
          detail="$(up.mean_fields[1]) vs $(dn.mean_fields[1])")
end

# ### 4. RPA normalization at U = 0
#
# For free electrons, ``\int dω\, \mathcal{S}^{zz}(q, ω) = \frac{1}{4} \sum_σ
# \frac{1}{N} \sum_k f_k (1 - f_{k+q})``, computed here directly from the bands.
# The thermal factor must give detailed balance, ``S(-ω) = e^{-ω/kT} S(ω)``.
# For a Bravais lattice, ``S(q + G) = S(q)``. Without interactions, spin
# rotation makes ``S^{xx} = S^{yy} = S^{zz}``.

section("RPA at U = 0") do
    kT = 0.02
    sys = chain()
    mft = MeanFieldTheory(sys; filling=0.5, kT, dq=1/400, init=:uniform)
    energies = range(-3, 8, 5501)
    dE = step(energies)
    kernel = lorentzian(fwhm=0.02)
    qs = [[0.1, 0, 0], [0.25, 0, 0]]
    res = intensities(RPA(mft; measure=Szz(sys)), qs; energies, kernel)
    ks = range(0, 1, 401)[1:end-1]
    ε(k) = -2cos(2π * k)
    for (iq, q) in enumerate(qs)
        exact = (1/4) * 2 * sum(fermi(ε(k), mft.μ, kT) * (1 - fermi(ε(k + q[1]), mft.μ, kT)) for k in ks) / length(ks)
        total = sum(res.data[:, iq]) * dE
        check("∫ S^zz dω = free-electron sum rule, q = $(q[1])", abs(total / exact - 1) < 1e-2;
              detail="ratio $(total / exact)")
    end

    ω = 0.05
    r = intensities(RPA(mft; measure=Szz(sys)), [[0.1, 0, 0]]; energies=[-ω, ω], kernel).data
    check("detailed balance S(-ω)/S(ω) = exp(-ω/kT)", abs(r[1] / r[2] / exp(-ω / kT) - 1) < 1e-6;
          detail="$(r[1] / r[2]) vs $(exp(-ω / kT))")

    E = range(0.1, 3, 30)
    rpa = RPA(mft; measure=Szz(sys))
    a = intensities(rpa, [[0.25, 0, 0]]; energies=E, kernel).data
    b = intensities(rpa, [[1.25, 0, 0]]; energies=E, kernel).data
    check("S(q + G) = S(q)", relerr(b, a) < 1e-10; detail=fmt(relerr(b, a)))

    x = intensities(RPA(mft; measure=Sxx(sys)), [[0.25, 0, 0]]; energies=E, kernel).data
    check("S^xx = S^zz without interactions", relerr(x, a) < 1e-8; detail=fmt(relerr(x, a)))

    z = intensities(rpa, [[0.25, 0, 0]]; energies=[0.0, 1e-9, -1e-9], kernel).data
    check("finite intensity at ω = 0", all(isfinite, z) && z[1] > 0; detail="$z")
end

# ### 5. Spin-rotation invariance of the interacting paramagnet
#
# In a paramagnet the longitudinal and transverse RPA channels have different
# vertices, but must give ``S^{xx} = S^{yy} = S^{zz}``. This checks the
# relative signs and normalization of the vertices, for one orbital and for
# the multi-orbital Kanamori interaction (including ``U' ≠ U - 2J``, which
# breaks orbital but not spin rotation).

section("Paramagnet spin-rotation invariance") do
    E = range(0.05, 3, 30)
    kernel = lorentzian(fwhm=0.05)
    qs = [[0.05, 0, 0], [0.2, 0, 0], [0.45, 0, 0]]

    sys = chain(; U=2.0)
    mft = MeanFieldTheory(sys; filling=0.5, kT=0.02, dq=1/400, init=:uniform)
    x = intensities(RPA(mft; measure=Sxx(sys)), qs; energies=E, kernel).data
    y = intensities(RPA(mft; measure=Syy(sys)), qs; energies=E, kernel).data
    z = intensities(RPA(mft; measure=Szz(sys)), qs; energies=E, kernel).data
    check("one orbital, U = 2: S^xx = S^yy = S^zz", relerr(x, z) < 1e-8 && relerr(y, z) < 1e-8;
          detail="$(fmt(relerr(x, z))), $(fmt(relerr(y, z)))")
    free = intensities(RPA(MeanFieldTheory(chain(); filling=0.5, kT=0.02, dq=1/400, init=:uniform); measure=Szz(chain())),
                       qs[1:1]; energies=E[1:3], kernel).data
    check("U enhances low-energy spin fluctuations", all(z[1:3, 1] .> free[:, 1]); detail="$(z[1:3, 1]) vs $(free[:, 1])")

    for (label, Up) in (("U′ = U - 2J", nothing), ("U′ = U - J", 1.6))
        sys = ElectronicSystem(chain_cryst; orbitals=2, seed=0)
        set_hopping!(sys, [1.0 0.2; 0.2 0.6], Bond(1, 1, [1, 0, 0]))
        set_onsite_potential!(sys, Diagonal([0.0, 0.3]), 1)
        isnothing(Up) ? set_kanamori!(sys, 1; U=2.0, J=0.4) : set_kanamori!(sys, 1; U=2.0, J=0.4, Up)
        mft = MeanFieldTheory(sys; filling=1.0, kT=0.02, dq=1/400, init=:uniform)
        m = abs(mft.mean_fields[1][1] - mft.mean_fields[1][2])
        x = intensities(RPA(mft; measure=Sxx(sys)), qs; energies=E, kernel).data
        z = intensities(RPA(mft; measure=Szz(sys)), qs; energies=E, kernel).data
        check("two orbitals, Kanamori $label: paramagnet, S^xx = S^zz", m < 1e-8 && relerr(x, z) < 1e-8;
              detail="m = $(fmt(m)), $(fmt(relerr(x, z)))")
    end
end

# ### 6. Magnon pole against an independent RPA calculation
#
# For the one-band ferromagnet with Hartree bands ``ε_σ(k) = -2t\cos 2πk + U
# n_{\bar σ}``, the transverse RPA pole satisfies
# ``1 = \frac{U}{N} \sum_k \frac{f(ε_↑(k)) - f(ε_↓(k+q))}{ε_↓(k+q) - ε_↑(k) - ω}``.
# We solve this by bisection on the same k-grid and compare with the peak of
# ``S^{xx} + S^{yy}``.

section("Magnon pole") do
    U, kT = 12.0, 0.02
    sys = chain(; U, polarize=(0.3, 0.2))
    mft = MeanFieldTheory(sys; filling=0.5, kT, dq=1/200, init=:system)
    nup, ndn = mft.mean_fields[1]
    ks = range(0, 1, 201)[1:end-1]
    εu(k) = -2cos(2π * k) + U * ndn
    εd(k) = -2cos(2π * k) + U * nup
    rpa = RPA(mft; measure=Sperp(sys))
    for q in (10/200, 40/200, 100/200)
        g(ω) = 1 - U * sum((fermi(εu(k), mft.μ, kT) - fermi(εd(k + q), mft.μ, kT)) / (εd(k + q) - εu(k) - ω) for k in ks) / length(ks)
        ## The Stoner continuum starts at the lowest spin flip out of an
        ## occupied majority state
        occupied = [k for k in ks if fermi(εu(k), mft.μ, kT) > 1e-10]
        lo, hi = 1e-6, minimum(εd(k + q) - εu(k) for k in occupied) - 1e-6
        if g(lo) * g(hi) > 0
            check("magnon pole bracketed, q = $q", false; detail="g($lo) = $(g(lo)), g($hi) = $(g(hi))")
            continue
        end
        for _ in 1:100
            mid = (lo + hi) / 2
            g(lo) * g(mid) <= 0 ? (hi = mid) : (lo = mid)
        end
        ω0 = (lo + hi) / 2
        E = range(max(ω0 - 0.05, 1e-3), ω0 + 0.05, 2001)
        data = intensities(rpa, [[q, 0, 0]]; energies=E, kernel=lorentzian(fwhm=0.002)).data[:, 1]
        ωpeak = E[argmax(data)]
        check("magnon peak = independent RPA pole, q = $q", abs(ωpeak - ω0) < 2e-4;
              detail="Sunny $(round(ωpeak; digits=5)), independent $(round(ω0; digits=5))")
    end
end

# ### 7. Choice of cell
#
# The same physical chain described with (a) a 4-cell supercell, (b) a doubled
# chemical cell with two atoms at an arbitrary origin, built in P1, must give
# identical spectra. Intensities are per chemical cell, so the doubled cell
# gives twice the intensity, at ``q_\text{doubled} = 2 q``.

section("Choice of cell") do
    U, kT = 12.0, 0.02
    E = range(0.01, 2, 60)
    kernel = lorentzian(fwhm=0.05)
    qs = [[j / 200, 0, 0] for j in (4, 30, 70)]

    sys1 = chain(; U, polarize=(0.3, 0.2))
    mft1 = MeanFieldTheory(sys1; filling=0.5, kT, dq=1/200, init=:system)
    ref = intensities(RPA(mft1; measure=Sperp(sys1)), qs; energies=E, kernel).data

    sys4 = chain(; U, polarize=(0.3, 0.2), dims=(4, 1, 1))
    mft4 = MeanFieldTheory(sys4; filling=0.5, kT, dq=1/50, init=:system)
    sup = intensities(RPA(mft4; measure=Sperp(sys4)), qs; energies=E, kernel).data
    check("4-cell supercell spectrum = chemical cell", relerr(sup, ref) < 1e-6; detail=fmt(relerr(sup, ref)))

    cryst2 = Crystal(lattice_vectors(2, 2, 10, 90, 90, 90), [[0.13, 0, 0], [0.63, 0, 0]], 1)
    sys2 = ElectronicSystem(cryst2; seed=0)
    set_hopping!(sys2, 1.0, Bond(1, 2, [0, 0, 0]))
    set_hopping!(sys2, 1.0, Bond(2, 1, [1, 0, 0]))
    set_hubbard!(sys2, U, 1)
    set_hubbard!(sys2, U, 2)
    polarize!(sys2, (0.3, 0.2))
    mft2 = MeanFieldTheory(sys2; filling=0.5, kT, dq=1/100, init=:system)
    dbl = intensities(RPA(mft2; measure=Sperp(sys2)), [2q for q in qs]; energies=E, kernel).data
    check("two-atom cell, shifted origin: S = 2 × chemical cell", relerr(dbl / 2, ref) < 1e-6;
          detail=fmt(relerr(dbl / 2, ref)))

    ## Non-diagonal reshaping of the square lattice; the k-grids differ, so
    ## agreement is only approximate
    sq = polarize!(square(), (0.3, 0.15))
    m0 = MeanFieldTheory(sq; filling=0.45, kT=0.05, dq=1/48, init=:system)
    rs = polarize!(reshape_supercell(square(), [1 1 0; -1 1 0; 0 0 1]), (0.3, 0.15))
    mr = MeanFieldTheory(rs; filling=0.45, kT=0.05, dq=1/48, init=:system)
    dn = maximum(norm(m - m0.mean_fields[1]) for m in mr.mean_fields)
    check("√2×√2 reshaped square lattice: same mean field", dn < 5e-3 && abs(m0.μ - mr.μ) < 5e-3;
          detail="Δn = $(fmt(dn)), Δμ = $(fmt(abs(m0.μ - mr.μ)))")
    qsq = [[1/8, 1/8, 0], [1/4, 0, 0]]
    Esq = range(0.02, 1.5, 75)
    a, wa = with_warnings(() -> intensities(RPA(m0; measure=Sperp(sq)), qsq; energies=Esq, kernel=lorentzian(fwhm=0.06)).data)
    b, wb = with_warnings(() -> intensities(RPA(mr; measure=Sperp(rs)), qsq; energies=Esq, kernel=lorentzian(fwhm=0.06)).data)
    pa = [Esq[argmax(a[:, i])] for i in 1:2]
    pb = [Esq[argmax(b[:, i])] for i in 1:2]
    check("reshaped square lattice: same magnon peaks", maximum(abs, pa - pb) <= 2step(Esq) && isempty(wa * wb);
          detail="$pa vs $pb$(isempty(wa * wb) ? "" : "; warnings: " * first(wa * wb, 200))")
end

# ### 8. Vacancies
#
# Translating the vacancy by a lattice vector must leave the spectrum
# unchanged. `filling` counts occupied sites only.

section("Vacancies") do
    function build(v)
        sys = to_inhomogeneous(square(; dims=(3, 3, 1)))
        set_vacancy_at!(sys, v)
        return polarize!(sys, (0.3, 0.15))
    end
    kw = (; filling=0.45, kT=0.05, dq=1/12, init=:system, mixing=0.4, maxiters=3000)
    sa, sb = build((1, 1, 1, 1)), build((2, 3, 1, 1))
    ma, mb = MeanFieldTheory(sa; kw...), MeanFieldTheory(sb; kw...)
    check("vacancy: electron count = 0.45 × 8 occupied sites", abs(ma.nelec - 0.45 * 8) < 1e-12; detail="$(ma.nelec)")
    check("vacancy: zero density on the vacant site", ma.mean_fields[1, 1, 1, 1] == zero(ma.mean_fields[1]))
    check("translated vacancy: same μ", abs(ma.μ - mb.μ) < 1e-8; detail=fmt(abs(ma.μ - mb.μ)))
    qs = [[j / 36, j / 36, 0] for j in (2, 6, 12)]
    E = range(0.02, 1.5, 40)
    kernel = lorentzian(fwhm=0.06)
    a = intensities(RPA(ma; measure=Sperp(sa)), qs; energies=E, kernel).data
    b = intensities(RPA(mb; measure=Sperp(sb)), qs; energies=E, kernel).data
    check("translated vacancy: same spectrum", relerr(a, b) < 1e-6; detail=fmt(relerr(a, b)))
    dos = density_of_states(ma, range(-5, 5, 2001); kernel=gaussian(fwhm=0.1), sites=[(1, 1, 1, 1)])
    check("vacancy: zero projected DOS", iszero(dos.up) && iszero(dos.down))
end

# ### 9. Slater-Koster hoppings and crystal fields in a cubic crystal
#
# For d orbitals on a simple cubic lattice with nearest-neighbor hopping, the
# Γ-point levels are ``e_g: 3V_{ddσ} + 3V_{ddδ}`` (twofold) and ``t_{2g}:
# 4V_{ddπ} + 2V_{ddδ}`` (threefold), with the convention that the stored
# hopping is ``-E``, so ``H(Γ) = \sum_{\text{bonds}} E``. The cubic site allows
# an ``e_g``/``t_{2g}`` crystal field but not a lower-symmetry one.

section("Slater-Koster and crystal field, cubic") do
    cryst = Crystal(lattice_vectors(1, 1, 1, 90, 90, 90), [[0, 0, 0]])
    Vσ, Vπ, Vδ = -1.0, 0.5, -0.1
    sys = ElectronicSystem(cryst; orbitals=5, seed=0)
    set_slater_koster!(sys, Bond(1, 1, [1, 0, 0]); shells=:d, Vddσ=Vσ, Vddπ=Vπ, Vddδ=Vδ)
    mft = MeanFieldTheory(sys; filling=1.0, kT=0.05, dq=1/4, init=:uniform)
    E = sort(dispersion(mft, [[0, 0, 0]]).up[:, 1])
    exact = sort([fill(3Vσ + 3Vδ, 2); fill(4Vπ + 2Vδ, 3)])
    check("Γ levels: e_g = 3Vσ+3Vδ, t_2g = 4Vπ+2Vδ", maximum(abs, E - exact) < 1e-12; detail="$(round.(E; digits=6))")

    eg, t2g = 0.6, -0.4
    set_crystal_field!(sys, 1, Diagonal([eg, t2g, t2g, t2g, eg]); shells=:d)
    mft = MeanFieldTheory(sys; filling=1.0, kT=0.05, dq=1/4, init=:uniform)
    E2 = sort(dispersion(mft, [[0, 0, 0]]).up[:, 1])
    exact2 = sort([fill(3Vσ + 3Vδ + eg, 2); fill(4Vπ + 2Vδ + t2g, 3)])
    check("cubic crystal field adds to the Γ levels", maximum(abs, E2 - exact2) < 1e-12; detail="$(round.(E2; digits=6))")
    refused = try
        set_crystal_field!(sys, 1, Diagonal([0.0, 0.1, 0.1, 0.2, 0.0]); shells=:d); false
    catch
        true
    end
    check("tetragonal crystal field refused on a cubic site", refused)
end

# ### 10. Slater-Koster bonds between different shells
#
# A CuO₂ plane: Cu ``d`` orbitals at the origin, O ``p`` orbitals at
# ``(1/2, 0)`` and ``(0, 1/2)``, with ``pd`` hopping (Cu-O) and ``pp`` hopping
# (O-O). One `set_slater_koster!` call per bond type must reproduce a
# Hamiltonian built by hand from the Slater-Koster table, summed over all
# neighbors. Setting each bond from the other end (O → Cu, O₂ → O₁) must give
# the same bands. Shells are given per atom; a flat list means "all of these
# shells on every atom" and must be refused here.

## Slater-Koster table ⟨p_i at 0|H|d_j at 𝐫⟩ for direction cosines (l, m, n).
## Rows p: x, y, z. Columns d: z², xz, yz, xy, x²-y².
function sk_pd(l, m, n, Vσ, Vπ)
    s3 = √3
    return [l*(n^2-(l^2+m^2)/2)*Vσ - s3*l*n^2*Vπ    s3*l^2*n*Vσ + n*(1-2l^2)*Vπ   s3*l*m*n*Vσ - 2l*m*n*Vπ       s3*l^2*m*Vσ + m*(1-2l^2)*Vπ   s3/2*l*(l^2-m^2)*Vσ + l*(1-l^2+m^2)*Vπ;
            m*(n^2-(l^2+m^2)/2)*Vσ - s3*m*n^2*Vπ    s3*l*m*n*Vσ - 2l*m*n*Vπ       s3*m^2*n*Vσ + n*(1-2m^2)*Vπ   s3*m^2*l*Vσ + l*(1-2m^2)*Vπ   s3/2*m*(l^2-m^2)*Vσ - m*(1+l^2-m^2)*Vπ;
            n*(n^2-(l^2+m^2)/2)*Vσ + s3*n*(l^2+m^2)*Vπ  s3*n^2*l*Vσ + l*(1-2n^2)*Vπ  s3*n^2*m*Vσ + m*(1-2n^2)*Vπ  s3*l*m*n*Vσ - 2l*m*n*Vπ       s3/2*n*(l^2-m^2)*Vσ - n*(l^2-m^2)*Vπ]
end
sk_pp(r̂, Vσ, Vπ) = Vπ * I(3) + (Vσ - Vπ) * r̂ * r̂'

section("Slater-Koster between different shells") do
    cryst = Crystal(lattice_vectors(1, 1, 10, 90, 90, 90), [[0, 0, 0], [1/2, 0, 0], [0, 1/2, 0]])
    shells = [[:d], [:p], [:p]]
    Vpdσ, Vpdπ, Vppσ, Vppπ, εp = -1.3, 0.6, 0.5, -0.15, -1.0

    function build(; reverse)
        sys = ElectronicSystem(cryst; orbitals=[5, 3, 3], seed=0)
        set_onsite_potential!(sys, εp, 2)
        if reverse
            set_slater_koster!(sys, Bond(2, 1, [0, 0, 0]); shells, Vpdσ, Vpdπ)
            set_slater_koster!(sys, Bond(3, 2, [0, 0, 0]); shells, Vppσ, Vppπ)
        else
            set_slater_koster!(sys, Bond(1, 2, [0, 0, 0]); shells, Vpdσ, Vpdπ)
            set_slater_koster!(sys, Bond(2, 3, [0, 0, 0]); shells, Vppσ, Vppπ)
        end
        return sys
    end

    ## Hand-built H(q). Phases use cell offsets, as in Sunny; eigenvalues do
    ## not depend on this gauge choice.
    function H_by_hand(q)
        H = zeros(ComplexF64, 11, 11)
        d, p1, p2 = 1:5, 6:8, 9:11
        H[p1, p1] += εp * I
        H[p2, p2] += εp * I
        add!(ri, rj, block, n) = (H[ri, rj] .+= block * cis(2π * dot(q, n)))
        ## Cu → O: ⟨d|H|p at 𝐫⟩ = ⟨p|H|d at -𝐫⟩ (real), i.e. sk_pd(-r̂)ᵀ
        for (p, r, n) in ((p1, [1/2, 0, 0], [0, 0, 0]), (p1, [-1/2, 0, 0], [-1, 0, 0]),
                          (p2, [0, 1/2, 0], [0, 0, 0]), (p2, [0, -1/2, 0], [0, -1, 0]))
            r̂ = normalize(r)
            add!(d, p, transpose(sk_pd((-r̂)..., Vpdσ, Vpdπ)), n)
        end
        ## O₁ at (1/2, 0) → O₂ at (0, 1/2) + n
        for n in ([0, 0, 0], [1, 0, 0], [0, -1, 0], [1, -1, 0])
            r = [0, 1/2, 0] + n - [1/2, 0, 0]
            add!(p1, p2, sk_pp(normalize(r), Vppσ, Vppπ), n)
        end
        H[p2, p1] .= H[p1, p2]'
        H[p1, d] .= H[d, p1]'
        H[p2, d] .= H[d, p2]'
        return Hermitian(H)
    end

    qs = [[0, 0, 0], [1/2, 0, 0], [1/2, 1/2, 0], [0.13, 0.37, 0], [0.31, 0.07, 0]]
    exact = reduce(hcat, [eigvals(H_by_hand(q)) for q in qs])
    for reverse in (false, true)
        mft = MeanFieldTheory(build(; reverse); filling=1.0, kT=0.05, dq=1/8, init=:uniform)
        bands = dispersion(mft, qs).up
        check("CuO₂ bands = hand-built Slater-Koster$(reverse ? ", bonds set from the p side" : "")",
              maximum(abs, bands - exact) < 1e-12; detail=fmt(maximum(abs, bands - exact)))
    end

    refused = try
        set_slater_koster!(ElectronicSystem(cryst; orbitals=[5, 3, 3]), Bond(1, 2, [0, 0, 0]); shells=[:d, :p, :p], Vpdσ)
        false
    catch
        true
    end
    check("flat shell list [:d, :p, :p] refused for d/p/p atoms", refused)
end

# ### 11. Noncollinear states
#
# A collinear state solved with spinor Hamiltonians (`noncollinear=true`) must
# reproduce the collinear solver. The free energy must satisfy ``dF/dN = μ``
# and, for the Hubbard model, ``dF/dU = ⟨n_↑⟩⟨n_↓⟩ - |⟨c^†_↑ c_↓⟩|^2``. On the
# half-filled triangular lattice the 120° state must win, and at large ``U``
# its RPA magnons must approach spin-wave theory for the Heisenberg model with
# ``J = 4t^2/U``, with relative corrections of order ``t^2/U^2``.

section("Noncollinear states") do
    sys = polarize!(chain(; U=12.0), (0.3, 0.2))
    kw = (; filling=0.5, kT=0.02, dq=1/200, init=:system, tol=1e-10)
    mc = MeanFieldTheory(sys; kw...)
    mn = MeanFieldTheory(sys; noncollinear=true, kw...)
    check("spinor solver = collinear solver for a collinear state",
          maximum(abs, mn.spin_densities[1] - mc.spin_densities[1]) < 1e-9 && abs(free_energy(mn) - free_energy(mc)) < 1e-9;
          detail=fmt(maximum(abs, mn.spin_densities[1] - mc.spin_densities[1])))
    E = range(0.05, 4, 40)
    a = intensities(RPA(mc; measure=Sperp(sys)), [[0.1, 0, 0], [0.3, 0, 0]]; energies=E, kernel=lorentzian(fwhm=0.05)).data
    b = intensities(RPA(mn; measure=Sperp(sys)), [[0.1, 0, 0], [0.3, 0, 0]]; energies=E, kernel=lorentzian(fwhm=0.05)).data
    check("spin-mixing RPA = three-sector RPA for a collinear state", relerr(b, a) < 1e-8; detail=fmt(relerr(b, a)))

    function hub(U, f)
        sys = chain(; U)
        set_mean_field!(sys, (1, 1, 1, 1); n=f, S=[0.1, 0.05, 0.02])
        ## kT = 0.3 gives a partially polarized, tilted state: every term counts
        MeanFieldTheory(sys; filling=f, kT=0.3, dq=1/400, init=:system, noncollinear=true, tol=1e-12, maxiters=20000)
    end
    m0, h = hub(5.0, 0.6), 1e-4
    ρ = m0.spin_densities[1]
    dU = (free_energy(hub(5.0 + h, 0.6)) - free_energy(hub(5.0 - h, 0.6))) / 2h
    dN = (free_energy(hub(5.0, 0.6 + h)) - free_energy(hub(5.0, 0.6 - h))) / 2h
    Eint = real(ρ[1, 1] * ρ[2, 2] - ρ[1, 2] * ρ[2, 1])
    check("free energy: dF/dU = interaction energy / U", abs(dU - Eint) < 1e-6; detail="$(round(dU; digits=7)) vs $(round(Eint; digits=7))")
    check("free energy: dF/dN = μ", abs(dN - m0.μ) < 1e-6; detail="$(round(dN; digits=7)) vs $(round(m0.μ; digits=7))")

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
    Fs = [free_energy(MeanFieldTheory(triangular(10.0, o); noncollinear=(o == :spiral), kw...)) for o in (:spiral, :stripe, :ferro)]
    check("triangular, U = 10: 120° state has the lowest free energy", Fs[1] < minimum(Fs[2:3]);
          detail="120°: $(round(Fs[1]; digits=4)), stripe: $(round(Fs[2]; digits=4)), ferro: $(round(Fs[3]; digits=4))")

    for U in (16.0, 64.0)
        sys = triangular(U, :spiral)
        mft = MeanFieldTheory(sys; noncollinear=true, kw...)
        qs = [[8/24, 0, 0], [12/24, 0, 0]]
        E = range(0.001, 0.6, 1200) .* (16 / U)
        kernel = lorentzian(fwhm=0.01 * 16 / U)
        res = intensities(RPA(mft; measure=ssf_trace(sys)), qs; energies=E, kernel).data
        spins = System(tri, [1 => Moment(s=1/2, g=2)], :dipole; dims=(3, 3, 1))
        set_exchange!(spins, 4 / U, Bond(1, 1, [1, 0, 0]))
        for x in 1:3, y in 1:3
            set_dipole!(spins, [cos(θ(x, y)), sin(θ(x, y)), 0], (x, y, 1, 1))
        end
        lswt = intensities(SpinWaveTheory(spins; measure=ssf_trace(spins)), qs; energies=E, kernel).data
        peaks(c) = [E[i] for i in 2:length(c)-1 if c[i] > c[i-1] && c[i] >= c[i+1] && c[i] > 0.05maximum(c)]
        ratios = reduce(vcat, [peaks(res[:, i]) ./ peaks(lswt[:, i]) for i in 1:2])
        check("triangular 120°, U = $(Int(U)): RPA magnons / Heisenberg LSWT", maximum(abs, ratios .- 1) < 2.5 * (16 / U)^2 * 0.15;
              detail="ratios $(round.(ratios; digits=3))")
    end
end

# ### 12. Warnings and edge cases
#
# Off-grid q must warn; on-grid q must not. A ferromagnet known to be unstable
# (the chain at U = 6) must trigger the negative-intensity warning. Empty and
# full bands must not produce NaN.

section("Warnings and edge cases") do
    sys = chain(; U=2.0)
    mft = MeanFieldTheory(sys; filling=0.5, kT=0.02, dq=1/100, init=:uniform)
    rpa = RPA(mft; measure=Szz(sys))
    E = range(0.1, 1, 5)
    _, w = with_warnings(() -> intensities(rpa, [[0.1037, 0, 0]]; energies=E, kernel=lorentzian(fwhm=0.05)))
    check("off-grid q warns", occursin("not on the mean-field k-grid", w))
    _, w = with_warnings(() -> intensities(rpa, [[0.1, 0, 0]]; energies=E, kernel=lorentzian(fwhm=0.05)))
    check("on-grid q is silent", isempty(w); detail=first(w, 200))

    sys = chain(; U=6.0, polarize=(0.3, 0.2))
    mft = MeanFieldTheory(sys; filling=0.5, kT=0.02, dq=1/200, init=:system)
    _, w = with_warnings(() -> intensities(RPA(mft; measure=Sperp(sys)), [[j / 200, 0, 0] for j in 1:10];
                                           energies=range(0.005, 1, 100), kernel=lorentzian(fwhm=0.02)))
    check("unstable ferromagnet (U = 6) warns about negative intensity", occursin("negative", w))

    for filling in (0.0, 2.0)
        sys = chain(; U=2.0)
        (mft, w) = with_warnings(() -> MeanFieldTheory(sys; filling, kT=0.02, dq=1/50, init=:uniform))
        n = sum(mft.mean_fields[1])
        data = intensities(RPA(mft; measure=Szz(sys)), [[0.1, 0, 0]]; energies=E, kernel=lorentzian(fwhm=0.05)).data
        check("filling $filling: finite μ, n = $filling, zero spectrum",
              isfinite(mft.μ) && abs(n - filling) < 1e-8 && all(isfinite, data) && maximum(abs, data) < 1e-8;
              detail="μ = $(mft.μ), n = $n, max S = $(maximum(abs, data))$(isempty(w) ? "" : "; " * first(w, 150))")
    end

    sys = chain(; U=2.0)
    (mft, w) = with_warnings(() -> MeanFieldTheory(sys; filling=0.5, kT=1e-4, dq=1/50, init=:uniform))
    check("kT ≪ level spacing: converges or warns", mft.converged || occursin("not converged", w);
          detail="converged = $(mft.converged)")
end

# ### Summary

nfail = count(r -> !r[2], results)
println("\n", length(results) - nfail, " of ", length(results), " checks passed")
for (name, ok, detail) in results
    ok || println("  FAIL  ", name, "  [", detail, "]")
end
