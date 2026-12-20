# # Mean-field Hubbard model with `ElectronicSystem`
#
# A playground for the (experimental) electronic mean-field code on the `RPA`
# branch. We study the one-band Hubbard model on a chain,
#
# ```math
# H = -t \sum_{⟨ij⟩σ} c^†_{iσ} c_{jσ} + U \sum_i n_{i↑} n_{i↓} + \sum_{iσ} V_{iσ} n_{iσ},
# ```
#
# decoupled at the Hartree level, ``U n_{i↑} n_{i↓} → U (⟨n_{i↓}⟩ n_{i↑} +
# ⟨n_{i↑}⟩ n_{i↓})``. The mean fields ``(⟨n_{i↑}⟩, ⟨n_{i↓}⟩)`` are found
# self-consistently at fixed electron count.

using Sunny, GLMakie

# ### Model
#
# A 1D chain along ``𝐚_1``. The orthorhombic cell keeps symmetry from copying
# the ``[1,0,0]`` hopping onto ``[0,1,0]``.

latvecs = lattice_vectors(1, 2, 10, 90, 90, 90)
cryst = Crystal(latvecs, [[0, 0, 0]])

t  = 1.0   # Hopping
U  = 6.0   # Hubbard repulsion
kT = 0.05  # Temperature

# Each inequivalent hopping, potential, and ``U`` is set once and propagated by
# symmetry. The onsite potential is either a scalar or a spin-resolved pair
# `(V_up, V_down)`.

sys = ElectronicSystem(cryst; seed=0)
set_hopping!(sys, t, Bond(1, 1, [1, 0, 0]))
set_onsite_potential!(sys, 0.0, 1)
set_hubbard!(sys, U, 1)

# ### Self-consistent mean fields
#
# Specify either `filling` (electrons per site, 0 to 2) or `electrons_per_cell`.
# The q-grid spacing `dq` must make the level spacing near ``E_F`` small
# compared to `kT`, otherwise occupations are quantized and the iteration can
# stall in a spurious state.

mft = MeanFieldTheory(sys; filling=0.5, kT, dq=0.002)

# The densities `(n↑, n↓)` for each site, laid out like `sys.mean_fields`.

mft.mean_fields

# ### Mean-field bands
#
# Spin-split bands along the chain, with the chemical potential. Wavevectors are
# in RLU of the chemical cell.

qs = [[q, 0, 0] for q in range(-0.5, 0.5, 201)]
bands = dispersion(mft, qs)

begin
    fig = Figure()
    ax = Axis(fig[1, 1]; xlabel="q (RLU)", ylabel="Energy (t)", title="U = $U, n = 0.5")
    lines!(ax, first.(qs), bands.up[1, :]; label="↑")
    lines!(ax, first.(qs), bands.down[1, :]; label="↓")
    hlines!(ax, mft.μ; color=:black, linestyle=:dash, label="μ")
    axislegend(ax)
    fig
end

# ### Stoner transition
#
# Magnetization versus ``U``. Mean-field theory predicts ferromagnetism when
# ``U ρ(E_F) > 1``. For the chain, ``ρ(E_F) = 1/(2π t \sin k_F)`` per spin with
# ``k_F = π n / 2``. The 1D density of states grows toward the band edges, so
# the transition is first order: the magnetization jumps to near saturation, and
# can do so slightly below ``U_c``.

function magnetization(U; filling, kT)
    sys = ElectronicSystem(cryst; seed=0)
    set_hopping!(sys, t, Bond(1, 1, [1, 0, 0]))
    set_hubbard!(sys, U, 1)
    nup, ndn = MeanFieldTheory(sys; filling, kT, dq=0.002).mean_fields[1]
    return abs(nup - ndn)
end

Us = range(0, 10, 41)
ms = [magnetization(U; filling=0.5, kT) for U in Us]
Uc = 2π * t * sin(π * 0.5 / 2)

begin
    fig = Figure()
    ax = Axis(fig[1, 1]; xlabel="U (t)", ylabel="|n↑ - n↓|", title="Stoner transition, n = 0.5")
    scatterlines!(ax, Us, ms)
    vlines!(ax, Uc; color=:black, linestyle=:dash, label="U_c (T = 0)")
    axislegend(ax; position=:lt)
    fig
end

# ### Antiferromagnet at half filling
#
# A two-site supercell allows a staggered solution. Seed it with a small
# staggered guess via `set_mean_field!` and `init=:system`. With `init=:random`,
# the iteration may instead find a different solution.

sys2 = ElectronicSystem(cryst; dims=(2, 1, 1), seed=0)
set_hopping!(sys2, t, Bond(1, 1, [1, 0, 0]))
set_hubbard!(sys2, 4.0, 1)
set_mean_field!(sys2, (0.6, 0.4), (1, 1, 1, 1))
set_mean_field!(sys2, (0.4, 0.6), (2, 1, 1, 1))
mft2 = MeanFieldTheory(sys2; filling=1, kT, dq=0.002, init=:system)

# Bands of the supercell, still with q in RLU of the chemical cell. The gap
# ``2Δ``, with ``Δ = U |n↑ - n↓| / 2``, opens at the reduced zone boundary
# ``q = ±1/4``.

bands2 = dispersion(mft2, qs)

begin
    fig = Figure()
    ax = Axis(fig[1, 1]; xlabel="q (RLU)", ylabel="Energy (t)", title="Néel state, U = 4, n = 1")
    for b in axes(bands2.up, 1)
        lines!(ax, first.(qs), bands2.up[b, :]; color=:blue)
    end
    hlines!(ax, mft2.μ; color=:black, linestyle=:dash)
    fig
end

# ### RPA dynamical structure factor
#
# The RPA dresses particle-hole excitations of the mean-field state by the
# Hubbard interaction. The syntax mirrors [`SpinWaveTheory`](@ref): build an
# [`RPA`](@ref) with a `measure`, then call [`intensities`](@ref). The
# Lorentzian `fwhm` sets the ``iη`` broadening and should exceed the k-grid
# level spacing of particle-hole energies.
#
# Below the Stoner continuum, which begins at the gap ``2Δ``, a sharp magnon
# appears. It is gapless and linear at the ordering wavevector ``q = 1/2``
# (Goldstone mode), and at large ``U`` approaches the Heisenberg result ``J
# |\sin 2πq|`` with ``J = 4t^2/U``.

rpa = RPA(mft2; measure=ssf_trace(sys2))
path = q_space_path(cryst, [[0, 0, 0], [1, 0, 0]], 200)
res = intensities(rpa, path; energies=range(0, 6, 300), kernel=lorentzian(fwhm=0.1))
plot_intensities(res; colormap=:viridis, title="RPA, Néel state, U = 4")
