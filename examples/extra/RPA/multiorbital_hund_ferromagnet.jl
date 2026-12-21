# # Two-orbital Hubbard-Kanamori model: Hund's ferromagnet
#
# A playground for multi-orbital sites in `ElectronicSystem`. Each atom of a
# chain carries two orbitals, a narrow and a wide band, coupled by hopping and
# by the Kanamori interaction,
#
# ```math
# H = -\sum_{⟨ij⟩σ,ab} t_{ab} c^†_{iaσ} c_{jbσ} + \sum_{iσ,a} ε_a n_{iaσ}
#   + U \sum_{ia} n_{ia↑} n_{ia↓} + U' \sum_{i,a≠b} n_{ia↑} n_{ib↓}
#   + (U'-J) \sum_{i,a<b,σ} n_{iaσ} n_{ibσ}
#   - J \sum_{i,a≠b} c^†_{ia↑} c_{ia↓} c^†_{ib↓} c_{ib↑}
#   + J' \sum_{i,a≠b} c^†_{ia↑} c^†_{ia↓} c_{ib↓} c_{ib↑}.
# ```
#
# The interaction is decoupled at the Hartree-Fock level, and the onsite density
# matrices ``⟨c^†_{aσ} c_{bσ}⟩`` are found self-consistently. Hund's coupling
# ``J`` aligns the spins of the two orbitals, and can drive ferromagnetism where
# ``U`` alone does not.

using Sunny, GLMakie, LinearAlgebra

# ### Model
#
# A chain along ``𝐚_1`` with two orbitals per atom. The hopping on a bond is a
# matrix: rows index orbitals of the first atom, columns those of the second.
# Inversion reverses the bond, so with orbitals treated as labels the matrix
# must be Hermitian. The crystal field ``ε_b - ε_a`` is an onsite matrix.

latvecs = lattice_vectors(1, 2, 10, 90, 90, 90)
cryst = Crystal(latvecs, [[0, 0, 0]])

T  = [1.0 0.2; 0.2 0.6]   # Hopping matrix: wide orbital a, narrow orbital b
ε  = Diagonal([0.0, 0.3]) # Crystal field
U  = 4.0                  # Intra-orbital repulsion
kT = 0.05                 # Temperature
n  = 1.0                  # Electrons per site (of 4)

function build_system(J; U=U)
    sys = ElectronicSystem(cryst; orbitals=2, seed=0)
    set_hopping!(sys, T, Bond(1, 1, [1, 0, 0]))
    set_onsite_potential!(sys, ε, 1)
    set_kanamori!(sys, 1; U, J) # U′ = U - 2J and J′ = J by default
    # Seed a ferromagnetic guess: occupations per orbital, for each spin
    set_mean_field!(sys, ([0.4, 0.3], [0.2, 0.1]), (1, 1, 1, 1))
    return sys
end

# ### Hund's-driven ferromagnetism
#
# Orbital-resolved magnetization ``m_a = ⟨n_{a↑}⟩ - ⟨n_{a↓}⟩`` versus ``J`` at
# fixed ``U``. For degenerate orbitals, the exchange splitting of each orbital is
# ``(U + J) m``, so ``J`` effectively raises the Stoner parameter.

function orbital_magnetizations(J)
    mft = MeanFieldTheory(build_system(J); filling=n, kT, dq=0.002, init=:system)
    ρup, ρdn = only(mft.densities)
    return real(diag(ρup) - diag(ρdn))
end

Js = range(0, 1.5, 16)
ms = orbital_magnetizations.(Js)

begin
    fig = Figure()
    ax = Axis(fig[1, 1]; xlabel="J (t)", ylabel="m_a", title="U = $U, n = $n per site")
    scatterlines!(ax, Js, getindex.(ms, 1); label="wide orbital")
    scatterlines!(ax, Js, getindex.(ms, 2); label="narrow orbital")
    axislegend(ax; position=:lt)
    fig
end

# ### Mean-field bands of the ferromagnet
#
# Mean-field theory alone cannot tell whether a ferromagnet is stable against
# spin waves. For example, the state at ``U = 4, J = 1`` has negative spin
# stiffness in RPA: its intensities come out negative, and `intensities` warns.
# The exchange splitting must be large compared to the bandwidth, so below we
# take ``U = 8`` and ``J = 2``. Both orbitals polarize in the same direction.
# The bands are hybridized mixtures of the two orbitals, spin split by the
# Hartree-Fock potential.

U2, J = 8.0, 2.0
sys = build_system(J; U=U2)
mft = MeanFieldTheory(sys; filling=n, kT, dq=0.002, init=:system)

# Onsite density matrices `(ρ_up, ρ_down)`, with `ρ[a, b] = ⟨c†_a c_b⟩`. The
# off-diagonal elements come from the inter-orbital hopping.

only(mft.densities)

qs = [[q, 0, 0] for q in range(-0.5, 0.5, 201)]
bands = dispersion(mft, qs)

begin
    fig = Figure()
    ax = Axis(fig[1, 1]; xlabel="q (RLU)", ylabel="Energy (t)", title="U = $U2, J = $J")
    for b in 1:2
        lines!(ax, first.(qs), bands.up[b, :]; color=:blue, label=(b == 1 ? "↑" : nothing))
        lines!(ax, first.(qs), bands.down[b, :]; color=:red, label=(b == 1 ? "↓" : nothing))
    end
    hlines!(ax, mft.μ; color=:black, linestyle=:dash, label="μ")
    axislegend(ax; position=:lt)
    fig
end

# ### RPA dynamical structure factor
#
# The RPA vertex is the derivative of the Hartree-Fock potential, including
# the Hund's and pair-hopping terms. Spin flips in the two orbitals are coupled
# by ``J`` into collective modes: an acoustic Goldstone magnon with quadratic
# dispersion, and Stoner continua for spin flips within and between the bands.
# The measure sums the spin over both orbitals of each site.

rpa = RPA(mft; measure=ssf_trace(sys))
path = q_space_path(cryst, [[0, 0, 0], [1, 0, 0]], 200)
res = intensities(rpa, path; energies=range(0.02, 8, 400), kernel=lorentzian(fwhm=0.05))
plot_intensities(res; colormap=:viridis, colorrange=(0, 0.5), title="RPA, Hund's ferromagnet, U = $U2, J = $J")
