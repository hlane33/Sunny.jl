# # Two-orbital Hubbard-Kanamori model for INS on Fe₃₋ₓGeTe₂
#
# A model of the inelastic neutron scattering in Fig. 2 of Bao et al.,
# Phys. Rev. X 12, 011022 (2022) [arXiv:2202.05445]. The data show sharp,
# quadratically dispersing spin waves from Γ with stiffness D ≈ 69 meV Å², and
# broad continua near the zone boundary from ~20 meV up to above 80 meV,
# interpreted as particle-hole (Stoner) excitations.
#
# Model: two orbitals per Fe on the triangular lattice, coupled on site by the
# Kanamori interaction (U, J, U' = U - 2J, J' = J), solved in Hartree-Fock and
# dressed with the matching RPA vertex.
# - Orbital A is wide (t ≈ -200 meV) and carries the low-energy magnetism. Its
#   minority band bottom at K sits just above E_F, which sets the Stoner gap.
# - Orbital B is narrow and deep. It holds most of the moment, and its Hund's
#   coupling to A polarizes A strongly without needing a large U on A alone.
# This is what the single-band model in `Bao2022_Fe3GeTe2_fig2_model.jl` could
# not do: there the exchange splitting and the stability both came from U, so
# the Stoner gap could not be lowered below ~75 meV without an instability.
#
# What the model reproduces: a stable ferromagnet, the quadratic spin wave with
# D ≈ 70 meV Å², the 3 meV ring around Γ, and a Stoner continuum starting near
# 25 meV that fills the zone boundary at 45 meV.
#
# What it does not: the ground state is a half-metal, so the Stoner continuum
# has a gap. In every variant tried, putting minority Fermi pockets at E_F (as
# in DFT for Fe₃GeTe₂) made the RPA ferromagnet unstable. The zone-boundary
# magnon (~80-85 meV at M and K) also stays sharper than in the data, because
# the minority A band carries little continuum weight there. Energies in meV.

using Sunny, GLMakie, LinearAlgebra

# ### Crystal and model
#
# Lattice constants of Fe₂.₇₂GeTe₂. The model is 2D, so `c` matters only for the
# momentum transfer along l, through the form factor and polarization factor.

a, c = 3.9536, 16.396
cryst = Crystal(lattice_vectors(a, a, c, 90, 90, 120), [[0, 0, 0]]; types=["Fe"])

tA  = -200.0  # Nearest neighbor hopping, orbital A. Band bottom at K.
tA2 = 30.0    # Second neighbor hopping, orbital A
tB  = -10.0   # Nearest neighbor hopping, orbital B (narrow)
εB  = -300.0  # On-site energy of orbital B
U   = 950.0   # Intra-orbital Hubbard U. Tunes the Stoner gap.
J   = 300.0   # Hund's coupling
n   = 0.9     # Electrons per Fe
kT  = 8.0     # Must exceed the k-grid level spacing near E_F
dq  = 1/120   # k-grid spacing (RLU). All q below are multiples of dq.

sys = ElectronicSystem(cryst; orbitals=2, seed=0)
set_hopping!(sys, Diagonal([tA, tB]), Bond(1, 1, [1, 0, 0]))
set_hopping!(sys, Diagonal([tA2, 0.0]), Bond(1, 1, [2, 1, 0]))
set_onsite_potential!(sys, Diagonal([0.0, εB]), 1)
set_kanamori!(sys, 1; U, J)

# Seed a polarized state (majority occupations per orbital) and iterate

set_mean_field!(sys, ([0.4, 0.5], [0.0, 0.0]), (1, 1, 1, 1))
mft = MeanFieldTheory(sys; electrons_per_cell=n, kT, dq, init=:system, maxiters=3000)

# Use only q points that lie on this k-grid (multiples of dq). At small q off
# the grid, discretization errors in χ₀ do not cancel against the mean-field
# exchange splitting, and the soft magnon picks up spurious negative weight.

ρup, ρdown = only(mft.densities)
println("n↑ per orbital: ", round.(real(diag(ρup)); digits=3))
println("n↓ per orbital: ", round.(real(diag(ρdown)); digits=3))

# Mean-field bands along Γ-M-K-Γ. The minority A band is empty, with its bottom
# at K about 25 meV above E_F. The minority B band lies far above.

path_bands = q_space_path(cryst, [[0, 0, 0], [1/2, 0, 0], [1/3, 1/3, 0], [0, 0, 0]], 300;
                          labels=["Γ", "M", "K", "Γ"])
bands = dispersion(mft, path_bands)
fig_bands = Figure(size=(500, 400))
ax = Axis(fig_bands[1, 1]; ylabel="E - μ (meV)", xticks=path_bands.xticks, title="Mean-field bands",
          limits=(nothing, (-700, 700)))
xs = 1:length(path_bands.qs)
for b in axes(bands.up, 1)
    lines!(ax, xs, bands.up[b, :] .- mft.μ; color=:blue, label=(b == 1 ? "majority" : nothing))
    lines!(ax, xs, bands.down[b, :] .- mft.μ; color=:red, label=(b == 1 ? "minority" : nothing))
end
hlines!(ax, 0; color=:black, linestyle=:dash)
axislegend(ax; position=:rb)
fig_bands

# ### RPA structure factor
#
# Collect the full 3×3 spin structure factor. With a single Fe per cell in 2D,
# S(q, ω) is independent of l. The l dependence of the measurement comes from
# the Fe²⁺ form factor and the polarization factor (I - Q̂⊗Q̂), averaged over the
# experimental l range.

rpa = RPA(mft; measure=ssf_custom((q, ssf) -> ssf, sys))

formfactor = FormFactor("Fe2")

function l_average(cryst, qs, S, ls)
    return sum(ls) do l
        Q = cryst.recipvecs * (qs + [0, 0, l])
        Q2 = dot(Q, Q)
        pol = iszero(Q2) ? (2/3) * tr(S) : tr(S) - dot(Q, S, Q) / Q2
        Sunny.compute_form_factor(formfactor, Q2)^2 * pol
    end / length(ls)
end

function neutron_intensities(res, ls)
    data = map(CartesianIndices(res.data)) do I
        q = res.qpts.qs[CartesianIndex(Base.tail(Tuple(I)))]
        l_average(res.crystal, q, real(res.data[I]), ls)
    end
    return Sunny.Intensities(res.crystal, res.qpts, res.energies, data)
end

# ### Energy-momentum cuts (Fig. 2a, b)
#
# Paths along [1,0] and [1,1] through h ∈ [-1, 1], integrated over l ∈ [-8, 8].
# A Lorentzian of 8 meV FWHM stands in for the instrument resolution and sets
# the RPA damping. The color scale saturates the magnon so the continuum shows.

energies = range(1, 120, 120)
kernel = lorentzian(fwhm=8.0)
ls = range(-8, 8, 33)

path_h0 = q_space_path(cryst, [[-1, 0, 0], [-1/2, 0, 0], [0, 0, 0], [1/2, 0, 0], [1, 0, 0]], 241;
                       labels=["Γ'", "M", "Γ", "M", "Γ'"])
path_hh = q_space_path(cryst, [[-1, -1, 0], [-2/3, -2/3, 0], [-1/2, -1/2, 0], [-1/3, -1/3, 0], [0, 0, 0],
                               [1/3, 1/3, 0], [1/2, 1/2, 0], [2/3, 2/3, 0], [1, 1, 0]], 241;
                       labels=["Γ'", "K'", "M'", "K", "Γ", "K", "M'", "K'", "Γ'"])

res_h0 = neutron_intensities(intensities(rpa, path_h0; energies, kernel), ls)
res_hh = neutron_intensities(intensities(rpa, path_hh; energies, kernel), ls)

fig_cuts = Figure(size=(1000, 400))
colorrange = (0, 0.02)
plot_intensities!(fig_cuts[1, 1], res_h0; colormap=:jet, colorrange, title="(H, 0, 0)")
plot_intensities!(fig_cuts[1, 2], res_hh; colormap=:jet, colorrange, title="(H, H, 0)")
fig_cuts

# ### Constant-energy maps (Fig. 2c, d)
#
# At 3 meV (Fig. 2d) the spin wave forms a small ring around Γ of radius
# q ≈ √(E/D). At 45 ± 5 meV (Fig. 2c) the magnon has entered the Stoner
# continuum, and the intensity spreads toward the zone boundary.

function constant_energy_map(rpa, grid, energies, ls; kernel)
    res = neutron_intensities(intensities(rpa, grid; energies, kernel), ls)
    data = dropdims(sum(res.data; dims=1); dims=1) / length(energies)
    return Sunny.StaticIntensities(res.crystal, grid, data)
end

function plot_zone_boundary!(ax, grid)
    Ks = [[1/3, 1/3, 0], [2/3, -1/3, 0], [1/3, -2/3, 0], [-1/3, -1/3, 0], [-2/3, 1/3, 0], [-1/3, 2/3, 0]]
    A = Matrix(hcat(grid.axes...))
    pts = [Point2f(A \ K) for K in [Ks; [Ks[1]]]] # Coefficients along the grid axes
    lines!(ax, pts; color=:white, linestyle=:dash)
end

grid_bz = q_space_grid(cryst, [1, 0, 0], range(-1.2, 1.2, 49), [0, 1, 0], range(-1.2, 1.2, 49); orthogonalize=true)
map_45 = constant_energy_map(rpa, grid_bz, range(40, 50, 5), ls; kernel)

grid_3 = q_space_grid(cryst, [1, 0, 0], range(-0.4, 0.4, 49), [0, 1, 0], range(-0.4, 0.4, 49); orthogonalize=true)
map_3 = constant_energy_map(rpa, grid_3, [3.0], range(1.8, 2.2, 5); kernel=lorentzian(fwhm=2.0))

fig_maps = Figure(size=(1000, 450))
plot_intensities!(fig_maps[1, 1], map_3; colormap=:jet, title="3 meV")
ax = plot_intensities!(fig_maps[1, 2], map_45; colormap=:jet, title="45 ± 5 meV")
plot_zone_boundary!(ax, grid_bz)
fig_maps
