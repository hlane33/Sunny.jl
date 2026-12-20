# # Itinerant ferromagnet model for INS on Fe₃₋ₓGeTe₂
#
# A minimal Hubbard-RPA model of the inelastic neutron scattering in Fig. 2 of
# Bao et al., Phys. Rev. X 12, 011022 (2022) [arXiv:2202.05445]. The data show
# (i) sharp, quadratically dispersing spin waves from Γ with stiffness
# D ≈ 69 meV Å², and (ii) broad continua that extend to high energies near the
# zone boundary, interpreted as particle-hole (Stoner) excitations.
#
# Model: one Fe orbital per cell on the real triangular lattice of Fe₃₋ₓGeTe₂,
# with nearest and second-neighbor hopping and a Hubbard U, solved in
# mean-field and dressed with RPA. This is not the paper's DFT-fitted
# four-band model (see `Bao2022_Fe3GeTe2_stoner_continuum.jl` for that). That
# band structure, with spin-independent hoppings, makes a single-band Hubbard
# ferromagnet unstable in RPA. Here, the parameters are instead chosen to give a
# stable ferromagnet whose minority band bottom (at K) lies just above E_F, and
# whose spin stiffness matches the measured D. All energies are in meV.
#
# What the model reproduces: sharp quadratic spin waves (D ≈ 67 meV Å²), the
# 3 meV ring around Γ, Landau damping of the magnon once it enters the Stoner
# continuum, and broad zone-boundary columns. What it does not: in the data the
# columns appear already at 40-80 meV, while here they sit near 150-250 meV.
# Lowering the Stoner gap (minority band bottom at K, about 75 meV above E_F)
# by reducing U destabilizes the ferromagnet in this single-band model. RPA
# then returns negative intensities and `intensities` warns.

using Sunny, GLMakie, LinearAlgebra

# ### Crystal and model
#
# Lattice constants of Fe₂.₇₂GeTe₂. The model is 2D, so `c` matters only for the
# momentum transfer along l, which enters through the form factor and the
# neutron polarization factor.

a, c = 3.9536, 16.396
cryst = Crystal(lattice_vectors(a, a, c, 90, 90, 120), [[0, 0, 0]]; types=["Fe"])

t1 = -200.0   # Nearest neighbor hopping. Negative t1 puts the band bottom at K.
t2 = 30.0     # Second neighbor hopping. Tunes the spin stiffness.
U  = 1500.0   # Hubbard U
n  = 0.4      # Electrons per Fe
kT = 3.0      # Must exceed the k-grid level spacing near E_F

sys = ElectronicSystem(cryst; seed=0)
set_hopping!(sys, t1, Bond(1, 1, [1, 0, 0]))
set_hopping!(sys, t2, Bond(1, 1, [2, 1, 0]))
set_hubbard!(sys, U, 1)

# Seed a fully polarized state and iterate to self-consistency

set_mean_field!(sys, (n, 0.0), (1, 1, 1, 1))
mft = MeanFieldTheory(sys; electrons_per_cell=n, kT, dq=1/200, init=:system)

# Mean-field bands along Γ-M-K-Γ. The exchange splitting is about U n. The
# minority band is empty, with its bottom at K above E_F.

path_bands = q_space_path(cryst, [[0, 0, 0], [1/2, 0, 0], [1/3, 1/3, 0], [0, 0, 0]], 300;
                          labels=["Γ", "M", "K", "Γ"])
bands = dispersion(mft, path_bands)
fig_bands = Figure(size=(500, 400))
ax = Axis(fig_bands[1, 1]; ylabel="E - μ (meV)", xticks=path_bands.xticks, title="Mean-field bands")
xs = 1:length(path_bands.qs)
lines!(ax, xs, bands.up[1, :] .- mft.μ; label="majority")
lines!(ax, xs, bands.down[1, :] .- mft.μ; label="minority")
hlines!(ax, 0; color=:black, linestyle=:dash)
axislegend(ax; position=:rb)
fig_bands

# ### RPA structure factor
#
# Collect the full 3×3 spin structure factor. Because the model is 2D with a
# single Fe per cell, S(q, ω) is independent of l. The l dependence of the
# measurement then comes only from the Fe²⁺ form factor and the polarization
# factor (I - Q̂⊗Q̂), which are averaged over the experimental l range.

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
# A constant Lorentzian broadening stands in for the instrument resolution. The
# energy window extends beyond the measured 80 meV to include the continuum, and
# the color scale saturates the magnon so the continuum is visible.

energies = range(1, 250, 250)
kernel = lorentzian(fwhm=3.0)
ls = range(-8, 8, 33)

path_h0 = q_space_path(cryst, [[-1, 0, 0], [-1/2, 0, 0], [0, 0, 0], [1/2, 0, 0], [1, 0, 0]], 241;
                       labels=["Γ'", "M", "Γ", "M", "Γ'"])
path_hh = q_space_path(cryst, [[-1, -1, 0], [-2/3, -2/3, 0], [-1/2, -1/2, 0], [-1/3, -1/3, 0], [0, 0, 0],
                               [1/3, 1/3, 0], [1/2, 1/2, 0], [2/3, 2/3, 0], [1, 1, 0]], 241;
                       labels=["Γ'", "K'", "M'", "K", "Γ", "K", "M'", "K'", "Γ'"])

res_h0 = neutron_intensities(intensities(rpa, path_h0; energies, kernel), ls)
res_hh = neutron_intensities(intensities(rpa, path_hh; energies, kernel), ls)

fig_cuts = Figure(size=(1000, 400))
colorrange = (0, 2e-3)
plot_intensities!(fig_cuts[1, 1], res_h0; colormap=:jet, colorrange, title="(H, 0, 0)")
plot_intensities!(fig_cuts[1, 2], res_hh; colormap=:jet, colorrange, title="(H, H, 0)")
fig_cuts

# ### Constant-energy maps (Fig. 2c, d)
#
# At 3 meV (Fig. 2d), the spin wave forms a small ring around Γ with radius
# q ≈ √(E/D). At 45 ± 5 meV the model still shows a magnon ring, while the
# measured map (Fig. 2c) is dominated by zone-boundary continuum. The model's
# analog of that continuum appears at 220 ± 10 meV.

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

grid_bz = q_space_grid(cryst, [1, 0, 0], range(-1.2, 1.2, 41), [0, 1, 0], (-1.2, 1.2); orthogonalize=true)
map_45 = constant_energy_map(rpa, grid_bz, range(40, 50, 5), ls; kernel)
map_220 = constant_energy_map(rpa, grid_bz, range(210, 230, 5), ls; kernel)

grid_3 = q_space_grid(cryst, [1, 0, 0], range(-0.4, 0.4, 41), [0, 1, 0], (-0.4, 0.4); orthogonalize=true)
map_3 = constant_energy_map(rpa, grid_3, [3.0], range(1.8, 2.2, 5); kernel=lorentzian(fwhm=1.0))

fig_maps = Figure(size=(1500, 450))
plot_intensities!(fig_maps[1, 1], map_3; colormap=:jet, title="3 meV")
ax = plot_intensities!(fig_maps[1, 2], map_45; colormap=:jet, title="45 ± 5 meV")
plot_zone_boundary!(ax, grid_bz)
ax = plot_intensities!(fig_maps[1, 3], map_220; colormap=:jet, title="220 ± 10 meV")
plot_zone_boundary!(ax, grid_bz)
fig_maps
