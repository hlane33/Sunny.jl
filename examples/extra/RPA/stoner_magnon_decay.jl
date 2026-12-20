# # Magnon decay into the Stoner continuum
#
# In an itinerant ferromagnet, spin excitations come in two kinds. Collective
# magnons are the Goldstone modes of broken spin-rotation symmetry, with
# quadratic dispersion ``ω ≈ D q^2`` at small ``q``. Stoner excitations are
# single spin flips, in which an electron moves from the majority band to the
# minority band, at energies ``ε_↓(𝐤+𝐪) - ε_↑(𝐤)``. These form a continuum.
# Where the magnon enters the continuum, it decays into particle-hole pairs
# (Landau damping), and the sharp mode dissolves into a broad feature.
#
# We calculate this with the RPA for the square-lattice Hubbard model with
# next-nearest-neighbor hopping ``t'``. A negative ``t'`` moves the van Hove
# peak of the density of states toward the band bottom, which stabilizes
# ferromagnetism at low filling.

using Sunny, GLMakie

# ### Mean-field ferromagnet

cryst = Crystal(lattice_vectors(1, 1, 10, 90, 90, 90), [[0, 0, 0]])
t, t′, U = 1.0, -0.45, 3.0
filling, kT = 0.45, 0.05

sys = ElectronicSystem(cryst; seed=0)
set_hopping!(sys, t, Bond(1, 1, [1, 0, 0]))
set_hopping!(sys, t′, Bond(1, 1, [1, 1, 0]))
set_hubbard!(sys, U, 1)
set_mean_field!(sys, (0.3, 0.15), (1, 1, 1, 1)) # Small polarization along +z
mft = MeanFieldTheory(sys; filling, kT, dq=0.005, init=:system)

# The state is fully polarized. The minority band is shifted up by the exchange
# splitting ``Δ = U (n_↑ - n_↓)``.

nup, ndn = mft.mean_fields[1]
Δ = U * (nup - ndn)

# Before calculating spectra, check that the ferromagnet is locally stable. In
# RPA, an unstable mean-field state shows up as negative intensity at small
# ``q`` (negative spin stiffness). The parameters above are stable; for
# example, `t′ = -0.3` with `filling = 0.6` and `U = 4` is not.

# ### Transverse structure factor
#
# Magnons and Stoner excitations both live in the transverse channel. Select
# ``\mathcal{S}^{xx} + \mathcal{S}^{yy}`` with [`ssf_custom`](@ref).

measure = ssf_custom((q, ssf) -> real(ssf[1, 1] + ssf[2, 2]), sys)
rpa = RPA(mft; measure)

path = q_space_path(cryst, [[0, 0, 0], [1/2, 1/2, 0]], 60)
energies = range(0, 2, 200)
res = intensities(rpa, path; energies, kernel=lorentzian(fwhm=0.06))

# ### Stoner continuum boundaries
#
# Spin-flip energies ``ε_↓(𝐤+𝐪) - ε_↑(𝐤)``, for ``𝐤`` in the majority Fermi
# sea and ``𝐤+𝐪`` outside the minority Fermi sea, bound the continuum.

ks = [[kx, ky, 0] for kx in range(0, 1, 101)[1:end-1], ky in range(0, 1, 101)[1:end-1]][:]
εk = dispersion(mft, ks)
edges = map(path.qs) do q
    εkq = dispersion(mft, [k + q for k in ks])
    allowed = (εk.up[1, :] .< mft.μ) .& (εkq.down[1, :] .> mft.μ)
    extrema(εkq.down[1, allowed] - εk.up[1, allowed])
end

# ### Plot
#
# The magnon is sharp and quadratic at small ``q``. Near ``q ≈ (0.2, 0.2)`` it
# reaches the lower edge of the continuum, beyond which it is Landau damped
# and broadens. Runtime is about a minute. The color scale is saturated to show the
# continuum.

fig = Figure(size=(900, 400))
qs = [q[1] for q in path.qs]
ax = Axis(fig[1, 1]; xlabel="q = (h, h, 0) [RLU]", ylabel="Energy (t)",
          title="RPA, Hubbard ferromagnet, U = $U, t′ = $t′")
heatmap!(ax, qs, energies, res.data'; colormap=:viridis, colorrange=(0, 1))
lines!(ax, qs, first.(edges); color=:orange, linestyle=:dash, label="Stoner continuum")
lines!(ax, qs, last.(edges); color=:orange, linestyle=:dash)
ylims!(ax, extrema(energies))
axislegend(ax; position=:lt)

# Constant-``q`` cuts: a sharp magnon peak below the continuum, and a broad,
# damped feature inside it.

ax2 = Axis(fig[1, 2]; xlabel="Energy (t)", ylabel="Intensity", title="Constant-q cuts", yscale=log10)
for iq in (13, 21, 31, 46)
    lines!(ax2, energies, max.(res.data[:, iq], 1e-3); label="h = $(round(qs[iq]; digits=2))")
end
axislegend(ax2)
fig
