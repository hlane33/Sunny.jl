# # Weak itinerant ferromagnet with five d orbitals
#
# A single-layer triangular lattice with all five d orbitals per atom,
# Slater-Koster hopping, and the Kanamori interaction. In Hartree-Fock this
# gives a "weak" ferromagnet: both spin species have Fermi surfaces, as in bcc
# Fe. In RPA, the Goldstone magnon disperses quadratically from Γ and then
# decays into a Stoner continuum that extends down to zero energy.
#
# Models with one or two orbitals per site could not reach this regime. Their
# ferromagnets were either half-metals, with an empty minority band and a
# gapped Stoner continuum, or unstable in RPA. Here many orbitals share the
# moment through Hund's coupling, which stabilizes partial polarization.
#
# Energies are in eV. Run Julia with threads (e.g. `julia -t auto`), since
# `intensities` parallelizes over q.

using Sunny, GLMakie, LinearAlgebra

# ### Model
#
# Nearest-neighbor hopping with the canonical d-band ratios Vddσ : Vddπ : Vddδ
# ≈ -6 : 3.5 : -0.6. `set_slater_koster!` sets each of the six bonds from its
# own direction, so the d orbitals transform correctly under the crystal
# symmetries.
#
# The hexagonal site symmetry splits the d orbitals into three crystal-field
# levels: z², (xz, yz), and (xy, x²-y²). `set_crystal_field!` checks that the
# potential respects the site symmetry. On a site with lower symmetry, such
# as trigonal, (xz, yz) and (xy, x²-y²) may also mix.

cryst = Crystal(lattice_vectors(1, 1, 10, 90, 90, 120), [[0, 0, 0]])

U  = 2.6    # Intra-orbital Hubbard U
J  = 0.8    # Hund's coupling (U' = U - 2J, J' = J)
n  = 7.5    # d electrons per atom
kT = 0.03   # Must exceed the k-grid level spacing near E_F
N  = 60     # k-grid divisions; dq = 1/N
εz2, εxz, εxy = 0.3, 0.15, -0.15  # Crystal-field levels of z², (xz, yz), (xy, x²-y²)

sys = ElectronicSystem(cryst; orbitals=5, seed=0)
set_slater_koster!(sys, Bond(1, 1, [1, 0, 0]); shells=:d, Vddσ=-1.8, Vddπ=1.05, Vddδ=-0.18)
set_crystal_field!(sys, 1, Diagonal([εz2, εxz, εxz, εxy, εxy]); shells=:d)
set_kanamori!(sys, 1; U, J)

# Seed a partially polarized state and iterate to self-consistency

set_mean_field!(sys, (fill(0.9, 5), fill(0.6, 5)), (1, 1, 1, 1))
mft = MeanFieldTheory(sys; electrons_per_cell=n, kT, dq=1/N, init=:system, maxiters=5000, mixing=0.3)

ρup, ρdown = only(mft.densities)
nup, ndown = real(diag(ρup)), real(diag(ρdown))
println("n↑ per orbital (z², xz, yz, xy, x²-y²): ", round.(nup; digits=2))
println("n↓ per orbital (z², xz, yz, xy, x²-y²): ", round.(ndown; digits=2))
println("Moment: ", round(sum(nup) - sum(ndown); digits=2))

# ### Mean-field bands
#
# Both spin species cross E_F: the majority bands are not completely filled.
# Narrower bands (e.g. halving all Slater-Koster integrals) instead give a
# saturated ferromagnet with five filled majority bands.

path = q_space_path(cryst, [[0, 0, 0], [1/2, 0, 0], [1/3, 1/3, 0], [0, 0, 0]], 300; labels=["Γ", "M", "K", "Γ"])
bands = dispersion(mft, path)
fig_bands = Figure(size=(500, 400))
ax = Axis(fig_bands[1, 1]; ylabel="E - μ (eV)", xticks=path.xticks, title="Mean-field bands",
          limits=(nothing, (-3, 3)))
xs = 1:length(path.qs)
for b in 1:5
    lines!(ax, xs, bands.up[b, :] .- mft.μ; color=:blue, label=(b == 1 ? "majority" : nothing))
    lines!(ax, xs, bands.down[b, :] .- mft.μ; color=:red, label=(b == 1 ? "minority" : nothing))
end
hlines!(ax, 0; color=:black, linestyle=:dash)
axislegend(ax; position=:rb)
fig_bands

# ### RPA spectrum
#
# The transverse structure factor S^{xx} + S^{yy} contains the magnon. All q
# points lie on the k-grid of the mean field (multiples of 1/N). At small q
# off the grid, discretization errors would give the soft magnon spurious
# negative weight.

function grid_path(N)
    s = N ÷ 6
    qs = vcat([[i, 0, 0] / N for i in 0:3s],                  # Γ → M
              [[3s - i, 2i, 0] / N for i in 1:s],             # M → K
              [[2s - i, 2s - i, 0] / N for i in 1:2s])        # K → Γ
    return Sunny.QPath(Sunny.Vec3.(qs), ([1, 3s + 1, 4s + 1, 6s + 1], ["Γ", "M", "K", "Γ"]))
end

rpa = RPA(mft; measure=ssf_custom((q, ssf) -> real(ssf[1, 1] + ssf[2, 2]), sys))
energies = range(0.005, 1.2, 150)
kernel = lorentzian(fwhm=0.03)
res = intensities(rpa, grid_path(N); energies, kernel)

fig = Figure(size=(500, 400))
plot_intensities!(fig[1, 1], res; colormap=:jet, title="S⁺⁻(q, ω)",saturation=0.5)
fig

# ### Magnon decay
#
# Constant-q cuts along Γ → M → K. Near Γ the magnon is a sharp peak. Around
# h = 1/3 it crosses structure in the particle-hole continuum and splits into
# several peaks. At M it is a peak again, on a continuum that carries a tail
# to high energy. Between M and K the magnon dissolves, and only a broad
# continuum remains.

qcuts = [[2, 0, 0], [6, 0, 0], [20, 0, 0], [30, 0, 0], [25, 10, 0], [20, 20, 0]] / N
labels = ["h = 1/30", "h = 1/10", "h = 1/3", "M", "midway M-K", "K"]
cuts = intensities(rpa, qcuts; energies, kernel)

fig_cuts = Figure(size=(600, 400))
ax = Axis(fig_cuts[1, 1]; xlabel="ω (eV)", ylabel="S⁺⁻ (normalized)", title="Constant-q cuts along Γ → M → K")
for i in eachindex(qcuts)
    lines!(ax, energies, cuts.data[:, i] ./ maximum(cuts.data[:, i]); label=labels[i])
end
axislegend(ax)
fig_cuts
