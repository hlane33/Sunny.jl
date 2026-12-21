# # Vacancies in an itinerant ferromagnet
#
# We remove one site from a 4×4 supercell of the square-lattice Hubbard
# ferromagnet of the Stoner-decay example (``t' = -0.45 t``, ``U = 3t``), a
# vacancy concentration of 1/16. We compare with the pristine system:
#
# 1. the self-consistent moments around the vacancy;
# 2. the density of states, total and projected onto single sites;
# 3. the RPA spin-wave spectrum.
#
# A vacancy in a supercell is repeated periodically, so this is an ordered
# array of vacancies. To model random vacancies, average results over several
# larger supercells with different vacancy positions.

using Sunny, GLMakie

# ### Model
#
# Couplings are set on the chemical cell and propagated by symmetry. The
# supercell is then made inhomogeneous, and [`set_vacancy_at!`](@ref) removes a
# site together with its orbitals, hoppings, and interactions.

cryst = Crystal(lattice_vectors(1, 1, 10, 90, 90, 90), [[0, 0, 0]])
t, t′, U = 1.0, -0.45, 3.0
filling, kT = 0.45, 0.05
L = 4
vacancy = (1, 1, 1, 1)

function build_system(; with_vacancy)
    sys = ElectronicSystem(cryst; dims=(L, L, 1), seed=0)
    set_hopping!(sys, t, Bond(1, 1, [1, 0, 0]))
    set_hopping!(sys, t′, Bond(1, 1, [1, 1, 0]))
    set_hubbard!(sys, U, 1)
    sys = to_inhomogeneous(sys)
    with_vacancy && set_vacancy_at!(sys, vacancy)
    ## Small polarization along +z on every occupied site
    for site in Sunny.eachsite(sys)
        with_vacancy && Tuple(site) == vacancy && continue
        set_mean_field!(sys, (0.3, 0.15), site)
    end
    return sys
end

sys0 = build_system(; with_vacancy=false)
sys1 = build_system(; with_vacancy=true)

# ### Mean fields
#
# With `filling`, electrons are counted per occupied site, so both systems have
# the same electron density on the remaining sites. The k-grid spacing `dq` is
# in RLU of the supercell: 1/32 here is 1/128 of the chemical cell.

kw = (; filling, kT, dq=1/32, init=:system, mixing=0.4, maxiters=3000)
mft0 = MeanFieldTheory(sys0; kw...)
mft1 = MeanFieldTheory(sys1; kw...)

# The pristine state is fully polarized, with moment ``n_↑ - n_↓ = 0.45`` per
# site. Around the vacancy, the moment is reduced on nearest neighbors and
# oscillates further out.

moments(mft) = [n[1] - n[2] for n in mft.mean_fields[:, :, 1, 1]]
m1 = moments(mft1)

# ### Density of states
#
# [`density_of_states`](@ref) broadens the mean-field bands. The total is per
# chemical cell. With `sites`, it is projected onto the given sites. A finer
# k-grid than the mean field's gives a smoother result.
#
# The vacancy shifts the majority band edge little, but the narrow supercell
# bands give sharp structure in the DOS. Here it is real, from the ordered
# vacancy array, not noise; disorder averaging would smear it out. The site next
# to the vacancy loses weight at the band bottom and gains it higher up, which
# is why its moment is reduced.

energies = range(-5, 3, 801)
kernel = gaussian(fwhm=0.1)
dos0 = density_of_states(mft0, energies; kernel, dq=1/64)
dos1 = density_of_states(mft1, energies; kernel, dq=1/64)
neighbor = density_of_states(mft1, energies; kernel, dq=1/64, sites=[(2, 1, 1, 1)])
far = density_of_states(mft1, energies; kernel, dq=1/64, sites=[(3, 3, 1, 1)])

begin
    fig = Figure(size=(1000, 400))
    ax = Axis(fig[1, 1]; aspect=DataAspect(), title="Moment n↑ - n↓ (vacancy at corner)",
              xticks=1:L, yticks=1:L)
    hm = heatmap!(ax, 1:L, 1:L, replace(m1, 0.0 => NaN); colormap=:viridis)
    Colorbar(fig[1, 2], hm)

    ax2 = Axis(fig[1, 3]; xlabel="Energy (t)", ylabel="DOS (states / t)", title="Total, per cell")
    lines!(ax2, energies, dos0.up; color=:gray, label="pristine ↑")
    lines!(ax2, energies, -dos0.down; color=:gray)
    lines!(ax2, energies, dos1.up; color=:red, label="vacancy ↑")
    lines!(ax2, energies, -dos1.down; color=:blue, label="vacancy ↓")
    vlines!(ax2, mft1.μ; color=:black, linestyle=:dash)
    axislegend(ax2; position=:lt)

    ax3 = Axis(fig[1, 4]; xlabel="Energy (t)", title="Majority, projected on one site")
    lines!(ax3, energies, neighbor.up; label="next to vacancy")
    lines!(ax3, energies, far.up; label="far from vacancy")
    vlines!(ax3, mft1.μ; color=:black, linestyle=:dash)
    axislegend(ax3; position=:lt)
    fig
end

# ### Spin-wave spectra
#
# The transverse structure factor ``\mathcal{S}^{xx} + \mathcal{S}^{yy}`` along
# ``(h, h, 0)``. Each ``𝐪`` must lie on the mean-field k-grid, here multiples of
# 1/128 in RLU of the chemical cell, so the path uses steps of 1/64. Runtime is
# about 7 minutes with `julia -t 8`.

qs = [[h, h, 0] for h in (1:32) ./ 64]
energies = range(0.01, 1.5, 120)
kernel = lorentzian(fwhm=0.06)
res0 = intensities(RPA(mft0; measure=ssf_custom((q, s) -> real(s[1, 1] + s[2, 2]), sys0)), qs; energies, kernel)
res1 = intensities(RPA(mft1; measure=ssf_custom((q, s) -> real(s[1, 1] + s[2, 2]), sys1)), qs; energies, kernel)

# In the cuts (solid: vacancy, dashed: pristine), the vacancies soften the
# magnon at small ``q``, reducing the spin stiffness. Near ``h = 1/4``, the
# magnon also scatters off the periodic vacancy array, and weak extra weight
# appears below the main peak. Near the zone boundary, where the magnon is
# already damped by the Stoner continuum, the change is small.

begin
    hs = [q[1] for q in qs]
    fig = Figure(size=(1000, 400))
    for (i, (res, title)) in enumerate(((res0, "Pristine"), (res1, "Vacancy 1/$(L^2)")))
        axi = Axis(fig[1, i]; xlabel="q = (h, h, 0) [RLU]", ylabel="Energy (t)", title)
        heatmap!(axi, hs, energies, res.data'; colormap=:viridis, colorrange=(0, 1))
    end
    ax = Axis(fig[1, 3]; xlabel="Energy (t)", ylabel="Intensity", title="Constant-q cuts")
    for (iq, color) in ((8, :red), (16, :green), (28, :blue))
        lines!(ax, energies, res0.data[:, iq]; color, linestyle=:dash)
        lines!(ax, energies, res1.data[:, iq]; color, label="h = $(round(hs[iq]; digits=2))")
    end
    ylims!(ax, 0, 2)
    axislegend(ax; position=:rt)
    fig
end
