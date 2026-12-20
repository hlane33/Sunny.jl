# # Stoner continuum in Fe₃₋ₓGeTe₂ (Bao et al., 2022)
#
# Recreates the RPA calculation in Fig. 3(h, i) of S. Bao et al., "Neutron
# spectroscopy evidence on the dual nature of magnetic excitations in a van der
# Waals metallic ferromagnet Fe₂.₇₂GeTe₂", Phys. Rev. X 12, 011022 (2022)
# [arXiv:2202.05445](https://arxiv.org/abs/2202.05445). The model is defined in
# Supplementary Note 8.
#
# The DFT bands crossing the Fermi level are mimicked by four exchange-split
# tight-binding bands on a triangular lattice (energies in eV, measured from
# ``E_F``). The exchange splitting is built into the bands. Spin-flip
# particle-hole excitations between up and down bands form a Stoner continuum,
# which RPA enhances with a Hubbard ``U = 0.8`` eV.
#
# The paper's RPA is phenomenological: the bare susceptibility is a 2×2 matrix
# over pairs of (up band ``n``, down band ``n'``), and is dressed as ``χ = χ_0
# (I - U χ_0)^{-1}``. This differs from the microscopic Hubbard RPA of
# [`RPA`](@ref), so here we evaluate the paper's Eqs. (1)-(4) directly. Sunny
# provides the crystal, momentum path, and plotting.

using Sunny, GLMakie, LinearAlgebra

# ### Bands, Eq. (1)
#
# Triangular lattice with unit nearest-neighbor distance. In Cartesian
# coordinates, the nearest-neighbor and second-neighbor sums are ``γ_1`` and
# ``γ_2``.

cryst = Crystal(lattice_vectors(1, 1, 10, 90, 90, 120), [[0, 0, 0]])

γ1(k) = 2 * (cos(k[1]) + cos(k[1]/2 - √3*k[2]/2) + cos(k[1]/2 + √3*k[2]/2))
γ2(k) = 2 * (cos(√3*k[2]) + cos(3k[1]/2 - √3*k[2]/2) + cos(3k[1]/2 + √3*k[2]/2))

bands_up = (k -> 0.2γ1(k) - 0.088γ2(k) + 1.08,
            k -> 0.26γ1(k) - 1.24)
bands_dn = (k -> 0.2γ1(k) - 0.016γ2(k) + 0.6,
            k -> 0.2γ1(k) - 0.44)

# ### Bare and RPA susceptibilities, Eqs. (2)-(3)
#
# The infinitesimal ``i0^+`` is replaced by a broadening `η`, and the sum over
# ``𝐤`` uses an `nk × nk` grid, normalized per site. Fermi functions use a
# small temperature `kT`. The level spacing of particle-hole energies on the
# grid should be small compared to `η`.

U  = 0.8     # Hubbard interaction (eV)
η  = 0.008   # Broadening (eV)
kT = 0.005   # Temperature (eV)
nk = 300     # k-grid size

fermi(ε, kT) = 1 / (exp(ε / kT) + 1)
ks_rlu = [Sunny.Vec3(i/nk, j/nk, 0) for i in 0:nk-1 for j in 0:nk-1]
to_cart(q) = cryst.recipvecs * q

# Precompute energies on the grid for each band.
εk_up = [ε.(to_cart.(ks_rlu)) for ε in bands_up]
εk_dn = [ε.(to_cart.(ks_rlu)) for ε in bands_dn]

# Spin-flip pairs ``(n𝐤, σ) → (n', 𝐤-𝐐, σ')``, with weights ``w = f(ε_{n𝐤σ}) -
# f(ε_{n',𝐤-𝐐,σ'})`` and excitation energies ``Δ = ε_{n',𝐤-𝐐,σ'} -
# ε_{n𝐤σ}``. Eq. (3) gives ``χ_0 = -(1/N) \sum_𝐤 w / (E - Δ + iη)``.

function spin_flip_pairs(εk_from, bands_to, Q; kT)
    εkQ = [ε.(to_cart.(k - Q for k in ks_rlu)) for ε in bands_to]
    return [begin
                w = fermi.(εk_from[n], kT) .- fermi.(εkQ[n′], kT)
                Δ = εkQ[n′] .- εk_from[n]
                keep = abs.(w) .> 1e-12
                (w[keep], Δ[keep])
            end for n in 1:2, n′ in 1:2]
end

function bare_χ(pairs, E; η, N)
    return map(pairs) do (w, Δ)
        acc = zero(ComplexF64)
        @inbounds for p in eachindex(w)
            acc += w[p] / (E - Δ[p] + im*η)
        end
        -acc / N
    end
end

# Intensity of Eq. (4), ``I = (1/π) \sum_{nn'} \mathrm{Im}[χ^{↑↓}_{nn'} +
# χ^{↓↑}_{nn'}]``, with the RPA of Eq. (2) applied to each 2×2 spin-flip block.

function intensity(Q, energies; U, η, kT)
    pairs_ud = spin_flip_pairs(εk_up, bands_dn, Q; kT)
    pairs_du = spin_flip_pairs(εk_dn, bands_up, Q; kT)
    N = length(ks_rlu)
    return map(energies) do E
        χud0 = bare_χ(pairs_ud, E; η, N)
        χdu0 = bare_χ(pairs_du, E; η, N)
        χud = (I - U * χud0) \ χud0
        χdu = (I - U * χdu0) \ χdu0
        sum(imag, χud + χdu) / π
    end
end

# ### Spectra along the path of Fig. 3(h, i)
#
# The path Γ'(-1, 0) → M → Γ → K → M' → K' → Γ'(-1, -1) in RLU of the
# hexagonal cell. Energies up to 100 meV.

qs = [[-1, 0, 0], [-1/2, 0, 0], [0, 0, 0], [-1/3, -1/3, 0], [-1/2, -1/2, 0], [-2/3, -2/3, 0], [-1, -1, 0]]
labels = ["Γ'", "M", "Γ", "K", "M'", "K'", "Γ'"]
path = q_space_path(cryst, qs, 200; labels)
energies = range(0.002, 0.1, 60)

data_bare = reduce(hcat, [intensity(Q, energies; U=0, η, kT) for Q in path.qs])
data_rpa  = reduce(hcat, [intensity(Q, energies; U, η, kT) for Q in path.qs])

res_bare = Sunny.Intensities(cryst, path, collect(energies), data_bare)
res_rpa  = Sunny.Intensities(cryst, path, collect(energies), data_rpa)

# ### Plot
#
# Compare with Fig. 3(h) (without ``U``) and Fig. 3(i) (with ``U``). Column-like
# continua appear near the zone boundary, strongest near K and K', and are
# enhanced several-fold by ``U``. Energies are in eV.

fig = Figure(size=(800, 600))
plot_intensities!(fig[1, 1], res_bare; colormap=:jet, title="Bare (without U)")
plot_intensities!(fig[2, 1], res_rpa; colormap=:jet, title="RPA (U = $U eV)")
fig
