# Slater-Koster two-center hoppings for s, p, and d orbitals.
#
# Real orbitals are ordered within each shell as
#   s: s
#   p: x, y, z
#   d: z² (∝ 3z² - r²), xz, yz, xy, x² - y²
# Each is identified with a real harmonic. Under a rotation R, a p orbital
# transforms like the vector (x, y, z), and a d orbital like a traceless
# symmetric matrix Q ↦ R Q Rᵀ, with the quadratic form rᵀ Q r as its harmonic.

const SK_SHELL_L = Dict(:s => 0, :p => 1, :d => 2)

const D_ORBITAL_BASIS = (Diagonal([-1.0, -1.0, 2.0]) / √6,
                         [0.0 0 1; 0 0 0; 1 0 0] / √2,
                         [0.0 0 0; 0 0 1; 0 1 0] / √2,
                         [0.0 1 0; 1 0 0; 0 0 0] / √2,
                         Diagonal([1.0, -1.0, 0.0]) / √2)

# Matrix D with ψ_a(R⁻¹ r) = Σ_b ψ_b(r) D[b, a], for the real orbitals of a shell
function shell_rotation(shell::Symbol, R)
    if shell == :s
        return ones(1, 1)
    elseif shell == :p
        return Matrix{Float64}(R)
    elseif shell == :d
        return [tr(Bi' * R * Bj * R') for Bi in D_ORBITAL_BASIS, Bj in D_ORBITAL_BASIS]
    else
        error("Unknown orbital shell `$shell`. Use :s, :p, or :d.")
    end
end

# In a frame with ẑ along the bond, each real orbital carries a definite
# angular momentum projection. Orbitals of matching label hop with the
# integral of that symmetry (σ, π, or δ); all other pairs do not hop.
const SK_BOND_FRAME_LABELS = Dict(:s => (:σ,),
                                  :p => (:πx, :πy, :σ),
                                  :d => (:σ, :πx, :πy, :δxy, :δx2y2))

function sk_symmetry(label)
    label == :σ && return :σ
    label in (:πx, :πy) && return :π
    return :δ
end

# The Slater-Koster integral V_{l₁l₂m} between shells on atoms i and j, with
# ẑ pointing from i to j. Tables list V for l₁ ≤ l₂. For l₁ > l₂, the integral
# follows from hermiticity and parity: V_{l₁l₂m} = (-1)^{l₁+l₂} V_{l₂l₁m}.
function sk_integral(params, shell1::Symbol, shell2::Symbol, sym::Symbol)
    l1, l2 = SK_SHELL_L[shell1], SK_SHELL_L[shell2]
    lo, hi = l1 <= l2 ? (shell1, shell2) : (shell2, shell1)
    sign = l1 <= l2 ? 1 : (-1)^(l1 + l2)
    name = Symbol("V", lo, hi, sym)
    return sign * get(params, name, 0.0)
end

# Matrix elements E[a, b] = ⟨i a|H|j b⟩ for orbitals of `shells1` on atom i
# and `shells2` on atom j, separated by the Cartesian vector `r` = 𝐫ⱼ - 𝐫ᵢ.
function slater_koster_matrix(shells1, shells2, r, params)
    n = normalize(Vector{Float64}(r))
    u = normalize(cross(n, abs(n[3]) < 0.9 ? [0.0, 0, 1] : [1.0, 0, 0]))
    R = hcat(u, cross(n, u), n) # Proper rotation taking ẑ to the bond direction

    blocks = map(Iterators.product(shells1, shells2)) do (sh1, sh2)
        labels1, labels2 = SK_BOND_FRAME_LABELS[sh1], SK_BOND_FRAME_LABELS[sh2]
        B = [l1 == l2 ? sk_integral(params, sh1, sh2, sk_symmetry(l1)) : 0.0 for l1 in labels1, l2 in labels2]
        shell_rotation(sh1, R) * B * shell_rotation(sh2, R)'
    end
    return reduce(vcat, [reduce(hcat, blocks[a, :]) for a in axes(blocks, 1)])
end

shell_size(shell::Symbol) = 2SK_SHELL_L[shell] + 1

# Shells of each atom from a single shell, a list of shells, or one entry per
# atom. Checks that orbital counts match the system.
function parse_shells(cryst, ints, shells)
    shells_per_atom = if shells isa Symbol
        fill([shells], natoms(cryst))
    elseif all(x -> x isa Symbol, shells)
        fill(collect(Symbol, shells), natoms(cryst))
    else
        length(shells) == natoms(cryst) || error("Provide shells for each of the $(natoms(cryst)) atoms.")
        [x isa Symbol ? [x] : collect(Symbol, x) for x in shells]
    end
    for (i, sh) in enumerate(shells_per_atom)
        for s in sh
            haskey(SK_SHELL_L, s) || error("Unknown orbital shell `$s`. Use :s, :p, or :d.")
        end
        norb = sum(shell_size, sh)
        if norb != ints[i].norb
            msg = "Shells $sh give $norb orbitals, but atom $i has $(ints[i].norb)."
            if !(shells isa Symbol) && all(x -> x isa Symbol, shells) && length(shells) == natoms(cryst)
                ## A flat list is read as all of these shells on every atom
                msg *= " A list of shells applies to every atom; for one shell per atom, use $([[x] for x in shells])."
            end
            error(msg)
        end
    end
    return shells_per_atom
end

# Block-diagonal rotation of all orbitals on an atom, for a proper or improper
# Cartesian rotation R. Under inversion, p orbitals are odd and d orbitals even.
function orbital_rotation(shells, R)
    blocks = [shell_rotation(sh, R) for sh in shells]
    n = sum(size.(blocks, 1))
    D = zeros(n, n)
    offset = 0
    for B in blocks
        r = offset .+ axes(B, 1)
        D[r, r] = B
        offset += size(B, 1)
    end
    return D
end

# Cartesian rotation of a symmetry operation given in fractional coordinates
cartesian_rotation(cryst::Crystal, s::SymOp) = cryst.latvecs * s.R / cryst.latvecs

const SK_PARAMETERS = (:Vssσ, :Vspσ, :Vppσ, :Vppπ, :Vsdσ, :Vpdσ, :Vpdπ, :Vddσ, :Vddπ, :Vddδ)

"""
    set_slater_koster!(sys::ElectronicSystem, bond::Bond; shells, Vssσ=0, Vspσ=0,
                       Vppσ=0, Vppπ=0, Vsdσ=0, Vpdσ=0, Vpdπ=0, Vddσ=0, Vddπ=0, Vddδ=0)

Sets two-center hoppings between s, p, and d orbitals in the Slater-Koster
approximation, for `bond` and all symmetry-equivalent bonds. The hopping on
each bond follows from its own direction, so the orbitals rotate correctly
under the crystal symmetries. This is unlike [`set_hopping!`](@ref), which
copies one matrix to all equivalent bonds, treating orbitals as labels.

The orbitals of each atom are specified by `shells`: one shell (`:s`, `:p`, or
`:d`), a list of shells such as `[:s, :p]`, or a vector with one such entry per
atom of the crystal. The total orbital count must match the system. Real
orbitals are ordered within each shell as

  - `:s`: ``s``
  - `:p`: ``x, y, z``
  - `:d`: ``3z² - r², xz, yz, xy, x² - y²``

The integrals `V…` follow the conventions of Slater and Koster, Phys. Rev.
**94**, 1498 (1954): they are matrix elements of the Hamiltonian, e.g.,
``⟨i, s|H|j, x⟩ = l V_{spσ}`` with ``l`` the ``x`` direction cosine of the
bond from atom ``i`` to atom ``j``. Integrals between a lower shell on ``j``
and a higher shell on ``i`` (e.g., ``d`` on ``i``, ``p`` on ``j``) follow from
parity. The hopping matrix set on each bond is ``T = -E``, consistent with the
kinetic term ``-∑ T_{ab} c^†_{ia} c_{jb}`` of `set_hopping!`.

An onsite crystal field set with [`set_onsite_potential!`](@ref) is still
copied to symmetry-equivalent atoms without rotation. For atoms with nontrivial
orbitals, either choose a crystal field invariant under the relevant symmetry
operations, or build the crystal without symmetry.

# Example
```julia
# Five d orbitals per atom on a triangular lattice, nearest-neighbor hopping
sys = ElectronicSystem(cryst; orbitals=5)
set_slater_koster!(sys, Bond(1, 1, [1, 0, 0]); shells=:d, Vddσ=-1.8, Vddπ=1.05, Vddδ=-0.18)
```
"""
function set_slater_koster!(sys::ElectronicSystem, bond::Bond; shells, params...)
    is_homogeneous(sys) || error("Use `set_hopping_at!` for an inhomogeneous system.")
    for name in keys(params)
        name in SK_PARAMETERS || error("Unknown Slater-Koster parameter `$name`. Valid names: $(join(SK_PARAMETERS, ", ")).")
    end

    # If `sys` has been reshaped, then operate first on `sys.origin`, which
    # contains full symmetry information.
    if !isnothing(sys.origin)
        set_slater_koster!(sys.origin, bond; shells, params...)
        transfer_interactions!(sys, sys.origin)
        return
    end

    cryst = sys.crystal
    validate_bond(cryst, bond)
    ints = interactions_homog(sys)

    shells_per_atom = parse_shells(cryst, ints, shells)

    if any(x -> x.bond == bond, ints[bond.i].pair)
        println("Overriding coupling for $bond.")
    end

    for i in 1:natoms(cryst)
        for bond′ in all_symmetry_related_bonds_for_atom(cryst, i, bond)
            r = global_displacement(cryst, bond′)
            E = slater_koster_matrix(shells_per_atom[bond′.i], shells_per_atom[bond′.j], r, params)
            replace_coupling!(ints[i].pair, ElectronicPairCoupling(bond′, -E))
        end
    end
    return
end

"""
    set_crystal_field!(sys::ElectronicSystem, i::Int, V; shells, frame=I)

Sets an onsite crystal-field potential for the s, p, and d orbitals of atom `i`
and all symmetry-equivalent atoms. The potential `V` is a matrix in the orbital
basis of [`set_slater_koster!`](@ref), or a pair `(V_up, V_down)` of such
matrices. It is rotated onto each equivalent atom by the symmetry operation
relating the two atoms. This is unlike [`set_onsite_potential!`](@ref), which
copies one matrix to all equivalent atoms, treating orbitals as labels.

The orbitals of each atom are specified by `shells`, as for
`set_slater_koster!`. If a local `frame` is given, `V` refers to orbitals
defined with respect to its columns, which are the local ``x``, ``y``, and
``z`` axes in global Cartesian coordinates. For example, a trigonal crystal
field along the body diagonal of an octahedron can be specified as a diagonal
matrix with `frame` columns ``(1, -1, 0)/√2``, ``(1, 1, -2)/√6``, and ``(1,
1, 1)/√3``.

The crystal field must respect the point-group symmetry of atom `i`, or an
error is thrown. For example, on a site with a ``C_3`` axis along ``z``, the d
orbitals ``(xz, yz)`` must be degenerate.

# Example
```julia
# Triangular lattice: d orbitals split into z², (xz, yz), and (xy, x²-y²)
set_crystal_field!(sys, 1, Diagonal([0.3, 0.1, 0.1, -0.2, -0.2]); shells=:d)
```
"""
function set_crystal_field!(sys::ElectronicSystem, i::Int, V; shells, frame=I)
    is_homogeneous(sys) || error("Use `set_onsite_potential_at!` for an inhomogeneous system.")

    # If `sys` has been reshaped, then operate first on `sys.origin`, which
    # contains full symmetry information.
    if !isnothing(sys.origin)
        set_crystal_field!(sys.origin, i, V; shells, frame)
        transfer_interactions!(sys, sys.origin)
        return
    end

    cryst = sys.crystal
    (1 <= i <= natoms(cryst)) || error("Atom index $i is out of range.")
    ints = interactions_homog(sys)
    shells_per_atom = parse_shells(cryst, ints, shells)
    norb = ints[i].norb

    F = Matrix{Float64}(frame * Matrix(I, 3, 3))
    (F' * F ≈ I && det(F) > 0) || error("Frame must be a proper rotation, with orthonormal columns as local axes.")
    Dframe = orbital_rotation(shells_per_atom[i], F)
    onsite = map(to_onsite_potential(V, norb)) do Vlocal
        Dframe * Vlocal * Dframe'
    end

    for s in symmetries_for_pointgroup_of_atom(cryst, i)
        D = orbital_rotation(shells_per_atom[i], cartesian_rotation(cryst, s))
        for Vσ in onsite
            if !isapprox(D * Vσ * D', Vσ; atol=1e-10)
                error("Crystal field on atom $i breaks its site symmetry $(repr(MIME("text/plain"), s)).")
            end
        end
    end

    if any(!iszero, ints[i].onsite)
        println("Overriding potential for atom $i.")
    end

    # A symmetry taking atom i to j maps orbital a of i to Σ_b D[b, a] of j,
    # so the potential on j is D V Dᵀ.
    for j in all_symmetry_related_atoms(cryst, i)
        s = first(symmetries_between_atoms(cryst, j, i))
        D = orbital_rotation(shells_per_atom[i], cartesian_rotation(cryst, s))
        ints[j].onsite = Tuple(Matrix{ComplexF64}(D * Vσ * D') for Vσ in onsite)
    end
    return
end
