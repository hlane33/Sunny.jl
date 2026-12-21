# Number of orbitals at an atom (homogeneous system) or a site
norb_at(sys::ElectronicSystem, i::Int) = interactions_homog(sys)[i].norb
function norb_at(sys::ElectronicSystem, site::Site)
    site = to_cartesian(site)
    return is_homogeneous(sys) ? interactions_homog(sys)[to_atom(site)].norb : interactions_inhomog(sys)[site].norb
end

# Convert a number or matrix to a norb × norb matrix. A number is proportional
# to the identity.
function to_orbital_matrix(x, n1, n2; hermitian=false, what="Matrix")
    M = if x isa Number
        n1 == n2 || error("A scalar $(lowercase(what)) requires equal orbital counts; provide a $n1×$n2 matrix.")
        Matrix{ComplexF64}(x * I, n1, n2)
    elseif x isa AbstractMatrix
        size(x) == (n1, n2) || error("$what must be $n1×$n2, got $(size(x, 1))×$(size(x, 2)).")
        Matrix{ComplexF64}(x)
    else
        error("$what must be a number or a matrix.")
    end
    if hermitian && !isapprox(M, M'; atol=1e-12)
        error("$what must be Hermitian.")
    end
    return M
end

# Convert a user-supplied onsite potential to spin-resolved matrices
# (V_up, V_down). A single number or matrix applies to both spins. A pair is
# interpreted as (V_up, V_down), each a number or matrix.
function to_onsite_potential(V, norb)
    if V isa Number || V isa AbstractMatrix
        M = to_orbital_matrix(V, norb, norb; hermitian=true, what="Onsite potential")
        return (M, copy(M))
    elseif length(V) == 2
        return (to_orbital_matrix(V[1], norb, norb; hermitian=true, what="Onsite potential"),
                to_orbital_matrix(V[2], norb, norb; hermitian=true, what="Onsite potential"))
    else
        error("Onsite potential must be a number, a matrix, or a pair (V_up, V_down).")
    end
end

"""
    set_onsite_potential!(sys::ElectronicSystem, V, i::Int)

Set the onsite potential for atom `i` and all symmetry-equivalent atoms. `V` is
either a single value applied to both spins, or a pair `(V_up, V_down)`. Each
value is a number (proportional to the identity in orbital space) or a
Hermitian matrix over the orbitals of the atom. For example, an orbital-diagonal
crystal field is `Diagonal([ε1, ε2])`.

The same matrix is copied to all equivalent atoms, treating orbitals as labels.
For s, p, or d orbitals that rotate under the crystal symmetries, use
[`set_crystal_field!`](@ref) instead.
"""
function set_onsite_potential!(sys::ElectronicSystem, V, i::Int)
    is_homogeneous(sys) || error("Use `set_onsite_potential_at!` for an inhomogeneous system.")
    ints = interactions_homog(sys)

    # If `sys` has been reshaped, then operate first on `sys.origin`, which
    # contains full symmetry information.
    if !isnothing(sys.origin)
        set_onsite_potential!(sys.origin, V, i)
        transfer_interactions!(sys, sys.origin)
        return
    end

    @assert isnothing(sys.origin)
    (1 <= i <= natoms(sys.crystal)) || error("Atom index $i is out of range.")

    if any(!iszero, ints[i].onsite)
        println("Overriding potential for atom $i.")
    end

    onsite = to_onsite_potential(V, ints[i].norb)

    cryst = sys.crystal
    for j in all_symmetry_related_atoms(cryst, i)
        ints[j].onsite = copy.(onsite)
    end
end

function set_onsite_potential_at!(sys::ElectronicSystem, V, site::Site)
    is_homogeneous(sys) && error("Use `to_inhomogeneous` first.")
    check_not_vacant(sys, site)

    ints = interactions_inhomog(sys)
    site = to_cartesian(site)
    ints[site].onsite = to_onsite_potential(V, ints[site].norb)
end

"""
    set_vacancy_at!(sys::ElectronicSystem, site::Site)

Remove a single [`Site`](@ref) from an inhomogeneous electronic system (see
`to_inhomogeneous`). The site loses its orbitals, so it carries no electrons and
no spin, and all hoppings to and from it are removed along with its onsite
potential and interactions. With `filling`, [`MeanFieldTheory`](@ref) counts
electrons per occupied site; `electrons_per_cell` is unaffected.

A vacancy in a supercell is repeated periodically. To model random vacancies,
average over several supercells with different vacancy configurations.
"""
function set_vacancy_at!(sys::ElectronicSystem, site::Site)
    is_homogeneous(sys) && error("Use `to_inhomogeneous` first.")
    site = to_cartesian(site)
    ints = interactions_inhomog(sys)

    # Remove this site from its neighbors' hopping lists
    for (; bond) in ints[site].pair
        site′ = bonded_site(site, bond, sys.dims)
        site′ == site && continue
        filter!(pc′ -> !(pc′.bond == reverse(bond)), ints[site′].pair)
    end

    ints[site] = ElectronicInteractions(0, zero_density(0), 0.0, 0.0, 0.0, 0.0, ElectronicPairCoupling[])
    sys.mean_fields[site] = zero_spin_density(0)
    return
end

is_vacant(sys::ElectronicSystem, site) = iszero(norb_at(sys, site))

function check_not_vacant(sys::ElectronicSystem, site)
    is_vacant(sys, site) && error("Site $(Tuple(to_cartesian(site))) is vacant.")
end

function set_hopping_at_aux!(sys::ElectronicSystem, hopping, site1::Site, site2::Site, offset)
    is_homogeneous(sys) && error("Use `to_inhomogeneous` first.")
    ints = interactions_inhomog(sys)

    site1 = to_cartesian(site1)
    site2 = to_cartesian(site2)
    check_not_vacant(sys, site1)
    check_not_vacant(sys, site2)
    bond = sites_to_internal_bond(sys, site1, site2, offset)
    T = to_orbital_matrix(hopping, ints[site1].norb, ints[site2].norb; what="Hopping")

    replace_coupling!(ints[site1].pair, ElectronicPairCoupling(bond, T))
    replace_coupling!(ints[site2].pair, ElectronicPairCoupling(reverse(bond), T'))
end

"""
    set_hopping_at!(sys::ElectronicSystem, t, site1, site2; offset=nothing)

Set the hopping `t` from `site1` to `site2` of an inhomogeneous system (see
`to_inhomogeneous`). As in [`set_hopping!`](@ref), `t` is a number or a matrix
over orbitals. The reverse hop is set to the conjugate transpose. The `offset`
selects a periodic image if ambiguous.
"""
function set_hopping_at!(sys::ElectronicSystem, hopping, site1::Site, site2::Site; offset=nothing)
    set_hopping_at_aux!(sys, hopping, site1, site2, offset)
    return
end

function set_hopping_aux!(sys::ElectronicSystem, T::Matrix{ComplexF64}, bond::Bond)
    # If `sys` has been reshaped, then operate first on `sys.origin`, which
    # contains full symmetry information.
    if !isnothing(sys.origin)
        set_hopping_aux!(sys.origin, T, bond)
        transfer_interactions!(sys, sys.origin)
        return
    end

    # Simple checks on bond indices
    cryst = sys.crystal
    validate_bond(cryst, bond)
    ints = interactions_homog(sys)
    size(T) == (ints[bond.i].norb, ints[bond.j].norb) || error("Hopping matrix must be $(ints[bond.i].norb)×$(ints[bond.j].norb).")

    # With orbitals treated as labels, a symmetry that maps `bond` to itself
    # with reversed orientation requires T = T†.
    for (_, parity) in symmetries_between_bonds(cryst, BondPos(cryst, bond), BondPos(cryst, bond))
        if !parity && !isapprox(T, T'; atol=1e-12)
            error("""Hopping matrix on $bond must be Hermitian: a symmetry of the crystal reverses
                     this bond. Orbitals are treated as labels that map to themselves under symmetry.
                     If this is not appropriate, build the crystal without symmetry (space group 1)
                     and set each bond explicitly.""")
        end
    end

    # Print a warning if an interaction already exists for bond
    if any(x -> x.bond == bond, ints[bond.i].pair)
        println("Overriding coupling for $bond.")
    end

    # Propagate by symmetry. A bond that maps to the reverse of `bond` carries T†.
    for i in 1:natoms(cryst)
        for bond′ in all_symmetry_related_bonds_for_atom(cryst, i, bond)
            _, parity = first(symmetries_between_bonds(cryst, BondPos(cryst, bond′), BondPos(cryst, bond)))
            replace_coupling!(ints[i].pair, ElectronicPairCoupling(bond′, parity ? T : Matrix(T')))
        end
    end
end

"""
    set_hopping!(sys::ElectronicSystem, t, bond::Bond)

Set the hopping on `bond` and all symmetry-equivalent bonds. The kinetic term
is ``-\\sum_{σ,ab} (t_{ab} c^†_{iaσ} c_{jbσ} + \\mathrm{h.c.})``, where atoms
`i` and `j` are those of `bond`. For one orbital per atom, `t` is a number. In
general, `t` is a matrix with rows indexing orbitals of atom `i` and columns
orbitals of atom `j`; a number denotes `t` times the identity. Call once per
inequivalent bond.

Orbitals are treated as labels that map to themselves under symmetry. Bonds
related to `bond` by symmetry receive the same matrix, or its conjugate
transpose if the orientation is reversed. This is appropriate for s-like
orbitals. For orbitals that transform nontrivially (e.g., d orbitals), use a
crystal without symmetry (space group 1) and set every bond explicitly.
"""
function set_hopping!(sys::ElectronicSystem, hopping, bond::Bond)
    is_homogeneous(sys) || error("Use `set_hopping_at!` for an inhomogeneous system.")
    ints = interactions_homog(@something sys.origin sys)
    T = to_orbital_matrix(hopping, ints[bond.i].norb, ints[bond.j].norb; what="Hopping")
    set_hopping_aux!(sys, T, bond)
    return
end

# Internal function only
function replace_coupling!(list, coupling::ElectronicPairCoupling)
    (; bond) = coupling

    # Remove existing couplings for this bond
    filter!(c -> c.bond != bond, list)

    # A coupling that is exactly zero is not stored
    iszero(coupling.hopping) && return

    # Add to the list and sort by isculled. Sorting after each insertion will
    # introduce quadratic scaling in length of `couplings`. If this becomes
    # slow, we could swap two PairCouplings instead of performing a full sort.
    push!(list, coupling)
    sort!(list, by=c->c.isculled)

    return
end

function transfer_interactions!(sys::ElectronicSystem, src::ElectronicSystem)
    new_ints = interactions_homog(sys)

    for new_i in 1:natoms(sys.crystal)
        # Find `src` interaction either through an atom index or a site index
        if is_homogeneous(src)
            i = map_atom_to_other_crystal(sys.crystal, new_i, src.crystal)
        else
            i = map_atom_to_other_system(sys.crystal, new_i, src)
        end
        src_int = src.interactions_union[i]

        # Copy onsite terms
        new_ints[new_i].norb = src_int.norb
        new_ints[new_i].onsite = copy.(src_int.onsite)
        new_ints[new_i].U = src_int.U
        new_ints[new_i].Up = src_int.Up
        new_ints[new_i].J = src_int.J
        new_ints[new_i].Jp = src_int.Jp

        # Copy pair couplings
        new_pc = ElectronicPairCoupling[]
        for pc in src_int.pair
            new_bond = map_bond_to_other_crystal(src.crystal, pc.bond, sys.crystal, new_i)
            push!(new_pc, ElectronicPairCoupling(new_bond, pc.hopping))
        end
        new_pc = sort!(new_pc, by=c->c.isculled)
        new_ints[new_i].pair = new_pc
    end
end


# Creates a copy of the Vector of PairCouplings. This is useful when cloning a
# system; mutable updates to one clone should not affect the other.
function clone_interactions(int::ElectronicInteractions)
    (; norb, onsite, U, Up, J, Jp, pair) = int
    return ElectronicInteractions(norb, copy.(onsite), U, Up, J, Jp, copy(pair))
end

# Set onsite interaction parameters for atom `i` and all symmetry-equivalent atoms
function set_onsite_interaction_aux!(sys::ElectronicSystem, i::Int, name, params)
    is_homogeneous(sys) || error("Use `$(name)_at!` for an inhomogeneous system.")

    # If `sys` has been reshaped, then operate first on `sys.origin`, which
    # contains full symmetry information.
    if !isnothing(sys.origin)
        set_onsite_interaction_aux!(sys.origin, i, name, params)
        transfer_interactions!(sys, sys.origin)
        return
    end

    ints = interactions_homog(sys)
    (1 <= i <= natoms(sys.crystal)) || error("Atom index $i is out of range.")
    for j in all_symmetry_related_atoms(sys.crystal, i)
        for (field, val) in pairs(params)
            setfield!(ints[j], field, Float64(val))
        end
    end
end

"""
    set_hubbard!(sys::ElectronicSystem, U, i::Int)

Set the intra-orbital Hubbard repulsion ``U \\sum_a n_{ia↑} n_{ia↓}`` for atom
`i` and all symmetry-equivalent atoms. For multiple orbitals, see also
[`set_kanamori!`](@ref).
"""
function set_hubbard!(sys::ElectronicSystem, U::Real, i::Int)
    set_onsite_interaction_aux!(sys, i, "set_hubbard", (; U))
end

function set_hubbard_at!(sys::ElectronicSystem, U::Real, site::Site)
    is_homogeneous(sys) && error("Use `to_inhomogeneous` first.")
    check_not_vacant(sys, site)
    interactions_inhomog(sys)[to_cartesian(site)].U = U
end

"""
    set_kanamori!(sys::ElectronicSystem, i::Int; U, J, Up=U-2J, Jp=J)

Set the Kanamori interaction on atom `i` and all symmetry-equivalent atoms,

```math
H = U \\sum_a n_{a↑} n_{a↓} + U' \\sum_{a≠b} n_{a↑} n_{b↓}
  + (U'-J) \\sum_{a<b,σ} n_{aσ} n_{bσ}
  - J \\sum_{a≠b} c^†_{a↑} c_{a↓} c^†_{b↓} c_{b↑}
  + J' \\sum_{a≠b} c^†_{a↑} c^†_{a↓} c_{b↓} c_{b↑}.
```

The defaults ``U' = U - 2J`` and ``J' = J`` make the interaction invariant
under spin and orbital rotations. With one orbital only `U` contributes.
"""
function set_kanamori!(sys::ElectronicSystem, i::Int; U, J, Up=U-2J, Jp=J)
    set_onsite_interaction_aux!(sys, i, "set_kanamori", (; U, Up, J, Jp))
end

function set_kanamori_at!(sys::ElectronicSystem, site::Site; U, J, Up=U-2J, Jp=J)
    is_homogeneous(sys) && error("Use `to_inhomogeneous` first.")
    check_not_vacant(sys, site)
    int = interactions_inhomog(sys)[to_cartesian(site)]
    int.U, int.Up, int.J, int.Jp = U, Up, J, Jp
    return
end

# Spin-orbital index for orbital a and spin s (1 = up, 2 = down)
spin_orbital(a, s, norb) = a + (s - 1) * norb

# Interaction tensor V for H = ½ Σ V[α,β,γ,δ] c†_α c†_β c_δ c_γ over the 2norb
# spin-orbitals of one atom, for the Kanamori Hamiltonian of `set_kanamori!`.
function kanamori_tensor(norb, U, Up, J, Jp)
    n = 2norb
    V = zeros(n, n, n, n)
    so(a, s) = spin_orbital(a, s, norb)
    # Add the operator g c†_α c†_β c_δ c_γ, keeping V[α,β,γ,δ] = V[β,α,δ,γ]
    add!(α, β, γ, δ, g) = (V[α, β, γ, δ] += g; V[β, α, δ, γ] += g)
    # Add g n_x n_y for x ≠ y. Note n_x n_y = c†_x c†_y c_y c_x.
    dens!(x, y, g) = add!(x, y, x, y, g)

    for a in 1:norb
        dens!(so(a, 1), so(a, 2), U)
        for b in 1:norb
            a == b && continue
            dens!(so(a, 1), so(b, 2), Up)
            if a < b
                dens!(so(a, 1), so(b, 1), Up - J)
                dens!(so(a, 2), so(b, 2), Up - J)
            end
            # Spin flip: -J c†_{a↑} c_{a↓} c†_{b↓} c_{b↑} = J c†_{a↑} c†_{b↓} c_{a↓} c_{b↑}
            add!(so(a, 1), so(b, 2), so(b, 1), so(a, 2), J)
            # Pair hopping: J′ c†_{a↑} c†_{a↓} c_{b↓} c_{b↑}
            add!(so(a, 1), so(a, 2), so(b, 1), so(b, 2), Jp)
        end
    end
    return V
end

# Antisymmetrized vertex W[α,β,γ,δ] = V[α,β,γ,δ] - V[α,β,δ,γ]. The Hartree-Fock
# potential is Σ[α,γ] = Σ_βδ W[α,β,γ,δ] ⟨c†_β c_δ⟩.
function hartree_fock_vertex(int::ElectronicInteractions)
    V = kanamori_tensor(int.norb, int.U, int.Up, int.J, int.Jp)
    return V - permutedims(V, (1, 2, 4, 3))
end
