# 2D Frame FEA — Theory and Implementation Guide

A complete derivation of the plane-frame finite element: axial (bar) stiffness combined
with Euler–Bernoulli bending, assembled, solved, and post-processed into deflected shapes
and N/V/M diagrams.

This document contains **no code**. It contains the maths, stated precisely enough to
implement directly, plus the algorithm structure, the sign conventions, and a set of
benchmarks with verified numbers so you can check each stage as you build it.

---

## 0. Conventions — fix these first

Almost every bug in a frame FEA code is a convention bug. These are used consistently
throughout; deviate anywhere and the rest stops matching.

| Item | Convention |
|---|---|
| Global axes | `x` to the right, `y` up |
| Rotation | `θ` positive counter-clockwise, **in radians** |
| Node DOF | `[u, v, θ]` — node `n` owns global DOFs `3n`, `3n+1`, `3n+2` |
| Element local axes | `x̄` runs from node `i` to node `j`; `ȳ` is `x̄` rotated +90° CCW |
| Local DOF order | `[u₁, v₁, θ₁, u₂, v₂, θ₂]` (indices 0–5) |
| Axial force | positive in **tension** |
| Bending moment | positive **sagging** |
| Units | pick one system and never mix. This document uses N, m, Pa |

A note on units: with N/m/Pa you get `E = 210e9`, `I ~ 1e-5`, displacements in metres.
With kN/mm/MPa you get `E = 210`, `I ~ 1e7`, displacements in mm. Both are fine. Mixing
them is the single most common source of answers wrong by 10³ or 10⁶.

---

## 1. The model and its assumptions

A plane frame is a set of straight prismatic members rigidly connected at nodes. Each
member carries **three** actions: axial force, shear force, and bending moment. Each node
therefore needs three degrees of freedom, and each two-node element has six.

The element is built by **superposing two independent 1D theories**:

1. **A bar** — carries axial load, deforms along `x̄` only.
2. **An Euler–Bernoulli beam** — carries transverse load and moment, deforms in `ȳ` and `θ`.

### Why superposition is legitimate

In the *local* frame, the axial displacement field `u(x̄)` and the transverse field `v(x̄)`
are kinematically independent, and the strain energy separates cleanly:

```
U = ½ ∫ EA (u')² dx̄  +  ½ ∫ EI (v'')² dx̄
```

There is no cross term. So the 6×6 local stiffness matrix is block-diagonal in the sense
that axial DOFs never couple to bending DOFs. This is **only true in local coordinates** —
once you rotate to global axes the matrix fills in, because a global `x` displacement of an
inclined member produces both axial stretching *and* transverse bending.

That single fact is the reason the element must be formed locally and then transformed,
rather than written directly in global axes.

### Assumptions being made

- **Euler–Bernoulli kinematics**: plane sections remain plane *and normal to the neutral
  axis*. Shear deformation is neglected. Valid for slender members, roughly `L/h ≳ 10`.
  For deep/stubby members you would need Timoshenko theory (§14).
- **Small displacements and small rotations**: geometry is not updated, `sin θ ≈ θ`.
  Equilibrium is written on the undeformed shape, so buckling and P-Δ effects are absent.
- **Linear elastic material**, constant `E`.
- **Prismatic members**: `A` and `I` constant along each element.

---

## 2. Axial stiffness (the bar)

Take axial displacement to vary linearly along the element — which is exact when no
distributed axial load acts, since equilibrium gives `EA u'' = 0`.

With `ξ = x̄/L`:

```
u(ξ) = N_a d_a ,    N_a = [1−ξ,  ξ] ,    d_a = [u₁, u₂]ᵀ
```

Strain is `ε = du/dx̄`. Since `d/dx̄ = (1/L) d/dξ`:

```
B_a = dN_a/dx̄ = [−1/L,  1/L]
```

Strain energy `U = ½ ∫₀ᴸ EA ε² dx̄` gives the stiffness by `k = ∫ B_aᵀ EA B_a dx̄`:

```
k_a = EA · L · (1/L²) [[ 1, −1],
                       [−1,  1]]

    = (EA/L) [[ 1, −1],
              [−1,  1]]
```

This 2×2 block sits on **local DOFs 0 and 3** (`u₁` and `u₂`).

Sanity check: a bar fixed at one end, pulled with `F` at the other, gives
`u = FL/EA` — Hooke's law for a rod. Correct.

---

## 3. Euler–Bernoulli bending

### Choosing the shape functions

The governing equation for a beam with no distributed load is `EI v'''' = 0`, so the exact
displaced shape is a **cubic**. A cubic has four constants, and the element has exactly four
bending DOFs — `v₁, θ₁, v₂, θ₂`. This is not a coincidence, and it is why the beam element
is *exact* (not approximate) for point loads applied at nodes.

Write `v(ξ)` as a cubic and impose the four conditions

```
v(0) = v₁ ,   v'(0) = θ₁ ,   v(1) = v₂ ,   v'(1) = θ₂
```

(with `v' = dv/dx̄ = (1/L)dv/dξ`). Solving gives the **Hermite cubic shape functions**:

```
N₁ = 1 − 3ξ² + 2ξ³            N₂ = L(ξ − 2ξ² + ξ³)
N₃ = 3ξ² − 2ξ³                N₄ = L(−ξ² + ξ³)
```

so that `v(ξ) = N₁v₁ + N₂θ₁ + N₃v₂ + N₄θ₂`.

Read them physically: `N₁` is the shape when you push end 1 sideways by 1 holding
everything else at zero; `N₂` is the shape when you rotate end 1 by 1 radian; and so on.
Each is 1 for its own DOF and 0 for the other three. The `L` factors in `N₂` and `N₄` are
there because those DOFs are rotations, not displacements — they carry different units.

### Forming the stiffness matrix

Curvature is `κ = v''`, and bending strain energy is `U = ½∫EI(v'')² dx̄`. Define

```
B = d²N/dx̄² = (1/L²) d²N/dξ²
```

Differentiating twice:

```
B = [ (−6 + 12ξ)/L² ,  (−4 + 6ξ)/L ,  (6 − 12ξ)/L² ,  (−2 + 6ξ)/L ]
```

Then `k_b = ∫₀ᴸ Bᵀ EI B dx̄ = EI·L ∫₀¹ Bᵀ B dξ`.

Working the first entry as an example:

```
k₁₁ = EI·L ∫₀¹ (−6+12ξ)²/L⁴ dξ
    = (EI/L³) ∫₀¹ (36 − 144ξ + 144ξ²) dξ
    = (EI/L³)(36 − 72 + 48)  =  12EI/L³      ✓
```

and the (1,2) entry:

```
k₁₂ = EI·L ∫₀¹ (−6+12ξ)(−4+6ξ)/L³ dξ
    = (EI/L²) ∫₀¹ (24 − 84ξ + 72ξ²) dξ
    = (EI/L²)(24 − 42 + 24)  =  6EI/L²       ✓
```

Completing all sixteen integrals:

```
                  ⎡  12    6L   −12    6L  ⎤
k_b = (EI/L³) ·   ⎢  6L   4L²   −6L   2L²  ⎥
                  ⎢ −12   −6L    12   −6L  ⎥
                  ⎣  6L   2L²   −6L   4L²  ⎦
```

on **local DOFs 1, 2, 4, 5** (`v₁, θ₁, v₂, θ₂`).

Every column is a set of end forces in equilibrium — check column 1: forces `12` and `−12`
sum to zero, and moments `6L + 6L` balance the couple from the `12` force pair acting over
`L`. If a column of your matrix doesn't self-equilibrate, you've made an algebra slip.

---

## 4. The assembled 6×6 local matrix

Scattering both blocks into their DOF positions:

```
        ⎡  EA/L      0        0     −EA/L     0        0    ⎤
        ⎢   0     12EI/L³  6EI/L²     0    −12EI/L³  6EI/L² ⎥
k_loc = ⎢   0      6EI/L²  4EI/L      0     −6EI/L²  2EI/L  ⎥
        ⎢ −EA/L      0        0      EA/L     0        0    ⎥
        ⎢   0    −12EI/L³ −6EI/L²     0     12EI/L³ −6EI/L² ⎥
        ⎣   0      6EI/L²  2EI/L      0     −6EI/L²  4EI/L  ⎦
```

Note the zeros in rows/columns 0 and 3 against the bending DOFs — that is the decoupling of
§1 made visible. It is a useful debugging check: if your local matrix has a nonzero where
this one has a zero, the scatter indices are wrong.

**Conditioning aside.** For a typical steel member, `EA/L ~ 10⁸` while `EI/L³ ~ 10⁴` — four
or more orders of magnitude apart. The matrix is therefore poorly scaled, but float64 has
~16 significant digits so this is harmless in practice. It only becomes a real problem for
extremely slender members or if you later add near-rigid links.

---

## 5. Transformation to global axes

For an element from node `i` at `(xᵢ, yᵢ)` to node `j` at `(xⱼ, yⱼ)`:

```
dx = xⱼ − xᵢ ,   dy = yⱼ − yᵢ ,   L = √(dx² + dy²) ,   c = dx/L ,   s = dy/L
```

A single node's DOF triple rotates from global to local as:

```
      ⎡  c   s   0 ⎤
R  =  ⎢ −s   c   0 ⎥
      ⎣  0   0   1 ⎦
```

The third row/column is untouched because `θ` is a rotation about the `z` axis, which is
perpendicular to the plane and therefore **the same in both frames**. Only the in-plane
translations mix.

The element transformation is block diagonal over the two nodes:

```
T = ⎡ R  0 ⎤        (6×6)
    ⎣ 0  R ⎦
```

with

```
d_local = T · d_global          k_global = Tᵀ · k_local · T
```

### How to remember which way round T goes

The rows of `R` are the **local basis vectors expressed in global components**: the first
row `(c, s)` *is* the unit vector along `x̄`. So `R · d_global` projects a global vector onto
the local axes — it maps global → local. That fixes `d_local = T d_global`.

The stiffness transformation then follows from energy, which is frame-invariant:

```
U = ½ d_locᵀ k_loc d_loc = ½ (T d_glob)ᵀ k_loc (T d_glob) = ½ d_globᵀ (Tᵀ k_loc T) d_glob
```

Since `T` is orthogonal, `T⁻¹ = Tᵀ`, so getting it backwards produces a matrix that is
still symmetric and still plausible-looking — it just gives wrong answers for any member
that isn't horizontal. **A horizontal member has `c=1, s=0`, making `T` the identity, so
this bug is invisible on a simple beam test.** Always include an inclined or vertical member
in your test cases.

Forces transform the same way: `f_global = Tᵀ f_local`.

---

## 6. Assembly

The global stiffness `K` is `3N × 3N` for `N` nodes. Before anything can be added into it
you need to know which of its rows and columns a given element belongs to — and that is the
whole job of this one line:

```
dofs = [3i, 3i+1, 3i+2, 3j, 3j+1, 3j+2]
```

Read it as a dictionary between the **two numbering systems that exist at the same time**.
The element matrix is written in *local* numbering, 0–5, in the order fixed in §0. `K` is
indexed in *global* numbering, 0 to `3N−1`, spanning the entire structure. This list is the
translation: **`dofs[k]` is the global DOF that local DOF `k` corresponds to.**

### Where the 3n comes from

Every node owns exactly three consecutive global DOFs, blocked together in node order.
Nothing more sophisticated is happening:

| Node | `u` | `v` | `θ` |
|---|---:|---:|---:|
| 0 | 0 | 1 | 2 |
| 1 | 3 | 4 | 5 |
| 2 | 6 | 7 | 8 |
| 3 | 9 | 10 | 11 |
| `n` | `3n` | `3n+1` | `3n+2` |

`3n` is three *times* `n` — it skips over the `n` nodes already numbered, three DOFs each,
to find where node `n`'s block starts. The offsets `0, 1, 2` then pick `u`, `v`, `θ` within
that block. This is exactly the row-major flattening of an `(N, 3)` array, which is why §12
can promise that `.ravel()` lines up with no index arithmetic anywhere.

### i and j are node numbers

They are the two node indices this element connects, read straight out of the connectivity
table — not loop counters, and *not* the element's own number, which never appears in the
expression at all. An element joining node 2 to node 5 has `dofs = [6, 7, 8, 15, 16, 17]`
whether it is element 0 or element 40. Only the nodes it touches matter.

### The order is not arbitrary

The list has to line up with the local DOF order position for position. Entry 0 is `3i`
because local DOF 0 is `u` at node `i`; entry 4 is `3j+1` because local DOF 4 is `v` at node
`j`. Build the list in some other order — all the `u`s first, say — and `k_local` has to be
permuted to match, or the matrix is scrambled in a way that still solves and still returns
plausible-looking numbers.

### Why it is called a scatter

The six global DOFs come as two runs of three, and those runs sit next to each other only
when `j = i + 1`. In general they are far apart, so the 6×6 element matrix does **not** land
in `K` as one contiguous block — it splits into four 3×3 blocks that land in four separate
places. For an element joining node 1 to node 3 of a four-node structure,
`dofs = [3,4,5, 9,10,11]`, and the blocks land at:

```
rows 3–5  × cols 3–5     node i's own stiffness
rows 3–5  × cols 9–11    coupling, i → j
rows 9–11 × cols 3–5     coupling, j → i
rows 9–11 × cols 9–11    node j's own stiffness
```

The two diagonal blocks are each node's own stiffness; the two off-diagonal blocks are the
coupling between the element's ends, and they are what tie the structure together into one
system rather than a pile of independent nodes. Every other entry of `K` is untouched by
this element — which is also why `K` is sparse and banded for large models.

Then **scatter-add** into those rows and columns — `K[dofs, dofs] += k_global`, done with
`numpy.ix_` for the outer-product indexing. Plain `K[dofs, dofs]` takes the six *diagonal*
entries rather than the 6×6 submatrix: a silent and thoroughly confusing failure, since it
neither errors nor obviously misbehaves until the answers come out wrong.

**Add, don't assign.** Two elements meeting at a shared node produce index lists that
**overlap in three entries**. That overlap is precisely where `+=` earns its keep — it is
how the stiffness of several members superposes at a joint. An assignment would keep only
the last element's contribution and quietly discard the rest.

The same list does the reverse job in §9: `d_global[dofs]` *gathers* the element's six
displacements back out of the solved global vector. Scatter going in, gather coming out —
one map, used in both directions.

### Properties of the assembled K

- **Symmetric** — because each `k_local` is symmetric and `Tᵀ k T` preserves that. Assert it.
- **Singular** before boundary conditions, with exactly **3 zero eigenvalues** corresponding
  to the rigid-body modes of the whole structure: translate in `x`, translate in `y`, and
  rotate about the origin. The rotation mode is the vector with `[−y, x, 1]` at each node.
  Multiplying `K` by any of these three gives exactly zero — a strong test that assembly
  and transformation are both correct.
- **Banded/sparse** for large models. Irrelevant at this scale; dense numpy is fine.

---

## 7. Distributed loads

This is where sign errors breed. Take it slowly.

A load spread along a member cannot be applied to a DOF directly, because DOFs live only at
nodes. It must be converted into an equivalent set of nodal forces and moments. The
**consistent** conversion — the one that follows from the same virtual-work principle as the
stiffness matrix, and therefore preserves the method's accuracy — is:

```
f_equiv = ∫₀ᴸ Nᵀ w(x̄) dx̄
```

For a **uniform** transverse load `w` (force per unit length, acting along local `+ȳ`), the
four integrals are:

```
∫N₁ dx̄ = L∫₀¹(1 − 3ξ² + 2ξ³)dξ = L(1 − 1 + ½)      = L/2
∫N₂ dx̄ = L²∫₀¹(ξ − 2ξ² + ξ³)dξ = L²(½ − ⅔ + ¼)     = L²/12
∫N₃ dx̄ = L∫₀¹(3ξ² − 2ξ³)dξ     = L(1 − ½)          = L/2
∫N₄ dx̄ = L²∫₀¹(−ξ² + ξ³)dξ     = L²(−⅓ + ¼)        = −L²/12
```

giving, in the full 6-vector:

```
f_equiv = w · [ 0,  L/2,  L²/12,  0,  L/2,  −L²/12 ]        (local axes)
```

and for a uniform **axial** load `p` per unit length along `x̄`:

```
f_equiv = p · [ L/2,  0,  0,  L/2,  0,  0 ]
```

### The fixed-end-force trap

Standard structural tables list **fixed-end moments**: for a UDL they give `wL²/12` at one
end and `−wL²/12` at the other, which are the *reactions the clamped supports exert on the
beam*. The consistent load vector above is the **negative** of that — it is the load applied
*to the structure*.

The two differ by a sign throughout. This document uses `f_equiv` — the applied load vector,
the thing that goes on the right-hand side — everywhere, and never uses fixed-end-force
tables. If you cross-reference a textbook, check which one it is tabulating.

### The global system

```
K d = F_nodal + Σ_elements Tᵀ f_equiv
```

Note the `Tᵀ`: `f_equiv` is derived in local axes and must be rotated to global before
assembly, exactly like the stiffness.

### A property worth knowing

With the *consistent* load vector, the computed **nodal displacements are exact** even with
a single element under UDL — you will reproduce `5wL⁴/384EI` at midspan of a simply
supported beam with two elements, to machine precision. What is *not* exact is the
displaced shape *between* nodes, and (see §10) the internal moment distribution recovered
from the shape functions. Mesh refinement improves those; it cannot improve the nodal
values, which are already exact.

---

## 8. Boundary conditions and solving

Partition the DOFs into **free** (`f`) and **constrained** (`c`) sets. In block form:

```
⎡ K_ff  K_fc ⎤ ⎡ d_f ⎤   ⎡ F_f ⎤
⎢            ⎥ ⎢     ⎥ = ⎢     ⎥
⎣ K_cf  K_cc ⎦ ⎣ d_c ⎦   ⎣ F_c ⎦
```

The top row gives the displacements, the bottom row the reactions:

```
K_ff d_f = F_f − K_fc d_c

R = K_cf d_f + K_cc d_c − F_c
```

For ordinary rigid supports `d_c = 0` and the coupling term vanishes, leaving
`K_ff d_f = F_f`. The `K_fc d_c` term is what lets you impose **prescribed support
settlements** — set the constrained displacement to a nonzero value and the term becomes a
real load on the free DOFs.

In practice: build a boolean mask over all `3N` DOFs, extract the free index list, solve the
reduced system with `numpy.linalg.solve`, then scatter `d_f` back into a full-length
displacement vector. Reactions are cleanest computed afterwards as `R = K d − F` evaluated
at the constrained rows — this uses the *full* assembled `K` and needs no extra partitioning.

**Prefer partitioning over the penalty method** (adding a huge number to the diagonal). The
partition is exact, gives reactions for free, and cannot introduce conditioning problems.

### Support types

| Support | Constrain |
|---|---|
| Fixed / encastré | `u`, `v`, `θ` |
| Pinned | `u`, `v` |
| Roller (horizontal surface) | `v` |
| Roller (vertical surface) | `u` |
| Guided / sliding | `v`, `θ` |

### When the solve fails

A singular `K_ff` means the structure is a **mechanism** — insufficiently restrained, or
containing a part that can move freely. `numpy.linalg.solve` raises `LinAlgError`, but often
it will instead return garbage with a warning-free near-singular matrix. Check
`numpy.linalg.cond(K_ff)`: values above ~1e12 mean trouble. Common causes are forgetting to
restrain a support DOF, or a node left unconnected to any element (whose three rows are then
entirely zero).

---

## 9. Recovering internal forces

Displacements are rarely the answer you actually want. Internal forces come next.

For each element: rotate the global displacements of its two nodes into local axes, then

```
d_local = T · d_global[dofs]

s = k_local · d_local − f_equiv,local
```

**`s` is the vector of end forces applied by the nodes onto the element**, in local axes,
ordered `[N₁, V₁, M₁, N₂, V₂, M₂]` in the DOF sense.

The `− f_equiv` term is essential and frequently forgotten. Without it, `k·d` alone gives the
end forces of an element that was never loaded, and every member carrying a UDL gets a wrong
bending moment diagram.

### Distributions along the element

Cut a free body from the start of the element to a station `x̄` and impose equilibrium.
Taking moments about the cut (with the moment arm of `s[1]` being `−x̄`, since that force
acts at the *left* of the cut):

```
N(x̄) = −s[0] − p·x̄                      (tension positive)

V(x̄) = s[1] + w·x̄                       (= dM/dx̄)

M(x̄) = −s[2] + s[1]·x̄ + w·x̄²/2          (sagging positive)
```

For a general `w(x̄)` the last term is `∫₀^x̄ w(ζ)(x̄ − ζ) dζ`; for uniform `w` that is
`w x̄²/2`.

### A note on `p` — outside the implemented scope

`p` is the **axial** distributed load, force per unit length acting *along* `x̄`, the
companion to the transverse `w`. Its sources are the axial component of self-weight in a
column, skin friction down a pile, or centrifugal load on a rotating member.

**The scope implemented here sets `p = 0` everywhere.** The element carries a transverse
UDL only, so `N(x̄) = −s[0]` is *constant* along the element — correct, since nothing is
applied along the axis to make it vary. Equivalently `s[3] = −s[0]`, which is a cheap
per-element equilibrium assertion. Every benchmark in §13 has `p = 0`.

To add axial distributed loads later, four things change:

1. an `axial_load_vector(p, L)` returning `p·[L/2, 0, 0, L/2, 0, 0]` (§7);
2. a `p` field on the element, alongside `w`;
3. the element's equivalent load vector becomes the sum of the transverse and axial ones;
4. `internal_force_distribution` takes `p` and the `−p·x̄` term above becomes live.

Nothing in the stiffness matrix, the transformation or the assembly is affected. The check
is a vertical cantilever column under self-weight `q = ρAg`: with `p = −q`, the axial force
must run linearly from `−qH` at the base (compression, equal to the total weight) to
exactly zero at the free top.

### Verifying the signs

These have been checked numerically against closed-form solutions:

- **Cantilever, downward tip load `P`, fixed at the left**: `s = [0, P, PL, 0, −P, 0]`,
  giving `M(0) = −PL` (hogging at the root, correctly negative) and `M(L) = 0` at the free
  tip. Both correct.
- **Simply supported, UDL `w` downward**: `s[2] = 0` at the pin, `s[1] = |w|L/2`, so
  `M(L/2) = |w|L²/8` — positive, i.e. sagging. Correct.

If your cantilever gives a nonzero moment at the free end, or a moment that *grows* toward
the tip, you have a sign flipped in the moment-arm term.

---

## 10. The Hermite-vs-equilibrium subtlety

There are two ways to get the bending moment along an element, and **they do not agree**.

1. **From the shape functions**: `M(x̄) = EI · v''(x̄) = EI · B · d_local`. Since `v` is a
   cubic, `v''` is **linear** — this always gives a straight-line moment diagram.
2. **From equilibrium**: the expression in §9, which includes the `w x̄²/2` term and is
   therefore **parabolic** under a UDL.

The second is correct. The first is an artefact of the finite element approximation: the
cubic displacement field cannot represent the quartic true shape of a UDL-loaded member, so
its second derivative misses the parabolic content.

This is not a small discrepancy. On the worked portal frame of §13, sampling the loaded beam
at five stations:

| `x̄` (m) | `M` equilibrium (N·m) | `M` from `EI·v''` (N·m) |
|---:|---:|---:|
| 0.0 | −998.7 | 11001.3 |
| 1.5 | 8501.6 | 7001.6 |
| 3.0 | 9001.9 | 3001.9 |
| 4.5 | 502.2 | −997.8 |
| 6.0 | −16997.5 | −4997.5 |

The `EI·v''` column is exactly linear (slope −2666.7 per metre) and wrong by up to 12 kN·m.
The two differ by precisely the fixed-end parabola.

**Rule**: use the §9 equilibrium expressions for shear and moment diagrams. Reserve the
shape functions for interpolating the *deflected shape*, where they are the right tool.

(Mesh refinement makes the linear approximation converge to the parabola, which is why this
error is easy to miss — it shrinks as you add elements. But there is no reason to accept it
at all, since the equilibrium expression is exact and no harder to compute.)

---

## 11. Plotting

Four figures are worth producing: deflected shape, axial force, shear force, bending moment.

### Deflected shape

Plotting straight lines between displaced nodes is wrong-looking and wastes the rotational
DOFs you solved for. Instead, interpolate within each element:

1. Sample `ξ` at ~30 stations from 0 to 1.
2. Axial: `u(ξ) = (1−ξ)u₁ + ξu₂` from the local displacements.
3. Transverse: `v(ξ) = N₁v₁ + N₂θ₁ + N₃v₂ + N₄θ₂` using the Hermite functions of §3, with
   the *local* nodal values.
4. Map each sampled point back to global:

```
X = x_node + ξ·L·c + scale·(c·u − s·v)
Y = y_node + ξ·L·s + scale·(s·u + c·v)
```

   — the first two terms walk along the undeformed member, the third applies the
   (magnified) displacement rotated back into global axes.

**Scale factor**: displacements are typically millimetres on a structure metres across, so
plot them magnified. Choose `scale` so the peak displacement is ~5–10% of the model's
diagonal extent, and always annotate the figure with the value used. Never apply the scale
to `θ` when computing `v(ξ)` — the rotations enter the interpolation as true radians;
the magnification belongs only on the final plotted offset.

Overlay the undeformed geometry as a light dashed line, and call `set_aspect('equal')` — on
a default axis a frame will be stretched and the deflected shape will mislead you.

### N, V, M diagrams

For each element, sample the §9 expressions along `x̄`, then plot each value as an offset
**perpendicular** to the member:

1. Unit normal to the member is `n = (−s, c)`.
2. For a value `q(x̄)`, the plotted point is
   `base_point(x̄) + n · q(x̄) · diagram_scale`.
3. Draw the member line, draw the sampled curve, and fill the region between them — a
   filled polygon reads far better than a bare line.
4. Use one `diagram_scale` across all members of a figure, derived from the global maximum
   of `|q|`, or members won't be comparable.

Annotate the peak value and the end values on each member. For bending moments, the civil
engineering convention is to plot on the **tension side** (i.e. sagging plotted below the
member); the structural/mechanical convention plots positive up. Either is fine — label
which you chose.

Mark supports with their conventional symbols (triangle for pin, triangle-on-rollers for
roller, hatching for fixed) and draw applied loads as arrows.

---

## 12. Suggested data structures

Shapes only — the design is yours.

| Quantity | Shape | Notes |
|---|---|---|
| `nodes` | `(N, 2)` float | x, y coordinates |
| `elements` | `(M, 2)` int | node indices `i, j` |
| section properties | `(M,)` each, or a lookup table | `E`, `A`, `I` per element |
| `supports` | `(N, 3)` bool | True = constrained |
| `prescribed` | `(N, 3)` float | support displacements, usually zero |
| `nodal_loads` | `(N, 3)` float | `Fx, Fy, Mz` per node |
| `element_loads` | list of `(elem, w)` | local-`ȳ` UDL intensity |

Flatten the `(N,3)` arrays with `.ravel()` to get vectors in the global DOF ordering — the
`3n + k` layout means a C-order flatten lines up exactly, with no index arithmetic.

Suggested build order, testing at each stage against §13:

```
axial-only bar → add bending → transformation → assembly →
BCs & solve → nodal loads → distributed loads → force recovery → plots
```

Resist writing all of it before running any of it. The transformation and the sign
conventions are where the time goes, and both are much easier to isolate early.

---

## 13. Verification benchmarks

All of these have been run and confirmed. Match them before trusting the code on anything new.

### Closed-form cases

| Case | Quantity | Expected |
|---|---|---|
| Cantilever, tip load `P` | tip deflection | `PL³/3EI` — **exact with one element** |
| Cantilever, tip load `P` | tip rotation | `PL²/2EI` — exact |
| Cantilever, tip load `P` | moment at root / tip | `−PL` / `0` |
| Simply supported, UDL `w` | midspan deflection | `5wL⁴/384EI` — exact at nodes |
| Simply supported, UDL `w` | midspan moment | `+wL²/8` (sagging) |
| Simply supported, central `P` | midspan deflection | `PL³/48EI` |
| Propped cantilever, UDL `w` | fixed-end moment | `wL²/8` |

With `E = 210 GPa`, `I = 8×10⁻⁶ m⁴`, `A = 0.01 m²`, `L = 3 m`, `P = 1 kN` downward, the
cantilever tip deflection is `−5.357143×10⁻³ m` and the rotation `−2.678571×10⁻³ rad`,
both matching the closed form to ~15 significant figures.

### Structural checks

- **Symmetry**: `K == Kᵀ` to machine precision.
- **Rigid-body modes**: the unrestrained `K` has exactly **3** zero eigenvalues. Stronger
  still, build the three mode vectors explicitly — `[1,0,0]` repeated, `[0,1,0]` repeated,
  and `[−y, x, 1]` per node — and confirm `K @ r` is zero to machine precision for each.
  This catches transformation errors that a symmetry check would miss.
- **Positive definiteness**: after applying sufficient restraints, all eigenvalues of `K_ff`
  are strictly positive.
- **Global equilibrium**: reactions plus applied loads must satisfy `ΣFx = 0`, `ΣFy = 0`,
  and `ΣMz = 0` about any point. This is the single best end-to-end test — it exercises
  assembly, transformation, load vectors, and the solve together.
- **Element equilibrium**: each element's `s` vector, plus its `f_equiv`, must self-balance.

### Worked portal frame

Geometry: nodes at `(0,0)`, `(0,4)`, `(6,4)`, `(6,0)`; members `0–1` (left column), `1–2`
(beam), `2–3` (right column). Both bases fully fixed. `E = 210 GPa`, `A = 0.01 m²`,
`I = 8×10⁻⁶ m⁴`. Loads: UDL of `4 kN/m` downward on the beam, plus a `10 kN` horizontal
point load at node 1.

Displacements:

```
node 1:  u = 0.025411 m,  v = −0.000018 m,  θ = −0.010124 rad
node 2:  u = 0.025388 m,  v = −0.000028 m,  θ = +0.000597 rad
```

Reactions:

```
base at (0,0):  Fx = −1626.6 N,  Fy =  9333.5 N,  Mz =  7505.3 N·m
base at (6,0):  Fx = −8373.4 N,  Fy = 14666.5 N,  Mz = 16495.9 N·m
```

Equilibrium check: `ΣFx = −1626.6 − 8373.4 + 10000 = 0` ✓,
`ΣFy = 9333.5 + 14666.5 − 4000(6) = 0` ✓, and moments about the origin also sum to zero ✓.

Beam member end forces and moments:

```
s = [8373.4,  9333.5,  998.7,  −8373.4,  14666.5,  −16997.5]

M(0) = −998.7 N·m     M(3) = 9001.9 N·m     M(6) = −16997.5 N·m
```

(The sway of 25 mm is large because `I = 8×10⁻⁶ m⁴` is a very slender section — the numbers
are internally consistent, which is what matters for checking.)

---

## 14. Natural extensions

Deliberately excluded here, with a note on what each would change:

- **End releases / moment hinges** — a member pinned at one end. Handled by statically
  condensing the released rotational DOF out of `k_local` before transformation, which
  modifies both the stiffness matrix and the equivalent load vector for that element.
- **Thermal and prestrain loads** — a uniform temperature rise adds an axial load vector
  `EAαΔT·[−1,0,0,1,0,0]`; a through-depth gradient adds end moments. Both enter as extra
  contributions to `f_equiv` and must be subtracted again in force recovery.
- **Timoshenko beam elements** — includes shear deformation for stubby members. The
  stiffness terms pick up a factor `1/(1+Φ)` with `Φ = 12EI/(GA_s L²)`, and linear shape
  functions become viable (with care over shear locking).
- **Geometric nonlinearity / buckling** — add a geometric stiffness matrix `K_g`
  proportional to the axial force, then either iterate (P-Δ) or solve the eigenproblem
  `(K + λK_g)φ = 0` for buckling loads. This is the first extension that breaks the
  linearity assumed throughout this document.
