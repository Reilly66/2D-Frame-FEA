"""
2D elastic frame FEA — implementation skeleton.

CONVENTIONS (THEORY.md §0) — assumed by every stub
--------------------------------------------------
    global axes     x right, y up, theta positive counter-clockwise, RADIANS
    node DOF        [u, v, theta]; node n owns global DOFs 3n, 3n+1, 3n+2
    local axes      x_bar runs node i -> node j; y_bar is x_bar rotated +90 deg
    local DOF order [u1, v1, th1, u2, v2, th2]  (indices 0..5)
    axial force     positive in TENSION
    bending moment  positive SAGGING


BUILD ORDER
-----------
Work down the file. Each stage has a check to run before moving on — do run
them, because the two hardest bugs (a transposed T, and the missing -f_equiv in
recovery) both produce plausible wrong answers rather than crashes.

    stage 1   the kernel: local_stiffness
    stage 2   Section, Element  (geometry, T, k_global)
    stage 3   Model.assemble_stiffness
    stage 4   udl_load_vector, Model.assemble_loads
    stage 5   Model.solve -> Results
    stage 6   Results element recovery, internal_force_distribution
    stage 7   deflected shapes; figures live in plotting.py
    stage 8   verification — but write these EARLY and run them constantly

Target API once complete:

    from frame import Model, Section
    from plotting import plot_force_diagram

    section = Section(E=210e9, A=1e-2, I=8e-6)
    model   = Model(nodes=..., elements=..., sections=[section]*3, supports=...)
    results = model.solve()
    plot_force_diagram(results, which="M")

This module is the solver, and imports numpy only. The project is three files:

    frame.py      the solver        (numpy)
    plotting.py   the figures       (matplotlib)
    demo.py       the worked portal frame of THEORY.md §13, which checks itself
                  against the tabulated values and draws the figures

The dependency runs one way, frame <- plotting <- demo, so the numerical core
runs and tests headless. Run the worked example with:

    .venv/bin/python demo.py
"""

from dataclasses import dataclass, field

import numpy as np

def local_stiffness(E, A, I, L):
    """Build the 6x6 element stiffness matrix in LOCAL coordinates.

    Theory: THEORY.md §2 (axial block), §3 (bending block), §4 (assembled).

    Parameters
    ----------
    E, A, I : float   Young's modulus, area, second moment of area.
    L       : float   Element length.

    Returns
    -------
    (6, 6) ndarray, rows/cols ordered [u1, v1, th1, u2, v2, th2].
    """
    axial = np.array([[1, -1], [-1, 1]]) * (E * A / L)
    bending = np.array([[12, 6*L, -12, 6*L],
                        [6*L, 4*L**2, -6*L, 2*L**2],
                        [-12, -6*L, 12, -6*L],
                        [6*L, 2*L**2, -6*L, 4*L**2]]) * (E * I / L**3)
    k = np.zeros((6, 6))
    k[np.ix_([0, 3], [0, 3])] = axial
    k[np.ix_([1, 2, 4, 5], [1, 2, 4, 5])] = bending

    if not np.allclose(k, k.T):
        raise ValueError("local stiffness matrix is not symmetric")

    return k


def transformation_matrix(c, s):
    """Build the 6x6 global -> local transformation T.

    Theory: THEORY.md §5.

    Parameters
    ----------
    c, s : float   direction cosines, from Element.__post_init__.

    Returns
    -------
    (6, 6) ndarray, block diagonal: the same 3x3 nodal rotation repeated once
    per node.

    The 3x3 block rotates one node's [u, v, theta] triple. Its third row and
    column are special — think about why a rotation about z is unchanged by an
    in-plane change of axes, and what that means for the theta entry."""
    R = np.array([[c, s, 0],
                  [-s, c, 0],
                  [0, 0, 1]])
    T = np.block([[R, np.zeros_like(R)],
                  [np.zeros_like(R), R]])

    if not np.allclose(T.T @ T, np.eye(6)):
        raise ValueError("transformation matrix is not orthogonal")

    return T


def udl_load_vector(w, L):
    """Consistent nodal load vector for a uniform transverse load on one element.

    Theory: THEORY.md §7.

    Parameters
    ----------
    w : float   load intensity per unit length, acting along local +y_bar.
                Negative for a downward load on a horizontal member.
    L : float   element length.

    Returns
    -------
    (6,) ndarray in LOCAL axes, same DOF ordering as everything else.

    Two of the six entries are zero, two are forces and two are moments — so
    two entries scale with L and two with L**2. If all four non-zero entries
    carry the same power of L, something is wrong.
    """
    f_equiv = w * np.array([0, L/2, L**2/12, 0, L/2, -L**2/12])
    return f_equiv


def hermite_shape_functions(xi, L):
    """Evaluate the four Hermite cubics at parametric position(s) xi in [0, 1].

    Theory: THEORY.md §3.

    Returns
    -------
    (4, ...) array — N1..N4 evaluated at each xi. Accepting an array of xi and
    returning all four at once keeps deflected_shape a one-liner.
    """
    N1 = 1 - 3*xi**2 + 2*xi**3
    N2 = L * (xi - 2*xi**2 + xi**3)
    N3 = 3*xi**2 - 2*xi**3
    N4 = L * (-xi**2 + xi**3)
    return np.array([N1, N2, N3, N4])


def internal_force_distribution(s, w, L, n_samples=50):
    """Sample axial force, shear and bending moment along one element.

    Theory: THEORY.md §9.

    Parameters
    ----------
    s : (6,) end forces in local axes, from Element.end_forces.
    w : float  the element's UDL intensity (0 if unloaded).
    L : float  element length.

    Returns
    -------
    x, N, V, M : four (n_samples,) arrays. x runs 0 to L along the local axis.
    N is tension-positive; M is sagging-positive.

    NOTE on the axial distributed load p. THEORY.md §9 writes the axial force as
    N(x) = -s[0] - p*x, where p acts ALONG the member axis. This element carries
    a transverse UDL only, so p = 0 throughout the implemented scope and the
    term drops out: N is CONSTANT along the element, equal to -s[0]. That is
    physically right — nothing acts along the axis to make it vary — and it is
    why this function takes no p. Return N as a constant array anyway, so the
    four return values share one shape and the plotting code needs no special
    case. See §9 for what to add if you later want axial distributed loads.

    Kept as a free function because it is pure: given the end forces it needs
    nothing else from the model, so it can be tested on a hand-built s vector.

    Derive these by cutting a free body from the start of the element to a
    station x and imposing equilibrium — §9 has the resulting expressions and
    the free-body diagram they come from.

    WATCH OUT: the moment arm of the transverse end force is NEGATIVE, because
    that force acts to the LEFT of the cut. This is the sign that most often
    ends up inverted, and §10 is a whole section on why you must use these
    equilibrium expressions rather than EI*v'' from the shape functions — the
    latter is linear and wrong under a UDL.

    CHECK: on a cantilever with a tip load P, M must be -PL at the root and
    exactly 0 at the free tip. If M grows toward the tip, that moment-arm sign
    is flipped. Also verify numerically that dM/dx == V.
    """
    x = np.linspace(0, L, n_samples)
    N = -s[0] * np.ones_like(x)
    V = s[1] + w * x
    M = -s[2] + s[1]*x + (w*(x**2))/2

    return x, N, V, M


@dataclass
class Section:
    """Material and cross-section properties.

    Exists so that E, A and I travel together and can be shared by many
    elements without repeating three numbers per member. Give it a `name` when
    you have more than one section, so model dumps are readable.

    `c` is the distance from the neutral axis to the extreme fibre — half the
    depth for a symmetric section. Nothing in the SOLVER needs it: stiffness and
    internal forces depend only on E, A and I. It is required to turn a bending
    moment into a stress, because sigma = M*y/I needs to know how far the
    material actually extends. Left at 0.0 the stress methods raise rather than
    guess, since c cannot be inferred from A and I without assuming a shape.

    `fy` is the yield stress, used only to report a utilisation. Optional.
    """
    E: float
    A: float
    I: float
    c: float = 0.0
    fy: float = 0.0
    name: str = ""

    @property
    def Z(self):
        """Elastic section modulus I/c — bending stress is M/Z at the fibre."""
        if self.c <= 0:
            raise ValueError(
                "Section.c (neutral axis to extreme fibre) is needed for "
                "stresses; it defaults to 0.0 and cannot be inferred from A "
                "and I without assuming a section shape")
        return self.I / self.c

    @property
    def r(self):
        """Radius of gyration sqrt(I/A) — the length scale in slenderness."""
        return float(np.sqrt(self.I / self.A))


@dataclass
class Element:
    """One two-node frame element, with its geometry computed once.

    Deliberately self-contained: it holds its own end coordinates rather than a
    reference back to the Model, so you can build a single element in a test and
    exercise it without constructing a whole structure. Model.element() builds
    these on demand.

    This class is where the DOF-ordering invariant lives. k_local, T and
    dof_map must all agree on the order [u1, v1, th1, u2, v2, th2]; keeping them
    as three methods on one object is what makes that agreement structural
    rather than something you have to remember.

    Attributes set by __post_init__
    -------------------------------
    L : float   element length
    c : float   direction cosine (cos of angle from global x to x_bar)
    s : float   direction sine
    """
    node_i: int
    node_j: int
    xi: float
    yi: float
    xj: float
    yj: float
    section: Section
    w: float = 0.0                      # UDL intensity along local +y_bar

    L: float = field(init=False, default=0.0)
    c: float = field(init=False, default=0.0)
    s: float = field(init=False, default=0.0)

    def __post_init__(self):
        """Compute and store L, c and s from the end coordinates.

        Theory: THEORY.md §5.

        All three come from the coordinate differences alone — no angle is
        involved. Computing them once here, at construction, is the point of
        the class: the procedural version recomputed this geometry separately
        during assembly and again during force recovery, and two sites
        computing the same quantity is how they drift apart.

        Assign with plain self.L = ... (this dataclass is not frozen).
        """
        self.L = np.hypot(self.xj - self.xi, self.yj - self.yi)
        if self.L == 0:
            raise ValueError(f"element {self.node_i}-{self.node_j} has zero length",
                             f"implies {self.node_i} and {self.node_j} are the same node")
        self.c = (self.xj - self.xi) / self.L
        self.s = (self.yj - self.yi) / self.L

    @property
    def dof_map(self):
        """The six global DOF indices this element occupies.

        Theory: THEORY.md §6.

        Returns
        -------
        list of 6 ints, ordered to match the local DOF order position for
        position: entry 0 is the global index of local DOF 0, and so on.

        Uses self.node_i and self.node_j — the NODE numbers. The element's own
        index never appears.
        """
        return np.array([3*self.node_i, 3*self.node_i+1, 3*self.node_i+2,
                         3*self.node_j, 3*self.node_j+1, 3*self.node_j+2])

    def k_local(self):
        """This element's 6x6 stiffness in local axes.

        A thin wrapper over local_stiffness that supplies the element's own
        section and length, so callers cannot accidentally pair one element's
        geometry with another's properties.
        """
        return local_stiffness(self.section.E, self.section.A, self.section.I, self.L)

    def T(self):
        return transformation_matrix(self.c, self.s)

    def k_global(self):
        """This element's 6x6 stiffness rotated into global axes.

        Theory: THEORY.md §5.
        """
        k_global = self.T().T @ self.k_local() @ self.T()
        if not np.allclose(k_global, k_global.T):
            raise ValueError("global stiffness matrix is not symmetric")
        return k_global

    def f_equiv_local(self):
        """This element's consistent load vector in local axes, or zeros."""
        return udl_load_vector(self.w, self.L)

    def f_equiv_global(self):
        """This element's consistent load vector rotated into global axes.

        Theory: THEORY.md §7.
        """
        return self.T().T @ self.f_equiv_local()

    def end_forces(self, d):
        """End forces for this element, in local axes.

        Theory: THEORY.md §9.

        Parameters
        ----------
        d : (3N,) the solved global displacement vector.

        Returns
        -------
        (6,) ndarray: the end forces applied BY THE NODES ONTO THE ELEMENT,
        local axes, ordered like every other local 6-vector here.

        Gather this element's six global displacements (dof_map does the reverse
        job here — scatter going in, gather coming out), rotate them into local
        axes, then form the end forces.

        WATCH OUT — the single most commonly omitted term in the whole method.
        The element's equivalent load vector must be SUBTRACTED. Without it you
        get the end forces of an element that was never loaded. The failure mode
        is nasty: every unloaded member stays correct and only loaded members
        are wrong, so a frame with one loaded beam looks 90% right.

        CHECK: the returned end forces plus f_equiv_local must self-equilibrate
        (forces sum to zero, moments sum to zero about either end). Assert it
        for every element — cheap, and it catches a lot.
        """

        f_equiv = self.f_equiv_local()
        d_local = self.T() @ d[self.dof_map]
        s = self.k_local() @ d_local - f_equiv

        # What must balance is s PLUS the element load: s alone is short by
        # exactly the applied load on any member carrying a UDL. Their sum is
        # k_local @ d_local, and every column of k_local self-equilibrates, so
        # the sum does too. The consistent load vector is statically equivalent
        # to the real distributed load (same resultant force AND moment), which
        # is what lets it be treated as two point actions here.
        t = s + f_equiv
        axial     = t[0] + t[3]
        transv    = t[1] + t[4]
        # Moments about node i: t[1] acts AT node i so has zero arm; only the
        # far-end transverse force t[4] carries one, of length L.
        moment    = t[2] + t[5] + self.L * t[4]

        # Scale the tolerance to the forces involved. np.allclose(x, 0) is
        # atol=1e-8 ABSOLUTE, which is far too tight for forces of order 1e4.
        tol = 1e-9 * max(float(np.abs(t).max()), 1.0)
        if (abs(axial) > tol or abs(transv) > tol
                or abs(moment) > tol * max(self.L, 1.0)):
            raise ValueError(
                f"element {self.node_i}-{self.node_j} end forces do not "
                f"self-equilibrate: sum Fx={axial:.3e}, sum Fy={transv:.3e}, "
                f"sum Mz={moment:.3e} (tol {tol:.3e})")
        return s

@dataclass
class Model:
    """A complete structure: geometry, sections, supports and loads.

    Array shapes (N nodes, M elements) — THEORY.md §12:

        nodes         (N, 2) float   x, y coordinates
        elements      (M, 2) int     node indices i, j
        sections      list[Section]  length M
        supports      (N, 3) bool    True = constrained
        prescribed    (N, 3) float   imposed support displacement, usually zero
        nodal_loads   (N, 3) float   Fx, Fy, Mz applied at each node
        element_udl   (M,)   float   UDL along local +y_bar, 0 if unloaded

    The last three default to None and are filled with zeros by __post_init__,
    so a model with only nodal loads needs no boilerplate.
    """
    nodes: np.ndarray
    elements: np.ndarray
    sections: list
    supports: np.ndarray
    # These three are optional to PASS but never optional to READ: __post_init__
    # replaces a None with the right array of zeros, so the attribute is an
    # ndarray for the whole life of the object. Declaring them Optional would
    # describe the constructor rather than the attribute, and would force every
    # reader — here and downstream — to narrow away a None that cannot occur.
    # The ignore covers only the placeholder default.
    prescribed: np.ndarray = None       # type: ignore[assignment]
    nodal_loads: np.ndarray = None      # type: ignore[assignment]
    element_udl: np.ndarray = None      # type: ignore[assignment]

    def __post_init__(self):
        """Fill in omitted load arrays with zeros, then validate every shape.

        Do the validation properly — it is the cheapest debugging you will ever
        write. Check that:
          - nodes is (N, 2) and elements is (M, 2) of integer dtype;
          - len(sections) == M;
          - every node index in elements is within range;
          - supports, prescribed and nodal_loads are all (N, 3);
          - element_udl is (M,);
          - no element has zero length (a duplicated node).

        A mistyped coordinate or an off-by-one node index otherwise surfaces
        much later as a singular matrix or a nonsense diagram, and the distance
        between cause and symptom is what makes those expensive.
        """
        
        M = len(self.elements)
        N = self.n_nodes
        if self.prescribed is None:
            self.prescribed = np.zeros((N, 3), dtype=float)
        if self.nodal_loads is None:
            self.nodal_loads = np.zeros((N, 3), dtype=float)
        if self.element_udl is None:
            self.element_udl = np.zeros(M, dtype=float)

        # Validations
        if self.nodes.shape != (N, 2):
            raise ValueError(f"nodes must be (N, 2), got {self.nodes.shape}")
        if len(self.sections) != M:
            raise ValueError(f"sections length must match elements, got {len(self.sections)} vs {M}")
        for i,j in self.elements:
            if not (0 <= i < N) or not (0 <= j < N):
                raise ValueError(f"element node indices {i}, {j} out of range for {N} nodes")
        if self.supports.shape != (N, 3):
            raise ValueError(f"supports must be (N, 3), got {self.supports.shape}")
        if self.prescribed.shape != (N, 3):
            raise ValueError(f"prescribed must be (N, 3), got {self.prescribed.shape}")
        if self.nodal_loads.shape != (N, 3):
            raise ValueError(f"nodal_loads must be (N, 3), got {self.nodal_loads.shape}")
        if self.element_udl.shape != (M,):
            raise ValueError(f"element_udl must be (M,), got {self.element_udl.shape}")
        
    @property
    def n_nodes(self):
        """Number of nodes, N."""
        return len(self.nodes)

    @property
    def n_dof(self):
        """Total global degrees of freedom, 3N."""
        return 3 * self.n_nodes

    def element(self, e):
        """Build the Element object for element index `e`.

        Looks up the two node indices, their coordinates, the section and the
        UDL, and returns an Element — whose __post_init__ computes L, c and s.
        """
        node_i, node_j = self.elements[e]
        xi, yi = self.nodes[node_i]
        xj, yj = self.nodes[node_j]
        section = self.sections[e]
        w = float(self.element_udl[e])
        return Element(node_i, node_j, xi, yi, xj, yj, section, w)

    def assemble_stiffness(self):
        """Assemble the global stiffness matrix.

        Theory: THEORY.md §6.

        Returns
        -------
        (3N, 3N) ndarray.

        Loop the elements; for each, take its k_global() and its dof_map and
        scatter-add the 6x6 into those rows and columns.
        """
        K = np.zeros((self.n_dof, self.n_dof), dtype=float)
        for e in range(len(self.elements)):
            elem = self.element(e)
            dofs = elem.dof_map
            K[np.ix_(dofs, dofs)] += elem.k_global()
        if not np.allclose(K, K.T):
            raise ValueError("assembled stiffness matrix is not symmetric")
        return K

    def assemble_loads(self):
        """Assemble the global right-hand side.

        Theory: THEORY.md §7.

        Returns
        -------
        (3N,) ndarray.

        Two contributions: the directly applied nodal loads (which flatten
        straight into the global ordering — see §6 on why .ravel() lines up with
        no index arithmetic), and each element's f_equiv_global scattered
        through its dof_map.

        CHECK: sum the Fx and Fy entries and compare against the total load you
        applied by hand. They must match.
        """
        f = np.zeros(self.n_dof, dtype=float)

        f += self.nodal_loads.ravel()
        for e in range(len(self.elements)):
            elem = self.element(e)
            dofs = elem.dof_map
            f[dofs] += elem.f_equiv_global()
        return f
        

    def solve(self):
        """Apply boundary conditions, solve, and return a Results object.

        Theory: THEORY.md §8.

        Partition the DOFs into free and constrained index lists, solve the
        reduced system with numpy.linalg.solve, scatter the answer back into a
        full-length vector with the prescribed values in place, then compute the
        reactions.

        Use the partition approach, not a penalty method: it is exact and it
        gives the reactions directly.

        The coupling term in §8 is what supports non-zero prescribed
        settlements. If you only ever want rigid supports it vanishes — but
        write it in now, it is one extra matrix-vector product and retrofitting
        it later is annoying.

        Reactions are cleanest as a single expression using the FULL assembled K
        and the complete displacement vector, read off at the constrained rows.
        No second partitioning needed.

        WATCH OUT: a singular reduced matrix means a mechanism — under-
        restrained, or a node connected to no element. numpy raises LinAlgError
        only if it is EXACTLY singular; a near-singular one returns garbage
        silently. Check numpy.linalg.cond on the reduced matrix and warn above
        about 1e12.

        Returns
        -------
        Results
        """
        K = self.assemble_stiffness()
        f = self.assemble_loads()

        constrained_dofs = np.where(self.supports.ravel())[0]
        free_dofs = np.setdiff1d(np.arange(self.n_dof), constrained_dofs)

        K_ff = K[np.ix_(free_dofs, free_dofs)]
        K_fc = K[np.ix_(free_dofs, constrained_dofs)]
        f_f = f[free_dofs]
        if self.prescribed is None:
            raise ValueError("prescribed is None, but solve() needs it")
        d_c = self.prescribed.ravel()[constrained_dofs]

        # Solve for free displacements
        d_f = np.linalg.solve(K_ff, f_f - K_fc @ d_c)

        # Assemble full displacement vector
        d = np.zeros(self.n_dof, dtype=float)
        d[free_dofs] = d_f
        d[constrained_dofs] = d_c

        # Compute reactions
        reactions = K @ d - f

        return Results(model=self, d=d, reactions=reactions, K=K)


@dataclass
class Results:
    """Everything produced by a solve, with the model that produced it.

    Holding the model alongside the answers is what removes the seven-argument
    signatures: anything downstream — recovery, plotting, equilibrium checks —
    needs only a Results.

    Attributes
    ----------
    model     : Model
    d         : (3N,) global displacements, prescribed values included
    reactions : (3N,) non-zero only at constrained DOFs
    K         : (3N, 3N) the assembled stiffness, kept for the stage 8 checks
    """
    model: Model
    d: np.ndarray
    reactions: np.ndarray
    K: np.ndarray

    def nodal_displacements(self):
        """Return d reshaped to (N, 3) as [u, v, theta] per node.

        A view for reading and printing. The inverse of the .ravel() flattening
        used during assembly.
        """
        return self.d.reshape((self.model.n_nodes, 3))

    def end_forces(self, e):
        """Local-axis end forces for element `e`.

        Thin delegation to Element.end_forces, so callers never have to
        reconstruct the element themselves.
        """
        return self.model.element(e).end_forces(self.d)

    def internal_forces(self, e, n_samples=50):
        """Sampled x, N, V, M along element `e`.

        Combines this element's end forces with its UDL and length and hands
        them to internal_force_distribution.
        """
        return internal_force_distribution(self.end_forces(e), self.model.element(e).w, self.model.element(e).L, n_samples)

    def deflected_shape(self, e, scale, n_samples=30):
        """Sample element `e`'s displaced centreline in GLOBAL coordinates.

        Theory: THEORY.md §11.

        Returns
        -------
        X, Y : two (n_samples,) arrays of global coordinates, ready to plot.

        Interpolate axially (linear) and transversely (Hermite) from the LOCAL
        end displacements, then map each sampled point back to global. Plotting
        straight lines between displaced nodes instead would throw away the
        rotational DOFs you just solved for, and looks wrong.

        Three steps:

          1. gather and rotate — d_local = T @ d[dof_map], the same two lines
             that open end_forces. The Hermite functions are defined along the
             member, so you need the displacements in LOCAL axes.

          2. interpolate along the element, still in local axes:
               axial       u(xi) linear between the two end values
               transverse  v(xi) from hermite_shape_functions, combined with
                           the four bending DOFs in the order the shape
                           functions expect: [v1, th1, v2, th2] = indices
                           1, 2, 4, 5.

          3. map each sampled point back to global. Each coordinate is a sum of
             THREE things: the start node's position; a walk of xi*L along the
             UNDEFORMED member direction (c, s); and the local displacement
             (u, v) rotated into global axes and multiplied by `scale`.

        The rotation in step 3 is local -> global, which is the INVERSE of what
        T does. Since T's 2x2 block is [[c, s], [-s, c]], its inverse is the
        transpose [[c, -s], [s, c]] — so the global components of a local
        (u, v) are (c*u - s*v) and (s*u + c*v). If the signs look backwards
        relative to T, that is why.

        On `scale`: apply it ONCE, to the final (u, v) offset, not to d_local.
        Because v(xi) is linear in d_local, scaling every entry of d_local
        (rotations included) would in fact give an identical answer — the two
        are equivalent. The real bug is scaling INCONSISTENTLY: magnifying the
        translations v1, v2 while leaving th1, th2 at true radians produces a
        shape that is not a magnification of anything (about 60% off in a
        cantilever test). Applying scale once at the end makes that mistake
        impossible.
        """

        parametric_xi = np.linspace(0, 1, n_samples)
        elem = self.model.element(e)
        d_local = elem.T() @ self.d[elem.dof_map]
        u = (1 - parametric_xi) * d_local[0] + parametric_xi * d_local[3]
        v = hermite_shape_functions(parametric_xi, elem.L).T @ d_local[[1, 2, 4, 5]]
        X = elem.xi + parametric_xi * elem.L * elem.c + scale * (elem.c * u - elem.s * v)
        Y = elem.yi + parametric_xi * elem.L * elem.s + scale * (elem.s * u + elem.c * v)
        return X, Y

    def auto_scale(self, target_fraction=0.08):
        """Choose a displacement magnification for plotting.

        Theory: THEORY.md §11.

        Returns a factor making the peak displacement roughly `target_fraction`
        of the model's diagonal extent. Displacements are millimetres on a
        structure metres across, so plots must magnify. Compute the factor
        rather than hardcoding it, and always annotate the figure with the value
        used, or the plot is misleading.
        """
        diag = np.ptp(self.model.nodes, axis=0)
        extent = np.hypot(*diag)
        max_disp = np.max(np.abs(self.nodal_displacements()[:, :2]))
        if max_disp == 0:
            return 1.0
        return target_fraction * extent / max_disp

    def stress_field(self, e, n_x=80, n_y=25):
        """Direct stress over element `e`'s depth and length.

        Combines the two actions the element carries, at every point of the
        cross-section:

            sigma(x, y) = N/A  -  M(x) * y / I

        y is measured from the neutral axis along local +y_bar, so y = +c is the
        top fibre and y = -c the bottom. The MINUS on the bending term is not
        cosmetic: sagging-positive M puts the bottom fibre in tension, and at
        y < 0 the term -M*y/I is then positive. Check it on a cantilever with a
        tip load — at the root M = -PL (hogging) and the TOP fibre must come out
        in tension.

        Shear stress is not included. This is the direct stress that governs a
        slender member; Euler-Bernoulli neglects shear deformation (§1), so the
        theory has no shear stress distribution to offer in the first place.

        Returns
        -------
        x     : (n_x,)        station along the member, 0 to L
        y     : (n_y,)        through-depth position, -c to +c
        sigma : (n_y, n_x)    the field, indexed [depth, station]

        Sign convention is tension-positive throughout, matching N.
        """
        sec = self.model.element(e).section
        c = sec.c
        if c <= 0:
            raise ValueError(
                f"element {e}: Section.c must be set to compute stresses "
                f"(got {c}); see Section.Z")
        x, N, _V, M = self.internal_forces(e, n_x)
        y = np.linspace(-c, c, n_y)
        return x, y, N[None, :] / sec.A - M[None, :] * y[:, None] / sec.I

    def extreme_fibre_stress(self, e, n_x=200):
        """Stress at the top and bottom fibres along element `e`.

        The governing stresses live at y = +/-c, so this is what a strength
        check actually needs; stress_field is for looking at the distribution.

        Returns
        -------
        x, sigma_top, sigma_bottom : three (n_x,) arrays, tension positive.
        """
        sec = self.model.element(e).section
        x, N, _V, M = self.internal_forces(e, n_x)
        return x, N / sec.A - M / sec.Z, N / sec.A + M / sec.Z

    def peak_stress(self, e):
        """(value, x, fibre) of the largest-magnitude direct stress in `e`.

        `fibre` is "top" or "bottom". Signed value, so its sign says whether the
        worst point is in tension or compression.
        """
        x, top, bot = self.extreme_fibre_stress(e)
        k_t, k_b = int(np.argmax(np.abs(top))), int(np.argmax(np.abs(bot)))
        if abs(top[k_t]) >= abs(bot[k_b]):
            return float(top[k_t]), float(x[k_t]), "top"
        return float(bot[k_b]), float(x[k_b]), "bottom"


def buckling_check(results, k_factor=1.0):
    """Euler buckling screen for every element carrying compression.

    For each element the axial force N is constant (§9, p = 0), so a member is
    either wholly in tension or wholly in compression. Compressed members are
    checked against the Euler critical load

        P_cr = pi^2 * E * I / (k * L)^2

    and reported as a utilisation P / P_cr, alongside the slenderness ratio
    lambda = k*L / r with r = sqrt(I/A).

    Parameters
    ----------
    k_factor : effective length factor. 1.0 is pinned-pinned; 0.5 fixed-fixed;
               0.7 fixed-pinned; 2.0 a free-ended cantilever column.

    Returns
    -------
    list of dicts, one per element, ordered by decreasing utilisation. Elements
    in tension are included with utilisation 0.0 and P_cr None, because "this
    member is in tension" is a useful thing to see in the same table.

    WHAT THIS IS NOT
    ----------------
    This is a screening check, not a stability analysis, and it is wrong in two
    directions you should know about.

    1. `k_factor` is ASSUMED, not derived. In a real frame the effective length
       of a member depends on the rotational stiffness the rest of the frame
       offers at each end, and on whether the frame can sway. A rigidly jointed
       sway frame can have k well above 1.0 — assuming 1.0 there is
       unconservative. Getting k honestly means a sway/non-sway assessment, or
       the eigenvalue analysis in point 2.

    2. Euler is elastic and assumes a perfectly straight member. Real members
       have imperfections and yield: below a critical slenderness (around
       lambda = 90-100 for structural steel) a member squashes or yields before
       it buckles, and P_cr becomes meaningless — it will report an enormous,
       useless capacity for a short stocky member. `squash_ratio` is reported
       when Section.fy is set, so you can see which failure mode is nearer.

    The rigorous version is the eigenproblem (K + lambda*K_g) phi = 0 of §14,
    which finds the buckling load and mode of the whole frame at once and needs
    no assumed effective length. That needs a geometric stiffness matrix, which
    this implementation does not have.
    """
    m = results.model
    rows = []
    for e in range(len(m.elements)):
        el = m.element(e)
        sec = el.section
        N = float(results.internal_forces(e, 2)[1][0])       # constant along e
        L_eff = k_factor * el.L
        row = {"element": e, "N": N, "L": el.L, "L_eff": L_eff,
               "slenderness": L_eff / sec.r, "P_cr": None,
               "utilisation": 0.0, "squash_ratio": None, "state": "tension"}
        if N < 0:
            P = -N
            P_cr = np.pi ** 2 * sec.E * sec.I / L_eff ** 2
            row.update(state="compression", P_cr=float(P_cr),
                       utilisation=float(P / P_cr))
            if sec.fy > 0:
                row["squash_ratio"] = float(P / (sec.fy * sec.A))
        rows.append(row)
    return sorted(rows, key=lambda r: -r["utilisation"])
