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
    stage 7   shapes and plotting        (needs: .venv/bin/pip install matplotlib)
    stage 8   verification — but write these EARLY and run them constantly

Target API once complete:

    section = Section(E=210e9, A=1e-2, I=8e-6)
    model   = Model(nodes=..., elements=..., sections=[section]*3, supports=...)
    results = model.solve()
    plot_force_diagram(results, which="M")
"""

from dataclasses import dataclass, field
from typing import Optional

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

    You need these implicitly inside local_stiffness; here you need them
    explicitly, to interpolate the displaced shape between nodes.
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
    pass


# =====================================================================
# STAGE 2 — the element
# =====================================================================

@dataclass
class Section:
    """Material and cross-section properties.

    Exists so that E, A and I travel together and can be shared by many
    elements without repeating three numbers per member. Give it a `name` when
    you have more than one section, so model dumps are readable.
    """
    E: float
    A: float
    I: float
    name: str = ""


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
        pass


# =====================================================================
# STAGE 3-5 — the model
# =====================================================================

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
    prescribed: Optional[np.ndarray] = None
    nodal_loads: Optional[np.ndarray] = None
    element_udl: Optional[np.ndarray] = None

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
        pass

    @property
    def n_nodes(self):
        """Number of nodes, N."""
        pass

    @property
    def n_dof(self):
        """Total global degrees of freedom, 3N."""
        pass

    def element(self, e):
        """Build the Element object for element index `e`.

        Looks up the two node indices, their coordinates, the section and the
        UDL, and returns an Element — whose __post_init__ computes L, c and s.

        Cheap enough to call in a loop at this scale. If you later need the
        speed, cache the list in __post_init__ instead of changing any callers.
        """
        pass

    def assemble_stiffness(self):
        """Assemble the global stiffness matrix.

        Theory: THEORY.md §6.

        Returns
        -------
        (3N, 3N) ndarray.

        Loop the elements; for each, take its k_global() and its dof_map and
        scatter-add the 6x6 into those rows and columns.

        WATCH OUT — two things:
          1. In numpy you need np.ix_ for the outer-product indexing. Plain
             K[dofs, dofs] takes the six DIAGONAL entries, not the 6x6
             submatrix. It does not raise; it silently builds the wrong matrix.
          2. Use += , not = . Elements meeting at a shared node have dof_maps
             that overlap in three entries, and that overlap is where stiffness
             superposes at the joint. Assignment discards all but the last.

        CHECK: K is symmetric. Do NOT apply boundary conditions here — K should
        come out singular at this stage, which stage 8 verifies.
        """
        pass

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
        pass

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
        pass


# =====================================================================
# STAGE 6 — results
# =====================================================================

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
        pass

    def end_forces(self, e):
        """Local-axis end forces for element `e`.

        Thin delegation to Element.end_forces, so callers never have to
        reconstruct the element themselves.
        """
        pass

    def internal_forces(self, e, n_samples=50):
        """Sampled x, N, V, M along element `e`.

        Combines this element's end forces with its UDL and length and hands
        them to internal_force_distribution.
        """
        pass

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

        WATCH OUT: never apply `scale` to the rotations when evaluating the
        Hermite interpolation. The rotations enter as true radians; the
        magnification belongs only on the final plotted offset. Scaling theta
        gives a shape that is subtly, convincingly wrong.
        """
        pass

    def auto_scale(self, target_fraction=0.08):
        """Choose a displacement magnification for plotting.

        Theory: THEORY.md §11.

        Returns a factor making the peak displacement roughly `target_fraction`
        of the model's diagonal extent. Displacements are millimetres on a
        structure metres across, so plots must magnify. Compute the factor
        rather than hardcoding it, and always annotate the figure with the value
        used, or the plot is misleading.
        """
        pass


# =====================================================================
# STAGE 7 — plotting
#
# Free functions, not methods on Results, so that matplotlib stays out of
# the solver's import path and the numerical core can run headless.
#   matplotlib is NOT yet in your .venv:  .venv/bin/pip install matplotlib
# =====================================================================

def plot_model(model, ax=None):
    """Draw the undeformed structure: members, nodes, supports, applied loads.

    Theory: THEORY.md §11.

    Worth building FIRST, before any results plotting — it is how you catch
    input errors (a mistyped coordinate, a support on the wrong node) before
    they turn into confusing numbers.

    WATCH OUT: call ax.set_aspect('equal'). On a default axis a frame is
    stretched and every subsequent plot misleads you.
    """
    pass


def plot_deflected(results, scale=None, ax=None):
    """Overlay the deflected shape on the undeformed geometry.

    Theory: THEORY.md §11.

    Undeformed geometry as a light dashed line underneath, deflected shape from
    results.deflected_shape() on top. Default `scale` to results.auto_scale()
    and annotate the value actually used on the figure.
    """
    pass


def plot_force_diagram(results, which="M", ax=None):
    """Plot an N, V or M diagram along every member.

    Theory: THEORY.md §11.

    Parameters
    ----------
    which : "N", "V" or "M".

    For each element, sample the chosen quantity along the member and plot it as
    an offset PERPENDICULAR to the member axis, filling between the member line
    and the curve. §11 gives the unit normal.

    WATCH OUT: use ONE diagram scale across all members of a figure, derived
    from the global maximum of |value|, or members are not comparable to each
    other and the picture lies about which member is worst.

    Annotate peak and end values. For moments, decide whether you are plotting
    on the tension side (civil convention) or positive-up (mechanical), and
    label which — either is fine, silently mixing them is not.
    """
    pass
