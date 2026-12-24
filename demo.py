import matplotlib.pyplot as plt
import numpy as np

from frame import Model, Section, buckling_check
from plotting import (plot_deflected, plot_force_diagram, plot_model,
                      plot_stress_heatmap)


if __name__ == "__main__":
    # ---- the model -----------------------------------------------------
    #        1 ────────── 2      UDL 4 kN/m down on the beam
    #   10kN→│            │      both bases fully fixed
    #        │            │
    #        0            3
    # c = 0.049 m is the half-depth consistent with this A and I for a solid
    # rectangle: I = A*d^2/12 gives d = sqrt(12 * 8e-6 / 1e-2) = 98 mm.
    steel = Section(E=210e9, A=1e-2, I=8e-6, c=0.049, fy=275e6,
                    name="98 x 102 solid rectangle, S275")
    model = Model(
        nodes=np.array([[0.0, 0.0],        # 0  left base
                        [0.0, 4.0],        # 1  left knee
                        [6.0, 4.0],        # 2  right knee
                        [6.0, 0.0]]),      # 3  right base
        elements=np.array([[0, 1],         # 0  left column
                           [1, 2],         # 1  beam
                           [2, 3]]),       # 2  right column
        sections=[steel] * 3,
        supports=np.array([[1, 1, 1],      # fixed
                           [0, 0, 0],
                           [0, 0, 0],
                           [1, 1, 1]], dtype=bool),          # fixed
        nodal_loads=np.array([[0.0, 0.0, 0.0],
                              [10_000.0, 0.0, 0.0],          # 10 kN sway load
                              [0.0, 0.0, 0.0],
                              [0.0, 0.0, 0.0]]),
        element_udl=np.array([0.0, -4000.0, 0.0]),           # 4 kN/m on the beam
    )

    results = model.solve()
    d = results.nodal_displacements()
    R = results.reactions.reshape(-1, 3)

    # ---- report --------------------------------------------------------
    print("portal frame — THEORY.md §13     (units: N, m, Pa)\n")
    print("  displacements")
    print(f"    {'node':>4}  {'u (m)':>12} {'v (m)':>12} {'theta (rad)':>13}")
    for n in range(model.n_nodes):
        print(f"    {n:>4}  {d[n,0]:12.6f} {d[n,1]:12.6f} {d[n,2]:13.6f}")

    print("\n  reactions")
    print(f"    {'node':>4}  {'Fx (N)':>12} {'Fy (N)':>12} {'Mz (N.m)':>13}")
    for n in range(model.n_nodes):
        if model.supports[n].any():
            print(f"    {n:>4}  {R[n,0]:12.1f} {R[n,1]:12.1f} {R[n,2]:13.1f}")

    print("\n  member end forces, local axes  [N1, V1, M1, N2, V2, M2]")
    for e in range(len(model.elements)):
        print(f"    elem {e}  {np.array2string(results.end_forces(e), precision=1, suppress_small=True)}")

    print("\n  bending moment along the beam (element 1), sagging positive")
    x, N, V, M = results.internal_forces(1, n_samples=7)
    for xk, Mk in zip(x, M):
        print(f"    x = {xk:4.1f} m    M = {Mk:10.1f}")

    # ---- verification --------------------------------------------------
    print("\n  checks")
    K = results.K
    assert np.allclose(K, K.T), "K is not symmetric"
    print("    K symmetric                                    ok")

    # the three rigid-body modes must be annihilated by the UNRESTRAINED K
    free_model = Model(nodes=model.nodes, elements=model.elements,
                       sections=model.sections,
                       supports=np.zeros((model.n_nodes, 3), dtype=bool))
    Kf = free_model.assemble_stiffness()
    modes = {"translate x": np.tile([1.0, 0.0, 0.0], model.n_nodes),
             "translate y": np.tile([0.0, 1.0, 0.0], model.n_nodes),
             "rotate":      np.concatenate([[-y, x, 1.0] for x, y in model.nodes])}
    for name, r_ in modes.items():
        res = np.linalg.norm(Kf @ r_)
        assert res < 1e-6 * np.abs(Kf).max(), f"rigid-body mode '{name}' not annihilated"
    print("    K annihilates all 3 rigid-body modes           ok")

    # global equilibrium: reactions + applied loads, about the origin
    applied = model.nodal_loads
    sum_fx = R[:, 0].sum() + applied[:, 0].sum()
    sum_fy = R[:, 1].sum() + applied[:, 1].sum() + (-4000.0 * 6.0)
    sum_mz = (R[:, 2].sum() + applied[:, 2].sum()
              + np.sum(model.nodes[:, 0] * (R[:, 1] + applied[:, 1]))
              - np.sum(model.nodes[:, 1] * (R[:, 0] + applied[:, 0]))
              + (-4000.0 * 6.0) * 3.0)                      # UDL resultant at x=3
    scale_f = max(abs(applied).max(), 4000.0 * 6.0)
    assert abs(sum_fx) < 1e-6 * scale_f, f"sum Fx = {sum_fx}"
    assert abs(sum_fy) < 1e-6 * scale_f, f"sum Fy = {sum_fy}"
    assert abs(sum_mz) < 1e-6 * scale_f * 10, f"sum Mz = {sum_mz}"
    print(f"    global equilibrium  Fx {sum_fx:+.2e}  Fy {sum_fy:+.2e}"
          f"  Mz {sum_mz:+.2e}   ok")

    # every element's end forces balance against its own applied load
    for e in range(len(model.elements)):
        results.end_forces(e)          # raises if it does not self-equilibrate
    print("    element end forces self-equilibrate            ok")

    # against the numbers tabulated in THEORY.md §13
    assert np.allclose(d[1], [0.025411, -0.000018, -0.010124], atol=5e-7)
    assert np.allclose(d[2], [0.025388, -0.000028, 0.000597], atol=5e-7)
    assert np.allclose(R[0], [-1626.6, 9333.5, 7505.3], atol=0.1)
    assert np.allclose(R[3], [-8373.4, 14666.5, 16495.9], atol=0.1)
    assert np.allclose(results.end_forces(1),
                       [8373.4, 9333.5, 998.7, -8373.4, 14666.5, -16997.5], atol=0.1)
    print("    matches the §13 tabulated values               ok")

    # ---- buckling screen -----------------------------------------------
    print("\n  Euler buckling screen  (k = 1.0, pinned-pinned assumed)")
    print(f"    {'elem':>4} {'state':>12} {'N (N)':>11} {'lambda':>8}"
          f" {'P_cr (N)':>12} {'N/P_cr':>8} {'N/squash':>9}")
    for row in buckling_check(results, k_factor=1.0):
        pcr = f"{row['P_cr']:12,.0f}" if row["P_cr"] else f"{'-':>12}"
        sq = f"{row['squash_ratio']:9.3f}" if row["squash_ratio"] else f"{'-':>9}"
        print(f"    {row['element']:>4} {row['state']:>12} {row['N']:11,.0f}"
              f" {row['slenderness']:8.1f} {pcr} {row['utilisation']:8.3f} {sq}")
    worst = max(buckling_check(results), key=lambda r: r["utilisation"])
    print(f"    worst utilisation {worst['utilisation']:.1%} on element "
          f"{worst['element']}"
          + ("  — screening only, see buckling_check.__doc__"
             if worst["utilisation"] > 0 else ""))

    # ---- figures -------------------------------------------------------
    # figsize is INCHES; the on-screen window is figsize x rcParams["figure.dpi"]
    # (100 by default), so (11, 7.5) opens at about 1100x750 points and fits a
    # laptop screen. savefig has its own dpi, so the PNG stays high resolution
    # regardless — raise SAVE_DPI, not FIGSIZE, if you want a crisper file.
    FIGSIZE = (11, 7.5)
    SAVE_DPI = 160

    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE)
    plot_model(model, ax=axes[0, 0])
    plot_deflected(results, ax=axes[0, 1])
    plot_force_diagram(results, "V", ax=axes[1, 0])
    plot_force_diagram(results, "M", ax=axes[1, 1])
    fig.tight_layout()
    fig.savefig("portal_frame.png", dpi=SAVE_DPI, facecolor="white")
    fig2, ax2 = plt.subplots(figsize=(10, 6.5))
    plot_stress_heatmap(results, ax=ax2, unit_scale=1e-6, unit_label="MPa")
    fig2.tight_layout()
    fig2.savefig("portal_stress.png", dpi=SAVE_DPI, facecolor="white")

    print(f"\n  figures written to portal_frame.png and portal_stress.png")
    plt.show()
