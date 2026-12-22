"""test_curvature.py -- the initially curved classical beam section (yaml key curvature), msg: solid 2-D beam SG.

Every reference is exact or independent of OpenSG:
  free thermal expansion    a homogeneous section with a uniform free thermal strain a (constant in the beam frame)
                            is stress free; the gauge <w> = 0 then gives the beam strains per unit temperature
                            [a11 - k3 a22 xbar2, 0, 0, k3 (a11 - a22)] (k2 = 0, xbar2 the area centroid), exact on
                            any mesh because the warping is linear
  independent solve         the 60 x 40 mm aluminium rectangle, R = 0.5 m, reference on the inner surface, solved by
                            an independent curved-section code (TRI6, 2475 warping dofs, the same gauge)
  turned section            turning the section by 90 deg about x1 turns k3 into k2 and permutes the law
The curved refined (Timoshenko) law, refined: 1, the exact central solution of the section:
  prismatic limit           at k = 0 it equals OpenSG's prismatic Timoshenko law on the same section
  Golovin's curved bar      nu = 0 plane stress, exact in 3-D (Timoshenko and Goodier, sections 29 and 31): the
                            in-plane compliance (F1, F2, M3) per unit length of the reference line
  3-D ring sector           the section operators extruded along a clamped arc with quartic elements, the exact
                            linear 3-D strain in the curvilinear frame; energies of a central segment under six end
                            loads, both the in-plane and the out-of-plane blocks
"""
import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import jax.numpy as jnp

from opensg.sg_assembly import operator_matrix, solid_system
from opensg.sg_constitutive import curved_timoshenko, scale_back, unit_scale
from opensg.sg_constraints import detect_periodicity, macro_axes, periodic_remap, rigid_body_rows
from opensg.sg_dehom import msg_dehom
from opensg.sg_errors import InputError
from opensg.sg_homo import beam_curvature, msg_homo
from opensg.sg_mesh import build_batches, type_groups
from opensg.sg_solvers.direct import assemble_csr
from opensg.sg_utilities import material_arrays, read_sg

H, B, K3, R_REF = 0.06, 0.04, -2.0, 0.5          # x2 in [0, H], x3 in [-B/2, B/2], k3 = -1/R
E, NU, ALPHA, RHO = 7e10, 0.3, 2.3e-5, 2700.0
ORTHO = ("{type: 1, engineering: [1.4e11, 1.0e10, 1.1e10, 5.0e9, 4.5e9, 3.5e9, 0.3, 0.28, 0.45], density: 1600.0, "
         "cte: [-0.5e-6, 3.0e-5, 2.8e-5]}")
# independent curved-section solve of the rectangle: EA, GJ, EI22, EI33
K_INDEPENDENT = np.array([1.587770e8, 1.703125e4, 2.115915e4, 1.835051e5])
FREE_CASE = "dehom:\n  cases:\n  - {case: free, kind: force, values: [0, 0, 0, 0], dT: 100}\n"


def rect_yaml(path, k=(0.0, 0.0, K3), nx=12, ny=8, material=None, turn=False, header="", dehom=FREE_CASE):
    """Write the quad9 rectangle SG, turned by +90 deg about x1 ((x2, x3) -> (-x3, x2)) with turn."""
    xs, ys = np.linspace(0.0, H, 2 * nx + 1), np.linspace(-B / 2, B / 2, 2 * ny + 1)
    nid = lambda i, j: j * (2 * nx + 1) + i
    nodes = [(-y, x) if turn else (x, y) for y in ys for x in xs]
    cells = [[nid(i, j), nid(i + 2, j), nid(i + 2, j + 2), nid(i, j + 2), nid(i + 1, j), nid(i + 2, j + 1),
              nid(i + 1, j + 2), nid(i, j + 1), nid(i + 1, j + 1)]
             for j in range(0, 2 * ny, 2) for i in range(0, 2 * nx, 2)]
    lines = ["msg: solid", "n_model: 1", "refined: 0"] + ([header] if header else [])
    if k is not None:
        lines.append("curvature: [%r, %r, %r]" % tuple(float(v) for v in k))
    lines += ["nodes:"] + ["- [%.17g, %.17g, 0.0]" % p for p in nodes]
    lines += ["cells:"] + ["- [%s]" % ", ".join(map(str, c)) for c in cells]
    lines += ["mat_id: [%s]" % ", ".join(["1"] * len(cells)), "materials:"]
    lines.append("  1: " + (material or "{type: 0, E: %r, nu: %r, density: %r, cte: %r}" % (E, NU, RHO, ALPHA)))
    if material:
        frame = "- [0, 0, 1, 1, 0, 0, 0, 1, 0]" if not turn else "- [0, 0, 1, 0, 1, 0, -1, 0, 0]"
        lines += ["orientation:"] + [frame] * len(cells)
    path.write_text("\n".join(lines) + "\n" + (dehom or ""))
    return str(path)


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b))) / max(float(np.max(np.abs(b))), 1e-300)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    d = tmp_path_factory.mktemp("curvature")
    out = {}
    for name, kw in {"none": dict(k=None), "zero": dict(k=(0.0, 0.0, 0.0)), "k3": {},
                     "k2": dict(k=(0.0, -K3, 0.0), turn=True),
                     "ortho": dict(material=ORTHO, nx=6, ny=4)}.items():
        path = rect_yaml(d / ("%s.yaml" % name), **kw)
        homo = msg_homo(path)
        out[name] = dict(path=path, homo=homo, dehom=msg_dehom(path, homo=homo)[0])
    return out


def test_zero_curvature_is_the_prismatic_route(runs):
    a, b = runs["none"]["homo"], runs["zero"]["homo"]
    assert b.get("curvature") is None
    assert np.array_equal(a["const_law"], b["const_law"])
    assert np.array_equal(a["thermal"]["resultants"], b["thermal"]["resultants"])
    assert np.array_equal(runs["none"]["dehom"]["stress"], runs["zero"]["dehom"]["stress"])


def test_curved_law_against_independent_solve(runs):
    K = runs["k3"]["homo"]["const_law"]
    assert np.array_equal(runs["k3"]["homo"]["curvature"], [0.0, 0.0, K3])
    assert rel(K, K.T) <= 1e-14
    assert rel(np.diag(K), K_INDEPENDENT) <= 2e-6
    assert np.diag(K)[0] < E * H * B                         # the curved EA is below E S


def test_isotropic_free_expansion_is_exact(runs):
    th = runs["k3"]["homo"]["thermal"]
    exact = ALPHA * np.array([1.0 - K3 * H / 2, 0.0, 0.0, 0.0])
    assert np.max(np.abs((th["strains"] - exact) * [1.0, H, H, H])) <= 1e-12 * ALPHA     # curvatures times H
    assert th["reciprocity"] <= 1e-12
    d = runs["k3"]["dehom"]
    assert np.max(np.abs(d["stress"])) <= 1e-12 * E * ALPHA * 100 / (1 - 2 * NU)
    assert np.max(np.abs(d["strain"][:, :3] - ALPHA * 100)) <= 1e-12 * ALPHA * 100


def test_orthotropic_spring_in_is_exact(runs):
    a11, a22 = -0.5e-6, 3.0e-5
    exact = np.array([a11 - K3 * a22 * H / 2, 0.0, 0.0, K3 * (a11 - a22)])
    assert np.max(np.abs((runs["ortho"]["homo"]["thermal"]["strains"] - exact) * [1.0, H, H, H])) <= 1e-12 * a22
    assert np.max(np.abs(runs["ortho"]["dehom"]["stress"])) <= 1e-12 * 1.4e11 * 3e-5 * 100


def test_k2_is_k3_on_the_turned_section(runs):
    T = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]], float)   # k2' = -k3, k3' = k2
    a, b = runs["k3"]["homo"], runs["k2"]["homo"]
    assert rel(b["const_law"], T @ a["const_law"] @ T.T) <= 1e-13
    assert rel(b["thermal"]["resultants"], T @ a["thermal"]["resultants"]) <= 1e-12
    assert np.max(np.abs(runs["k2"]["dehom"]["stress"])) <= 1e-12 * E * ALPHA * 100 / (1 - 2 * NU)


def test_mass_per_unit_length_of_the_reference_line(runs):
    m = runs["k3"]["homo"]["mass"]["mass_per_length"]
    assert rel(m, RHO * H * B * (1.0 - K3 * H / 2)) <= 1e-13
    assert rel(runs["zero"]["homo"]["mass"]["mass_per_length"], RHO * H * B) <= 1e-13


@pytest.mark.parametrize("kw, words", [
    (dict(header="refined: 1"), "no thermal terms"),
    (dict(k=(0.1, 0.0, K3)), "twist k1"),
    (dict(k=(0.0, 0.0, 20.0)), "center of curvature"),
])
def test_refusals(tmp_path, kw, words):
    header = kw.pop("header", "")
    path = rect_yaml(tmp_path / "bad.yaml", nx=2, ny=2, dehom=None, **kw)
    if header:                                              # replace refined: 0
        text = open(path).read().replace("refined: 0\n", "")
        open(path, "w").write(text.replace("n_model: 1\n", "n_model: 1\n%s\n" % header))
    with pytest.raises(InputError, match=words):
        msg_homo(path)


def test_curvature_needs_three_values(tmp_path):
    path = rect_yaml(tmp_path / "two.yaml", nx=2, ny=2, dehom=None)
    open(path, "w").write(open(path).read().replace("curvature: [0.0, 0.0, -2.0]", "curvature: [0.0, -2.0]"))
    with pytest.raises(InputError, match="curvature"):
        msg_homo(path)


# ---- curved refined (Timoshenko) law

ELASTIC = "{type: 0, E: %r, nu: %r, density: %r}"


def refined_yaml(path, k, nu, nx=8, ny=6):
    """The rectangle with refined: 1 and an isotropic material without cte."""
    p = rect_yaml(path, k=k, nx=nx, ny=ny, material=None, dehom=None)
    text = open(p).read().replace("refined: 0", "refined: 1")
    open(p, "w").write(text.split("  1: ")[0] + "  1: " + ELASTIC % (E, nu, RHO) + "\n")
    return p


def golovin(h, b, R0, E_mod, ng=200):
    """Exact in-plane compliance (F1, F2, M3) of a curved bar, nu = 0, section r in [R0, R0 + h], per unit length of
    the reference line r = R0: end force in sin(theta), end force in cos(theta) and pure bending."""
    ri, ro = R0, R0 + h
    xg, wg = np.polynomial.legendre.leggauss(ng)
    r, w = 0.5 * (ro - ri) * xg + 0.5 * (ro + ri), 0.5 * (ro - ri) * wg
    abc = np.linalg.svd(np.array([[2 * x, -2 / x ** 3, 1 / x] for x in (ri, ro)]))[2][-1]
    p = 2 * abc[0] * r - 2 * abc[1] / r ** 3 + abc[2] / r
    q = 6 * abc[0] * r + 2 * abc[1] / r ** 3 + abc[2] / r
    m = np.linalg.svd(np.array([[1 / x ** 2, 2.0, 1 + 2 * np.log(x)] for x in (ri, ro)]))[2][-1]
    sr = np.array([0 * r, p, m[0] / r ** 2 + 2 * m[1] + m[2] * (1 + 2 * np.log(r))])
    st = np.array([0 * r, q, -m[0] / r ** 2 + 2 * m[1] + m[2] * (3 + 2 * np.log(r))])
    tau = np.array([-p, 0 * r, 0 * r])
    wt = b * w * r / R0
    energy = (np.einsum("ir,jr,r->ij", sr, sr, wt) + np.einsum("ir,jr,r->ij", st, st, wt)) / E_mod \
        + np.einsum("ir,jr,r->ij", tau, tau, wt) / (E_mod / 2.0)
    res = np.array([[b * np.sum(w * st[i]) for i in range(3)], [b * np.sum(w * tau[i]) for i in range(3)],
                    [-b * np.sum(w * (r - R0) * st[i]) for i in range(3)]])
    Li = np.linalg.inv(res)
    return Li.T @ energy @ Li


def energy_error(S, S_ref):
    """Largest relative energy error over all states, max |eig(S_ref^-1/2 S S_ref^-1/2) - 1|."""
    w, V = np.linalg.eigh(0.5 * (S_ref + S_ref.T))
    X = V @ np.diag(w ** -0.5) @ V.T
    return float(np.abs(np.linalg.eigvalsh(X @ (0.5 * (S + S.T)) @ X) - 1.0).max())


def section_operators(path):
    """Scaled operators of the section of a yaml, OpenSG's own assembly."""
    sg = read_sg(path)
    C_ess, _, _ = material_arrays(sg, 1)
    E_unit = unit_scale(jnp.max(jnp.abs(C_ess)))
    pts = np.array(sg.nodes, float)[:, :2]
    L = float(np.ptp(pts, axis=0).max())
    k = beam_curvature(sg, 1, 1, pts)
    kL = np.zeros(3) if k is None else np.asarray(k) * L
    report = detect_periodicity(pts, type_groups(sg.cells), macro_axes(1, 2), 3, sg.aperiodic, mesh_axes=None,
                                verbose=False)
    batches = build_batches(sg.cells, pts / L, 2)
    pc, dof_map, n, _, _ = periodic_remap(pts, [np.asarray(b["cells"], np.int64) for b in batches], 1, report=report)
    S = solid_system(batches, pc, n, C_ess / E_unit, 1, 2, False, None if k is None else kL)
    rows = [rigid_body_rows(pts / L, dof_map, b["x_end"], b["dphi_dxi_qnp"], b["phi_qn"], b["W_q"],
                            b["periodic_cells"]) for b in batches]
    Psi, C_rows = np.asarray(rows[-1][0]), np.asarray(sum(r[1] for r in rows))
    ops = dict(n=n, kL=kL, L=L, E_unit=float(E_unit), Psi=Psi, C=C_rows, E=assemble_csr(S["J"], n),
               Dhl=operator_matrix(S, trial="1"), Dll=operator_matrix(S, trial="1", test="1"))
    ops["law"], ops["info"] = curved_timoshenko(ops["E"], ops["Dhl"], ops["Dll"], Psi, np.repeat(C_rows[0::3, 0], 3),
                                                kL)
    return ops


def lagrange_1d(ne, length, p=4):
    """Degree-p Lagrange elements on [0, length]: node count and a function of an element range returning the
    global mass, gradient (int N N'^T) and stiffness matrices."""
    nn, h = p * ne + 1, length / ne
    xi = np.linspace(-1.0, 1.0, p + 1)
    xg, wg = np.polynomial.legendre.leggauss(p + 3)
    Me, Ge, Se = (np.zeros((p + 1, p + 1)) for _ in range(3))
    for t, wq in zip(xg, wg):
        N, dN = np.ones(p + 1), np.zeros(p + 1)
        for a in range(p + 1):
            o = [xi[m] for m in range(p + 1) if m != a]
            den = np.prod([xi[a] - v for v in o])
            N[a] = np.prod([t - v for v in o]) / den
            dN[a] = sum(np.prod([t - v for v in o if v != vv]) for vv in o) / den * 2.0 / h
        Me += wq * h / 2 * np.outer(N, N)
        Ge += wq * h / 2 * np.outer(N, dN)
        Se += wq * h / 2 * np.outer(dN, dN)

    def glob(elems):
        out = []
        for Xe in (Me, Ge, Se):
            idx = [np.arange(p * e, p * e + p + 1) for e in elems]
            r = np.concatenate([np.repeat(i, p + 1) for i in idx])
            c = np.concatenate([np.tile(i, p + 1) for i in idx])
            out.append(sp.csr_matrix((np.tile(Xe.ravel(), len(idx)), (r, c)), shape=(nn, nn)))
        return out
    return nn, h, glob


def ring_sector_energies(ops, length=14.0, seg=(6.0, 8.0), ne=14):
    """3-D and beam energies of the segment seg of a ring sector clamped at s = 0, six end loads (scaled units).

    3-D stiffness K = M1 (x) E + G1 (x) D_hl + G1^T (x) D_hl^T + S1 (x) D_ll; the section resultants follow from
    statics of the part beyond s. Returns W_3D and W_beam (6, 6), the energy of each pair of load cases."""
    n, R0 = ops["n"], -1.0 / ops["kL"][2]
    nn, h, glob = lagrange_1d(ne, length)
    E_uu, Dhl, Dll = ops["E"], ops["Dhl"], ops["Dll"]
    stiff = lambda M1, G1, S1: sp.kron(M1, E_uu) + sp.kron(G1, Dhl) + sp.kron(G1.T, Dhl.T) + sp.kron(S1, Dll)
    K = stiff(*glob(range(ne))).tocsc()
    x2, x3, C = ops["Psi"][2::3, 3], -ops["Psi"][1::3, 3], ops["C"]
    loads = np.zeros((n, 6))
    loads[:, :4] = C[:, :4]
    loads[0::3, 4], loads[0::3, 5] = C[0::3, 0] * x3, -C[0::3, 0] * x2
    f = loads.reshape(-1, 3, 6)
    R_end = np.vstack([f.sum(0), np.sum(x2[:, None] * f[:, 2] - x3[:, None] * f[:, 1], 0),
                       np.sum(x3[:, None] * f[:, 0], 0), -np.sum(x2[:, None] * f[:, 0], 0)])

    def frame(s):
        t = s / R0
        return R0 * np.array([np.cos(t), np.sin(t), 0.0]), \
            np.array([[-np.sin(t), np.cos(t), 0.0], [np.cos(t), np.sin(t), 0.0], [0.0, 0.0, -1.0]])
    X_e, B_e = frame(length)

    def resultants(s, R):
        X, Bm = frame(s)
        P = B_e.T @ R[:3]
        return np.concatenate([Bm @ P, Bm @ (B_e.T @ R[3:] + np.cross(X_e - X, P))])
    free = np.arange(n, nn * n)
    F = np.zeros((nn * n, 6))
    F[(nn - 1) * n:] = loads
    U = np.zeros((nn * n, 6))
    U[free] = spla.splu(K[free][:, free]).solve(F[free])
    W3 = 0.5 * U.T @ (stiff(*glob(range(int(round(seg[0] / h)), int(round(seg[1] / h))))) @ U)
    xg, wg = np.polynomial.legendre.leggauss(12)
    sq, wq = 0.5 * (seg[1] - seg[0]) * xg + 0.5 * (seg[1] + seg[0]), 0.5 * (seg[1] - seg[0]) * wg
    Rq = np.array([[resultants(s, R_end[:, c]) for c in range(6)] for s in sq])
    Wb = 0.5 * np.einsum("q,qir,rt,qjt->ij", wq, Rq, np.linalg.inv(ops["law"]), Rq)
    return 0.5 * (W3 + W3.T), Wb


def test_curved_refined_prismatic_limit(tmp_path):
    straight = msg_homo(refined_yaml(tmp_path / "straight.yaml", None, NU))["const_law"]
    ops = section_operators(refined_yaml(tmp_path / "zero.yaml", None, NU))
    law = scale_back(dict(const_law=ops["law"]), 1, ops["L"], ops["E_unit"])["const_law"]
    assert rel(law, straight) <= 1e-12
    tiny = msg_homo(refined_yaml(tmp_path / "tiny.yaml", (0.0, 0.0, -1e-12), NU))
    assert tiny["V1"] is None
    assert rel(tiny["const_law"], straight) <= 1e-9


@pytest.mark.parametrize("ratio", [2.0, 10.0])
def test_curved_refined_against_golovin(tmp_path, ratio):
    k3 = -1.0 / (ratio * H)
    law = msg_homo(refined_yaml(tmp_path / "bar.yaml", (0.0, 0.0, k3), 0.0))["const_law"]
    assert rel(law, law.T) <= 1e-14
    S = np.linalg.inv(law)
    assert np.max(np.abs(S[np.ix_([0, 1, 5], [2, 3, 4])])) <= 1e-10 * np.max(np.abs(S))
    assert energy_error(S[np.ix_([0, 1, 5], [0, 1, 5])], golovin(H, B, 1.0 / abs(k3), E)) <= 1e-4    # mesh only


def test_curved_refined_against_ring_sector(tmp_path):
    ops = section_operators(refined_yaml(tmp_path / "ring.yaml", (0.0, 0.0, -1.0 / (5.0 * H)), NU, nx=4, ny=3))
    assert ops["info"]["residual"] <= 1e-10 and ops["info"]["lagrange"] <= 1e-8
    W3, Wb = ring_sector_energies(ops)
    for block in ([0, 1, 5], [2, 3, 4]):                     # in-plane F1 F2 M3, out-of-plane F3 M1 M2
        assert energy_error(Wb[np.ix_(block, block)], W3[np.ix_(block, block)]) <= 1e-5


def test_curved_refined_refusals(tmp_path):
    path = refined_yaml(tmp_path / "dehom.yaml", (0.0, 0.0, K3), NU, nx=2, ny=2)
    open(path, "a").write("dehom:\n  cases:\n  - {case: f, kind: force, values: [1, 0, 0, 0, 0, 0]}\n")
    with pytest.raises(InputError, match="no dehomogenization"):
        msg_dehom(path)
