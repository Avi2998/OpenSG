"""test_curvature.py -- the initially curved classical beam section (yaml key curvature), msg: solid 2-D beam SG.

Every reference is exact or independent of OpenSG:
  free thermal expansion    a homogeneous section with a uniform free thermal strain a (constant in the beam frame)
                            is stress free; the gauge <w> = 0 then gives the beam strains per unit temperature
                            [a11 - k3 a22 xbar2, 0, 0, k3 (a11 - a22)] (k2 = 0, xbar2 the area centroid), exact on
                            any mesh because the warping is linear
  independent solve         the 60 x 40 mm aluminium rectangle, R = 0.5 m, reference on the inner surface, solved by
                            an independent curved-section code (TRI6, 2475 warping dofs, the same gauge)
  turned section            turning the section by 90 deg about x1 turns k3 into k2 and permutes the law
"""
import numpy as np
import pytest

from opensg.sg_dehom import msg_dehom
from opensg.sg_errors import InputError
from opensg.sg_homo import msg_homo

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
    (dict(header="refined: 1"), "classical model"),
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
