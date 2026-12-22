# Beam model (`n_model: 1`)

Notation: $\epsilon$ is the small parameter and $\varepsilon$ a strain. $\langle\langle\cdot\rangle\rangle$ is the
integral over the SG and $(\cdot)'$ the derivative along $x_1$. The SG problem is that of {doc}`basics`.

## SG and macro strains

The beam keeps the macro coordinate $x_1$ along its reference line, with $x_2, x_3$ in the cross-section. Its SG is
a 2D cross-section in $(y_2, y_3)$, or a 3D segment that is heterogeneous along the span (Yu 2025, Sec. 1.11).

| model | macro strains | law |
|---|---|---|
| Euler-Bernoulli | $\bar\varepsilon = [\gamma_{11}\ \kappa_1\ \kappa_2\ \kappa_3]^T$ | $4\times4$ |
| Timoshenko | $[\gamma_{11}\ 2\gamma_{12}\ 2\gamma_{13}\ \kappa_1\ \kappa_2\ \kappa_3]^T$ | $6\times6$ |

$\gamma_{11}$ is the extension, $\kappa_1$ the twist and $\kappa_2, \kappa_3$ the bending curvatures (Yu 2025,
Sec. 7.2). The Timoshenko order is 1 extension, 2 and 3 transverse shear, 4 twist, 5 and 6 bending, and it pairs with
the forces $[F_1\ F_2\ F_3\ M_1\ M_2\ M_3]$ (Yu et al. 2012, Eq. 113).

## Operators

The macro strains give the local strains $\Gamma_{11} = \gamma_{11} + x_3\kappa_2 - x_2\kappa_3$,
$2\Gamma_{12} = -x_3\kappa_1$ and $2\Gamma_{13} = x_2\kappa_1$, with $x_\alpha = \epsilon y_\alpha$ (Yu 2025,
Secs. 6.3.2 and 7.2):

$$
\Gamma_\varepsilon =
\begin{bmatrix}
1 & 0 & x_3 & -x_2 \\
0 & 0 & 0 & 0 \\
0 & 0 & 0 & 0 \\
0 & 0 & 0 & 0 \\
0 & x_2 & 0 & 0 \\
0 & -x_3 & 0 & 0
\end{bmatrix}.
$$

Implementation: `sg_gamma._macro_Ge` (`n_model` 1, $x_2, x_3$ the last two coordinates of the SG).

$\Gamma_h$ is that of {doc}`basics`: a 2D SG has no $\partial_1$ terms, a 3D segment keeps them. $\Gamma_l$ carries
the derivative along $x_1$ (Yu 2025, Secs. 6.3.2 and 7.2):

$$
\Gamma_l =
\begin{bmatrix}
\partial/\partial x_1 & 0 & 0 \\
0 & 0 & 0 \\
0 & 0 & 0 \\
0 & 0 & 0 \\
0 & 0 & \partial/\partial x_1 \\
0 & \partial/\partial x_1 & 0
\end{bmatrix}.
$$

Implementation: `sg_gamma._operator_rows`, operator 1.

## Constraints

The beam displacement is the average displacement of the section, and the beam rotation about $x_1$ its average
rotation. This gives four constraints (Yu 2025, Sec. 6.3.1):

$$
\langle w_i \rangle = 0, \qquad \langle w_{2|3} - w_{3|2} \rangle = 0 ,
$$

where $(\cdot)_{|j}$ is the derivative with respect to $y_j$.

Implementation: `sg_constraints.rigid_body_rows`.

## Euler-Bernoulli law

The zeroth-order problem of {doc}`basics` with this $\Gamma_\varepsilon$ gives $V_0$ and the $4\times4$ law
$\bar C = (D_{\varepsilon\varepsilon} + V_0^T D_{h\varepsilon})/\omega$, which may couple all four modes (Yu 2025,
Sec. 6.3.2). $\omega = 1$ for a cross-section and the length of the segment for a 3D SG.

## Initially curved section

A 2D cross-section of a beam whose reference line has the initial curvatures $k_2, k_3$ (yaml key `curvature:
[k1, k2, k3]`, the reference line through the SG origin) uses the curved operators of Yu et al. (2002) and Yu et al.
(2012), here without the twist $k_1$. The position $r(x_1) + x_2 b_2 + x_3 b_3$ gives the metric

$$
\sqrt{g} = 1 - x_2 k_3 + x_3 k_2 ,
$$

and every SG integral takes the weight $\sqrt{g}\,dA$. The rows 11, 13, 12 of $\Gamma_\varepsilon$ are divided by
$\sqrt{g}$, and the derivative of the fluctuation along $x_1$ becomes $(w' + k \times w)/\sqrt{g}$, which adds the
operator

$$
\Gamma_R\, w = \frac{1}{\sqrt{g}}
\begin{bmatrix}
k_2 w_3 - k_3 w_2 & 0 & 0 & 0 & -k_2 w_1 & k_3 w_1
\end{bmatrix}^T
$$

to $\Gamma_h w$ (Voigt order 11 22 33 23 13 12). The constraints, the Euler-Bernoulli law and the thermal resultants
keep their form, and $k = 0$ is the prismatic section. The solve takes $k L$ with the lengths divided by $L$. The
mass is per unit length of the reference line. `refined: 1` gives the curved Timoshenko law below. Refused for now:
$k_1 \neq 0$, a 3D SG, `msg: shell` and the nonlinear route, a center of curvature inside the section ($\sqrt{g}
\le 0$ at a node), and with `refined: 1` the thermal law and the dehomogenization.

Implementation: `sg_gamma.curved_metric`, `sg_gamma.curve_Ge`, `sg_gamma.curved_B`, `sg_homo.beam_curvature`.

## Timoshenko law

The fluctuation gets a first-order part, $V = V_0\bar\varepsilon + V_1$, driven by $\bar\varepsilon'$ through
$\Gamma_l$ (Yu 2025, Sec. 6.3.3). With the blocks

$$
D_{hl} = \left\langle\!\left\langle (\Gamma_h S)^T C\, (\Gamma_l S) \right\rangle\!\right\rangle, \quad
D_{ll} = \left\langle\!\left\langle (\Gamma_l S)^T C\, (\Gamma_l S) \right\rangle\!\right\rangle, \quad
D_{l\varepsilon} = \left\langle\!\left\langle (\Gamma_l S)^T C\, \Gamma_\varepsilon \right\rangle\!\right\rangle ,
$$

the second-order energy in $V_1$ is

$$
2U^* = V_1^T E\, V_1 + 2 V_1^T D_S\, \bar\varepsilon', \qquad
D_S = D_{hl} V_0 - D_{hl}^T V_0 - D_{l\varepsilon} .
$$

Its minimum under the four constraints is $V_1 = V_{1S}\,\bar\varepsilon'$, one more solve with the same $E$. The
energy correct to the second order is (Yu 2025, Sec. 6.3.3)

$$
2U = \bar\varepsilon^T A\, \bar\varepsilon + 2\bar\varepsilon^T B\, \bar\varepsilon' + \bar\varepsilon'^T C_1\,
\bar\varepsilon' + 2\bar\varepsilon^T D\, \bar\varepsilon'' ,
$$

$$
A = V_0^T D_{h\varepsilon} + D_{\varepsilon\varepsilon}, \quad
B = V_0^T D_{hl} V_0 + D_{l\varepsilon}^T V_0, \quad
C_1 = V_{1S}^T \left(D_{hl} V_0 + D_{hl}^T V_0 + D_{l\varepsilon}\right) + V_0^T D_{ll} V_0 ,
$$

with $C_1$ taken symmetric. The Timoshenko strains enter through $\bar\varepsilon = \bar\varepsilon_t + Q\gamma'$,
with $\gamma = [2\gamma_{12}\ 2\gamma_{13}]^T$ and (Yu 2025, Sec. 6.3.3)

$$
Q = \begin{bmatrix} 0 & 0 \\ 0 & 0 \\ 0 & -1 \\ 1 & 0 \end{bmatrix}.
$$

The beam equilibrium equations remove the derivatives, and the energy takes the Timoshenko form

$$
2U = \bar\varepsilon_t^T X\, \bar\varepsilon_t + 2\, \bar\varepsilon_t^T Y \gamma + \gamma^T G_s\, \gamma ,
$$

$$
G_s^{-1} = Q^T A^{-1} \left( C_1 - B^T A^{-1} B \right) A^{-1} Q, \qquad
Y = B^T A^{-1} Q\, G_s, \qquad
X = A + Y G_s^{-1} Y^T .
$$

$X$, $Y$ and $G_s$ are the $4\times4$, $4\times2$ and $2\times2$ blocks of the Timoshenko $6\times6$, reordered into
the beam order. Yu (2025, Sec. 6.3.3) writes $G_s^{-1} = Q^T A^{-1} C_1 A^{-1} Q$. The implementation subtracts
$B^T A^{-1} B$ from $C_1$.

Implementation: `sg_assembly.gamma_l_columns` ($D_{hl}V_0$, $D_{hl}^TV_0$, $D_{l\varepsilon}$,
$V_0^TD_{ll}V_0$), `sg_constitutive.timoshenko_rhs`, `sg_constitutive.timoshenko`,
`sg_constitutive.timoshenko_from_blocks`.

## Curved Timoshenko law

For an initially curved section the second-order expansion above is not used. Matched to a 3D model of a curved
bar, it is first order in $hk$ in the out-of-plane shear compliance and depends on the reference point. The law is
instead defined by the energy per unit length on the exact central states of a bar of constant curvature, with no
expansion in $h/l$ or $hk$.

On a 1D equilibrium state $R' = \mathcal{K} R$, $R = [F_1\ F_2\ F_3\ M_1\ M_2\ M_3]^T$ and
$\mathcal{K} = \begin{bmatrix} -\tilde k & 0 \\ -\tilde e_1 & -\tilde k \end{bmatrix}$ from
$F' + k\times F = 0$, $M' + k\times M + e_1\times F = 0$, the displacement in the local triad is

$$
u = G\, q(x_1) + W R(x_1), \qquad q' = -\mathcal{K}^T q + S R ,
$$

with $G$ the six rigid section fields, $q$ the section translation and rotation and $W$ the warping per resultant.
The rigid fields carry no strain, so $\Gamma = (\Gamma_l G S + \Gamma_H W + \Gamma_l W \mathcal{K}) R$, and for every
$R$

$$
\begin{aligned}
E W + (D_{hl} - D_{hl}^T) W \mathcal{K} - D_{ll} W \mathcal{K}^2 + D_{hl} G S - D_{ll} G S \mathcal{K}
+ C_g \Lambda &= 0, \\
G^T \left( D_{ll} G S + D_{hl}^T W + D_{ll} W \mathcal{K} \right) &= I, \\
C_g^T W &= 0 ,
\end{aligned}
$$

3D equilibrium, end-face forces equal to $R$, and the gauge ($C_g$ the area-weighted rigid fields). The rigid
projections of the first equation are the 1D equilibrium equations, so $\Lambda = 0$ and the system, $6n + 72$
unknowns, is square. Here $D_{hl}$ and $D_{ll}$ are the full operators of the curved section (not applied to $V_0$).
The energy per unit length of the reference line is $\tfrac12 R^T \Sigma R$ with

$$
\Sigma = W^T E\, W + W^T D_{hl} X_1 + X_1^T D_{hl}^T W + X_1^T D_{ll} X_1, \qquad X_1 = G S + W \mathcal{K},
$$

and the Timoshenko law is $\Sigma^{-1}$ in the order $[\gamma_{11}\ 2\gamma_{12}\ 2\gamma_{13}\ \kappa_1\ \kappa_2\
\kappa_3]$. $\Sigma$ does not depend on the gauge or on the reference point. The kinematic $S$ does, and is not
symmetric at $O(hk)$, so it is not used as the compliance. At $k = 0$ the law equals the Timoshenko law above.
Checks (`tests/unit/test_curvature.py`): the prismatic limit, Golovin's exact curved bar in-plane (Timoshenko and
Goodier, sections 29 and 31), and a 3D ring sector built on the same section operators, in-plane and out-of-plane.

Implementation: `sg_assembly.operator_matrix` ($D_{hl}$, $D_{ll}$), `sg_constitutive.beam_equilibrium_matrix`,
`sg_constitutive.curved_timoshenko`.

## 3D segment

A 3D SG along $x_1$ models a beam whose section changes along the span, with the same $\Gamma_\varepsilon$ and the
$\partial_1$ terms of $\Gamma_h$ kept.

- **Periodic segment.** The two end faces are tied as a periodic pair ({doc}`constraints`) and $\omega$ is the length
  of the segment.
- **Aperiodic (tapered) segment.** Each end face is homogenized as a 2D SG. Its $V_0$ and $V_1$ are prescribed on
  the end nodes of the segment, and the interior is solved with these boundary values. The ends remove the rigid
  motions, so no constraint row is added. The law is divided by the segment length (Bagla et al. 2025b).

Implementation: `sg_homo.homo_solid`, `sg_constraints.boundary_values`, `sg_constitutive.tapered_timoshenko`.

## Dehomogenization

The six Timoshenko strains give $\bar\varepsilon$ and $\bar\varepsilon'$ through $\bar\varepsilon =
\bar\varepsilon_t + Q\gamma'$ and the beam equilibrium equations (Yu et al. 2012, Eqs. 112 to 116). The fluctuation
keeps its first-order term (Yu 2025, Sec. 6.3.3)

$$
w = S \left( V_0\, \bar\varepsilon + V_{1S}\, \bar\varepsilon' \right),
$$

and Eq. {eq}`eq-strain` with $w$ and $w'$ gives the local strain.

Implementation: `sg_dehom.dehom_solid`.

## References

- Bagla, A., Camarena, E., and Yu, W. (2025b). Timoshenko beam modeling of realistic wind turbine blades using
  mechanics of structure genome. In *Proceedings of the ASME 2025 International Mechanical Engineering Congress and
  Exposition (IMECE2025)*, Memphis, TN, Paper IMECE2025-167634. <https://doi.org/10.1115/IMECE2025-167634>
- Yu, W., Hodges, D. H., Volovoi, V. V., and Cesnik, C. E. S. (2002). On Timoshenko-like modeling of initially
  curved and twisted composite beams. *International Journal of Solids and Structures*, 39, 5101–5121.
- Timoshenko, S. P., and Goodier, J. N. (1970). *Theory of elasticity*, 3rd ed. McGraw-Hill, New York.
- Yu, W. (2025). *Multiscale structural mechanics: Top-down modeling of composite structures using mechanics of
  structure genome*. John Wiley & Sons, Hoboken, NJ. <https://doi.org/10.1002/9781119092704>
- Yu, W., Hodges, D. H., and Ho, J. C. (2012). Variational asymptotic beam sectional analysis – an updated version.
  *International Journal of Engineering Science*, 59, 40–64. <https://doi.org/10.1016/j.ijengsci.2012.03.006>
