function [xdot, forces] = wigley_demo_fossen_mss(x, ui)
% WIGLEY_DEMO_FOSSEN_MSS - 6-DOF Vectorial Fossen Marine Craft Model (MSS Compatible)
% Vessel : wigley_demo (Model Scale (1:1))
% Frame  : Fossen SNAME / NED (+x_b fwd bow, +y_b stbd, +z_b down about midship WL CO)
%
% Inputs:
%   x  = [u v w p q r xn yn zn phi theta psi delta]' (13x1 state vector)
%   ui = [delta_cmd_rad, n_rps, uc_ned, vc_ned]'     (2x1 or 4x1 input; default [0, 9.3995, 0, 0])

if nargin < 2 || isempty(ui), ui = [0; 9.39946]; end
nu = x(1:6);
eta = x(7:12);
delta = x(13);
delta_cmd = ui(1);
n_rps = ui(2);
if numel(ui) >= 4
    vc_ned = [ui(3); ui(4); 0];
else
    vc_ned = [0; 0; 0];
end

L_WL = 3.014; RHO = 999.103; G_ACC = 9.81;
MASS = 75.825; DRAFT = 0.18837; U0 = 1.452;

M_RB = [
    75.82544 0 0 -0 6.70107 -0;
    0 75.82544 0 -6.70107 -0 -0.00026;
    0 0 75.82544 0 0.00026 -0;
    0 -6.70107 0 1.43531 0 2e-05;
    6.70107 0 0.00026 0 43.64303 0;
    -0 -0.00026 0 2e-05 0 43.05082
];
M_A  = [
    1.62548 0 0 0 0 0;
    0 156.64939 0 -8.2093 0 -0.27298;
    0 0 53.9027 0 -0.02499 0;
    0 -8.2093 0 0.63607 0 0.09817;
    0 0 -0.02499 0 15.62937 0;
    0 -0.27298 0 0.09817 0 115.09921
];
D_L  = [
    1.00305 0 0 0 0 0;
    0 103.81362 0 7.82236 0 -39.79369;
    0 0 102.79944 0 -0.01558 0;
    0 -7.82236 0 1.33011 0 2.82061;
    0 0 -0.01558 0 47.71272 0;
    0 -66.67848 0 -2.82061 0 166.69973
];
G_lin = [
    0 0 0 0 0 0;
    0 0 0 0 0 0;
    0 0 5922.9712 0 -1.83872 0;
    0 0 0 43.95354 0 0;
    0 0 -1.83872 0 2694.714 0;
    0 0 0 0 0 0
];

% Irrotational ocean current kinematics (Fossen 2011 Ch. 8): nu_r = nu - nu_c, nu_c_dot = [-S(omega)*vc_b; 0]
[R_nb, ~] = local_rot6(eta);
vc_b = R_nb' * vc_ned;
nu_c = [vc_b; 0; 0; 0];
nu_r = nu - nu_c;
om = nu(4:6);
nu_c_dot = [-cross(om, vc_b); 0; 0; 0];

% Skew-symmetric Coriolis C_RB(nu) & C_A(nu_r) (Fossen Theorem 3.2)
C_RB = local_m2c(M_RB, nu);
C_A  = local_m2c(M_A, nu_r);

% Linear + nonlinear surge & Hoerner 41-station cross-flow damping on relative water velocity nu_r
dl_vec = D_L * nu_r;
u = nu_r(1);
dl_vec(1) = (1.0030476)*u + (6.7576617e-21)*abs(u)*u + (1.7340601)*(u^3);

xs = [-1.507 -1.43165 -1.3563 -1.28095 -1.2056 -1.13025 -1.0549 -0.97955 -0.9042 -0.82885 -0.7535 -0.67815 -0.6028 -0.52745 -0.4521 -0.37675 -0.3014 -0.22605 -0.1507 -0.07535 0 0.07535 0.1507 0.22605 0.3014 0.37675 0.4521 0.52745 0.6028 0.67815 0.7535 0.82885 0.9042 0.97955 1.0549 1.13025 1.2056 1.28095 1.3563 1.43165 1.507]';
t_cd = [0.237996 0.210583 0.202247 0.192796 0.182274 0.174167 0.166891 0.160095 0.153835 0.148776 0.144296 0.140068 0.136321 0.13325 0.130268 0.127886 0.125897 0.124291 0.123341 0.122609 0.122456 0.122565 0.123221 0.124324 0.125821 0.127798 0.1303 0.133261 0.136572 0.140046 0.144264 0.148765 0.153998 0.160095 0.166978 0.174014 0.182078 0.192479 0.230555 0.208835 0.236652]';
dx = zeros(size(xs));
dx(2:end-1) = 0.5 * (xs(3:end) - xs(1:end-2));
dx(1) = 0.5 * (xs(2) - xs(1)); dx(end) = 0.5 * (xs(end) - xs(end-1));
w_strip = 0.5 * RHO * (t_cd .* dx);
z_cf = 0.42 * DRAFT;
v_loc = nu_r(2) + xs * nu_r(6) - z_cf * nu_r(4);
av_v = abs(v_loc) .* v_loc;
Y_cf = -sum(w_strip .* av_v);
N_cf = -sum((xs .* w_strip) .* av_v);
K_cf = -z_cf * Y_cf + (-0.19814) * abs(nu_r(4)) * nu_r(4);
x_cf_diss = 0.045 * RHO * L_WL * DRAFT * u * ((nu_r(2)^2 + (0.25*L_WL*nu_r(6))^2) / sqrt(u^2 + nu_r(2)^2 + 1e-6));
d_nl = [x_cf_diss; -Y_cf; 0; -K_cf; 0; -N_cf];

% Restoring g(eta) with 5th-order large-angle GZ(phi)
g_vec = G_lin * eta;
phi_c = max(min(eta(4), 1.05), -1.05);
gz = 0.059089*phi_c + (0.016695)*phi_c^3 + (-0.008571)*phi_c^5;
g_vec(4) = MASS * G_ACC * gz;

% Nonsingular C^2 4-Quadrant Propulsor (Wageningen beta_p) + MMG Slipstream Rudder allocation
D_p = 0.11679; n_prop = 1; t_ded = 0.11498; w_wake = 0.17184;
u_sc = max(0.06 * abs(n_rps) * D_p, 0.05);
w_eff = w_wake * (0.06 + 0.47 * (1 + tanh(max(min(u / u_sc, 25), -25))));
V_A = u * (1 - w_eff);
v_rot = 0.7 * pi * n_rps * D_p;
V_R2 = V_A^2 + v_rot^2;
beta_p = atan2(V_A, v_rot + eps);
a0 = 1.01916; a1 = -0.374454; a2 = -0.119676;
J_T0 = min(max(-a0 / min(a1, -0.15), 0.60), 1.48);
ct0 = max(a0, 0.14) / (0.49 * pi^3 / 8);
bt0 = atan2(J_T0, 0.7 * pi);
B1_t = -(0.06 + 0.88*cos(bt0) + 0.06*cos(2*bt0) - 0.18*sin(2*bt0) + 1.05*sin(3*bt0)) / max(sin(bt0) + sin(3*bt0), 0.35);
ct_4q = ct0 * (0.06 + 0.88*cos(beta_p) + 0.06*cos(2*beta_p) + B1_t*sin(beta_p) - 0.18*sin(2*beta_p) + (B1_t + 1.05)*sin(3*beta_p));
if n_rps > 1e-6 && V_A >= 0 && (V_A / (n_rps * D_p)) < 0.96 * J_T0
    J = V_A / (n_rps * D_p);
    ct_1q = (a0 + a1*J + a2*J^2) / ((pi/8) * (J^2 + 0.49*pi^2));
    xi = min(max((J - 0.65*J_T0) / max(0.31*J_T0, 1e-6), 0), 1);
    wb = (xi^3) * (10 + xi*(-15 + 6*xi));
    ct = (1 - wb)*ct_1q + wb*ct_4q;
else
    ct = ct_4q;
end
T_one = 0.5 * RHO * V_R2 * (0.25 * pi * D_p^2) * ct;
t_eff = t_ded * (T_one >= 0) + 0.35 * t_ded * (T_one < 0);
X_p = n_prop * (1 - t_eff) * T_one;
Y_walk = -0.095 * abs(T_one) * (n_prop == 1 && T_one < 0);
N_walk = (-1.44672) * Y_walk;

delta_max = deg2rad(35.0);
delta_stall = deg2rad(27.5);
delta_rate_max = deg2rad(13.372);
d_use = max(min(delta, delta_max), -delta_max);
U_ref = max(U0, 0.45 * sqrt(max(G_ACC * DRAFT, 0.05)));
vr_in = max(u, 0) * (1 - 0.09731);
if T_one > 0
    A0_p = 0.25 * pi * D_p^2;
    vj = sqrt(vr_in^2 + (2 * T_one) / max(RHO * A0_p, 1e-9)) - vr_in;
    vs = vr_in + 2 * (0.5505) * vj * 0.82;
    eta_r = min(max(D_p / max(sqrt(0.00994 * 1.80), 1e-6), 0.55), 0.92);
    q_inst = 0.5 * RHO * (eta_r * vs^2 + (1 - eta_r) * vr_in^2);
    v_eff_r = max(vs, 0.15 * U_ref);
else
    q_inst = 0.22 * 0.5 * RHO * vr_in^2;
    v_eff_r = max(abs(u), 0.15 * U_ref);
end
beta_R = d_use - (0.4087) * atan2(-nu_r(2) - (-1.48409)*nu_r(6), v_eff_r);
ab = abs(beta_R);
if ab <= delta_stall
    st_f = 1 - 0.14 * (ab / max(delta_stall, 0.1))^3;
else
    st_f = 0.86 * (delta_stall / ab);
end
uf = min(max(q_inst / 1412.551, 0), 2.5);
tau = [
    X_p + (-9.5243179) * (beta_R^2) * uf;
    Y_walk + (-42.816822) * beta_R * st_f * uf;
    0;
    (4.7861344) * beta_R * st_f * uf;
    (0.11679) * X_p;
    N_walk + (62.570508) * beta_R * st_f * uf
];

nu_dot = (M_RB + M_A) \ (tau + M_A*nu_c_dot - C_RB*nu - C_A*nu_r - dl_vec - d_nl - g_vec);
eta_dot = local_euler6(eta, nu);
tau_s = max(0.035 * (L_WL / max(U0, 0.05)), 0.02);
d_target = max(min(delta_cmd, delta_max), -delta_max);
delta_dot = max(min((d_target - delta) / tau_s, delta_rate_max), -delta_rate_max);

xdot = [nu_dot; eta_dot; delta_dot];
forces = struct('tau', tau, 'damping', dl_vec + d_nl, 'restoring', g_vec, 'X_prop', X_p, 'nu_r', nu_r);
end

function C = local_m2c(M, nu)
Ms = 0.5 * (M + M');
a1 = Ms(1:3,1:3)*nu(1:3) + Ms(1:3,4:6)*nu(4:6);
a2 = Ms(4:6,1:3)*nu(1:3) + Ms(4:6,4:6)*nu(4:6);
S1 = [0 -a1(3) a1(2); a1(3) 0 -a1(1); -a1(2) a1(1) 0];
S2 = [0 -a2(3) a2(2); a2(3) 0 -a2(1); -a2(2) a2(1) 0];
C = [zeros(3,3) -S1; -S1 -S2];
end

function [R, T] = local_rot6(eta)
phi = eta(4); th = eta(5); psi = eta(6);
cp = cos(phi); sp = sin(phi); ct = cos(th); st = sin(th);
if abs(ct) < 1e-4, ct = sign(ct + eps)*1e-4; end
cs = cos(psi); ss = sin(psi);
R = [cs*ct, -ss*cp+cs*st*sp, ss*sp+cs*cp*st; ss*ct, cs*cp+sp*st*ss, -cs*sp+st*ss*cp; -st, ct*sp, ct*cp];
T = [1, sp*st/ct, cp*st/ct; 0, cp, -sp; 0, sp/ct, cp/ct];
end

function edot = local_euler6(eta, nu)
[R, T] = local_rot6(eta);
edot = [R*nu(1:3); T*nu(4:6)];
end
