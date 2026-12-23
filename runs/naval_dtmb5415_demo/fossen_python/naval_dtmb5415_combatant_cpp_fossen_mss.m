function [xdot, forces] = naval_dtmb5415_combatant_cpp_fossen_mss(x, ui)
% NAVAL_DTMB5415_COMBATANT_CPP_FOSSEN_MSS - 6-DOF Vectorial Fossen Marine Craft Model (MSS Compatible)
% Vessel : naval_dtmb5415_combatant_cpp (Full-Scale Ship (1:1))
% Frame  : Fossen SNAME / NED (+x_b fwd bow, +y_b stbd, +z_b down about midship WL CO)
%
% Inputs:
%   x  = [u v w p q r xn yn zn phi theta psi delta]' (13x1 state vector)
%   ui = [delta_cmd_rad, n_rps, uc_ned, vc_ned]'     (2x1 or 4x1 input; default [0, 1.5987, 0, 0])

if nargin < 2 || isempty(ui), ui = [0; 1.59869]; end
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

L_WL = 142.0; RHO = 1026.021; G_ACC = 9.81;
MASS = 8646398.401; DRAFT = 6.15; U0 = 10.2889;

M_RB = [
    8646398.4 0 0 -0 -12104958 -0;
    0 8646398.4 0 12104958 -0 -16572645;
    0 0 8646398.4 0 16572645 -0;
    0 12104958 0 4.0173102e+08 0 -23201703;
    -12104958 0 16572645 0 1.0945335e+10 0;
    -0 -16572645 0 -23201703 0 1.0928389e+10
];
M_A  = [
    3198523.2 0 0 0 0 0;
    0 9336914.7 -0 12072941 0 1.2003568e+08;
    0 -0 18389782 0 4.4452398e+08 -0;
    0 12072941 0 89904088 -0 -4.9423284e+08;
    0 0 4.4452398e+08 -0 3.197905e+10 0;
    0 1.2003568e+08 -0 -4.9423284e+08 0 1.0821887e+10
];
D_L  = [
    2244.6786 0 0 0 0 0;
    0 1020820.2 0 2511217.7 0 -63156272;
    0 0 14753727 0 2.5183547e+08 0;
    0 -2511217.7 0 38481962 0 74407677;
    0 0 2.5183547e+08 0 2.0965822e+10 0;
    0 -9369945.5 0 -74407677 0 2.1251768e+09
];
G_lin = [
    0 0 0 0 0 0;
    0 0 0 0 0 0;
    0 0 21186151 0 1.9340219e+08 0;
    0 0 0 1.692748e+08 0 0;
    0 0 1.9340219e+08 0 2.7886756e+10 0;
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
dl_vec(1) = (2244.6785)*u + (1.4398645e-17)*abs(u)*u + (399.44005)*(u^3);

xs = [-71 -67.45 -63.9 -60.35 -56.8 -53.25 -49.7 -46.15 -42.6 -39.05 -35.5 -31.95 -28.4 -24.85 -21.3 -17.75 -14.2 -10.65 -7.1 -3.55 0 3.55 7.1 10.65 14.2 17.75 21.3 24.85 28.4 31.95 35.5 39.05 42.6 46.15 49.7 53.25 56.8 60.35 63.9 67.45 71]';
t_cd = [0.0892922 0.290614 0.498569 0.709861 0.906704 1.11608 1.3077 1.48164 1.64082 1.82328 1.98522 2.12712 2.25014 2.3552 2.44372 2.51624 2.57484 2.61994 2.65365 2.67751 2.69163 2.69208 2.70628 2.74124 2.80045 2.86644 2.93885 3.01626 3.09865 3.2317 3.3751 3.53185 3.61995 3.55035 3.52794 3.78741 4.36218 5.1291 5.93732 6.48802 5.57087]';
dx = zeros(size(xs));
dx(2:end-1) = 0.5 * (xs(3:end) - xs(1:end-2));
dx(1) = 0.5 * (xs(2) - xs(1)); dx(end) = 0.5 * (xs(end) - xs(end-1));
w_strip = 0.5 * RHO * (t_cd .* dx);
z_cf = 0.42 * DRAFT;
v_loc = nu_r(2) + xs * nu_r(6) - z_cf * nu_r(4);
av_v = abs(v_loc) .* v_loc;
Y_cf = -sum(w_strip .* av_v);
N_cf = -sum((xs .* w_strip) .* av_v);
K_cf = -z_cf * Y_cf + (-1.752271e+08) * abs(nu_r(4)) * nu_r(4);
x_cf_diss = 0.045 * RHO * L_WL * DRAFT * u * ((nu_r(2)^2 + (0.25*L_WL*nu_r(6))^2) / sqrt(u^2 + nu_r(2)^2 + 1e-6));
d_nl = [x_cf_diss; -Y_cf; 0; -K_cf; 0; -N_cf];

% Restoring g(eta) with 5th-order large-angle GZ(phi)
g_vec = G_lin * eta;
phi_c = max(min(eta(4), 1.05), -1.05);
gz = 1.99567*phi_c + (2.80637)*phi_c^3 + (0.886008)*phi_c^5;
g_vec(4) = MASS * G_ACC * gz;

% Nonsingular C^2 4-Quadrant Propulsor (Wageningen beta_p) + MMG Slipstream Rudder allocation
D_p = 5.14; n_prop = 2; t_ded = 0.14; w_wake = 0.15188;
u_sc = max(0.06 * abs(n_rps) * D_p, 0.05);
w_eff = w_wake * (0.06 + 0.47 * (1 + tanh(max(min(u / u_sc, 25), -25))));
V_A = u * (1 - w_eff);
v_rot = 0.7 * pi * n_rps * D_p;
V_R2 = V_A^2 + v_rot^2;
beta_p = atan2(V_A, v_rot + eps);
a0 = 0.763829; a1 = -0.404743; a2 = -0.167143;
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
N_walk = (-65) * Y_walk;

delta_max = deg2rad(35.0);
delta_stall = deg2rad(28.5);
delta_rate_max = deg2rad(2.321);
d_use = max(min(delta, delta_max), -delta_max);
U_ref = max(U0, 0.45 * sqrt(max(G_ACC * DRAFT, 0.05)));
vr_in = max(u, 0) * (1 - 0.07555);
if T_one > 0
    A0_p = 0.25 * pi * D_p^2;
    vj = sqrt(vr_in^2 + (2 * T_one) / max(RHO * A0_p, 1e-9)) - vr_in;
    vs = vr_in + 2 * (0.5505) * vj * 0.82;
    eta_r = min(max(D_p / max(sqrt(21.1722 * 1.80), 1e-6), 0.55), 0.92);
    q_inst = 0.5 * RHO * (eta_r * vs^2 + (1 - eta_r) * vr_in^2);
    v_eff_r = max(vs, 0.15 * U_ref);
else
    q_inst = 0.22 * 0.5 * RHO * vr_in^2;
    v_eff_r = max(abs(u), 0.15 * U_ref);
end
beta_R = d_use - (0.4213) * atan2(-nu_r(2) - (-67.45)*nu_r(6), v_eff_r);
ab = abs(beta_R);
if ab <= delta_stall
    st_f = 1 - 0.14 * (ab / max(delta_stall, 0.1))^3;
else
    st_f = 0.86 * (delta_stall / ab);
end
uf = min(max(q_inst / 56004.219, 0), 2.5);
tau = [
    X_p + (-873026.94) * (beta_R^2) * uf;
    Y_walk + (-3899821.9) * beta_R * st_f * uf;
    0;
    (17471088) * beta_R * st_f * uf;
    (5.0706) * X_p;
    N_walk + (2.5966244e+08) * beta_R * st_f * uf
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
