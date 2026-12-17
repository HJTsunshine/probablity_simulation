"""
概率论结课论文配套蒙特卡洛仿真与数值验证脚本
主题：网络延迟方差与服务器卡顿（超时重传）对“抢课制”公平性的定量破坏机制
"""

import os
import numpy as np
from scipy import stats
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 设置中文字体与负号正常显示
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 180
plt.rcParams["savefig.dpi"] = 200
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlepad": 10,
    "axes.labelsize": 11, "grid.color": "#8797a8",
    "axes.edgecolor": "#7c8b99", "text.color": "#172c40",
    "legend.edgecolor": "#dce3e9", "axes.axisbelow": True,
})


def make_panels():
    """上排比较两个模型，下排展示阈值或分位曲线。"""
    fig = plt.figure(figsize=(10.4, 7.6))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.08, 0.92])
    return fig, [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]),
                 fig.add_subplot(grid[1, :])]


FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def lognormal_params_from_mean_std(mean: float, std: float):
    """根据期望 mean 和标准差 std 反解对数正态分布参数 (mu_ln, sigma_ln)"""
    cv2 = (std / mean) ** 2
    sigma2 = np.log(1.0 + cv2)
    sigma_ln = np.sqrt(sigma2)
    mu_ln = np.log(mean) - 0.5 * sigma2
    return mu_ln, sigma_ln


def sample_shifted_lognormal(rng, mean: float, std: float, size, floor: float = 0.0):
    """采样下界为 floor、期望为 mean、标准差为 std 的对数正态随机变量"""
    if std <= 0:
        return np.full(size, mean)
    adj_mean = mean - floor
    if adj_mean <= 0:
        raise ValueError("mean must be greater than floor")
    mu_ln, sigma_ln = lognormal_params_from_mean_std(adj_mean, std)
    return floor + rng.lognormal(mean=mu_ln, sigma=sigma_ln, size=size)


def experiment_1_baseline_jitter(rng):
    """
    实验1：基准模型（无服务器卡顿）下全局网络延迟方差对排序公平性的破坏
    """
    print("=" * 70)
    print("实验 1：基准模型（同分布网络延迟方差）验证")
    print("=" * 70)

    mu_R, sigma_R = 250.0, 50.0
    mu_D = 150.0
    N = 1000
    n_trials = 400

    delta_list = [20.0, 50.0, 100.0]
    sigma_D_grid_pair = np.linspace(1.0, 150.0, 150)

    sigma_D_vals = np.array([5, 15, 25, 40, 50, 75, 100, 125, 150], dtype=float)
    sim_inv_gauss, sim_inv_lognorm, sim_tau_gauss, sim_ret_alpha10 = [], [], [], []

    alpha_target = 0.10
    K_target = int(alpha_target * N)

    for sd in sigma_D_vals:
        invs_g, invs_l, taus_g, rets = [], [], [], []
        for _ in range(n_trials):
            R = rng.normal(mu_R, sigma_R, size=N)
            D_g = rng.normal(mu_D, sd, size=N)
            D_l = sample_shifted_lognormal(rng, mu_D, sd, size=N, floor=10.0)
            T_g = R + D_g
            T_l = R + D_l

            tau_g, _ = stats.kendalltau(R, T_g)
            tau_l, _ = stats.kendalltau(R, T_l)
            taus_g.append(tau_g)
            invs_g.append(0.5 * (1.0 - tau_g))
            invs_l.append(0.5 * (1.0 - tau_l))

            top_R = set(np.argsort(R)[:K_target])
            top_T = set(np.argsort(T_g)[:K_target])
            rets.append(len(top_R & top_T) / K_target)

        sim_inv_gauss.append(np.mean(invs_g))
        sim_inv_lognorm.append(np.mean(invs_l))
        sim_tau_gauss.append(np.mean(taus_g))
        sim_ret_alpha10.append(np.mean(rets))

    eta_vals = sigma_D_vals / sigma_R
    theo_inv = np.arctan(eta_vals) / np.pi
    theo_tau = 1.0 - 2.0 * theo_inv

    z_a = stats.norm.ppf(alpha_target)
    theo_ret = []
    for eta in eta_vals:
        rho = 1.0 / np.sqrt(1.0 + eta ** 2)
        joint_p = stats.multivariate_normal.cdf([z_a, z_a], mean=[0, 0], cov=[[1, rho], [rho, 1]])
        theo_ret.append(joint_p / alpha_target)
    theo_ret = np.array(theo_ret)

    print(f"{'sigma_D':>8} | {'eta':>5} | {'P_inv理论':>9} | {'P_inv(高斯)':>11} | {'P_inv(对数正态)':>13} | {'Ret理论':>8} | {'Ret模拟':>8}")
    for i, sd in enumerate(sigma_D_vals):
        print(f"{sd:8.1f} | {eta_vals[i]:5.2f} | {theo_inv[i]:9.4f} | {sim_inv_gauss[i]:11.4f} | {sim_inv_lognorm[i]:13.4f} | {theo_ret[i]:8.4f} | {sim_ret_alpha10[i]:8.4f}")

    u_grid = np.linspace(0.005, 0.995, 200)
    z_u = stats.norm.ppf(u_grid)

    fig, axes = make_panels()

    ax = axes[0]
    colors = ["#1f77b4", "#d62728", "#2ca02c"]
    for idx, delta in enumerate(delta_list):
        p_gauss = stats.norm.cdf(-delta / (np.sqrt(2) * sigma_D_grid_pair))
        p_exp = 0.5 * np.exp(-delta / sigma_D_grid_pair)
        p_cantelli = (2 * sigma_D_grid_pair ** 2) / (2 * sigma_D_grid_pair ** 2 + delta ** 2)
        ax.plot(sigma_D_grid_pair, p_gauss, color=colors[idx], lw=2.0, label=rf"高斯 $\Delta={delta:.0f}\mathrm{{ms}}$")
        ax.plot(sigma_D_grid_pair, p_exp, color=colors[idx], lw=1.4, ls="--", alpha=0.85, label=rf"指数 $\Delta={delta:.0f}\mathrm{{ms}}$")
        if delta == 50.0:
            ax.plot(sigma_D_grid_pair, p_cantelli, color="black", lw=1.4, ls=":", label=r"Cantelli上界 ($\Delta=50$)")
    ax.axhline(0.5, color="gray", ls="-.", lw=1.0, alpha=0.7)
    ax.set_title(r"(a) 提前点击 $\Delta$ 后的倒挂概率", fontsize=10.5)
    ax.set_xlabel(r"网络延迟标准差 $\sigma_D$ ($\mathrm{ms}$)")
    ax.set_ylabel("倒挂概率")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.3, loc="upper left", ncol=2, framealpha=0.92)

    ax = axes[1]
    eta_smooth = np.linspace(0.01, 3.2, 200)
    theo_inv_s = np.arctan(eta_smooth) / np.pi
    theo_tau_s = 1.0 - 2.0 * theo_inv_s
    theo_ret_s = [
        stats.multivariate_normal.cdf([z_a, z_a], mean=[0, 0], cov=[[1, 1 / np.sqrt(1 + e ** 2)], [1 / np.sqrt(1 + e ** 2), 1]]) / alpha_target
        for e in eta_smooth
    ]
    ax.plot(eta_smooth, theo_inv_s, color="#d62728", lw=2.0, label=r"总体倒挂率 $\bar{P}_{\mathrm{inv}}$ (理论)")
    ax.scatter(eta_vals, sim_inv_gauss, color="#d62728", s=26, marker="o", label="高斯仿真")
    ax.scatter(eta_vals, sim_inv_lognorm, color="#ff7f0e", s=30, marker="^", label="对数正态仿真")
    ax.plot(eta_smooth, theo_tau_s, color="#1f77b4", lw=2.0, label=r"Kendall $\tau$ (理论)")
    ax.scatter(eta_vals, sim_tau_gauss, color="#1f77b4", s=26, marker="s")
    ax.plot(eta_smooth, theo_ret_s, color="#2ca02c", lw=2.0, ls="--", label=r"Top-10% 保留率 (理论)")
    ax.scatter(eta_vals, sim_ret_alpha10, color="#2ca02c", s=26, marker="D")
    ax.set_title(r"(b) 总体排序失真指标与标准差比 $\eta=\sigma_D/\sigma_R$", fontsize=10.5)
    ax.set_xlabel(r"标准差比 $\eta = \sigma_D / \sigma_R$")
    ax.set_ylabel("指标数值")
    ax.set_ylim(0, 1.1)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper right", framealpha=0.92)

    ax = axes[2]
    ax.step([0, 0.1, 0.1, 1.0], [1, 1, 0, 0], where="post", color="black", lw=2.0, ls="-", label=r"$\eta=0$ (按点击顺序)")
    for eta, col in [(0.3, "#2ca02c"), (0.8, "#1f77b4"), (1.5, "#ff7f0e"), (3.0, "#d62728")]:
        w_u = stats.norm.cdf((np.sqrt(1 + eta ** 2) * z_a - z_u) / eta)
        ax.plot(u_grid, w_u, lw=2.0, color=col, label=rf"$\eta={eta}$")
    ax.axhline(0.1, color="gray", ls=":", lw=1.2, label=r"$\eta\to\infty$ (基准 0.1)")
    ax.set_title(r"(c) 不同点击分位 $u$ 的中签概率 ($\alpha=10\%$)", fontsize=10.5)
    ax.set_xlabel(r"点击分位 $u$ (越小越快)")
    ax.set_ylabel(r"中签概率 $W_\infty(u)$")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.02, 1.04)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper right", framealpha=0.92)

    fig.tight_layout(pad=1.1, h_pad=1.6, w_pad=1.4)
    out_path = os.path.join(FIG_DIR, "fig1_baseline_variance_fairness.png")
    plt.savefig(out_path)
    plt.close(fig)
    print(f"已保存图1: {out_path}")


def solve_gaussian_mixture_threshold(alpha: float, p1: float, mu1: float, v1: float, mu2: float, v2: float) -> float:
    p2 = 1.0 - p1
    def f(t):
        return p1 * stats.norm.cdf((t - mu1) / v1) + p2 * stats.norm.cdf((t - mu2) / v2) - alpha
    lo = min(mu1 - 6 * v1, mu2 - 6 * v2)
    hi = max(mu1 + 6 * v1, mu2 + 6 * v2)
    return brentq(f, lo, hi)


def solve_lognormal_mixture_threshold(alpha: float, p1: float, m1: float, s1: float, m2: float, s2: float, floor: float = 0.0) -> float:
    p2 = 1.0 - p1
    def f(t):
        if t <= floor:
            return -alpha
        return p1 * stats.norm.cdf((np.log(t - floor) - m1) / s1) + p2 * stats.norm.cdf((np.log(t - floor) - m2) / s2) - alpha
    lo = floor + 1e-6
    hi = floor + max(np.exp(m1 + 6 * s1), np.exp(m2 + 6 * s2))
    return brentq(f, lo, hi)


def experiment_2_heterogeneous_variance(rng):
    """
    实验2：同均值异方差群体在稀缺度 alpha 下的胜率分化与方差反转
    """
    print("\n" + "=" * 70)
    print("实验 2：同均值异方差群体胜率分化与稀缺度反转效应")
    print("=" * 70)

    N = 1000
    p1 = 0.5
    n1 = int(N * p1)
    n2 = N - n1
    n_trials = 600

    mu_R, sigma_R = 250.0, 30.0
    mu_D = 100.0
    sd1, sd2 = 10.0, 70.0
    v1 = np.sqrt(sigma_R ** 2 + sd1 ** 2)
    v2 = np.sqrt(sigma_R ** 2 + sd2 ** 2)
    mu_T = mu_R + mu_D

    alphas = np.linspace(0.05, 0.95, 19)
    theo_W1_g, theo_W2_g = [], []
    sim_W1_g, sim_W2_g = [], []

    for alpha in alphas:
        t_star = solve_gaussian_mixture_threshold(alpha, p1, mu_T, v1, mu_T, v2)
        theo_W1_g.append(stats.norm.cdf((t_star - mu_T) / v1))
        theo_W2_g.append(stats.norm.cdf((t_star - mu_T) / v2))

        K = int(round(alpha * N))
        w1_list, w2_list = [], []
        for _ in range(n_trials):
            T1 = rng.normal(mu_T, v1, size=n1)
            T2 = rng.normal(mu_T, v2, size=n2)
            T_all = np.concatenate([T1, T2])
            cutoff = np.partition(T_all, K - 1)[K - 1]
            w1_list.append(np.mean(T1 <= cutoff))
            w2_list.append(np.mean(T2 <= cutoff))
        sim_W1_g.append(np.mean(w1_list))
        sim_W2_g.append(np.mean(w2_list))

    floor_d = 20.0
    m1_ln, s1_ln = lognormal_params_from_mean_std(mu_D - floor_d, 10.0)
    m2_ln, s2_ln = lognormal_params_from_mean_std(mu_D - floor_d, 70.0)
    alpha_cross_theo = stats.norm.cdf(0.5 * (s1_ln + s2_ln))

    theo_W1_ln, theo_W2_ln = [], []
    sim_W1_ln, sim_W2_ln = [], []
    for alpha in alphas:
        t_star = solve_lognormal_mixture_threshold(alpha, p1, m1_ln, s1_ln, m2_ln, s2_ln, floor=floor_d)
        theo_W1_ln.append(stats.norm.cdf((np.log(t_star - floor_d) - m1_ln) / s1_ln))
        theo_W2_ln.append(stats.norm.cdf((np.log(t_star - floor_d) - m2_ln) / s2_ln))

        K = int(round(alpha * N))
        w1_l, w2_l = [], []
        for _ in range(n_trials):
            D1 = sample_shifted_lognormal(rng, mu_D, 10.0, size=n1, floor=floor_d)
            D2 = sample_shifted_lognormal(rng, mu_D, 70.0, size=n2, floor=floor_d)
            D_all = np.concatenate([D1, D2])
            cutoff = np.partition(D_all, K - 1)[K - 1]
            w1_l.append(np.mean(D1 <= cutoff))
            w2_l.append(np.mean(D2 <= cutoff))
        sim_W1_ln.append(np.mean(w1_l))
        sim_W2_ln.append(np.mean(w2_l))

    for a, w1, w2 in zip(alphas, sim_W1_g, sim_W2_g):
        print(f"正态模型 {a:.2f} | {w1:.4f} | {w2:.4f} | {w2-w1:+.4f}")
    print(f"对数正态仿真 {sim_W1_ln[9]:.4f} | {sim_W2_ln[9]:.4f}")
    print(f"正态同均值异方差 max |W2-alpha| = {np.max(np.abs(np.array(theo_W2_g) - alphas)):.4f}")
    print(f"对数正态交叉分位数 alpha_cross={alpha_cross_theo:.4f}, alpha=0.50处 W2={theo_W2_ln[9]:.4f} vs W1={theo_W1_ln[9]:.4f}")

    deltas = np.linspace(0, 60, 120)
    alpha_star_curve = stats.norm.cdf(-deltas / (v2 - v1))
    delta_samples = [15.0, 30.0, 45.0]
    sim_crossovers = []
    for dlt in delta_samples:
        theo_a = stats.norm.cdf(-dlt / (v2 - v1))
        a_scan = np.linspace(max(0.02, theo_a - 0.12), min(0.6, theo_a + 0.12), 25)
        diffs = []
        for a in a_scan:
            K = int(round(a * N))
            diff_acc = []
            for _ in range(400):
                T1 = rng.normal(mu_T, v1, size=n1)
                T2 = rng.normal(mu_T + dlt, v2, size=n2)
                cutoff = np.partition(np.concatenate([T1, T2]), K - 1)[K - 1]
                diff_acc.append(np.mean(T2 <= cutoff) - np.mean(T1 <= cutoff))
            diffs.append(np.mean(diff_acc))
        diffs = np.array(diffs)
        idx_neg = np.where(diffs <= 0)[0]
        if len(idx_neg) > 0 and idx_neg[0] > 0:
            i0 = idx_neg[0] - 1
            a_sim = a_scan[i0] - diffs[i0] * (a_scan[i0 + 1] - a_scan[i0]) / (diffs[i0 + 1] - diffs[i0])
        else:
            raise ValueError("扫描区间内未观察到反转，无法插值")
        sim_crossovers.append((dlt, theo_a, a_sim))
        print(f"均值劣势反转 delta={dlt:.1f}ms: 理论 alpha*={theo_a:.4f}, 仿真={a_sim:.4f}")

    fig, axes = make_panels()

    ax = axes[0]
    ax.plot(alphas, np.array(theo_W2_g) - alphas, color="#d62728", lw=2.0, label=r"高抖动组 $W_2-\alpha$ (理论)")
    ax.scatter(alphas, np.array(sim_W2_g) - alphas, color="#d62728", s=22, marker="o", label=r"高抖动组 (仿真)")
    ax.plot(alphas, np.array(theo_W1_g) - alphas, color="#1f77b4", lw=2.0, label=r"稳健组 $W_1-\alpha$ (理论)")
    ax.scatter(alphas, np.array(sim_W1_g) - alphas, color="#1f77b4", s=22, marker="s", label=r"稳健组 (仿真)")
    ax.axhline(0, color="black", lw=1.0, ls="--")
    ax.axvline(0.5, color="gray", lw=1.2, ls=":")
    ax.set_title(r"(a) 同均值正态模型的中签率偏差", fontsize=10.5)
    ax.set_xlabel(r"名额比例 $\alpha = K/N$")
    ax.set_ylabel(r"中签率偏差 $W_k - \alpha$")
    ax.set_ylim(-0.19, 0.135)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.3, loc="lower left", ncol=2, framealpha=0.92)

    ax = axes[1]
    ax.plot(alphas, np.array(theo_W2_ln) - alphas, color="#d62728", lw=2.0, label=r"高抖动组 $W_2-\alpha$ (理论)")
    ax.scatter(alphas, np.array(sim_W2_ln) - alphas, color="#d62728", s=22, marker="o")
    ax.plot(alphas, np.array(theo_W1_ln) - alphas, color="#1f77b4", lw=2.0, label=r"稳健组 $W_1-\alpha$ (理论)")
    ax.scatter(alphas, np.array(sim_W1_ln) - alphas, color="#1f77b4", s=22, marker="s")
    ax.axhline(0, color="black", lw=1.0, ls="--")
    ax.axvline(alpha_cross_theo, color="#9467bd", lw=1.5, ls="--", label=rf"右移反转点 $\alpha_{{\mathrm{{cross}}}}={alpha_cross_theo:.3f}$")
    ax.axvline(0.5, color="gray", lw=1.0, ls=":", alpha=0.8)
    ax.set_title(r"(b) 同步点击下的移位对数正态模型", fontsize=10.5)
    ax.set_xlabel(r"名额比例 $\alpha = K/N$")
    ax.set_ylabel(r"中签率偏差 $W_k - \alpha$")
    ax.set_ylim(-0.45, 0.28)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.6, loc="lower left", framealpha=0.92)

    ax = axes[2]
    ax.plot(deltas, alpha_star_curve, color="#d62728", lw=2.2, label=r"临界边界 $\alpha^*=\Phi(-\delta/(v_2-v_1))$")
    ax.fill_between(deltas, 0, alpha_star_curve, color="#d62728", alpha=0.14, label=r"高抖动组占优 ($W_2>W_1$)")
    ax.fill_between(deltas, alpha_star_curve, 0.55, color="#1f77b4", alpha=0.08, label=r"稳健组占优 ($W_1>W_2$)")
    for dlt, _, a_sim in sim_crossovers:
        ax.scatter([dlt], [a_sim], color="black", s=45, zorder=5, label="蒙特卡洛临界点" if dlt == 15.0 else None)
    ax.set_title(r"(c) 平均到达时刻之差与临界名额比例", fontsize=10.5)
    ax.set_xlabel(r"平均到达时刻之差 $\delta = \mu_{T,2} - \mu_{T,1}$ ($\mathrm{ms}$)")
    ax.set_ylabel(r"名额比例 $\alpha = K/N$")
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 0.55)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper right", framealpha=0.92)

    fig.tight_layout(pad=1.1, h_pad=1.6, w_pad=1.4)
    out_path = os.path.join(FIG_DIR, "fig2_heterogeneous_variance_reversal.png")
    plt.savefig(out_path)
    plt.close(fig)
    print(f"已保存图2: {out_path}")


def experiment_3_server_lag_retries(rng):
    """
    实验3：服务器卡顿（外生丢包/超时率 p + 几何重试风暴）耦合模型
    同时对比乘法近似与包含波次内累计重试方差 k*sigma_Y^2 的级数近似
    """
    print("\n" + "=" * 70)
    print("实验 3：服务器卡顿（随机超时与几何重传）耦合模型验证")
    print("=" * 70)

    mu_R, sigma_R = 250.0, 50.0
    mu_D, sigma_D = 50.0, 25.0
    mu_S, sigma_S = 100.0, 30.0
    mu_Y, sigma_Y = 1000.0, 150.0

    N = 1000
    n_trials = 400
    p_vals = np.linspace(0.0, 0.6, 13)

    sim_var_total, theo_var_total = [], []
    sim_inv, sim_tau = [], []

    for p in p_vals:
        var_retry_theo = (p / (1 - p)) * sigma_Y ** 2 + (p / (1 - p) ** 2) * mu_Y ** 2 if p > 0 else 0.0
        var_tot_theo = sigma_R ** 2 + sigma_D ** 2 + sigma_S ** 2 + var_retry_theo
        theo_var_total.append(var_tot_theo)

        vars_t, invs_t, taus_t = [], [], []
        for _ in range(n_trials):
            R = rng.normal(mu_R, sigma_R, size=N)
            if p == 0:
                N_fail = np.zeros(N, dtype=int)
                retry_delay = np.zeros(N)
            else:
                N_fail = rng.geometric(1.0 - p, size=N) - 1
                retry_delay = N_fail * mu_Y + np.sqrt(N_fail) * sigma_Y * rng.normal(size=N)
            D_star = rng.normal(mu_D, sigma_D, size=N)
            S_star = rng.normal(mu_S, sigma_S, size=N)
            T = R + retry_delay + D_star + S_star

            vars_t.append(np.var(T, ddof=1))
            tau, _ = stats.kendalltau(R, T)
            taus_t.append(tau)
            invs_t.append(0.5 * (1.0 - tau))

        sim_var_total.append(np.mean(vars_t))
        sim_tau.append(np.mean(taus_t))
        sim_inv.append(np.mean(invs_t))

    # 乘法近似（忽略 k*sigma_Y^2）
    eta_eff = np.sqrt(sigma_D ** 2 + sigma_S ** 2) / sigma_R
    base_inv = np.arctan(eta_eff) / np.pi
    theo_inv_first = (p_vals / (1 + p_vals)) + ((1 - p_vals) / (1 + p_vals)) * base_inv
    theo_tau_first = 1.0 - 2.0 * theo_inv_first

    # 波次分离级数近似（计入第 k 波内的累积重试方差 k * sigma_Y^2）
    k_terms = np.arange(0, 60)
    within_k_inv = np.arctan(np.sqrt(sigma_D ** 2 + sigma_S ** 2 + k_terms * sigma_Y ** 2) / sigma_R) / np.pi
    theo_inv_series = []
    for p in p_vals:
        if p == 0:
            theo_inv_series.append(base_inv)
        else:
            same_wave_sum = ((1 - p) ** 2) * np.sum((p ** (2 * k_terms)) * within_k_inv)
            theo_inv_series.append((p / (1 + p)) + same_wave_sum)
    theo_inv_series = np.array(theo_inv_series)
    theo_tau_series = 1.0 - 2.0 * theo_inv_series

    print(f"{'p':>5} | {'SD理论':>8} | {'SD模拟':>8} | {'P_inv乘法':>9} | {'P_inv级数':>9} | {'P_inv模拟':>9} | {'tau级数':>8} | {'tau模拟':>8}")
    for i, p in enumerate(p_vals):
        print(f"{p:5.2f} | {np.sqrt(theo_var_total[i]):8.1f} | {np.sqrt(sim_var_total[i]):8.1f} | {theo_inv_first[i]:9.4f} | {theo_inv_series[i]:9.4f} | {sim_inv[i]:9.4f} | {theo_tau_series[i]:8.4f} | {sim_tau[i]:8.4f}")

    # 子图 (c): W(u) 在 alpha=0.25 下随 p 的相变
    p_cases = [0.0, 0.25, 0.50, 0.80]
    alpha_c = 0.25
    K_c = int(alpha_c * N)

    fig, axes = make_panels()

    # (a) 全方差分解
    ax = axes[0]
    p_dense = np.linspace(0.0, 0.6, 120)
    v_R = np.full_like(p_dense, sigma_R ** 2)
    v_DS = np.full_like(p_dense, sigma_D ** 2 + sigma_S ** 2)
    v_ret = np.where(p_dense > 0, (p_dense / (1 - p_dense)) * sigma_Y ** 2 + (p_dense / (1 - p_dense) ** 2) * mu_Y ** 2, 0.0)
    v_tot = v_R + v_DS + v_ret
    h1 = ax.stackplot(
        p_dense,
        100 * v_R / v_tot,
        100 * v_DS / v_tot,
        100 * v_ret / v_tot,
        labels=["点击时刻方差占比", "网络+服务方差占比", "重试方差占比"],
        colors=["#2ca02c", "#1f77b4", "#d62728"],
        alpha=0.78,
    )
    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    l1, = ax2.plot(p_vals, np.sqrt(theo_var_total), color="black", lw=2.0, ls="--", label="总标准差(理论)")
    l2 = ax2.scatter(p_vals, np.sqrt(sim_var_total), color="black", s=24, marker="o", zorder=5, label="总标准差(仿真)")
    ax2.set_ylabel(r"到达时间总标准差 $\mathrm{SD}(T)$ ($\mathrm{ms}$)", color="black")
    ax2.set_ylim(0, 2250)
    ax.set_title(r"(a) 重试对总方差的贡献", fontsize=10.5)
    ax.set_xlabel(r"单次失败概率 $p$")
    ax.set_ylabel("各成分占总方差比例 (%)")
    ax.set_xlim(0, 0.6)
    ax.set_ylim(0, 100)
    # 合并左右轴图例
    handles = list(h1) + [l1, l2]
    labels = ["点击时刻方差占比", "网络+服务方差占比", "重试方差占比", "总标准差(理论)", "总标准差(仿真)"]
    ax.legend(handles, labels, fontsize=7.2, loc="upper left", framealpha=0.92)

    # (b) 比较级数近似、乘法近似和仿真
    ax = axes[1]
    ax.plot(p_vals, theo_tau_series, color="#1f77b4", lw=2.2, label=r"Kendall $\tau$ (级数近似)")
    ax.plot(p_vals, theo_tau_first, color="#1f77b4", lw=1.2, ls=":", alpha=0.8, label=r"Kendall $\tau$ (乘法近似)")
    ax.scatter(p_vals, sim_tau, color="#1f77b4", s=28, marker="o", label=r"Kendall $\tau$ (仿真)")
    ax.plot(p_vals, theo_inv_series, color="#d62728", lw=2.2, label=r"倒挂率 $\bar{P}_{\mathrm{inv}}$ (级数近似)")
    ax.plot(p_vals, theo_inv_first, color="#d62728", lw=1.2, ls=":", alpha=0.8, label="倒挂率 (乘法近似)")
    ax.scatter(p_vals, sim_inv, color="#d62728", s=28, marker="^", label=r"倒挂率 $\bar{P}_{\mathrm{inv}}$ (仿真)")
    ax.set_title(r"(b) 秩相关与倒挂率的两种近似", fontsize=10.5)
    ax.set_xlabel(r"单次失败概率 $p$")
    ax.set_ylabel("指标数值")
    ax.set_ylim(0, 0.91)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper right", ncol=2, framealpha=0.92)

    # (c) W(u) 曲线
    ax = axes[2]
    colors_p = ["#000000", "#2ca02c", "#ff7f0e", "#d62728"]
    n_bins = 25
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    for idx, p_c in enumerate(p_cases):
        wins_by_bin = np.zeros(n_bins)
        counts_by_bin = np.zeros(n_bins)
        for _ in range(300):
            R = rng.normal(mu_R, sigma_R, size=N)
            ranks_u = (stats.rankdata(R) - 0.5) / N
            if p_c == 0:
                N_fail = np.zeros(N, dtype=int)
                retry_delay = np.zeros(N)
            else:
                N_fail = rng.geometric(1.0 - p_c, size=N) - 1
                retry_delay = N_fail * mu_Y + np.sqrt(N_fail) * sigma_Y * rng.normal(size=N)
            T = R + retry_delay + rng.normal(mu_D, sigma_D, size=N) + rng.normal(mu_S, sigma_S, size=N)
            cutoff = np.partition(T, K_c - 1)[K_c - 1]
            won = (T <= cutoff).astype(float)
            b_idx = np.clip((ranks_u * n_bins).astype(int), 0, n_bins - 1)
            for bi in range(n_bins):
                mask = (b_idx == bi)
                wins_by_bin[bi] += np.sum(won[mask])
                counts_by_bin[bi] += np.sum(mask)
        win_prob_sim = wins_by_bin / counts_by_bin
        print(f"最早 4% 的中签率 p={p_c:.2f} | {win_prob_sim[0]:.6f}")
        label_str = rf"$p={p_c:.2f}$ ($1-p={1-p_c:.2f}$)"
        ax.plot(bin_centers, win_prob_sim, color=colors_p[idx], lw=2.0, marker="o", ms=3.5, label=label_str)

    ax.axhline(alpha_c, color="gray", ls=":", lw=1.2, label=r"名额比例 $\alpha=0.25$")
    ax.axvline(alpha_c, color="gray", ls="--", lw=1.0, alpha=0.6)
    ax.set_title(r"(c) 不同卡顿率 $p$ 下的点击分位与中签率 ($\alpha=25\%$)", fontsize=10.5)
    ax.set_xlabel(r"点击分位 $u$ (越左越快)")
    ax.set_ylabel("抢课成功概率")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.02, 1.04)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper right", framealpha=0.92)

    fig.tight_layout(pad=1.1, h_pad=1.6, w_pad=1.4)
    out_path = os.path.join(FIG_DIR, "fig3_server_lag_retry_collapse.png")
    plt.savefig(out_path)
    plt.close(fig)
    print(f"已保存图3: {out_path}")


def experiment_4_timeout_coupling_and_storm(rng):
    """
    实验4：
      (a) 硬超时阈值截断 (2D + S > tau) 下的高方差“逃逸放大效应” (alpha=25%)
      (b) 网络抖动伴随丢包率惩罚 (p2 > p1) 时，高方差彩票优势如何被逆转为稳健组占优 (W1 > W2)
      (c) 内生重试风暴方程 -q ln q = rho_0 与迭代动力学雪崩相变
    """
    print("\n" + "=" * 70)
    print("实验 4：超时截断耦合、丢包惩罚逆转与内生重试风暴临界相变")
    print("=" * 70)

    N = 1000
    n1, n2 = 500, 500
    alpha = 0.25
    K = int(alpha * N)
    mu_R, sigma_R = 250.0, 20.0
    mu_D = 120.0
    sd1, sd2 = 10.0, 75.0
    sigma_S = 30.0
    tau = 600.0
    backoff = 300.0
    floor_d = 10.0

    mu_S_grid = np.linspace(40.0, 480.0, 15)
    w1_gauss, w2_gauss = [], []
    p1_gauss, p2_gauss = [], []
    w1_ln, w2_ln = [], []

    n_trials = 350
    max_attempts = 8

    min_completed = {"gauss": N, "lognormal": N}

    def run_coupled_sim(mu_S, dist_type):
        w1_acc, w2_acc, p1_acc, p2_acc = [], [], [], []
        for _ in range(n_trials):
            R1 = rng.normal(mu_R, sigma_R, size=n1)
            R2 = rng.normal(mu_R, sigma_R, size=n2)

            def sim_group(R_arr, sd_val):
                n_g = len(R_arr)
                t_arr = R_arr.copy()
                done = np.zeros(n_g, dtype=bool)
                first_to = 0.0
                for attempt in range(max_attempts):
                    active = ~done
                    if not np.any(active):
                        break
                    m = np.sum(active)
                    if dist_type == "gauss":
                        D_try = np.maximum(5.0, rng.normal(mu_D, sd_val, size=m))
                    else:
                        D_try = sample_shifted_lognormal(rng, mu_D, sd_val, size=m, floor=floor_d)
                    S_try = np.maximum(10.0, rng.normal(mu_S, sigma_S, size=m))
                    rtt = 2.0 * D_try + S_try
                    succ = (rtt <= tau)
                    if attempt == 0:
                        first_to = np.mean(~succ)
                    act_idx = np.where(active)[0]
                    succ_idx = act_idx[succ]
                    fail_idx = act_idx[~succ]
                    t_arr[succ_idx] += D_try[succ] + S_try[succ]
                    t_arr[fail_idx] += tau + backoff
                    done[succ_idx] = True
                t_arr[~done] = np.inf  # 达到尝试上限仍未成功者不参与分配
                return t_arr, first_to

            T1, f1 = sim_group(R1, sd1)
            T2, f2 = sim_group(R2, sd2)
            completed = np.isfinite(T1).sum() + np.isfinite(T2).sum()
            min_completed[dist_type] = min(min_completed[dist_type], completed)
            p1_acc.append(f1)
            p2_acc.append(f2)
            cutoff = np.partition(np.concatenate([T1, T2]), K - 1)[K - 1]
            w1_acc.append(np.mean(np.isfinite(T1) & (T1 <= cutoff)))
            w2_acc.append(np.mean(np.isfinite(T2) & (T2 <= cutoff)))
        return np.mean(w1_acc), np.mean(w2_acc), np.mean(p1_acc), np.mean(p2_acc)

    for mu_S in mu_S_grid:
        w1g, w2g, p1g, p2g = run_coupled_sim(mu_S, "gauss")
        w1l, w2l, _, _ = run_coupled_sim(mu_S, "lognormal")
        w1_gauss.append(w1g)
        w2_gauss.append(w2g)
        p1_gauss.append(p1g)
        p2_gauss.append(p2g)
        w1_ln.append(w1l)
        w2_ln.append(w2l)

    print("硬超时各轮最少有效人数", min_completed)
    print(f"4A 超时截断耦合 (alpha={alpha}, tau={tau}ms, 边界={tau - 2*mu_D}ms):")
    for i in [0, 6, 10, 12, 14]:
        print(f"  mu_S={mu_S_grid[i]:5.1f} | 高斯 p1={p1_gauss[i]:.3f}, p2={p2_gauss[i]:.3f}, W1={w1_gauss[i]:.4f}, W2={w2_gauss[i]:.4f}")

    # --- 4B: 抖动伴随丢包惩罚 (p1=0.05 固定, p2 从 0.05 增至 0.65) ---
    p1_base = 0.05
    p2_grid = np.linspace(0.05, 0.65, 13)
    v1_4b = np.sqrt(sigma_R ** 2 + sd1 ** 2)
    v2_4b = np.sqrt(sigma_R ** 2 + sd2 ** 2)
    mu_T_4b = mu_R + mu_D
    mu_Y_4b, sigma_Y_4b = 1000.0, 100.0
    alpha_list_4b = [0.15, 0.25, 0.40]
    results_4b = {}

    for a_val in alpha_list_4b:
        K_val = int(round(a_val * N))
        theo_diff, sim_diff = [], []
        for p2_val in p2_grid:
            # 理论波次-1 近似（当 alpha < 0.5*(1-p1) + 0.5*(1-p2)）
            q1, q2 = 1.0 - p1_base, 1.0 - p2_val
            q_bar = 0.5 * (q1 + q2)
            if a_val < q_bar - 1e-4:
                def mix_cdf(t):
                    return 0.5 * q1 * stats.norm.cdf((t - mu_T_4b) / v1_4b) + 0.5 * q2 * stats.norm.cdf((t - mu_T_4b) / v2_4b) - a_val
                t_cut = brentq(mix_cdf, mu_T_4b - 6 * v2_4b, mu_T_4b + 6 * v2_4b)
                w1_th = q1 * stats.norm.cdf((t_cut - mu_T_4b) / v1_4b)
                w2_th = q2 * stats.norm.cdf((t_cut - mu_T_4b) / v2_4b)
                theo_diff.append(w2_th - w1_th)
            else:
                theo_diff.append(np.nan)

            diff_acc = []
            for _ in range(350):
                nf1 = rng.geometric(q1, size=n1) - 1
                nf2 = rng.geometric(q2, size=n2) - 1
                T1 = rng.normal(mu_T_4b, v1_4b, size=n1) + nf1 * mu_Y_4b + np.sqrt(nf1) * sigma_Y_4b * rng.normal(size=n1)
                T2 = rng.normal(mu_T_4b, v2_4b, size=n2) + nf2 * mu_Y_4b + np.sqrt(nf2) * sigma_Y_4b * rng.normal(size=n2)
                cutoff = np.partition(np.concatenate([T1, T2]), K_val - 1)[K_val - 1]
                diff_acc.append(np.mean(T2 <= cutoff) - np.mean(T1 <= cutoff))
            sim_diff.append(np.mean(diff_acc))
        results_4b[a_val] = (np.array(theo_diff), np.array(sim_diff))
        print(f"4B 丢包反转 alpha={a_val:.2f}: p2=0.05时 W2-W1={sim_diff[0]:+.4f} -> p2=0.65时 W2-W1={sim_diff[-1]:+.4f}")

    # --- 4C: 内生重试风暴平衡点 -q ln q = rho_0 ---
    rho_grid = np.linspace(0.01, 0.55, 220)
    q_eq = []
    for rho0 in rho_grid:
        if rho0 <= np.exp(-1):
            q_root = brentq(lambda q: -q * np.log(q) - rho0, np.exp(-1), 1.0 - 1e-12)
            q_eq.append(q_root)
        else:
            q_eq.append(0.0)
    q_eq = np.array(q_eq)

    rho_test = np.linspace(0.04, 0.52, 17)
    q_dyn_final = []
    for rho0 in rho_test:
        q = 1.0
        for _ in range(60):
            q = np.exp(-rho0 / max(q, 1e-8))
        q_dyn_final.append(q)

    fig, axes = make_panels()

    # (a) 硬超时阈值截断
    ax = axes[0]
    ax.plot(mu_S_grid, w1_gauss, color="#1f77b4", lw=2.2, marker="s", ms=3.8, label=r"正态下限修正 · 稳健组 $W_1$ ($\sigma_1=10$)")
    ax.plot(mu_S_grid, w2_gauss, color="#d62728", lw=2.2, marker="o", ms=3.8, label=r"正态下限修正 · 高抖动组 $W_2$ ($\sigma_2=75$)")
    ax.plot(mu_S_grid, w1_ln, color="#1f77b4", lw=1.4, ls="--", alpha=0.8, label=r"对数正态 · 稳健组 $W_1$")
    ax.plot(mu_S_grid, w2_ln, color="#d62728", lw=1.4, ls="--", alpha=0.8, label=r"对数正态 · 高抖动组 $W_2$")
    ax.axhline(alpha, color="gray", ls=":", lw=1.2, label=rf"名额基准 $\alpha={alpha}$")
    ax.axvline(tau - 2 * mu_D, color="black", ls="--", lw=1.3, label=rf"参考值 $\theta - 2\mu_D = {tau - 2*mu_D:.0f}\mathrm{{ms}}$")
    ax.set_title(r"(a) 硬超时下的分组中签率 ($\alpha=25\%$)", fontsize=10.2)
    ax.set_xlabel(r"服务器处理时间参数 $\mu_S$ ($\mathrm{ms}$)")
    ax.set_ylabel("最终中签率")
    ax.set_ylim(-0.02, 0.85)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper left", ncol=1, framealpha=0.92)

    # (b) 丢包惩罚逆转
    ax = axes[1]
    cols_4b = {0.15: "#d62728", 0.25: "#1f77b4", 0.40: "#2ca02c"}
    for a_val in alpha_list_4b:
        th_d, sm_d = results_4b[a_val]
        ax.plot(p2_grid, th_d, color=cols_4b[a_val], lw=2.0, label=rf"$\alpha={a_val:.2f}$ (首轮近似)")
        ax.scatter(p2_grid, sm_d, color=cols_4b[a_val], s=24, marker="o", label=rf"$\alpha={a_val:.2f}$ (仿真)")
    ax.axhline(0, color="black", lw=1.1, ls="--")
    ax.set_title(r"(b) 独立丢包下的组间差异 ($p_1=0.05$)", fontsize=10.2)
    ax.set_xlabel(r"高抖动组单次失败概率 $p_2$")
    ax.set_ylabel(r"中签率差 $W_2 - W_1$")
    ax.set_ylim(-0.46, 0.56)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper right", ncol=2, framealpha=0.92)

    # (c) 负载反馈的正均衡与迭代极限
    ax = axes[2]
    # 临界点右侧没有正根，分段绘制迭代极限。
    rho_crit = np.exp(-1)
    valid = rho_grid < rho_crit
    rho_branch = np.append(rho_grid[valid], rho_crit)
    success = np.append(q_eq[valid], rho_crit)
    ax.plot([rho_crit, 0.55], [0, 0], color="#1f77b4", lw=1.8)
    ax.plot([rho_crit, 0.55], [1, 1], color="#d62728", lw=1.8, ls="--")
    ax.plot(rho_branch, success, color="#1f77b4", lw=2.4, label=r"成功率极限")
    ax.scatter(rho_test, q_dyn_final, color="#1f77b4", s=24, marker="o", zorder=5, label="从 1 出发迭代 60 次")
    ax.plot(rho_branch, 1.0 - success, color="#d62728", lw=2.2, ls="--", label=r"失败率极限")
    ax.axvline(rho_crit, color="black", ls=":", lw=1.6, label=rf"临界负载 $\rho_0^* = e^{{-1}} \approx {rho_crit:.3f}$")
    ax.axvspan(rho_crit, 0.56, color="#d62728", alpha=0.10, label="无正均衡")
    ax.scatter([rho_crit], [rho_crit], color="black", s=50, zorder=6)
    ax.annotate("临界点\n" + r"$(e^{-1}, e^{-1})$", xy=(rho_crit, rho_crit), xytext=(0.405, 0.42),
                arrowprops=dict(arrowstyle="->", lw=1.2, color="black"), fontsize=8.5, ha="left")
    ax.set_title(r"(c) 指数反馈模型的临界负载 ($-q\ln q = \rho_0$)", fontsize=10.2)
    ax.set_xlabel(r"初始负载比 $\rho_0 = N / \Lambda_0$")
    ax.set_ylabel("成功概率 / 失败概率")
    ax.set_xlim(0.01, 0.56)
    ax.set_ylim(-0.03, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.2, loc="center left", bbox_to_anchor=(0.01, 0.60), framealpha=0.92)

    fig.tight_layout(pad=1.1, h_pad=1.6, w_pad=1.4)
    out_path = os.path.join(FIG_DIR, "fig4_timeout_coupling_and_storm.png")
    plt.savefig(out_path)
    plt.close(fig)
    print(f"已保存图4: {out_path}")


if __name__ == "__main__":
    rng = np.random.default_rng(20261210)
    experiment_1_baseline_jitter(rng)
    experiment_2_heterogeneous_variance(rng)
    experiment_3_server_lag_retries(rng)
    experiment_4_timeout_coupling_and_storm(rng)
    print("\n全部仿真验证与制图完成！")
