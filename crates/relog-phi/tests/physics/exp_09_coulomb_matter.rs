use relog_phi::core::space::GraphConfig;
use relog_phi::experiments::exp_09_coulomb_matter::{
    CoulombH2Config, CoulombMatterParams, CoulombShellsConfig, IsotropicCoulombConfig,
    JointU1CoulombConfig, run_coulomb_h2, run_coulomb_shells, run_isotropic_coulomb,
    run_joint_u1_coulomb,
};

#[test]
fn exp_09_isotropic_3d_coulomb_attraction_and_repulsion() {
    for seed in [7u32, 42, 137] {
        let mut params = CoulombMatterParams::default();
        params.nuclear.keep_bulk_q = 4010;
        params.e_keep_bulk_q = 4010;
        let cfg = IsotropicCoulombConfig {
            seed,
            target_nodes: 16_000,
            max_ticks: 200,
            graph: GraphConfig::closed_s3(),
            params,
            relax_ticks: 30,
            dress_ticks: 40,
            evolve_ticks: 200,
        };
        let r = run_isotropic_coulomb(&cfg);
        println!(
            "[09-1 seed={seed}] p+e x: {:.2}->{:.2} z: {:.2}->{:.2} ctl: {:.2} (B={:+}/{:+} L={:+}/{:+}) | p+p x: {:.2}->{:.2} z: {:.2}->{:.2} ctl: {:.2} (B={:+}/{:+}) | e+e x: {:.2}->{:.2} z: {:.2}->{:.2} ctl: {:.2} (L={:+}/{:+})",
            r.d_pe_x_init, r.d_pe_x_final,
            r.d_pe_z_init, r.d_pe_z_final,
            r.d_pe_ctl_final,
            r.b_pe_x, r.b_pe_z, r.l_pe_x, r.l_pe_z,
            r.d_pp_x_init, r.d_pp_x_final,
            r.d_pp_z_init, r.d_pp_z_final,
            r.d_pp_ctl_final,
            r.b_pp_x, r.b_pp_z,
            r.d_ee_x_init, r.d_ee_x_final,
            r.d_ee_z_init, r.d_ee_z_final,
            r.d_ee_ctl_final,
            r.l_ee_x, r.l_ee_z,
        );
        assert_eq!(r.b_pe_x, 1);
        assert_eq!(r.l_pe_x, 1);
        assert_eq!(r.b_pe_z, 1);
        assert_eq!(r.l_pe_z, 1);
        assert_eq!(r.b_pp_x, 2);
        assert_eq!(r.b_pp_z, 2);
        assert_eq!(r.l_ee_x, 2);
        assert_eq!(r.l_ee_z, 2);
        assert!(
            r.d_pe_x_final < r.d_pe_x_init - 2.5 && r.d_pe_z_final < r.d_pe_z_init - 2.5,
            "seed={seed}: p+e must attract isotropically along both x and z"
        );
        assert!(
            r.d_pe_x_final < r.d_pe_ctl_final - 3.0,
            "seed={seed}: active Coulomb p+e must beat null control"
        );
        assert!(
            r.d_pp_x_final > r.d_pp_ctl_final + 1.2 && r.d_pp_z_final > r.d_pp_ctl_final + 1.2,
            "seed={seed}: p+p must repel isotropically vs null control along both x and z"
        );
        assert!(
            r.d_ee_x_final > r.d_ee_ctl_final + 0.5 && r.d_ee_z_final > r.d_ee_ctl_final + 0.5,
            "seed={seed}: e+e must repel isotropically vs null control along both x and z"
        );
    }
}

#[test]
fn exp_09_coulomb_h2_symmetry_and_pauli_bond() {
    for seed in [7u32, 42, 137] {
        let mut params = CoulombMatterParams::default();
        params.nuclear.keep_bulk_q = 3980;
        params.e_keep_bulk_q = 3990;
        let cfg = CoulombH2Config {
            seed,
            target_nodes: 20_000,
            max_ticks: 200,
            graph: GraphConfig::closed_s3(),
            params,
            relax_ticks: 30,
            evolve_ticks: 260,
        };
        let r = run_coulomb_h2(&cfg);
        println!(
            "[09-2 H2 seed={seed}] ↑↓(B={:+} L={:+}) wL={:.1} wR={:.1} sym={:.2} mid={:.1}(core={}) Hc={:+} | ↑↑(B={:+} L={:+}) wL={:.1} wR={:.1} mid={:.1}(core={}) Hc={:+}",
            r.s_b, r.s_l, r.s_w_left, r.s_w_right, r.s_sym_ratio, r.s_w_mid, r.s_mid_core, r.s_h_coul,
            r.t_b, r.t_l, r.t_w_left, r.t_w_right, r.t_w_mid, r.t_mid_core, r.t_h_coul,
        );
        assert_eq!(r.s_b, 2);
        assert_eq!(r.s_l, 2);
        assert_eq!(r.t_b, 2);
        assert_eq!(r.t_l, 2);
        assert!(
            r.s_sym_ratio >= 0.70,
            "seed={seed}: Coulomb e-e repulsion must keep H2 ↑↓ cloud symmetric across both protons (sym={:.2})",
            r.s_sym_ratio
        );
        assert!(
            r.s_w_mid > r.t_w_mid * 1.5,
            "seed={seed}: H2 ↑↓ covalent midpoint density must clearly exceed ↑↑ antibonding node"
        );
    }
}

#[test]
fn exp_09_coulomb_shells_screening_and_lih() {
    for seed in [7u32, 42, 137] {
        let cfg = CoulombShellsConfig {
            seed,
            target_nodes: 22_000,
            max_ticks: 200,
            graph: GraphConfig::closed_s3(),
            params: CoulombMatterParams::default(),
            relax_ticks: 30,
            evolve_ticks: 260,
        };
        let r = run_coulomb_shells(&cfg);
        println!(
            "[09-3 seed={seed}] He↑↓(re={:.2} He={} fold={:?}) He↑↑(re={:.2} He={} fold={:?}) | Li(B={:+} L={:+} re={:.2} outer={:.1} fold={:?}) | LiH↑↓(wH={:.1} fLi={:?} fH={:?}) LiH↑↑(wH={:.1} fLi={:?} fH={:?})",
            r.he_s_re, r.he_s_he, r.he_s_fold,
            r.he_t_re, r.he_t_he, r.he_t_fold,
            r.li_b, r.li_l, r.li_re, r.li_outer_w, r.li_fold,
            r.lih_s_w_h, r.lih_s_fold_li, r.lih_s_fold_h,
            r.lih_t_w_h, r.lih_t_fold_li, r.lih_t_fold_h,
        );
        assert_eq!(r.he_s_b, 2);
        assert_eq!(r.he_s_l, 2);
        assert_eq!(r.he_t_b, 2);
        assert_eq!(r.he_t_l, 2);
        assert!(r.he_s_fold == (true, 2) && r.he_s_he < r.he_t_he);
        assert_eq!(r.li_b, 3);
        assert_eq!(r.li_l, 3);
        assert!(r.li_re > r.he_s_re + 0.5 && r.li_outer_w > 10.0 && r.li_fold == (false, 3));
        assert_eq!(r.lih_s_b, 4);
        assert_eq!(r.lih_s_l, 4);
        assert_eq!(r.lih_t_b, 4);
        assert_eq!(r.lih_t_l, 4);
        assert!(r.lih_s_fold_li == (true, 2) && r.lih_s_fold_h == (true, 2));
        assert!(r.lih_s_w_h > r.lih_t_w_h * 1.25);
    }
}

#[test]
fn exp_09_joint_u1_and_coulomb_matter_dynamics() {
    for seed in [7u32, 42, 137] {
        let mut params = CoulombMatterParams::default();
        params.nuclear.keep_bulk_q = 4010;
        params.e_keep_bulk_q = 4010;
        let cfg = JointU1CoulombConfig {
            seed,
            target_nodes: 16_000,
            max_ticks: 200,
            graph: GraphConfig::closed_s3(),
            params,
            // Pure unified `AXIS_EM` 4-current `(ρ_Q, J_Q)` drives BOTH electrostatic capture `φ`
            // and live Maxwell `(E, B)` radiation (`em_g_q = em_ge_q = 0`, zero hybrid mixing!).
            em_c2_q: 320,
            em_damp_q: 160,
            em_g_q: 0,
            em_ge_q: 0,
            relax_ticks: 30,
            dress_ticks: 40,
            evolve_ticks: 180,
        };
        let r = run_joint_u1_coulomb(&cfg);
        println!(
            "[09-4 joint U1+Coulomb seed={seed}] p+e: {:.2}->{:.2} B={:+} L={:+} phi_max={} H_E={} H_B={}",
            r.d_init, r.d_final, r.b_final, r.l_final, r.phi_max, r.em_he, r.em_hb,
        );
        assert_eq!((r.b_final, r.l_final), (1, 1));
        assert!(
            r.d_final < r.d_init - 2.0,
            "seed={seed}: joint U(1)+Coulomb must capture p+ + e- ({:.2}->{:.2})",
            r.d_init,
            r.d_final
        );
        assert!(
            r.phi_max > 1_000,
            "seed={seed}: screened neutral H scalar Coulomb φ must stay positive ({})",
            r.phi_max
        );
        assert!(
            r.em_he > 100 && r.em_hb > 100,
            "seed={seed}: unified AXIS_EM 4-current must radiate live E & B alongside scalar Coulomb"
        );
    }
}
