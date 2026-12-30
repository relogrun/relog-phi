use relog_phi::core::space::GraphConfig;
use relog_phi::experiments::exp_08_chemistry::{
    self, ChemistryParams, HydrogenCaptureConfig, MoleculeConfig, ShellPauliConfig,
};

#[test]
fn hydrogen_u1_capture_hierarchy_and_controls_across_3_seeds() {
    let seeds = [7u32, 42, 137];
    let params = ChemistryParams::default();

    let results: Vec<_> = std::thread::scope(|s| {
        let hs: Vec<_> = seeds
            .iter()
            .map(|&seed| {
                s.spawn(move || {
                    let cfg = HydrogenCaptureConfig {
                        seed,
                        target_nodes: 16_000,
                        max_ticks: 120,
                        graph: GraphConfig::closed_s3(),
                        params,
                        along_z: true,
                        relax_ticks: 120,
                        dress_ticks: 80,
                        evolve_ticks: 250,
                        relax_keep_q: 3750,
                        dress_keep_q: 3600,
                        dress_em_damp_q: 240,
                        live_em_damp_q: 64,
                    };
                    cfg.validate().unwrap();
                    let rz = exp_08_chemistry::run_hydrogen_capture(&cfg);
                    (seed, rz)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });

    // Also check equatorial overlap capture (`along_z = false`) on seed 42.
    let rx = exp_08_chemistry::run_hydrogen_capture(&HydrogenCaptureConfig {
        seed: 42,
        target_nodes: 16_000,
        max_ticks: 120,
        graph: GraphConfig::closed_s3(),
        params,
        along_z: false,
        relax_ticks: 120,
        dress_ticks: 80,
        evolve_ticks: 250,
        relax_keep_q: 3750,
        dress_keep_q: 3600,
        dress_em_damp_q: 240,
        live_em_damp_q: 64,
    });

    for (seed, r) in &results {
        println!(
            "[08A z-capture seed={seed:>3}] B={} L={} d0={:.2} -> att_min={:.2} att={:.2} | ctl={:.2} | rep={:.2} | rp={:.2} re={:.2} Fold=({}, {})",
            r.b_att,
            r.l_att,
            r.d_init,
            r.d_att_min,
            r.d_att_final,
            r.d_ctl_final,
            r.d_rep_final,
            r.r_p_final,
            r.r_e_final,
            r.h_fold_closed,
            r.h_fold_invariant
        );
    }
    println!(
        "[08A x-overlap seed= 42] B={} L={} d0={:.2} -> att_min={:.2} att={:.2} | ctl={:.2} | rep={:.2}",
        rx.b_att, rx.l_att, rx.d_init, rx.d_att_min, rx.d_att_final, rx.d_ctl_final, rx.d_rep_final
    );

    for (seed, r) in &results {
        // Exact dual-layer topological charge conservation (`B = +1, L = +1`).
        assert_eq!(r.b_att, 1, "seed {seed}: proton B must stay +1");
        assert_eq!(r.l_att, 1, "seed {seed}: electron L must stay +1");
        // Dynamic U(1) capture strictly beats U(1)=0 control, while opposite polarity strictly repels.
        assert!(
            r.d_att_min < 2.2 && r.d_att_final < r.d_ctl_final - 1.5,
            "seed {seed}: expected p+e U(1) capture (min={:.2}, final={:.2} vs ctl={:.2})",
            r.d_att_min,
            r.d_att_final,
            r.d_ctl_final
        );
        assert!(
            r.d_rep_final > r.d_ctl_final + 2.5,
            "seed {seed}: expected opposite-polarity repulsion ({:.2} vs ctl={:.2})",
            r.d_rep_final,
            r.d_ctl_final
        );
        // Atomic cloud hierarchy: light electron cloud strictly surrounds compact proton core.
        assert!(
            r.r_e_final > r.r_p_final * 1.15,
            "seed {seed}: expected r_e ({:.2}) > 1.15 * r_p ({:.2})",
            r.r_e_final,
            r.r_p_final
        );
        // Native relog-dc Fold recognizes single electron `1s¹` as an OPEN valence shell.
        assert!(!r.h_fold_closed && r.h_fold_invariant == 1);
    }

    assert_eq!(rx.b_att, 1);
    assert_eq!(rx.l_att, 1);
    assert!(rx.d_att_min < 2.2 && rx.d_att_final < rx.d_ctl_final - 1.5);
    assert!(rx.d_rep_final > rx.d_ctl_final + 2.5);
}

#[test]
fn helium_pauli_exclusion_and_lithium_open_shell_across_3_seeds() {
    let seeds = [7u32, 42, 137];
    let params = ChemistryParams::default();

    let results: Vec<_> = std::thread::scope(|s| {
        let hs: Vec<_> = seeds
            .iter()
            .map(|&seed| {
                s.spawn(move || {
                    let cfg = ShellPauliConfig {
                        seed,
                        target_nodes: 24_000,
                        max_ticks: 120,
                        graph: GraphConfig::closed_s3(),
                        params,
                        relax_ticks: 60,
                        evolve_ticks: 260,
                    };
                    cfg.validate().unwrap();
                    (seed, exp_08_chemistry::run_pauli_shells(&cfg))
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for (seed, r) in &results {
        println!(
            "[08B seed={seed:>3}] He ↑↓: B={} L={} re={:.2} He={} Htot={} cl={:?} Fold=({},{}) | He ↑↑: B={} L={} re={:.2} He={} Htot={} cl={:?} Fold=({},{}) | Li: B={} L={} re={:.2} Fold=({},{})",
            r.he_s_b,
            r.he_s_l,
            r.he_s_re,
            r.he_s_he,
            r.he_s_htot,
            r.he_s_clusters,
            r.he_s_fold_closed,
            r.he_s_fold_inv,
            r.he_t_b,
            r.he_t_l,
            r.he_t_re,
            r.he_t_he,
            r.he_t_htot,
            r.he_t_clusters,
            r.he_t_fold_closed,
            r.he_t_fold_inv,
            r.li_b,
            r.li_l,
            r.li_re,
            r.li_fold_closed,
            r.li_fold_inv
        );

        // Exact nuclear and electronic topological charges.
        assert_eq!((r.he_s_b, r.he_s_l), (2, 2));
        assert_eq!((r.he_t_b, r.he_t_l), (2, 2));
        assert_eq!((r.li_b, r.li_l), (3, 3));

        // He ↑↓ fuses into a single compact closed 1s² shell; He ↑↑ is Pauli-excluded into 2 separated clusters.
        assert_eq!(r.he_s_clusters.len(), 1);
        assert_eq!(r.he_s_clusters[0].1, 2);
        assert_eq!(r.he_t_clusters.len(), 2);
        assert_eq!(r.he_t_clusters[0].1, 1);
        assert_eq!(r.he_t_clusters[1].1, 1);

        assert!(r.he_t_re > r.he_s_re * 1.35, "seed {seed}: He ↑↑ radius must expand >35%");
        assert!(
            r.he_t_he as f64 > r.he_s_he as f64 * 1.35,
            "seed {seed}: He ↑↑ electronic energy must exceed ↑↓ by >35%"
        );
        assert!(
            r.he_t_htot as f64 > r.he_s_htot as f64 * 1.15,
            "seed {seed}: He ↑↑ total energy must exceed ↑↓ by >15%"
        );

        // Native relog-dc Fold(AXIS_VALENCE, AXIS_CHARGE_L): He ↑↓ CLOSED (2), He ↑↑ OPEN, Li OPEN (3).
        assert!(r.he_s_fold_closed && r.he_s_fold_inv == 2);
        assert!(!r.he_t_fold_closed);
        assert!(!r.li_fold_closed && r.li_fold_inv == 3);
        assert!(r.li_re > r.he_s_re, "seed {seed}: Li electron cloud must exceed closed He 1s²");
    }
}

#[test]
fn covalent_h2_closed_shell_he2_and_ionic_lih_across_3_seeds() {
    let seeds = [7u32, 42, 137];
    let params = ChemistryParams::default();

    let results: Vec<_> = std::thread::scope(|s| {
        let hs: Vec<_> = seeds
            .iter()
            .map(|&seed| {
                s.spawn(move || {
                    let cfg = MoleculeConfig {
                        seed,
                        target_nodes: 24_000,
                        max_ticks: 120,
                        graph: GraphConfig::closed_s3(),
                        params,
                        relax_ticks: 60,
                        evolve_ticks: 240,
                    };
                    cfg.validate().unwrap();
                    (seed, exp_08_chemistry::run_molecules(&cfg))
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut he2_dhe_sum = 0.0;
    for (seed, r) in &results {
        println!(
            "[08C-H2  seed={seed:>3}] ↑↓: B={} L={} mid=({},{:.1}) bindHe={:+.1}% cl={:?} | ↑↑: B={} L={} mid=({},{:.1}) bindHe={:+.1}% cl={:?}",
            r.h2_s_b,
            r.h2_s_l,
            r.h2_s_mid_core,
            r.h2_s_mid_weight,
            r.h2_s_bind_he_pct,
            r.h2_s_clusters,
            r.h2_t_b,
            r.h2_t_l,
            r.h2_t_mid_core,
            r.h2_t_mid_weight,
            r.h2_t_bind_he_pct,
            r.h2_t_clusters,
        );
        println!(
            "[08C-He2 seed={seed:>3}] B={} L={} mid=({},{:.1}) dHe_vs_2He={:+.1}% cl={:?} Fold_L={:?} Fold_R={:?}",
            r.he2_b,
            r.he2_l,
            r.he2_mid_core,
            r.he2_mid_weight,
            r.he2_dhe_vs_2he_pct,
            r.he2_clusters,
            r.he2_fold_l,
            r.he2_fold_r,
        );
        println!(
            "[08C-LiH seed={seed:>3}] ↑↓: B={} L={} He={} w_H={:.1} Fold_Li={:?} Fold_H={:?} | ↑↑: B={} L={} He={} w_H={:.1} Fold_Li={:?} Fold_H={:?}",
            r.lih_s_b,
            r.lih_s_l,
            r.lih_s_he,
            r.lih_s_w_h,
            r.lih_s_fold_li,
            r.lih_s_fold_h,
            r.lih_t_b,
            r.lih_t_l,
            r.lih_t_he,
            r.lih_t_w_h,
            r.lih_t_fold_li,
            r.lih_t_fold_h,
        );

        // 1. H2 covalent singlet vs antibonding triplet.
        assert_eq!((r.h2_s_b, r.h2_s_l), (2, 2));
        assert_eq!((r.h2_t_b, r.h2_t_l), (2, 2));
        assert!(
            r.h2_s_bind_he_pct > 7.0 && r.h2_t_bind_he_pct < 0.0,
            "seed {seed}: H2 ↑↓ must bind ({:+.1}%) and ↑↑ must be antibonding ({:+.1}%)",
            r.h2_s_bind_he_pct,
            r.h2_t_bind_he_pct
        );
        assert!(r.h2_s_mid_core >= 80 && r.h2_t_mid_core == 0);
        assert!(r.h2_s_mid_weight > r.h2_t_mid_weight * 8.0);
        assert_eq!(r.h2_s_clusters.len(), 1);
        assert_eq!(r.h2_s_clusters[0].1, 2);
        assert_eq!(r.h2_t_clusters.len(), 2);

        // 2. He + He at identical separation d = 8.0 stays two unmerged closed 1s² shells.
        assert_eq!((r.he2_b, r.he2_l), (4, 4));
        assert_eq!(r.he2_clusters.len(), 2);
        assert_eq!((r.he2_clusters[0].1, r.he2_clusters[1].1), (2, 2));
        assert!(r.he2_mid_core <= 5 && r.h2_s_mid_weight > r.he2_mid_weight * 6.0);
        assert_eq!(r.he2_fold_l, (true, 2));
        assert_eq!(r.he2_fold_r, (true, 2));
        // Even at worst local graph variance, He2 never binds like H2 (-10% vs ~+2.6% mean).
        assert!(r.he2_dhe_vs_2he_pct > -2.0);
        he2_dhe_sum += r.he2_dhe_vs_2he_pct;

        // 3. Li + H valence transfer from honest Li-side start (`x = -0.5`): without scalar Coulomb
        //    `e⁻–e⁻` repulsion (`09-3`), `↑↓` closes `H` into `(true, 2)` with `>1.5×` lepton density
        //    and lower energy than the Pauli-blocked `↑↑` channel (`Fold_H = (false, 1)`), while full
        //    detachment to `Fold_Li = (true, 2)` from `x = -1.0` appears once scalar Coulomb `φ` is added.
        assert_eq!((r.lih_s_b, r.lih_s_l), (4, 4));
        assert_eq!((r.lih_t_b, r.lih_t_l), (4, 4));
        assert_eq!(r.lih_s_fold_h, (true, 2));
        assert_eq!(r.lih_t_fold_li, (false, 3));
        assert_eq!(r.lih_t_fold_h, (false, 1));
        assert!(
            r.lih_s_w_h > r.lih_t_w_h * 1.5,
            "seed {seed}: LiH ↑↓ must transfer valence electron onto H ({:.1} vs {:.1})",
            r.lih_s_w_h,
            r.lih_t_w_h
        );
        assert!(
            r.lih_s_he < r.lih_t_he,
            "seed {seed}: LiH ↑↓ electronic energy ({}) must be below ↑↑ Pauli block ({})",
            r.lih_s_he,
            r.lih_t_he
        );
    }

    let he2_dhe_mean = he2_dhe_sum / seeds.len() as f64;
    println!("[08C-He2 3-seed mean] dHe_vs_2He = {he2_dhe_mean:+.2}% (non-bonding / repulsive)");
    assert!(he2_dhe_mean > 0.5, "expected positive mean He+He closed-shell repulsion");
}
