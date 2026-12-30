//! Backend-agnostic native GPU compute accelerator for fixed-topology `Fabric::step_regime` batches.
//!
//! Supported native backends (selected automatically at build time with zero external Rust crates):
//! - **macOS:** Apple Metal (`src/backends/metal_bridge.m`, Apple Silicon M1–M4).
//! - **Linux & Windows + CUDA:** NVIDIA CUDA (`src/backends/cuda_bridge.cu`, H100 / A100 / L4 / T4).
//! - **Fallback:** transparent flat-CPU `Fabric::step_regime` whenever no GPU is available or
//!   whenever topological transitions (`Split`, `Merge`), `Fold` marks, or `HoldKind::Latent` are active.
//!
//! Hard invariants:
//! - Strictly consumes the canonical flat topology buffers from `relog_dc::Fabric::prepare_regime_flat`.
//! - Pure integer arithmetic (`i32` / `i64` / `u64`), zero `float`, zero spatial coordinates.
//! - Bit-for-bit identical to CPU `Fabric::step_regime` across `E2`, `E4`, `V4`, `DAMP`, `S1`,
//!   `U1`, `ELECTRON`, `COULOMB`, `ISOSPIN`, and `WEAK`.

#[cfg(phi_gpu_native)]
use std::ffi::c_void;

use relog_dc::{DistinctionAlgebra, Fabric, HoldId, HoldKind, MarkId};

use crate::core::algebra::{
    AXIS_DAMP, AXIS_E2, AXIS_E4, AXIS_ELECTRON, AXIS_EM, AXIS_ISOSPIN, AXIS_S1_PLANAR, AXIS_V4,
    AXIS_WEAK, PhiAlgebra, PhiState,
};

const AX_E2: u32 = 1 << 0;
const AX_E4: u32 = 1 << 1;
const AX_DAMP: u32 = 1 << 2;
const AX_V4: u32 = 1 << 3;
const AX_S1_PLANAR: u32 = 1 << 4;
const AX_EM: u32 = 1 << 5;
const AX_ELECTRON: u32 = 1 << 6;
const AX_ISOSPIN: u32 = 1 << 8;
const AX_WEAK: u32 = 1 << 9;

const FLAG_PINNED: u32 = 1 << 0;
const FLAG_IN_SCOPE: u32 = 1 << 2;

#[cfg(phi_gpu_native)]
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct PhiGpuParams {
    n_traces: u32,
    n_pairs: u32,
    stiffness_q: i32,
    skyrme_q: i32,
    keep_bulk_q: i32,
    _pad: i32,
    pion_m_q: i32,
    v4_q: i32,
    em_c2_q: i32,
    em_damp_q: i32,
    em_g_q: i32,
    axis_mask: u32,
    e_stiffness_q: i32,
    e_skyrme_q: i32,
    e_keep_bulk_q: i32,
    e_pion_m_q: i32,
    e_v4_q: i32,
    em_ge_q: i32,
    coul_damp_q: i32,
    coul_m2_q: i32,
    coul_g_q: i32,
    coul_f_q: i32,
    iso_k_q: i32,
    iso_keep_q: i32,
    iso_well_q: i32,
    iso_bias_q: i32,
    weak_g_q: i32,
    _pad2: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct GpuPairEntry {
    peer: u32,
    hold_idx: u32,
    sign: i32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct GpuTriEntry {
    b: u32,
    c: u32,
    h_ab: u32,
    h_ac: u32,
    s_ab: i32,
    s_ac: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct GpuEdgeTriEntry {
    /// Edge `(u, c)` dense hold index (`A_{u->c} = s_uc * h[h_uc]`).
    h_uc: u32,
    /// Edge `(v, c)` dense hold index (`A_{v->c} = s_vc * h[h_vc]`).
    h_vc: u32,
    /// Third vertex `c` of the incident triangle `(u, v, c)`.
    c: u32,
    /// Sign `±1` for `A_{u->c} = s_uc * h[h_uc]`.
    s_uc: i32,
    /// Sign `±1` for `A_{v->c} = s_vc * h[h_vc]`.
    s_vc: i32,
    _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct GpuPairEndpoints {
    u: u32,
    v: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct GpuQuadEntry {
    b: u32,
    c: u32,
    d: u32,
    _pad: u32,
    /// Dense 2-ary hold indices for `[ub, uc, ud, bc, bd, cd]`.
    h: [u32; 6],
    /// Orientation signs (`+1`, `-1`, or `0`) for `[u->b, u->c, u->d, b->c, b->d, c->d]`.
    s: [i32; 6],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct GpuEdgeQuadEntry {
    /// Other two vertices `(c, d)` ordered so `(u, v, c, d)` is an EVEN permutation of the tetrahedron.
    c: u32,
    d: u32,
}

#[cfg(phi_gpu_native)]
unsafe extern "C" {
    fn phi_gpu_available() -> i32;
    fn phi_gpu_backend_name(buf: *mut u8, cap: usize) -> usize;
    fn phi_gpu_device_name(buf: *mut u8, cap: usize) -> usize;
    fn phi_gpu_session_create(
        n_traces: u32,
        n_pairs: u32,
        has_em: i32,
        has_electron: i32,
        has_isospin: i32,
        deg_in: *const u32,
        pair_off_in: *const u32,
        pairs_in: *const GpuPairEntry,
        pairs_len: u32,
        tri_off_in: *const u32,
        tris_in: *const GpuTriEntry,
        tris_len: u32,
        pair_uv_in: *const GpuPairEndpoints,
        edge_tri_off_in: *const u32,
        edge_tris_in: *const GpuEdgeTriEntry,
        edge_tris_len: u32,
        quad_off_in: *const u32,
        quads_in: *const GpuQuadEntry,
        quads_len: u32,
        edge_quad_off_in: *const u32,
        edge_quads_in: *const GpuEdgeQuadEntry,
        edge_quads_len: u32,
    ) -> *mut c_void;
    fn phi_gpu_session_step(
        handle: *mut c_void,
        params: *const PhiGpuParams,
        n_ticks: u32,
        upload_state: i32,
        download_state: i32,
        q_cur_io: *mut i32,
        q_prev_io: *mut i32,
        qe_cur_io: *mut i32,
        qe_prev_io: *mut i32,
        phi_cur_io: *mut i32,
        phi_prev_io: *mut i32,
        iso_cur_io: *mut i32,
        iso_prev_io: *mut i32,
        flags_in: *const u32,
        h_cur_io: *mut i64,
        h_prev_io: *mut i64,
    ) -> i32;
    fn phi_gpu_session_read_subset(
        handle: *mut c_void,
        read_q: i32,
        trace_ids: *const u32,
        n_watch_traces: u32,
        q_cur_out: *mut i32,
        q_prev_out: *mut i32,
        read_h: i32,
        pair_ids: *const u32,
        n_watch_pairs: u32,
        h_cur_out: *mut i64,
        h_prev_out: *mut i64,
    ) -> i32;
    fn phi_gpu_session_destroy(handle: *mut c_void);
}

/// Returns `true` if a native GPU compute device (Apple Metal or NVIDIA CUDA) is available.
pub fn gpu_available() -> bool {
    #[cfg(phi_gpu_native)]
    {
        // SAFETY: pure read-only query against the native Metal or CUDA backend.
        unsafe { phi_gpu_available() != 0 }
    }
    #[cfg(not(phi_gpu_native))]
    {
        false
    }
}

/// Returns the active GPU backend name (`"Metal"` or `"CUDA"`), or `None` if unavailable.
pub fn gpu_backend_name() -> Option<String> {
    #[cfg(phi_gpu_native)]
    {
        let mut buf = [0u8; 32];
        // SAFETY: writes at most `buf.len() - 1` UTF-8 bytes plus null terminator.
        let len = unsafe { phi_gpu_backend_name(buf.as_mut_ptr(), buf.len()) };
        if len == 0 {
            None
        } else {
            String::from_utf8(buf[..len].to_vec()).ok()
        }
    }
    #[cfg(not(phi_gpu_native))]
    {
        None
    }
}

/// Returns the active GPU device name (e.g. `"Apple M2"` or `"NVIDIA H100 80GB HBM3"`), or `None`.
pub fn gpu_device_name() -> Option<String> {
    #[cfg(phi_gpu_native)]
    {
        let mut buf = [0u8; 128];
        // SAFETY: writes at most `buf.len() - 1` UTF-8 bytes plus null terminator.
        let len = unsafe { phi_gpu_device_name(buf.as_mut_ptr(), buf.len()) };
        if len == 0 {
            None
        } else {
            String::from_utf8(buf[..len].to_vec()).ok()
        }
    }
    #[cfg(not(phi_gpu_native))]
    {
        None
    }
}

/// Reusable persistent GPU session and CSR buffer bundle built directly from
/// `relog_dc::Fabric::prepare_regime_flat`.
///
/// Works identically across Apple Metal and NVIDIA CUDA (H100 / A100 / L4 / T4): static CSR
/// topology (`pairs`, `tris`, `edge_tris`) is uploaded to GPU memory **once** per topology version
/// and reused across all consecutive relaxation, evolution, and frame-rendering calls.
#[derive(Debug)]
pub struct GpuBatch {
    regime: MarkId,
    topo_version: u64,
    max_k: usize,
    hold_dyn: bool,
    has_e4: bool,
    has_electron: bool,
    has_em: bool,
    has_isospin: bool,
    n_traces: usize,
    scope: Vec<MarkId>,
    pair_hold_ids: Vec<HoldId>,
    flags: Vec<u32>,
    deg_of: Vec<u32>,
    pair_off: Vec<u32>,
    pairs: Vec<GpuPairEntry>,
    tri_off: Vec<u32>,
    tris: Vec<GpuTriEntry>,
    pair_uv: Vec<GpuPairEndpoints>,
    edge_tri_off: Vec<u32>,
    edge_tris: Vec<GpuEdgeTriEntry>,
    quad_off: Vec<u32>,
    quads: Vec<GpuQuadEntry>,
    edge_quad_off: Vec<u32>,
    edge_quads: Vec<GpuEdgeQuadEntry>,
    q_cur: Vec<i32>,
    q_prev: Vec<i32>,
    qe_cur: Vec<i32>,
    qe_prev: Vec<i32>,
    phi_cur: Vec<i32>,
    phi_prev: Vec<i32>,
    iso_cur: Vec<i32>,
    iso_prev: Vec<i32>,
    h_cur: Vec<i64>,
    h_prev: Vec<i64>,
    watch_trace_ids: Vec<u32>,
    watch_pair_dense: Vec<u32>,
    watch_pair_hids: Vec<HoldId>,
    watch_cache_raw: Vec<MarkId>,
    watch_cache_regime: MarkId,
    watch_cache_topo: u64,
    watch_cache_hold_dyn: bool,
    watch_q_cur: Vec<i32>,
    watch_q_prev: Vec<i32>,
    watch_h_cur: Vec<i64>,
    watch_h_prev: Vec<i64>,
    state_resident: bool,
    last_trace_dyn: bool,
    has_nonzero_phi: bool,
    #[cfg(phi_gpu_native)]
    session: *mut c_void,
}

impl Default for GpuBatch {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for GpuBatch {
    fn drop(&mut self) {
        self.destroy_session();
    }
}

#[derive(Clone, Copy)]
struct TopoFlags {
    hold_dyn: bool,
    has_e4: bool,
    has_electron: bool,
    has_em: bool,
    has_isospin: bool,
}

impl GpuBatch {
    pub fn new() -> Self {
        Self {
            regime: 0,
            topo_version: 0,
            max_k: 0,
            hold_dyn: false,
            has_e4: false,
            has_electron: false,
            has_em: false,
            has_isospin: false,
            n_traces: 0,
            scope: Vec::new(),
            pair_hold_ids: Vec::new(),
            flags: Vec::new(),
            deg_of: Vec::new(),
            pair_off: Vec::new(),
            pairs: Vec::new(),
            tri_off: Vec::new(),
            tris: Vec::new(),
            pair_uv: Vec::new(),
            edge_tri_off: Vec::new(),
            edge_tris: Vec::new(),
            quad_off: Vec::new(),
            quads: Vec::new(),
            edge_quad_off: Vec::new(),
            edge_quads: Vec::new(),
            q_cur: Vec::new(),
            q_prev: Vec::new(),
            qe_cur: Vec::new(),
            qe_prev: Vec::new(),
            phi_cur: Vec::new(),
            phi_prev: Vec::new(),
            iso_cur: Vec::new(),
            iso_prev: Vec::new(),
            h_cur: Vec::new(),
            h_prev: Vec::new(),
            watch_trace_ids: Vec::new(),
            watch_pair_dense: Vec::new(),
            watch_pair_hids: Vec::new(),
            watch_cache_raw: Vec::new(),
            watch_cache_regime: usize::MAX,
            watch_cache_topo: 0,
            watch_cache_hold_dyn: false,
            watch_q_cur: Vec::new(),
            watch_q_prev: Vec::new(),
            watch_h_cur: Vec::new(),
            watch_h_prev: Vec::new(),
            state_resident: false,
            last_trace_dyn: false,
            has_nonzero_phi: false,
            #[cfg(phi_gpu_native)]
            session: std::ptr::null_mut(),
        }
    }

    /// Mark GPU-resident field state stale so the next `step_n_resident` call re-uploads from CPU.
    ///
    /// Call this if you mutate trace `q` / `prev.q` / `pinned` or hold values on the
    /// CPU between consecutive `step_n_resident` calls. Changing `PhiAlgebra` parameters alone
    /// (such as `keep_bulk_q` between quench and evolution) does **not** require invalidation.
    pub fn invalidate_state(&mut self) {
        self.state_resident = false;
    }

    fn destroy_session(&mut self) {
        self.state_resident = false;
        #[cfg(phi_gpu_native)]
        if !self.session.is_null() {
            // SAFETY: `self.session` was returned by `phi_gpu_session_create` and is destroyed once.
            unsafe { phi_gpu_session_destroy(self.session) };
            self.session = std::ptr::null_mut();
        }
    }

    #[cfg(phi_gpu_native)]
    fn ensure_session(&mut self) -> bool {
        if !self.session.is_null() {
            return true;
        }
        if self.n_traces == 0 {
            return false;
        }
        // SAFETY: all slices live for the duration of the create call and sizes match lengths.
        let handle = unsafe {
            phi_gpu_session_create(
                self.n_traces as u32,
                self.pair_hold_ids.len() as u32,
                i32::from(self.has_em),
                i32::from(self.has_electron),
                i32::from(self.has_isospin),
                self.deg_of.as_ptr(),
                self.pair_off.as_ptr(),
                self.pairs.as_ptr(),
                self.pairs.len() as u32,
                self.tri_off.as_ptr(),
                self.tris.as_ptr(),
                self.tris.len() as u32,
                self.pair_uv.as_ptr(),
                self.edge_tri_off.as_ptr(),
                self.edge_tris.as_ptr(),
                self.edge_tris.len() as u32,
                self.quad_off.as_ptr(),
                self.quads.as_ptr(),
                self.quads.len() as u32,
                self.edge_quad_off.as_ptr(),
                self.edge_quads.as_ptr(),
                self.edge_quads.len() as u32,
            )
        };
        if handle.is_null() {
            return false;
        }
        self.session = handle;
        self.state_resident = false;
        true
    }

    fn sync_topology(
        &mut self,
        fabric: &mut Fabric<PhiState>,
        regime: MarkId,
        max_k: usize,
        flags: TopoFlags,
    ) {
        let TopoFlags {
            hold_dyn,
            has_e4,
            has_electron,
            has_em,
            has_isospin,
        } = flags;
        let tv = fabric.topo_version();
        if self.regime == regime
            && self.topo_version == tv
            && self.max_k == max_k
            && self.hold_dyn == hold_dyn
            && self.has_e4 == has_e4
            && self.has_electron == has_electron
            && self.has_em == has_em
            && self.has_isospin == has_isospin
            && !self.scope.is_empty()
        {
            return;
        }
        self.destroy_session();
        self.watch_cache_topo = 0;
        let n = fabric.marks.len();
        let n_holds = fabric.holds.len();
        let cache = fabric.prepare_regime_flat(regime, max_k, hold_dyn);

        self.regime = regime;
        self.topo_version = tv;
        self.max_k = max_k;
        self.hold_dyn = hold_dyn;
        self.has_e4 = has_e4;
        self.has_electron = has_electron;
        self.has_em = has_em;
        self.has_isospin = has_isospin;
        self.n_traces = n;
        self.scope.clear();
        self.scope.extend_from_slice(&cache.scope);

        self.flags.clear();
        self.flags.resize(n, 0);
        self.deg_of.clear();
        self.deg_of.resize(n, 0);
        for &u in &cache.scope {
            self.deg_of[u] = cache.deg_of[u] as u32;
        }

        // Map global `HoldId` -> dense `0..n_pairs` index for fast GPU hold indexing.
        let n_pairs = cache.pair_holds.len();
        let mut hold_to_dense = vec![u32::MAX; n_holds];
        self.pair_hold_ids.clear();
        self.pair_hold_ids.reserve(n_pairs);
        self.pair_uv.clear();
        if hold_dyn {
            self.pair_uv.reserve(n_pairs);
        }

        let mut pair_deg = vec![0u32; n];
        for (dense, &(hid, u, v)) in cache.pair_holds.iter().enumerate() {
            hold_to_dense[hid] = dense as u32;
            self.pair_hold_ids.push(hid);
            pair_deg[u] += 1;
            pair_deg[v] += 1;
            if hold_dyn {
                self.pair_uv.push(GpuPairEndpoints {
                    u: u as u32,
                    v: v as u32,
                });
            }
        }

        // Build 2-ary gather CSR (`pair_off`, `pairs`).
        self.pair_off.clear();
        self.pair_off.resize(n + 1, 0);
        for u in 0..n {
            self.pair_off[u + 1] = self.pair_off[u] + pair_deg[u];
        }
        let total_pairs = self.pair_off[n] as usize;
        self.pairs.clear();
        self.pairs.resize(total_pairs, GpuPairEntry::default());
        let mut cursor = self.pair_off[..n].to_vec();
        for (dense, &(_, u, v)) in cache.pair_holds.iter().enumerate() {
            let pu = cursor[u] as usize;
            cursor[u] += 1;
            self.pairs[pu] = GpuPairEntry {
                peer: v as u32,
                hold_idx: dense as u32,
                sign: 1,
                _pad: 0,
            };
            let pv = cursor[v] as usize;
            cursor[v] += 1;
            self.pairs[pv] = GpuPairEntry {
                peer: u as u32,
                hold_idx: dense as u32,
                sign: -1,
                _pad: 0,
            };
        }

        // Build 3-ary corner gather CSR (`tri_off`, `tris`) only when `AXIS_E4` is active,
        // and edge->triangle CSR (`edge_tri_off`, `edge_tris`) when `hold_dyn` is active.
        self.tri_off.clear();
        self.tri_off.resize(n + 1, 0);
        self.tris.clear();
        self.edge_tri_off.clear();
        self.edge_tris.clear();
        if max_k >= 3 && !cache.tri_holds.is_empty() {
            let mut tcur = if has_e4 {
                let mut tri_deg = vec![0u32; n];
                for &(_, a, b, c) in &cache.tri_holds {
                    tri_deg[a] += 1;
                    tri_deg[b] += 1;
                    tri_deg[c] += 1;
                }
                for u in 0..n {
                    self.tri_off[u + 1] = self.tri_off[u] + tri_deg[u];
                }
                let total_tris = self.tri_off[n] as usize;
                self.tris.resize(total_tris, GpuTriEntry::default());
                self.tri_off[..n].to_vec()
            } else {
                Vec::new()
            };

            let mut edge_tri_deg = if hold_dyn {
                vec![0u32; n_pairs]
            } else {
                Vec::new()
            };

            for (ti, &(_, a, b, c)) in cache.tri_holds.iter().enumerate() {
                let (hab, sab, hbc, sbc, hca, sca) = if hold_dyn {
                    let [(eab, kab), (ebc, kbc), (eca, kca)] = cache.tri_edges[ti];
                    let dab = if kab != 0 { hold_to_dense[eab] } else { 0 };
                    let dbc = if kbc != 0 { hold_to_dense[ebc] } else { 0 };
                    let dca = if kca != 0 { hold_to_dense[eca] } else { 0 };
                    let ok = kab != 0
                        && kbc != 0
                        && kca != 0
                        && dab != u32::MAX
                        && dbc != u32::MAX
                        && dca != u32::MAX;
                    if ok {
                        edge_tri_deg[dab as usize] += 1;
                        edge_tri_deg[dbc as usize] += 1;
                        edge_tri_deg[dca as usize] += 1;
                    }
                    (
                        if dab != u32::MAX { dab } else { 0 },
                        if dab != u32::MAX { kab as i32 } else { 0 },
                        if dbc != u32::MAX { dbc } else { 0 },
                        if dbc != u32::MAX { kbc as i32 } else { 0 },
                        if dca != u32::MAX { dca } else { 0 },
                        if dca != u32::MAX { kca as i32 } else { 0 },
                    )
                } else {
                    (0, 0, 0, 0, 0, 0)
                };

                if has_e4 {
                    let ia = tcur[a] as usize;
                    tcur[a] += 1;
                    self.tris[ia] = GpuTriEntry {
                        b: b as u32,
                        c: c as u32,
                        h_ab: hab,
                        h_ac: hca,
                        s_ab: sab,
                        s_ac: -sca,
                    };
                    let ib = tcur[b] as usize;
                    tcur[b] += 1;
                    self.tris[ib] = GpuTriEntry {
                        b: a as u32,
                        c: c as u32,
                        h_ab: hab,
                        h_ac: hbc,
                        s_ab: -sab,
                        s_ac: sbc,
                    };
                    let ic = tcur[c] as usize;
                    tcur[c] += 1;
                    self.tris[ic] = GpuTriEntry {
                        b: a as u32,
                        c: b as u32,
                        h_ab: hca,
                        h_ac: hbc,
                        s_ab: sca,
                        s_ac: -sbc,
                    };
                }
            }

            if hold_dyn {
                self.edge_tri_off.resize(n_pairs + 1, 0);
                for h in 0..n_pairs {
                    self.edge_tri_off[h + 1] = self.edge_tri_off[h] + edge_tri_deg[h];
                }
                let total_et = self.edge_tri_off[n_pairs] as usize;
                self.edge_tris.resize(total_et, GpuEdgeTriEntry::default());
                let mut ecur = self.edge_tri_off[..n_pairs].to_vec();
                for (ti, &(_, a, b, c)) in cache.tri_holds.iter().enumerate() {
                    let [(eab, kab), (ebc, kbc), (eca, kca)] = cache.tri_edges[ti];
                    if kab == 0 || kbc == 0 || kca == 0 {
                        continue;
                    }
                    let dab = hold_to_dense[eab];
                    let dbc = hold_to_dense[ebc];
                    let dca = hold_to_dense[eca];
                    if dab == u32::MAX || dbc == u32::MAX || dca == u32::MAX {
                        continue;
                    }
                    // For each boundary edge `(p -> q)` with orientation `k_pq` (`+1` if hold stored `(p,q)`,
                    // `-1` if stored `(q,p)`), third vertex `r`, and edges `p -> r` (`h_pr, s_pr`),
                    // `q -> r` (`h_qr, s_qr`): orient `(u, v)` to match the stored 2-ary hold!
                    let push_entry = |ecur: &mut [u32],
                                      edge_tris: &mut [GpuEdgeTriEntry],
                                      h_self: u32,
                                      k_pq: i8,
                                      third: MarkId,
                                      h_pr: u32,
                                      s_pr: i32,
                                      h_qr: u32,
                                      s_qr: i32| {
                        let idx = ecur[h_self as usize] as usize;
                        ecur[h_self as usize] += 1;
                        let (h_uc, s_uc, h_vc, s_vc) = if k_pq > 0 {
                            (h_pr, s_pr, h_qr, s_qr)
                        } else {
                            (h_qr, s_qr, h_pr, s_pr)
                        };
                        edge_tris[idx] = GpuEdgeTriEntry {
                            h_uc,
                            h_vc,
                            c: third as u32,
                            s_uc,
                            s_vc,
                            _pad: 0,
                        };
                    };
                    // Edge `a -> b`, third `c`: `a -> c` = `(dca, -kca)`, `b -> c` = `(dbc, +kbc)`.
                    push_entry(&mut ecur, &mut self.edge_tris, dab, kab, c, dca, -(kca as i32), dbc, kbc as i32);
                    // Edge `b -> c`, third `a`: `b -> a` = `(dab, -kab)`, `c -> a` = `(dca, +kca)`.
                    push_entry(&mut ecur, &mut self.edge_tris, dbc, kbc, a, dab, -(kab as i32), dca, kca as i32);
                    // Edge `c -> a`, third `b`: `c -> b` = `(dbc, -kbc)`, `a -> b` = `(dab, +kab)`.
                    push_entry(&mut ecur, &mut self.edge_tris, dca, kca, b, dbc, -(kbc as i32), dab, kab as i32);
                }
            }
        } else if hold_dyn {
            self.edge_tri_off.resize(n_pairs + 1, 0);
        }

        // Build 4-ary vertex-to-tet gather CSR (`quad_off`, `quads`) with even-oriented triplets
        // and oriented 6-edge indices, plus edge-to-tet gather CSR (`edge_quad_off`, `edge_quads`).
        self.quad_off.clear();
        self.quad_off.resize(n + 1, 0);
        self.quads.clear();
        self.edge_quad_off.clear();
        self.edge_quads.clear();
        if has_em && !cache.quad_holds.is_empty() {
            let mut qdeg = vec![0u32; n];
            let mut eqdeg = vec![0u32; n_pairs];
            for (qi, &(_, [a, b, c, d])) in cache.quad_holds.iter().enumerate() {
                qdeg[a] += 1;
                qdeg[b] += 1;
                qdeg[c] += 1;
                qdeg[d] += 1;
                if let Some(qedges) = cache.quad_edges.get(qi) {
                    for &(eid, sgn) in qedges {
                        if sgn != 0 {
                            let dense = hold_to_dense[eid];
                            if dense != u32::MAX {
                                eqdeg[dense as usize] += 1;
                            }
                        }
                    }
                }
            }
            for u in 0..n {
                self.quad_off[u + 1] = self.quad_off[u] + qdeg[u];
            }
            let total_q = self.quad_off[n] as usize;
            self.quads.resize(total_q, GpuQuadEntry::default());
            let mut qcur = self.quad_off[..n].to_vec();

            self.edge_quad_off.resize(n_pairs + 1, 0);
            for h in 0..n_pairs {
                self.edge_quad_off[h + 1] = self.edge_quad_off[h] + eqdeg[h];
            }
            let total_eq = self.edge_quad_off[n_pairs] as usize;
            self.edge_quads.resize(total_eq, GpuEdgeQuadEntry::default());
            let mut eqcur = self.edge_quad_off[..n_pairs].to_vec();

            const BASE_PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
            // Remaining vertex pairs `(c, d)` such that `(v_i, v_j, c, d)` is an EVEN permutation of `(0,1,2,3)`.
            const EDGE_EVEN_REM: [(usize, usize); 6] = [(2, 3), (3, 1), (1, 2), (0, 3), (2, 0), (0, 1)];

            for (qi, &(_, verts)) in cache.quad_holds.iter().enumerate() {
                let qedges = cache
                    .quad_edges
                    .get(qi)
                    .copied()
                    .unwrap_or([(0, 0); 6]);
                let lookup_edge = |p_idx: usize, q_idx: usize| -> (u32, i32) {
                    let (lo, hi, flip) = if p_idx < q_idx {
                        (p_idx, q_idx, 1i32)
                    } else {
                        (q_idx, p_idx, -1i32)
                    };
                    let slot = match (lo, hi) {
                        (0, 1) => 0,
                        (0, 2) => 1,
                        (0, 3) => 2,
                        (1, 2) => 3,
                        (1, 3) => 4,
                        _ => 5,
                    };
                    let (eid, sgn) = qedges[slot];
                    if sgn == 0 {
                        return (0, 0);
                    }
                    let dense = hold_to_dense[eid];
                    if dense == u32::MAX {
                        (0, 0)
                    } else {
                        (dense, flip * (sgn as i32))
                    }
                };
                // 4 even permutations placing each vertex in slot 0:
                let even_perms: [[usize; 4]; 4] = [
                    [0, 1, 2, 3],
                    [1, 2, 0, 3],
                    [2, 0, 1, 3],
                    [3, 1, 0, 2],
                ];
                for perm in even_perms {
                    let u = verts[perm[0]];
                    let mut h_arr = [0u32; 6];
                    let mut s_arr = [0i32; 6];
                    for (ei, &(i, j)) in BASE_PAIRS.iter().enumerate() {
                        let (dh, ds) = lookup_edge(perm[i], perm[j]);
                        h_arr[ei] = dh;
                        s_arr[ei] = ds;
                    }
                    let slot = qcur[u] as usize;
                    qcur[u] += 1;
                    self.quads[slot] = GpuQuadEntry {
                        b: verts[perm[1]] as u32,
                        c: verts[perm[2]] as u32,
                        d: verts[perm[3]] as u32,
                        _pad: 0,
                        h: h_arr,
                        s: s_arr,
                    };
                }
                // Edge-to-tet gather entries for `J_Q` in `phi_step_holds`:
                for (ei, &(eid, sgn)) in qedges.iter().enumerate() {
                    if sgn == 0 {
                        continue;
                    }
                    let dense = hold_to_dense[eid];
                    if dense == u32::MAX {
                        continue;
                    }
                    let (rc, rd) = EDGE_EVEN_REM[ei];
                    let (vc, vd) = if sgn > 0 {
                        (verts[rc], verts[rd])
                    } else {
                        (verts[rd], verts[rc])
                    };
                    let idx = eqcur[dense as usize] as usize;
                    eqcur[dense as usize] += 1;
                    self.edge_quads[idx] = GpuEdgeQuadEntry {
                        c: vc as u32,
                        d: vd as u32,
                    };
                }
            }
        } else if has_em {
            self.edge_quad_off.resize(n_pairs + 1, 0);
        }
    }

    /// Execute `n_ticks` synchronous steps of `regime` on `fabric`.
    ///
    /// Static CSR topology stays resident on the GPU across calls; field states (`q`, `prev.q`,
    /// `flags`, and optional `U(1)` holds) are uploaded from `fabric` before stepping so CPU edits
    /// made between calls are always honored.
    ///
    /// Uses the active native GPU backend (Metal or CUDA) when available and when `regime` has
    /// fixed topology (no `Split`, `Merge`, `Flip`, `Bud`, `Fold`, or `k >= 4` holds); otherwise
    /// transparently executes exact CPU `fabric.step_regime(regime, algebra)`.
    /// Returns `true` if executed on GPU, `false` if executed on CPU.
    pub fn step_n(
        &mut self,
        fabric: &mut Fabric<PhiState>,
        regime: MarkId,
        algebra: &PhiAlgebra,
        n_ticks: usize,
    ) -> bool {
        self.step_inner(fabric, regime, algebra, n_ticks, false, None)
    }

    /// Execute `n_ticks` synchronous steps while keeping both topology and field state resident in
    /// GPU memory across consecutive calls (zero host-to-device upload after the first call).
    ///
    /// Ideal for frame-by-frame simulation loops (`phi_render`) where the CPU only reads `fabric`
    /// between calls and never mutates trace states or flags directly. If CPU-side edits are made,
    /// call [`GpuBatch::invalidate_state`] first (or use [`GpuBatch::step_n`]).
    /// Returns `true` if executed on GPU, `false` if executed on CPU.
    pub fn step_n_resident(
        &mut self,
        fabric: &mut Fabric<PhiState>,
        regime: MarkId,
        algebra: &PhiAlgebra,
        n_ticks: usize,
    ) -> bool {
        self.step_inner(fabric, regime, algebra, n_ticks, true, None)
    }

    /// Execute `n_ticks` resident GPU steps and synchronize ONLY the specified `watch_traces`
    /// (plus their incident 2-ary holds) back to `fabric` (`O(|watch|)` readback instead of `O(N)`).
    ///
    /// Designed for detector / sensor loops (`exp_10`, `exp_11`, future resonator telemetry)
    /// where `relog-dc` `HoldKind::Latent` or read-only probes inspect only a small subset of traces
    /// on each tick while the full `N`-trace field stays resident in GPU VRAM.
    /// Falls back transparently to full sync whenever `AXIS_ELECTRON`/`AXIS_ISOSPIN` or 4-ary EM
    /// charges are active, or to CPU `Fabric::step_regime` when no GPU is available.
    pub fn step_n_resident_watch(
        &mut self,
        fabric: &mut Fabric<PhiState>,
        regime: MarkId,
        algebra: &PhiAlgebra,
        n_ticks: usize,
        watch_traces: &[MarkId],
    ) -> bool {
        self.step_inner(fabric, regime, algebra, n_ticks, true, Some(watch_traces))
    }

    fn step_inner(
        &mut self,
        fabric: &mut Fabric<PhiState>,
        regime: MarkId,
        algebra: &PhiAlgebra,
        n_ticks: usize,
        resident: bool,
        watch_traces: Option<&[MarkId]>,
    ) -> bool {
        if n_ticks == 0 {
            return false;
        }
        let Some(spec) = fabric.regime_spec(regime).cloned() else {
            return false;
        };

        let has_fold_watchers = regime < fabric.incident.len()
            && fabric.incident[regime].iter().any(|&eid| {
                let e = &fabric.holds[eid];
                e.active && e.kind == HoldKind::Fold && e.members.get(1) == Some(&regime)
            });
        let has_latent_holds = fabric.active_latent_hold_count(regime) > 0;

        let hold_dyn = algebra.enable_hold_dynamics(&spec.active_axes);
        let has_em = spec.active_axes.contains(&AXIS_EM);
        let max_k = algebra
            .max_active_arity(&spec.active_axes)
            .max(if hold_dyn { 3 } else { 2 });

        let gpu_eligible = gpu_available()
            && !spec.allow_split
            && !spec.allow_merge
            && !spec.record_remainders
            && !has_fold_watchers
            && !has_latent_holds
            && (max_k <= 3 || (max_k == 4 && has_em));

        if !gpu_eligible {
            self.state_resident = false;
            for _ in 0..n_ticks {
                fabric.step_regime(regime, algebra);
            }
            return false;
        }

        let has_e4 = spec.active_axes.contains(&AXIS_E4);
        let has_electron = spec.active_axes.contains(&AXIS_ELECTRON);
        let has_isospin = spec.active_axes.contains(&AXIS_ISOSPIN);
        let already_synced = self.regime == regime
            && self.topo_version == fabric.topo_version()
            && self.max_k == max_k
            && self.hold_dyn == hold_dyn
            && self.has_e4 == has_e4
            && self.has_electron == has_electron
            && self.has_em == has_em
            && self.has_isospin == has_isospin
            && !self.scope.is_empty();
        if !already_synced {
            let (cache_has_folded, scope_empty) = {
                let c = fabric.prepare_regime_flat(regime, max_k, hold_dyn);
                (c.has_folded, c.scope.is_empty())
            };
            if cache_has_folded || scope_empty {
                self.state_resident = false;
                for _ in 0..n_ticks {
                    fabric.step_regime(regime, algebra);
                }
                return false;
            }
            self.sync_topology(
                fabric,
                regime,
                max_k,
                TopoFlags {
                    hold_dyn,
                    has_e4,
                    has_electron,
                    has_em,
                    has_isospin,
                },
            );
        }
        let n = self.n_traces;
        let np = self.pair_hold_ids.len();
        let trace_dyn = algebra.enable_trace_dynamics(&spec.active_axes);
        if !trace_dyn && (!hold_dyn || np == 0) {
            self.state_resident = false;
            self.last_trace_dyn = false;
            for &u in &self.scope {
                fabric.marks[u].prev = fabric.marks[u].state;
            }
            fabric.ticks += n_ticks as u64;
            return true;
        }

        #[cfg(phi_gpu_native)]
        if !self.ensure_session() {
            self.state_resident = false;
            for _ in 0..n_ticks {
                fabric.step_regime(regime, algebra);
            }
            return false;
        }

        let need_upload = !resident || !self.state_resident || self.last_trace_dyn != trace_dyn;
        if trace_dyn {
            self.q_cur.resize(n * 4, 0);
            self.q_prev.resize(n * 4, 0);
        }
        if has_electron {
            self.qe_cur.resize(n * 4, 0);
            self.qe_prev.resize(n * 4, 0);
        }
        if has_em {
            self.phi_cur.resize(n, 0);
            self.phi_prev.resize(n, 0);
        }
        if has_isospin {
            self.iso_cur.resize(n, 0);
            self.iso_prev.resize(n, 0);
        }
        if hold_dyn {
            self.h_cur.resize(np, 0);
            self.h_prev.resize(np, 0);
        }

        if need_upload {
            self.has_nonzero_phi = false;
            self.flags.fill(0);
            for &u in &self.scope {
                let st = &fabric.marks[u].state;
                let mut f = FLAG_IN_SCOPE;
                if st.pinned {
                    f |= FLAG_PINNED;
                }
                self.flags[u] = f;
            }
            if trace_dyn {
                for (u, mk) in fabric.marks.iter().enumerate().take(n) {
                    let qc = mk.state.q;
                    let qp = mk.prev.q;
                    let off = u * 4;
                    self.q_cur[off..off + 4].copy_from_slice(&qc);
                    self.q_prev[off..off + 4].copy_from_slice(&qp);
                    if has_electron {
                        let qec = mk.state.qe;
                        let qep = mk.prev.qe;
                        self.qe_cur[off..off + 4].copy_from_slice(&qec);
                        self.qe_prev[off..off + 4].copy_from_slice(&qep);
                    }
                    if has_em {
                        self.phi_cur[u] = mk.state.phi;
                        self.phi_prev[u] = mk.prev.phi;
                        if mk.state.phi != 0 || mk.prev.phi != 0 {
                            self.has_nonzero_phi = true;
                        }
                    }
                    if has_isospin {
                        self.iso_cur[u] = mk.state.iso;
                        self.iso_prev[u] = mk.prev.iso;
                    }
                }
            }
            if hold_dyn {
                for (i, &hid) in self.pair_hold_ids.iter().enumerate() {
                    self.h_cur[i] = fabric.holds[hid].val;
                    self.h_prev[i] = fabric.holds[hid].prev_val;
                }
            }
        }

        let mut axis_mask = 0u32;
        for &ax in &spec.active_axes {
            match ax {
                AXIS_E2 => axis_mask |= AX_E2,
                AXIS_E4 => axis_mask |= AX_E4,
                AXIS_DAMP => axis_mask |= AX_DAMP,
                AXIS_V4 => axis_mask |= AX_V4,
                AXIS_S1_PLANAR => axis_mask |= AX_S1_PLANAR,
                AXIS_EM => axis_mask |= AX_EM,
                AXIS_ELECTRON => axis_mask |= AX_ELECTRON,
                AXIS_ISOSPIN => axis_mask |= AX_ISOSPIN,
                AXIS_WEAK => axis_mask |= AX_WEAK,
                _ => {}
            }
        }

        let use_subset = watch_traces.is_some()
            && !has_electron
            && !has_isospin
            && !self.has_nonzero_phi
            && algebra.coul_g_q == 0
            && algebra.coul_f_q == 0;
        let full_download = !use_subset;

        #[cfg(phi_gpu_native)]
        let rc = {
            let params = PhiGpuParams {
                n_traces: n as u32,
                n_pairs: np as u32,
                stiffness_q: algebra.stiffness_q,
                skyrme_q: algebra.skyrme_q,
                keep_bulk_q: algebra.keep_bulk_q,
                _pad: 0,
                pion_m_q: algebra.pion_m_q,
                v4_q: algebra.v4_q,
                em_c2_q: algebra.em_c2_q,
                em_damp_q: algebra.em_damp_q,
                em_g_q: algebra.em_g_q,
                axis_mask,
                e_stiffness_q: algebra.e_stiffness_q,
                e_skyrme_q: algebra.e_skyrme_q,
                e_keep_bulk_q: algebra.e_keep_bulk_q,
                e_pion_m_q: algebra.e_pion_m_q,
                e_v4_q: algebra.e_v4_q,
                em_ge_q: algebra.em_ge_q,
                coul_damp_q: algebra.coul_damp_q,
                coul_m2_q: algebra.coul_m2_q,
                coul_g_q: algebra.coul_g_q,
                coul_f_q: algebra.coul_f_q,
                iso_k_q: algebra.iso_k_q,
                iso_keep_q: algebra.iso_keep_q,
                iso_well_q: algebra.iso_well_q,
                iso_bias_q: algebra.iso_bias_q,
                weak_g_q: algebra.weak_g_q,
                _pad2: 0,
            };
            unsafe {
                let qe_cur_ptr = if has_electron {
                    self.qe_cur.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                };
                let qe_prev_ptr = if has_electron {
                    self.qe_prev.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                };
                let phi_cur_ptr = if has_em {
                    self.phi_cur.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                };
                let phi_prev_ptr = if has_em {
                    self.phi_prev.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                };
                let iso_cur_ptr = if has_isospin {
                    self.iso_cur.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                };
                let iso_prev_ptr = if has_isospin {
                    self.iso_prev.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                };
                let h_cur_ptr = if hold_dyn && np > 0 {
                    self.h_cur.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                };
                let h_prev_ptr = if hold_dyn && np > 0 {
                    self.h_prev.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                };
                let q_cur_ptr = if trace_dyn {
                    self.q_cur.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                };
                let q_prev_ptr = if trace_dyn {
                    self.q_prev.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                };
                phi_gpu_session_step(
                    self.session,
                    &params,
                    n_ticks as u32,
                    i32::from(need_upload),
                    i32::from(full_download),
                    q_cur_ptr,
                    q_prev_ptr,
                    qe_cur_ptr,
                    qe_prev_ptr,
                    phi_cur_ptr,
                    phi_prev_ptr,
                    iso_cur_ptr,
                    iso_prev_ptr,
                    self.flags.as_ptr(),
                    h_cur_ptr,
                    h_prev_ptr,
                )
            }
        };
        #[cfg(not(phi_gpu_native))]
        let rc: i32 = {
            let _ = (n, np, axis_mask, full_download);
            -1
        };

        if rc != 0 {
            self.state_resident = false;
            for _ in 0..n_ticks {
                fabric.step_regime(regime, algebra);
            }
            return false;
        }
        self.state_resident = true;
        self.last_trace_dyn = trace_dyn;
        if has_em && algebra.coul_g_q != 0 {
            self.has_nonzero_phi = true;
        }

        let record_accel = n_ticks == 1;
        if let Some(watch) = watch_traces
            && use_subset
        {
            if self.watch_cache_regime != self.regime
                || self.watch_cache_topo != self.topo_version
                || self.watch_cache_hold_dyn != hold_dyn
                || self.watch_cache_raw.as_slice() != watch
            {
                self.watch_cache_raw.clear();
                self.watch_cache_raw.extend_from_slice(watch);
                self.watch_cache_regime = self.regime;
                self.watch_cache_topo = self.topo_version;
                self.watch_cache_hold_dyn = hold_dyn;
                self.watch_trace_ids.clear();
                self.watch_pair_dense.clear();
                self.watch_pair_hids.clear();
                for &u in watch {
                    if u < n && (self.flags[u] & FLAG_IN_SCOPE) != 0 {
                        self.watch_trace_ids.push(u as u32);
                    }
                }
                self.watch_trace_ids.sort_unstable();
                self.watch_trace_ids.dedup();
                if hold_dyn {
                    for &u_u32 in &self.watch_trace_ids {
                        let u = u_u32 as usize;
                        let beg = self.pair_off[u] as usize;
                        let end = self.pair_off[u + 1] as usize;
                        for pe in &self.pairs[beg..end] {
                            self.watch_pair_dense.push(pe.hold_idx);
                        }
                    }
                    if !self.watch_pair_dense.is_empty() {
                        self.watch_pair_dense.sort_unstable();
                        self.watch_pair_dense.dedup();
                        for &dense in &self.watch_pair_dense {
                            self.watch_pair_hids.push(self.pair_hold_ids[dense as usize]);
                        }
                    }
                }
            }
            let nwt = self.watch_trace_ids.len();
            let nwp = self.watch_pair_dense.len();
            let read_q = (axis_mask & AX_E2) != 0;
            if read_q {
                self.watch_q_cur.resize(nwt * 4, 0);
                self.watch_q_prev.resize(nwt * 4, 0);
            }
            if hold_dyn {
                self.watch_h_cur.resize(nwp, 0);
                self.watch_h_prev.resize(nwp, 0);
            }
            #[cfg(phi_gpu_native)]
            {
                let sub_rc = unsafe {
                    phi_gpu_session_read_subset(
                        self.session,
                        i32::from(read_q),
                        self.watch_trace_ids.as_ptr(),
                        nwt as u32,
                        if read_q {
                            self.watch_q_cur.as_mut_ptr()
                        } else {
                            std::ptr::null_mut()
                        },
                        if read_q {
                            self.watch_q_prev.as_mut_ptr()
                        } else {
                            std::ptr::null_mut()
                        },
                        i32::from(hold_dyn),
                        self.watch_pair_dense.as_ptr(),
                        nwp as u32,
                        if hold_dyn {
                            self.watch_h_cur.as_mut_ptr()
                        } else {
                            std::ptr::null_mut()
                        },
                        if hold_dyn {
                            self.watch_h_prev.as_mut_ptr()
                        } else {
                            std::ptr::null_mut()
                        },
                    )
                };
                if sub_rc != 0 {
                    eprintln!("[relog-phi gpu] phi_gpu_session_read_subset failed (rc={sub_rc})");
                    self.state_resident = false;
                    return false;
                }
            }
            if read_q {
                for (i, &u_u32) in self.watch_trace_ids.iter().enumerate() {
                    let u = u_u32 as usize;
                    let off = i * 4;
                    let qc = [
                        self.watch_q_cur[off],
                        self.watch_q_cur[off + 1],
                        self.watch_q_cur[off + 2],
                        self.watch_q_cur[off + 3],
                    ];
                    let qp = [
                        self.watch_q_prev[off],
                        self.watch_q_prev[off + 1],
                        self.watch_q_prev[off + 2],
                        self.watch_q_prev[off + 3],
                    ];
                    fabric.marks[u].prev = fabric.marks[u].state;
                    fabric.marks[u].prev.q = qp;
                    fabric.marks[u].state.q = qc;
                }
            } else {
                for &u_u32 in &self.watch_trace_ids {
                    let u = u_u32 as usize;
                    fabric.marks[u].prev = fabric.marks[u].state;
                }
            }
            if hold_dyn {
                for (i, &hid) in self.watch_pair_hids.iter().enumerate() {
                    fabric.apply_external_hold_step(
                        hid,
                        self.watch_h_cur[i],
                        self.watch_h_prev[i],
                        record_accel,
                    );
                }
            }
            fabric.ticks += n_ticks as u64;
            return true;
        }

        if trace_dyn {
            for &u in &self.scope {
                let off = u * 4;
                let qc = [
                    self.q_cur[off],
                    self.q_cur[off + 1],
                    self.q_cur[off + 2],
                    self.q_cur[off + 3],
                ];
                let qp = [
                    self.q_prev[off],
                    self.q_prev[off + 1],
                    self.q_prev[off + 2],
                    self.q_prev[off + 3],
                ];
                fabric.marks[u].prev = fabric.marks[u].state;
                fabric.marks[u].prev.q = qp;
                fabric.marks[u].state.q = qc;
                if has_electron {
                    let qec = [
                        self.qe_cur[off],
                        self.qe_cur[off + 1],
                        self.qe_cur[off + 2],
                        self.qe_cur[off + 3],
                    ];
                    let qep = [
                        self.qe_prev[off],
                        self.qe_prev[off + 1],
                        self.qe_prev[off + 2],
                        self.qe_prev[off + 3],
                    ];
                    fabric.marks[u].prev.qe = qep;
                    fabric.marks[u].state.qe = qec;
                }
                if has_em {
                    fabric.marks[u].prev.phi = self.phi_prev[u];
                    fabric.marks[u].state.phi = self.phi_cur[u];
                }
                if has_isospin {
                    fabric.marks[u].prev.iso = self.iso_prev[u];
                    fabric.marks[u].state.iso = self.iso_cur[u];
                }
            }
        } else {
            for &u in &self.scope {
                fabric.marks[u].prev = fabric.marks[u].state;
            }
        }
        if hold_dyn {
            for (i, &hid) in self.pair_hold_ids.iter().enumerate() {
                fabric.apply_external_hold_step(
                    hid,
                    self.h_cur[i],
                    self.h_prev[i],
                    record_accel,
                );
            }
        }
        fabric.ticks += n_ticks as u64;
        true
    }
}

/// Convenience helper: execute `n_ticks` of `regime` on the active native GPU (Metal / CUDA),
/// or transparently fall back to CPU `Fabric::step_regime`.
pub fn step_regime_accelerated(
    fabric: &mut Fabric<PhiState>,
    regime: MarkId,
    algebra: &PhiAlgebra,
    n_ticks: usize,
) -> bool {
    let mut batch = GpuBatch::new();
    batch.step_n(fabric, regime, algebra, n_ticks)
}
