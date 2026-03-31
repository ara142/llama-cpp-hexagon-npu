// Gated Delta Net (DeltaNet linear attention) for Hexagon HTP — HVX optimized
// Reference: ggml/src/ggml-cpu/ops.cpp ggml_compute_forward_gated_delta_net_one_chunk

#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-function"

#include <HAP_farf.h>
#include <math.h>
#include <string.h>

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-msg.h"
#include "htp-ops.h"
#include "worker-pool.h"

#include "hvx-utils.h"

// ============================================================================
// HVX-optimized primitives for DeltaNet
// ============================================================================

// HVX dot product: sum(x[i] * y[i]) for n floats, returns scalar
// Handles unaligned pointers via HVX_UVector
static inline float hvx_dot_f32_uu(const float * restrict x, const float * restrict y, int n) {
    const HVX_UVector * restrict vx = (const HVX_UVector *) x;
    const HVX_UVector * restrict vy = (const HVX_UVector *) y;

    const int nvec = n / VLEN_FP32;
    const int nloe = n % VLEN_FP32;

    HVX_Vector acc = Q6_V_vzero();

    for (int i = 0; i < nvec; i++) {
        HVX_Vector prod = Q6_Vqf32_vmpy_VsfVsf(vx[i], vy[i]);
        acc = Q6_Vqf32_vadd_Vqf32Vsf(prod, Q6_Vsf_equals_Vqf32(acc));
    }

    if (nloe) {
        HVX_VectorPred mask = Q6_Q_vsetq_R(nloe * sizeof(float));
        HVX_Vector mx = Q6_V_vand_QV(mask, vx[nvec]);
        HVX_Vector my = Q6_V_vand_QV(mask, vy[nvec]);
        HVX_Vector prod = Q6_Vqf32_vmpy_VsfVsf(mx, my);
        acc = Q6_Vqf32_vadd_Vqf32Vsf(prod, Q6_Vsf_equals_Vqf32(acc));
    }

    // Reduce the vector to a scalar
    HVX_Vector sum_sf = Q6_Vsf_equals_Vqf32(acc);
    sum_sf = hvx_vec_reduce_sum_f32(sum_sf);
    float result;
    hvx_vec_store_u(&result, sizeof(float), sum_sf);
    return result;
}

// HVX multiply-add: y[i] += x[i] * s for n floats
static inline void hvx_mad_f32_uu(float * restrict y, const float * restrict x, float s, int n) {
    HVX_UVector * restrict vy = (HVX_UVector *) y;
    const HVX_UVector * restrict vx = (const HVX_UVector *) x;
    HVX_Vector vs = hvx_vec_splat_f32(s);

    const int nvec = n / VLEN_FP32;
    const int nloe = n % VLEN_FP32;

    for (int i = 0; i < nvec; i++) {
        HVX_Vector prod = Q6_Vqf32_vmpy_VsfVsf(vx[i], vs);
        HVX_Vector sum  = Q6_Vqf32_vadd_Vqf32Vsf(prod, vy[i]);
        vy[i] = Q6_Vsf_equals_Vqf32(sum);
    }

    if (nloe) {
        HVX_VectorPred mask = Q6_Q_vsetq_R(nloe * sizeof(float));
        HVX_Vector mx = Q6_V_vand_QV(mask, vx[nvec]);
        HVX_Vector prod = Q6_Vqf32_vmpy_VsfVsf(mx, vs);
        HVX_Vector sum  = Q6_Vqf32_vadd_Vqf32Vsf(prod, vy[nvec]);
        HVX_Vector result = Q6_Vsf_equals_Vqf32(sum);
        // Merge: keep existing values for masked-out lanes
        vy[nvec] = Q6_V_vmux_QVV(mask, result, vy[nvec]);
    }
}

// HVX element-wise multiply in-place: y[i] *= x[i] for n floats
static inline void hvx_mul_inplace_f32_uu(float * restrict y, const float * restrict x, int n) {
    HVX_UVector * restrict vy = (HVX_UVector *) y;
    const HVX_UVector * restrict vx = (const HVX_UVector *) x;

    const int nvec = n / VLEN_FP32;
    const int nloe = n % VLEN_FP32;

    for (int i = 0; i < nvec; i++) {
        HVX_Vector prod = Q6_Vqf32_vmpy_VsfVsf(vy[i], vx[i]);
        vy[i] = Q6_Vsf_equals_Vqf32(prod);
    }

    if (nloe) {
        HVX_VectorPred mask = Q6_Q_vsetq_R(nloe * sizeof(float));
        HVX_Vector prod = Q6_Vqf32_vmpy_VsfVsf(vy[nvec], vx[nvec]);
        HVX_Vector result = Q6_Vsf_equals_Vqf32(prod);
        vy[nvec] = Q6_V_vmux_QVV(mask, result, vy[nvec]);
    }
}

// HVX scale in-place: y[i] *= s for n floats
static inline void hvx_scale_inplace_f32_u(float * restrict y, float s, int n) {
    HVX_UVector * restrict vy = (HVX_UVector *) y;
    HVX_Vector vs = hvx_vec_splat_f32(s);

    const int nvec = n / VLEN_FP32;
    const int nloe = n % VLEN_FP32;

    for (int i = 0; i < nvec; i++) {
        HVX_Vector prod = Q6_Vqf32_vmpy_VsfVsf(vy[i], vs);
        vy[i] = Q6_Vsf_equals_Vqf32(prod);
    }

    if (nloe) {
        HVX_VectorPred mask = Q6_Q_vsetq_R(nloe * sizeof(float));
        HVX_Vector prod = Q6_Vqf32_vmpy_VsfVsf(vy[nvec], vs);
        HVX_Vector result = Q6_Vsf_equals_Vqf32(prod);
        vy[nvec] = Q6_V_vmux_QVV(mask, result, vy[nvec]);
    }
}

// HVX vectorized exp: compute exp(x[i]) for n floats, store to dst
static inline void hvx_exp_f32_uu(float * restrict dst, const float * restrict src, int n) {
    HVX_UVector * restrict vdst = (HVX_UVector *) dst;
    const HVX_UVector * restrict vsrc = (const HVX_UVector *) src;

    const int nvec = n / VLEN_FP32;
    const int nloe = n % VLEN_FP32;

    for (int i = 0; i < nvec; i++) {
        vdst[i] = hvx_vec_exp_f32(vsrc[i]);
    }

    if (nloe) {
        HVX_Vector result = hvx_vec_exp_f32(vsrc[nvec]);
        HVX_VectorPred mask = Q6_Q_vsetq_R(nloe * sizeof(float));
        vdst[nvec] = Q6_V_vmux_QVV(mask, result, vdst[nvec]);
    }
}

// ============================================================================
// Thread worker
// ============================================================================

struct gdn_thread_data {
    struct htp_ops_context * octx;

    const float * q_base;
    const float * k_base;
    const float * v_base;
    const float * g_base;
    const float * beta_base;
    const float * state_in_base;
    float *       dst_base;

    int64_t S_v;
    int64_t H;
    int64_t n_tokens;
    int64_t n_seqs;

    int64_t sq1, sq2, sq3;
    int64_t sv1, sv2, sv3;
    int64_t sb1, sb2, sb3;
    int64_t sg0;

    int64_t neq1, nek1;
    int64_t neq3, nek3, nev3;

    float scale;
};

static void gated_delta_net_thread(unsigned int nth, unsigned int ith, void * data) {
    struct gdn_thread_data * td = (struct gdn_thread_data *) data;

    const int64_t S_v      = td->S_v;
    const int64_t H        = td->H;
    const int64_t n_tokens = td->n_tokens;
    const int64_t n_seqs   = td->n_seqs;
    const float   scale    = td->scale;

    const int64_t total_work = H * n_seqs;

    const int64_t ir0 = (total_work * ith) / nth;
    const int64_t ir1 = (total_work * (ith + 1)) / nth;

    const int64_t rq3 = (td->neq3 > 0) ? td->nev3 / td->neq3 : 1;
    const int64_t rk3 = (td->nek3 > 0) ? td->nev3 / td->nek3 : 1;

    const bool kda = (td->sg0 == S_v);

    const int64_t attn_score_elems = S_v * H * n_tokens * n_seqs;

    // Scratch for delta and exp(g) vectors — aligned for HVX
    float delta[256] __attribute__((aligned(128)));
    float expg[256]  __attribute__((aligned(128)));

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t iv1 = ir % H;
        const int64_t iv3 = ir / H;

        const int64_t iq1 = iv1 % td->neq1;
        const int64_t ik1 = iv1 % td->nek1;
        const int64_t iq3 = (rq3 > 0) ? iv3 / rq3 : 0;
        const int64_t ik3 = (rk3 > 0) ? iv3 / rk3 : 0;

        float * s_out = td->dst_base + attn_score_elems + (iv3 * H + iv1) * S_v * S_v;
        const float * s_in = td->state_in_base + (iv3 * H + iv1) * S_v * S_v;
        memcpy(s_out, s_in, S_v * S_v * sizeof(float));

        float * attn_data = td->dst_base + (iv3 * n_tokens * H + iv1) * S_v;

        for (int64_t t = 0; t < n_tokens; t++) {
            const float * q_d = td->q_base + iq3 * td->sq3 + t * td->sq2 + iq1 * td->sq1;
            const float * k_d = td->k_base + ik3 * td->sq3 + t * td->sq2 + ik1 * td->sq1;
            const float * v_d = td->v_base + iv3 * td->sv3 + t * td->sv2 + iv1 * td->sv1;

            const float   beta_val = *(td->beta_base + iv3 * td->sb3 + t * td->sb2 + iv1 * td->sb1);
            const float * g_d      =   td->g_base    + (iv3 * td->sb3 + t * td->sb2 + iv1 * td->sb1) * td->sg0;

            if (kda) {
                // Vectorized exp(g) computation
                hvx_exp_f32_uu(expg, g_d, S_v);

                // S[i][:] *= exp(g[i]) — each column of S scaled by expg
                for (int64_t j = 0; j < S_v; ++j) {
                    hvx_mul_inplace_f32_uu(&s_out[j * S_v], expg, S_v);
                }
            } else {
                hvx_scale_inplace_f32_u(s_out, expf(g_d[0]), S_v * S_v);
            }

            // delta[j] = (v[j] - dot(S[:,j], k)) * beta — HVX dot products
            for (int64_t j = 0; j < S_v; ++j) {
                float dot = hvx_dot_f32_uu(&s_out[j * S_v], k_d, S_v);
                delta[j] = (v_d[j] - dot) * beta_val;
            }

            // Outer product: S[i][j] += k[i] * delta[j] — HVX mad
            for (int64_t j = 0; j < S_v; ++j) {
                hvx_mad_f32_uu(&s_out[j * S_v], k_d, delta[j], S_v);
            }

            // attn_out[j] = dot(S[:,j], q) * scale — HVX dot products
            for (int64_t j = 0; j < S_v; ++j) {
                attn_data[j] = hvx_dot_f32_uu(&s_out[j * S_v], q_d, S_v) * scale;
            }

            attn_data += S_v * H;
        }
    }
}

// ============================================================================
// Op entry point
// ============================================================================

int op_gated_delta_net(struct htp_ops_context * octx) {
    struct htp_tensor * src_q     = &octx->src0;
    struct htp_tensor * src_k     = &octx->src1;
    struct htp_tensor * src_v     = &octx->src2;
    struct htp_tensor * src_g     = &octx->src3;
    struct htp_tensor * src_beta  = &octx->src4;
    struct htp_tensor * src_state = &octx->src5;
    struct htp_tensor * dst       = &octx->dst;

    const int64_t S_v      = src_v->ne[0];
    const int64_t H        = src_v->ne[1];
    const int64_t n_tokens = src_v->ne[2];
    const int64_t n_seqs   = src_v->ne[3];

    if (S_v > 256) {
        FARF(ERROR, "gated_delta_net: S_v=%d exceeds limit (256)", (int)S_v);
        return HTP_STATUS_INTERNAL_ERR;
    }

    struct gdn_thread_data td;
    td.octx          = octx;
    td.q_base        = (const float *)(uintptr_t) src_q->data;
    td.k_base        = (const float *)(uintptr_t) src_k->data;
    td.v_base        = (const float *)(uintptr_t) src_v->data;
    td.g_base        = (const float *)(uintptr_t) src_g->data;
    td.beta_base     = (const float *)(uintptr_t) src_beta->data;
    td.state_in_base = (const float *)(uintptr_t) src_state->data;
    td.dst_base      = (float *)(uintptr_t) dst->data;

    td.S_v      = S_v;
    td.H        = H;
    td.n_tokens = n_tokens;
    td.n_seqs   = n_seqs;

    td.sq1 = src_q->nb[1] / sizeof(float);
    td.sq2 = src_q->nb[2] / sizeof(float);
    td.sq3 = src_q->nb[3] / sizeof(float);
    td.sv1 = src_v->nb[1] / sizeof(float);
    td.sv2 = src_v->nb[2] / sizeof(float);
    td.sv3 = src_v->nb[3] / sizeof(float);
    td.sb1 = src_beta->nb[1] / sizeof(float);
    td.sb2 = src_beta->nb[2] / sizeof(float);
    td.sb3 = src_beta->nb[3] / sizeof(float);
    td.sg0 = src_g->ne[0];

    td.neq1 = src_q->ne[1];
    td.nek1 = src_k->ne[1];
    td.neq3 = src_q->ne[3];
    td.nek3 = src_k->ne[3];
    td.nev3 = src_v->ne[3];

    td.scale = 1.0f / sqrtf((float) S_v);

    worker_pool_run_func(octx->ctx->worker_pool, gated_delta_net_thread, &td, octx->n_threads);

    return HTP_STATUS_OK;
}
