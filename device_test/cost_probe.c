// cost_probe.c: measure on the phone every constant the cost models of docs/SME_PLAN.md need.
// build: build_cost_probe.sh   run: ./cost_probe [--cpu N] [--quick] [--only sec,sec] > cost.csv
// Prints CSV: section,name,param,median_ns,min_ns,unit. No device name or id is printed.
//   n = normal mode (SVE), s = streaming mode. Pins itself to the fastest core.
#define _GNU_SOURCE
#include <arm_neon.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/auxv.h>
#include <time.h>

#define STREAMING __arm_locally_streaming __attribute__((noinline)) static
#define NORMAL __attribute__((noinline)) static
typedef void (*bench_fn)(long);

static double now_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
static const char *g_only; // comma separated sections, NULL = all
static int wanted(const char *sec) {
  size_t l = strlen(sec); if (!g_only) return 1;
  for (const char *p = g_only; p; p = strchr(p, ','), p = p ? p + 1 : p) if (!strncmp(p, sec, l) && (p[l] == ',' || !p[l])) return 1;
  return 0;
}
static double g_sample_ns = 4e6; static int g_samples = 9;
static int cmp(const void *a, const void *b) { double x = *(double *)a, y = *(double *)b; return (x > y) - (x < y); }
// Doubles n until one sample is long enough, then takes the median. Result is divided by `per`.
static double bench(const char *sec, const char *name, long param, double per, const char *unit, bench_fn f) {
  if (!wanted(sec)) return 0;
  long n = 1; double t, v[9];
  for (;;) { t = now_ns(); f(n); t = now_ns() - t; if (t >= g_sample_ns || n > (1L << 40)) break; n = t < g_sample_ns / 16 ? n * 8 : n * 2; }
  for (int i = 0; i < g_samples; ++i) { t = now_ns(); f(n); v[i] = (now_ns() - t) / n / per; }
  qsort(v, g_samples, sizeof *v, cmp);
  printf("%s,%s,%ld,%.5g,%.5g,%s\n", sec, name, param, v[g_samples / 2], v[0], unit);
  return v[g_samples / 2];
}

// ---- clock: only to see throttling. Not one cycle per add: the phone core folds some of them.
NORMAL void add_chain(long n) {
  __asm__ volatile("1:\n.rept 32\nadd x10, x10, #1\n.endr\nsubs %0, %0, #1\nb.ne 1b\n" : "+r"(n) : : "x10", "cc");
}

// ---- arithmetic: 8 independent instructions per iteration
#define X8(a, b) a "z16" b a "z17" b a "z18" b a "z19" b a "z20" b a "z21" b a "z22" b a "z23" b
#define ZCLOB "z0","z1","z2","z3","z4","z5","z6","z7","z16","z17","z18","z19","z20","z21","z22","z23","z24","z25","z26","z27","z28","z29","z30","z31","p1","cc","memory"
#define ARITH_BODY(body)                                                                             \
  __asm__ volatile("ptrue p1.b\nfmov z0.s, #1.25\nfmov z1.s, #0.5\n"                                 \
                   X8("fmov ", ".s, #1.5\n") "1:\n" body "subs %0, %0, #1\nb.ne 1b\n" : "+r"(n) : : ZCLOB)
#define ARITH(id, body) NORMAL void id##_n(long n) { ARITH_BODY(body); } STREAMING void id##_s(long n) { ARITH_BODY(body); }
#define X8D(op, tail) op " z16.s, p1/m, z16.s, " tail op " z17.s, p1/m, z17.s, " tail op " z18.s, p1/m, z18.s, " tail op " z19.s, p1/m, z19.s, " tail \
                      op " z20.s, p1/m, z20.s, " tail op " z21.s, p1/m, z21.s, " tail op " z22.s, p1/m, z22.s, " tail op " z23.s, p1/m, z23.s, " tail
ARITH(a_add, X8("fadd ", ".s, z0.s, z1.s\n"))
ARITH(a_mul, X8("fmul ", ".s, z0.s, z1.s\n"))
ARITH(a_fmla, X8("fmls ", ".s, p1/m, z0.s, z1.s\n") X8("fmla ", ".s, p1/m, z0.s, z1.s\n")) // 16, value stays bounded
ARITH(a_div, X8D("fdivr", "z0.s\n"))                                                        // z = 1.25 / z, stays bounded
ARITH(a_sqrt, X8("fsqrt ", ".s, p1/m, z0.s\n"))
ARITH(a_ext, X8("fcvt ", ".s, p1/m, z0.h\n"))
ARITH(a_trunc, X8("fcvt ", ".h, p1/m, z0.s\n"))

// ---- the lane loop of the old B pack: vector unit -> general register -> branch
#define LANE_BODY __asm__ volatile("mov x10, #0\nindex z5.s, #0, #1\n1:\nwhilels p1.s, xzr, x10\nlastb w12, p1, z5.s\n" \
  "tbz w12, #31, 2f\n2:\nadd x10, x10, #1\nand x10, x10, #3\nsubs %0, %0, #1\nb.ne 1b\n" : "+r"(n) : : "x10", "x12", ZCLOB)
NORMAL void lane_n(long n) { LANE_BODY; }
STREAMING void lane_s(long n) { LANE_BODY; }

// ---- outer products
#define MOPA(id, body) STREAMING void id(long n) {                                                    \
  __asm__ volatile("smstart za\nptrue p1.b\nmov z0.b, #0\nmov z1.b, #0\nzero {za}\n1:\n" body        \
                   "subs %0, %0, #1\nb.ne 1b\nsmstop za\n" : "+r"(n) : : ZCLOB); }
#define T4(op, e) op " za0.s, p1/m, p1/m, z0." e ", z1." e "\n" op " za1.s, p1/m, p1/m, z0." e ", z1." e "\n" \
                  op " za2.s, p1/m, p1/m, z0." e ", z1." e "\n" op " za3.s, p1/m, p1/m, z0." e ", z1." e "\n"
#define T1(op, e) op " za0.s, p1/m, p1/m, z0." e ", z1." e "\n"
MOPA(m_f32_1, T1("fmopa", "s") T1("fmopa", "s") T1("fmopa", "s") T1("fmopa", "s"))
MOPA(m_f32_4, T4("fmopa", "s"))
MOPA(m_f16_4, T4("fmopa", "h"))
MOPA(m_bf16_4, T4("bfmopa", "h"))
MOPA(m_i8_4, T4("smopa", "b"))

// ---- mode switches
STREAMING void sm_empty(void) { __asm__ volatile("" ::: "memory"); }
STREAMING void sm_za_empty(void) { __asm__ volatile("smstart za\nsmstop za\n" ::: "memory"); }
NORMAL void sw_sm(long n) { while (n--) sm_empty(); }
NORMAL void sw_smza(long n) { while (n--) sm_za_empty(); }
NORMAL void fn_empty(void) { __asm__ volatile("" ::: "memory"); }
NORMAL void sw_call(long n) { while (n--) fn_empty(); }

// ---- memory by working set
static char *g_a, *g_b; static long g_sz, g_k; static long g_svl; // svl in bytes
#define V4(op, z, a) op " {z0.b}, " z ", [" a "]\n" op " {z1.b}, " z ", [" a ", #1, mul vl]\n" op " {z2.b}, " z ", [" a ", #2, mul vl]\n" op " {z3.b}, " z ", [" a ", #3, mul vl]\n"
#define MEM_BODY(body) while (n--) { char *a = g_a, *b = g_b, *e = g_a + g_sz;                         \
  __asm__ volatile("ptrue p1.b\n1:\n" body "addvl %0, %0, #4\naddvl %1, %1, #4\ncmp %0, %2\nb.lo 1b\n" \
                   : "+r"(a), "+r"(b) : "r"(e) : ZCLOB); }
#define MEM(id, body) NORMAL void id##_n(long n) { MEM_BODY(body) } STREAMING void id##_s(long n) { MEM_BODY(body) }
MEM(rd, V4("ld1b", "p1/z", "%0"))
MEM(wr, V4("st1b", "p1", "%0"))
MEM(cp, V4("ld1b", "p1/z", "%0") V4("st1b", "p1", "%1"))
NORMAL void tmp_nn(long n) { while (n--) { wr_n(1); rd_n(1); } } // a temporary, both sides normal
NORMAL void tmp_ns(long n) { while (n--) { wr_n(1); rd_s(1); } } // written normal, read streaming
NORMAL void tmp_sn(long n) { while (n--) { wr_s(1); rd_n(1); } } // written streaming, read normal
NORMAL void alloc_touch(long n) {
  while (n--) { char *p = malloc(g_sz); for (long i = 0; i < g_sz; i += 4096) ((volatile char *)p)[i] = 1; __asm__ volatile("" :: "r"(p) : "memory"); free(p); }
}

// ---- ZA rows and columns, 4 instructions per step, L1-sized buffer
#define ZA_MOVE(id, t0, t1, t2, t3, op, z) STREAMING void id(long n) { long rows = g_svl / 4;           \
  __asm__ volatile("smstart za\nptrue p1.s\nzero {za}\n1:\nmov x10, %1\nmov w12, #0\n2:\n"           \
    op " {" t0 ".s[w12, 0]}, " z ", [x10]\naddvl x10, x10, #1\n" op " {" t1 ".s[w12, 0]}, " z ", [x10]\naddvl x10, x10, #1\n" \
    op " {" t2 ".s[w12, 0]}, " z ", [x10]\naddvl x10, x10, #1\n" op " {" t3 ".s[w12, 0]}, " z ", [x10]\naddvl x10, x10, #1\n" \
    "add w12, w12, #1\ncmp w12, %w2\nb.lo 2b\nsubs %0, %0, #1\nb.ne 1b\nsmstop za\n"                 \
    : "+r"(n) : "r"(g_a), "r"(rows) : "x10", "x12", ZCLOB); }
ZA_MOVE(z_ldh1, "za0h", "za0h", "za0h", "za0h", "ld1w", "p1/z")
ZA_MOVE(z_ldh4, "za0h", "za1h", "za2h", "za3h", "ld1w", "p1/z")
ZA_MOVE(z_ldv4, "za0v", "za1v", "za2v", "za3v", "ld1w", "p1/z")
ZA_MOVE(z_sth1, "za0h", "za0h", "za0h", "za0h", "st1w", "p1")
ZA_MOVE(z_sth4, "za0h", "za1h", "za2h", "za3h", "st1w", "p1")
ZA_MOVE(z_stv1, "za0v", "za0v", "za0v", "za0v", "st1w", "p1")
ZA_MOVE(z_stv4, "za0v", "za1v", "za2v", "za3v", "st1w", "p1")

// ---- matmul inner loops on packed panels, g_k steps, loads included
#define KERNEL(id, op, e) STREAMING void id(long n) { __asm__ volatile("smstart za\nzero {za}\n" ::: "memory"); \
  while (n--) { char *a = g_a, *b = g_b; long k = g_k;                                                 \
  __asm__ volatile("ptrue p1.b\n1:\nld1b {z0.b}, p1/z, [%0]\nld1b {z1.b}, p1/z, [%0, #1, mul vl]\n"  \
    "ld1b {z2.b}, p1/z, [%1]\nld1b {z3.b}, p1/z, [%1, #1, mul vl]\n"                                 \
    op " za0.s, p1/m, p1/m, z0." e ", z2." e "\n" op " za1.s, p1/m, p1/m, z0." e ", z3." e "\n"      \
    op " za2.s, p1/m, p1/m, z1." e ", z2." e "\n" op " za3.s, p1/m, p1/m, z1." e ", z3." e "\n"      \
    "addvl %0, %0, #2\naddvl %1, %1, #2\nsubs %2, %2, #1\nb.ne 1b\n" : "+r"(a), "+r"(b), "+r"(k) : : ZCLOB); } \
  __asm__ volatile("smstop za\n" ::: "memory"); }
KERNEL(k_f32, "fmopa", "s")
KERNEL(k_f16, "fmopa", "h")
KERNEL(k_i8, "smopa", "b")
// the same f32 loop as the compiler makes it for one k strip: C into the 4 tiles, g_k steps, C out
#define CMOVE(op, z) "mov w12, #0\n1:\n" op " {za0h.s[w12, 0]}, " z ", [%0]\n" op " {za1h.s[w12, 0]}, " z ", [%0, %1, lsl #2]\n" \
    op " {za2h.s[w12, 0]}, " z ", [%2]\n" op " {za3h.s[w12, 0]}, " z ", [%2, %1, lsl #2]\n"                                     \
    "add %0, %0, %1, lsl #3\nadd %2, %2, %1, lsl #3\nadd w12, w12, #1\ncmp w12, %w1\nb.lo 1b\n"
STREAMING void k_strip(long n) { long s_ = g_svl / 4; __asm__ volatile("smstart za\n" ::: "memory");
  while (n--) { char *a = g_a, *b = g_b, *c = g_b + (1 << 20); long k = g_k; char *p = c, *q = c + s_ * s_ * 8;
    __asm__ volatile("ptrue p1.s\n" CMOVE("ld1w", "p1/z") : "+r"(p), "+r"(s_), "+r"(q) : : "x12", ZCLOB);
    __asm__ volatile("ptrue p1.b\n1:\nld1b {z0.b}, p1/z, [%0]\nld1b {z1.b}, p1/z, [%0, #1, mul vl]\nld1b {z2.b}, p1/z, [%1]\nld1b {z3.b}, p1/z, [%1, #1, mul vl]\n"
      "fmopa za0.s, p1/m, p1/m, z0.s, z2.s\nfmopa za1.s, p1/m, p1/m, z0.s, z3.s\nfmopa za2.s, p1/m, p1/m, z1.s, z2.s\nfmopa za3.s, p1/m, p1/m, z1.s, z3.s\n"
      "addvl %0, %0, #2\naddvl %1, %1, #2\nsubs %2, %2, #1\nb.ne 1b\n" : "+r"(a), "+r"(b), "+r"(k) : : ZCLOB);
    p = c; q = c + s_ * s_ * 8; __asm__ volatile("ptrue p1.s\n" CMOVE("st1w", "p1") : "+r"(p), "+r"(s_), "+r"(q) : : "x12", ZCLOB); }
  __asm__ volatile("smstop za\n" ::: "memory"); }
#define ROW(o, x, y) "ld1rw {z2.s}, p1/z, [%0, #" o "]\nfmla " x ".s, p1/m, z2.s, z0.s\nfmla " y ".s, p1/m, z2.s, z1.s\n"
NORMAL void k_sve(long n) { while (n--) { char *a = g_a, *b = g_b; long k = g_k;
  __asm__ volatile("ptrue p1.s\n1:\nld1w {z0.s}, p1/z, [%1]\nld1w {z1.s}, p1/z, [%1, #1, mul vl]\n"
    ROW("0", "z16", "z17") ROW("4", "z18", "z19") ROW("8", "z20", "z21") ROW("12", "z22", "z23")
    ROW("16", "z24", "z25") ROW("20", "z26", "z27") ROW("24", "z28", "z29") ROW("28", "z30", "z31")
    "add %0, %0, #32\naddvl %1, %1, #2\nsubs %2, %2, #1\nb.ne 1b\n" : "+r"(a), "+r"(b), "+r"(k) : : ZCLOB); } }

// ---- f32 transpose dst[j][i] = src[i][j], m x n; packing A is the same thing with ds = 32
typedef void (*tr_fn)(long m, long n, const float *src, long ss, float *dst, long ds);
NORMAL void tr_scalar(long m, long n, const float *s, long ss, float *d, long ds) {
  for (long j = 0; j < n; ++j) {
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
    for (long i = 0; i < m; ++i) d[j * ds + i] = s[i * ss + j];
  }
}
// the A pack of the SME matmul today: scalar ldr s / str s, but in streaming mode
STREAMING void tr_scalar_s(long m, long n, const float *s, long ss, float *d, long ds) {
  for (long j = 0; j < n; ++j) {
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
    for (long i = 0; i < m; ++i) d[j * ds + i] = s[i * ss + j];
  }
}
NORMAL void tr_neon(long m, long n, const float *s, long ss, float *d, long ds) {
  for (long i = 0; i < m; i += 4) for (long j = 0; j < n; j += 4) {
    const float *p = s + i * ss + j; float *q = d + j * ds + i;
    float32x4x2_t x = vtrnq_f32(vld1q_f32(p), vld1q_f32(p + ss)), y = vtrnq_f32(vld1q_f32(p + 2 * ss), vld1q_f32(p + 3 * ss));
    vst1q_f32(q, vcombine_f32(vget_low_f32(x.val[0]), vget_low_f32(y.val[0])));
    vst1q_f32(q + ds, vcombine_f32(vget_low_f32(x.val[1]), vget_low_f32(y.val[1])));
    vst1q_f32(q + 2 * ds, vcombine_f32(vget_high_f32(x.val[0]), vget_high_f32(y.val[0])));
    vst1q_f32(q + 3 * ds, vcombine_f32(vget_high_f32(x.val[1]), vget_high_f32(y.val[1])));
  }
}
#define ZLOOP(l1, l2) "mov w12, #0\n1:\n" l1 l2 "add %0, %0, %1, lsl #2\nadd w12, w12, #1\ncmp w12, %w2\nb.lo 1b\n"
#define ZA_ASM(l1, l2, p, st) __asm__ volatile("ptrue p1.s\n" ZLOOP(l1, l2) : "+r"(p) : "r"(st), "r"(s_) : "x12", "p1", "cc", "memory")
STREAMING void tr_za1(long m, long n, const float *s, long ss, float *d, long ds) {
  long s_ = g_svl / 4; __asm__ volatile("smstart za\n" ::: "memory");
  for (long i = 0; i < m; i += s_) for (long j = 0; j < n; j += s_) {
    const float *p = s + i * ss + j; float *q = d + j * ds + i;
    ZA_ASM("ld1w {za0h.s[w12, 0]}, p1/z, [%0]\n", "", p, ss);
    ZA_ASM("st1w {za0v.s[w12, 0]}, p1, [%0]\n", "", q, ds);
  }
  __asm__ volatile("smstop za\n" ::: "memory");
}
// The loops the compiler generates for the A pack: a new mask for every row, load into z0, move to ZA.
STREAMING void tr_za1_rowmask(long m, long n, const float *s, long ss, float *d, long ds) {
  long s_ = g_svl / 4; __asm__ volatile("smstart za\n" ::: "memory");
  for (long i = 0; i < m; i += s_) for (long j = 0; j < n; j += s_) {
    const float *p = s + i * ss + j; float *q = d + j * ds + i; long rows = m - i, cols = n - j < s_ ? n - j : s_;
    __asm__ volatile("ptrue p1.s\nmov x12, #0\n1:\ncmp %3, x12\ncsel x13, %4, xzr, gt\nwhilelt p0.s, xzr, x13\n"
                     "ld1w {z0.s}, p0/z, [%0]\nadd %0, %0, %1, lsl #2\nmov za0v.s[w12, 0], p1/m, z0.s\nadd x12, x12, #1\ncmp x12, %2\nb.ne 1b\n"
                     : "+r"(p) : "r"(ss), "r"(s_), "r"(rows), "r"(cols) : "x12", "x13", "p0", "p1", "z0", "cc", "memory");
    long w = rows < s_ ? rows : s_;
    __asm__ volatile("whilelt p0.s, xzr, %3\nmov x12, #0\n1:\nst1w {za0h.s[w12, 0]}, p0, [%0]\nadd %0, %0, %1, lsl #2\nadd x12, x12, #1\ncmp x12, %2\nb.ne 1b\n"
                     : "+r"(q) : "r"(ds), "r"(cols), "r"(w) : "x12", "p0", "cc", "memory");
  }
  __asm__ volatile("smstop za\n" ::: "memory");
}
STREAMING void tr_za4(long m, long n, const float *s, long ss, float *d, long ds) {
  long s_ = g_svl / 4; __asm__ volatile("smstart za\n" ::: "memory");
  for (long i = 0; i < m; i += 2 * s_) for (long j = 0; j < n; j += 2 * s_) {
    const float *p = s + i * ss + j; float *q = d + j * ds + i; // p and q move on by s_ rows in each loop
    ZA_ASM("ld1w {za0h.s[w12, 0]}, p1/z, [%0]\n", "ld1w {za1h.s[w12, 0]}, p1/z, [%0, %2, lsl #2]\n", p, ss);
    ZA_ASM("ld1w {za2h.s[w12, 0]}, p1/z, [%0]\n", "ld1w {za3h.s[w12, 0]}, p1/z, [%0, %2, lsl #2]\n", p, ss);
    ZA_ASM("st1w {za0v.s[w12, 0]}, p1, [%0]\n", "st1w {za2v.s[w12, 0]}, p1, [%0, %2, lsl #2]\n", q, ds);
    ZA_ASM("st1w {za1v.s[w12, 0]}, p1, [%0]\n", "st1w {za3v.s[w12, 0]}, p1, [%0, %2, lsl #2]\n", q, ds);
  }
  __asm__ volatile("smstop za\n" ::: "memory");
}
static struct { tr_fn f; long m, n, ss, ds; } g_t;
NORMAL void tr_run(long n) { while (n--) g_t.f(g_t.m, g_t.n, (float *)g_a, g_t.ss, (float *)g_b, g_t.ds); }
static int tr_ok(void) { // a wrong transpose must not produce a number
  float *a = (float *)g_a, *b = (float *)g_b; long bad = 0;
  for (long i = 0; i < g_t.m; ++i) for (long j = 0; j < g_t.n; ++j) a[i * g_t.ss + j] = (float)(i * g_t.n + j);
  for (long j = 0; j < g_t.n; ++j) for (long i = 0; i < g_t.m; ++i) b[j * g_t.ds + i] = -1;
  tr_run(1);
  for (long i = 0; i < g_t.m; ++i) for (long j = 0; j < g_t.n; ++j) bad += b[j * g_t.ds + i] != (float)(i * g_t.n + j);
  return bad == 0;
}

static int fastest_core(void) {
  int best = -1; long bf = 0; char p[96];
  for (int c = 0; c < 64; ++c) {
    snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
    FILE *f = fopen(p, "r"); long v = 0; if (!f) continue;
    if (fscanf(f, "%ld", &v) == 1 && v >= bf) { bf = v; best = c; }
    fclose(f);
  }
  return best;
}

int main(int argc, char **argv) {
  setvbuf(stdout, NULL, _IOLBF, 0);
  int cpu = -1, quick = 0, rc = 0;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--cpu") && i + 1 < argc) cpu = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--quick")) quick = 1;
    else if (!strcmp(argv[i], "--only") && i + 1 < argc) g_only = argv[++i];
    else { fprintf(stderr, "usage: cost_probe [--cpu N] [--quick] [--only sec,sec]\n"); return 2; }
  }
  if (quick) { g_sample_ns = 2e5; g_samples = 3; }
  unsigned long h2 = getauxval(AT_HWCAP2);
  if (!(h2 >> 23 & 1)) { fprintf(stderr, "this CPU has no SME\n"); return 1; }
  if (cpu < 0) cpu = fastest_core();
  if (cpu >= 0) { cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s); if (sched_setaffinity(0, sizeof s, &s)) { perror("warning: could not pin to the core"); cpu = -1; } }
  long vl; __asm__("rdvl %0, #1" : "=r"(vl)); __asm__("rdsvl %0, #1" : "=r"(g_svl));
  printf("# sve_vl_bits=%ld sme_svl_bits=%ld pinned=%s sme2=%lu i8i32=%lu f16f32=%lu b16f32=%lu fa64=%lu quick=%d\n", vl * 8, g_svl * 8, cpu >= 0 ? "yes" : "no",
         h2 >> 37 & 1, h2 >> 26 & 1, h2 >> 27 & 1, h2 >> 28 & 1, h2 >> 30 & 1, quick);
  long cap = 64L << 20; g_a = aligned_alloc(4096, cap); g_b = aligned_alloc(4096, cap + 4096);
  if (!g_a || !g_b) { fprintf(stderr, "out of memory\n"); return 1; }
  g_b += 2112; // not the same page offset as g_a, or loads and stores of a copy look like they overlap
  memset(g_a, 0, cap); memset(g_b, 0, cap);
  printf("section,name,param,median_ns,min_ns,unit\n");
  for (double t = now_ns(); now_ns() - t < (quick ? 1e6 : 5e8);) add_chain(10000); // let the clock ramp up
  bench("clock", "add_chain_start", 0, 32, "ns/add", add_chain);

#define BOTH(id, per) bench("arith", #id "_n", 0, per, "ns/insn", id##_n); bench("arith", #id "_s", 0, per, "ns/insn", id##_s)
  BOTH(a_add, 8); BOTH(a_mul, 8); BOTH(a_fmla, 16); BOTH(a_div, 8); BOTH(a_sqrt, 8); BOTH(a_ext, 8); BOTH(a_trunc, 8);
  bench("lane", "lane_check_n", 0, 1, "ns/lane", lane_n); bench("lane", "lane_check_s", 0, 1, "ns/lane", lane_s);

  bench("mopa", "f32_same_tile", 0, 4, "ns/insn", m_f32_1); bench("mopa", "f32_4_tiles", 0, 4, "ns/insn", m_f32_4);
  if (h2 >> 27 & 1) bench("mopa", "f16_4_tiles", 0, 4, "ns/insn", m_f16_4);
  if (h2 >> 28 & 1) bench("mopa", "bf16_4_tiles", 0, 4, "ns/insn", m_bf16_4);
  if (h2 >> 26 & 1) bench("mopa", "i8_4_tiles", 0, 4, "ns/insn", m_i8_4);

  bench("switch", "plain_call", 0, 1, "ns/call", sw_call); bench("switch", "streaming_call", 0, 1, "ns/call", sw_sm); bench("switch", "streaming_za_call", 0, 1, "ns/call", sw_smza);

  double rows = g_svl / 4 * 4;
#define Z(id) bench("za_move", #id, 0, rows, "ns/insn", id)
  Z(z_ldh1); Z(z_ldh4); Z(z_ldv4); Z(z_sth1); Z(z_sth4); Z(z_stv1); Z(z_stv4);

  for (g_k = 16; g_k <= 512; g_k *= 2) bench("strip", "c_in_k_steps_c_out", g_k, 1, "ns/strip", k_strip);
  long ks[] = {32, 128, 512, 2048};
  for (int i = 0; i < 4; ++i) { g_k = ks[i];
    bench("kernel", "sve_f32", g_k, g_k, "ns/step", k_sve); bench("kernel", "sme_f32", g_k, g_k, "ns/step", k_f32);
    if (h2 >> 27 & 1) bench("kernel", "sme_f16", g_k, g_k, "ns/step", k_f16);
    if (h2 >> 26 & 1) bench("kernel", "sme_i8", g_k, g_k, "ns/step", k_i8);
  }

  for (long sz = 16 << 10; sz <= (quick ? 256 << 10 : cap); sz *= 4) { g_sz = sz; double kb = sz / 1024.0;
#define M(id) bench("mem", #id, sz, kb, "ns/KiB", id)
    M(rd_n); M(rd_s); M(wr_n); M(wr_s); if (sz * 2 <= cap) { M(cp_n); M(cp_s); }
    bench("temp", "write_n_read_n", sz, kb, "ns/KiB", tmp_nn); bench("temp", "write_n_read_s", sz, kb, "ns/KiB", tmp_ns); bench("temp", "write_s_read_n", sz, kb, "ns/KiB", tmp_sn);
    bench("temp", "malloc_touch_free", sz, 1, "ns/call", alloc_touch);
  }

  struct { const char *name; tr_fn f; long tile; } tr[] = {{"scalar", tr_scalar, 1}, {"scalar_streaming", tr_scalar_s, 1}, {"neon", tr_neon, 4}, {"za_1_tile", tr_za1, g_svl / 4}, {"za_1_tile_rowmask", tr_za1_rowmask, g_svl / 4}, {"za_4_tiles", tr_za4, g_svl / 2}};
  long ns[] = {32, 64, 128, 256, 512, 768, 1024, 2048};
  for (int pack = 0; pack < 2; ++pack) for (int q = 0; q < (quick ? 3 : 8); ++q) for (int i = 0; i < 6; ++i) {
    long n = ns[q];
    // transpose: n x n. pack: 32 rows of a matrix that is n wide, as the A pack does.
    g_t.f = tr[i].f; g_t.m = pack ? 32 : n; g_t.n = n; g_t.ss = n; g_t.ds = pack ? 32 : n;
    if (!wanted(pack ? "pack_a" : "transpose")) continue;
    if (g_t.m % tr[i].tile || g_t.n % tr[i].tile) continue;
    if (!tr_ok()) { printf("# WRONG RESULT %s n=%ld\n", tr[i].name, n); rc = 1; continue; }
    bench(pack ? "pack_a" : "transpose", tr[i].name, n, g_t.m * g_t.n, "ns/elem", tr_run);
  }
  bench("clock", "add_chain_end", 0, 32, "ns/add", add_chain); // differs from the start: the phone throttled
  printf("# done rc=%d\n", rc);
  return rc;
}
