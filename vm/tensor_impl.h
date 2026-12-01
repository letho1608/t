/* tensor_impl.h — tensor n-chiều của VM C (include MỘT lần từ tvm.c).
 * Phải khớp từng bit với ttensor.py (hiện thực tham chiếu của t.py):
 *   float64 row-major, ndim 1..8; broadcast kiểu numpy; tổng/trung bình cộng
 *   tuần tự trái->phải; @ tích luỹ theo k tăng dần; ngẫu nhiên splitmix64
 *   (seed mặc định 42), randn Box-Muller một giá trị/lần.
 * Dùng các helper tĩnh của tvm.c: die, mk_*, list_new, list_push, to_num...
 */

#define TMAXDIM 8
/* output luôn là buffer mới (không chồng input): restrict cho phép gcc -O2 vector hoá
   mà không cần kiểm alias lúc chạy */
#ifdef _MSC_VER
#define TRESTRICT __restrict
#else
#define TRESTRICT restrict
#endif

static size_t sh_prod(const size_t *sh, int nd) {
    size_t n = 1;
    for (int i = 0; i < nd; i++) n *= sh[i];
    return n;
}

static TTensor *ten_alloc(int nd, const size_t *sh) {
    TTensor *t = (TTensor*)malloc(sizeof(TTensor));
    if (!t) exit(1);
    t->refc = 1;
    t->ndim = nd;
    for (int i = 0; i < nd; i++) t->shape[i] = sh[i];
    t->len = sh_prod(sh, nd);
    t->d = tbuf_get(t->len);
    if (!t->d) exit(1);
    t->raw = NULL;
    t->dtype = TD_F64;
    t->base = NULL;
    t->sv = 0;
    t->off = 0;
    t->ver = 0;
    return t;
}
/* ---------- view ----------
   chủ bộ nhớ: base == NULL, d riêng, ver tăng mỗi lần ghi (ten_wrote).
   view liền (sv = 0): d = base->d + off, dữ liệu dùng chung trực tiếp.
   view theo bước (sv = 1): phần tử (i0, i1, ...) nằm ở base->d[off + Σ ik*st[k]];
   d là cache row-major, ten_sync gom lại khi ver != base->ver. Mọi chỗ đọc d phải
   ten_sync trước; mọi chỗ ghi đi thẳng vào bộ nhớ của chủ (ten_phys) rồi ten_wrote.
   View luôn trỏ thẳng về chủ (view của view không xích). */
static TTensor *ten_owner(const TTensor *t) { return t->base ? t->base : (TTensor*)t; }
static void ten_rowmajor(const size_t *sh, int nd, ptrdiff_t *st) {
    ptrdiff_t acc = 1;
    for (int i = nd - 1; i >= 0; i--) { st[i] = acc; acc *= (ptrdiff_t)sh[i]; }
}
/* vị trí của phần tử đầu + bước từng trục, tính trong bộ nhớ của chủ */
static size_t ten_phys(const TTensor *t, ptrdiff_t *st) {
    if (t->sv) {
        for (int i = 0; i < t->ndim; i++) st[i] = t->st[i];
        return t->off;
    }
    ten_rowmajor(t->shape, t->ndim, st);
    return t->base ? (size_t)(t->d - t->base->d) : 0;
}
static void ten_wrote(TTensor *t) { ten_owner(t)->ver++; }
/* vị trí (trong bộ nhớ của chủ) của từng phần tử, theo thứ tự row-major */
static void ten_walk(int nd, const size_t *sh, size_t off, const ptrdiff_t *st, size_t *pos) {
    size_t n = sh_prod(sh, nd), cnt[TMAXDIM];
    ptrdiff_t p = (ptrdiff_t)off;
    for (int j = 0; j < nd; j++) cnt[j] = 0;
    for (size_t k = 0; k < n; k++) {
        pos[k] = (size_t)p;
        for (int j = nd - 1; j >= 0; j--) {
            p += st[j];
            if (++cnt[j] < sh[j]) break;
            p -= st[j] * (ptrdiff_t)cnt[j];
            cnt[j] = 0;
        }
    }
}
static void ten_sync(const TTensor *t) {
    TTensor *v = (TTensor*)t;
    if (!v->sv || v->ver == v->base->ver) return;
    {
        const double *src = v->base->d;
        size_t cnt[TMAXDIM];
        ptrdiff_t p = (ptrdiff_t)v->off;
        int nd = v->ndim;
        for (int j = 0; j < nd; j++) cnt[j] = 0;
        for (size_t k = 0; k < v->len; k++) {
            v->d[k] = src[p];
            for (int j = nd - 1; j >= 0; j--) {
                p += v->st[j];
                if (++cnt[j] < v->shape[j]) break;
                p -= v->st[j] * (ptrdiff_t)cnt[j];
                cnt[j] = 0;
            }
        }
    }
    v->ver = v->base->ver;
}
/* view của t: shape sh, phần tử đầu ở vị trí off (bộ nhớ của chủ), bước st.
   Vùng rỗng -> tensor rỗng mới; bước row-major -> view liền; còn lại view theo bước. */
static TTensor *ten_mkview(const TTensor *t, size_t off, int nd, const size_t *sh, const ptrdiff_t *st) {
    TTensor *own = ten_owner(t);
    size_t n = sh_prod(sh, nd);
    ptrdiff_t rm[TMAXDIM];
    int cont = 1;
    if (n == 0) return ten_alloc(nd, sh);
    ten_rowmajor(sh, nd, rm);
    for (int i = 0; i < nd; i++) if (sh[i] > 1 && st[i] != rm[i]) cont = 0;
    TTensor *v = (TTensor*)malloc(sizeof(TTensor));
    if (!v) exit(1);
    v->refc = 1;
    v->ndim = nd;
    for (int i = 0; i < nd; i++) { v->shape[i] = sh[i]; v->st[i] = st[i]; }
    v->len = n;
    v->raw = NULL;
    v->dtype = own->dtype;
    v->base = own;
    v->off = off;
    v->sv = !cont;
    if (cont) v->d = own->d + off;
    else {
        v->d = tbuf_get(n);
        if (!v->d) exit(1);
        v->ver = own->ver - 1;      /* cache chưa có -> lần đọc đầu sẽ gom */
    }
    own->refc++;
    return v;
}
/* hàng a, a+s, ... (cnt hàng) của t -> view */
static TTensor *ten_rows(const TTensor *t, int64_t a, int64_t s, size_t cnt) {
    ptrdiff_t st[TMAXDIM];
    size_t sh[TMAXDIM], off = ten_phys(t, st);
    for (int q = 0; q < t->ndim; q++) sh[q] = t->shape[q];
    sh[0] = cnt;
    if (cnt) off = (size_t)((ptrdiff_t)off + (ptrdiff_t)a * st[0]);
    st[0] *= (ptrdiff_t)s;
    return ten_mkview(t, off, t->ndim, sh, st);
}
static TTensor *ten_alloc1(size_t n) { return ten_alloc(1, &n); }
static TVal ten_val(TTensor *t) { TVal v; v.t = T_TENSOR; v.u.ten = t; return v; }
static TTensor *ten_copy(const TTensor *a) {
    TTensor *t = ten_alloc(a->ndim, a->shape);
    ten_sync(a);
    if (a->len) memcpy(t->d, a->d, sizeof(double) * a->len);
    return t;
}
static size_t ten_len0(const TTensor *t) { return t->ndim ? t->shape[0] : t->len; }

/* ---------- fmt lồng nhau ---------- */
static void fmt_double(double x, char *tmp, size_t n);
static void ten_fmt_rec(Buf *b, const TTensor *t, size_t off, int dim) {
    char tmp[64];
    size_t n = t->shape[dim];
    buf_c(b, '[');
    if (dim == t->ndim - 1) {
        for (size_t i = 0; i < n; i++) {
            if (i) buf_put(b, ", ", 2);
            fmt_double(t->d[off + i], tmp, sizeof(tmp));
            buf_put(b, tmp, strlen(tmp));
        }
    } else {
        size_t step = sh_prod(t->shape + dim + 1, t->ndim - dim - 1);
        for (size_t i = 0; i < n; i++) {
            if (i) buf_put(b, ", ", 2);
            ten_fmt_rec(b, t, off + i * step, dim + 1);
        }
    }
    buf_c(b, ']');
}
static void ten_fmt(Buf *b, const TTensor *t) {
    for (int i = 0; i + 1 < t->ndim; i++)
        if (t->shape[i] == 0) { buf_put(b, "[]", 2); return; }
    ten_sync(t);
    ten_fmt_rec(b, t, 0, 0);
}
static int ten_eq(const TTensor *a, const TTensor *b) {
    if (a->ndim != b->ndim) return 0;
    for (int i = 0; i < a->ndim; i++) if (a->shape[i] != b->shape[i]) return 0;
    ten_sync(a); ten_sync(b);
    for (size_t i = 0; i < a->len; i++) if (a->d[i] != b->d[i]) return 0;
    return 1;
}

/* ---------- tạo từ list lồng nhau ---------- */
static int ten_shape_of(const TVal *v, size_t *sh) {
    int nd = 0;
    const TVal *cur = v;
    while (cur->t == T_LIST) {
        if (nd >= TMAXDIM) return -1;
        sh[nd++] = cur->u.list->len;
        if (cur->u.list->len == 0) break;
        cur = &cur->u.list->items[0];
    }
    return nd;
}
static int ten_fill(const TVal *v, const size_t *sh, int nd, int dim, double *out, size_t *pos) {
    if (dim == nd) {
        int ok = 1;
        if (v->t == T_LIST) return 0;
        double x = to_num(v, &ok);
        if (!ok) return -1;
        out[(*pos)++] = x;
        return 1;
    }
    if (v->t != T_LIST || v->u.list->len != sh[dim]) return 0;
    for (size_t i = 0; i < v->u.list->len; i++) {
        int r = ten_fill(&v->u.list->items[i], sh, nd, dim + 1, out, pos);
        if (r <= 0) return r;
    }
    return 1;
}
static TTensor *ten_from(TVM *vm, const TVal *v) {
    if (v->t == T_TENSOR) return ten_copy(v->u.ten);
    if (v->t == T_LIST) {
        size_t sh[TMAXDIM];
        int nd = ten_shape_of(v, sh);
        if (nd < 0) die(vm, "tensor: quá 8 chiều");
        TTensor *t = ten_alloc(nd, sh);
        size_t pos = 0;
        int r = ten_fill(v, sh, nd, 0, t->d, &pos);
        if (r <= 0) {
            free(t->d); free(t);
            die(vm, r < 0 ? "tensor() numbers" : "tensor: ragged");
        }
        return t;
    }
    {
        int ok = 1;
        double x = to_num(v, &ok);
        if (!ok) die(vm, "tensor() numbers");
        TTensor *t = ten_alloc1(1);
        t->d[0] = x;
        return t;
    }
}

/* shape từ int hoặc list int */
static int ten_shape_arg(TVM *vm, const TVal *s, size_t *sh, const char *who) {
    char eb[64];
    snprintf(eb, sizeof(eb), "%s(shape)", who);
    if (s->t == T_INT) {
        if (s->u.i < 0) die(vm, eb);
        sh[0] = (size_t)s->u.i;
        return 1;
    }
    if (s->t != T_LIST || s->u.list->len == 0 || s->u.list->len > TMAXDIM) die(vm, eb);
    for (size_t i = 0; i < s->u.list->len; i++) {
        const TVal *x = &s->u.list->items[i];
        if (x->t != T_INT || x->u.i < 0) die(vm, eb);
        sh[i] = (size_t)x->u.i;
    }
    return (int)s->u.list->len;
}

/* ---------- broadcast ---------- */
static void ten_bshape(TVM *vm, const TTensor *a, const TTensor *b, int *ndo, size_t *out,
                       size_t *a2, size_t *b2) {
    int n = a->ndim > b->ndim ? a->ndim : b->ndim;
    for (int i = 0; i < n; i++) {
        int ia = i - (n - a->ndim), ib = i - (n - b->ndim);
        size_t x = ia >= 0 ? a->shape[ia] : 1, y = ib >= 0 ? b->shape[ib] : 1;
        a2[i] = x; b2[i] = y;
        if (x == y || y == 1) out[i] = x;
        else if (x == 1) out[i] = y;
        else die(vm, "tensor shape mismatch");
    }
    *ndo = n;
}
#define TOP_EQ 1001   /* .eq() / .ne() từng phần tử (== của ngôn ngữ so cả tensor) */
#define TOP_NE 1002
TVM_INLINE double ten_apply(int op, double x, double y) {
    switch (op) {
    case OP_ADD: return x + y;
    case OP_SUB: return x - y;
    case OP_MUL: return x * y;
    case OP_DIV: return x / y;
    case OP_LT: return x < y ? 1.0 : 0.0;
    case OP_GT: return x > y ? 1.0 : 0.0;
    case OP_LE: return x <= y ? 1.0 : 0.0;
    case OP_GE: return x >= y ? 1.0 : 0.0;
    case TOP_EQ: return x == y ? 1.0 : 0.0;
    case TOP_NE: return x != y ? 1.0 : 0.0;
    default: return pow(x, y);
    }
}
/* R[i] = X[i*sx] op Y[i*sy] (i < n). switch nằm ngoài vòng lặp: mỗi case gọi
   ten_apply với op hằng nên được gập lại; bước 1/0 thì trình biên dịch vector hoá.
   Cùng phép toán IEEE như bản từng phần tử -> kết quả trùng bit. */
#define TK_LOOP(OPC) do { \
    if (sx == 1 && sy == 1) for (size_t i = 0; i < n; i++) R[i] = ten_apply(OPC, X[i], Y[i]); \
    else if (sx == 1 && sy == 0) { double y0 = Y[0]; for (size_t i = 0; i < n; i++) R[i] = ten_apply(OPC, X[i], y0); } \
    else if (sx == 0 && sy == 1) { double x0 = X[0]; for (size_t i = 0; i < n; i++) R[i] = ten_apply(OPC, x0, Y[i]); } \
    else for (size_t i = 0; i < n; i++) R[i] = ten_apply(OPC, X[i * sx], Y[i * sy]); \
} while (0)
static void ten_kern(int op, double *TRESTRICT R, const double *TRESTRICT X, size_t sx,
                     const double *TRESTRICT Y, size_t sy, size_t n) {
    switch (op) {
    case OP_ADD: TK_LOOP(OP_ADD); break;
    case OP_SUB: TK_LOOP(OP_SUB); break;
    case OP_MUL: TK_LOOP(OP_MUL); break;
    case OP_DIV: TK_LOOP(OP_DIV); break;
    case OP_LT: TK_LOOP(OP_LT); break;
    case OP_GT: TK_LOOP(OP_GT); break;
    case OP_LE: TK_LOOP(OP_LE); break;
    case OP_GE: TK_LOOP(OP_GE); break;
    case TOP_EQ: TK_LOOP(TOP_EQ); break;
    case TOP_NE: TK_LOOP(TOP_NE); break;
    default: TK_LOOP(OP_POW); break;
    }
}
/* phép từng phần tử: tensor/số với tensor/số (ít nhất 1 tensor) */
static TTensor *ten_binop(TVM *vm, int op, const TVal *a, const TVal *b) {
    if (a->t == T_TENSOR) ten_sync(a->u.ten);
    if (b->t == T_TENSOR) ten_sync(b->u.ten);
    if (a->t != T_TENSOR || b->t != T_TENSOR) {
        int ok = 1;
        const TTensor *t = a->t == T_TENSOR ? a->u.ten : b->u.ten;
        double s = to_num(a->t == T_TENSOR ? b : a, &ok);
        if (!ok) die(vm, "bad tensor op");
        TTensor *r = ten_alloc(t->ndim, t->shape);
        if (a->t == T_TENSOR) ten_kern(op, r->d, t->d, 1, &s, 0, t->len);
        else ten_kern(op, r->d, &s, 0, t->d, 1, t->len);
        return r;
    }
    {
        const TTensor *x = a->u.ten, *y = b->u.ten;
        int same = x->ndim == y->ndim;
        for (int i = 0; same && i < x->ndim; i++) same = x->shape[i] == y->shape[i];
        if (same) {
            TTensor *r = ten_alloc(x->ndim, x->shape);
            ten_kern(op, r->d, x->d, 1, y->d, 1, x->len);
            return r;
        }
        {
            /* broadcast: bước của x/y theo shape output (trục giãn -> bước 0); chạy
               trục trong cùng bằng ten_kern, các trục ngoài bằng bộ đếm */
            size_t out[TMAXDIM], a2[TMAXDIM], b2[TMAXDIM], xs[TMAXDIM], ys[TMAXDIM], cnt[TMAXDIM];
            size_t accx = 1, accy = 1, ox = 0, oy = 0;
            int nd;
            ten_bshape(vm, x, y, &nd, out, a2, b2);
            TTensor *r = ten_alloc(nd, out);
            for (int i = nd - 1; i >= 0; i--) {
                xs[i] = a2[i] == 1 ? 0 : accx; accx *= a2[i];
                ys[i] = b2[i] == 1 ? 0 : accy; accy *= b2[i];
                cnt[i] = 0;
            }
            size_t inner = out[nd - 1], rows = inner ? r->len / inner : 0;
            for (size_t k = 0; k < rows; k++) {
                ten_kern(op, r->d + k * inner, x->d + ox, xs[nd - 1], y->d + oy, ys[nd - 1], inner);
                for (int j = nd - 2; j >= 0; j--) {
                    ox += xs[j]; oy += ys[j];
                    if (++cnt[j] < out[j]) break;
                    ox -= xs[j] * cnt[j]; oy -= ys[j] * cnt[j];
                    cnt[j] = 0;
                }
            }
            return r;
        }
    }
}

/* ---------- T2: GEMM chặn cache + đa luồng ----------
   C chia theo hàng cho các worker (hàng độc lập -> không race), mỗi worker chạy
   kernel i-k-j chặn cache MC x KC x NC. Thứ tự cộng mỗi C[i,j] vẫn là q tăng
   dần trong mọi nhánh -> kết quả TRÙNG BIT với bản tuần tự đơn luồng.
   TVM_GEMM_THREADS=1 -> tuần tự; =N -> đúng N luồng; không set/<=0 -> tự động
   theo số nhân CPU. Ngưỡng kích hoạt: m*n*k >= 1M và m >= 32 hàng. */
#define GEMM_MC 64
#define GEMM_KC 128
#define GEMM_NC 128
#define GEMM_MIN_WORK 1000000ULL
#define GEMM_MAX_THREADS 64

typedef struct {
    const double *A;
    ptrdiff_t sa0, sa1;
    const double *B;
    double *C;
    size_t n, k;
    size_t r0, r1;                 /* hàng [r0, r1) của C mà task này xử lý */
} GemmTask;

static void gemm_run(const GemmTask *g) {
    const double *TRESTRICT A = g->A;
    const double *TRESTRICT B = g->B;
    double *TRESTRICT C = g->C;
    ptrdiff_t sa0 = g->sa0, sa1 = g->sa1;
    size_t n = g->n, k = g->k;
    for (size_t i = g->r0; i < g->r1; i++) {
        double *TRESTRICT Ci = C + i * n;
        for (size_t j = 0; j < n; j++) Ci[j] = 0.0;
    }
    for (size_t jj = 0; jj < n; jj += GEMM_NC) {          /* tile cột: B panel KC*NC */
        size_t j1 = jj + GEMM_NC < n ? jj + GEMM_NC : n;
        for (size_t i0 = g->r0; i0 < g->r1; i0 += GEMM_MC) {   /* tile dòng */
            size_t i1 = i0 + GEMM_MC < g->r1 ? i0 + GEMM_MC : g->r1;
            for (size_t q0 = 0; q0 < k; q0 += GEMM_KC) {       /* tile k */
                size_t q1 = q0 + GEMM_KC < k ? q0 + GEMM_KC : k;
                for (size_t i = i0; i < i1; i++) {
                    double *TRESTRICT Ci = C + i * n;
                    const double *Ai = A + (ptrdiff_t)i * sa0;
                    for (size_t q = q0; q < q1; q++) {
                        double aiq = Ai[(ptrdiff_t)q * sa1];
                        const double *TRESTRICT Bq = B + q * n + jj;
                        size_t cnt = j1 - jj, t = 0;
                        for (; t + 7 < cnt; t += 8) {
                            Ci[jj+t+0] += aiq * Bq[t+0];
                            Ci[jj+t+1] += aiq * Bq[t+1];
                            Ci[jj+t+2] += aiq * Bq[t+2];
                            Ci[jj+t+3] += aiq * Bq[t+3];
                            Ci[jj+t+4] += aiq * Bq[t+4];
                            Ci[jj+t+5] += aiq * Bq[t+5];
                            Ci[jj+t+6] += aiq * Bq[t+6];
                            Ci[jj+t+7] += aiq * Bq[t+7];
                        }
                        for (; t < cnt; t++) Ci[jj + t] += aiq * Bq[t];
                    }
                }
            }
        }
    }
}

static int gemm_cores(void) {
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return si.dwNumberOfProcessors > 0 ? (int)si.dwNumberOfProcessors : 1;
#else
    long c = sysconf(_SC_NPROCESSORS_ONLN);
    return c > 0 ? (int)c : 1;
#endif
}

static size_t gemm_threads(size_t m, size_t n, size_t k) {
    if ((unsigned long long)m * (unsigned long long)n * (unsigned long long)k
        < GEMM_MIN_WORK || m < 32) return 1;
    const char *e = getenv("TVM_GEMM_THREADS");
    size_t nt;
    if (e && *e && atol(e) >= 1) nt = (size_t)atol(e);
    else nt = (size_t)gemm_cores();
    if (nt > GEMM_MAX_THREADS) nt = GEMM_MAX_THREADS;
    if (nt > m / 32) nt = m / 32;      /* mỗi luồng ít nhất 32 hàng */
    if (nt < 1) nt = 1;
    return nt;
}

#ifdef _WIN32
static DWORD WINAPI gemm_worker(LPVOID p) { gemm_run((const GemmTask *)p); return 0; }
#else
static void *gemm_worker(void *p) { gemm_run((const GemmTask *)p); return NULL; }
#endif

/* ---------- @ ---------- */
static TVal ten_matmul(TVM *vm, const TTensor *a, const TTensor *b) {
    /* A đọc theo bước (không cần gom view theo bước); B cần hàng liền -> sync */
    ten_sync(b);
    if (a->ndim == 1) ten_sync(a);
    if (a->ndim == 1 && b->ndim == 1) {
        if (a->len != b->len) die(vm, "matmul shape");
        double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
        size_t i = 0;
        for (; i + 3 < a->len; i += 4) {
            acc0 += a->d[i+0] * b->d[i+0];
            acc1 += a->d[i+1] * b->d[i+1];
            acc2 += a->d[i+2] * b->d[i+2];
            acc3 += a->d[i+3] * b->d[i+3];
        }
        double acc = (acc0 + acc1) + (acc2 + acc3);
        for (; i < a->len; i++) acc += a->d[i] * b->d[i];
        return mk_float(acc);
    }
    if (a->ndim > 2 || b->ndim > 2) die(vm, "matmul: tối đa 2 chiều");
    {
        size_t m = a->ndim == 1 ? 1 : a->shape[0], k = a->ndim == 1 ? a->shape[0] : a->shape[1];
        size_t k2 = b->shape[0], n = b->ndim == 1 ? 1 : b->shape[1];
        if (k != k2) die(vm, "matmul shape");
        size_t sh[2];
        int nd;
        if (a->ndim == 1) { sh[0] = n; nd = 1; }
        else if (b->ndim == 1) { sh[0] = m; nd = 1; }
        else { sh[0] = m; sh[1] = n; nd = 2; }
        TTensor *r = ten_alloc(nd, sh);
        double *TRESTRICT C = r->d;
        const double *TRESTRICT B = b->d;
        const double *A;
        ptrdiff_t sa0, sa1;
        if (a->ndim == 1) { A = a->d; sa0 = 0; sa1 = 1; }
        else if (a->sv) { A = a->base->d + a->off; sa0 = a->st[0]; sa1 = a->st[1]; }
        else { A = a->d; sa0 = (ptrdiff_t)k; sa1 = 1; }
        /* mỗi C[i,j] = 0.0 + Σ_q A[i,q]*B[q,j] cộng theo q tăng dần (trùng bit với
           bản tham chiếu). n == 1: tích vô hướng từng hàng; còn lại thứ tự i-k-j,
           vòng j trong cùng chạy liên tục bộ nhớ (vector hoá được) */
        if (n == 1) {
            for (size_t i = 0; i < m; i++) {
                const double *Ai = A + (ptrdiff_t)i * sa0;
                double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
                size_t q = 0;
                if (sa1 == 1) {
                    for (; q + 3 < k; q += 4) {
                        acc0 += Ai[q+0] * B[q+0];
                        acc1 += Ai[q+1] * B[q+1];
                        acc2 += Ai[q+2] * B[q+2];
                        acc3 += Ai[q+3] * B[q+3];
                    }
                    double acc = (acc0 + acc1) + (acc2 + acc3);
                    for (; q < k; q++) acc += Ai[q] * B[q];
                    C[i] = acc;
                } else {
                    double acc = 0.0;
                    for (size_t q2 = 0; q2 < k; q2++) acc += Ai[(ptrdiff_t)q2 * sa1] * B[q2];
                    C[i] = acc;
                }
            }
            return ten_val(r);
        }
        {
            size_t nt = gemm_threads(m, n, k);
            GemmTask task;
            task.A = A; task.sa0 = sa0; task.sa1 = sa1;
            task.B = B; task.C = C; task.n = n; task.k = k;
            if (nt <= 1) {
                task.r0 = 0; task.r1 = m;
                gemm_run(&task);
            } else {
                GemmTask tasks[GEMM_MAX_THREADS];
                size_t base = m / nt, rem = m % nt, r = 0, t;
                for (t = 0; t < nt; t++) {
                    tasks[t] = task;
                    tasks[t].r0 = r;
                    r += base + (t < rem ? 1 : 0);
                    tasks[t].r1 = r;
                }
                /* main thread chạy task 0, phần còn lại giao worker; worker
                   nào không tạo được thì main tự chạy (kết quả vẫn đầy đủ) */
#ifdef _WIN32
                HANDLE hs[GEMM_MAX_THREADS];
                char started[GEMM_MAX_THREADS];
                for (t = 1; t < nt; t++) {
                    hs[t] = CreateThread(NULL, 0, gemm_worker, &tasks[t], 0, NULL);
                    started[t] = hs[t] != NULL;
                }
                gemm_run(&tasks[0]);
                for (t = 1; t < nt; t++) {
                    if (started[t]) { WaitForSingleObject(hs[t], INFINITE); CloseHandle(hs[t]); }
                    else gemm_run(&tasks[t]);
                }
#else
                pthread_t hs[GEMM_MAX_THREADS];
                char started[GEMM_MAX_THREADS];
                for (t = 1; t < nt; t++)
                    started[t] = pthread_create(&hs[t], NULL, gemm_worker, &tasks[t]) == 0;
                gemm_run(&tasks[0]);
                for (t = 1; t < nt; t++) {
                    if (started[t]) pthread_join(hs[t], NULL);
                    else gemm_run(&tasks[t]);
                }
#endif
            }
        }
        return ten_val(r);
    }
}

/* ---------- chỉ số theo trục 0 ---------- */
static TVal ten_getitem(TVM *vm, const TTensor *t, int64_t i) {
    size_t n = ten_len0(t);
    ptrdiff_t st[TMAXDIM];
    size_t off;
    if (i < 0 || (uint64_t)i >= n) {
        char eb[96];
        snprintf(eb, sizeof(eb), "index %lld out of range (len %zu)", (long long)i, n);
        die(vm, eb);
    }
    off = ten_phys(t, st);
    off = (size_t)((ptrdiff_t)off + (ptrdiff_t)i * st[0]);
    if (t->ndim <= 1) return mk_float(ten_owner(t)->d[off]);
    return ten_val(ten_mkview(t, off, t->ndim - 1, t->shape + 1, st + 1));   /* hàng i -> view */
}
/* gán v vào vùng (nd, sh, off, st) của t; nd == 0 = một phần tử (tensor v phải
   shape [1]). Trả 0 + eb nếu lỗi kiểu/shape. */
static int ten_assign(TTensor *t, int nd, const size_t *sh, size_t off, const ptrdiff_t *st,
                      const TVal *v, int scalar_shape1, char *eb, size_t ebn) {
    double *D = ten_owner(t)->d;
    size_t n = sh_prod(sh, nd);
    size_t *pos = (size_t*)malloc(sizeof(size_t) * (n ? n : 1));
    if (!pos) exit(1);
    if (v->t == T_TENSOR) {
        const TTensor *s = v->u.ten;
        int ok = nd == 0 ? (scalar_shape1 && s->ndim == 1 && s->shape[0] == 1) : s->ndim == nd;
        for (int q = 0; ok && q < nd; q++) ok = s->shape[q] == sh[q];
        if (!ok) { free(pos); snprintf(eb, ebn, "tensor assign shape"); return 0; }
        ten_sync(s);
        ten_walk(nd, sh, off, st, pos);
        if (!s->sv && ten_owner(s) == ten_owner(t)) {     /* nguồn chồng lên đích: chép trước */
            double *tmp = (double*)malloc(sizeof(double) * (n ? n : 1));
            if (!tmp) exit(1);
            memcpy(tmp, s->d, sizeof(double) * n);
            for (size_t i = 0; i < n; i++) D[pos[i]] = tmp[i];
            free(tmp);
        } else {
            for (size_t i = 0; i < n; i++) D[pos[i]] = s->d[i];
        }
    } else {
        int ok = 1;
        double x = to_num(v, &ok);
        if (!ok || v->t == T_BOOL) { free(pos); snprintf(eb, ebn, "tensor assign"); return 0; }
        ten_walk(nd, sh, off, st, pos);
        for (size_t i = 0; i < n; i++) D[pos[i]] = x;
    }
    free(pos);
    ten_wrote(t);
    return 1;
}
/* trả 0 nếu lỗi (thông điệp vào eb) */
static int ten_setitem(TTensor *t, int64_t i, const TVal *v, char *eb, size_t ebn) {
    size_t n = ten_len0(t);
    ptrdiff_t st[TMAXDIM];
    size_t off;
    if (i < 0) i += (int64_t)n;
    if (i < 0 || (uint64_t)i >= n) { snprintf(eb, ebn, "assign range"); return 0; }
    off = ten_phys(t, st);
    off = (size_t)((ptrdiff_t)off + (ptrdiff_t)i * st[0]);
    if (t->ndim <= 1) {
        int ok = 1;
        double x = to_num(v, &ok);
        if (!ok || v->t == T_BOOL) { snprintf(eb, ebn, "tensor assign"); return 0; }
        ten_owner(t)->d[off] = x;
        ten_wrote(t);
        return 1;
    }
    return ten_assign(t, t->ndim - 1, t->shape + 1, off, st + 1, v, 0, eb, ebn);
}
/* vùng chọn của key: int chọn (bỏ trục), nil/[lo, hi, step] giữ trục -> shape rsh
   (rnd trục), phần tử đầu ở *off, bước rst (bộ nhớ của chủ); lỗi -> die */
static void ten_select(TVM *vm, const TTensor *t, const TList *key, int *rnd, size_t *rsh,
                       size_t *off, ptrdiff_t *rst) {
    ptrdiff_t st[TMAXDIM];
    ptrdiff_t p;
    int nk = 0, empty = 0;
    char eb[96];
    if ((int)key->len > t->ndim) die(vm, "too many indices");
    p = (ptrdiff_t)ten_phys(t, st);
    for (int ax = 0; ax < t->ndim; ax++) {
        const TVal *k = (size_t)ax < key->len ? &key->items[ax] : NULL;
        int64_t n = (int64_t)t->shape[ax];
        if (!k || k->t == T_NIL) {
            rsh[nk] = (size_t)n;
            rst[nk++] = st[ax];
            continue;
        }
        if (k->t == T_LIST) {
            const TList *sl = k->u.list;
            int64_t a, s, c = 0, b;
            if (sl->len != 3) die(vm, "slice [lo, hi, step]");
            for (int q = 0; q < 3; q++)
                if (sl->items[q].t != T_NIL && sl->items[q].t != T_INT) die(vm, "slice int");
            if (sl->items[2].t == T_INT && sl->items[2].u.i == 0) die(vm, "slice step 0");
            /* ngữ nghĩa slice của Python: phần tử đầu a, bước s, c phần tử */
            s = sl->items[2].t == T_INT ? sl->items[2].u.i : 1;
            if (sl->items[0].t == T_NIL) a = s > 0 ? 0 : n - 1;
            else { a = sl->items[0].u.i; if (a < 0) a += n; }
            if (sl->items[1].t == T_NIL) b = s > 0 ? n : -1;
            else { b = sl->items[1].u.i; if (b < 0) b += n; }
            if (s > 0) {
                if (a < 0) a = 0;
                if (a > n) a = n;
                if (b < 0) b = 0;
                if (b > n) b = n;
                if (b > a) c = (b - a + s - 1) / s;
            } else {
                if (a < -1) a = -1;
                if (a >= n) a = n - 1;
                if (b < -1) b = -1;
                if (b >= n) b = n - 1;
                if (a > b) c = (a - b + (-s) - 1) / (-s);
            }
            if (c) p += (ptrdiff_t)a * st[ax];
            else empty = 1;
            rsh[nk] = (size_t)c;
            rst[nk++] = st[ax] * (ptrdiff_t)s;
            continue;
        }
        if (k->t != T_INT) die(vm, "index int");
        int64_t ki = k->u.i;
        if (ki < 0) ki += (int64_t)t->shape[ax];          /* chỉ số âm theo trục */
        if (ki < 0 || (uint64_t)ki >= t->shape[ax]) {
            snprintf(eb, sizeof(eb), "index %lld out of range (len %zu)", (long long)k->u.i, t->shape[ax]);
            die(vm, eb);
        }
        p += (ptrdiff_t)ki * st[ax];
    }
    (void)empty;
    *rnd = nk;
    *off = (size_t)p;
}
static TVal ten_get_multi(TVM *vm, const TTensor *t, const TList *key) {
    size_t sh[TMAXDIM], off;
    ptrdiff_t st[TMAXDIM];
    int nd;
    ten_select(vm, t, key, &nd, sh, &off, st);
    if (nd == 0) return mk_float(ten_owner(t)->d[off]);
    return ten_val(ten_mkview(t, off, nd, sh, st));      /* luôn là view (liền / theo bước) */
}
/* trả 0 + eb nếu lỗi kiểu/shape giá trị */
static int ten_set_multi(TVM *vm, TTensor *t, const TList *key, const TVal *v, char *eb, size_t ebn) {
    size_t sh[TMAXDIM], off;
    ptrdiff_t st[TMAXDIM];
    int nd;
    ten_select(vm, t, key, &nd, sh, &off, st);
    return ten_assign(t, nd, sh, off, st, v, 1, eb, ebn);
}


/* ---------- transpose (view: đảo shape + bước) / tolist ---------- */
static TTensor *ten_transpose(const TTensor *t) {
    size_t sh[TMAXDIM];
    ptrdiff_t st0[TMAXDIM], st[TMAXDIM];
    size_t off = ten_phys(t, st0);
    int nd = t->ndim;
    for (int i = 0; i < nd; i++) { sh[i] = t->shape[nd - 1 - i]; st[i] = st0[nd - 1 - i]; }
    return ten_mkview(t, off, nd, sh, st);
}
static TVal ten_tolist_rec(const TTensor *t, size_t off, int dim) {
    size_t n = t->shape[dim];
    TList *l = list_new(n ? n : 1);
    if (dim == t->ndim - 1) {
        for (size_t i = 0; i < n; i++) list_push(l, mk_float(t->d[off + i]));
    } else {
        size_t step = sh_prod(t->shape + dim + 1, t->ndim - dim - 1);
        for (size_t i = 0; i < n; i++) list_push(l, ten_tolist_rec(t, off + i * step, dim + 1));
    }
    TVal v; v.t = T_LIST; v.u.list = l;
    return v;
}

/* ---------- rút gọn ---------- */
enum { R_SUM, R_MEAN, R_MAX, R_MIN, R_ARGMAX, R_ARGMIN };
static double red_run(int kind, const double *x, size_t n, size_t stride, int *err) {
    size_t i;
    double acc;
    *err = 0;
    switch (kind) {
    case R_SUM: case R_MEAN:
        acc = 0.0;
        for (i = 0; i < n; i++) acc += x[i * stride];
        if (kind == R_MEAN) return n ? acc / (double)n : 0.0;
        return acc;
    case R_MAX: case R_MIN: {
        if (!n) { *err = 1; return 0; }
        double m = x[0];
        for (i = 1; i < n; i++) {
            double v = x[i * stride];
            if (kind == R_MAX ? v > m : v < m) m = v;
        }
        return m;
    }
    default: {
        if (!n) { *err = 1; return 0; }
        size_t bi = 0;
        for (i = 1; i < n; i++) {
            double v = x[i * stride], b = x[bi * stride];
            if (kind == R_ARGMAX ? v > b : v < b) bi = i;
        }
        return (double)bi;
    }
    }
}
static const char *red_name(int kind) {
    static const char *nm[] = {"sum", "mean", "max", "min", "argmax", "argmin"};
    return nm[kind];
}
static void ten_reduce(TVM *vm, int kind, TVal *a, int argc, TVal *r) {
    const TTensor *t = a[0].u.ten;
    ten_sync(t);
    int err;
    char eb[64];
    if (argc == 1) {
        double v = red_run(kind, t->d, t->len, 1, &err);
        if (err) { snprintf(eb, sizeof(eb), "%s() empty", red_name(kind)); die(vm, eb); }
        *r = (kind == R_ARGMAX || kind == R_ARGMIN) ? mk_int((int64_t)v) : mk_float(v);
        return;
    }
    if (argc != 2) { snprintf(eb, sizeof(eb), "%s([axis])", red_name(kind)); die(vm, eb); }
    if (a[1].t != T_INT) die(vm, "axis int");
    {
        int64_t ax = a[1].u.i;
        if (ax < 0) ax += t->ndim;
        if (ax < 0 || ax >= t->ndim) die(vm, "axis out of range");
        size_t outer = sh_prod(t->shape, (int)ax), n = t->shape[ax];
        size_t inner = sh_prod(t->shape + ax + 1, t->ndim - (int)ax - 1);
        size_t osh[TMAXDIM];
        int ond = 0;
        for (int i = 0; i < t->ndim; i++) if (i != ax) osh[ond++] = t->shape[i];
        if (ond == 0) { osh[0] = 1; ond = 1; }
        TTensor *o = ten_alloc(ond, osh);
        size_t w = 0;
        for (size_t p = 0; p < outer; p++)
            for (size_t i = 0; i < inner; i++) {
                double v = red_run(kind, t->d + p * n * inner + i, n, inner, &err);
                if (err) {
                    free(o->d); free(o);
                    snprintf(eb, sizeof(eb), "%s() empty", red_name(kind)); die(vm, eb);
                }
                o->d[w++] = v;
            }
        *r = ten_val(o);
    }
}

/* ---------- hàm từng phần tử ---------- */
enum { U_EXP, U_LOG, U_SQRT, U_TANH, U_SIN, U_COS, U_ABS, U_RELU, U_SIGMOID, U_GELU, U_FLOOR, U_CEIL };
TVM_INLINE double un_apply(int k, double x) {
    switch (k) {
    case U_EXP: return exp(x);
    case U_LOG: return x > 0 ? log(x) : (x == 0 ? -HUGE_VAL : NAN);
    case U_SQRT: return x >= 0 ? sqrt(x) : NAN;
    case U_TANH: return tanh(x);
    case U_SIN: return sin(x);
    case U_COS: return cos(x);
    case U_ABS: return fabs(x);
    case U_RELU: return x > 0 ? x : 0.0;
    case U_SIGMOID: return 1.0 / (1.0 + exp(-x));
    case U_GELU: return 0.5 * x * (1.0 + erf(x * 0.7071067811865476));
    case U_FLOOR: return floor(x);
    default: return ceil(x);
    }
}
static TTensor *ten_unary(const TTensor *t, int k) {
    TTensor *r = ten_alloc(t->ndim, t->shape);
    double *TRESTRICT R = r->d;
    const double *TRESTRICT X = t->d;
    size_t n = t->len;
    ten_sync(t);
    /* switch ngoài vòng lặp (un_apply với k hằng được gập lại) */
#define TU_CASE(K) case K: for (size_t i = 0; i < n; i++) R[i] = un_apply(K, X[i]); break;
    switch (k) {
    TU_CASE(U_EXP) TU_CASE(U_LOG) TU_CASE(U_SQRT) TU_CASE(U_TANH) TU_CASE(U_SIN)
    TU_CASE(U_COS) TU_CASE(U_ABS) TU_CASE(U_RELU) TU_CASE(U_SIGMOID) TU_CASE(U_GELU)
    TU_CASE(U_FLOOR)
    default: for (size_t i = 0; i < n; i++) R[i] = un_apply(U_CEIL, X[i]); break;
    }
#undef TU_CASE
    return r;
}

/* ---------- ngẫu nhiên: splitmix64 ---------- */
static uint64_t rng_state = 42;
static uint64_t rng_next(void) {
    rng_state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = rng_state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static double rng_unif(void) { return (double)(rng_next() >> 11) * (1.0 / 9007199254740992.0); }
static double rng_gauss(void) {
    double u1 = 1.0 - rng_unif();
    double u2 = rng_unif();
    return sqrt(-2.0 * log(u1)) * cos(2.0 * 3.141592653589793 * u2);
}

/* ---------- method tensor (a[0] = tensor) ---------- */
#define TENM(name, kind) static void name(TVM *vm, TVal *a, int argc, TVal *r) { ten_reduce(vm, kind, a, argc, r); }
TENM(m_ten_sum, R_SUM)
TENM(m_ten_mean, R_MEAN)
TENM(m_ten_max, R_MAX)
TENM(m_ten_min, R_MIN)
TENM(m_ten_argmax, R_ARGMAX)
TENM(m_ten_argmin, R_ARGMIN)
#define TENU(name, kind) static void name(TVM *vm, TVal *a, int argc, TVal *r) { \
    NARG(1); *r = ten_val(ten_unary(a[0].u.ten, kind)); }
TENU(m_ten_exp, U_EXP)
TENU(m_ten_log, U_LOG)
TENU(m_ten_sqrt, U_SQRT)
TENU(m_ten_tanh, U_TANH)
TENU(m_ten_sin, U_SIN)
TENU(m_ten_cos, U_COS)
TENU(m_ten_abs, U_ABS)
TENU(m_ten_relu, U_RELU)
TENU(m_ten_sigmoid, U_SIGMOID)
TENU(m_ten_floor, U_FLOOR)
TENU(m_ten_ceil, U_CEIL)
TENU(m_ten_gelu, U_GELU)

static void m_ten_reshape(TVM *vm, TVal *a, int argc, TVal *r) {
    const TTensor *t = a[0].u.ten;
    TVal *xs = a + 1;
    int n = argc - 1;
    size_t sh[TMAXDIM];
    int neg = -1;
    if (n == 1 && xs[0].t == T_LIST) { n = (int)xs[0].u.list->len; xs = xs[0].u.list->items; }
    if (n < 1 || n > TMAXDIM) die(vm, "reshape shape");
    size_t rest = 1;
    for (int i = 0; i < n; i++) {
        if (xs[i].t != T_INT) die(vm, "reshape(int...)");
        if (xs[i].u.i == -1) {
            if (neg >= 0) die(vm, "reshape shape");
            neg = i; continue;
        }
        if (xs[i].u.i < 0) die(vm, "reshape shape");
        sh[i] = (size_t)xs[i].u.i;
        rest *= sh[i];
    }
    if (neg >= 0) {
        if (rest == 0 || t->len % rest) die(vm, "reshape shape");
        sh[neg] = t->len / rest;
        rest *= sh[neg];
    }
    if (rest != t->len) die(vm, "reshape shape");
    if (!t->sv) {               /* liền -> view (dùng chung bộ nhớ) */
        ptrdiff_t st[TMAXDIM], rm[TMAXDIM];
        size_t off = ten_phys(t, st);
        ten_rowmajor(sh, n, rm);
        *r = ten_val(ten_mkview(t, off, n, sh, rm));
        return;
    }
    TTensor *o = ten_alloc(n, sh);
    ten_sync(t);
    if (t->len) memcpy(o->d, t->d, sizeof(double) * t->len);
    *r = ten_val(o);
}
static void m_ten_transpose(TVM *vm, TVal *a, int argc, TVal *r) { NARG(1); *r = ten_val(ten_transpose(a[0].u.ten)); }
static void m_ten_flatten(TVM *vm, TVal *a, int argc, TVal *r) {
    NARG(1);
    TTensor *o = ten_alloc1(a[0].u.ten->len);
    ten_sync(a[0].u.ten);
    if (o->len) memcpy(o->d, a[0].u.ten->d, sizeof(double) * o->len);
    *r = ten_val(o);
}
static void m_ten_tolist(TVM *vm, TVal *a, int argc, TVal *r) {
    NARG(1);
    ten_sync(a[0].u.ten);
    *r = ten_tolist_rec(a[0].u.ten, 0, 0);
}
static void m_ten_copy(TVM *vm, TVal *a, int argc, TVal *r) { NARG(1); *r = ten_val(ten_copy(a[0].u.ten)); }
static void m_ten_dot(TVM *vm, TVal *a, int argc, TVal *r) {
    NARG(2);
    if (a[1].t != T_TENSOR) die(vm, "matmul cần 2 tensor");
    *r = ten_matmul(vm, a[0].u.ten, a[1].u.ten);
}
static void m_ten_clip(TVM *vm, TVal *a, int argc, TVal *r) {
    NARG(3);
    int ok1 = 1, ok2 = 1;
    double lo = to_num(&a[1], &ok1), hi = to_num(&a[2], &ok2);
    if (!ok1 || !ok2 || a[1].t == T_BOOL || a[2].t == T_BOOL) die(vm, "tensor() numbers");
    const TTensor *t = a[0].u.ten;
    TTensor *o = ten_alloc(t->ndim, t->shape);
    ten_sync(t);
    for (size_t i = 0; i < t->len; i++) {
        double x = t->d[i];
        o->d[i] = x < lo ? lo : (x > hi ? hi : x);
    }
    *r = ten_val(o);
}
/* con trỏ thô tới dữ liệu row-major của tensor (đã ten_sync).
   Dùng cho FFI (vd. std/cublas.t đưa buffer vào CUDA). CẢNH BÁO UNSAFE:
   ghi qua con trỏ bỏ qua ten_wrote -> view theo bước có thể lỗi ver; chỉ đọc
   hoặc ghi khi không có view nào khác dùng chung. */
static void m_ten_data_ptr(TVM *vm, TVal *a, int argc, TVal *r) {
    NARG(1);
    TTensor *t = (TTensor*)a[0].u.ten;
    ten_sync(t);
    *r = mk_int((int64_t)(uintptr_t)t->d);
}
static void m_ten_softmax(TVM *vm, TVal *a, int argc, TVal *r) {
    NARG(1);
    const TTensor *t = a[0].u.ten;
    size_t n = t->shape[t->ndim - 1];
    TTensor *o = ten_alloc(t->ndim, t->shape);
    ten_sync(t);
    if (n == 0) { *r = ten_val(o); return; }
    for (size_t off = 0; off < t->len; off += n) {
        double m = t->d[off];
        for (size_t i = 1; i < n; i++) if (t->d[off + i] > m) m = t->d[off + i];
        double s = 0.0;
        for (size_t i = 0; i < n; i++) { o->d[off + i] = exp(t->d[off + i] - m); s += o->d[off + i]; }
        for (size_t i = 0; i < n; i++) o->d[off + i] = o->d[off + i] / s;
    }
    *r = ten_val(o);
}
/* ---------- A1: fused backward & chuẩn hóa (autograd) ----------
   Mỗi kernel làm 1-3 pass trên bộ nhớ gốc theo trục cuối, KHÔNG tạo tensor
   trung gian -> giảm băng thông bộ nhớ khi lan truyền ngược. */

static int ten_same_shape(const TTensor *x, const TTensor *y) {
    if (x->ndim != y->ndim) return 0;
    for (int i = 0; i < x->ndim; i++) if (x->shape[i] != y->shape[i]) return 0;
    return 1;
}
static double ten_eps_arg(TVM *vm, TVal *a, int argc, int idx, double dflt) {
    if (argc <= idx) return dflt;
    int ok = 1;
    double e = to_num(&a[idx], &ok);
    if (!ok || a[idx].t == T_BOOL) die(vm, "eps float");
    return e;
}
static void ten_shape_die(TVM *vm, const char *what) { die(vm, what); }

/* y = softmax(x): dx = y * (dy - Σ dy*y) theo trục cuối */
static void m_ten_softmax_bwd(TVM *vm, TVal *a, int argc, TVal *r) {
    NARG(2);
    const TTensor *y = a[0].u.ten, *dy = a[1].u.ten;
    if (!ten_same_shape(y, dy)) ten_shape_die(vm, "softmax_bwd shape");
    size_t n = y->shape[y->ndim - 1];
    TTensor *o = ten_alloc(y->ndim, y->shape);
    ten_sync(y); ten_sync(dy);
    if (!n) { *r = ten_val(o); return; }
    for (size_t off = 0; off < y->len; off += n) {
        double dot = 0.0;
        for (size_t i = 0; i < n; i++) dot += dy->d[off + i] * y->d[off + i];
        for (size_t i = 0; i < n; i++) o->d[off + i] = y->d[off + i] * (dy->d[off + i] - dot);
    }
    *r = ten_val(o);
}

/* gelu(x) = x*Φ(x) (chính xác qua erf); dx = dy * Φ'(x) */
static void m_ten_gelu_bwd(TVM *vm, TVal *a, int argc, TVal *r) {
    NARG(2);
    const TTensor *x = a[0].u.ten, *dy = a[1].u.ten;
    if (!ten_same_shape(x, dy)) ten_shape_die(vm, "gelu_bwd shape");
    TTensor *o = ten_alloc(x->ndim, x->shape);
    ten_sync(x); ten_sync(dy);
    for (size_t i = 0; i < x->len; i++) {
        double v = x->d[i];
        double cdf = 0.5 * (1.0 + erf(v * 0.7071067811865476));
        double pdf = exp(-0.5 * v * v) * 0.3989422804014327;   /* 1/sqrt(2π) */
        o->d[i] = dy->d[i] * (cdf + v * pdf);
    }
    *r = ten_val(o);
}

/* rmsnorm(x) = x / sqrt(mean(x²) + eps) theo trục cuối */
static void m_ten_rmsnorm(TVM *vm, TVal *a, int argc, TVal *r) {
    if (argc < 1 || argc > 2) die(vm, "rmsnorm([eps])");
    double eps = ten_eps_arg(vm, a, argc, 1, 1e-5);
    const TTensor *t = a[0].u.ten;
    size_t n = t->shape[t->ndim - 1];
    TTensor *o = ten_alloc(t->ndim, t->shape);
    ten_sync(t);
    if (!n) { *r = ten_val(o); return; }
    for (size_t off = 0; off < t->len; off += n) {
        double s2 = 0.0;
        for (size_t i = 0; i < n; i++) s2 += t->d[off + i] * t->d[off + i];
        double sc = 1.0 / sqrt(s2 / (double)n + eps);
        for (size_t i = 0; i < n; i++) o->d[off + i] = t->d[off + i] * sc;
    }
    *r = ten_val(o);
}

/* dx cho y = x/rms: dx = (dy - y*mean(dy*y)) / rms, tính trực tiếp từ x, dy */
static void m_ten_rmsnorm_bwd(TVM *vm, TVal *a, int argc, TVal *r) {
    if (argc < 2 || argc > 3) die(vm, "rmsnorm_bwd(dy[, eps])");
    double eps = ten_eps_arg(vm, a, argc, 2, 1e-5);
    const TTensor *x = a[0].u.ten, *dy = a[1].u.ten;
    if (!ten_same_shape(x, dy)) ten_shape_die(vm, "rmsnorm_bwd shape");
    size_t n = x->shape[x->ndim - 1];
    TTensor *o = ten_alloc(x->ndim, x->shape);
    ten_sync(x); ten_sync(dy);
    if (!n) { *r = ten_val(o); return; }
    for (size_t off = 0; off < x->len; off += n) {
        double s2 = 0.0, t = 0.0;
        for (size_t i = 0; i < n; i++) {
            double xv = x->d[off + i];
            s2 += xv * xv;
            t += dy->d[off + i] * xv;
        }
        double rms = sqrt(s2 / (double)n + eps);
        double m = (t / (double)n) / rms;              /* mean(dy*y), y = x/rms */
        for (size_t i = 0; i < n; i++)
            o->d[off + i] = (dy->d[off + i] - (x->d[off + i] / rms) * m) / rms;
    }
    *r = ten_val(o);
}

/* layernorm(x) = (x - mean) / sqrt(var + eps) theo trục cuối */
static void m_ten_layernorm(TVM *vm, TVal *a, int argc, TVal *r) {
    if (argc < 1 || argc > 2) die(vm, "layernorm([eps])");
    double eps = ten_eps_arg(vm, a, argc, 1, 1e-5);
    const TTensor *t = a[0].u.ten;
    size_t n = t->shape[t->ndim - 1];
    TTensor *o = ten_alloc(t->ndim, t->shape);
    ten_sync(t);
    if (!n) { *r = ten_val(o); return; }
    for (size_t off = 0; off < t->len; off += n) {
        double mu = 0.0;
        for (size_t i = 0; i < n; i++) mu += t->d[off + i];
        mu /= (double)n;
        double var = 0.0;
        for (size_t i = 0; i < n; i++) { double d = t->d[off + i] - mu; var += d * d; }
        double sc = 1.0 / sqrt(var / (double)n + eps);
        for (size_t i = 0; i < n; i++) o->d[off + i] = (t->d[off + i] - mu) * sc;
    }
    *r = ten_val(o);
}

/* dx cho layernorm: dx = (dy - mean(dy) - xhat*mean(dy*xhat)) / sigma */
static void m_ten_layernorm_bwd(TVM *vm, TVal *a, int argc, TVal *r) {
    if (argc < 2 || argc > 3) die(vm, "layernorm_bwd(dy[, eps])");
    double eps = ten_eps_arg(vm, a, argc, 2, 1e-5);
    const TTensor *x = a[0].u.ten, *dy = a[1].u.ten;
    if (!ten_same_shape(x, dy)) ten_shape_die(vm, "layernorm_bwd shape");
    size_t n = x->shape[x->ndim - 1];
    TTensor *o = ten_alloc(x->ndim, x->shape);
    ten_sync(x); ten_sync(dy);
    if (!n) { *r = ten_val(o); return; }
    for (size_t off = 0; off < x->len; off += n) {
        double mu = 0.0, md = 0.0;
        for (size_t i = 0; i < n; i++) { mu += x->d[off + i]; md += dy->d[off + i]; }
        mu /= (double)n; md /= (double)n;
        double var = 0.0;
        for (size_t i = 0; i < n; i++) { double d = x->d[off + i] - mu; var += d * d; }
        double sig = sqrt(var / (double)n + eps);
        double t = 0.0;
        for (size_t i = 0; i < n; i++) t += dy->d[off + i] * ((x->d[off + i] - mu) / sig);
        t /= (double)n;
        for (size_t i = 0; i < n; i++) {
            double xhat = (x->d[off + i] - mu) / sig;
            o->d[off + i] = (dy->d[off + i] - md - xhat * t) / sig;
        }
    }
    *r = ten_val(o);
}

/* SwiGLU: h = silu(gate)*up; trả [dgate, dup] (thứ tự khớp parents) */
static void m_ten_swiglu_bwd(TVM *vm, TVal *a, int argc, TVal *r) {
    NARG(3);
    const TTensor *g = a[0].u.ten, *dy = a[1].u.ten, *up = a[2].u.ten;
    if (!ten_same_shape(g, dy) || !ten_same_shape(g, up)) ten_shape_die(vm, "swiglu_bwd shape");
    TTensor *og = ten_alloc(g->ndim, g->shape);
    TTensor *ou = ten_alloc(up->ndim, up->shape);
    ten_sync(g); ten_sync(dy); ten_sync(up);
    for (size_t i = 0; i < g->len; i++) {
        double z = g->d[i];
        double s = 1.0 / (1.0 + exp(-z));
        double silu = z * s;
        double dsilu = s * (1.0 + z * (1.0 - s));
        og->d[i] = dy->d[i] * up->d[i] * dsilu;
        ou->d[i] = dy->d[i] * silu;
    }
    TList *l = list_new(2);
    list_push(l, ten_val(og));
    list_push(l, ten_val(ou));
    r->t = T_LIST;
    r->u.list = l;
}

/* conv2d NCHW: x.conv2d(w[, bias, stride, pad])
   Hỗ trợ 4D [N, Cin, H, W] * [Cout, Cin, kH, kW] -> [N, Cout, outH, outW]
   và 2D [H, W] * [kH, kW] -> [outH, outW]. */
static void m_ten_conv2d(TVM *vm, TVal *a, int argc, TVal *r) {
    if (argc < 2 || argc > 5 || a[0].t != T_TENSOR || a[1].t != T_TENSOR)
        die(vm, "conv2d(weight[, bias, stride, pad])");
    const TTensor *x = a[0].u.ten, *w = a[1].u.ten;
    const TTensor *b = NULL;
    if (argc >= 3 && a[2].t != T_NIL) {
        if (a[2].t != T_TENSOR) die(vm, "conv2d: bias phải là tensor hoặc nil");
        b = a[2].u.ten;
    }
    int64_t stride = (argc >= 4 && a[3].t == T_INT) ? a[3].u.i : 1;
    int64_t pad    = (argc >= 5 && a[4].t == T_INT) ? a[4].u.i : 0;
    if (stride <= 0 || pad < 0) die(vm, "conv2d: stride > 0, pad >= 0");

    int is2d = (x->ndim == 2 && w->ndim == 2);
    if (!is2d && (x->ndim != 4 || w->ndim != 4))
        die(vm, "conv2d: cần tensor 4D [N,C,H,W] hoặc 2D [H,W]");

    size_t N    = is2d ? 1 : x->shape[0];
    size_t Cin  = is2d ? 1 : x->shape[1];
    size_t H    = is2d ? x->shape[0] : x->shape[2];
    size_t W    = is2d ? x->shape[1] : x->shape[3];
    size_t Cout = is2d ? 1 : w->shape[0];
    size_t wCin = is2d ? 1 : w->shape[1];
    size_t kH   = is2d ? w->shape[0] : w->shape[2];
    size_t kW   = is2d ? w->shape[1] : w->shape[3];
    if (Cin != wCin) die(vm, "conv2d: Cin không khớp");
    if (b && (b->ndim != 1 || b->shape[0] != Cout)) die(vm, "conv2d: bias shape phải là [Cout]");
    int64_t oH_s = ((int64_t)H + 2 * pad - (int64_t)kH) / stride + 1;
    int64_t oW_s = ((int64_t)W + 2 * pad - (int64_t)kW) / stride + 1;
    if (oH_s <= 0 || oW_s <= 0) die(vm, "conv2d: kích thước đầu ra <= 0");
    size_t oH = (size_t)oH_s, oW = (size_t)oW_s;

    size_t osh[4];
    int ondim = is2d ? 2 : 4;
    if (is2d) { osh[0] = oH; osh[1] = oW; }
    else { osh[0] = N; osh[1] = Cout; osh[2] = oH; osh[3] = oW; }
    TTensor *out = ten_alloc(ondim, osh);
    ten_sync(x); ten_sync(w);
    if (b) ten_sync(b);

    for (size_t n = 0; n < N; n++) {
        for (size_t co = 0; co < Cout; co++) {
            double bv = b ? b->d[co] : 0.0;
            for (size_t oh = 0; oh < oH; oh++) {
                int64_t ih0 = (int64_t)oh * stride - pad;
                for (size_t ow = 0; ow < oW; ow++) {
                    int64_t iw0 = (int64_t)ow * stride - pad;
                    double acc = bv;
                    for (size_t ci = 0; ci < Cin; ci++) {
                        const double *xp = x->d + ((n * Cin + ci) * H) * W;
                        const double *wp = w->d + ((co * Cin + ci) * kH) * kW;
                        for (size_t kh = 0; kh < kH; kh++) {
                            int64_t ih = ih0 + (int64_t)kh;
                            if (ih < 0 || ih >= (int64_t)H) continue;
                            const double *xrow = xp + (size_t)ih * W;
                            const double *wrow = wp + kh * kW;
                            for (size_t kw = 0; kw < kW; kw++) {
                                int64_t iw = iw0 + (int64_t)kw;
                                if (iw >= 0 && iw < (int64_t)W)
                                    acc += xrow[iw] * wrow[kw];
                            }
                        }
                    }
                    out->d[((n * Cout + co) * oH + oh) * oW + ow] = acc;
                }
            }
        }
    }
    *r = ten_val(out);
}

/* conv2d_bwd: x.conv2d_bwd(w, dy[, stride, pad]) -> [dx, dw, db] */
static void m_ten_conv2d_bwd(TVM *vm, TVal *a, int argc, TVal *r) {
    if (argc < 3 || argc > 5 || a[0].t != T_TENSOR || a[1].t != T_TENSOR || a[2].t != T_TENSOR)
        die(vm, "conv2d_bwd(weight, dy[, stride, pad])");
    const TTensor *x = a[0].u.ten, *w = a[1].u.ten, *dy = a[2].u.ten;
    int64_t stride = (argc >= 4 && a[3].t == T_INT) ? a[3].u.i : 1;
    int64_t pad    = (argc >= 5 && a[4].t == T_INT) ? a[4].u.i : 0;
    if (x->ndim != 4 || w->ndim != 4 || dy->ndim != 4) die(vm, "conv2d_bwd: cần tensor 4D");
    size_t N = x->shape[0], Cin = x->shape[1], H = x->shape[2], W = x->shape[3];
    size_t Cout = w->shape[0], kH = w->shape[2], kW = w->shape[3];
    size_t oH = dy->shape[2], oW = dy->shape[3];
    if (w->shape[1] != Cin || dy->shape[0] != N || dy->shape[1] != Cout)
        die(vm, "conv2d_bwd: shape không khớp");

    size_t bsh[1] = { Cout };
    TTensor *dx = ten_alloc(4, x->shape);
    TTensor *dw = ten_alloc(4, w->shape);
    TTensor *db = ten_alloc(1, bsh);
    for (size_t i = 0; i < dx->len; i++) dx->d[i] = 0.0;
    for (size_t i = 0; i < dw->len; i++) dw->d[i] = 0.0;
    for (size_t i = 0; i < db->len; i++) db->d[i] = 0.0;
    ten_sync(x); ten_sync(w); ten_sync(dy);

    for (size_t n = 0; n < N; n++) {
        for (size_t co = 0; co < Cout; co++) {
            double bsum = 0.0;
            for (size_t oh = 0; oh < oH; oh++) {
                int64_t ih0 = (int64_t)oh * stride - pad;
                for (size_t ow = 0; ow < oW; ow++) {
                    int64_t iw0 = (int64_t)ow * stride - pad;
                    double g = dy->d[((n * Cout + co) * oH + oh) * oW + ow];
                    bsum += g;
                    for (size_t ci = 0; ci < Cin; ci++) {
                        double *dxp = dx->d + ((n * Cin + ci) * H) * W;
                        const double *xp = x->d + ((n * Cin + ci) * H) * W;
                        double *dwp = dw->d + ((co * Cin + ci) * kH) * kW;
                        const double *wp = w->d + ((co * Cin + ci) * kH) * kW;
                        for (size_t kh = 0; kh < kH; kh++) {
                            int64_t ih = ih0 + (int64_t)kh;
                            if (ih < 0 || ih >= (int64_t)H) continue;
                            for (size_t kw = 0; kw < kW; kw++) {
                                int64_t iw = iw0 + (int64_t)kw;
                                if (iw >= 0 && iw < (int64_t)W) {
                                    dxp[(size_t)ih * W + (size_t)iw] += g * wp[kh * kW + kw];
                                    dwp[kh * kW + kw] += g * xp[(size_t)ih * W + (size_t)iw];
                                }
                            }
                        }
                    }
                }
            }
            db->d[co] += bsum;
        }
    }
    TList *l = list_new(3);
    list_push(l, ten_val(dx));
    list_push(l, ten_val(dw));
    list_push(l, ten_val(db));
    r->t = T_LIST;
    r->u.list = l;
}

/* ---------- G14: Multi-Dtype Native Tensor (f64, f32, f16, bf16, i32, i8) ---------- */
static uint16_t ten_f64_to_f16(double val) {
    float f = (float)val;
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | (mant >> 13));
    } else if (exp == 0xFF - 127 + 15) {
        return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    } else if (exp > 30) {
        return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}
static double ten_f16_to_f64(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t x;
    if (exp == 0) {
        if (mant == 0) x = sign;
        else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            x = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &x, 4);
    return (double)f;
}
static uint16_t ten_f64_to_bf16(double val) {
    float f = (float)val;
    uint32_t x;
    memcpy(&x, &f, 4);
    if ((x & 0x7FFFFFFFu) <= 0x7F800000u) {
        uint32_t lsb = (x >> 16) & 1u;
        x += 0x7FFFu + lsb;
    }
    return (uint16_t)(x >> 16);
}
static double ten_bf16_to_f64(uint16_t h) {
    uint32_t x = ((uint32_t)h) << 16;
    float f;
    memcpy(&f, &x, 4);
    return (double)f;
}
static int ten_parse_dtype(TVM *vm, const char *s) {
    if (!strcmp(s, "float64") || !strcmp(s, "f64")) return TD_F64;
    if (!strcmp(s, "float32") || !strcmp(s, "f32")) return TD_F32;
    if (!strcmp(s, "float16") || !strcmp(s, "f16")) return TD_F16;
    if (!strcmp(s, "bfloat16") || !strcmp(s, "bf16")) return TD_BF16;
    if (!strcmp(s, "int32") || !strcmp(s, "i32")) return TD_I32;
    if (!strcmp(s, "int8") || !strcmp(s, "i8")) return TD_I8;
    die(vm, "unknown tensor dtype");
    return TD_F64;
}
static const char *ten_dtype_name(int dt) {
    switch (dt) {
    case TD_F32:  return "float32";
    case TD_F16:  return "float16";
    case TD_BF16: return "bfloat16";
    case TD_I32:  return "int32";
    case TD_I8:   return "int8";
    default:      return "float64";
    }
}
static size_t ten_dtype_itemsize(int dt) {
    switch (dt) {
    case TD_F32:  return 4;
    case TD_F16:  return 2;
    case TD_BF16: return 2;
    case TD_I32:  return 4;
    case TD_I8:   return 1;
    default:      return 8;
    }
}
static void ten_pack_dtype(TTensor *t, int dt) {
    size_t n = t->len;
    free(t->raw);
    t->raw = NULL;
    t->dtype = dt;
    if (dt == TD_F64) return;
    size_t isz = ten_dtype_itemsize(dt);
    t->raw = malloc((n ? n : 1) * isz);
    if (!t->raw) exit(1);
    if (dt == TD_F32) {
        float *p = (float*)t->raw;
        for (size_t i = 0; i < n; i++) {
            float v = (float)t->d[i];
            p[i] = v;
            t->d[i] = (double)v;
        }
    } else if (dt == TD_F16) {
        uint16_t *p = (uint16_t*)t->raw;
        for (size_t i = 0; i < n; i++) {
            uint16_t h = ten_f64_to_f16(t->d[i]);
            p[i] = h;
            t->d[i] = ten_f16_to_f64(h);
        }
    } else if (dt == TD_BF16) {
        uint16_t *p = (uint16_t*)t->raw;
        for (size_t i = 0; i < n; i++) {
            uint16_t h = ten_f64_to_bf16(t->d[i]);
            p[i] = h;
            t->d[i] = ten_bf16_to_f64(h);
        }
    } else if (dt == TD_I32) {
        int32_t *p = (int32_t*)t->raw;
        for (size_t i = 0; i < n; i++) {
            int32_t v = (int32_t)t->d[i];
            p[i] = v;
            t->d[i] = (double)v;
        }
    } else if (dt == TD_I8) {
        int8_t *p = (int8_t*)t->raw;
        for (size_t i = 0; i < n; i++) {
            double x = t->d[i];
            int32_t iv = (int32_t)(x < 0 ? x - 0.5 : x + 0.5);
            if (iv < -128) iv = -128;
            if (iv > 127) iv = 127;
            p[i] = (int8_t)iv;
            t->d[i] = (double)p[i];
        }
    }
}
static void m_ten_to(TVM *vm, TVal *a, int argc, TVal *r) {
    NARG(2);
    if (a[1].t != T_STR) die(vm, "to(dtype str)");
    int dt = ten_parse_dtype(vm, a[1].u.str.s);
    TTensor *t = ten_copy(a[0].u.ten);
    ten_pack_dtype(t, dt);
    *r = ten_val(t);
}
static void m_ten_raw_ptr(TVM *vm, TVal *a, int argc, TVal *r) {
    NARG(1); (void)vm;
    TTensor *t = a[0].u.ten;
    ten_sync(t);
    TTensor *own = ten_owner(t);
    void *ptr = own->raw ? (void*)((char*)own->raw + t->off * ten_dtype_itemsize(own->dtype)) : (void*)t->d;
    *r = mk_int((int64_t)(intptr_t)ptr);
}

static void ten_cmp_m(TVM *vm, TVal *a, int argc, TVal *r, int op) {
    NARG(2);
    if (a[1].t != T_TENSOR && a[1].t != T_INT && a[1].t != T_FLOAT) die(vm, "bad tensor op");
    *r = ten_val(ten_binop(vm, op, &a[0], &a[1]));
}
static void m_ten_eq(TVM *vm, TVal *a, int argc, TVal *r) { ten_cmp_m(vm, a, argc, r, TOP_EQ); }
static void m_ten_ne(TVM *vm, TVal *a, int argc, TVal *r) { ten_cmp_m(vm, a, argc, r, TOP_NE); }
static void m_ten_item(TVM *vm, TVal *a, int argc, TVal *r) {
    NARG(1);
    if (a[0].u.ten->len != 1) die(vm, "item() cần tensor 1 phần tử");
    ten_sync(a[0].u.ten);
    *r = mk_float(a[0].u.ten->d[0]);
}

static TNativeFn tensor_method(const char *nb) {
    static const struct { const char *n; TNativeFn f; } tb[] = {
        {"sum", m_ten_sum}, {"mean", m_ten_mean}, {"max", m_ten_max}, {"min", m_ten_min},
        {"argmax", m_ten_argmax}, {"argmin", m_ten_argmin},
        {"exp", m_ten_exp}, {"log", m_ten_log}, {"sqrt", m_ten_sqrt}, {"tanh", m_ten_tanh},
        {"sin", m_ten_sin}, {"cos", m_ten_cos}, {"abs", m_ten_abs}, {"relu", m_ten_relu},
        {"sigmoid", m_ten_sigmoid}, {"floor", m_ten_floor}, {"ceil", m_ten_ceil},
        {"reshape", m_ten_reshape}, {"transpose", m_ten_transpose}, {"flatten", m_ten_flatten},
        {"tolist", m_ten_tolist}, {"copy", m_ten_copy}, {"dot", m_ten_dot}, {"clip", m_ten_clip},
        {"softmax", m_ten_softmax}, {"item", m_ten_item}, {"eq", m_ten_eq}, {"ne", m_ten_ne},
        {"data_ptr", m_ten_data_ptr}, {"raw_ptr", m_ten_raw_ptr},
        {"to", m_ten_to}, {"astype", m_ten_to},
        {"gelu", m_ten_gelu}, {"gelu_bwd", m_ten_gelu_bwd},
        {"rmsnorm", m_ten_rmsnorm}, {"rmsnorm_bwd", m_ten_rmsnorm_bwd},
        {"layernorm", m_ten_layernorm}, {"layernorm_bwd", m_ten_layernorm_bwd},
        {"softmax_bwd", m_ten_softmax_bwd}, {"swiglu_bwd", m_ten_swiglu_bwd},
        {"conv2d", m_ten_conv2d}, {"conv2d_bwd", m_ten_conv2d_bwd},
    };
    for (size_t i = 0; i < sizeof(tb) / sizeof(tb[0]); i++) if (!strcmp(nb, tb[i].n)) return tb[i].f;
    return NULL;
}
static size_t tensor_len0(const TTensor *t) { return ten_len0(t); }
/* thuộc tính không phải method: shape, ndim, size, T, dtype, itemsize, nbytes */
static TVal tensor_prop(TVM *vm, TTensor *t, const char *nb, int *ok) {
    TVal r; r.t = T_NIL;
    (void)vm;
    *ok = 1;
    if (!strcmp(nb, "shape")) {
        TList *l = list_new((size_t)t->ndim);
        for (int i = 0; i < t->ndim; i++) list_push(l, mk_int((int64_t)t->shape[i]));
        r.t = T_LIST; r.u.list = l;
        return r;
    }
    if (!strcmp(nb, "ndim")) return mk_int(t->ndim);
    if (!strcmp(nb, "size")) return mk_int((int64_t)t->len);
    if (!strcmp(nb, "T")) return ten_val(ten_transpose(t));
    if (!strcmp(nb, "dtype")) return mk_str(ten_dtype_name(t->dtype));
    if (!strcmp(nb, "itemsize")) return mk_int((int64_t)ten_dtype_itemsize(t->dtype));
    if (!strcmp(nb, "nbytes")) return mk_int((int64_t)(t->len * ten_dtype_itemsize(t->dtype)));
    *ok = 0;
    return r;
}

/* ---------- builtin mềm: tạo tensor + toán học ---------- */
static void n_zeros(TVM *vm, TVal *a, int argc, TVal *r) {
    size_t sh[TMAXDIM];
    NMIN(1); NMAX(2);
    int nd = ten_shape_arg(vm, &a[0], sh, "zeros");
    TTensor *t = ten_alloc(nd, sh);
    for (size_t i = 0; i < t->len; i++) t->d[i] = 0.0;
    if (argc == 2 && a[1].t == T_STR) ten_pack_dtype(t, ten_parse_dtype(vm, a[1].u.str.s));
    *r = ten_val(t);
}
static void n_ones(TVM *vm, TVal *a, int argc, TVal *r) {
    size_t sh[TMAXDIM];
    NMIN(1); NMAX(2);
    int nd = ten_shape_arg(vm, &a[0], sh, "ones");
    TTensor *t = ten_alloc(nd, sh);
    for (size_t i = 0; i < t->len; i++) t->d[i] = 1.0;
    if (argc == 2 && a[1].t == T_STR) ten_pack_dtype(t, ten_parse_dtype(vm, a[1].u.str.s));
    *r = ten_val(t);
}
static void n_full(TVM *vm, TVal *a, int argc, TVal *r) {
    size_t sh[TMAXDIM];
    int ok = 1;
    NMIN(2); NMAX(3);
    int nd = ten_shape_arg(vm, &a[0], sh, "full");
    double v = to_num(&a[1], &ok);
    if (!ok || a[1].t == T_BOOL) die(vm, "tensor() numbers");
    TTensor *t = ten_alloc(nd, sh);
    for (size_t i = 0; i < t->len; i++) t->d[i] = v;
    if (argc == 3 && a[2].t == T_STR) ten_pack_dtype(t, ten_parse_dtype(vm, a[2].u.str.s));
    *r = ten_val(t);
}
static void n_arange(TVM *vm, TVal *a, int argc, TVal *r) {
    double x[3];
    if (argc < 1 || argc > 3) die(vm, "arange(n) / arange(a, b[, step])");
    for (int i = 0; i < argc; i++) {
        int ok = 1;
        x[i] = to_num(&a[i], &ok);
        if (!ok || a[i].t == T_BOOL) die(vm, "tensor() numbers");
    }
    double lo = argc == 1 ? 0.0 : x[0], hi = argc == 1 ? x[0] : x[1], st = argc == 3 ? x[2] : 1.0;
    if (st == 0) die(vm, "arange step 0");
    double nn = ceil((hi - lo) / st);
    size_t n = nn > 0 ? (size_t)nn : 0;
    TTensor *t = ten_alloc1(n);
    for (size_t i = 0; i < n; i++) t->d[i] = lo + (double)i * st;
    *r = ten_val(t);
}
static void n_eye(TVM *vm, TVal *a, int argc, TVal *r) {
    NARG(1);
    if (a[0].t != T_INT || a[0].u.i < 0) die(vm, "eye(n)");
    size_t n = (size_t)a[0].u.i, sh[2] = {n, n};
    TTensor *t = ten_alloc(2, sh);
    for (size_t i = 0; i < n * n; i++) t->d[i] = 0.0;
    for (size_t i = 0; i < n; i++) t->d[i * n + i] = 1.0;
    *r = ten_val(t);
}
static void n_rand(TVM *vm, TVal *a, int argc, TVal *r) {
    size_t sh[TMAXDIM];
    NARG(1);
    int nd = ten_shape_arg(vm, &a[0], sh, "rand");
    TTensor *t = ten_alloc(nd, sh);
    for (size_t i = 0; i < t->len; i++) t->d[i] = rng_unif();
    *r = ten_val(t);
}
static void n_randn(TVM *vm, TVal *a, int argc, TVal *r) {
    size_t sh[TMAXDIM];
    NARG(1);
    int nd = ten_shape_arg(vm, &a[0], sh, "randn");
    TTensor *t = ten_alloc(nd, sh);
    for (size_t i = 0; i < t->len; i++) t->d[i] = rng_gauss();
    *r = ten_val(t);
}
static void n_seed(TVM *vm, TVal *a, int argc, TVal *r) {
    NARG(1);
    if (a[0].t != T_INT) die(vm, "seed(int)");
    rng_state = (uint64_t)a[0].u.i;
    r->t = T_NIL;
}
/* toán học: số -> float (inf/nan như C); tensor -> từng phần tử */
static void math1(TVM *vm, TVal *a, int argc, TVal *r, int k, const char *who) {
    char eb[48];
    if (argc != 1) { snprintf(eb, sizeof(eb), "%s(x)", who); die(vm, eb); }
    if (a[0].t == T_TENSOR) { *r = ten_val(ten_unary(a[0].u.ten, k)); return; }
    if (a[0].t != T_INT && a[0].t != T_FLOAT) { snprintf(eb, sizeof(eb), "%s() number", who); die(vm, eb); }
    {
        double x = a[0].t == T_INT ? (double)a[0].u.i : a[0].u.f;
        if (k == U_FLOOR || k == U_CEIL) {
            if (a[0].t == T_INT) { *r = a[0]; return; }
            if (x != x || x == HUGE_VAL || x == -HUGE_VAL) { snprintf(eb, sizeof(eb), "%s() finite", who); die(vm, eb); }
            *r = mk_int((int64_t)un_apply(k, x));
            return;
        }
        *r = mk_float(un_apply(k, x));
    }
}
#define MATHN(name, k, s) static void name(TVM *vm, TVal *a, int argc, TVal *r) { math1(vm, a, argc, r, k, s); }
MATHN(n_sqrt, U_SQRT, "sqrt")
MATHN(n_exp, U_EXP, "exp")
MATHN(n_log, U_LOG, "log")
MATHN(n_sin, U_SIN, "sin")
MATHN(n_cos, U_COS, "cos")
MATHN(n_tanh, U_TANH, "tanh")
MATHN(n_floor, U_FLOOR, "floor")
MATHN(n_ceil, U_CEIL, "ceil")
