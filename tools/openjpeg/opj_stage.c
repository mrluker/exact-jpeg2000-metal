/* Per-stage timing of OpenJPEG 2.5.4 decodes (timed build from make_timed.py).
 * usage: opj_stage <threads> <reps> <file> [<file> ...]
 * Per file, one JSON line: medians over <reps> runs (after one warm-up) of the whole decode
 * (stream open, header, decode, end) and of the stages header, T2, T1, DWT, MCT, DC shift; "other" is
 * total minus their sum (tile headers, allocation, copy into the output image, stream setup).
 * The file is read from memory (opj_stream over a buffer), so disk time is not counted. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "openjpeg.h"

void opj_prof_get(double out[5]);
void opj_prof_reset(void);

typedef struct { const unsigned char *p; size_t n, off; } mem_t;
static OPJ_SIZE_T rd(void *buf, OPJ_SIZE_T n, void *u) {
    mem_t *m = u; if (m->off >= m->n) return (OPJ_SIZE_T)-1;
    if (n > m->n - m->off) n = m->n - m->off;
    memcpy(buf, m->p + m->off, n); m->off += n; return n;
}
static OPJ_OFF_T sk(OPJ_OFF_T n, void *u) {
    mem_t *m = u; if (n < 0) return -1;
    if ((size_t)n > m->n - m->off) n = (OPJ_OFF_T)(m->n - m->off);
    m->off += (size_t)n; return n;
}
static OPJ_BOOL st(OPJ_OFF_T n, void *u) {
    mem_t *m = u; if (n < 0 || (size_t)n > m->n) return OPJ_FALSE; m->off = (size_t)n; return OPJ_TRUE;
}
static double now(void) { return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9; }
static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y);
}
static double med(double *v, int n) {
    double t[256]; memcpy(t, v, sizeof(double) * n); qsort(t, n, sizeof(double), cmpd);
    return n % 2 ? t[n / 2] : 0.5 * (t[n / 2 - 1] + t[n / 2]);
}
static void quiet(const char *msg, void *u) { (void)msg; (void)u; }

/* one decode; returns 0 on success; fills times[0]=total, [1]=header, [2..6]=stages */
static int decode_once(const unsigned char *buf, size_t n, int threads, double *times, long long *pixels) {
    mem_t m = { buf, n, 0 };
    OPJ_CODEC_FORMAT fmt = (n >= 12 && memcmp(buf, "\0\0\0\x0cjP  ", 8) == 0) ? OPJ_CODEC_JP2 : OPJ_CODEC_J2K;
    double t0 = now(), th, s[5];
    opj_prof_reset();
    opj_stream_t *stream = opj_stream_create(1 << 20, OPJ_TRUE);
    opj_stream_set_user_data(stream, &m, NULL);
    opj_stream_set_user_data_length(stream, n);
    opj_stream_set_read_function(stream, rd);
    opj_stream_set_skip_function(stream, sk);
    opj_stream_set_seek_function(stream, st);
    opj_codec_t *c = opj_create_decompress(fmt);
    opj_set_error_handler(c, quiet, NULL); opj_set_warning_handler(c, quiet, NULL); opj_set_info_handler(c, quiet, NULL);
    opj_dparameters_t par; opj_set_default_decoder_parameters(&par);
    opj_image_t *img = NULL;
    int ok = opj_setup_decoder(c, &par) && opj_codec_set_threads(c, threads);
    ok = ok && opj_read_header(stream, c, &img);
    th = now();
    ok = ok && opj_decode(c, stream, img) && opj_end_decompress(c, stream);
    double t1 = now();
    opj_prof_get(s);
    if (ok && pixels) {
        long long px = 0; for (OPJ_UINT32 i = 0; i < img->numcomps; ++i) px += (long long)img->comps[i].w * img->comps[i].h;
        *pixels = px;
    }
    opj_image_destroy(img); opj_destroy_codec(c); opj_stream_destroy(stream);
    times[0] = t1 - t0; times[1] = th - t0;
    for (int i = 0; i < 5; ++i) times[2 + i] = s[i];
    return ok ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: opj_stage <threads> <reps> <file>...\n"); return 2; }
    int threads = atoi(argv[1]), reps = atoi(argv[2]);
    if (reps < 1 || reps > 256) return 2;
    for (int f = 3; f < argc; ++f) {
        FILE *fp = fopen(argv[f], "rb"); if (!fp) { printf("{\"file\":\"%s\",\"error\":\"open\"}\n", argv[f]); continue; }
        fseek(fp, 0, SEEK_END); long n = ftell(fp); fseek(fp, 0, SEEK_SET);
        unsigned char *buf = malloc((size_t)n); if (fread(buf, 1, (size_t)n, fp) != (size_t)n) n = 0; fclose(fp);
        double t[7], all[7][256]; long long px = 0; int bad = decode_once(buf, (size_t)n, threads, t, &px);
        for (int r = 0; r < reps && !bad; ++r) {
            bad = decode_once(buf, (size_t)n, threads, t, NULL);
            for (int k = 0; k < 7; ++k) all[k][r] = t[k];
        }
        if (bad) { printf("{\"file\":\"%s\",\"error\":\"decode\"}\n", argv[f]); free(buf); continue; }
        double m[7]; for (int k = 0; k < 7; ++k) m[k] = med(all[k], reps) * 1e3;
        double other = m[0] - (m[1] + m[2] + m[3] + m[4] + m[5] + m[6]);
        printf("{\"file\":\"%s\",\"bytes\":%ld,\"samples\":%lld,\"threads\":%d,\"reps\":%d,\"ms\":{\"total\":%.3f,"
               "\"header\":%.3f,\"t2\":%.3f,\"t1\":%.3f,\"dwt\":%.3f,\"mct\":%.3f,\"dc_shift\":%.3f,\"other\":%.3f}}\n",
               argv[f], n, px, threads, reps, m[0], m[1], m[2], m[3], m[4], m[5], m[6], other);
        fflush(stdout); free(buf);
    }
    return 0;
}
