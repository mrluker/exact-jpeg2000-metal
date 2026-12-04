/* Decode one file with OpenJPEG as the package's CPU route calls it (read_header, decode, end_decompress; one
 * thread, default parameters), for an AddressSanitizer build of OpenJPEG 2.5.4 (bench/tlm_overflow_check.py):
 *   clang -std=gnu99 -g -O1 -fsanitize=address -fno-omit-frame-pointer -ffp-contract=off -DMUTEX_pthread \
 *     -I<build>/gen -I<openjpeg>/src/lib/openjp2 -o asan_driver asan_driver.c <the library's .c files> -lm
 * (the .c files: tools/openjpeg/build.sh's LIB list). Prints "decode ok" or "decode failed". */
#include <stdio.h>
#include "openjpeg.h"
static void quiet(const char *m, void *d) { (void)m; (void)d; }
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 2;
    unsigned char h[2] = {0, 0};
    size_t got = fread(h, 1, 2, f);
    fclose(f);
    int j2k = got == 2 && h[0] == 0xff && h[1] == 0x4f;
    opj_codec_t *c = opj_create_decompress(j2k ? OPJ_CODEC_J2K : OPJ_CODEC_JP2);
    opj_set_error_handler(c, quiet, NULL);
    opj_set_warning_handler(c, quiet, NULL);
    opj_dparameters_t p;
    opj_set_default_decoder_parameters(&p);
    opj_setup_decoder(c, &p);
    opj_stream_t *s = opj_stream_create_default_file_stream(argv[1], 1);
    opj_image_t *im = NULL;
    int ok = opj_read_header(s, c, &im) && opj_decode(c, s, im) && opj_end_decompress(c, s);
    printf("decode %s\n", ok ? "ok" : "failed");
    opj_image_destroy(im);
    opj_stream_destroy(s);
    opj_destroy_codec(c);
    return 0;
}
