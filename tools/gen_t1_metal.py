"""Generate shaders/t1_port.h: OpenJPEG 2.5.4's Tier-1 decoder (EBCOT passes + MQ decoder), ported to Metal.

python -I tools/gen_t1_metal.py <openjpeg-2.5.4 source root> <output .h>

This is exact-gpu-jpeg2000's tools/gen_t1_cuda.py with one more step at the end (to_metal, below): the same
extraction and the same mechanical changes give the CUDA text, which is then turned into the Metal Shading Language
by changes of spelling only (address spaces on every pointer, the tables in the constant address space, inline
attributes). The CUDA generator's description follows; where it says "shared memory" for the tables, the Metal
port reads them from the constant address space instead (the same contents).

OpenJPEG is BSD 2-clause: see licenses/OpenJPEG-LICENSE.txt and licenses/OpenJPEG-file-notices.txt; the generated
file carries the notices of the files it is made from.

The decoding functions are copied from t1.c, t1.h, t1_luts.h, mqc.c and mqc_inl.h of OpenJPEG 2.5.4 with
only these mechanical changes, so that the arithmetic and the control flow are the reference's own:

- functions become __device__ (INLINE -> __forceinline__), `register` is dropped (removed in C++17);
- the MQ state table and the context array use indices instead of pointers (state = mqc_states[index]),
  so `(*curctx)->qeval` becomes `MQS(*curctx).qeval` and `*curctx = (*curctx)->nmps` becomes
  `*curctx = MQS(*curctx).nmps`; this changes no value;
- the lookup tables become __device__ arrays (g_*), which the kernel copies to shared memory (s_*) at its start;
  the passes read the shared copies; every function is force-inlined so the decoder state stays in registers;
- encoder-only code, the HT decoder and the event/mutex plumbing are left out;
- the data and flags pointers become lane-interleaved pointer types (FLAGP, DATAP: _kernels.cu), so that a
  warp's 32 code-blocks share coalesced memory transactions; indexing and arithmetic are unchanged.

Two structural changes keep the kernels small (step 5, 2026-11-29). On the GPU the code size, not the
arithmetic, limits Tier-1: many warps run different parts of the passes at once, and the instruction cache
thrashes. Neither change alters a step, its inputs or the order of the steps. The port has both forms: kernels
compiled with T1_OPENJPEG_COPIES (the shared-memory ones: one thread per block, few warps, no cache contention,
where OpenJPEG's own form is measured faster) use OpenJPEG's, the others the compact one:

- OpenJPEG's 64x64 copies of the three MQ passes (the same macro with w = h = 64 and stride 66 as constants)
  are not used; every code-block runs the generic copy (w, h and the stride read from t1). The dispatchers
  keep only their generic branch.
- in the MQ passes' column loops, the four unrolled step calls of a stripe column (ci = 0, 1, 2, 3; vsc only for
  ci = 0) become a loop over ci with the same arguments; in the cleanup pass, the run-length switch (case r
  falls through to 3, the first step "partial") becomes a loop from ci = runlen with partial = (ci == runlen).

In every kernel the MQ renormalisation (opj_mqc_renormd_macro, with its byte input) is one non-inlined function
whose body is OpenJPEG's macro, instead of a copy at each of the decoder's many inlined sites (step 5: 3-8% faster
from 4 MP up, the same at 1 MP; bench/results/HISTORY.md, step 5).

The per-code-block driver (opj_t1_decode_cblk) is rewritten by hand in _kernels.cu around these functions,
following t1.c line by line (see the comments there).
"""
import re
import sys

src, out = sys.argv[1], sys.argv[2]
L = f"{src}/src/lib/openjp2"


def lines(name):
    with open(f"{L}/{name}", encoding="latin-1") as f:
        return f.read().split("\n")


t1 = lines("t1.c")
t1h = lines("t1.h")
luts = "\n".join(lines("t1_luts.h"))
mqc_c = "\n".join(lines("mqc.c"))
mqc_inl = lines("mqc_inl.h")


def block(src_lines, start_pat, end_pat=None, end_line=None):
    """Lines from the first matching start_pat up to and including the first end_pat line after it."""
    for i, s in enumerate(src_lines):
        if re.match(start_pat, s):
            break
    else:
        raise SystemExit(f"not found: {start_pat}")
    j = i
    while True:
        if end_pat and re.match(end_pat, src_lines[j]) and j > i:
            return src_lines[i:j + 1]
        j += 1


def func(name):
    """A whole C function (static or not) by name: from its signature to the closing brace at column 0."""
    for i, s in enumerate(t1):
        if re.match(rf"^(static\s+)?(INLINE\s+)?\w+\s*\**\s*{re.escape(name)}\(", s):
            break
    else:
        raise SystemExit(f"function not found: {name}")
    # the definition is the occurrence followed by a body, not a prototype
    j = i
    while not t1[j].rstrip().endswith(")") and not t1[j].rstrip().endswith("{"):
        j += 1
    if t1[j].rstrip().endswith(";"):
        raise SystemExit("prototype")
    k = j
    while t1[k] != "}":
        k += 1
    body = t1[i:k + 1]
    if any(x.rstrip().endswith(");") for x in body[:1]):
        raise SystemExit(f"{name}: got a prototype")
    return body


def find_def(name):
    """The definition (not the prototype) of a function in t1.c."""
    idx = [i for i, s in enumerate(t1) if re.match(rf"^(static\s+)?(INLINE\s+)?[\w ]+\**\s*{re.escape(name)}\(", s)]
    for i in idx:
        j = i
        while ";" not in t1[j] and "{" not in t1[j]:
            j += 1
        if "{" in t1[j] or (j + 1 < len(t1) and t1[j + 1].startswith("{")):
            k = j
            while t1[k] != "}":
                k += 1
            return t1[i:k + 1]
    raise SystemExit(f"definition not found: {name}")


def macro(name):
    for i, s in enumerate(t1):
        if s.startswith(f"#define {name}"):
            j = i
            while t1[j].rstrip().endswith("\\"):
                j += 1
            return t1[i:j + 1]
    raise SystemExit(f"macro not found: {name}")


parts = []
parts.append("/* ---- from OpenJPEG 2.5.4 t1.h: flag bits and context numbers ---- */")
for s in t1h:
    if s.startswith("#define T1_") and "T1_NMSEDEC" not in s:
        parts.append(s)

parts.append("\n/* ---- from t1_luts.h (decoder tables) ---- */")
for name in ("lut_ctxno_zc", "lut_ctxno_sc", "lut_spb"):
    m = re.search(rf"static const OPJ_BYTE {name}\[[^\]]*\] = \{{.*?\}};", luts, re.S)
    parts.append(m.group(0).replace("static const OPJ_BYTE", "__device__ const OPJ_BYTE").replace(name, "g_" + name, 1))

parts.append("\n/* ---- from mqc.c: the MQ coder states, as indices (nmps, nlps) instead of pointers ---- */")
m = re.search(r"static const opj_mqc_state_t mqc_states\[47 \* 2\] = \{(.*?)\};", mqc_c, re.S)
rows = re.findall(r"\{(0x[0-9a-fA-F]+),\s*(\d),\s*&mqc_states\[(\d+)\],\s*&mqc_states\[(\d+)\]\}", m.group(1))
assert len(rows) == 94, len(rows)
parts.append("typedef struct { OPJ_UINT32 qeval; OPJ_UINT32 mps; OPJ_BYTE nmps; OPJ_BYTE nlps; } opj_mqc_state_t;")
parts.append("__device__ const opj_mqc_state_t g_mqc_states[94] = {\n" +
             ",\n".join(f"    {{{q}, {mp}, {a}, {b}}}" for q, mp, a, b in rows) + "\n};")
parts.append("// Metal: the passes read the tables in the constant address space (the CUDA port copies them to shared memory)")
parts.append("#define MQS(i) (g_mqc_states[(i)])")
parts.append("#define s_lut_ctxno_zc g_lut_ctxno_zc")
parts.append("#define s_lut_ctxno_sc g_lut_ctxno_sc")
parts.append("#define s_lut_spb g_lut_spb")

parts.append("\n/* ---- from mqc_inl.h: decoder macros ---- */")
txt = "\n".join(mqc_inl)
for name in ("opj_mqc_mpsexchange_macro", "opj_mqc_lpsexchange_macro", "opj_mqc_bytein_macro",
             "opj_mqc_renormd_macro", "opj_mqc_decode_macro", "DOWNLOAD_MQC_VARIABLES", "UPLOAD_MQC_VARIABLES"):
    mm = re.search(rf"#define {name}\b.*?(?<!\\)\n(?=\S|\n)", txt + "\n", re.S)
    parts.append(mm.group(0).rstrip())
m = re.search(r"static INLINE OPJ_UINT32 opj_mqc_raw_decode\(opj_mqc_t \*mqc\)\n\{.*?\n\}", txt, re.S)
parts.append(m.group(0))
parts.append("""/* (not in OpenJPEG) the renormalisation as one non-inlined function, so that the kernel holds one copy of it
   instead of one per decode site (the instruction cache: see the generator). Its body is OpenJPEG's macro above,
   on a local copy of the two stream fields it uses; values go in and out by value. */
typedef struct { const OPJ_BYTE *bp; OPJ_UINT32 end_of_byte_stream_counter; } ej_mqc_stream_t;
typedef struct { const OPJ_BYTE *bp_; OPJ_UINT32 a_, c_, ct_, eobs_; } ej_mqc_renorm_t;
static __device__ __noinline__ ej_mqc_renorm_t ej_mqc_renormd(const OPJ_BYTE *bp, OPJ_UINT32 a, OPJ_UINT32 c,
                                                             OPJ_UINT32 ct, OPJ_UINT32 eobs)
{
    ej_mqc_stream_t s;
    ej_mqc_stream_t *mqc = &s;
    s.bp = bp;
    s.end_of_byte_stream_counter = eobs;
    opj_mqc_renormd_macro(mqc, a, c, ct);
    ej_mqc_renorm_t r;
    r.bp_ = s.bp; r.a_ = a; r.c_ = c; r.ct_ = ct; r.eobs_ = s.end_of_byte_stream_counter;
    return r;
}
#undef opj_mqc_renormd_macro
#define opj_mqc_renormd_macro(mqc, a, c, ct) \\
{ \\
    const ej_mqc_renorm_t r_ = ej_mqc_renormd((mqc)->bp, (a), (c), (ct), (mqc)->end_of_byte_stream_counter); \\
    (mqc)->bp = r_.bp_; (a) = r_.a_; (c) = r_.c_; (ct) = r_.ct_; (mqc)->end_of_byte_stream_counter = r_.eobs_; \\
}""")
parts.append("#define opj_mqc_decode(d, mqc) opj_mqc_decode_macro(d, mqc, mqc->curctx, mqc->a, mqc->c, mqc->ct)")
parts.append("#define opj_mqc_setcurctx(mqc, ctxno) (mqc)->curctx = &(mqc)->ctxs[(OPJ_UINT32)(ctxno)]")

parts.append("\n/* ---- from t1.c: macros and helpers ---- */")
for name in ("T1_FLAGS", "opj_t1_setcurctx", "opj_smr_abs", "opj_smr_sign", "opj_to_smr"):
    parts += macro(name)
for f in ("opj_t1_getctxno_zc", "opj_t1_getctxtno_sc_or_spb_index", "opj_t1_getctxno_sc", "opj_t1_getctxno_mag",
          "opj_t1_getspb"):
    parts += find_def(f)
parts += macro("opj_t1_update_flags_macro")
parts += find_def("opj_t1_update_flags")

parts.append("\n/* ---- from t1.c: significance propagation pass ---- */")
parts += find_def("opj_t1_dec_sigpass_step_raw")
parts += macro("opj_t1_dec_sigpass_step_mqc_macro")
parts += find_def("opj_t1_dec_sigpass_step_mqc")
parts += find_def("opj_t1_dec_sigpass_raw")
parts += macro("opj_t1_dec_sigpass_mqc_internal")
for f in ("opj_t1_dec_sigpass_mqc_64x64_novsc", "opj_t1_dec_sigpass_mqc_64x64_vsc",
          "opj_t1_dec_sigpass_mqc_generic_novsc", "opj_t1_dec_sigpass_mqc_generic_vsc", "opj_t1_dec_sigpass_mqc"):
    parts += find_def(f)

parts.append("\n/* ---- from t1.c: magnitude refinement pass ---- */")
parts += find_def("opj_t1_dec_refpass_step_raw")
parts += macro("opj_t1_dec_refpass_step_mqc_macro")
parts += find_def("opj_t1_dec_refpass_step_mqc")
parts += find_def("opj_t1_dec_refpass_raw")
parts += macro("opj_t1_dec_refpass_mqc_internal")
for f in ("opj_t1_dec_refpass_mqc_64x64", "opj_t1_dec_refpass_mqc_generic", "opj_t1_dec_refpass_mqc"):
    parts += find_def(f)

parts.append("\n/* ---- from t1.c: cleanup pass ---- */")
parts += macro("opj_t1_dec_clnpass_step_macro")
parts += find_def("opj_t1_dec_clnpass_step")
parts += macro("opj_t1_dec_clnpass_internal")
for f in ("opj_t1_dec_clnpass_check_segsym", "opj_t1_dec_clnpass_64x64_novsc", "opj_t1_dec_clnpass_64x64_vsc",
          "opj_t1_dec_clnpass_generic_novsc", "opj_t1_dec_clnpass_generic_vsc", "opj_t1_dec_clnpass"):
    parts += find_def(f)

code = "\n".join(parts)
# mechanical changes
code = re.sub(r"\bstatic INLINE\b", "static __device__ __forceinline__", code)
code = re.sub(r"^static (?!__device__|const)", "static __device__ __forceinline__ ", code, flags=re.M)
# table reads go to the shared-memory copies (same contents)
code = re.sub(r"\blut_ctxno_sc\[", "s_lut_ctxno_sc[", code)
code = re.sub(r"\blut_spb\[", "s_lut_spb[", code)
code = re.sub(r"\bregister\s+", "", code)
code = code.replace("const opj_mqc_state_t **curctx", "OPJ_BYTE *curctx")
code = code.replace("(*curctx)->qeval", "MQS(*curctx).qeval").replace("(*curctx)->mps", "MQS(*curctx).mps")
code = code.replace("(*curctx)->nmps", "MQS(*curctx).nmps").replace("(*curctx)->nlps", "MQS(*curctx).nlps")
code = code.replace("OPJ_RESTRICT", "__restrict__")
# lane-interleaved scratch (see LP in _kernels.cu): the data and flags pointers become LP types, whose
# arithmetic and indexing scale by the warp width; the expressions themselves are unchanged
code = re.sub(r"opj_flag_t\s*\*\s*(__restrict__\s*)?", "FLAGP ", code)
code = re.sub(r"OPJ_INT32\s*\*\s*(__restrict__\s*)?", "DATAP ", code)
code = code.replace("&T1_FLAGS(0, 0)", "(t1->flags + (0 + 1 + ((0 / 4) + 1) * (t1->w + 2)))")
code = code.replace("&t1->flags[(flags_stride) + 1]", "(t1->flags + ((flags_stride) + 1))")
code = code.replace("&t1->flags[flags_stride + 1]", "(t1->flags + (flags_stride + 1))")


# ---- code size (see the docstring): no 64x64 copies, and the stripe column's four steps as a loop over ci
def matching_brace(t, i):
    """Index of the '}' matching the '{' at t[i]."""
    depth = 0
    for j in range(i, len(t)):
        if t[j] == "{":
            depth += 1
        elif t[j] == "}":
            depth -= 1
            if depth == 0:
                return j
    raise SystemExit("unbalanced braces")


def only_generic_branch(t):
    """Each `if (t1->w == 64 && t1->h == 64) { A } else { B }` becomes B (its lines dedented by 4)."""
    key = "if (t1->w == 64 && t1->h == 64) {"
    n = 0
    while key in t:
        i = t.index(key)
        a_end = matching_brace(t, i + len(key) - 1)
        rest = t[a_end + 1:]
        assert rest.startswith(" else {"), rest[:30]
        b_open = a_end + 1 + len(" else ")
        b_end = matching_brace(t, b_open)
        inner = t[b_open + 1:b_end].strip("\n").rstrip()
        inner = "\n".join(x[4:] if x.startswith("    ") else x for x in inner.split("\n"))
        line0 = t.rfind("\n", 0, i) + 1
        t = t[:line0] + inner.lstrip("\n") + t[b_end + 1:]
        n += 1
    assert n == 1, n
    return t


def one(t, old):
    assert t.count(old) == 1, (old[:70], t.count(old))
    return t.index(old)


def ci_loops(t):
    done = 0
    if "opj_t1_dec_sigpass_step_mqc_macro(" in t:
        sig_a = one(t, "                            opj_t1_dec_sigpass_step_mqc_macro( \\\n"
                       "                                flags, flagsp, flags_stride, data, \\\n"
                       "                                l_w, 0,")
        sig_b = t.index("                            *flagsp = flags; \\\n", sig_a)
        t = t[:sig_a] + (
            "                            for (OPJ_UINT32 ci_ = 0; ci_ < 4U; ++ci_) { \\\n"
            "                                opj_t1_dec_sigpass_step_mqc_macro( \\\n"
            "                                    flags, flagsp, flags_stride, data, \\\n"
            "                                    l_w, ci_, mqc, curctx, v, a, c, ct, oneplushalf, \\\n"
            "                                    (ci_ == 0U ? (vsc) : OPJ_FALSE)); \\\n"
            "                            } \\\n") + t[sig_b:]
        done += 1
    if "opj_t1_dec_refpass_step_mqc_macro(" in t:
        ref_a = one(t, "                            opj_t1_dec_refpass_step_mqc_macro( \\\n"
                       "                                flags, data, l_w, 0, \\\n")
        ref_b = t.index("                            *flagsp = flags; \\\n", ref_a)
        t = t[:ref_a] + (
            "                            for (OPJ_UINT32 ci_ = 0; ci_ < 4U; ++ci_) { \\\n"
            "                                opj_t1_dec_refpass_step_mqc_macro( \\\n"
            "                                    flags, data, l_w, ci_, \\\n"
            "                                    mqc, curctx, v, a, c, ct, poshalf); \\\n"
            "                            } \\\n") + t[ref_b:]
        done += 1
    if "switch(runlen)" in t:
        cln_a = one(t, "                switch(runlen) { \\\n")
        cln_b = t.index("            *flagsp = flags & ~(T1_PI_0 | T1_PI_1 | T1_PI_2 | T1_PI_3); \\\n", cln_a)
        old = t[cln_a:cln_b]
        # the replaced text: the switch (cases 0..3 falling through), then the else branch's four checked steps
        assert old.count("opj_t1_dec_clnpass_step_macro(") == 8 and old.count("case ") == 4, old
        t = t[:cln_a] + (
            "                for (OPJ_UINT32 ci_ = runlen; ci_ < 4U; ++ci_) { \\\n"
            "                    opj_t1_dec_clnpass_step_macro(OPJ_FALSE, (ci_ == runlen), \\\n"
            "                                        flags, flagsp, flags_stride, data, \\\n"
            "                                        l_w, ci_, mqc, curctx, \\\n"
            "                                        v, a, c, ct, oneplushalf, (ci_ == 0U ? (vsc) : OPJ_FALSE)); \\\n"
            "                } \\\n"
            "            } else { \\\n"
            "                for (OPJ_UINT32 ci_ = 0; ci_ < 4U; ++ci_) { \\\n"
            "                    opj_t1_dec_clnpass_step_macro(OPJ_TRUE, OPJ_FALSE, \\\n"
            "                                        flags, flagsp, flags_stride, data, \\\n"
            "                                        l_w, ci_, mqc, curctx, \\\n"
            "                                        v, a, c, ct, oneplushalf, (ci_ == 0U ? (vsc) : OPJ_FALSE)); \\\n"
            "                } \\\n"
            "            } \\\n") + t[cln_b:]
        # `partial` is now set but no longer read
        t = t.replace("                OPJ_UINT32 partial = OPJ_TRUE; \\\n", "")
        done += 1
    assert done == 1, done
    return t


NL = chr(10)
BS = chr(92)


def macro_span(t, name):
    """The #define of a macro: from its name to the first line that does not end in a backslash."""
    a = one(t, f"#define {name}(")
    b = a
    while True:
        e = t.index(NL, b)
        if not t[b:e].endswith(BS):
            return a, e + 1
        b = e + 1


def func_span(t, name):
    """A generated function: from its signature line to its closing brace at column 0."""
    a = one(t, f"static __device__ __forceinline__ void {name}(" + NL)
    e = t.find(NL + "}" + NL, a)
    if e < 0:                                        # the last function of the file
        assert t.endswith(NL + "}"), t[-20:]
        return a, len(t)
    return a, e + 3


def both(t, span, new):
    """OpenJPEG's form for the T1_OPENJPEG_COPIES kernels, the compact form for the others."""
    a, b = span
    old = t[a:b] if t[a:b].endswith(NL) else t[a:b] + NL
    new = new if new.endswith(NL) else new + NL
    return t[:a] + "#ifdef T1_OPENJPEG_COPIES" + NL + old + "#else" + NL + new + "#endif" + NL + t[b:]


# the compact forms: every kernel but the shared-memory ones (one thread per block: few warps, so no instruction
# cache contention, and OpenJPEG's own copies are measured faster there), which define T1_OPENJPEG_COPIES
for name in ("opj_t1_dec_sigpass_mqc_internal", "opj_t1_dec_refpass_mqc_internal", "opj_t1_dec_clnpass_internal"):
    a, b = macro_span(code, name)
    code = both(code, (a, b), ci_loops(code[a:b]))
for name in ("opj_t1_dec_sigpass_mqc", "opj_t1_dec_refpass_mqc", "opj_t1_dec_clnpass"):
    a, b = func_span(code, name)
    code = both(code, (a, b), only_generic_branch(code[a:b]))
for bad in ("opj_event_msg", "opj_mutex", "->qeval", "->nmps", "->nlps"):
    nocomment = re.sub(r"/\*.*?\*/", "", code, flags=re.S)
    assert bad not in nocomment.replace("MQS(*curctx).", ""), bad



def to_metal(t):
    """CUDA spelling to Metal spelling; no expression, operand or control flow changes."""
    rules = [
        (r"__device__ const OPJ_BYTE g_", "constant OPJ_BYTE g_"),
        (r"__device__ const opj_mqc_state_t g_", "constant opj_mqc_state_t g_"),
        (r"static __device__ __forceinline__ ", "static inline __attribute__((always_inline)) "),
        (r"static __device__ __noinline__ ", "static __attribute__((noinline)) "),
        (r"__restrict__\s*", ""),
        # address spaces: the decoder state is in thread memory, the coded data in device memory
        (r"\bopj_t1_t\s*\*\s*", "thread opj_t1_t *"),
        (r"\bopj_mqc_t\s*\*\s*", "thread opj_mqc_t *"),
        (r"\bej_mqc_stream_t\s*\*\s*", "thread ej_mqc_stream_t *"),
        # the MQ contexts: where the kernel keeps them (T1_CTX_AS, threadgroup memory: a per-thread array indexed at
        # run time would live in slow stack memory)
        (r"\bOPJ_BYTE\s*\*\s*curctx", "T1_CTX_AS OPJ_BYTE *curctx"),
        (r"(?<!device )const OPJ_BYTE\s*\*\s*(bp_?\b)", r"device const OPJ_BYTE *\1"),
        # a variable name that is a Metal type
        (r"\bhalf\b", "half_"),
    ]
    for a, b in rules:
        t = re.sub(a, b, t)
    for bad in ("__device__", "__shared__", "__forceinline__", "__noinline__"):
        assert bad not in re.sub(r"/\*.*?\*/", "", t, flags=re.S), bad
    return t


code = to_metal(code)

hdr = """/* t1_port.h -- GENERATED by tools/gen_t1_metal.py from OpenJPEG 2.5.4; do not edit by hand.
 *
 * Tier-1 decoding (EBCOT passes and the MQ decoder) of OpenJPEG 2.5.4, ported to Metal with mechanical changes
 * only (see the generator), from t1.c, t1.h, t1_luts.h, mqc.c, mqc.h and mqc_inl.h. OpenJPEG is distributed
 * under the 2-clause BSD licence. The notices of those files follow, verbatim; OpenJPEG's LICENSE is in
 * licenses/OpenJPEG-LICENSE.txt and every file's notice in licenses/OpenJPEG-file-notices.txt.
 */
"""


def notice(name):
    """The leading comment of an OpenJPEG source file, verbatim (its copyright holders and licence)."""
    text = "\n".join(lines(name))
    if not text.lstrip().startswith("/*"):
        return ""
    head = text[:text.index("*/") + 2]
    return f"/* ---- the notice of OpenJPEG 2.5.4 {name}, verbatim: ---- */\n{head}\n" if "Copyright" in head else ""


hdr += "".join(notice(n) for n in ("t1.c", "t1.h", "mqc.c", "mqc.h", "mqc_inl.h"))
with open(out, "w", newline="\n") as f:
    f.write(hdr + code + "\n")
print(f"wrote {out}: {code.count(chr(10))} lines")
