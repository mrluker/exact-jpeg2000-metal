# Third-party notices

## OpenJPEG 2.5.4

`tools/build_native.sh` builds OpenJPEG 2.5.4 (libopenjp2) from its release source and places the library in the
package folder, where this package loads it as the reference decoder and as the decoder of its CPU route. The
source is the release archive `https://github.com/uclouvain/openjpeg/archive/refs/tags/v2.5.4.tar.gz` (size and
SHA-256 in `bench/sources.json`, checked by `tools/fetch_openjpeg.py`), compiled unchanged with
`-O3 -DNDEBUG -ffp-contract=off` by `tools/openjpeg/build.sh`. No OpenJPEG binary is stored in this repository.

Parts of this package's code are ported from OpenJPEG's source: Tier-1 and the MQ decoder, Tier-2 and the tag trees,
the wavelets, the colour transforms, and the codestream and JP2 rules (the files are listed below).

OpenJPEG is distributed under the 2-clause BSD licence. Its licence text is in
[`licenses/OpenJPEG-LICENSE.txt`](licenses/OpenJPEG-LICENSE.txt), and the copyright notice of each source file the
ported code comes from is in [`licenses/OpenJPEG-file-notices.txt`](licenses/OpenJPEG-file-notices.txt). Anyone who
redistributes a build of this package that includes the library must include those notices with it.
