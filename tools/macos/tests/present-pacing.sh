#!/bin/sh
set -eu

bridge="$(dirname "$0")/../metal-bridge.sh"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

{
    printf '#include <assert.h>\n#include <math.h>\n#include <stdlib.h>\n'
    awk '
        /^\/\/ BEGIN PRESENT PACING$/ { section = 1; next }
        /^\/\/ END PRESENT PACING$/ { found = section; section = 0; exit }
        section { print }
        END { if (!found) exit 1 }
    ' "$bridge" || { echo 'No production pacing sampler found' >&2; exit 1; }
    cat <<'C'

int main(void)
{
    struct pacing_window window = {0};
    struct pacing_sample sample;
    assert(pacing_record(&window, NAN, 1, &sample) == PACING_PENDING);
    assert(pacing_record(&window, INFINITY, 1, &sample) == PACING_PENDING);
    for (int i = 0; i <= 100; i++)
        assert(pacing_record(&window, 10.0 + i / 20.0, 1, &sample) == PACING_PENDING);

    assert(pacing_record(&window, 120.0, 1, &sample) == PACING_INTERRUPTED);
    assert(sample.seconds == 105.0);
    for (int i = 1; i < 200; i++)
        assert(pacing_record(&window, 120.0 + i / 20.0, i % 2, &sample) == PACING_PENDING);
    assert(pacing_record(&window, 130.0, 0, &sample) == PACING_READY);
    assert(sample.n == 200 && sample.seconds == 10.0 && sample.n / sample.seconds == 20.0);
    assert(sample.generated == 100);
    assert(fabs(sample.p50_ms - 50.0) < 1e-6);
    assert(fabs(sample.p90_ms - 50.0) < 1e-6);
    assert(fabs(sample.max_ms - 50.0) < 1e-6);

    // An older callback cannot rewind the clock. Real hitches still count.
    assert(pacing_record(&window, 129.5, 1, &sample) == PACING_PENDING);
    assert(pacing_record(&window, 130.25, 0, &sample) == PACING_PENDING);
    for (int i = 1; i < 195; i++)
        assert(pacing_record(&window, 130.25 + i / 20.0, 0, &sample) == PACING_PENDING);
    assert(pacing_record(&window, 140.0, 1, &sample) == PACING_READY);
    assert(sample.n == 196 && sample.seconds == 10.0);
    assert(sample.generated == 1);
    assert(fabs(sample.max_ms - 250.0) < 1e-6);

    assert(fg_comp_frame_count(1.0 / 10.0) == 4);
    assert(fg_comp_frame_count(1.0 / 20.0) == 2);
    assert(fg_comp_frame_count(1.0 / 30.0) == 2);
    assert(fg_comp_frame_count(1.0 / 40.0) == 1);
    assert(fg_comp_frame_count(1.0 / 55.0) == 1);
    assert(fg_comp_frame_count(1.0 / 60.0) == 1);
    assert(fg_comp_frame_count(0.30) == 1);
    assert(fg_comp_frame_count(NAN) == 1);
    return 0;
}
C
} > "$tmp/test.c"

/usr/bin/clang -std=c11 -Wall -Wextra -Werror "$tmp/test.c" -o "$tmp/test"
"$tmp/test"
