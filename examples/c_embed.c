/* Minimal self-contained C embedding example for liborator.
 *
 * Build on macOS / Linux after `zig build -Doptimize=ReleaseFast`:
 *   cc -O2 examples/c_embed.c -Iinclude -Lzig-out/lib -lorator -Wl,-rpath,zig-out/lib -o c_embed
 *   ./c_embed "Hello from Orator."
 */
#include "orator.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    const char *text = (argc > 1) ? argv[1] : "The rain finally stopped, so I walked outside.";

    orator_t *synth = NULL;
    if (orator_open(&synth) != ORATOR_OK) {
        fprintf(stderr, "Failed to initialize Orator.\n");
        return 1;
    }

    orator_voice_info_t voice;
    if (orator_get_voice(synth, &voice) == ORATOR_OK) {
        printf("Voice: %s (%s, %s, %u Hz)\n", voice.name, voice.id, voice.language, voice.sample_rate);
    }

    orator_params_t params = orator_default_params();
    params.rate = 1.0f;

    orator_stream_t *stream = NULL;
    if (orator_stream_start_indexed(synth, text, &params, &stream) != ORATOR_OK) {
        fprintf(stderr, "Failed to start stream.\n");
        orator_close(synth);
        return 1;
    }

    int16_t buf[1024];
    size_t got = 0;
    size_t total_samples = 0;
    size_t total_marks = 0;
    for (;;) {
        int rc = orator_stream_next(stream, buf, 1024, &got);
        if (rc == ORATOR_EOF) break;
        if (rc != ORATOR_OK) {
            fprintf(stderr, "Stream error: %d\n", rc);
            break;
        }
        size_t n_marks = 0;
        const orator_playback_mark_t *marks = orator_stream_marks(stream, &n_marks);
        for (size_t i = 0; i < n_marks; ++i) {
            printf("  word [%zu..%zu) @ sample %zu\n",
                   marks[i].start_byte, marks[i].end_byte, marks[i].sample_offset);
        }
        total_marks += n_marks;
        total_samples += got;
    }

    printf("Streamed %zu samples (%.2f s) with %zu word marks.\n",
           total_samples, (double)total_samples / (double)orator_sample_rate(synth), total_marks);

    orator_stream_close(stream);
    orator_close(synth);
    return 0;
}
