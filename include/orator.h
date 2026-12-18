#ifndef ORATOR_H
#define ORATOR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct orator orator_t;
typedef struct orator_stream orator_stream_t;

typedef struct orator_params {
    float rate;   /* Speaking rate multiplier: 0.5 .. 6.0 (normal 1.0) */
    float pitch;  /* Pitch multiplier: 0.5 .. 2.0 (normal 1.0) */
    float volume; /* Gain multiplier: 0.0 .. 2.0 (normal 1.0, calibrated to -16 LUFS) */
} orator_params_t;

typedef struct orator_voice_info {
    const char *id;       /* Stable opaque voice identifier (e.g. "cedar"). */
    const char *name;     /* Human-readable display name (e.g. "Cedar"). */
    const char *language; /* BCP-47 language tag (e.g. "en-US"). */
    const char *gender;   /* Optional descriptive gender (e.g. "male"). */
    uint32_t sample_rate; /* Native output sample rate in Hz (24000). */
} orator_voice_info_t;

typedef struct orator_playback_mark {
    size_t start_byte;    /* Inclusive UTF-8 byte offset in the original text. */
    size_t end_byte;      /* Exclusive UTF-8 byte offset in the original text. */
    size_t sample_offset; /* Zero-based 24 kHz sample offset in the PCM stream. */
} orator_playback_mark_t;

typedef enum orator_status {
    ORATOR_OK = 0,
    ORATOR_EOF = 1,
    ORATOR_ERR_INVALID_ARG = -1,
    ORATOR_ERR_IO = -2,
    ORATOR_ERR_BAD_FORMAT = -3,
    ORATOR_ERR_OOM = -4,
    ORATOR_ERR_CANCELLED = -5,
    ORATOR_ERR_VOICE_NOT_FOUND = -6
} orator_status_t;

enum orator_reading_flag {
    ORATOR_DIGITS = 1,
    ORATOR_NO_YEARS = 2,
    ORATOR_NO_DATES = 4,
    ORATOR_NO_CURRENCY = 8,
    ORATOR_NO_ORDINALS = 16,
    ORATOR_NO_ABBREVIATIONS = 32,
    ORATOR_NO_CLOCKS = 64,
    ORATOR_LONG_KEY_NAMES = 128,
    ORATOR_NO_KEY_ECHO = 256
};

/* Lifecycle */
int orator_open(orator_t **out_orator);
void orator_close(orator_t *synth);
uint32_t orator_sample_rate(const orator_t *synth);

/* Voice discovery & selection */
size_t orator_voice_count(const orator_t *synth);
int orator_voice_info(const orator_t *synth, size_t index, orator_voice_info_t *out_info);
int orator_get_voice(const orator_t *synth, orator_voice_info_t *out_info);
int orator_set_voice(orator_t *synth, const char *voice_id);

/* Persistent read/write settings & native bounds */
orator_params_t orator_default_params(void);
int orator_get_params(const orator_t *synth, orator_params_t *out_params);
int orator_set_params(orator_t *synth, const orator_params_t *params);
void orator_rate_bounds(float *out_min, float *out_normal, float *out_max);
void orator_pitch_bounds(float *out_min, float *out_normal, float *out_max);
void orator_volume_bounds(float *out_min, float *out_normal, float *out_max);
int orator_set_reading_flags(orator_t *synth, uint32_t flags);

/* One-shot synthesis (16-bit mono PCM @ 24 kHz; pass NULL params to use current handle settings) */
int orator_synthesize(
    orator_t *synth,
    const char *text,
    const orator_params_t *params,
    int16_t **out_pcm,
    size_t *out_samples
);
int orator_synthesize_character(
    orator_t *synth,
    uint32_t scalar,
    const orator_params_t *params,
    int16_t **out_pcm,
    size_t *out_samples
);
int orator_synthesize_phonemes(
    orator_t *synth,
    const char *arpabet,
    const orator_params_t *params,
    int16_t **out_pcm,
    size_t *out_samples
);
void orator_free_pcm(int16_t *pcm);

/* Low-latency streaming (supports 64 KiB+ utterances, word indexing, atomic cancellation) */
int orator_stream_start(
    orator_t *synth,
    const char *text,
    const orator_params_t *params,
    orator_stream_t **out_stream
);
int orator_stream_start_indexed(
    orator_t *synth,
    const char *text,
    const orator_params_t *params,
    orator_stream_t **out_stream
);
int orator_stream_next(
    orator_stream_t *stream,
    int16_t *buf,
    size_t max_samples,
    size_t *out_samples
);
const orator_playback_mark_t *orator_stream_marks(
    const orator_stream_t *stream,
    size_t *out_count
);
void orator_stream_cancel(orator_stream_t *stream);
void orator_stream_close(orator_stream_t *stream);

#ifdef __cplusplus
}
#endif

#endif /* ORATOR_H */
