/* tinyasrpp: on-device speech recognition, a C++ port of https://github.com/dkaraush/tinyasr (Apache-2.0).
 *
 * There is no voice activity detector in here: the host says which audio is speech (`voiced`), because hosts such as
 * voice assistants already run one. Two ways to use it:
 *
 *   - The host's VAD cuts the audio into utterances: one session (or file) per utterance, every push with voiced = 1,
 *     and finish with complete = 1.
 *   - Continuous audio: push everything, each chunk with the VAD's verdict on it. Sentences are then split at pauses.
 *     tinyasrpp_vad_thresholds says how sensitive that VAD should be for this model.
 *
 * Audio: mono float, 16 kHz, [-1, 1]. One language per recognition; to choose among several, see tinyasrpp_lid_detect.
 * Objects are not thread-safe; loaded models can serve several sessions on different threads.
 * Returned strings are UTF-8 (results: JSON) owned by the object, valid until its next call.
 * Model files load as upstream ships them (.gz) or unpacked, which loads faster and needs less memory while loading.
 * They are checked when loaded: a bad one gives NULL and the reason in err. Every function accepts NULL for its object and then does nothing. */
#ifndef TINYASRPP_H
#define TINYASRPP_H
#include <stddef.h>
#include <stdint.h>

#if defined(TINYASRPP_SHARED) && defined(_WIN32)
#ifdef TINYASRPP_BUILD
#define TINYASRPP_API __declspec(dllexport)
#else
#define TINYASRPP_API __declspec(dllimport)
#endif
#elif defined(TINYASRPP_SHARED)
#define TINYASRPP_API __attribute__((visibility("default")))
#else
#define TINYASRPP_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct tinyasrpp_models tinyasrpp_models;
typedef struct tinyasrpp_session tinyasrpp_session;
typedef struct tinyasrpp_file tinyasrpp_file;
typedef struct tinyasrpp_lid tinyasrpp_lid;

/* ---- models */

/* The recognizer (.tzf, versions 3 to 7), from memory (copied) or from a UTF-8 path (unpacked: read one tensor at a time). */
TINYASRPP_API tinyasrpp_models *tinyasrpp_load(const uint8_t *asr, size_t asr_len, char *err, size_t err_len);
TINYASRPP_API tinyasrpp_models *tinyasrpp_load_file(const char *asr_path, char *err, size_t err_len);
/* Optional paragraph model (.tpar): results then hold "\n" / "\n\n" words. NULL: none. While no session or file of
 * these models is running. 1 on success, 0 on failure. */
TINYASRPP_API int tinyasrpp_set_para(tinyasrpp_models *m, const uint8_t *para, size_t para_len, char *err, size_t err_len);
TINYASRPP_API int tinyasrpp_set_para_file(tinyasrpp_models *m, const char *para_path, char *err, size_t err_len);
/* After every session and file of these models. */
TINYASRPP_API void tinyasrpp_free(tinyasrpp_models *m);

TINYASRPP_API uint32_t tinyasrpp_chunk_ms(const tinyasrpp_models *m);
/* The model's language codes ("en", "uz-Cyrl", ...); valid while the models are loaded. */
TINYASRPP_API uint32_t tinyasrpp_lang_count(const tinyasrpp_models *m);
TINYASRPP_API const char *tinyasrpp_lang(const tinyasrpp_models *m, uint32_t i);
/* Silero speech probabilities the model was tuned with: speech starts above *on and ends at or below *off (0.5 and
 * 0.35 for most; Arabic: 0.10 and 0.06). A stricter VAD loses quiet speech before it gets here. */
TINYASRPP_API void tinyasrpp_vad_thresholds(const tinyasrpp_models *m, float *on, float *off);

/* Threads: by default every call runs on the thread that makes it. Either the library's own (n - 1 extra), or the
 * host's: parallel_for(user, count, task, ctx) calls task(ctx, i) for every i in [0, count), from any threads, and
 * returns when all are done. Results are the same for any number. Set while no session or file is running. */
typedef void (*tinyasrpp_task)(void *ctx, size_t i);
typedef void (*tinyasrpp_parallel_for)(void *user, size_t count, tinyasrpp_task task, void *ctx);
TINYASRPP_API void tinyasrpp_set_threads(tinyasrpp_models *m, uint32_t threads);
TINYASRPP_API void tinyasrpp_set_parallel_for(tinyasrpp_models *m, tinyasrpp_parallel_for parallel_for, void *user, uint32_t threads);

/* ---- live audio */

/* lang: one of the model's codes, or a plain language it has variants of ("uz": the first). beam: width of the
 * full-context passes (0: the default, 4; 1: greedy, fastest). clock: monotonic seconds, or NULL for the system's.
 * low_cpu: non-zero to re-decode less often. */
TINYASRPP_API tinyasrpp_session *tinyasrpp_session_new(const tinyasrpp_models *m, const char *lang, double (*clock)(void), uint32_t beam,
                                                       int low_cpu, char *err, size_t err_len);
/* n samples, speech if voiced is non-zero (a 40 ms frame is speech if any of its samples is). Returns a JSON array:
 *   {"type":"commit","words":[{"text":"Hello,","start":0.52,"end":0.90,"confidence":0.98}, ...]}   final words, appended
 *   {"type":"partial","open":[...],"tail":[...]}   not final yet; replaces the previous partial
 *   {"type":"eou","at":3.10,"p":0.930}             P(the speaker has finished) at a pause
 *   {"type":"replace","words":[...]}               at finish, with a paragraph model: replaces all committed words
 * A word with "join":true is written without a space before it (Chinese, Korean, Khmer). */
TINYASRPP_API const char *tinyasrpp_session_push(tinyasrpp_session *s, const float *pcm, size_t n, int voiced);
/* End of audio: the last events. complete: non-zero if the host knows the utterance is over (its last sentence then
 * gets the language's full stop unless it has an end mark); 0: the model judges, and speech cut off ends in "...". */
TINYASRPP_API const char *tinyasrpp_session_finish(tinyasrpp_session *s, int complete);
TINYASRPP_API const char *tinyasrpp_session_lang(const tinyasrpp_session *s);
/* Favour these words and phrases (n = 0: none), or the rare words found in these texts (each may be NULL).
 * score <= 0: the default. The last call counts. */
TINYASRPP_API void tinyasrpp_session_set_phrases(tinyasrpp_session *s, const char *const *phrases, size_t n, float score);
TINYASRPP_API void tinyasrpp_session_set_context(tinyasrpp_session *s, const char *title, const char *description, const char *caption, float score);
TINYASRPP_API void tinyasrpp_session_free(tinyasrpp_session *s);

/* ---- a recording: only the full-context pass, piece by piece */

TINYASRPP_API tinyasrpp_file *tinyasrpp_file_new(const tinyasrpp_models *m, const char *lang, uint32_t beam, char *err, size_t err_len);
TINYASRPP_API void tinyasrpp_file_push(tinyasrpp_file *f, const float *pcm, size_t n, int voiced);
TINYASRPP_API void tinyasrpp_file_finish(tinyasrpp_file *f, int complete);
/* The next piece's words (JSON array, as in "commit"), or NULL: more audio is needed or, after finish, that was all. */
TINYASRPP_API const char *tinyasrpp_file_next(tinyasrpp_file *f);
TINYASRPP_API const char *tinyasrpp_file_lang(const tinyasrpp_file *f);
TINYASRPP_API float tinyasrpp_file_progress(const tinyasrpp_file *f); /* 0..1 of the audio pushed; -1 for NULL */
TINYASRPP_API float tinyasrpp_file_position(const tinyasrpp_file *f); /* seconds recognized; -1 for NULL */
TINYASRPP_API void tinyasrpp_file_set_phrases(tinyasrpp_file *f, const char *const *phrases, size_t n, float score);
TINYASRPP_API void tinyasrpp_file_set_context(tinyasrpp_file *f, const char *title, const char *description, const char *caption, float score);
TINYASRPP_API void tinyasrpp_file_free(tinyasrpp_file *f);

/* ---- spoken language identification (tinylid.bin). Pass speech only: music and silence mislead it. */

TINYASRPP_API tinyasrpp_lid *tinyasrpp_lid_load(const uint8_t *model, size_t len);
TINYASRPP_API void tinyasrpp_lid_free(tinyasrpp_lid *m);
TINYASRPP_API void tinyasrpp_lid_set_threads(tinyasrpp_lid *m, uint32_t threads);
TINYASRPP_API void tinyasrpp_lid_set_parallel_for(tinyasrpp_lid *m, tinyasrpp_parallel_for parallel_for, void *user, uint32_t threads);
TINYASRPP_API uint32_t tinyasrpp_lid_num_languages(const tinyasrpp_lid *m);
TINYASRPP_API const char *tinyasrpp_lid_language(const tinyasrpp_lid *m, uint32_t i);
/* Which of `candidates` (comma-separated codes; NULL or "": all it knows) is spoken in the first 30 s of 16 kHz audio.
 * Writes the code to lang_out (32 bytes are enough) and its probability among them to p_out (may be NULL).
 * 1; 0 if there is no audio or it knows none of them; -1 on bad arguments. */
TINYASRPP_API int32_t tinyasrpp_lid_detect(const tinyasrpp_lid *m, const float *audio, size_t n, const char *candidates, char *lang_out,
                                           size_t lang_len, float *p_out);
/* Probabilities of all languages, at any sample rate from 1 to 768 kHz. exact: pad to 30 s as in training (slower).
 * probs_out: tinyasrpp_lid_num_languages floats. 0, or -1 on bad arguments. */
TINYASRPP_API int32_t tinyasrpp_lid_predict(const tinyasrpp_lid *m, const float *audio, size_t n, uint32_t sample_rate, int32_t exact,
                                            float *probs_out);
/* Moves the probabilities of languages outside `langs` to close ones inside it, else to "other". 0 or -1. */
TINYASRPP_API int32_t tinyasrpp_lid_restrict(const tinyasrpp_lid *m, const float *probs, const char *langs, float *out);

#ifdef __cplusplus
}
#endif
#endif
