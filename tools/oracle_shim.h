// tinyasrpp's API on upstream's Rust library (built with tools/oracle.patch), so examples/transcribe.cpp runs on both.
// TINYASR_SILERO: path of silero_vad.onnx. ORACLE_SILERO=1: Silero decides what is speech, not the caller.
// ORACLE_FLAGS_OUT: a folder; the speech flags of the n-th recording are written to <n>.flags.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <string>
#include "../.ref/tinyasr/include/tinyasr.h"
#include "../.ref/tinyasr/include/tinylid.h"
extern "C" {
const char *tinyasr_x_session_push(tinyasr_session *, const float *, size_t, int);
const char *tinyasr_x_session_finish(tinyasr_session *, int);
const char *tinyasr_x_session_flags(tinyasr_session *);
void tinyasr_x_session_set_phrases(tinyasr_session *, const char *const *, size_t, float);
void tinyasr_x_file_push(tinyasr_file *, const float *, size_t, int);
void tinyasr_x_file_finish(tinyasr_file *, int);
const char *tinyasr_x_file_flags(tinyasr_file *);
void tinyasr_x_file_set_phrases(tinyasr_file *, const char *const *, size_t, float);
}
using tinyasrpp_models = tinyasr_models;
using tinyasrpp_session = tinyasr_session;
using tinyasrpp_file = tinyasr_file;
using tinyasrpp_lid = TinylidModel;
inline int oracle_flag(int v) { return std::getenv("ORACLE_SILERO") ? -1 : v; }
inline void oracle_dump(const char *flags) {
    static int n = 0;
    if (const char *d = std::getenv("ORACLE_FLAGS_OUT"))
        if (FILE *f = std::fopen((std::string(d) + "/" + std::to_string(n++) + ".flags").c_str(), "w")) { std::fputs(flags, f); std::fclose(f); }
}
inline tinyasr_models *tinyasrpp_load_file(const char *p, char *e, size_t n) { return tinyasr_load_file(p, std::getenv("TINYASR_SILERO"), e, n); }
#define tinyasrpp_set_para_file tinyasr_set_para_file
#define tinyasrpp_set_threads tinyasr_set_threads
#define tinyasrpp_free tinyasr_free
#define tinyasrpp_session_new tinyasr_session_new
inline const char *tinyasrpp_session_push(tinyasr_session *s, const float *x, size_t n, int v) { return tinyasr_x_session_push(s, x, n, oracle_flag(v)); }
#define tinyasrpp_session_finish tinyasr_x_session_finish
#define tinyasrpp_session_set_phrases tinyasr_x_session_set_phrases
#define tinyasrpp_session_set_context tinyasr_session_set_context
inline void tinyasrpp_session_free(tinyasr_session *s) { oracle_dump(tinyasr_x_session_flags(s)); tinyasr_session_free(s); }
#define tinyasrpp_file_new tinyasr_file_new
inline void tinyasrpp_file_push(tinyasr_file *f, const float *x, size_t n, int v) { tinyasr_x_file_push(f, x, n, oracle_flag(v)); }
#define tinyasrpp_file_finish tinyasr_x_file_finish
#define tinyasrpp_file_next tinyasr_file_next
#define tinyasrpp_file_set_phrases tinyasr_x_file_set_phrases
#define tinyasrpp_file_set_context tinyasr_file_set_context
inline void tinyasrpp_file_free(tinyasr_file *f) { oracle_dump(tinyasr_x_file_flags(f)); tinyasr_file_free(f); }
#define tinyasrpp_lid_load tinylid_load
#define tinyasrpp_lid_free tinylid_free
#define tinyasrpp_lid_set_threads tinylid_set_threads
#define tinyasrpp_lid_num_languages tinylid_num_languages
#define tinyasrpp_lid_language tinylid_language
#define tinyasrpp_lid_detect tinylid_detect
#define tinyasrpp_lid_predict tinylid_predict_parallel
#define tinyasrpp_lid_restrict tinylid_restrict
