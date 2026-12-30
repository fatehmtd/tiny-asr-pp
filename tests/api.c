/* The header is C, and every function takes NULL. With a model (MODEL LANG [LID PARA]): real calls too. */
#include <tinyasrpp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

static size_t steps;
static void in_order(void *user, size_t n, tinyasrpp_task task, void *ctx) {
    CHECK(user == &steps);
    steps++;
    for (size_t i = n; i-- > 0;) task(ctx, i);
}
static double stopped(void) { return 0; }

static void nothing(void) {
    char err[8] = "", lang[8] = "x";
    const char *phrases[] = {"a", NULL, "\xff"};
    float x[4] = {0}, on = 1, off = 1;
    const uint8_t junk[64] = {'T', 'Z', 'F', '7'};
    CHECK(!tinyasrpp_load(NULL, 0, err, sizeof err) && strlen(err) == 7);
    CHECK(!tinyasrpp_load(junk, sizeof junk, NULL, 0) && !tinyasrpp_load(junk, 0, err, 1) && !err[0]);
    CHECK(!tinyasrpp_load_file(NULL, NULL, 0) && !tinyasrpp_load_file("/does/not/exist", err, sizeof err) && err[0]);
    CHECK(!tinyasrpp_set_para(NULL, junk, sizeof junk, err, sizeof err) && !tinyasrpp_set_para_file(NULL, NULL, NULL, 0));
    CHECK(tinyasrpp_chunk_ms(NULL) == 0 && tinyasrpp_lang_count(NULL) == 0 && !tinyasrpp_lang(NULL, 0));
    tinyasrpp_vad_thresholds(NULL, &on, &off);
    tinyasrpp_set_threads(NULL, 4);
    tinyasrpp_set_parallel_for(NULL, in_order, NULL, 4);
    tinyasrpp_free(NULL);

    CHECK(!tinyasrpp_session_new(NULL, "en", NULL, 0, 0, err, sizeof err));
    CHECK(!tinyasrpp_session_push(NULL, x, 4, 1) && !tinyasrpp_session_finish(NULL, 1) && !tinyasrpp_session_lang(NULL));
    tinyasrpp_session_set_phrases(NULL, phrases, 3, 0);
    tinyasrpp_session_set_context(NULL, "a", NULL, NULL, 0);
    tinyasrpp_session_free(NULL);

    CHECK(!tinyasrpp_file_new(NULL, "en", 0, err, sizeof err));
    tinyasrpp_file_push(NULL, x, 4, 1);
    tinyasrpp_file_finish(NULL, 1);
    CHECK(!tinyasrpp_file_next(NULL) && !tinyasrpp_file_lang(NULL) && tinyasrpp_file_progress(NULL) == -1 && tinyasrpp_file_position(NULL) == -1);
    tinyasrpp_file_set_phrases(NULL, phrases, 3, 0);
    tinyasrpp_file_set_context(NULL, "a", NULL, NULL, 0);
    tinyasrpp_file_free(NULL);

    CHECK(!tinyasrpp_lid_load(NULL, 0) && !tinyasrpp_lid_load(junk, sizeof junk));
    tinyasrpp_lid_set_threads(NULL, 4);
    tinyasrpp_lid_set_parallel_for(NULL, in_order, NULL, 4);
    CHECK(tinyasrpp_lid_num_languages(NULL) == 0 && !tinyasrpp_lid_language(NULL, 0));
    CHECK(tinyasrpp_lid_detect(NULL, x, 4, NULL, lang, sizeof lang, NULL) == -1 && !lang[0]);
    CHECK(tinyasrpp_lid_predict(NULL, x, 4, 16000, 0, x) == -1 && tinyasrpp_lid_restrict(NULL, x, "en", x) == -1);
    tinyasrpp_lid_free(NULL);
}

static void real(const char *model, const char *code) {
    enum { N = 32000 };
    const char *phrases[] = {"a", NULL, "\xff"};
    char err[200] = "";
    float *x = malloc(N * sizeof *x), on = 0, off = 0;
    tinyasrpp_models *m = tinyasrpp_load_file(model, err, sizeof err);
    if (!m) { puts("SKIPPED: no model"); exit(0); }
    CHECK(x);
    for (int i = 0; i < N; i++) x[i] = (float)((i * 7919) % 2001 - 1000) / 5000; /* noise */
    CHECK(tinyasrpp_chunk_ms(m) && tinyasrpp_lang_count(m) && tinyasrpp_lang(m, 0) && !tinyasrpp_lang(m, 9999));
    tinyasrpp_vad_thresholds(m, &on, &off);
    CHECK(on > off && off > 0);
    tinyasrpp_vad_thresholds(m, NULL, NULL);
    CHECK(!tinyasrpp_session_new(m, "xx", NULL, 0, 0, err, sizeof err) && err[0]);
    tinyasrpp_set_parallel_for(m, in_order, &steps, 4);
    tinyasrpp_session *s = tinyasrpp_session_new(m, code, stopped, 1, 1, NULL, 0);
    CHECK(s && !strcmp(tinyasrpp_session_lang(s), code));
    tinyasrpp_session_set_phrases(s, phrases, 3, 0);
    tinyasrpp_session_set_context(s, NULL, NULL, NULL, 0);
    CHECK(tinyasrpp_session_push(s, NULL, 5, 1) && tinyasrpp_session_push(s, x, N, 1)[0] == '[' && steps > 0);
    CHECK(tinyasrpp_session_finish(s, 1)[0] == '[' && !strcmp(tinyasrpp_session_push(s, x, N, 1), "[]"));
    tinyasrpp_session_free(s);
    tinyasrpp_set_parallel_for(m, NULL, NULL, 4);
    tinyasrpp_set_threads(m, 3);
    tinyasrpp_file *f = tinyasrpp_file_new(m, code, 0, NULL, 0);
    CHECK(f && !tinyasrpp_file_next(f) && tinyasrpp_file_progress(f) == 0);
    tinyasrpp_file_push(f, x, N, 1);
    tinyasrpp_file_finish(f, 0);
    while (tinyasrpp_file_next(f)) {}
    CHECK(tinyasrpp_file_progress(f) == 1);
    tinyasrpp_file_free(f);
    tinyasrpp_free(m);
    free(x);
}

int main(int argc, char **argv) {
    nothing();
    if (argc > 2) real(argv[1], argv[2]);
    puts("ok");
    return 0;
}
