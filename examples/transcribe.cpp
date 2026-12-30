// Recognizes 16 kHz mono WAV files; one line per file: its path, a tab, JSON.
//   transcribe --model en-ru-uk.tzf --lang en a.wav b.wav            whole utterances, all of it speech
//   transcribe --model ... --lang en --stream --push 1600 a.wav      live, 100 ms at a time
//   transcribe --lid tinylid.bin [--langs en,ru] a.wav               which language
// --flags DIR: speech flags of the n-th file from DIR/<n>.flags, one 0 or 1 per 40 ms, instead of all speech.
// --open: the audio may stop mid-sentence (complete = 0). --para FILE, --phrases a|b, --title T, --beam N, --threads N,
// --low-cpu, --fixed-clock (repeatable live results), --time (seconds taken, to stderr).
#ifdef TINYASR_ORACLE
#include "../tools/oracle_shim.h"
#else
#include <tinyasrpp.h>
#endif
#include <chrono>
#include "common.h"

int main(int argc, char **argv) {
    std::string model, lang, lid, langs, flags_dir, para, phrases, title;
    size_t push = 640;
    unsigned beam = 0, threads = 1;
    bool stream = false, open = false, low_cpu = false, fixed_clock = false, timed = false;
    std::vector<std::string> wavs;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto val = [&]() -> std::string {
            if (++i >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[i];
        };
        if (a == "--model") model = val();
        else if (a == "--lang") lang = val();
        else if (a == "--lid") lid = val();
        else if (a == "--langs") langs = val();
        else if (a == "--flags") flags_dir = val();
        else if (a == "--para") para = val();
        else if (a == "--phrases") phrases = val();
        else if (a == "--title") title = val();
        else if (a == "--push") push = std::strtoul(val().c_str(), nullptr, 10);
        else if (a == "--beam") beam = static_cast<unsigned>(std::strtoul(val().c_str(), nullptr, 10));
        else if (a == "--threads") threads = static_cast<unsigned>(std::strtoul(val().c_str(), nullptr, 10));
        else if (a == "--stream") stream = true;
        else if (a == "--open") open = true;
        else if (a == "--low-cpu") low_cpu = true;
        else if (a == "--fixed-clock") fixed_clock = true;
        else if (a == "--time") timed = true;
        else if (a[0] == '-') { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
        else wavs.push_back(a);
    }
    if (wavs.empty() || (model.empty() && lid.empty()) || push == 0) { std::fprintf(stderr, "usage: see the top of examples/transcribe.cpp\n"); return 2; }

    double audio_s = 0, busy_s = 0;
    using clk = std::chrono::steady_clock;
    if (!lid.empty()) {
        const auto b = read_file(lid);
        tinyasrpp_lid *m = tinyasrpp_lid_load(b.data(), b.size());
        if (!m) { std::fprintf(stderr, "%s: not a language model\n", lid.c_str()); return 1; }
        tinyasrpp_lid_set_threads(m, threads);
        std::vector<float> probs(tinyasrpp_lid_num_languages(m));
        for (const auto &w : wavs) {
            const auto x = read_wav(w);
            const auto t0 = clk::now();
            char code[32];
            float p = 0;
            const int r = tinyasrpp_lid_detect(m, x.data(), x.size(), langs.c_str(), code, sizeof code, &p);
            tinyasrpp_lid_predict(m, x.data(), x.size(), 16000, 0, probs.data());
            tinyasrpp_lid_restrict(m, probs.data(), langs.c_str(), probs.data());
            busy_s += std::chrono::duration<double>(clk::now() - t0).count();
            audio_s += static_cast<double>(x.size()) / 16000;
            std::printf("%s\t{\"found\":%d,\"lang\":\"%s\",\"p\":%.6g,\"probs\":[", w.c_str(), r, code, static_cast<double>(p));
            for (size_t i = 0; i < probs.size(); i++) std::printf("%s%.6g", i ? "," : "", static_cast<double>(probs[i]));
            std::printf("]}\n");
        }
        tinyasrpp_lid_free(m);
    } else {
        char err[512] = "";
        tinyasrpp_models *m = tinyasrpp_load_file(model.c_str(), err, sizeof err);
        if (!m || (!para.empty() && !tinyasrpp_set_para_file(m, para.c_str(), err, sizeof err))) { std::fprintf(stderr, "%s\n", err); return 1; }
        tinyasrpp_set_threads(m, threads);
        std::vector<std::string> parts;
        for (size_t a = 0; !phrases.empty() && a <= phrases.size();) {
            const size_t e = std::min(phrases.find('|', a), phrases.size());
            parts.push_back(phrases.substr(a, e - a));
            a = e + 1;
        }
        std::vector<const char *> ph;
        for (const auto &p : parts) ph.push_back(p.c_str());

        for (size_t wi = 0; wi < wavs.size(); wi++) {
            const auto x = read_wav(wavs[wi]);
            std::string flags;
            if (!flags_dir.empty()) { const auto b = read_file(flags_dir + "/" + std::to_string(wi) + ".flags"); flags.assign(b.begin(), b.end()); }
            auto voiced = [&](size_t sample) { return flags_dir.empty() || (sample / 640 < flags.size() && flags[sample / 640] == '1'); };
            std::string out;
            auto add = [&](const char *json) { // the arrays of all calls as one
                if (json && std::strcmp(json, "[]") != 0) { if (!out.empty()) out += ','; out.append(json + 1, std::strlen(json) - 2); }
            };
            const auto t0 = clk::now();
            tinyasrpp_session *s = nullptr;
            tinyasrpp_file *f = nullptr;
            if (stream) s = tinyasrpp_session_new(m, lang.c_str(), fixed_clock ? +[] { return 0.0; } : nullptr, beam, low_cpu, err, sizeof err);
            else f = tinyasrpp_file_new(m, lang.c_str(), beam, err, sizeof err);
            if (!s && !f) { std::fprintf(stderr, "%s\n", err); return 1; }
            if (!ph.empty()) { if (s) tinyasrpp_session_set_phrases(s, ph.data(), ph.size(), 0); else tinyasrpp_file_set_phrases(f, ph.data(), ph.size(), 0); }
            if (!title.empty()) { if (s) tinyasrpp_session_set_context(s, title.c_str(), nullptr, nullptr, 0); else tinyasrpp_file_set_context(f, title.c_str(), nullptr, nullptr, 0); }
            for (size_t a = 0; a < x.size();) { // cut where the speech flag changes
                const size_t end = std::min(x.size(), (a / push + 1) * push);
                size_t b = std::min(end, (a / 640 + 1) * 640);
                while (b < end && voiced(b) == voiced(a)) b = std::min(end, b + 640);
                if (s) add(tinyasrpp_session_push(s, &x[a], b - a, voiced(a)));
                else {
                    tinyasrpp_file_push(f, &x[a], b - a, voiced(a));
                    while (const char *j = tinyasrpp_file_next(f)) add(j);
                }
                a = b;
            }
            if (s) add(tinyasrpp_session_finish(s, !open));
            else {
                tinyasrpp_file_finish(f, !open);
                while (const char *j = tinyasrpp_file_next(f)) add(j);
            }
            if (s) tinyasrpp_session_free(s); else tinyasrpp_file_free(f);
            busy_s += std::chrono::duration<double>(clk::now() - t0).count();
            audio_s += static_cast<double>(x.size()) / 16000;
            std::printf("%s\t[%s]\n", wavs[wi].c_str(), out.c_str());
        }
        tinyasrpp_free(m);
    }
    if (timed) std::fprintf(stderr, "%.1f s of audio in %.2f s: %.1fx realtime\n", audio_s, busy_s, audio_s / busy_s);
}
