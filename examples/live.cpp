// Live recognition: feeds a WAV file in small chunks, the way a microphone delivers them, and prints every event.
//   live en-ru-uk.tzf en speech.wav
#include <tinyasrpp.h>
#include <cmath>
#include "common.h"

// Stands in for your speech detector. shortcut: only loudness, so steady noise counts as speech; use a real one, such as
// Silero VAD or the one in your audio stack, with the thresholds of tinyasrpp_vad_thresholds.
// When in doubt it says speech: what is called silence is never recognized.
class Loudness {
public:
    bool is_speech(const float *x, size_t n) {
        float sum = 0;
        for (size_t i = 0; i < n; i++) sum += x[i] * x[i];
        const float rms = std::sqrt(sum / static_cast<float>(n));
        loudest_ = std::max(loudest_ * 0.99f, rms); // recordings differ a thousandfold in level: no fixed limit fits
        if (rms > 0.1f * loudest_) hold_ = 5;       // and the next 4 chunks: the quiet ends of words
        return hold_ > 0 && hold_--;
    }

private:
    float loudest_ = 0;
    int hold_ = 0;
};

// Every event starts with its type, and quotes inside words are escaped, so this cannot match inside one.
static void show(double now, const std::string &events) {
    const std::string key = "{\"type\":\"";
    for (size_t p = events.find(key); p != std::string::npos;) {
        const size_t next = events.find(key, p + 1);
        const std::string e = events.substr(p, next == std::string::npos ? next : next - p);
        const std::string type = e.substr(key.size(), e.find('"', key.size()) - key.size());
        // final words, to append to the transcript; then a guess at the sentence being spoken, replacing the last guess;
        // then, at a pause, how likely the speaker has finished (0 to 1). "replace" comes only with a paragraph model.
        if (type == "commit") std::printf("%6.2f  final    %s\n", now, text_of(e).c_str());
        else if (type == "partial" && !text_of(e).empty()) std::printf("%6.2f  so far   %s\n", now, text_of(e).c_str());
        else if (type == "eou") std::printf("%6.2f  finished %s\n", now, e.substr(e.find("\"p\":") + 4, 5).c_str());
        p = next;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { std::fprintf(stderr, "usage: live MODEL.tzf LANGUAGE SPEECH.wav\n"); return 2; }
    char err[256];
    tinyasrpp_models *models = tinyasrpp_load_file(argv[1], err, sizeof err);
    if (!models) { std::fprintf(stderr, "%s\n", err); return 1; }
    tinyasrpp_session *session = tinyasrpp_session_new(models, argv[2], nullptr, 0, 0, err, sizeof err);
    if (!session) { std::fprintf(stderr, "%s\n", err); return 1; }

    const auto audio = read_wav(argv[3]);
    Loudness detector;
    const size_t chunk = 1600; // 100 ms
    for (size_t at = 0; at < audio.size(); at += chunk) {
        const size_t n = std::min(chunk, audio.size() - at);
        show(static_cast<double>(at + n) / 16000, tinyasrpp_session_push(session, &audio[at], n, detector.is_speech(&audio[at], n)));
    }
    // 0: the audio may stop in the middle of a sentence. 1 if your program knows that the speaker has finished.
    show(static_cast<double>(audio.size()) / 16000, tinyasrpp_session_finish(session, 0));

    tinyasrpp_session_free(session);
    tinyasrpp_free(models);
}
