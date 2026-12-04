// Apple on-device TTS probe for Turkish (AVSpeechSynthesizer.write).
//
//   swiftc -O local/tts/apple_tts.swift -o /tmp/apple_tts
//   /tmp/apple_tts list                       # Turkish voices + quality (default/enhanced/premium)
//   /tmp/apple_tts say <voice-id|-> <out.wav> <text> [runs]
//
// `say` renders `runs` times in one process (run 1 is cold, the rest warm), prints per run the
// time from write() to the first non-empty PCM buffer and the total render time, and writes
// the last run to <out.wav>. Prints peak RSS (ru_maxrss) at the end. No network, no key.
import AVFoundation
import Foundation

func qualityName(_ q: AVSpeechSynthesisVoiceQuality) -> String {
    switch q {
    case .default: return "default"
    case .enhanced: return "enhanced"
    case .premium: return "premium"
    @unknown default: return "unknown"
    }
}

func peakRSSMB() -> Double {
    var u = rusage()
    getrusage(RUSAGE_SELF, &u)
    return Double(u.ru_maxrss) / 1_048_576.0  // macOS reports bytes
}

let args = CommandLine.arguments
guard args.count >= 2 else {
    FileHandle.standardError.write(Data("usage: apple_tts list | say <voice-id|-> <out.wav> <text> [runs]\n".utf8))
    exit(2)
}

if args[1] == "list" {
    let voices = AVSpeechSynthesisVoice.speechVoices().filter { $0.language.hasPrefix("tr") }
    print("turkish voices: \(voices.count)")
    for v in voices {
        print("\(v.identifier)\t\(v.name)\t\(v.language)\t\(qualityName(v.quality))")
    }
    exit(0)
}

guard args[1] == "say", args.count >= 5 else { exit(2) }
let voiceId = args[2]
let outPath = args[3]
let text = args[4]
let runs = args.count >= 6 ? Int(args[5]) ?? 1 : 1

func render(_ synth: AVSpeechSynthesizer, wavPath: String?) -> (firstMs: Double, totalMs: Double, audioSec: Double) {
    let u = AVSpeechUtterance(string: text)
    if voiceId != "-" { u.voice = AVSpeechSynthesisVoice(identifier: voiceId) } else { u.voice = AVSpeechSynthesisVoice(language: "tr-TR") }
    let t0 = DispatchTime.now()
    var firstMs = -1.0
    var frames: AVAudioFrameCount = 0
    var rate = 22050.0
    var file: AVAudioFile?
    var done = false
    synth.write(u) { buf in
        guard let pcm = buf as? AVAudioPCMBuffer else { return }
        if pcm.frameLength == 0 { done = true; return }
        if firstMs < 0 { firstMs = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e6 }
        rate = pcm.format.sampleRate
        frames += pcm.frameLength
        if let p = wavPath {
            do {
                if file == nil {
                    file = try AVAudioFile(forWriting: URL(fileURLWithPath: p), settings: [
                        AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: pcm.format.sampleRate,
                        AVNumberOfChannelsKey: pcm.format.channelCount, AVLinearPCMBitDepthKey: 16,
                        AVLinearPCMIsFloatKey: false, AVLinearPCMIsBigEndianKey: false,
                    ])
                }
                try file?.write(from: pcm)
            } catch { FileHandle.standardError.write(Data("wav write failed: \(error)\n".utf8)) }
        }
    }
    let deadline = Date().addingTimeInterval(30)
    while !done && Date() < deadline { RunLoop.current.run(mode: .default, before: Date().addingTimeInterval(0.005)) }
    let total = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e6
    file = nil
    return (firstMs, total, Double(frames) / rate)
}

let synth = AVSpeechSynthesizer()
for i in 1...runs {
    let last = i == runs
    let r = render(synth, wavPath: last ? outPath : nil)
    print(String(format: "run %d first_buffer_ms=%.1f total_ms=%.1f audio_s=%.2f rtf=%.3f", i, r.firstMs, r.totalMs, r.audioSec, r.audioSec > 0 ? r.totalMs / 1000 / r.audioSec : -1))
}
print(String(format: "peak_rss_mb=%.1f", peakRSSMB()))
