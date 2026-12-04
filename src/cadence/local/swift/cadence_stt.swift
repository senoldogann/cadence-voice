// cadence_stt: a prepared, long-lived streaming speech-to-text helper for a hands-free voice assistant (Turkish by
// default) on Apple's on-device DictationTranscriber (macOS 26; SpeechTranscriber has no Turkish).
//
//   cadence_stt [locale=tr-TR] [--mode natural|finalize|cycle] [--frequent] [--silence-ms 200] [--vad-rms 300]
//
// stdin : continuous 16 kHz mono s16le PCM, many utterances, no EOF between them.
// stdout: one JSON object per line:
//   {"type":"ready"}                                              once the model is loaded and prepared
//   {"type":"volatile"|"final","text":...,"emitted_ms":N,"audio_ms":N}
//   emitted_ms = ms since process start, audio_ms = ms of audio fed to the model when the line was written.
//
// Finals without EOF (what the modes do; measured by bench_stt.py):
//   natural  : one analyzer for the life of the process; finals arrive whenever the model decides (frequent = ask
//              the model for more frequent finalization).
//   finalize : same, but after --silence-ms of quiet that follows speech the helper calls analyzer.finalize(through:).
//   cycle    : after --silence-ms of quiet that follows speech the helper ends the current analyzer's input
//              (finalizeAndFinishThroughEndOfInput) and starts a fresh, already prepared analyzer for the next
//              utterance; the model stays loaded (modelRetention .processLifetime).
// "Quiet" is a plain energy gate (RMS of a 20 ms frame <= --vad-rms), good for digital silence; a real microphone
// needs a real VAD in front of this program.
//
// Build: swiftc -parse-as-library -O -sdk "$(xcrun --sdk macosx --show-sdk-path)" cadence_stt.swift -o cadence_stt

import AVFoundation
import CoreMedia
import Foundation
import Speech

let startedAt = ContinuousClock.now

/// Shared state: the counter of audio fed and the one lock that keeps stdout lines whole.
final class Shared: @unchecked Sendable {
    let lock = NSLock()
    var consumedSamples = 0

    func emit(_ type: String, text: String? = nil) {
        lock.lock()
        defer { lock.unlock() }
        let elapsed = startedAt.duration(to: .now)
        var object: [String: Any] = ["type": type]
        if let text {
            object["text"] = text
            object["emitted_ms"] = Int(elapsed.components.seconds * 1000 + elapsed.components.attoseconds / 1_000_000_000_000_000)
            object["audio_ms"] = consumedSamples / 16
        }
        if let data = try? JSONSerialization.data(withJSONObject: object, options: [.withoutEscapingSlashes]) {
            FileHandle.standardOutput.write(data + Data("\n".utf8))
        }
    }

    func add(_ samples: Int) { lock.lock(); consumedSamples += samples; lock.unlock() }
}

let shared = Shared()

/// One analyzer with its input stream and the task that prints its results.
final class Session: @unchecked Sendable {
    let analyzer: SpeechAnalyzer
    let feed: AsyncStream<AnalyzerInput>.Continuation
    var printer: Task<Void, Never>?
    var samples = 0  // audio fed to this session (its own timeline starts at 0)

    init(locale: Locale, frequent: Bool, wanted: AVAudioFormat) async throws {
        var reporting: Set<DictationTranscriber.ReportingOption> = [.volatileResults]
        if frequent { reporting.insert(.frequentFinalization) }
        let transcriber = DictationTranscriber(
            locale: locale, contentHints: [], transcriptionOptions: [.punctuation], reportingOptions: reporting,
            attributeOptions: [])
        analyzer = SpeechAnalyzer(
            modules: [transcriber], options: .init(priority: .userInitiated, modelRetention: .processLifetime))
        try await analyzer.prepareToAnalyze(in: wanted)
        let (inputs, continuation) = AsyncStream<AnalyzerInput>.makeStream()
        feed = continuation
        printer = Task {
            do {
                for try await result in transcriber.results {
                    shared.emit(result.isFinal ? "final" : "volatile", text: String(result.text.characters))
                }
            } catch {
                FileHandle.standardError.write(Data("results error: \(error.localizedDescription)\n".utf8))
            }
        }
        try await analyzer.start(inputSequence: inputs)
    }

    /// End this session's input and wait until its last final is printed.
    func close() async {
        feed.finish()
        try? await analyzer.finalizeAndFinishThroughEndOfInput()
        await printer?.value
    }
}

@main
struct CadenceSTT {
    static func main() async {
        var localeName = "tr-TR", mode = "natural", frequent = false, silenceMs = 200, vadRms = 300.0
        var args = Array(CommandLine.arguments.dropFirst())
        while !args.isEmpty {
            let a = args.removeFirst()
            switch a {
            case "--mode": mode = args.isEmpty ? mode : args.removeFirst()
            case "--frequent": frequent = true
            case "--silence-ms": silenceMs = Int(args.isEmpty ? "" : args.removeFirst()) ?? silenceMs
            case "--vad-rms": vadRms = Double(args.isEmpty ? "" : args.removeFirst()) ?? vadRms
            default: localeName = a
            }
        }
        guard let locale = await DictationTranscriber.supportedLocale(equivalentTo: Locale(identifier: localeName)),
            let given = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16_000, channels: 1, interleaved: true)
        else {
            FileHandle.standardError.write(Data("unsupported locale \(localeName)\n".utf8))
            exit(1)
        }
        let sound = readInput()  // reading starts at once; audio waits here while the model loads
        do {
            let probe = DictationTranscriber(
                locale: locale, contentHints: [], transcriptionOptions: [.punctuation], reportingOptions: [.volatileResults],
                attributeOptions: [])
            if let request = try await AssetInventory.assetInstallationRequest(supporting: [probe]) {
                try await request.downloadAndInstall()
            }
            guard let wanted = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [probe]) else { exit(1) }
            let converter: AVAudioConverter? = wanted == given ? nil : AVAudioConverter(from: given, to: wanted)
            var session = try await Session(locale: locale, frequent: frequent, wanted: wanted)
            shared.emit("ready")

            var heardSpeech = false, quietSamples = 0
            var leftover = Data()
            for await read in sound {
                leftover.append(read)
                // 20 ms frames (640 bytes) so the energy gate and the clock of the caller line up
                while leftover.count >= 640 {
                    let frame = Data(leftover.prefix(640))
                    leftover = Data(leftover.dropFirst(640))
                    guard let buffer = pcm(frame, given), let ready = converted(buffer, wanted, converter) else { continue }
                    session.feed.yield(AnalyzerInput(buffer: ready))
                    session.samples += 320
                    shared.add(320)
                    let rms = frame.withUnsafeBytes { raw -> Double in
                        let s = raw.bindMemory(to: Int16.self)
                        var sum = 0.0
                        for v in s { sum += Double(v) * Double(v) }
                        return (sum / Double(max(s.count, 1))).squareRoot()
                    }
                    if rms > vadRms { heardSpeech = true; quietSamples = 0 } else { quietSamples += 320 }
                    if mode != "natural", heardSpeech, quietSamples >= silenceMs * 16 {
                        heardSpeech = false
                        if mode == "finalize" {
                            let through = CMTime(value: CMTimeValue(session.samples), timescale: 16_000)
                            let analyzer = session.analyzer
                            Task { try? await analyzer.finalize(through: through) }
                        } else {  // cycle: finish this session in the background, continue on a fresh prepared one
                            let old = session
                            session = try await Session(locale: locale, frequent: frequent, wanted: wanted)
                            Task { await old.close() }
                        }
                    }
                }
            }
            await session.close()  // stdin ended: only now is an EOF used
        } catch {
            FileHandle.standardError.write(Data("failed: \(error.localizedDescription)\n".utf8))
            exit(1)
        }
    }

    /// stdin as it comes, read on a thread of its own (unbounded buffer: nothing is lost while the model is busy).
    static func readInput() -> AsyncStream<Data> {
        let (sound, feed) = AsyncStream<Data>.makeStream(bufferingPolicy: .unbounded)
        Thread.detachNewThread {
            while true {
                let read = FileHandle.standardInput.availableData
                if read.isEmpty { break }
                feed.yield(read)
            }
            feed.finish()
        }
        return sound
    }

    static func pcm(_ bytes: Data, _ format: AVAudioFormat) -> AVAudioPCMBuffer? {
        let frames = AVAudioFrameCount(bytes.count / 2)
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames), let samples = buffer.int16ChannelData
        else { return nil }
        buffer.frameLength = frames
        bytes.withUnsafeBytes { raw in
            if let base = raw.baseAddress { memcpy(samples[0], base, Int(frames) * 2) }
        }
        return buffer
    }

    static func converted(_ buffer: AVAudioPCMBuffer, _ wanted: AVAudioFormat, _ converter: AVAudioConverter?)
        -> AVAudioPCMBuffer?
    {
        guard let converter else { return buffer }
        let ratio = wanted.sampleRate / buffer.format.sampleRate
        let capacity = AVAudioFrameCount((Double(buffer.frameLength) * ratio).rounded(.up)) + 1
        guard let out = AVAudioPCMBuffer(pcmFormat: wanted, frameCapacity: capacity) else { return nil }
        var given = false
        var error: NSError?
        let status = converter.convert(to: out, error: &error) { _, state in
            if given { state.pointee = .noDataNow; return nil }
            given = true
            state.pointee = .haveData
            return buffer
        }
        return status == .error || out.frameLength == 0 ? nil : out
    }
}
