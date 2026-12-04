// cadence_tts: a prepared, long-lived text-to-speech helper on Apple's on-device voices.
//
//   cadence_tts [voice-identifier | -]        (default: the system's Turkish voice, tr-TR)
//
// stdin : one JSON object per line
//           {"say": <id>, "text": "...", "rate": 0.5}   speak (queued behind earlier ones); rate is optional
//           {"cancel": true}                            stop everything at once, queued speech included
// stdout: binary frames  [id: u32 little endian][length: u32 little endian][length bytes of audio]
//           audio is 24 kHz mono signed 16-bit little endian, arriving as the voice produces it
//           length 0 ends an utterance (also after a cancel); id 0 with length 0 means "ready"
//
// The first render in a process costs about 430 ms (Dot's and our measurements), so the helper renders a
// throw-away word before it says ready. Nothing leaves the machine and no key is needed.

import AVFoundation
import Foundation

let outputLock = NSLock()
func send(_ id: UInt32, _ payload: Data) {
    var header = Data()
    var id = id.littleEndian, length = UInt32(payload.count).littleEndian
    withUnsafeBytes(of: &id) { header.append(contentsOf: $0) }
    withUnsafeBytes(of: &length) { header.append(contentsOf: $0) }
    outputLock.lock()
    FileHandle.standardOutput.write(header + payload)
    outputLock.unlock()
}

let target = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 24_000, channels: 1, interleaved: true)!
let synth = AVSpeechSynthesizer()
let voiceArg = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "-"
let voice = voiceArg == "-" ? AVSpeechSynthesisVoice(language: "tr-TR") : AVSpeechSynthesisVoice(identifier: voiceArg)

/// Ids spoken or queued and not yet ended, in order. Touched on the main queue only.
var outstanding: [UInt32] = []
var generation = 0  // bumped by every cancel, so that buffers of a cancelled utterance are dropped

func convert(_ pcm: AVAudioPCMBuffer, _ converter: AVAudioConverter) -> Data? {
    let ratio = target.sampleRate / pcm.format.sampleRate
    let capacity = AVAudioFrameCount((Double(pcm.frameLength) * ratio).rounded(.up)) + 16
    guard let out = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: capacity) else { return nil }
    var given = false
    var error: NSError?
    let status = converter.convert(to: out, error: &error) { _, state in
        if given { state.pointee = .noDataNow; return nil }
        given = true
        state.pointee = .haveData
        return pcm
    }
    guard status != .error, out.frameLength > 0, let samples = out.int16ChannelData else { return nil }
    return Data(bytes: samples[0], count: Int(out.frameLength) * 2)
}

func speak(id: UInt32, text: String, rate: Float?, silent: Bool = false) {
    let utterance = AVSpeechUtterance(string: text)
    utterance.voice = voice
    utterance.preUtteranceDelay = 0
    utterance.postUtteranceDelay = 0
    if let rate { utterance.rate = rate }
    let mine = generation
    var converter: AVAudioConverter?
    outstanding.append(id)
    synth.write(utterance) { buffer in
        guard let pcm = buffer as? AVAudioPCMBuffer else { return }
        DispatchQueue.main.async {
            guard mine == generation else { return }  // cancelled: the end marker was sent by the cancel
            if pcm.frameLength == 0 {
                if !silent { send(id, Data()) }
                outstanding.removeAll { $0 == id }
                return
            }
            if silent { return }
            if converter == nil { converter = AVAudioConverter(from: pcm.format, to: target) }
            if let converter, let data = convert(pcm, converter) { send(id, data) }
        }
    }
}

func cancelAll() {
    generation += 1
    synth.stopSpeaking(at: .immediate)
    for id in outstanding { send(id, Data()) }
    outstanding.removeAll()
}

// Warm up: a first render is slow, so do it before announcing that we are ready.
var warmed = false
speak(id: 0, text: "Merhaba", rate: nil, silent: true)

Thread.detachNewThread {
    while let line = readLine() {
        guard let data = line.data(using: .utf8),
            let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { continue }
        DispatchQueue.main.async {
            if object["cancel"] != nil {
                cancelAll()
            } else if let id = object["say"] as? Int, let text = object["text"] as? String {
                speak(id: UInt32(id), text: text, rate: (object["rate"] as? Double).map { Float($0) })
            }
        }
    }
    exit(0)  // stdin closed: the parent is gone
}

// "ready" once the warm-up render has finished.
Timer.scheduledTimer(withTimeInterval: 0.02, repeats: true) { timer in
    if outstanding.isEmpty && !warmed {
        warmed = true
        send(0, Data())
        timer.invalidate()
    }
}
RunLoop.main.run()
